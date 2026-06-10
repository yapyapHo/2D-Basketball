"""Utilities for training with HENU sparse body/ball targets.

This module is deliberately independent from the original dense SkillMimic HOI
motion format. It loads .npz files produced by
`scripts/preprocess_henu_sparse_targets.py` and computes masked losses/rewards
against the Isaac Gym rigid body positions.
"""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class HenuBatch:
    body_pos: torch.Tensor
    body_mask: torch.Tensor
    ball_pos: torch.Tensor
    ball_mask: torch.Tensor
    action_label: torch.Tensor


class HenuSparseTargetDataset(torch.utils.data.Dataset):
    def __init__(self, root: str, device: str | torch.device = "cpu"):
        self.root = root
        self.device = torch.device(device)
        self.files = sorted(glob.glob(os.path.join(root, "**", "*.npz"), recursive=True))
        if not self.files:
            raise FileNotFoundError(f"No .npz sparse target files found under {root}")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> HenuBatch:
        path = self.files[idx]
        data = np.load(path, allow_pickle=True)
        return HenuBatch(
            body_pos=torch.from_numpy(data["body_pos"]).float().to(self.device),
            body_mask=torch.from_numpy(data["body_mask"]).float().to(self.device),
            ball_pos=torch.from_numpy(data["ball_pos"]).float().to(self.device),
            ball_mask=torch.from_numpy(data["ball_mask"]).float().to(self.device),
            action_label=torch.from_numpy(data["action_label"]).long().to(self.device),
        )


def masked_body_tracking_loss(
    rigid_body_pos: torch.Tensor,
    target_body_pos: torch.Tensor,
    target_body_mask: torch.Tensor,
    body_weights: torch.Tensor | None = None,
    planar_only: bool = True,
) -> torch.Tensor:
    """Mean squared body-position loss over tracked bodies only.

    Shapes:
      rigid_body_pos: [B, 53, 3] or [T, 53, 3]
      target_body_pos: same shape
      target_body_mask: [B, 53] or [T, 53]
    """
    if planar_only:
        rigid_body_pos = rigid_body_pos[..., [0, 2]]
        target_body_pos = target_body_pos[..., [0, 2]]
    diff_sq = (rigid_body_pos - target_body_pos).pow(2).sum(dim=-1)
    mask = target_body_mask
    if body_weights is not None:
        mask = mask * body_weights.view(1, -1).to(mask.device)
    denom = mask.sum().clamp_min(1.0)
    return (diff_sq * mask).sum() / denom


def masked_ball_tracking_loss(
    ball_pos: torch.Tensor,
    target_ball_pos: torch.Tensor,
    target_ball_mask: torch.Tensor,
    planar_only: bool = True,
) -> torch.Tensor:
    if planar_only:
        ball_pos = ball_pos[..., [0, 2]]
        target_ball_pos = target_ball_pos[..., [0, 2]]
    diff_sq = (ball_pos - target_ball_pos).pow(2).sum(dim=-1)
    denom = target_ball_mask.sum().clamp_min(1.0)
    return (diff_sq * target_ball_mask).sum() / denom


def hand_ball_proximity_loss(
    rigid_body_pos: torch.Tensor,
    target_ball_pos: torch.Tensor,
    target_ball_mask: torch.Tensor,
    left_wrist_id: int = 18,
    right_wrist_id: int = 37,
    planar_only: bool = True,
) -> torch.Tensor:
    """Encourage either wrist to be close to the tracked ball.

    This is useful before finger-level contact is reliable. It should be a weak
    auxiliary term, not the only interaction objective.
    """
    left_wrist = rigid_body_pos[:, left_wrist_id, :]
    right_wrist = rigid_body_pos[:, right_wrist_id, :]
    if planar_only:
        left_wrist = left_wrist[..., [0, 2]]
        right_wrist = right_wrist[..., [0, 2]]
        target_ball_pos = target_ball_pos[..., [0, 2]]
    l_dist = (left_wrist - target_ball_pos).pow(2).sum(dim=-1)
    r_dist = (right_wrist - target_ball_pos).pow(2).sum(dim=-1)
    best = torch.minimum(l_dist, r_dist)
    denom = target_ball_mask.sum().clamp_min(1.0)
    return (best * target_ball_mask).sum() / denom


def exp_reward(loss: torch.Tensor, scale: float) -> torch.Tensor:
    return torch.exp(-scale * loss)


def henu_sparse_reward(
    rigid_body_pos: torch.Tensor,
    ball_pos: torch.Tensor,
    target: HenuBatch,
    body_scale: float = 8.0,
    ball_scale: float = 12.0,
    proximity_scale: float = 6.0,
    w_body: float = 0.55,
    w_ball: float = 0.30,
    w_proximity: float = 0.15,
    planar_only: bool = True,
) -> torch.Tensor:
    body_loss = masked_body_tracking_loss(rigid_body_pos, target.body_pos, target.body_mask, planar_only=planar_only)
    ball_loss = masked_ball_tracking_loss(ball_pos, target.ball_pos, target.ball_mask, planar_only=planar_only)
    prox_loss = hand_ball_proximity_loss(rigid_body_pos, target.ball_pos, target.ball_mask, planar_only=planar_only)

    return (
        w_body * exp_reward(body_loss, body_scale)
        + w_ball * exp_reward(ball_loss, ball_scale)
        + w_proximity * exp_reward(prox_loss, proximity_scale)
    )
