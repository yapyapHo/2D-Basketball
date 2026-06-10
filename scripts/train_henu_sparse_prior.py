#!/usr/bin/env python3
"""Small training-side smoke test for HENU sparse targets.

This is not the final Isaac Gym training loop. It verifies that the preprocessed
dataset loads and that the masked body/ball losses are numerically sane. In the
Isaac Gym task, use the same losses against live `self._rigid_body_pos` and
`self._target_states[..., 0:3]`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("RobotHW3/data/henu/processed_sparse_targets"))
    parser.add_argument("--index", type=int, default=0)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        import torch
    except ImportError:
        print("PyTorch is required for training-side code. Use the SkillMimic/Isaac Gym env.", file=sys.stderr)
        return 2

    sys.path.insert(0, str(Path("SkillMimic/skillmimic").resolve()))
    from learning.henu_sparse_targets import (  # noqa: WPS433
        HenuSparseTargetDataset,
        hand_ball_proximity_loss,
        masked_ball_tracking_loss,
        masked_body_tracking_loss,
    )

    dataset = HenuSparseTargetDataset(str(args.data), device="cpu")
    sample = dataset[args.index]

    # Self-losses should be zero. This catches mask/shape mistakes before the
    # Isaac Gym training loop is involved.
    body_loss = masked_body_tracking_loss(sample.body_pos, sample.body_pos, sample.body_mask)
    ball_loss = masked_ball_tracking_loss(sample.ball_pos, sample.ball_pos, sample.ball_mask)
    prox_loss = hand_ball_proximity_loss(sample.body_pos, sample.ball_pos, sample.ball_mask)

    print(f"dataset files: {len(dataset)}")
    print(f"sample frames: {sample.body_pos.shape[0]}")
    print(f"body_pos shape: {tuple(sample.body_pos.shape)}")
    print(f"tracked body entries: {int(sample.body_mask.sum().item())}")
    print(f"tracked ball frames: {int(sample.ball_mask.sum().item())}")
    print(f"action_label: {sample.action_label.item()}")
    print(f"body self loss: {body_loss.item():.6f}")
    print(f"ball self loss: {ball_loss.item():.6f}")
    print(f"hand-ball proximity loss: {prox_loss.item():.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
