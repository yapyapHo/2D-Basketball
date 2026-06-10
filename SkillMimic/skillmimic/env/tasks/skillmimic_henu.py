import glob
import os

import numpy as np
import torch
from isaacgym import gymtorch
from isaacgym.torch_utils import *

from env.tasks.humanoid_object_task import HumanoidWholeBodyWithObject


class SkillMimicHenuBallPlay(HumanoidWholeBodyWithObject):
    """Small sparse-target task for HENU pose+ball data.

    This task does not use SkillMimic's dense HOI .pt trajectories. Instead it
    samples .npz files produced by scripts/preprocess_henu_sparse_targets.py and
    rewards sparse body tracking, ball tracking, hand-ball proximity, upright
    posture, and action smoothness.
    """

    def __init__(self, cfg, sim_params, physics_engine, device_type, device_id, headless):
        self.henu_data_root = cfg["env"]["henuDataRoot"]
        self.henu_action_filter = cfg["env"].get("henuActionFilter", "d")
        self.henu_reward_weights = cfg["env"]["henuRewardWeights"]
        self.henu_reward_scales = cfg["env"]["henuRewardScales"]
        self.henu_min_ball_mask = cfg["env"].get("henuMinBallFrames", 1)
        self.henu_nominal_root_height = cfg["env"].get("henuNominalRootHeight", 0.95)
        self._prev_actions = None

        super().__init__(
            cfg=cfg,
            sim_params=sim_params,
            physics_engine=physics_engine,
            device_type=device_type,
            device_id=device_id,
            headless=headless,
        )

        self._load_henu_targets(self.henu_data_root, self.henu_action_filter)
        self._build_henu_env_buffers()
        return

    def _load_henu_targets(self, data_root, action_filter):
        action_map = {"d": 0, "p": 1, "s": 2, "all": -1}
        wanted_label = action_map.get(str(action_filter).lower(), -1)

        files = sorted(glob.glob(os.path.join(data_root, "**", "*.npz"), recursive=True))
        if len(files) == 0:
            raise FileNotFoundError(f"No HENU sparse target .npz files found under {data_root}")

        items = []
        max_len = 0
        for path in files:
            data = np.load(path, allow_pickle=True)
            action_label = int(data["action_label"][0])
            ball_frames = int(data["ball_mask"].sum())
            if wanted_label >= 0 and action_label != wanted_label:
                continue
            if ball_frames < self.henu_min_ball_mask:
                continue

            body_pos = data["body_pos"].astype(np.float32)
            body_mask = data["body_mask"].astype(np.float32)
            ball_pos = data["ball_pos"].astype(np.float32)
            ball_mask = data["ball_mask"].astype(np.float32)
            length = body_pos.shape[0]
            max_len = max(max_len, length)
            items.append((path, body_pos, body_mask, ball_pos, ball_mask, action_label, length))

        if len(items) == 0:
            raise RuntimeError(f"No HENU sequences survived filter action={action_filter!r}")

        n = len(items)
        self._henu_body_pos = torch.zeros((n, max_len, self.num_bodies, 3), device=self.device)
        self._henu_body_mask = torch.zeros((n, max_len, self.num_bodies), device=self.device)
        self._henu_ball_pos = torch.zeros((n, max_len, 3), device=self.device)
        self._henu_ball_mask = torch.zeros((n, max_len), device=self.device)
        self._henu_lengths = torch.zeros(n, device=self.device, dtype=torch.long)
        self._henu_labels = torch.zeros(n, device=self.device, dtype=torch.long)
        self._henu_files = []

        for i, (path, body_pos, body_mask, ball_pos, ball_mask, action_label, length) in enumerate(items):
            self._henu_body_pos[i, :length] = torch.from_numpy(body_pos).to(self.device)
            self._henu_body_mask[i, :length] = torch.from_numpy(body_mask).to(self.device)
            self._henu_ball_pos[i, :length] = torch.from_numpy(ball_pos).to(self.device)
            self._henu_ball_mask[i, :length] = torch.from_numpy(ball_mask).to(self.device)
            self._henu_lengths[i] = length
            self._henu_labels[i] = action_label
            self._henu_files.append(path)

        self._henu_num_motions = n
        self.max_episode_length = int(min(self.cfg["env"]["episodeLength"], int(self._henu_lengths.max().item())))
        if self.max_episode_length <= 0:
            self.max_episode_length = int(self._henu_lengths.max().item())

        print(f"--------Loaded {self._henu_num_motions} HENU sparse target motions--------")
        print(f"HENU max length: {int(self._henu_lengths.max().item())}, episode length: {self.max_episode_length}")
        return

    def _build_henu_env_buffers(self):
        self._henu_motion_ids = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self._henu_episode_lengths = torch.ones(self.num_envs, device=self.device, dtype=torch.long) * self.max_episode_length
        self._henu_env_origin = torch.zeros((self.num_envs, 3), device=self.device)
        self._henu_target_body_pos = torch.zeros((self.num_envs, self.num_bodies, 3), device=self.device)
        self._henu_target_body_mask = torch.zeros((self.num_envs, self.num_bodies), device=self.device)
        self._henu_target_ball_pos = torch.zeros((self.num_envs, 3), device=self.device)
        self._henu_target_ball_mask = torch.zeros((self.num_envs,), device=self.device)
        return

    def _reset_actors(self, env_ids):
        self._sample_henu_motions(env_ids)
        self._reset_humanoid(env_ids)
        self._reset_target(env_ids)
        return

    def _sample_henu_motions(self, env_ids):
        n = env_ids.shape[0]
        motion_ids = torch.randint(self._henu_num_motions, (n,), device=self.device, dtype=torch.long)
        self._henu_motion_ids[env_ids] = motion_ids
        lengths = self._henu_lengths[motion_ids]
        self._henu_episode_lengths[env_ids] = torch.clamp(lengths, max=self.max_episode_length)

        # Anchor each target trajectory at the current environment's humanoid root.
        self._henu_env_origin[env_ids] = self._initial_humanoid_root_states[env_ids, 0:3]
        self._henu_env_origin[env_ids, 2] = 0.0

        self._sync_henu_targets(env_ids, torch.zeros(n, device=self.device, dtype=torch.long))
        return

    def _sync_henu_targets(self, env_ids=None, frame_ids=None):
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        if frame_ids is None:
            frame_ids = torch.minimum(self.progress_buf[env_ids], self._henu_episode_lengths[env_ids] - 1)

        motion_ids = self._henu_motion_ids[env_ids]
        target_body = self._henu_body_pos[motion_ids, frame_ids].clone()
        target_ball = self._henu_ball_pos[motion_ids, frame_ids].clone()
        origin = self._henu_env_origin[env_ids]

        target_body = target_body + origin[:, None, :]
        target_ball = target_ball + origin

        self._henu_target_body_pos[env_ids] = target_body
        self._henu_target_body_mask[env_ids] = self._henu_body_mask[motion_ids, frame_ids]
        self._henu_target_ball_pos[env_ids] = target_ball
        self._henu_target_ball_mask[env_ids] = self._henu_ball_mask[motion_ids, frame_ids]
        return

    def _reset_target(self, env_ids):
        self._target_states[env_ids, :3] = self._henu_target_ball_pos[env_ids]
        self._target_states[env_ids, 3:7] = self.init_obj_rot[env_ids]
        self._target_states[env_ids, 7:13] = 0.0
        return

    def post_physics_step(self):
        self._sync_henu_targets()
        super().post_physics_step()
        return

    def _compute_reward(self, actions):
        reward, components = compute_henu_sparse_reward(
            self._rigid_body_pos,
            self._target_states[:, 0:3],
            self._henu_target_body_pos,
            self._henu_target_body_mask,
            self._henu_target_ball_pos,
            self._henu_target_ball_mask,
            self._rigid_body_vel,
            self._contact_forces,
            actions,
            self._prev_actions if self._prev_actions is not None else torch.zeros_like(actions),
            self.henu_reward_weights["body"],
            self.henu_reward_weights["ball"],
            self.henu_reward_weights["proximity"],
            self.henu_reward_weights["height"],
            self.henu_reward_weights["upright"],
            self.henu_reward_weights["footContact"],
            self.henu_reward_weights["actionSmooth"],
            self.henu_reward_scales["body"],
            self.henu_reward_scales["ball"],
            self.henu_reward_scales["proximity"],
            self.henu_reward_scales["height"],
            self.henu_reward_scales["upright"],
            self.henu_reward_scales["footContact"],
            self.henu_reward_scales["actionSmooth"],
            self.henu_nominal_root_height,
        )
        self.rew_buf[:] = reward
        self._prev_actions = actions.clone()
        self.extras["henu_body_reward"] = components[:, 0]
        self.extras["henu_ball_reward"] = components[:, 1]
        self.extras["henu_proximity_reward"] = components[:, 2]
        self.extras["henu_height_reward"] = components[:, 3]
        self.extras["henu_upright_reward"] = components[:, 4]
        self.extras["henu_foot_contact_reward"] = components[:, 5]
        self.extras["henu_action_smooth_reward"] = components[:, 6]
        return

    def _compute_reset(self):
        self.reset_buf[:], self._terminate_buf[:] = compute_henu_reset(
            self.reset_buf,
            self.progress_buf,
            self._rigid_body_pos,
            self._henu_episode_lengths,
            self._enable_early_termination,
            self._termination_heights,
        )
        return


@torch.jit.script
def compute_henu_sparse_reward(
    rigid_body_pos,
    ball_pos,
    target_body_pos,
    target_body_mask,
    target_ball_pos,
    target_ball_mask,
    rigid_body_vel,
    contact_forces,
    actions,
    prev_actions,
    w_body: float,
    w_ball: float,
    w_proximity: float,
    w_height: float,
    w_upright: float,
    w_foot_contact: float,
    w_action_smooth: float,
    body_scale: float,
    ball_scale: float,
    proximity_scale: float,
    height_scale: float,
    upright_scale: float,
    foot_contact_scale: float,
    action_smooth_scale: float,
    nominal_root_height: float,
):
    # HENU's detector depth is noisy, so imitation is deliberately planar:
    # compare sim x/z only and let 3D physics rewards keep the actor standing.
    sim_body_2d = rigid_body_pos[:, :, 0:3:2]
    target_body_2d = target_body_pos[:, :, 0:3:2]
    body_delta_2d = sim_body_2d - target_body_2d
    body_diff = torch.sum(body_delta_2d * body_delta_2d, dim=-1)
    body_denom = torch.clamp(torch.sum(target_body_mask, dim=-1), min=1.0)
    body_loss = torch.sum(body_diff * target_body_mask, dim=-1) / body_denom
    body_reward = torch.exp(-body_scale * body_loss)

    ball_delta_2d = ball_pos[:, 0:3:2] - target_ball_pos[:, 0:3:2]
    ball_diff = torch.sum(ball_delta_2d * ball_delta_2d, dim=-1)
    ball_reward = torch.where(
        target_ball_mask > 0.0,
        torch.exp(-ball_scale * ball_diff),
        torch.ones_like(ball_diff),
    )

    left_wrist = rigid_body_pos[:, 18, 0:3:2]
    right_wrist = rigid_body_pos[:, 37, 0:3:2]
    target_ball_2d = target_ball_pos[:, 0:3:2]
    l_delta = left_wrist - target_ball_2d
    r_delta = right_wrist - target_ball_2d
    l_dist = torch.sum(l_delta * l_delta, dim=-1)
    r_dist = torch.sum(r_delta * r_delta, dim=-1)
    hand_ball_dist = torch.minimum(l_dist, r_dist)
    proximity_reward = torch.where(
        target_ball_mask > 0.0,
        torch.exp(-proximity_scale * hand_ball_dist),
        torch.ones_like(hand_ball_dist),
    )

    root_height = rigid_body_pos[:, 0, 2]
    height_loss = (root_height - nominal_root_height) * (root_height - nominal_root_height)
    height_reward = torch.exp(-height_scale * height_loss)

    pelvis = rigid_body_pos[:, 0, :]
    chest = rigid_body_pos[:, 12, :]
    head = rigid_body_pos[:, 14, :]
    chest_vec = chest - pelvis
    head_vec = head - pelvis
    chest_horiz = chest_vec[:, 0] * chest_vec[:, 0] + chest_vec[:, 1] * chest_vec[:, 1]
    head_horiz = head_vec[:, 0] * head_vec[:, 0] + head_vec[:, 1] * head_vec[:, 1]
    chest_too_low = torch.clamp(0.30 - chest_vec[:, 2], min=0.0)
    head_too_low = torch.clamp(0.45 - head_vec[:, 2], min=0.0)
    upright_loss = chest_horiz + 0.5 * head_horiz + chest_too_low * chest_too_low + head_too_low * head_too_low
    upright_reward = torch.exp(-upright_scale * upright_loss)

    left_toe_force = torch.abs(contact_forces[:, 4, 2])
    right_toe_force = torch.abs(contact_forces[:, 8, 2])
    contact_strength = torch.maximum(left_toe_force, right_toe_force)
    contact_reward = torch.clamp(contact_strength / foot_contact_scale, min=0.0, max=1.0)
    foot_speed = torch.minimum(torch.norm(rigid_body_vel[:, 4, :], dim=-1), torch.norm(rigid_body_vel[:, 8, :], dim=-1))
    foot_stability_reward = contact_reward * torch.exp(-0.25 * foot_speed)

    action_diff = torch.mean((actions - prev_actions) * (actions - prev_actions), dim=-1)
    action_smooth_reward = torch.exp(-action_smooth_scale * action_diff)

    reward = (
        w_body * body_reward
        + w_ball * ball_reward
        + w_proximity * proximity_reward
        + w_height * height_reward
        + w_upright * upright_reward
        + w_foot_contact * foot_stability_reward
        + w_action_smooth * action_smooth_reward
    )
    components = torch.stack(
        (
            body_reward,
            ball_reward,
            proximity_reward,
            height_reward,
            upright_reward,
            foot_stability_reward,
            action_smooth_reward,
        ),
        dim=-1,
    )
    return reward, components


@torch.jit.script
def compute_henu_reset(
    reset_buf,
    progress_buf,
    rigid_body_pos,
    episode_lengths,
    enable_early_termination: bool,
    termination_heights,
):
    terminated = torch.zeros_like(reset_buf)
    if enable_early_termination:
        body_height = rigid_body_pos[:, 0, 2]
        body_fall = body_height < termination_heights
        has_failed = body_fall.clone()
        has_failed *= progress_buf > 1
        terminated = torch.where(has_failed, torch.ones_like(reset_buf), terminated)

    reset = torch.where(progress_buf >= episode_lengths - 1, torch.ones_like(reset_buf), terminated)
    return reset, terminated
