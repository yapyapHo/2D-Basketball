#!/usr/bin/env python3
"""Project HENU pose+ball CSV files onto SkillMimic sparse body targets.

This is intentionally a sparse target format, not a full SkillMimic HOI .pt
replacement. HENU has MediaPipe-style keypoints and a relative ball track, while
SkillMimic's humanoid has 53 rigid bodies and 156 actuated DOFs. The clean first
step is therefore:

    HENU CSV -> body_pos/body_mask + ball_pos/ball_mask .npz

Training code can then track only the bodies that have reliable targets.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


SKILLMIMIC_BODY_NAMES = [
    "Pelvis",
    "L_Hip",
    "L_Knee",
    "L_Ankle",
    "L_Toe",
    "R_Hip",
    "R_Knee",
    "R_Ankle",
    "R_Toe",
    "Torso",
    "Spine",
    "Spine2",
    "Chest",
    "Neck",
    "Head",
    "L_Thorax",
    "L_Shoulder",
    "L_Elbow",
    "L_Wrist",
    "L_Index1",
    "L_Index2",
    "L_Index3",
    "L_Middle1",
    "L_Middle2",
    "L_Middle3",
    "L_Pinky1",
    "L_Pinky2",
    "L_Pinky3",
    "L_Ring1",
    "L_Ring2",
    "L_Ring3",
    "L_Thumb1",
    "L_Thumb2",
    "L_Thumb3",
    "R_Thorax",
    "R_Shoulder",
    "R_Elbow",
    "R_Wrist",
    "R_Index1",
    "R_Index2",
    "R_Index3",
    "R_Middle1",
    "R_Middle2",
    "R_Middle3",
    "R_Pinky1",
    "R_Pinky2",
    "R_Pinky3",
    "R_Ring1",
    "R_Ring2",
    "R_Ring3",
    "R_Thumb1",
    "R_Thumb2",
    "R_Thumb3",
]

BODY_ID = {name: idx for idx, name in enumerate(SKILLMIMIC_BODY_NAMES)}

# MediaPipe Pose 33 landmark indices.
MP = {
    "nose": 0,
    "l_shoulder": 11,
    "r_shoulder": 12,
    "l_elbow": 13,
    "r_elbow": 14,
    "l_wrist": 15,
    "r_wrist": 16,
    "l_index": 19,
    "r_index": 20,
    "l_hip": 23,
    "r_hip": 24,
    "l_knee": 25,
    "r_knee": 26,
    "l_ankle": 27,
    "r_ankle": 28,
    "l_foot": 31,
    "r_foot": 32,
}

ACTION_LABEL = {"d": 0, "p": 1, "s": 2}
VISIBLE_BALL = {"visible", "partial_occlusion"}


@dataclass
class ProjectionConfig:
    actor_height: float = 1.65
    root_height: float = 0.95
    depth_scale: float = 0.45
    use_detector_depth: bool = False
    min_frames: int = 12
    include_predicted_ball: bool = False


def _float_or_nan(value: str | None) -> float:
    if value is None or value == "":
        return float("nan")
    try:
        return float(value)
    except ValueError:
        return float("nan")


def read_henu_csv(path: Path) -> tuple[np.ndarray, list[dict[str, str]]]:
    rows: list[dict[str, str]] = []
    points: list[np.ndarray] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            frame_points = np.full((33, 3), np.nan, dtype=np.float32)
            for i in range(33):
                frame_points[i, 0] = _float_or_nan(row.get(f"Keypoint_{i}_X"))
                frame_points[i, 1] = _float_or_nan(row.get(f"Keypoint_{i}_Y"))
                frame_points[i, 2] = _float_or_nan(row.get(f"Keypoint_{i}_Z"))
            if np.isfinite(frame_points).all():
                rows.append(row)
                points.append(frame_points)

    if not points:
        return np.zeros((0, 33, 3), dtype=np.float32), []
    return np.stack(points, axis=0), rows


def robust_subject_scale(points: np.ndarray, actor_height: float) -> float:
    """Return a per-sequence image-to-actor scale.

    HENU x/y are normalized image coordinates and z is detector-relative. We use
    the 2D vertical body extent as the most stable scale cue.
    """
    ys = points[:, :, 1]
    extents = np.nanmax(ys, axis=1) - np.nanmin(ys, axis=1)
    extents = extents[np.isfinite(extents) & (extents > 1e-4)]
    if extents.size == 0:
        return actor_height
    return float(actor_height / np.median(extents))


def project_points(points: np.ndarray, cfg: ProjectionConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert HENU keypoints to approximate Isaac Gym world coordinates.

    Output axes:
      sim x: image-horizontal body-relative axis
      sim y: optional weak forward/depth axis from HENU relative z
      sim z: vertical axis, image y flipped
    """
    scale = robust_subject_scale(points, cfg.actor_height)
    pelvis = 0.5 * (points[:, MP["l_hip"], :] + points[:, MP["r_hip"], :])
    local = points - pelvis[:, None, :]

    sim = np.zeros_like(local, dtype=np.float32)
    sim[..., 0] = local[..., 0] * scale
    if cfg.use_detector_depth:
        sim[..., 1] = -local[..., 2] * scale * cfg.depth_scale
    else:
        sim[..., 1] = 0.0
    sim[..., 2] = -local[..., 1] * scale + cfg.root_height

    root = np.zeros((points.shape[0], 3), dtype=np.float32)
    root[:, 2] = cfg.root_height
    return sim, root, np.array([scale], dtype=np.float32)


def fill_body_targets(sim_points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    num_frames = sim_points.shape[0]
    body_pos = np.zeros((num_frames, len(SKILLMIMIC_BODY_NAMES), 3), dtype=np.float32)
    body_mask = np.zeros((num_frames, len(SKILLMIMIC_BODY_NAMES)), dtype=np.float32)

    def assign(body: str, value: np.ndarray) -> None:
        idx = BODY_ID[body]
        body_pos[:, idx, :] = value
        body_mask[:, idx] = np.isfinite(value).all(axis=-1).astype(np.float32)

    l_hip = sim_points[:, MP["l_hip"], :]
    r_hip = sim_points[:, MP["r_hip"], :]
    l_shoulder = sim_points[:, MP["l_shoulder"], :]
    r_shoulder = sim_points[:, MP["r_shoulder"], :]
    pelvis = 0.5 * (l_hip + r_hip)
    chest = 0.5 * (l_shoulder + r_shoulder)
    neck = 0.65 * chest + 0.35 * sim_points[:, MP["nose"], :]
    torso = 0.5 * pelvis + 0.5 * chest

    assign("Pelvis", pelvis)
    assign("Torso", torso)
    assign("Spine", 0.67 * pelvis + 0.33 * chest)
    assign("Spine2", 0.33 * pelvis + 0.67 * chest)
    assign("Chest", chest)
    assign("Neck", neck)
    assign("Head", sim_points[:, MP["nose"], :])

    assign("L_Hip", l_hip)
    assign("L_Knee", sim_points[:, MP["l_knee"], :])
    assign("L_Ankle", sim_points[:, MP["l_ankle"], :])
    assign("L_Toe", sim_points[:, MP["l_foot"], :])
    assign("R_Hip", r_hip)
    assign("R_Knee", sim_points[:, MP["r_knee"], :])
    assign("R_Ankle", sim_points[:, MP["r_ankle"], :])
    assign("R_Toe", sim_points[:, MP["r_foot"], :])

    assign("L_Thorax", 0.75 * chest + 0.25 * l_shoulder)
    assign("L_Shoulder", l_shoulder)
    assign("L_Elbow", sim_points[:, MP["l_elbow"], :])
    assign("L_Wrist", sim_points[:, MP["l_wrist"], :])
    assign("R_Thorax", 0.75 * chest + 0.25 * r_shoulder)
    assign("R_Shoulder", r_shoulder)
    assign("R_Elbow", sim_points[:, MP["r_elbow"], :])
    assign("R_Wrist", sim_points[:, MP["r_wrist"], :])

    # Finger bodies are intentionally not marked as tracked. We still place the
    # distal index bodies near MediaPipe index tips for visualization/debugging.
    for body, mp_name in (("L_Index3", "l_index"), ("R_Index3", "r_index")):
        idx = BODY_ID[body]
        body_pos[:, idx, :] = sim_points[:, MP[mp_name], :]

    return body_pos, body_mask


def project_ball(rows: list[dict[str, str]], points: np.ndarray, cfg: ProjectionConfig) -> tuple[np.ndarray, np.ndarray]:
    scale = robust_subject_scale(points, cfg.actor_height)
    pelvis = 0.5 * (points[:, MP["l_hip"], :] + points[:, MP["r_hip"], :])

    ball = np.zeros((len(rows), 3), dtype=np.float32)
    mask = np.zeros((len(rows),), dtype=np.float32)
    for i, row in enumerate(rows):
        visibility = row.get("Ball_Visibility", "")
        has_xy = row.get("Ball_X", "") != "" and row.get("Ball_Y", "") != ""
        if not has_xy:
            continue
        if visibility not in VISIBLE_BALL and not cfg.include_predicted_ball:
            continue

        bx = _float_or_nan(row.get("Ball_X"))
        by = _float_or_nan(row.get("Ball_Y"))
        bz = _float_or_nan(row.get("Ball_Z"))
        if not np.isfinite(bx) or not np.isfinite(by):
            continue

        ball[i, 0] = (bx - pelvis[i, 0]) * scale
        if cfg.use_detector_depth and np.isfinite(bz):
            ball[i, 1] = -(bz - pelvis[i, 2]) * scale * cfg.depth_scale
        else:
            ball[i, 1] = 0.0
        ball[i, 2] = -(by - pelvis[i, 1]) * scale + cfg.root_height
        mask[i] = 1.0
    return ball, mask


def smooth_visible_ball(ball: np.ndarray, mask: np.ndarray, window: int = 3) -> np.ndarray:
    if window <= 1 or ball.shape[0] < window:
        return ball
    out = ball.copy()
    radius = window // 2
    for i in range(ball.shape[0]):
        lo, hi = max(0, i - radius), min(ball.shape[0], i + radius + 1)
        valid = mask[lo:hi] > 0
        if valid.any() and mask[i] > 0:
            out[i] = ball[lo:hi][valid].mean(axis=0)
    return out


def action_from_path(path: Path) -> int:
    parts = path.stem.split("_")
    return ACTION_LABEL.get(parts[1], -1) if len(parts) >= 2 else -1


def iter_csvs(input_root: Path, limit: int | None) -> Iterable[Path]:
    count = 0
    for path in sorted(input_root.glob("*/*.csv")):
        if path.name == "README.md":
            continue
        yield path
        count += 1
        if limit is not None and count >= limit:
            break


def process_file(path: Path, input_root: Path, output_root: Path, cfg: ProjectionConfig) -> dict[str, object] | None:
    points, rows = read_henu_csv(path)
    if points.shape[0] < cfg.min_frames:
        return None

    sim_points, root_pos, scale = project_points(points, cfg)
    body_pos, body_mask = fill_body_targets(sim_points)
    ball_pos, ball_mask = project_ball(rows, points, cfg)
    ball_pos = smooth_visible_ball(ball_pos, ball_mask)

    rel = path.relative_to(input_root)
    out_path = output_root / rel.with_suffix(".npz")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    timestamps = np.array([_float_or_nan(row.get("Ball_Timestamp")) for row in rows], dtype=np.float32)
    frame_idx = np.array([int(float(row.get("Frame", i + 1))) for i, row in enumerate(rows)], dtype=np.int32)

    np.savez_compressed(
        out_path,
        body_pos=body_pos,
        body_mask=body_mask,
        root_pos=root_pos,
        ball_pos=ball_pos,
        ball_mask=ball_mask,
        action_label=np.array([action_from_path(path)], dtype=np.int64),
        body_names=np.array(SKILLMIMIC_BODY_NAMES),
        projection_mode=np.array(["image_plane_xz"]),
        projection_axes=np.array(["sim_x=image_x", "sim_z=image_y_flipped", "sim_y=ignored_depth"]),
        source=str(path),
        frame_idx=frame_idx,
        timestamp=timestamps,
        subject_scale=scale,
    )

    return {
        "source": str(path),
        "output": str(out_path),
        "frames": int(points.shape[0]),
        "tracked_body_fraction": float(body_mask.mean()),
        "ball_frames": int(ball_mask.sum()),
        "action_label": int(action_from_path(path)),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("RobotHW3/data/henu/withbasketball"))
    parser.add_argument("--output", type=Path, default=Path("RobotHW3/data/henu/processed_sparse_targets"))
    parser.add_argument("--actor-height", type=float, default=1.65)
    parser.add_argument("--root-height", type=float, default=0.95)
    parser.add_argument("--depth-scale", type=float, default=0.45)
    parser.add_argument("--use-detector-depth", action="store_true")
    parser.add_argument("--min-frames", type=int, default=12)
    parser.add_argument("--include-predicted-ball", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    cfg = ProjectionConfig(
        actor_height=args.actor_height,
        root_height=args.root_height,
        depth_scale=args.depth_scale,
        use_detector_depth=args.use_detector_depth,
        min_frames=args.min_frames,
        include_predicted_ball=args.include_predicted_ball,
    )

    args.output.mkdir(parents=True, exist_ok=True)
    manifest = []
    for path in iter_csvs(args.input, args.limit):
        item = process_file(path, args.input, args.output, cfg)
        if item is not None:
            manifest.append(item)

    manifest_path = args.output / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "input": str(args.input),
                "output": str(args.output),
                "count": len(manifest),
                "config": cfg.__dict__,
                "items": manifest,
            },
            f,
            indent=2,
        )

    total_frames = sum(int(item["frames"]) for item in manifest)
    total_ball = sum(int(item["ball_frames"]) for item in manifest)
    print(f"wrote {len(manifest)} sequences to {args.output}")
    print(f"frames={total_frames} ball_tracked_frames={total_ball}")
    print(f"manifest={manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
