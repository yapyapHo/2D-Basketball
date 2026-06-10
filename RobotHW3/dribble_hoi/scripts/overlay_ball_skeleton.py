from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import cv2
import numpy as np


POSE_CONNECTIONS = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 7),
    (0, 4),
    (4, 5),
    (5, 6),
    (6, 8),
    (9, 10),
    (11, 12),
    (11, 13),
    (13, 15),
    (15, 17),
    (15, 19),
    (15, 21),
    (17, 19),
    (12, 14),
    (14, 16),
    (16, 18),
    (16, 20),
    (16, 22),
    (18, 20),
    (11, 23),
    (12, 24),
    (23, 24),
    (23, 25),
    (24, 26),
    (25, 27),
    (26, 28),
    (27, 29),
    (28, 30),
    (29, 31),
    (30, 32),
    (27, 31),
    (28, 32),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Overlay SAM3 ball trajectory and HENU skeleton point cloud on a video."
    )
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--ball-csv", type=Path, required=True)
    parser.add_argument("--keypoints-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--thumb-dir", type=Path)
    parser.add_argument("--trail-length", type=int, default=30)
    parser.add_argument(
        "--keypoint-frame-offset",
        type=int,
        default=1,
        help="Keypoint CSV frame number for video frame 0. HENU CSVs are 1-indexed.",
    )
    return parser.parse_args()


def parse_float(value: str | None) -> float:
    if value is None or value == "":
        return math.nan
    try:
        return float(value)
    except ValueError:
        return math.nan


def load_ball_rows(path: Path) -> dict[int, dict[str, str]]:
    with path.open(newline="") as f:
        return {int(row["frame_idx"]): row for row in csv.DictReader(f)}


def load_keypoint_rows(path: Path) -> dict[int, list[tuple[float, float, float]]]:
    rows: dict[int, list[tuple[float, float, float]]] = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            frame = int(float(row["Frame"]))
            points = []
            for idx in range(33):
                points.append(
                    (
                        parse_float(row.get(f"Keypoint_{idx}_X")),
                        parse_float(row.get(f"Keypoint_{idx}_Y")),
                        parse_float(row.get(f"Keypoint_{idx}_Z")),
                    )
                )
            rows[frame] = points
    return rows


def to_pixel_points(
    keypoints: list[tuple[float, float, float]] | None,
    width: int,
    height: int,
) -> list[tuple[float, float, float]] | None:
    if keypoints is None:
        return None

    finite_xy = np.array(
        [(x, y) for x, y, _ in keypoints if np.isfinite([x, y]).all()],
        dtype=np.float64,
    )
    normalized = finite_xy.size > 0 and float(np.nanmax(np.abs(finite_xy))) <= 2.0

    points = []
    for x, y, z in keypoints:
        if not np.isfinite([x, y]).all():
            points.append((math.nan, math.nan, z))
            continue
        px = x * width if normalized else x
        py = y * height if normalized else y
        points.append((float(px), float(py), z))
    return points


def z_color(z: float) -> tuple[int, int, int]:
    if not np.isfinite(z):
        return (240, 240, 240)
    value = float(np.clip((z + 0.45) / 0.9, 0.0, 1.0))
    near = np.array([40, 160, 255], dtype=np.float32)
    far = np.array([255, 210, 60], dtype=np.float32)
    color = (1.0 - value) * near + value * far
    return tuple(int(c) for c in color)


def draw_skeleton(frame: np.ndarray, points: list[tuple[float, float, float]] | None) -> None:
    if points is None:
        return
    for a, b in POSE_CONNECTIONS:
        ax, ay, _ = points[a]
        bx, by, _ = points[b]
        if np.isfinite([ax, ay, bx, by]).all():
            cv2.line(frame, (round(ax), round(ay)), (round(bx), round(by)), (50, 220, 140), 2, cv2.LINE_AA)
    for x, y, z in points:
        if np.isfinite([x, y]).all():
            cv2.circle(frame, (round(x), round(y)), 4, z_color(z), -1, cv2.LINE_AA)
            cv2.circle(frame, (round(x), round(y)), 5, (15, 15, 15), 1, cv2.LINE_AA)


def draw_ball(
    frame: np.ndarray,
    row: dict[str, str] | None,
    trail: list[tuple[float, float]],
    trail_length: int,
) -> None:
    recent = trail[-trail_length:]
    for idx, (x, y) in enumerate(recent):
        alpha = (idx + 1) / max(1, len(recent))
        radius = max(2, round(2 + 5 * alpha))
        color = (0, round(120 + 100 * alpha), 255)
        cv2.circle(frame, (round(x), round(y)), radius, color, -1, cv2.LINE_AA)

    if row is None:
        return
    cx = parse_float(row.get("cx_2d"))
    cy = parse_float(row.get("cy_2d"))
    if not np.isfinite([cx, cy]).all():
        return
    visibility = row.get("visibility", "")
    measured_radius = parse_float(row.get("radius_px"))
    radius = int(np.clip(measured_radius if np.isfinite(measured_radius) else 14, 7, 36))
    color = (0, 0, 255) if visibility != "invisible_predicted" else (0, 180, 255)
    cv2.circle(frame, (round(cx), round(cy)), radius, color, 3, cv2.LINE_AA)
    cv2.circle(frame, (round(cx), round(cy)), 3, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.putText(
        frame,
        visibility or "ball",
        (round(cx) + radius + 6, round(cy) - radius - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2,
        cv2.LINE_AA,
    )


def maybe_write_thumb(
    frame: np.ndarray,
    thumb_dir: Path | None,
    output_stem: str,
    frame_idx: int,
    frame_count: int,
) -> None:
    if thumb_dir is None:
        return
    target_frames = {0, max(0, frame_count // 2), max(0, frame_count - 1)}
    if frame_idx not in target_frames:
        return
    thumb_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(thumb_dir / f"{output_stem}_frame{frame_idx:04d}.jpg"), frame)


def main() -> int:
    args = parse_args()
    ball_rows = load_ball_rows(args.ball_csv)
    keypoint_rows = load_keypoint_rows(args.keypoints_csv)

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {args.video}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(args.output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not open writer: {args.output}")

    trail: list[tuple[float, float]] = []
    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        row = ball_rows.get(frame_idx)
        if row is not None:
            cx = parse_float(row.get("cx_2d"))
            cy = parse_float(row.get("cy_2d"))
            if np.isfinite([cx, cy]).all():
                trail.append((cx, cy))

        keypoint_frame = frame_idx + args.keypoint_frame_offset
        pixel_points = to_pixel_points(keypoint_rows.get(keypoint_frame), width, height)
        draw_skeleton(frame, pixel_points)
        draw_ball(frame, row, trail, args.trail_length)

        cv2.putText(
            frame,
            f"frame={frame_idx} keypoint_frame={keypoint_frame}",
            (24, 44),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        writer.write(frame)
        maybe_write_thumb(frame, args.thumb_dir, args.output.stem, frame_idx, frame_count)
        frame_idx += 1

    cap.release()
    writer.release()

    print(f"video: {args.video}")
    print(f"ball_csv: {args.ball_csv}")
    print(f"keypoints_csv: {args.keypoints_csv}")
    print(f"output: {args.output}")
    print(f"frames_written: {frame_idx}")
    print("alignment: video_frame_idx + keypoint_frame_offset == keypoint CSV Frame")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
