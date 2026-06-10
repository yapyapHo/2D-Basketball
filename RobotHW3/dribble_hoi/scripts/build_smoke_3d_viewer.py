from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np


POSE_CONNECTIONS = [
    [0, 1],
    [1, 2],
    [2, 3],
    [3, 7],
    [0, 4],
    [4, 5],
    [5, 6],
    [6, 8],
    [9, 10],
    [11, 12],
    [11, 13],
    [13, 15],
    [15, 17],
    [15, 19],
    [15, 21],
    [17, 19],
    [12, 14],
    [14, 16],
    [16, 18],
    [16, 20],
    [16, 22],
    [18, 20],
    [11, 23],
    [12, 24],
    [23, 24],
    [23, 25],
    [24, 26],
    [25, 27],
    [26, 28],
    [27, 29],
    [28, 30],
    [29, 31],
    [30, 32],
    [27, 31],
    [28, 32],
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a JSON payload for the smoke 3D viewer.")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--overlay-video", type=Path, required=True)
    parser.add_argument("--ball-csv", type=Path, required=True)
    parser.add_argument("--keypoints-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--keypoint-frame-offset", type=int, default=1)
    return parser.parse_args()


def parse_float(value: str | None) -> float:
    if value is None or value == "":
        return math.nan
    try:
        return float(value)
    except ValueError:
        return math.nan


def video_meta(path: Path) -> dict[str, float | int]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    meta = {
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": float(cap.get(cv2.CAP_PROP_FPS) or 30.0),
        "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0),
    }
    cap.release()
    return meta


def load_keypoints(path: Path) -> dict[int, list[list[float | None]]]:
    rows: dict[int, list[list[float | None]]] = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            frame = int(float(row["Frame"]))
            points: list[list[float | None]] = []
            for idx in range(33):
                x = parse_float(row.get(f"Keypoint_{idx}_X"))
                y = parse_float(row.get(f"Keypoint_{idx}_Y"))
                z = parse_float(row.get(f"Keypoint_{idx}_Z"))
                if not np.isfinite([x, y, z]).all():
                    points.append([None, None, None])
                else:
                    points.append([float(x), float(y), float(z)])
            rows[frame] = points
    return rows


def load_ball(path: Path) -> dict[int, dict[str, float | str | None]]:
    rows: dict[int, dict[str, float | str | None]] = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            frame_idx = int(row["frame_idx"])
            rows[frame_idx] = {
                "x": parse_float(row.get("cx_2d")),
                "y": parse_float(row.get("cy_2d")),
                "radius": parse_float(row.get("radius_px")),
                "visibility": row.get("visibility", ""),
                "visible_fraction": parse_float(row.get("visible_fraction")),
            }
    return rows


def image_to_scene(x: float, y: float, z: float, width: int, height: int) -> list[float]:
    aspect = width / height
    sx = (x - 0.5) * 2.0 * aspect
    sy = (0.5 - y) * 2.0
    sz = -z * 1.8
    return [round(sx, 5), round(sy, 5), round(sz, 5)]


def ball_to_scene(
    ball: dict[str, float | str | None] | None,
    width: int,
    height: int,
    radius_min: float,
    radius_max: float,
) -> dict[str, float | str | list[float] | None]:
    if ball is None:
        return {"position": None, "radius": None, "visibility": "missing", "visible_fraction": 0.0}
    x = ball.get("x")
    y = ball.get("y")
    if not isinstance(x, float) or not isinstance(y, float) or not np.isfinite([x, y]).all():
        return {"position": None, "radius": None, "visibility": ball.get("visibility", "missing"), "visible_fraction": 0.0}

    radius = ball.get("radius")
    radius_value = radius if isinstance(radius, float) and np.isfinite(radius) else radius_min
    span = max(1e-6, radius_max - radius_min)
    depth_proxy = ((radius_value - radius_min) / span - 0.5) * 0.8
    sx = (x / width - 0.5) * 2.0 * (width / height)
    sy = (0.5 - y / height) * 2.0
    return {
        "position": [round(float(sx), 5), round(float(sy), 5), round(float(depth_proxy), 5)],
        "radius": round(float(radius_value), 5),
        "visibility": ball.get("visibility", ""),
        "visible_fraction": ball.get("visible_fraction", 0.0),
    }


def relpath(path: Path, base: Path) -> str:
    return str(path.resolve().relative_to(base.resolve())).replace("\\", "/")


def main() -> int:
    args = parse_args()
    project_root = Path.cwd()
    meta = video_meta(args.video)
    width = int(meta["width"])
    height = int(meta["height"])
    ball_rows = load_ball(args.ball_csv)
    keypoint_rows = load_keypoints(args.keypoints_csv)

    radii = [
        row["radius"]
        for row in ball_rows.values()
        if isinstance(row.get("radius"), float) and np.isfinite(row["radius"])
    ]
    radius_min = float(min(radii)) if radii else 1.0
    radius_max = float(max(radii)) if radii else radius_min + 1.0

    frames = []
    frame_count = int(meta["frames"])
    for frame_idx in range(frame_count):
        kp_frame = frame_idx + args.keypoint_frame_offset
        raw_points = keypoint_rows.get(kp_frame, [])
        scene_points = []
        for point in raw_points:
            x, y, z = point
            if x is None or y is None or z is None:
                scene_points.append(None)
            else:
                scene_points.append(image_to_scene(x, y, z, width, height))
        frames.append(
            {
                "frame": frame_idx,
                "time": frame_idx / float(meta["fps"]),
                "keypointFrame": kp_frame,
                "skeleton": scene_points,
                "ball": ball_to_scene(ball_rows.get(frame_idx), width, height, radius_min, radius_max),
            }
        )

    payload = {
        "source": {
            "video": relpath(args.video, project_root),
            "overlayVideo": relpath(args.overlay_video, project_root),
            "ballCsv": relpath(args.ball_csv, project_root),
            "keypointsCsv": relpath(args.keypoints_csv, project_root),
        },
        "meta": meta,
        "alignment": {
            "keypointFrameOffset": args.keypoint_frame_offset,
            "note": "video frame_idx + keypointFrameOffset == keypoint CSV Frame",
        },
        "connections": POSE_CONNECTIONS,
        "frames": frames,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(args.output)
    print(f"frames={len(frames)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
