from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path

import cv2
import numpy as np


BALL_FIELDS = [
    "Ball_X",
    "Ball_Y",
    "Ball_Z",
    "Ball_X_px",
    "Ball_Y_px",
    "Ball_Radius_px",
    "Ball_Area_px",
    "Ball_Visible_Fraction",
    "Ball_Visibility",
    "Ball_Center_Method",
    "Ball_Frame_Idx",
    "Ball_Timestamp",
    "Ball_SAM_Score",
    "Ball_Selection_Score",
    "Ball_BBox_X_px",
    "Ball_BBox_Y_px",
    "Ball_BBox_W_px",
    "Ball_BBox_H_px",
    "Ball_Z_Method",
]


def env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return int(value)


def parse_args() -> argparse.Namespace:
    default_task_index = env_int("SLURM_ARRAY_TASK_ID", 0)
    default_task_count = env_int("TASK_COUNT", env_int("SLURM_ARRAY_TASK_COUNT", 1))

    parser = argparse.ArgumentParser(description="Append SAM3 ball columns to HENU keypoint CSV files.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, default=Path("data/henu/extracted/Subjects1000/subjects1000"))
    parser.add_argument("--keypoint-root", type=Path, default=Path("data/henu/extracted/key_points_csv/key_points_csv"))
    parser.add_argument("--ball-root", type=Path, default=Path("outputs/sam3_ball_trajectory_all"))
    parser.add_argument("--output-root", type=Path, default=Path("data/henu/withbasketball"))
    parser.add_argument("--task-index", type=int, default=default_task_index)
    parser.add_argument("--task-count", type=int, default=default_task_count)
    parser.add_argument(
        "--keypoint-frame-offset",
        type=int,
        default=1,
        help="Keypoint CSV Frame value matching video frame_idx 0.",
    )
    parser.add_argument("--failure-log", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--fail-on-error", action="store_true")
    return parser.parse_args()


def parse_float(value: str | None) -> float:
    if value is None or value == "":
        return math.nan
    try:
        return float(value)
    except ValueError:
        return math.nan


def format_float(value: float, digits: int = 8) -> str:
    if not np.isfinite(value):
        return ""
    return f"{value:.{digits}f}".rstrip("0").rstrip(".")


def read_manifest(path: Path) -> list[Path]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            rows.append(Path(line))
    return rows


def selected_manifest_rows(rows: list[Path], task_index: int, task_count: int) -> list[Path]:
    return [rel for idx, rel in enumerate(rows) if idx % task_count == task_index]


def keypoint_path_for(video_rel: Path, keypoint_root: Path) -> Path:
    subject = video_rel.parts[0]
    return keypoint_root / subject / video_rel.with_suffix(".csv").name


def output_path_for(video_rel: Path, output_root: Path) -> Path:
    subject = video_rel.parts[0]
    return output_root / subject / video_rel.with_suffix(".csv").name


def ball_path_for(video_rel: Path, ball_root: Path) -> Path:
    subject = video_rel.parts[0]
    action = video_rel.parts[1] if len(video_rel.parts) > 2 else ""
    stem_csv = video_rel.with_suffix(".csv").name
    candidates = [
        ball_root / subject / stem_csv,
        ball_root / subject / action / stem_csv,
        ball_root / action / stem_csv,
    ]
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


def video_info(path: Path) -> tuple[int, int, float, int]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    return width, height, fps, frames


def load_ball_rows(path: Path) -> tuple[dict[int, dict[str, str]], dict[int, float]]:
    rows: dict[int, dict[str, str]] = {}
    radii: list[float] = []
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            frame_idx = int(row["frame_idx"])
            rows[frame_idx] = row
            radius = parse_float(row.get("radius_px"))
            if np.isfinite(radius):
                radii.append(radius)

    z_proxy: dict[int, float] = {}
    if radii:
        radii_array = np.asarray(radii, dtype=np.float64)
        median = float(np.nanmedian(radii_array))
        lo = float(np.nanpercentile(radii_array, 5))
        hi = float(np.nanpercentile(radii_array, 95))
        span = max(hi - lo, 1e-6)
        for frame_idx, row in rows.items():
            radius = parse_float(row.get("radius_px"))
            if np.isfinite(radius):
                z_proxy[frame_idx] = float(np.clip((radius - median) / span, -1.0, 1.0))
    return rows, z_proxy


def empty_ball_values() -> dict[str, str]:
    return {field: "" for field in BALL_FIELDS}


def ball_values(
    row: dict[str, str] | None,
    frame_idx: int,
    z_proxy: float,
    width: int,
    height: int,
) -> dict[str, str]:
    values = empty_ball_values()
    if row is None:
        return values

    cx = parse_float(row.get("cx_2d"))
    cy = parse_float(row.get("cy_2d"))
    radius = parse_float(row.get("radius_px"))
    area = parse_float(row.get("area_px"))
    visible_fraction = parse_float(row.get("visible_fraction"))

    values.update(
        {
            "Ball_X": format_float(cx / width) if np.isfinite(cx) and width > 0 else "",
            "Ball_Y": format_float(cy / height) if np.isfinite(cy) and height > 0 else "",
            "Ball_Z": format_float(z_proxy) if np.isfinite(z_proxy) else "",
            "Ball_X_px": format_float(cx, 4),
            "Ball_Y_px": format_float(cy, 4),
            "Ball_Radius_px": format_float(radius, 4),
            "Ball_Area_px": format_float(area, 4),
            "Ball_Visible_Fraction": format_float(visible_fraction, 6),
            "Ball_Visibility": row.get("visibility", ""),
            "Ball_Center_Method": row.get("center_method", ""),
            "Ball_Frame_Idx": str(frame_idx),
            "Ball_Timestamp": row.get("timestamp", ""),
            "Ball_SAM_Score": row.get("sam_score", ""),
            "Ball_Selection_Score": row.get("selection_score", ""),
            "Ball_BBox_X_px": row.get("bbox_x", ""),
            "Ball_BBox_Y_px": row.get("bbox_y", ""),
            "Ball_BBox_W_px": row.get("bbox_w", ""),
            "Ball_BBox_H_px": row.get("bbox_h", ""),
            "Ball_Z_Method": "radius_relative_proxy" if np.isfinite(z_proxy) else "",
        }
    )
    return values


def append_one(
    video_rel: Path,
    video_root: Path,
    keypoint_root: Path,
    ball_root: Path,
    output_root: Path,
    keypoint_frame_offset: int,
    overwrite: bool,
) -> None:
    keypoint_path = keypoint_path_for(video_rel, keypoint_root)
    ball_path = ball_path_for(video_rel, ball_root)
    output_path = output_path_for(video_rel, output_root)
    if output_path.exists() and output_path.stat().st_size > 0 and not overwrite:
        return
    if not keypoint_path.exists():
        raise FileNotFoundError(f"Missing keypoint CSV: {keypoint_path}")
    if not ball_path.exists():
        raise FileNotFoundError(f"Missing ball CSV: {ball_path}")

    width, height, _, _ = video_info(video_root / video_rel)
    ball_rows, z_proxy = load_ball_rows(ball_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with keypoint_path.open(newline="") as src, output_path.open("w", newline="") as dst:
        reader = csv.DictReader(src)
        if reader.fieldnames is None:
            raise RuntimeError(f"Missing header in {keypoint_path}")
        fieldnames = list(reader.fieldnames) + BALL_FIELDS
        writer = csv.DictWriter(dst, fieldnames=fieldnames)
        writer.writeheader()
        for keypoint_row in reader:
            frame = parse_float(keypoint_row.get("Frame"))
            ball_frame_idx = int(round(frame)) - keypoint_frame_offset if np.isfinite(frame) else -1
            ball_row = ball_rows.get(ball_frame_idx)
            merged = dict(keypoint_row)
            merged.update(
                ball_values(
                    ball_row,
                    ball_frame_idx,
                    z_proxy.get(ball_frame_idx, math.nan),
                    width,
                    height,
                )
            )
            writer.writerow(merged)


def main() -> int:
    args = parse_args()
    if args.task_count <= 0:
        raise ValueError("--task-count must be positive")
    if args.task_index < 0 or args.task_index >= args.task_count:
        raise ValueError("--task-index must be in [0, task_count)")

    rows = read_manifest(args.manifest)
    selected = selected_manifest_rows(rows, args.task_index, args.task_count)
    print(
        f"append manifest={args.manifest} total={len(rows)} "
        f"task={args.task_index}/{args.task_count} selected={len(selected)}",
        flush=True,
    )

    failures: list[str] = []
    for idx, video_rel in enumerate(selected, start=1):
        try:
            append_one(
                video_rel,
                args.video_root,
                args.keypoint_root,
                args.ball_root,
                args.output_root,
                args.keypoint_frame_offset,
                args.overwrite,
            )
            print(f"[{idx}/{len(selected)}] wrote {output_path_for(video_rel, args.output_root)}", flush=True)
        except Exception as exc:  # noqa: BLE001 - collect all missing/corrupt cases.
            message = f"{video_rel}\t{type(exc).__name__}: {exc}"
            print(f"ERROR {message}", flush=True)
            failures.append(message)

    if args.failure_log is not None:
        args.failure_log.parent.mkdir(parents=True, exist_ok=True)
        args.failure_log.write_text("\n".join(failures) + ("\n" if failures else ""), encoding="utf-8")

    print(f"append done task={args.task_index} failures={len(failures)}", flush=True)
    return 1 if failures and args.fail_on_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
