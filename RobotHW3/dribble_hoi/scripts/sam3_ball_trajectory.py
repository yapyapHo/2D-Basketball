from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def normalize_argv(argv: list[str]) -> list[str]:
    return [arg.replace("—", "--").replace("–", "--") if arg.startswith(("—", "–")) else arg for arg in argv]


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract basketball 2D trajectory from SAM3 video masks without rendering videos."
    )
    parser.add_argument("--input-root", type=Path, default=Path("data/henu/extracted/Subjects1000/subjects1000"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/sam3_ball_trajectory"))
    parser.add_argument("--prompt", default="basketball")
    parser.add_argument("--prompt-frame", type=int, default=0)
    parser.add_argument("--max-videos", type=int, default=0, help="0 means all videos.")
    parser.add_argument("--min-area", type=float, default=12.0)
    parser.add_argument("--max-area-frac", type=float, default=0.04)
    parser.add_argument("--checkpoint-path", type=Path, help="Optional local SAM3 checkpoint path.")
    parser.add_argument("--bpe-path", type=Path, help="Optional local BPE tokenizer path.")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(normalize_argv(argv))


def to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def video_info(video_path: Path) -> tuple[int, int, float, int]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    return width, height, fps, frames


def fit_circle(points: np.ndarray) -> tuple[float, float, float, float] | None:
    if len(points) < 8:
        return None
    x = points[:, 0].astype(np.float64)
    y = points[:, 1].astype(np.float64)
    a = np.column_stack([2 * x, 2 * y, np.ones_like(x)])
    b = x * x + y * y
    try:
        cx, cy, c = np.linalg.lstsq(a, b, rcond=None)[0]
    except np.linalg.LinAlgError:
        return None
    r2 = c + cx * cx + cy * cy
    if r2 <= 0:
        return None
    r = math.sqrt(r2)
    residual = np.sqrt((x - cx) ** 2 + (y - cy) ** 2) - r
    return float(cx), float(cy), float(r), float(np.mean(np.abs(residual)))


def mask_measurement(mask: np.ndarray) -> dict[str, float | str]:
    mask = mask.astype(bool)
    area = float(mask.sum())
    if area <= 0:
        return {
            "cx": math.nan,
            "cy": math.nan,
            "radius": math.nan,
            "area": 0.0,
            "bbox_x": math.nan,
            "bbox_y": math.nan,
            "bbox_w": math.nan,
            "bbox_h": math.nan,
            "roundness": math.nan,
            "center_method": "missing",
        }

    ys, xs = np.nonzero(mask)
    bbox_x0, bbox_x1 = float(xs.min()), float(xs.max())
    bbox_y0, bbox_y1 = float(ys.min()), float(ys.max())
    bbox_w = bbox_x1 - bbox_x0 + 1.0
    bbox_h = bbox_y1 - bbox_y0 + 1.0

    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    perimeter = float(sum(cv2.arcLength(c, True) for c in contours))
    roundness = float(4 * math.pi * area / (perimeter * perimeter)) if perimeter > 0 else math.nan

    contour_points = np.vstack([c.reshape(-1, 2) for c in contours]) if contours else np.empty((0, 2))
    circle = fit_circle(contour_points)
    centroid_x = float(xs.mean())
    centroid_y = float(ys.mean())

    if circle is not None:
        cx, cy, radius, residual = circle
        max_residual = max(2.0, 0.2 * radius)
        if residual <= max_residual and radius > 0:
            method = "circle_fit"
        else:
            cx, cy = centroid_x, centroid_y
            radius = math.sqrt(area / math.pi)
            method = "centroid"
    else:
        cx, cy = centroid_x, centroid_y
        radius = math.sqrt(area / math.pi)
        method = "centroid"

    return {
        "cx": float(cx),
        "cy": float(cy),
        "radius": float(radius),
        "area": area,
        "bbox_x": bbox_x0,
        "bbox_y": bbox_y0,
        "bbox_w": bbox_w,
        "bbox_h": bbox_h,
        "roundness": roundness,
        "center_method": method,
    }


class ConstantVelocityTracker:
    def __init__(self) -> None:
        self.x: np.ndarray | None = None
        self.last_frame: int | None = None

    def predict(self, frame_idx: int) -> tuple[float, float]:
        if self.x is None or self.last_frame is None:
            return math.nan, math.nan
        dt = max(1, frame_idx - self.last_frame)
        return float(self.x[0] + self.x[2] * dt), float(self.x[1] + self.x[3] * dt)

    def update(self, frame_idx: int, cx: float, cy: float, alpha: float = 0.65) -> tuple[float, float]:
        if not np.isfinite([cx, cy]).all():
            px, py = self.predict(frame_idx)
            if self.x is not None and np.isfinite([px, py]).all():
                self.x[0], self.x[1] = px, py
                self.last_frame = frame_idx
            return px, py

        if self.x is None or self.last_frame is None:
            self.x = np.array([cx, cy, 0.0, 0.0], dtype=np.float64)
            self.last_frame = frame_idx
            return cx, cy

        dt = max(1, frame_idx - self.last_frame)
        px, py = self.predict(frame_idx)
        vx = (cx - self.x[0]) / dt
        vy = (cy - self.x[1]) / dt
        self.x[0] = alpha * cx + (1 - alpha) * px
        self.x[1] = alpha * cy + (1 - alpha) * py
        self.x[2] = alpha * vx + (1 - alpha) * self.x[2]
        self.x[3] = alpha * vy + (1 - alpha) * self.x[3]
        self.last_frame = frame_idx
        return float(self.x[0]), float(self.x[1])


def choose_instance(
    outputs: dict[str, Any],
    width: int,
    height: int,
    frame_idx: int,
    tracker: ConstantVelocityTracker,
    min_area: float,
    max_area_frac: float,
) -> tuple[int | None, dict[str, Any] | None]:
    masks = to_numpy(outputs.get("out_binary_masks", []))
    if masks.size == 0:
        return None, None
    scores = to_numpy(outputs.get("out_probs", np.ones((len(masks),), dtype=np.float32))).reshape(-1)
    obj_ids = to_numpy(outputs.get("out_obj_ids", np.arange(len(masks)))).reshape(-1)

    max_area = width * height * max_area_frac
    candidates = []
    pred = tracker.predict(frame_idx)
    for idx, mask in enumerate(masks):
        stats = mask_measurement(mask)
        area = float(stats["area"])
        if area < min_area or area > max_area:
            continue
        bbox_w = float(stats["bbox_w"])
        bbox_h = float(stats["bbox_h"])
        aspect = bbox_w / bbox_h if bbox_h > 0 else 99.0
        roundness = float(stats["roundness"]) if np.isfinite(stats["roundness"]) else 0.0
        score = float(scores[idx]) if idx < len(scores) else 1.0
        shape_score = max(0.0, 1.0 - abs(math.log(max(aspect, 1e-6))))
        if np.isfinite(pred).all() and np.isfinite([stats["cx"], stats["cy"]]).all():
            dist = math.hypot(float(stats["cx"]) - pred[0], float(stats["cy"]) - pred[1])
            motion_score = math.exp(-dist / 80.0)
        else:
            motion_score = 0.5
        total = 0.45 * score + 0.25 * roundness + 0.20 * shape_score + 0.10 * motion_score
        candidates.append((total, int(obj_ids[idx]), idx, stats))

    if not candidates:
        return None, None
    candidates.sort(reverse=True, key=lambda item: item[0])
    total, obj_id, idx, stats = candidates[0]
    stats["sam_score"] = float(scores[idx]) if idx < len(scores) else math.nan
    stats["selection_score"] = float(total)
    return obj_id, stats


def build_predictor(checkpoint_path: Path | None = None, bpe_path: Path | None = None):
    try:
        from sam3.model_builder import build_sam3_video_predictor
    except ImportError as exc:
        raise RuntimeError(
            "SAM3 is not importable. Install it first, e.g. `pip install -e third_party/sam3` "
            "inside a Python 3.12+ CUDA/PyTorch environment."
        ) from exc
    kwargs: dict[str, str | bool] = {}
    if checkpoint_path is not None:
        kwargs["checkpoint_path"] = str(checkpoint_path)
        kwargs["load_from_HF"] = False
    if bpe_path is not None:
        kwargs["bpe_path"] = str(bpe_path)
    return build_sam3_video_predictor(**kwargs)


def process_video(
    predictor: Any,
    video_path: Path,
    output_csv: Path,
    prompt: str,
    prompt_frame: int,
    min_area: float,
    max_area_frac: float,
) -> None:
    width, height, fps, frame_count = video_info(video_path)
    response = predictor.handle_request(
        request=dict(type="start_session", resource_path=str(video_path))
    )
    session_id = response["session_id"]
    predictor.handle_request(
        request=dict(type="add_prompt", session_id=session_id, frame_index=prompt_frame, text=prompt)
    )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    tracker = ConstantVelocityTracker()
    expected_area: float | None = None

    fieldnames = [
        "video",
        "frame_idx",
        "timestamp",
        "obj_id",
        "cx_2d",
        "cy_2d",
        "radius_px",
        "area_px",
        "visible_fraction",
        "sam_score",
        "selection_score",
        "bbox_x",
        "bbox_y",
        "bbox_w",
        "bbox_h",
        "roundness",
        "center_method",
        "visibility",
    ]
    with output_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for response in predictor.handle_stream_request(
            request=dict(type="propagate_in_video", session_id=session_id)
        ):
            frame_idx = int(response["frame_index"])
            obj_id, stats = choose_instance(
                response["outputs"],
                width,
                height,
                frame_idx,
                tracker,
                min_area,
                max_area_frac,
            )
            if stats is None:
                px, py = tracker.update(frame_idx, math.nan, math.nan)
                writer.writerow(
                    {
                        "video": str(video_path),
                        "frame_idx": frame_idx,
                        "timestamp": frame_idx / fps,
                        "obj_id": "",
                        "cx_2d": px,
                        "cy_2d": py,
                        "radius_px": "",
                        "area_px": 0,
                        "visible_fraction": 0,
                        "sam_score": "",
                        "selection_score": "",
                        "bbox_x": "",
                        "bbox_y": "",
                        "bbox_w": "",
                        "bbox_h": "",
                        "roundness": "",
                        "center_method": "prediction",
                        "visibility": "invisible_predicted",
                    }
                )
                continue

            area = float(stats["area"])
            if expected_area is None or area > expected_area:
                expected_area = area
            else:
                expected_area = 0.98 * expected_area + 0.02 * area
            visible_fraction = min(1.0, area / expected_area) if expected_area and expected_area > 0 else 1.0
            alpha = 0.75 if visible_fraction >= 0.65 else 0.35
            cx, cy = tracker.update(frame_idx, float(stats["cx"]), float(stats["cy"]), alpha=alpha)
            visibility = "visible" if visible_fraction >= 0.65 else "partial_occlusion"

            writer.writerow(
                {
                    "video": str(video_path),
                    "frame_idx": frame_idx,
                    "timestamp": frame_idx / fps,
                    "obj_id": obj_id,
                    "cx_2d": cx,
                    "cy_2d": cy,
                    "radius_px": stats["radius"],
                    "area_px": area,
                    "visible_fraction": visible_fraction,
                    "sam_score": stats.get("sam_score", ""),
                    "selection_score": stats.get("selection_score", ""),
                    "bbox_x": stats["bbox_x"],
                    "bbox_y": stats["bbox_y"],
                    "bbox_w": stats["bbox_w"],
                    "bbox_h": stats["bbox_h"],
                    "roundness": stats["roundness"],
                    "center_method": stats["center_method"],
                    "visibility": visibility,
                }
            )

    predictor.handle_request(request=dict(type="close_session", session_id=session_id))
    if frame_count and output_csv.stat().st_size == 0:
        raise RuntimeError(f"No rows written for {video_path}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    videos = sorted(args.input_root.rglob("*.mp4"))
    if args.max_videos > 0:
        videos = videos[: args.max_videos]
    if not videos:
        raise RuntimeError(f"No videos found under {args.input_root}")

    predictor = build_predictor(args.checkpoint_path, args.bpe_path)
    for idx, video_path in enumerate(videos, start=1):
        rel = video_path.relative_to(args.input_root)
        output_csv = args.output_root / rel.with_suffix(".csv")
        if output_csv.exists() and not args.overwrite:
            print(f"[{idx}/{len(videos)}] skip {output_csv}")
            continue
        print(f"[{idx}/{len(videos)}] {video_path}")
        process_video(
            predictor,
            video_path,
            output_csv,
            args.prompt,
            args.prompt_frame,
            args.min_area,
            args.max_area_frac,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
