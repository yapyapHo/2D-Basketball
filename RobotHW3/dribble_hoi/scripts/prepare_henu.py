from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from tqdm import tqdm


REPO_ID = "Henu-Software/Henu-MultiSubjects"
KEYPOINT_ARCHIVE = "data/key_points_csv.rar"
VIDEO_ARCHIVE = "data/Subjects1000.rar"

FLOAT_RE = re.compile(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?")

BLAZEPOSE_EDGES = [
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
    (25, 27),
    (27, 29),
    (27, 31),
    (29, 31),
    (24, 26),
    (26, 28),
    (28, 30),
    (28, 32),
    (30, 32),
]


def normalize_argv(argv: list[str]) -> list[str]:
    return [arg.replace("—", "--").replace("–", "--") if arg.startswith(("—", "–")) else arg for arg in argv]


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download HENU MultiSubjects and overlay BlazePose keypoints.")
    parser.add_argument("--all", action="store_true", help="Run download, extract, and overlay.")
    parser.add_argument("--download", action="store_true", help="Download required Hugging Face archives.")
    parser.add_argument("--extract", action="store_true", help="Extract downloaded archives.")
    parser.add_argument("--overlay", action="store_true", help="Create skeleton overlay videos.")
    parser.add_argument("--repo-id", default=REPO_ID)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/henu/raw"))
    parser.add_argument("--extract-dir", type=Path, default=Path("data/henu/extracted"))
    parser.add_argument("--overlay-dir", type=Path, default=Path("outputs/henu_overlay"))
    parser.add_argument("--max-videos", type=int, default=3, help="Number of matched CSV/video pairs to render.")
    parser.add_argument("--max-frames", type=int, default=300, help="Frames per overlay video. Use 0 for full videos.")
    parser.add_argument("--force", action="store_true", help="Overwrite extracted/output files.")
    parser.add_argument("--draw-indices", action="store_true", help="Draw BlazePose keypoint indices.")
    args = parser.parse_args(normalize_argv(argv))

    if args.all or not (args.download or args.extract or args.overlay):
        args.download = True
        args.extract = True
        args.overlay = True

    return args


def archive_local_path(raw_dir: Path, filename: str) -> Path:
    return raw_dir / filename


def download_archives(args: argparse.Namespace) -> list[Path]:
    args.raw_dir.mkdir(parents=True, exist_ok=True)
    downloaded = []
    token = os.getenv("HF_TOKEN") or True
    for filename in (KEYPOINT_ARCHIVE, VIDEO_ARCHIVE):
        print(f"[download] {filename}")
        path = hf_hub_download(
            repo_id=args.repo_id,
            repo_type="dataset",
            filename=filename,
            local_dir=args.raw_dir,
            token=token,
        )
        downloaded.append(Path(path))
    return downloaded


def find_archive_tool() -> tuple[str, list[str]]:
    for tool in ("unar", "7z", "bsdtar", "unrar"):
        path = shutil.which(tool)
        if path:
            return tool, [path]
    raise RuntimeError("No RAR extractor found. Install one of: unar, 7z, bsdtar, unrar.")


def extract_archive(archive: Path, dest: Path, force: bool) -> None:
    if dest.exists() and any(dest.iterdir()) and not force:
        print(f"[extract] skip existing {dest}")
        return

    dest.mkdir(parents=True, exist_ok=True)
    tool, base_cmd = find_archive_tool()
    print(f"[extract] {archive} -> {dest} ({tool})")

    if tool == "unar":
        cmd = base_cmd + ["-force-overwrite" if force else "-skip", "-o", str(dest), str(archive)]
    elif tool == "7z":
        cmd = base_cmd + ["x", str(archive), f"-o{dest}", "-y" if force else "-aos"]
    elif tool == "bsdtar":
        cmd = base_cmd + ["-xf", str(archive), "-C", str(dest)]
    else:
        cmd = base_cmd + ["x", "-o+" if force else "-o-", str(archive), str(dest) + os.sep]

    subprocess.run(cmd, check=True)


def extract_archives(args: argparse.Namespace) -> None:
    archives = [
        archive_local_path(args.raw_dir, KEYPOINT_ARCHIVE),
        archive_local_path(args.raw_dir, VIDEO_ARCHIVE),
    ]
    for archive in archives:
        if not archive.exists():
            raise FileNotFoundError(f"Missing archive: {archive}")
        extract_archive(archive, args.extract_dir / archive.stem, args.force)


def normalized_stem(path: Path) -> str:
    return re.sub(r"[^0-9a-z]+", "", path.stem.lower())


def find_pairs(extract_dir: Path) -> list[tuple[Path, Path]]:
    csvs = sorted(extract_dir.rglob("*.csv"))
    videos = sorted(extract_dir.rglob("*.mp4"))
    video_by_stem: dict[str, list[Path]] = {}
    for video in videos:
        video_by_stem.setdefault(normalized_stem(video), []).append(video)

    pairs = []
    for csv_path in csvs:
        candidates = video_by_stem.get(normalized_stem(csv_path), [])
        if candidates:
            pairs.append((csv_path, candidates[0]))
    return pairs


def parse_numbers(value: object) -> list[float]:
    if pd.isna(value):
        return []
    return [float(item) for item in FLOAT_RE.findall(str(value))]


def clean_col(name: object) -> str:
    return re.sub(r"[^0-9a-z]+", "", str(name).lower())


def find_frame_column(df: pd.DataFrame) -> str | None:
    for col in df.columns:
        lowered = str(col).lower()
        if "frame" in lowered and "number" in lowered:
            return str(col)
    for col in df.columns:
        if "frame" in str(col).lower():
            return str(col)
    return None


def axis_column(df: pd.DataFrame, keypoint_idx: int, axis: str) -> str | None:
    compact_to_col = {clean_col(col): str(col) for col in df.columns}
    probes = [
        f"keypoint{keypoint_idx}{axis}",
        f"keypoint{keypoint_idx}{axis}coordinate",
        f"keypoint{keypoint_idx}coord{axis}",
        f"kpt{keypoint_idx}{axis}",
        f"landmark{keypoint_idx}{axis}",
        f"{keypoint_idx}{axis}",
    ]
    for probe in probes:
        if probe in compact_to_col:
            return compact_to_col[probe]
    return None


def packed_column(df: pd.DataFrame, keypoint_idx: int) -> str | None:
    candidates = []
    for col in df.columns:
        compact = clean_col(col)
        if compact == f"keypoint{keypoint_idx}" or compact.startswith(f"keypoint{keypoint_idx}xyz"):
            candidates.append(str(col))
    if candidates:
        return candidates[0]

    prefix = f"keypoint{keypoint_idx}"
    for col in df.columns:
        compact = clean_col(col)
        if compact.startswith(prefix):
            sample = df[col].dropna().head(5)
            if any(len(parse_numbers(value)) >= 3 for value in sample):
                return str(col)
    return None


def load_keypoints(csv_path: Path) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(csv_path)
    frame_col = find_frame_column(df)
    if frame_col:
        frame_numbers = pd.to_numeric(df[frame_col], errors="coerce").fillna(-1).astype(int).to_numpy()
    else:
        frame_numbers = np.arange(len(df), dtype=int)

    keypoints = np.full((len(df), 33, 3), np.nan, dtype=np.float32)
    for idx in range(33):
        axis_cols = [axis_column(df, idx, axis) for axis in ("x", "y", "z")]
        if all(axis_cols):
            for axis_idx, col in enumerate(axis_cols):
                keypoints[:, idx, axis_idx] = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float32)
            continue

        packed = packed_column(df, idx)
        if not packed:
            continue

        for row_idx, value in enumerate(df[packed]):
            nums = parse_numbers(value)
            if len(nums) >= 3:
                keypoints[row_idx, idx, :] = nums[:3]

    if np.isnan(keypoints[:, :, :2]).all():
        raise ValueError(f"No keypoint coordinates could be parsed from {csv_path}")

    return frame_numbers, keypoints


def frame_keypoints(frame_idx: int, frame_numbers: np.ndarray, keypoints: np.ndarray) -> np.ndarray | None:
    if len(frame_numbers) == 0:
        return None
    if frame_numbers.min(initial=0) == 1:
        target = frame_idx + 1
    else:
        target = frame_idx
    matches = np.flatnonzero(frame_numbers == target)
    if len(matches):
        return keypoints[int(matches[0])]
    if frame_idx < len(keypoints):
        return keypoints[frame_idx]
    return None


def to_pixels(kpts: np.ndarray, width: int, height: int) -> np.ndarray:
    xy = kpts[:, :2].astype(np.float32).copy()
    finite = np.isfinite(xy).all(axis=1)
    if not finite.any():
        return xy

    finite_xy = xy[finite]
    if np.nanpercentile(np.abs(finite_xy), 95) <= 2.5:
        xy[:, 0] *= width
        xy[:, 1] *= height
    return xy


def draw_keypoints(frame: np.ndarray, kpts: np.ndarray, draw_indices: bool) -> np.ndarray:
    height, width = frame.shape[:2]
    xy = to_pixels(kpts, width, height)
    valid = np.isfinite(xy).all(axis=1)

    for a, b in BLAZEPOSE_EDGES:
        if valid[a] and valid[b]:
            pa = tuple(np.round(xy[a]).astype(int))
            pb = tuple(np.round(xy[b]).astype(int))
            cv2.line(frame, pa, pb, (70, 220, 120), 2, cv2.LINE_AA)

    for idx, point in enumerate(xy):
        if not valid[idx]:
            continue
        center = tuple(np.round(point).astype(int))
        color = (80, 170, 255) if idx % 2 == 0 else (255, 190, 90)
        cv2.circle(frame, center, 4, color, -1, cv2.LINE_AA)
        cv2.circle(frame, center, 5, (20, 20, 20), 1, cv2.LINE_AA)
        if draw_indices:
            cv2.putText(frame, str(idx), (center[0] + 4, center[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


def render_overlay(csv_path: Path, video_path: Path, out_path: Path, max_frames: int, draw_indices: bool) -> None:
    frame_numbers, keypoints = load_keypoints(csv_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if max_frames > 0:
        total = min(total, max_frames) if total > 0 else max_frames

    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not create overlay video: {out_path}")

    pbar = tqdm(total=total if total > 0 else None, desc=f"overlay {video_path.stem}")
    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if max_frames > 0 and frame_idx >= max_frames:
                break

            kpts = frame_keypoints(frame_idx, frame_numbers, keypoints)
            if kpts is not None:
                frame = draw_keypoints(frame, kpts, draw_indices)

            label = f"{video_path.name} | frame {frame_idx}"
            cv2.rectangle(frame, (10, 10), (10 + min(width - 20, 11 * len(label)), 40), (0, 0, 0), -1)
            cv2.putText(frame, label, (18, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            writer.write(frame)
            frame_idx += 1
            pbar.update(1)
    finally:
        pbar.close()
        writer.release()
        cap.release()


def create_overlays(args: argparse.Namespace) -> list[Path]:
    pairs = find_pairs(args.extract_dir)
    if not pairs:
        raise RuntimeError(f"No matching CSV/video stems found under {args.extract_dir}")

    selected = pairs[: args.max_videos] if args.max_videos > 0 else pairs
    outputs = []
    for csv_path, video_path in selected:
        out_path = args.overlay_dir / f"{video_path.stem}_overlay.mp4"
        if out_path.exists() and not args.force:
            print(f"[overlay] skip existing {out_path}")
            outputs.append(out_path)
            continue
        print(f"[overlay] {csv_path.name} + {video_path.name}")
        render_overlay(csv_path, video_path, out_path, args.max_frames, args.draw_indices)
        outputs.append(out_path)
    return outputs


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)

    if args.download:
        download_archives(args)
    if args.extract:
        extract_archives(args)
    if args.overlay:
        outputs = create_overlays(args)
        print("[done] overlay outputs:")
        for output in outputs:
            print(f"  {output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
