from __future__ import annotations

import argparse
import os
from pathlib import Path

from dribble_hoi.scripts.sam3_ball_trajectory import build_predictor, process_video


def env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return int(value)


def parse_args() -> argparse.Namespace:
    default_task_index = env_int("SLURM_ARRAY_TASK_ID", 0)
    default_task_count = env_int("TASK_COUNT", env_int("SLURM_ARRAY_TASK_COUNT", 1))

    parser = argparse.ArgumentParser(description="Extract SAM3 ball trajectories from a video manifest chunk.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--input-root", type=Path, default=Path("data/henu/extracted/Subjects1000/subjects1000"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/sam3_ball_trajectory_all"))
    parser.add_argument("--task-index", type=int, default=default_task_index)
    parser.add_argument("--task-count", type=int, default=default_task_count)
    parser.add_argument("--prompt", default="basketball")
    parser.add_argument("--prompt-frame", type=int, default=0)
    parser.add_argument("--min-area", type=float, default=12.0)
    parser.add_argument("--max-area-frac", type=float, default=0.04)
    parser.add_argument("--checkpoint-path", type=Path)
    parser.add_argument("--bpe-path", type=Path)
    parser.add_argument("--failure-log", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--fail-on-error", action="store_true")
    return parser.parse_args()


def read_manifest(path: Path) -> list[Path]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            rows.append(Path(line))
    return rows


def output_path_for(video_rel: Path, output_root: Path) -> Path:
    if len(video_rel.parts) < 3:
        raise ValueError(f"Expected subject/action/video.mp4 relative path, got {video_rel}")
    subject = video_rel.parts[0]
    return output_root / subject / video_rel.with_suffix(".csv").name


def main() -> int:
    args = parse_args()
    if args.task_count <= 0:
        raise ValueError("--task-count must be positive")
    if args.task_index < 0 or args.task_index >= args.task_count:
        raise ValueError("--task-index must be in [0, task_count)")

    videos = read_manifest(args.manifest)
    selected = [rel for idx, rel in enumerate(videos) if idx % args.task_count == args.task_index]
    print(
        f"manifest={args.manifest} total={len(videos)} "
        f"task={args.task_index}/{args.task_count} selected={len(selected)}",
        flush=True,
    )
    if not selected:
        return 0

    predictor = build_predictor(args.checkpoint_path, args.bpe_path)
    failures: list[str] = []

    for idx, video_rel in enumerate(selected, start=1):
        video_path = args.input_root / video_rel
        output_csv = output_path_for(video_rel, args.output_root)
        if output_csv.exists() and output_csv.stat().st_size > 0 and not args.overwrite:
            print(f"[{idx}/{len(selected)}] skip {output_csv}", flush=True)
            continue
        try:
            print(f"[{idx}/{len(selected)}] {video_path}", flush=True)
            process_video(
                predictor,
                video_path,
                output_csv,
                args.prompt,
                args.prompt_frame,
                args.min_area,
                args.max_area_frac,
            )
        except Exception as exc:  # noqa: BLE001 - keep large array jobs moving.
            message = f"{video_rel}\t{type(exc).__name__}: {exc}"
            print(f"ERROR {message}", flush=True)
            failures.append(message)

    if args.failure_log is not None:
        args.failure_log.parent.mkdir(parents=True, exist_ok=True)
        args.failure_log.write_text("\n".join(failures) + ("\n" if failures else ""), encoding="utf-8")

    print(f"done task={args.task_index} failures={len(failures)}", flush=True)
    return 1 if failures and args.fail_on_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
