from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate HENU keypoint CSVs enriched with SAM3 ball columns.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--keypoint-root", type=Path, default=Path("data/henu/extracted/key_points_csv/key_points_csv"))
    parser.add_argument("--ball-root", type=Path, default=Path("outputs/sam3_ball_trajectory_all"))
    parser.add_argument("--output-root", type=Path, default=Path("data/henu/withbasketball"))
    parser.add_argument("--report", type=Path, default=Path("outputs/sam3_ball_trajectory_all/validation_report.txt"))
    parser.add_argument("--fail-on-error", action="store_true")
    return parser.parse_args()


def read_manifest(path: Path) -> list[Path]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            rows.append(Path(line))
    return rows


def keypoint_path(video_rel: Path, root: Path) -> Path:
    return root / video_rel.parts[0] / video_rel.with_suffix(".csv").name


def ball_path(video_rel: Path, root: Path) -> Path:
    subject = video_rel.parts[0]
    action = video_rel.parts[1] if len(video_rel.parts) > 2 else ""
    stem_csv = video_rel.with_suffix(".csv").name
    candidates = [
        root / subject / stem_csv,
        root / subject / action / stem_csv,
        root / action / stem_csv,
    ]
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


def output_path(video_rel: Path, root: Path) -> Path:
    return root / video_rel.parts[0] / video_rel.with_suffix(".csv").name


def csv_row_count(path: Path) -> int:
    with path.open(newline="") as f:
        return sum(1 for _ in csv.DictReader(f))


def ball_visibility(path: Path) -> Counter[str]:
    counts: Counter[str] = Counter()
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            counts[row.get("visibility", "")] += 1
    return counts


def main() -> int:
    args = parse_args()
    rows = read_manifest(args.manifest)
    missing_keypoints: list[str] = []
    missing_ball: list[str] = []
    missing_output: list[str] = []
    row_mismatch: list[str] = []
    visibility: Counter[str] = Counter()

    for video_rel in rows:
        kp = keypoint_path(video_rel, args.keypoint_root)
        ball = ball_path(video_rel, args.ball_root)
        out = output_path(video_rel, args.output_root)
        if not kp.exists():
            missing_keypoints.append(str(kp))
            continue
        if not ball.exists():
            missing_ball.append(str(ball))
            continue
        if not out.exists():
            missing_output.append(str(out))
            continue
        kp_rows = csv_row_count(kp)
        out_rows = csv_row_count(out)
        if kp_rows != out_rows:
            row_mismatch.append(f"{out}\tkeypoint_rows={kp_rows}\toutput_rows={out_rows}")
        visibility.update(ball_visibility(ball))

    lines = [
        f"manifest_count={len(rows)}",
        f"missing_keypoints={len(missing_keypoints)}",
        f"missing_ball={len(missing_ball)}",
        f"missing_output={len(missing_output)}",
        f"row_mismatch={len(row_mismatch)}",
        f"visibility={dict(visibility)}",
        "",
    ]
    for title, items in (
        ("missing_keypoints", missing_keypoints),
        ("missing_ball", missing_ball),
        ("missing_output", missing_output),
        ("row_mismatch", row_mismatch),
    ):
        if items:
            lines.append(f"[{title}]")
            lines.extend(items[:200])
            if len(items) > 200:
                lines.append(f"... {len(items) - 200} more")
            lines.append("")

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:6]))
    print(f"report={args.report}")

    has_errors = bool(missing_keypoints or missing_ball or missing_output or row_mismatch)
    return 1 if has_errors and args.fail_on_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
