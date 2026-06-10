#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  scripts/isaacgym_smoke.sh --isaacgym /path/to/isaacgym [--mode joint|test|dataset|train] [--env NAME]

Modes:
  joint    Run Isaac Gym's joint_monkey.py install check.
  test     Run SkillMimic pretrained policy smoke test, headless, 1 env.
  dataset  Open/play the reference dataset instead of the policy.
  train    Run a tiny headless training smoke test with 1 env and 1 iteration.

Examples:
  scripts/isaacgym_smoke.sh --isaacgym ~/isaacgym --mode joint
  scripts/isaacgym_smoke.sh --isaacgym ~/isaacgym --mode test
  scripts/isaacgym_smoke.sh --isaacgym ~/isaacgym --mode train
EOF
}

ISAACGYM_DIR=""
MODE="test"
ENV_NAME="${CONDA_DEFAULT_ENV:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --isaacgym)
      ISAACGYM_DIR="${2:-}"
      shift 2
      ;;
    --mode)
      MODE="${2:-}"
      shift 2
      ;;
    --env)
      ENV_NAME="${2:-}"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage
      exit 2
      ;;
  esac
done

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "Isaac Gym Preview 4 is intended for Linux with an NVIDIA GPU/CUDA stack."
  echo "Run this script on the Ubuntu/NVIDIA machine where Isaac Gym is installed."
  exit 1
fi

if [[ -z "$ISAACGYM_DIR" ]]; then
  echo "Missing --isaacgym /path/to/isaacgym" >&2
  usage
  exit 2
fi

if [[ ! -d "$ISAACGYM_DIR/python" ]]; then
  echo "Isaac Gym python directory not found: $ISAACGYM_DIR/python" >&2
  exit 2
fi

if [[ -n "$ENV_NAME" ]]; then
  echo "Using conda/env: $ENV_NAME"
fi

python - <<'PY'
import platform
import sys

print("Python:", sys.version.replace("\n", " "))
print("Platform:", platform.platform())
PY

python - <<'PY'
try:
    import torch
    print("Torch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("CUDA device:", torch.cuda.get_device_name(0))
except Exception as exc:
    print("Torch check failed:", repr(exc))
PY

python - <<'PY'
try:
    import isaacgym  # noqa: F401
    print("isaacgym import: ok")
except Exception as exc:
    raise SystemExit(f"isaacgym import failed: {exc!r}")
PY

if [[ "$MODE" == "joint" ]]; then
  cd "$ISAACGYM_DIR/python/examples"
  exec python joint_monkey.py
fi

cd "$(dirname "$0")/../SkillMimic"

COMMON_ARGS=(
  --task SkillMimicBallPlay
  --num_envs 1
  --cfg_env skillmimic/data/cfg/skillmimic.yaml
  --cfg_train skillmimic/data/cfg/train/rlg/skillmimic.yaml
  --motion_file skillmimic/data/motions/BallPlay-M/layup
  --episode_length 140
  --headless
)

case "$MODE" in
  test)
    exec python skillmimic/run.py \
      --test \
      "${COMMON_ARGS[@]}" \
      --checkpoint skillmimic/data/models/mixedskills/nn/skillmimic_llc.pth \
      --state_init 20
    ;;
  dataset)
    exec python skillmimic/run.py \
      --test \
      --play_dataset \
      "${COMMON_ARGS[@]}" \
      --state_init 20
    ;;
  train)
    exec python skillmimic/run.py \
      "${COMMON_ARGS[@]}" \
      --max_iterations 1
    ;;
  *)
    echo "Unknown mode: $MODE" >&2
    usage
    exit 2
    ;;
esac
