#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../SkillMimic"

python skillmimic/run.py \
  --task SkillMimicHenuBallPlay \
  --cfg_env skillmimic/data/cfg/skillmimic_henu.yaml \
  --cfg_train skillmimic/data/cfg/train/rlg/skillmimic_henu_small.yaml \
  --num_envs "${NUM_ENVS:-128}" \
  --max_iterations "${MAX_ITERATIONS:-10}" \
  --headless
