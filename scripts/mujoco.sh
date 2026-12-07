#!/usr/bin/env bash
# MuJoCo: 5 tasks x 5 seeds for one algorithm (sac_mint, sac, td3_mint or td3).
# Usage: scripts/mujoco.sh td3_mint [extra key=value overrides]
set -euo pipefail
algo=${1:?usage: $0 <sac_mint|sac|td3_mint|td3> [overrides]}; shift
for task in Hopper-v4 Walker2d-v4 HalfCheetah-v4 Ant-v4 Humanoid-v4; do
  for seed in 0 1 2 3 4; do
    python -m mint.train --config "configs/mujoco/${algo}.yaml" env="gym:${task}" seed="${seed}" "$@"
  done
done
