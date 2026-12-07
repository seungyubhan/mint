#!/usr/bin/env bash
# DMC-11: 11 tasks x 5 seeds for one algorithm (sac_mint or sac).
# Usage: scripts/dmc11.sh sac_mint [extra key=value overrides]
set -euo pipefail
algo=${1:?usage: $0 <sac_mint|sac> [overrides]}; shift
tasks=(cartpole-swingup_sparse pendulum-swingup finger-turn_easy finger-turn_hard hopper-stand
       hopper-hop walker-walk walker-run cheetah-run acrobot-swingup fish-swim)
for task in "${tasks[@]}"; do
  for seed in 0 1 2 3 4; do
    python -m mint.train --config "configs/dmc11/${algo}.yaml" env="dmc:${task}" seed="${seed}" "$@"
  done
done
