#!/usr/bin/env bash
# Atari 100k: 26 games x 5 seeds for one algorithm (drq_mint or drq).
# Usage: scripts/atari100k.sh drq_mint [extra key=value overrides]
set -euo pipefail
algo=${1:?usage: $0 <drq_mint|drq> [overrides]}; shift
games=(Alien Amidar Assault Asterix BankHeist BattleZone Boxing Breakout ChopperCommand CrazyClimber
       DemonAttack Freeway Frostbite Gopher Hero Jamesbond Kangaroo Krull KungFuMaster MsPacman Pong
       PrivateEye Qbert RoadRunner Seaquest UpNDown)
for game in "${games[@]}"; do
  for seed in 0 1 2 3 4; do
    python -m mint.train --config "configs/atari100k/${algo}.yaml" env="atari:${game}" seed="${seed}" "$@"
  done
done
