<div align="center">

<h1>MINT: Meeting-time Indicators for Truncation in Multi-Step Off-Policy RL</h1>

<h3><a href="https://openreview.net/forum?id=AR4QW2PjBU">Paper</a> &emsp; <a href="https://arxiv.org/abs/2611.24413">arXiv</a> &emsp; <a href="https://seungyubhan.github.io/mint/">Project page</a></h3>

<img src="assets/mint.png" width="85%">

</div>

## Overview

This is the official implementation of MINT (NeurIPS 2026).

Multi-step off-policy methods correct for policy mismatch with products of trace
coefficients, which makes the maximum trace length a sensitive hyper-parameter.
MINT replaces those products with a binary stopping indicator. For a sampled window
starting at (s₀, a₀), it draws

    p̂_t = 1 − min(1, π(a_t|s_t) / β(a_t|s_t)),   Â_t ~ Bernoulli(p̂_t),   K̂ = min(K_max, first t ≥ 1 with Â_t = 0)

and regresses Q(s₀, a₀) onto the λ-return truncated at K̂ (`mint/targets.py`). β is
the probability the collecting policy assigned to the stored action, recorded in the
replay at collection time.

MINT is implemented on three off-policy backbones:

| Agent | Backbone | Benchmarks |
|---|---|---|
| `sac_mint` | SAC | DMControl (DMC-11), MuJoCo |
| `td3_mint` | TD3 | MuJoCo |
| `drq_mint` | DrQ(ε) | Atari 100k |

The backbones (`sac`, `td3`, `drq`) use their usual 1-step / n-step targets and are
included as baselines. Each MINT agent differs from its backbone only in the critic
target.

> [!NOTE]
> The paper's other multi-step baselines (uncorrected n-step, Peng's Q(λ), Retrace)
> and its aggregation scripts are not part of this release.

## Installation

MINT requires Python 3.10+ and is based on PyTorch. Install the extras for the
benchmarks you need: `dmc` (dm_control), `mujoco` (Gymnasium MuJoCo), `atari` (ALE).

```bash
pip install -e '.[dmc,mujoco,atari]'      # or: uv pip install -e '.[dmc,mujoco,atari]'
```

> [!NOTE]
> On a headless machine, set `MUJOCO_GL=egl` for DMControl.

## Usage

The MINT target is in [mint/targets.py](mint/targets.py), and the agents are in
[mint/agents/](mint/agents/) (`sac.py`, `td3.py`, `drq.py`, each with its backbone).
A run is configured by a YAML file in [configs/](configs/) plus `key=value`
overrides; agent fields use the `agent.` prefix.

```bash
# SAC-MINT on DMC hopper-hop
python -m mint.train --config configs/dmc11/sac_mint.yaml env=dmc:hopper-hop seed=0
# TD3-MINT on MuJoCo Walker2d
python -m mint.train --config configs/mujoco/td3_mint.yaml env=gym:Walker2d-v4 seed=0
# DrQ(ε)-MINT on Atari 100k MsPacman
python -m mint.train --config configs/atari100k/drq_mint.yaml env=atari:MsPacman seed=0
# Change MINT hyper-parameters, e.g. λ and the cap (null removes the cap)
python -m mint.train --config configs/dmc11/sac_mint.yaml agent.lambda_=0.7 agent.k_max=null
```

Each run writes `config.yaml`, `metrics.jsonl` (one line per iteration, with
`eval_return` and `env_steps`) and `agent.pt` to `runs/<algo>/<env>/seed<seed>/`.
An existing run directory is not overwritten unless `overwrite=true` is given.
Runs use one CPU thread for torch by default (`torch_threads=`), so several seeds
can share a machine.

| Field | Meaning | DMC-11 | MuJoCo | Atari 100k |
|---|---|---|---|---|
| `lambda_` | trace decay | 0.9 | 0.7 | 0.9 |
| `update_horizon` | length L of the sampled window | 10 | 5 | 10 |
| `k_max` | cap on K̂ (`null`: L) | 10 | 5 | – (L) |
| `target_clamp` | clamp on the DrQ target | – | – | 100 |
| `gap_correction` | keep the V − Q terms in DrQ-MINT | – | – | false |

## Tips for hyperparameter tuning

* MINT is not sensitive to the cap `k_max`: the trace usually stops on its own.
  On Hopper, returns vary little across caps {3, 5, 10, 20}, and on RWRL a tenfold
  larger cap (5 → 50) changes the mean trace length only from 3.9 to 4.8.
  `k_max` of 5–10 with `update_horizon` equal to it is a good default.
* `lambda_` sets the (γλ)ᵗ weights. The paper uses 0.7 on MuJoCo (matching the
  Peng's Q(λ) protocol, not tuned for MINT) and 0.9 on DMC and Atari; on Ant
  smaller λ did better. Start from 0.7–0.9.
* `metrics.jsonl` logs the realised trace: `k_hat` (mean K̂) and `p_hat` for
  SAC/TD3, `trace_len` and `greedy_match` for DrQ. A `k_hat` pinned at `k_max`
  means the cap, not the stopping rule, sets the horizon. This is expected for
  TD3-MINT, whose smoothed target law is wider than the exploration noise.
* MINT needs β of every stored action. If you collect data with your own loop,
  store `log_beta` at collection time (see `behavior_log_prob` in the agents and
  `run_continuous` in [mint/runner.py](mint/runner.py)); do not re-estimate it later.
* For DrQ-style agents that copy the target network every step, keep the defaults
  `gap_correction=false`, `target_clamp=100` and `target_update_period=100`; the
  full TD-error target learned poorly on several Atari games in our experiments.

## Reproducing the main results

| Benchmark | Steps | Evaluation | Seeds |
|---|---|---|---|
| DMC-11 | 500K | 10 episodes every 10K steps | 5 |
| MuJoCo | 1M | 10 episodes every 10K steps | 5 |
| Atari 100k | 100K agent steps (400K frames) | 5 episodes every 10K steps, 100 at the end | 5 |

The scripts below loop over every task and seed of a benchmark, sequentially;
launch single commands from the list to parallelise.

```bash
scripts/dmc11.sh sac_mint        # and: sac
scripts/mujoco.sh td3_mint       # and: td3, sac_mint, sac
scripts/atari100k.sh drq_mint    # and: drq
```

> [!NOTE]
> An iteration runs whole episodes (on Atari, whole games) until it has at least
> `training_steps` env steps, so budgets and evaluation points can overshoot by up
> to one episode or game; `env_steps` in `metrics.jsonl` records the exact count.
> The paper's MuJoCo text evaluates every 1K steps; the configs evaluate every 10K.

<details>
<summary><b>Click to expand the full list of commands</b></summary>

Each command is run for `seed=0` to `seed=4`.

#### SAC-MINT and SAC on DMC-11

```bash
python -m mint.train --config configs/dmc11/sac_mint.yaml env=dmc:cartpole-swingup_sparse seed=0
python -m mint.train --config configs/dmc11/sac_mint.yaml env=dmc:pendulum-swingup seed=0
python -m mint.train --config configs/dmc11/sac_mint.yaml env=dmc:finger-turn_easy seed=0
python -m mint.train --config configs/dmc11/sac_mint.yaml env=dmc:finger-turn_hard seed=0
python -m mint.train --config configs/dmc11/sac_mint.yaml env=dmc:hopper-stand seed=0
python -m mint.train --config configs/dmc11/sac_mint.yaml env=dmc:hopper-hop seed=0
python -m mint.train --config configs/dmc11/sac_mint.yaml env=dmc:walker-walk seed=0
python -m mint.train --config configs/dmc11/sac_mint.yaml env=dmc:walker-run seed=0
python -m mint.train --config configs/dmc11/sac_mint.yaml env=dmc:cheetah-run seed=0
python -m mint.train --config configs/dmc11/sac_mint.yaml env=dmc:acrobot-swingup seed=0
python -m mint.train --config configs/dmc11/sac_mint.yaml env=dmc:fish-swim seed=0
# SAC: same commands with configs/dmc11/sac.yaml
```

#### SAC-MINT, TD3-MINT, SAC and TD3 on MuJoCo

```bash
python -m mint.train --config configs/mujoco/sac_mint.yaml env=gym:Hopper-v4 seed=0
python -m mint.train --config configs/mujoco/sac_mint.yaml env=gym:Walker2d-v4 seed=0
python -m mint.train --config configs/mujoco/sac_mint.yaml env=gym:HalfCheetah-v4 seed=0
python -m mint.train --config configs/mujoco/sac_mint.yaml env=gym:Ant-v4 seed=0
python -m mint.train --config configs/mujoco/sac_mint.yaml env=gym:Humanoid-v4 seed=0
# TD3-MINT, SAC, TD3: same commands with configs/mujoco/{td3_mint,sac,td3}.yaml
```

#### DrQ(ε)-MINT and DrQ(ε) on Atari 100k

```bash
# 26 games: Alien Amidar Assault Asterix BankHeist BattleZone Boxing Breakout ChopperCommand
# CrazyClimber DemonAttack Freeway Frostbite Gopher Hero Jamesbond Kangaroo Krull KungFuMaster
# MsPacman Pong PrivateEye Qbert RoadRunner Seaquest UpNDown
python -m mint.train --config configs/atari100k/drq_mint.yaml env=atari:Alien seed=0
python -m mint.train --config configs/atari100k/drq_mint.yaml env=atari:Amidar seed=0
# ... one command per game; DrQ(ε): configs/atari100k/drq.yaml
```

</details>

## Implementation notes

> [!NOTE]
> **Time limits.** In continuous control, an episode that ends at the time limit is
> not terminal: the target bootstraps from the last state (as in the original TD3
> and SpinningUp), and the trace stops there so that it never continues into the
> next episode. On Atari, life loss and the 27k-step limit are both terminal.

> [!NOTE]
> **TD3-MINT.** π is the smoothed target-action law of the TD3 bootstrap (target
> actor + N(0, 0.2²) noise clipped to ±0.5) and β the exploration law (actor +
> N(0, 0.1²)); both include the probability mass that action clipping puts on the
> bounds. Noise scales are absolute, as in SpinningUp.

> [!NOTE]
> **DrQ(ε)-MINT.** The target policy is greedy, so the trace runs until the first
> stored action that is greedy and β need not be stored. As in the paper, the
> Atari variant drops the intermediate V − Q terms, clamps the target to ±100 and
> copies the target network every 100 steps (DrQ(ε): every step).

- **MuJoCo** runs use the SpinningUp defaults (learning rate 1e-3, batch 100,
  50 updates every 50 steps) with fixed α = 0.2 for SAC, on the Gymnasium `-v4`
  tasks (the paper used `-v2`).
- **DMC-11**: the first 10K steps use uniform-random actions and updates start after
  5K steps; α is tuned automatically.
- **SAC actor**: the hidden trunk ends in a linear layer (no activation before the
  μ / log σ heads), as in the code that produced the paper's results.
- **Atari 100k** uses the DrQ(ε) hyper-parameters of Dopamine (`DrQ_eps.gin`); the
  environment loop is our own and may differ from Dopamine's in details: no sticky
  actions, up to 30 no-op starts, no FIRE on reset, frame skip 4, life loss is
  terminal during training (the game continues with the next life), clipped
  training rewards, zero-padded frame stacks, and training phases that end at a
  game over.

## Code layout

```
mint/
  targets.py        trace sampling and truncated λ-return (continuous control)
  agents/sac.py     SAC, SAC-MINT
  agents/td3.py     TD3, TD3-MINT
  agents/drq.py     DrQ(ε), DrQ(ε)-MINT
  networks.py       MLP actor-critics, dueling Nature CNN, DrQ augmentation
  replay.py         ring buffer sampling windows of consecutive steps (+ frame stacking)
  envs.py           DMC / Gymnasium / Atari 100k environments
  runner.py         training and evaluation loops
  train.py          entry point
configs/            one YAML per (benchmark, algorithm)
scripts/            loops over tasks and seeds
tests/              pip install -e '.[dev]' && pytest
```

## Acknowledgments

The SAC and TD3 settings follow [OpenAI SpinningUp](https://github.com/openai/spinningup)
and the [TD3 reference code](https://github.com/sfujim/TD3); the DrQ(ε)
hyper-parameters follow [Dopamine](https://github.com/google/dopamine).

## Citation

```bibtex
@inproceedings{han2026mint,
  title     = {{MINT}: Meeting-time Indicators for Truncation in Multi-Step Off-Policy {RL}},
  author    = {Han, Seungyub and Cho, Taehyun and Kim, Dohyeong and Lee, Kyungjae and Lee, Jungwoo},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

## License

MIT, see [LICENSE](LICENSE).
