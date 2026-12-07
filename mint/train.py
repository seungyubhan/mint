"""Train one agent on one task.

    python -m mint.train --config configs/dmc11/sac_mint.yaml env=dmc:hopper-hop seed=0

Writes `config.yaml`, `metrics.jsonl` (one line per iteration) and `agent.pt`
under `<out_dir>/<algo>/<env>/seed<seed>/`.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml

from mint.agents import AGENTS
from mint.config import build_agent_config, load_config
from mint.envs import make_env
from mint.runner import run_atari, run_continuous


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--config", help="YAML run config")
    parser.add_argument("overrides", nargs="*", help="key=value, e.g. seed=1 agent.lambda_=0.7")
    args = parser.parse_args(argv)

    cfg = load_config(args.config, args.overrides)
    if cfg.algo not in AGENTS:
        raise ValueError(f"unknown algo {cfg.algo!r}; choose from {sorted(AGENTS)}")
    agent_cls, agent_cfg_cls = AGENTS[cfg.algo]
    agent_cfg = build_agent_config(agent_cfg_cls, cfg.agent)
    device = cfg.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA is not available; running on CPU", flush=True)
        device = "cpu"

    run_dir = Path(cfg.out_dir) / cfg.algo / cfg.env.replace(":", "_") / f"seed{cfg.seed}"
    if (run_dir / "metrics.jsonl").exists() and not cfg.overwrite:
        raise FileExistsError(f"{run_dir} already has results; pass overwrite=true to replace")
    run_dir.mkdir(parents=True, exist_ok=True)
    resolved = {**dataclasses.asdict(cfg), "agent": dataclasses.asdict(agent_cfg)}
    (run_dir / "config.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False))

    set_seed(cfg.seed)
    torch.set_num_threads(cfg.torch_threads)
    is_atari = cfg.env.startswith("atari:")
    probe = make_env(cfg.env, cfg.seed, cfg.max_episode_steps, train=True)
    agent = agent_cls(probe.observation_space, probe.action_space, agent_cfg, device=device)
    probe.close()

    metrics = (run_dir / "metrics.jsonl").open("w")

    def log(stats: dict) -> None:
        metrics.write(json.dumps(stats) + "\n")
        metrics.flush()
        print(
            f"[{cfg.algo} {cfg.env} s{cfg.seed}] it {stats['iteration']:3d} "
            f"steps {stats['env_steps']:8d}  eval_return {stats['eval_return']:9.2f}",
            flush=True,
        )

    (run_atari if is_atari else run_continuous)(cfg, agent, log)
    metrics.close()
    torch.save(agent.state_dict(), run_dir / "agent.pt")


if __name__ == "__main__":
    main()
