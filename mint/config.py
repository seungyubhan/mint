"""Run configuration: a YAML file plus `key=value` command-line overrides."""

from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml


class _Loader(yaml.SafeLoader):
    """SafeLoader that also reads `3e-4` (no decimal point) as a float."""


_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(
        r"^[-+]?(?:[0-9][0-9_]*\.[0-9_]*(?:[eE][-+]?[0-9]+)?|[0-9][0-9_]*[eE][-+]?[0-9]+"
        r"|\.[0-9_]+(?:[eE][-+]?[0-9]+)?|\.(?:inf|Inf|INF)|\.(?:nan|NaN|NAN))$"
    ),
    list("-+0123456789."),
)


def _yaml(text: str):
    return yaml.load(text, Loader=_Loader)


@dataclass
class RunConfig:
    algo: str = "sac_mint"  # sac | sac_mint | td3 | td3_mint | drq | drq_mint
    env: str = "dmc:cheetah-run"  # see mint.envs
    seed: int = 0
    device: str = "cuda"
    num_iterations: int = 50
    training_steps: int = 10_000  # env steps per iteration
    initial_random_steps: int = 10_000  # uniform-random actions first (continuous control)
    max_episode_steps: int = 1000  # continuous control only
    eval_episodes: int = 10
    final_eval_episodes: int | None = None  # Atari: episodes in the last evaluation
    buffer_capacity: int = 1_000_000
    out_dir: str = "runs"
    overwrite: bool = False  # allow writing into an existing run directory
    torch_threads: int = 1  # CPU threads for torch; keeps parallel runs from oversubscribing
    agent: dict = field(default_factory=dict)  # fields of the agent's config dataclass


def _set(d: dict, dotted: str, value) -> None:
    *parents, leaf = dotted.split(".")
    for p in parents:
        d = d.setdefault(p, {})
    d[leaf] = value


def load_config(path: str | None, overrides: list[str]) -> RunConfig:
    """Load `path` (YAML) and apply overrides such as `seed=1` or `agent.lambda_=0.7`."""
    raw = _yaml(Path(path).read_text()) if path else {}
    raw = raw or {}
    for item in overrides:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"override {item!r} is not key=value")
        _set(raw, key, _yaml(value))
    known = {f.name for f in dataclasses.fields(RunConfig)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    return RunConfig(**raw)


def build_agent_config(config_cls, values: dict):
    known = {f.name for f in dataclasses.fields(config_cls)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"unknown {config_cls.__name__} keys: {sorted(unknown)}")
    return config_cls(**values)
