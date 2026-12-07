from pathlib import Path

import pytest

from mint.agents import AGENTS
from mint.config import build_agent_config, load_config

CONFIGS = sorted(Path(__file__).parents[1].joinpath("configs").rglob("*.yaml"))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_shipped_configs_load(path):
    cfg = load_config(str(path), [])
    build_agent_config(AGENTS[cfg.algo][1], cfg.agent)


def test_overrides():
    cfg = load_config(None, ["seed=3", "agent.lambda_=0.5", "agent.k_max=null"])
    assert cfg.seed == 3 and cfg.agent == {"lambda_": 0.5, "k_max": None}


def test_unknown_keys_rejected():
    with pytest.raises(ValueError):
        load_config(None, ["sed=3"])
    with pytest.raises(ValueError):
        build_agent_config(AGENTS["sac_mint"][1], {"lamda": 0.9})


def test_scientific_notation_is_float():
    cfg = load_config(None, ["agent.actor_lr=3e-4", "agent.lambda_=1e0"])
    assert cfg.agent == {"actor_lr": 3e-4, "lambda_": 1.0}
