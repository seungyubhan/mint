from mint.agents.drq import DrQAgent, DrQConfig, DrQMintAgent, DrQMintConfig
from mint.agents.sac import SACAgent, SACConfig, SACMintAgent, SACMintConfig
from mint.agents.td3 import TD3Agent, TD3Config, TD3MintAgent, TD3MintConfig

# name -> (agent class, config class)
AGENTS = {
    "sac": (SACAgent, SACConfig),
    "sac_mint": (SACMintAgent, SACMintConfig),
    "td3": (TD3Agent, TD3Config),
    "td3_mint": (TD3MintAgent, TD3MintConfig),
    "drq": (DrQAgent, DrQConfig),
    "drq_mint": (DrQMintAgent, DrQMintConfig),
}

__all__ = ["AGENTS"] + [cls.__name__ for pair in AGENTS.values() for cls in pair]
