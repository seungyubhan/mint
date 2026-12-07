"""SAC and SAC-MINT."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch

from mint.agents.base import Agent, check_symmetric_box, soft_update
from mint.networks import DoubleQ, SquashedGaussianActor
from mint.replay import Batch
from mint.targets import mint_backup, sample_trace


@dataclass
class SACConfig:
    gamma: float = 0.99
    tau: float = 0.005
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    hidden_dims: tuple[int, ...] = (256, 256)
    batch_size: int = 256
    update_after: int = 1000
    update_every: int = 1
    alpha: float = 0.2  # entropy temperature (initial value if auto_alpha)
    auto_alpha: bool = False
    alpha_lr: float = 3e-4
    target_entropy: float | None = None  # None: -action_dim


@dataclass
class SACMintConfig(SACConfig):
    lambda_: float = 0.9
    update_horizon: int = 10  # length L of the sampled window
    k_max: int | None = 5  # cap on the adaptive horizon; None: capped by L only


class SACAgent(Agent):
    """Soft actor-critic with clipped double Q and a 1-step target."""

    def __init__(self, obs_space, action_space, cfg: SACConfig, device="cuda"):
        super().__init__(cfg, device)
        obs_dim, act_dim = obs_space.shape[0], action_space.shape[0]
        hidden = tuple(cfg.hidden_dims)
        self.actor = SquashedGaussianActor(
            obs_dim, act_dim, hidden, check_symmetric_box(action_space)
        )
        self.critic = DoubleQ(obs_dim, act_dim, hidden)
        self.actor.to(self.device)
        self.critic.to(self.device)
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.critic_lr)

        self.log_alpha = torch.tensor(float(np.log(cfg.alpha)), device=self.device)
        if cfg.auto_alpha:
            self.log_alpha.requires_grad_(True)
            self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=cfg.alpha_lr)
            te = cfg.target_entropy
            self.target_entropy = -float(act_dim) if te is None else float(te)

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.detach().exp()

    # ---- acting ----------------------------------------------------------------

    def _obs(self, obs) -> torch.Tensor:
        return torch.as_tensor(obs, device=self.device, dtype=torch.float32)

    @torch.no_grad()
    def act(self, obs, deterministic: bool = False) -> np.ndarray:
        action, _ = self.actor(self._obs(obs), deterministic=deterministic)
        return action.cpu().numpy()

    @torch.no_grad()
    def behavior_log_prob(self, obs, action) -> float:
        """log β(a|s) of the policy that collected `action` (the current actor)."""
        a = torch.as_tensor(action, device=self.device, dtype=torch.float32)
        return float(self.actor.log_prob(self._obs(obs), a))

    # ---- learning --------------------------------------------------------------

    def critic_target_value(self, batch: Batch) -> torch.Tensor:
        obs2, r, d = batch.next_obs[:, 0], batch.reward[:, 0], batch.done[:, 0]
        a2, logp2 = self.actor(obs2)
        v2 = self.critic_target.min(obs2, a2) - self.alpha * logp2
        return r + self.cfg.gamma * (1.0 - d) * v2

    def update(self, batch: Batch) -> None:
        obs, action = batch.obs[:, 0], batch.action[:, 0]
        with torch.no_grad():
            target = self.critic_target_value(batch)
        q1, q2 = self.critic(obs, action)
        critic_loss = ((q1 - target) ** 2).mean() + ((q2 - target) ** 2).mean()
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        self.critic.requires_grad_(False)
        a, logp = self.actor(obs)
        actor_loss = (self.alpha * logp - self.critic.min(obs, a)).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()
        self.critic.requires_grad_(True)

        if self.cfg.auto_alpha:
            alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
            self.alpha_opt.zero_grad()
            alpha_loss.backward()
            self.alpha_opt.step()

        soft_update(self.critic_target, self.critic, self.cfg.tau)
        self.record(
            critic_loss=critic_loss.item(),
            actor_loss=actor_loss.item(),
            q=q1.mean().item(),
            alpha=self.alpha.item(),
            logp=logp.mean().item(),
        )

    def state_dict(self) -> dict:
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
        }


class SACMintAgent(SACAgent):
    """SAC whose critic regresses onto the MINT truncated multi-step target.

    π is the current actor; β is the stored density of the policy that collected
    each action. The actor and temperature updates are those of SAC, on s_0.
    """

    def __init__(self, obs_space, action_space, cfg: SACMintConfig, device="cuda"):
        super().__init__(obs_space, action_space, cfg, device)
        if cfg.k_max is not None and cfg.k_max < 1:
            raise ValueError(f"k_max must be >= 1 or None, got {cfg.k_max}")
        self.seq_len = int(cfg.update_horizon)

    def critic_target_value(self, batch: Batch) -> torch.Tensor:
        cfg = self.cfg
        obs, action, next_obs = batch.obs, batch.action, batch.next_obs

        log_pi = self.actor.log_prob(obs, action)  # (B, L)
        trace, p_hat = sample_trace(log_pi, batch.log_beta, batch.episode_end, cfg.k_max)

        a_next, logp_next = self.actor(next_obs)
        v_next = self.critic_target.min(next_obs, a_next) - self.alpha * logp_next  # (B, L)
        q_next = self.critic_target.min(next_obs[:, :-1], action[:, 1:])  # (B, L-1)

        target = mint_backup(
            batch.reward, batch.done, trace, v_next, q_next, cfg.gamma, cfg.lambda_
        )
        self.record(k_hat=trace.sum(1).mean().item(), p_hat=p_hat[:, 1:].mean().item())
        return target
