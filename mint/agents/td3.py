"""TD3 and TD3-MINT."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
from torch.distributions import Normal

from mint.agents.base import Agent, check_symmetric_box, soft_update
from mint.networks import DeterministicActor, DoubleQ
from mint.replay import Batch
from mint.targets import mint_backup, sample_trace


def clipped_gaussian_log_prob(action, mean, std, low, high, noise_clip=None):
    """log-probability of `action` under a = clip(mean + clip(ε, -c, c), low, high),
    ε ~ N(0, std²), per dimension and summed.

    Inside the bounds this is the Gaussian log-density, restricted to mean ± c when the
    noise is clipped (the atoms the noise clip puts at mean ± c have probability zero
    under any law without them, so they are scored -inf). At a bound it is the log of
    the probability mass the action clip puts there. Two laws evaluated at the same
    action use the same kind of term in each dimension, so their ratio is well defined.
    `mean` is assumed to lie inside [low, high].
    """
    z_hi = (high - mean) / std
    z_lo = (low - mean) / std
    log_mass_hi = torch.special.log_ndtr(-z_hi)  # P(mean + ε >= high)
    log_mass_lo = torch.special.log_ndtr(z_lo)  # P(mean + ε <= low)
    log_dens = Normal(mean, std).log_prob(action)
    neg_inf = torch.full_like(log_dens, float("-inf"))
    if noise_clip is not None:
        # The clipped noise reaches a bound only if the bound is within c of the mean.
        log_mass_hi = torch.where(high - mean > noise_clip, neg_inf, log_mass_hi)
        log_mass_lo = torch.where(mean - low > noise_clip, neg_inf, log_mass_lo)
        log_dens = torch.where((action - mean).abs() < noise_clip, log_dens, neg_inf)
    out = torch.where(
        action >= high, log_mass_hi, torch.where(action <= low, log_mass_lo, log_dens)
    )
    return out.sum(-1)


@dataclass
class TD3Config:
    gamma: float = 0.99
    tau: float = 0.005
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    hidden_dims: tuple[int, ...] = (256, 256)
    batch_size: int = 256
    update_after: int = 1000
    update_every: int = 1
    act_noise: float = 0.1  # std of the Gaussian exploration noise
    target_noise: float = 0.2  # std of the target policy smoothing noise
    noise_clip: float = 0.5
    policy_delay: int = 2


@dataclass
class TD3MintConfig(TD3Config):
    lambda_: float = 0.9
    update_horizon: int = 10
    k_max: int | None = 5


class TD3Agent(Agent):
    """TD3: clipped double Q, target policy smoothing, delayed actor updates."""

    def __init__(self, obs_space, action_space, cfg: TD3Config, device="cuda"):
        super().__init__(cfg, device)
        obs_dim, act_dim = obs_space.shape[0], action_space.shape[0]
        hidden = tuple(cfg.hidden_dims)
        self.act_low = torch.as_tensor(action_space.low, device=self.device, dtype=torch.float32)
        self.act_high = torch.as_tensor(action_space.high, device=self.device, dtype=torch.float32)
        self.act_limit = check_symmetric_box(action_space)
        self.act_std = cfg.act_noise
        self.target_std = cfg.target_noise
        self.actor = DeterministicActor(obs_dim, act_dim, hidden, self.act_limit)
        self.critic = DoubleQ(obs_dim, act_dim, hidden)
        self.actor.to(self.device)
        self.critic.to(self.device)
        self.actor_target = copy.deepcopy(self.actor).requires_grad_(False)
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.critic_lr)
        self.num_updates = 0

    # ---- acting ----------------------------------------------------------------

    def _obs(self, obs) -> torch.Tensor:
        return torch.as_tensor(obs, device=self.device, dtype=torch.float32)

    @torch.no_grad()
    def act(self, obs, deterministic: bool = False) -> np.ndarray:
        mu = self.actor(self._obs(obs))
        if not deterministic:
            mu = mu + self.act_std * torch.randn_like(mu)
        return torch.max(torch.min(mu, self.act_high), self.act_low).cpu().numpy()

    @torch.no_grad()
    def behavior_log_prob(self, obs, action) -> float:
        """log β(a|s) of the exploration law a = clip(μ(s) + ε, low, high), ε ~ N(0, σ_act²)."""
        a = torch.as_tensor(action, device=self.device, dtype=torch.float32)
        mu = self.actor(self._obs(obs))
        return float(clipped_gaussian_log_prob(a, mu, self.act_std, self.act_low, self.act_high))

    def _smoothed_target_action(self, obs) -> torch.Tensor:
        mu = self.actor_target(obs)
        clip = self.cfg.noise_clip
        noise = (self.target_std * torch.randn_like(mu)).clamp(-clip, clip)
        return torch.max(torch.min(mu + noise, self.act_high), self.act_low)

    # ---- learning --------------------------------------------------------------

    def critic_target_value(self, batch: Batch) -> torch.Tensor:
        obs2, r, d = batch.next_obs[:, 0], batch.reward[:, 0], batch.done[:, 0]
        v2 = self.critic_target.min(obs2, self._smoothed_target_action(obs2))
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
        self.record(critic_loss=critic_loss.item(), q=q1.mean().item())

        self.num_updates += 1
        if self.num_updates % self.cfg.policy_delay == 0:
            self.critic.requires_grad_(False)
            actor_loss = -self.critic.q1(obs, self.actor(obs)).mean()
            self.actor_opt.zero_grad()
            actor_loss.backward()
            self.actor_opt.step()
            self.critic.requires_grad_(True)
            soft_update(self.actor_target, self.actor, self.cfg.tau)
            soft_update(self.critic_target, self.critic, self.cfg.tau)
            self.record(actor_loss=actor_loss.item())

    def state_dict(self) -> dict:
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "actor_target": self.actor_target.state_dict(),
            "critic_target": self.critic_target.state_dict(),
        }


class TD3MintAgent(TD3Agent):
    """TD3 whose critic regresses onto the MINT truncated multi-step target.

    π is the smoothed target-action law used by the TD3 bootstrap,
    a = clip(μ_targ(s) + clip(ε, -c, c)), ε ~ N(0, σ_targ²), and β is the stored law of
    the exploration action, a = clip(μ(s) + ε), ε ~ N(0, σ_act²). Both account for the
    probability mass that clipping puts on the action bounds.
    """

    def __init__(self, obs_space, action_space, cfg: TD3MintConfig, device="cuda"):
        super().__init__(obs_space, action_space, cfg, device)
        if cfg.k_max is not None and cfg.k_max < 1:
            raise ValueError(f"k_max must be >= 1 or None, got {cfg.k_max}")
        self.seq_len = int(cfg.update_horizon)

    def critic_target_value(self, batch: Batch) -> torch.Tensor:
        cfg = self.cfg
        obs, action, next_obs = batch.obs, batch.action, batch.next_obs

        log_pi = clipped_gaussian_log_prob(
            action,
            self.actor_target(obs),
            self.target_std,
            self.act_low,
            self.act_high,
            noise_clip=cfg.noise_clip,
        )
        trace, p_hat = sample_trace(log_pi, batch.log_beta, batch.episode_end, cfg.k_max)

        v_next = self.critic_target.min(next_obs, self._smoothed_target_action(next_obs))
        q_next = self.critic_target.min(next_obs[:, :-1], action[:, 1:])

        target = mint_backup(
            batch.reward, batch.done, trace, v_next, q_next, cfg.gamma, cfg.lambda_
        )
        self.record(k_hat=trace.sum(1).mean().item(), p_hat=p_hat[:, 1:].mean().item())
        return target
