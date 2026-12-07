"""DrQ(ε) and DrQ(ε)-MINT for Atari 100k.

DrQ(ε): Double DQN with a dueling Nature CNN, random-shift + intensity
augmentation, an n-step target and ε-greedy exploration (Dopamine DrQ_eps.gin).
DrQ(ε)-MINT changes only the critic target.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from mint.agents.base import Agent
from mint.networks import DuelingQNetwork, drq_augment
from mint.replay import Batch

FRAME_STACK = 4  # observations are the last 4 frames


@dataclass
class DrQConfig:
    gamma: float = 0.99
    lr: float = 1e-4
    adam_eps: float = 1.5e-4
    batch_size: int = 32
    update_horizon: int = 10  # n of the n-step target
    update_after: int = 1600
    update_every: int = 1
    target_update_period: int = 1  # hard target copy every this many env steps
    eps_start: float = 1.0
    eps_end: float = 0.01
    eps_decay_steps: int = 5000
    eps_warmup_steps: int = 1600  # ε stays at eps_start this long before decaying
    eps_eval: float = 0.001
    aug_pad: int = 4


@dataclass
class DrQMintConfig(DrQConfig):
    lambda_: float = 0.9
    target_clamp: float = 100.0  # clamp the target to [-c, c]; <= 0 disables
    gap_correction: bool = False  # keep the V(s_t) - Q(s_t, a_t) terms (see DrQMintAgent)


class DrQAgent(Agent):
    def __init__(self, obs_space, action_space, cfg: DrQConfig, device="cuda"):
        super().__init__(cfg, device)
        self.n_actions = int(action_space.n)
        self.q = DuelingQNetwork(FRAME_STACK, self.n_actions).to(self.device)
        self.q_target = copy.deepcopy(self.q).requires_grad_(False)
        self.opt = torch.optim.Adam(self.q.parameters(), lr=cfg.lr, eps=cfg.adam_eps)
        self.seq_len = int(cfg.update_horizon)

    # ---- acting ----------------------------------------------------------------

    def epsilon(self) -> float:
        cfg = self.cfg
        t = max(0, self.env_steps - cfg.eps_warmup_steps)
        frac = min(1.0, t / cfg.eps_decay_steps) if cfg.eps_decay_steps > 0 else 1.0
        return cfg.eps_start + frac * (cfg.eps_end - cfg.eps_start)

    @torch.no_grad()
    def greedy(self, obs) -> int:
        x = torch.as_tensor(obs, device=self.device).float().div(255.0).unsqueeze(0)
        return int(self.q(x).argmax(-1).item())

    def act(self, obs, eps: float) -> int:
        if np.random.rand() < eps:
            return int(np.random.randint(self.n_actions))
        return self.greedy(obs)

    # ---- learning --------------------------------------------------------------

    def augment(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float().div(255.0)
        return drq_augment(x, self.cfg.aug_pad) if self.cfg.aug_pad > 0 else x

    def observe(self, replay) -> None:
        cfg = self.cfg
        if replay.size > cfg.update_after and self.env_steps % cfg.update_every == 0:
            self.update(replay.sample(cfg.batch_size, self.seq_len))
            if self.env_steps % cfg.target_update_period == 0:
                self.q_target.load_state_dict(self.q.state_dict())
        self.env_steps += 1

    def compute_target(self, batch: Batch) -> torch.Tensor:
        """n-step Double DQN target, bootstrapping from s_L = next_obs[:, -1]."""
        r, d = batch.reward, batch.done
        B, L = r.shape
        gamma = self.cfg.gamma
        s_last = self.augment(batch.next_obs[:, -1])
        ones = torch.ones(B, 1, device=r.device)
        alive = torch.cumprod(torch.cat([ones, 1.0 - d[:, :-1]], 1), 1)
        disc = gamma ** torch.arange(L, device=r.device, dtype=r.dtype)
        a_star = self.q(s_last).argmax(-1, keepdim=True)
        v_last = self.q_target(s_last).gather(-1, a_star).squeeze(-1)
        boot = gamma**L * torch.prod(1.0 - d, 1) * v_last
        return (disc * alive * r).sum(1) + boot

    def update(self, batch: Batch) -> None:
        q_sa = self.q(self.augment(batch.obs[:, 0])).gather(-1, batch.action[:, :1]).squeeze(-1)
        with torch.no_grad():
            target = self.compute_target(batch)
        loss = F.smooth_l1_loss(q_sa, target)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        self.record(loss=loss.item(), q=q_sa.mean().item(), target=target.mean().item())

    def state_dict(self) -> dict:
        return {"q": self.q.state_dict(), "q_target": self.q_target.state_dict()}


class DrQMintAgent(DrQAgent):
    """DrQ(ε) with the MINT target.

    The target policy is greedy w.r.t. the target network, so π(a_t|s_t) is 1 for the
    greedy action and 0 otherwise. Then p̂_t = 1 - min(1, π/β) is 0 when the stored
    action is greedy and 1 otherwise, whatever β is: the trace runs until the first
    t >= 1 whose stored action is greedy, and β need not be stored.

        w_t    = (γλ)^t c_t m_t
        δ_t    = r_t + γ(1 - d_t) V(s_{t+1}) - Q(s_t, a_t)
        target = Q(s_0, a_0) + Σ_t w_t δ_t                     (gap_correction=True)
        target = r_0 + γ(1 - d_0) V(s_1)
                 + Σ_{t>=1} w_t (r_t + γ(1 - d_t) V(s_{t+1}) - V(s_t))   (default)

    V(s) = Q_target(s, argmax_a Q(s, a)) (Double DQN), while the trace tests the stored
    action against argmax_a Q_target(s, a), the target policy itself. The default drops the gap
    terms V(s_t) - Q(s_t, a_t), leaving a λ-weighted sum of n-step returns truncated
    at the trace end; this is the variant used for Atari 100k. Each state of the
    window is augmented once and evaluated once.
    """

    def compute_target(self, batch: Batch) -> torch.Tensor:
        cfg = self.cfg
        obs, action, r, d = batch.obs, batch.action, batch.reward, batch.done
        B, L = action.shape
        gamma, lam = cfg.gamma, cfg.lambda_

        # s_0..s_L; next_obs[t] equals obs[t+1] wherever step t+1 is in the same episode.
        states = torch.cat([obs, batch.next_obs[:, -1:]], 1)
        states = self.augment(states.reshape(B * (L + 1), *states.shape[2:]))
        states = states.reshape(B, L + 1, *states.shape[1:])
        q_t = self.q_target(states)  # (B, L+1, A)
        a_star = self.q(states).argmax(-1)
        v = q_t.gather(-1, a_star.unsqueeze(-1)).squeeze(-1)  # V(s_0..s_L)
        q_at = q_t[:, :L].gather(-1, action.unsqueeze(-1)).squeeze(-1)

        greedy = action == q_t[:, :L].argmax(-1)
        ones = torch.ones(B, 1, device=r.device, dtype=r.dtype)
        trace = torch.cumprod(torch.cat([ones, (~greedy[:, 1:]).to(r.dtype)], 1), 1)
        alive = torch.cumprod(torch.cat([ones, 1.0 - d[:, :-1]], 1), 1)
        w = (gamma * lam) ** torch.arange(L, device=r.device, dtype=r.dtype) * trace * alive

        delta = r + gamma * (1.0 - d) * v[:, 1:] - q_at
        target = q_at[:, 0] + (w * delta).sum(1)
        if not cfg.gap_correction:
            target = target - (w[:, 1:] * (v[:, 1:L] - q_at[:, 1:])).sum(1)
        if cfg.target_clamp > 0:
            target = target.clamp(-cfg.target_clamp, cfg.target_clamp)

        self.record(
            trace_len=(trace * alive).sum(1).mean().item(),
            greedy_match=greedy.float().mean().item(),
        )
        return target
