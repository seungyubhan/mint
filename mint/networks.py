"""Networks: MLP actor-critics for SAC / TD3 and the DrQ(ε) convolutional Q-network."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

LOG_STD_MIN, LOG_STD_MAX = -20.0, 2.0
ATANH_EPS = 1e-6  # keeps atanh finite for actions stored at the action bound


def mlp(sizes, activation=nn.ReLU, output_activation=nn.Identity) -> nn.Sequential:
    layers = []
    for j in range(len(sizes) - 1):
        act = activation if j < len(sizes) - 2 else output_activation
        layers += [nn.Linear(sizes[j], sizes[j + 1]), act()]
    return nn.Sequential(*layers)


class QFunction(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden):
        super().__init__()
        self.q = mlp([obs_dim + act_dim, *hidden, 1])

    def forward(self, obs, act):
        return self.q(torch.cat([obs, act], dim=-1)).squeeze(-1)


class DoubleQ(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden):
        super().__init__()
        self.q1 = QFunction(obs_dim, act_dim, hidden)
        self.q2 = QFunction(obs_dim, act_dim, hidden)

    def forward(self, obs, act):
        return self.q1(obs, act), self.q2(obs, act)

    def min(self, obs, act):
        q1, q2 = self(obs, act)
        return torch.minimum(q1, q2)


def _tanh_log_det(u: torch.Tensor) -> torch.Tensor:
    """log |d tanh(u) / du| summed over action dims, in a numerically stable form."""
    return (2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))).sum(-1)


class SquashedGaussianActor(nn.Module):
    """a = act_limit * tanh(u), u ~ N(μ(s), σ(s)).

    `forward` returns log-densities of the unscaled tanh(u), as SAC does for its entropy
    term. `log_prob` returns the density of the scaled action a, so that it can be
    compared with other densities over the action box (e.g. the uniform warm-up policy).
    """

    def __init__(self, obs_dim, act_dim, hidden, act_limit):
        super().__init__()
        # The trunk ends in a linear layer (no activation) before the μ / log σ heads.
        self.net = mlp([obs_dim, *hidden])
        self.mu = nn.Linear(hidden[-1], act_dim)
        self.log_std = nn.Linear(hidden[-1], act_dim)
        self.act_limit = act_limit

    def _dist(self, obs) -> Normal:
        h = self.net(obs)
        log_std = self.log_std(h).clamp(LOG_STD_MIN, LOG_STD_MAX)
        return Normal(self.mu(h), log_std.exp())

    def forward(self, obs, deterministic: bool = False):
        dist = self._dist(obs)
        u = dist.mean if deterministic else dist.rsample()
        logp = dist.log_prob(u).sum(-1) - _tanh_log_det(u)
        return self.act_limit * torch.tanh(u), logp

    def log_prob(self, obs, action):
        """log π(a|s) of an already squashed action."""
        y = (action / self.act_limit).clamp(-1.0 + ATANH_EPS, 1.0 - ATANH_EPS)
        u = torch.atanh(y)
        logp = self._dist(obs).log_prob(u).sum(-1) - _tanh_log_det(u)
        return logp - action.shape[-1] * math.log(self.act_limit)


class DeterministicActor(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden, act_limit):
        super().__init__()
        self.net = mlp([obs_dim, *hidden, act_dim], output_activation=nn.Tanh)
        self.act_limit = act_limit

    def forward(self, obs):
        return self.act_limit * self.net(obs)


# ----------------------------------------------------------------------------
# DrQ(ε)
# ----------------------------------------------------------------------------


class NatureCNN(nn.Module):
    """Nature DQN encoder with 'SAME' padding (84 -> 21 -> 11 -> 11), as in Dopamine."""

    def __init__(self, in_channels: int = 4, feature_dim: int = 512):
        super().__init__()
        self.conv = nn.Sequential(
            nn.ZeroPad2d((2, 2, 2, 2)),
            nn.Conv2d(in_channels, 32, 8, stride=4),
            nn.ReLU(inplace=True),
            nn.ZeroPad2d((1, 2, 1, 2)),
            nn.Conv2d(32, 64, 4, stride=2),
            nn.ReLU(inplace=True),
            nn.ZeroPad2d((1, 1, 1, 1)),
            nn.Conv2d(64, 64, 3, stride=1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
        )
        self.fc = nn.Sequential(nn.Linear(11 * 11 * 64, feature_dim), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.fc(self.conv(x))


class DuelingQNetwork(nn.Module):
    """Q(s, a) = V(s) + A(s, a) - mean_a A(s, a). Input: float frames in [0, 1]."""

    def __init__(self, in_channels: int, n_actions: int, feature_dim: int = 512):
        super().__init__()
        self.encoder = NatureCNN(in_channels, feature_dim)
        self.v = nn.Linear(feature_dim, 1)
        self.a = nn.Linear(feature_dim, n_actions)
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        """x: (N, C, H, W) or (B, T, C, H, W); returns (..., n_actions)."""
        lead = x.shape[:-3]
        h = self.encoder(x.reshape(-1, *x.shape[-3:]))
        a = self.a(h)
        q = self.v(h) + a - a.mean(-1, keepdim=True)
        return q.reshape(*lead, -1)


def random_shift(x: torch.Tensor, pad: int = 4) -> torch.Tensor:
    """Pad by `pad` (replicate) and crop back at a random offset per sample. x: (B, C, H, W)."""
    B, C, H, W = x.shape
    padded = F.pad(x, (pad, pad, pad, pad), mode="replicate")
    Hp, Wp = H + 2 * pad, W + 2 * pad
    # 2*pad distinct offsets, as in Dopamine's random crop.
    h_off = torch.randint(0, 2 * pad, (B,), device=x.device).float()
    w_off = torch.randint(0, 2 * pad, (B,), device=x.device).float()
    theta = torch.zeros(B, 2, 3, device=x.device, dtype=x.dtype)
    theta[:, 0, 0] = W / Wp
    theta[:, 1, 1] = H / Hp
    theta[:, 0, 2] = (w_off + W / 2.0) / Wp * 2.0 - 1.0
    theta[:, 1, 2] = (h_off + H / 2.0) / Hp * 2.0 - 1.0
    grid = F.affine_grid(theta, size=(B, C, H, W), align_corners=False)
    return F.grid_sample(padded, grid, mode="nearest", padding_mode="zeros", align_corners=False)


def intensity_noise(x: torch.Tensor, scale: float = 0.05, clip: float = 2.0) -> torch.Tensor:
    """Multiply each sample by 1 + scale * clip(N(0, 1), -clip, clip)."""
    r = torch.randn(x.shape[0], device=x.device, dtype=x.dtype).clamp(-clip, clip)
    return x * (1.0 + scale * r).view(-1, *([1] * (x.dim() - 1)))


def drq_augment(x: torch.Tensor, pad: int = 4) -> torch.Tensor:
    return intensity_noise(random_shift(x, pad))
