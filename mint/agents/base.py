"""Shared agent plumbing: update schedule, soft target updates, diagnostics."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn


@torch.no_grad()
def soft_update(target: nn.Module, source: nn.Module, tau: float) -> None:
    for tp, sp in zip(target.parameters(), source.parameters(), strict=True):
        tp.mul_(1.0 - tau).add_(sp, alpha=tau)


def check_symmetric_box(action_space) -> float:
    """Return the action bound c of a Box [-c, c]^d; other boxes are not supported."""
    high = np.asarray(action_space.high, dtype=np.float64)
    if not (np.allclose(action_space.low, -high) and np.allclose(high, high[0])):
        raise ValueError(f"expected a symmetric box with equal bounds, got {action_space}")
    return float(high[0])


class Agent:
    """Off-policy agent driven by `observe` after every environment step.

    Subclasses set `seq_len` (window length sampled from replay) and implement
    `update(batch)`. `env_steps` counts environment steps seen in training.
    """

    seq_len: int = 1

    def __init__(self, cfg, device: str | torch.device):
        self.cfg = cfg
        self.device = torch.device(device)
        self.env_steps = 0
        self._stats: dict[str, list[float]] = defaultdict(list)

    def observe(self, replay) -> None:
        """Called after each stored transition: `update_every` gradient steps every
        `update_every` env steps once the replay holds more than `update_after` steps."""
        cfg = self.cfg
        if replay.size > cfg.update_after and self.env_steps % cfg.update_every == 0:
            for _ in range(cfg.update_every):
                self.update(replay.sample(cfg.batch_size, self.seq_len))
        self.env_steps += 1

    def update(self, batch) -> None:
        raise NotImplementedError

    def record(self, **values: float) -> None:
        for k, v in values.items():
            self._stats[k].append(float(v))

    def pop_stats(self) -> dict[str, float]:
        out = {k: sum(v) / len(v) for k, v in self._stats.items() if v}
        self._stats.clear()
        return out

    def state_dict(self) -> dict:
        raise NotImplementedError
