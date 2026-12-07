"""Ring-buffer replay that samples windows of consecutive transitions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Batch:
    """Windows of L consecutive steps; every field has leading dims (B, L).

    `done` marks terminal steps (no bootstrap). `episode_end` marks the last step of
    every episode, terminal or time limit; the next stored step belongs to a new
    episode. `log_beta` is the behaviour log-density of the stored action.
    """

    obs: torch.Tensor
    action: torch.Tensor
    reward: torch.Tensor
    next_obs: torch.Tensor
    done: torch.Tensor
    episode_end: torch.Tensor
    log_beta: torch.Tensor


class ReplayBuffer:
    """Stores single transitions; `sample` returns windows of `seq_len` steps.

    Windows never cross the write pointer, so every window holds steps that were
    collected consecutively. They may cross episode boundaries; `done` and
    `episode_end` let the learner mask those.
    """

    def __init__(
        self,
        capacity: int,
        obs_shape: tuple[int, ...],
        action_shape: tuple[int, ...],
        obs_dtype=np.float32,
        action_dtype=np.float32,
        device: str | torch.device = "cpu",
    ):
        self.capacity = int(capacity)
        self.device = torch.device(device)
        self.obs = np.zeros((self.capacity, *obs_shape), dtype=obs_dtype)
        self.next_obs = np.zeros((self.capacity, *obs_shape), dtype=obs_dtype)
        self.action = np.zeros((self.capacity, *action_shape), dtype=action_dtype)
        self.reward = np.zeros(self.capacity, dtype=np.float32)
        self.done = np.zeros(self.capacity, dtype=np.float32)
        self.episode_end = np.zeros(self.capacity, dtype=np.float32)
        self.log_beta = np.zeros(self.capacity, dtype=np.float32)
        self.idx = 0
        self.size = 0

    def add(self, obs, action, reward, next_obs, done, episode_end, log_beta=0.0):
        i = self.idx
        self.obs[i] = obs
        self.action[i] = action
        self.reward[i] = reward
        self.next_obs[i] = next_obs
        self.done[i] = float(done)
        self.episode_end[i] = float(episode_end)
        self.log_beta[i] = log_beta
        self.idx = (self.idx + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def _window_indices(self, batch_size: int, seq_len: int, history: int = 0) -> np.ndarray:
        """(B, L) physical indices of windows; `history` extra past steps must exist."""
        n_starts = self.size - seq_len - history + 1
        if n_starts <= 0:
            raise RuntimeError(f"replay holds {self.size} steps, need {seq_len + history}")
        oldest = self.idx if self.size == self.capacity else 0
        starts = np.random.randint(0, n_starts, size=batch_size) + history
        logical = starts[:, None] + np.arange(seq_len)[None, :]
        return (oldest + logical) % self.capacity

    def _tensor(self, x: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(x, device=self.device)

    def sample(self, batch_size: int, seq_len: int = 1) -> Batch:
        idx = self._window_indices(batch_size, seq_len)
        return Batch(
            obs=self._tensor(self.obs[idx]),
            action=self._tensor(self.action[idx]),
            reward=self._tensor(self.reward[idx]),
            next_obs=self._tensor(self.next_obs[idx]),
            done=self._tensor(self.done[idx]),
            episode_end=self._tensor(self.episode_end[idx]),
            log_beta=self._tensor(self.log_beta[idx]),
        )


class FrameStackReplayBuffer(ReplayBuffer):
    """Stores single frames and stacks the last `stack` frames at sampling time.

    Frames from before the start of the current episode are replaced by zeros,
    matching the zero-padded stack the agent acts on at an episode start.
    Observations are returned as (B, L, stack, H, W) uint8.
    """

    def __init__(self, capacity, frame_shape, stack: int = 4, device="cpu"):
        super().__init__(
            capacity, frame_shape, (), obs_dtype=np.uint8, action_dtype=np.int64, device=device
        )
        self.stack = int(stack)

    def sample(self, batch_size: int, seq_len: int = 1) -> Batch:
        W = self.stack
        idx = self._window_indices(batch_size, seq_len, history=W - 1)  # (B, L)
        frame_idx = (idx[..., None] + np.arange(W) - (W - 1)) % self.capacity  # (B, L, W)

        # Stack slot w belongs to an earlier episode iff an episode ended at one of
        # the slots w..W-2.
        ended = self.episode_end[frame_idx[..., :-1]]
        stale = np.flip(np.cumsum(np.flip(ended, -1), -1), -1) > 0
        keep = np.concatenate([~stale, np.ones_like(stale[..., :1])], -1)[..., None, None]

        obs = self.obs[frame_idx] * keep.astype(np.uint8)
        # The next stack is the current one shifted by one frame plus the next frame.
        next_obs = np.concatenate([obs[:, :, 1:], self.next_obs[idx][:, :, None]], axis=2)
        return Batch(
            obs=self._tensor(obs),
            action=self._tensor(self.action[idx]),
            reward=self._tensor(self.reward[idx]),
            next_obs=self._tensor(next_obs),
            done=self._tensor(self.done[idx]),
            episode_end=self._tensor(self.episode_end[idx]),
            log_beta=self._tensor(self.log_beta[idx]),
        )
