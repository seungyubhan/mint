"""Environment construction from a spec string.

dmc:<domain>-<task>   DeepMind Control via shimmy, flattened observations
gym:<id>              any Gymnasium id, e.g. gym:Hopper-v4
atari:<Game>          ALE/<Game>-v5 with the Atari 100k / Dopamine protocol
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np


def make_env(spec: str, seed: int, max_episode_steps: int | None = None, train: bool = True):
    kind, _, name = spec.partition(":")
    if kind == "dmc":
        import shimmy  # noqa: F401  (registers dm_control/* ids)

        domain, task = name.split("-", 1)
        env = gym.make(f"dm_control/{domain}-{task}-v0")
        env = gym.wrappers.FlattenObservation(env)
        env = gym.wrappers.TimeLimit(env, max_episode_steps=max_episode_steps or 1000)
    elif kind == "gym":
        env = gym.make(name, max_episode_steps=max_episode_steps)
    elif kind == "atari":
        env = make_atari(name, train=train)
    else:
        raise ValueError(f"unknown env spec {spec!r}; expected dmc:, gym: or atari:")
    env.reset(seed=seed)
    env.action_space.seed(seed)
    return env


def uniform_log_density(action_space) -> float:
    """log density of the uniform distribution over a Box (the warm-up policy)."""
    extent = np.asarray(action_space.high, np.float64) - np.asarray(action_space.low, np.float64)
    return float(-np.log(extent).sum())


# ----------------------------------------------------------------------------
# Atari
# ----------------------------------------------------------------------------


class NoopReset(gym.Wrapper):
    """Up to `noop_max` no-op actions after every reset."""

    def __init__(self, env, noop_max: int = 30):
        super().__init__(env)
        assert env.unwrapped.get_action_meanings()[0] == "NOOP"
        self.noop_max = noop_max

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        for _ in range(self.unwrapped.np_random.integers(1, self.noop_max + 1)):
            obs, _, terminated, truncated, info = self.env.step(0)
            if terminated or truncated:
                obs, info = self.env.reset(**kwargs)
        return obs, info


class EpisodicLife(gym.Wrapper):
    """A life loss ends the episode (terminated=True); the game resets only when it is over.

    `info["game_over"]` tells whether the game itself ended.
    """

    def __init__(self, env):
        super().__init__(env)
        self.lives = 0
        self.game_over = True

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.game_over = terminated or truncated
        lives = self.env.unwrapped.ale.lives()
        if 0 < lives < self.lives:
            terminated = True
        self.lives = lives
        info["game_over"] = self.game_over
        return obs, reward, terminated, truncated, info

    def reset(self, **kwargs):
        if self.game_over:
            obs, info = self.env.reset(**kwargs)
        else:
            obs, _, terminated, truncated, info = self.env.step(0)
            if terminated or truncated:
                obs, info = self.env.reset(**kwargs)
        self.lives = self.env.unwrapped.ale.lives()
        return obs, info


class ClipReward(gym.RewardWrapper):
    def reward(self, reward):
        return float(np.sign(reward))


def make_atari(game: str, train: bool, max_episode_steps: int = 27_000):
    """No sticky actions, no-op starts, no FIRE on reset, frame skip 4 with max-pool,
    84x84 grayscale. Training adds life loss = terminal and reward clipping.
    Frame stacking is done by the runner and the replay."""
    import ale_py

    gym.register_envs(ale_py)
    env = gym.make(f"ALE/{game}-v5", frameskip=1, repeat_action_probability=0.0)
    env = NoopReset(env, noop_max=30)
    if train:
        env = EpisodicLife(env)
    env = gym.wrappers.AtariPreprocessing(
        env, noop_max=0, frame_skip=4, screen_size=84, grayscale_obs=True, scale_obs=False
    )
    if train:
        env = ClipReward(env)
    return gym.wrappers.TimeLimit(env, max_episode_steps=max_episode_steps)
