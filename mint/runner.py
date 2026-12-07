"""Training loops. An iteration is a training phase of whole episodes covering at
least `training_steps` env steps, followed by an evaluation phase."""

from __future__ import annotations

import time
from collections import deque

import numpy as np

from mint.agents.drq import FRAME_STACK
from mint.envs import make_env, uniform_log_density
from mint.replay import FrameStackReplayBuffer, ReplayBuffer

EVAL_SEED_OFFSET = 10_000  # evaluation envs never share a seed with a training env


def run_continuous(cfg, agent, log_fn) -> None:
    """SAC / TD3 family on continuous-action tasks (DMC, MuJoCo)."""
    env = make_env(cfg.env, cfg.seed, cfg.max_episode_steps)
    eval_env = make_env(cfg.env, cfg.seed + EVAL_SEED_OFFSET, cfg.max_episode_steps)
    replay = ReplayBuffer(
        cfg.buffer_capacity,
        env.observation_space.shape,
        env.action_space.shape,
        device=agent.device,
    )
    random_log_beta = uniform_log_density(env.action_space)

    for it in range(cfg.num_iterations):
        t0, steps, returns = time.time(), 0, []
        while steps < cfg.training_steps:
            obs, _ = env.reset()
            ep_return, ep_len, ended = 0.0, 0, False
            while not ended:
                if agent.env_steps < cfg.initial_random_steps:
                    action, log_beta = env.action_space.sample(), random_log_beta
                else:
                    action = agent.act(obs)
                    log_beta = agent.behavior_log_prob(obs, action)
                next_obs, reward, terminated, truncated, _ = env.step(action)
                ep_len += 1
                ended = terminated or truncated or ep_len >= cfg.max_episode_steps
                # Time limits are not terminal: bootstrap there, but end the trace.
                replay.add(obs, action, reward, next_obs, terminated, ended, log_beta)
                agent.observe(replay)
                ep_return += reward
                obs = next_obs
            steps += ep_len
            returns.append(ep_return)

        stats = {
            "iteration": it,
            "env_steps": agent.env_steps,
            "train_return": float(np.mean(returns)),
            "train_sps": steps / (time.time() - t0),
            "eval_return": evaluate_continuous(eval_env, agent, cfg.eval_episodes),
        }
        log_fn({**stats, **agent.pop_stats()})


def evaluate_continuous(env, agent, episodes: int) -> float:
    returns = []
    for _ in range(episodes):
        obs, _ = env.reset()
        done, total = False, 0.0
        while not done:
            obs, reward, terminated, truncated, _ = env.step(agent.act(obs, deterministic=True))
            total += reward
            done = terminated or truncated
        returns.append(total)
    return float(np.mean(returns))


class FrameStack:
    """Last `n` frames, zero-padded at an episode start (as in Dopamine)."""

    def __init__(self, n: int):
        self.frames = deque(maxlen=n)

    def reset(self, frame):
        for _ in range(self.frames.maxlen - 1):
            self.frames.append(np.zeros_like(frame))
        self.frames.append(frame)
        return np.stack(self.frames)

    def push(self, frame):
        self.frames.append(frame)
        return np.stack(self.frames)


def run_atari(cfg, agent, log_fn) -> None:
    """DrQ(ε) family on Atari 100k.

    A training phase ends only once the game (not just a life) is over. Life loss
    is terminal for learning. Evaluation plays full games with ε = eps_eval and
    unclipped rewards; the last iteration uses `final_eval_episodes`.
    """
    env = make_env(cfg.env, cfg.seed, train=True)
    eval_env = make_env(cfg.env, cfg.seed + EVAL_SEED_OFFSET, train=False)
    replay = FrameStackReplayBuffer(
        cfg.buffer_capacity, env.observation_space.shape, stack=FRAME_STACK, device=agent.device
    )
    stack = FrameStack(FRAME_STACK)
    game_over = True

    for it in range(cfg.num_iterations):
        t0, steps, returns = time.time(), 0, []
        while steps < cfg.training_steps or not game_over:
            frame, _ = env.reset()
            obs = stack.reset(frame)
            ep_return, ended = 0.0, False
            while not ended:
                action = agent.act(obs, agent.epsilon())
                next_frame, reward, terminated, truncated, info = env.step(action)
                ended = terminated or truncated
                game_over = info.get("game_over", ended) if ended else False
                replay.add(frame, action, reward, next_frame, ended, ended)
                agent.observe(replay)
                ep_return += reward
                steps += 1
                frame, obs = next_frame, stack.push(next_frame)
            returns.append(ep_return)

        last = it == cfg.num_iterations - 1
        n_eval = cfg.final_eval_episodes if last and cfg.final_eval_episodes else cfg.eval_episodes
        stats = {
            "iteration": it,
            "env_steps": agent.env_steps,
            "train_return": float(np.mean(returns)),
            "train_sps": steps / (time.time() - t0),
            "eval_return": evaluate_atari(eval_env, agent, n_eval),
            "eval_episodes": n_eval,
        }
        log_fn({**stats, **agent.pop_stats()})


def evaluate_atari(env, agent, episodes: int) -> float:
    stack, returns = FrameStack(FRAME_STACK), []
    for _ in range(episodes):
        frame, _ = env.reset()
        obs, done, total = stack.reset(frame), False, 0.0
        while not done:
            frame, reward, terminated, truncated, _ = env.step(agent.act(obs, agent.cfg.eps_eval))
            obs, total, done = stack.push(frame), total + reward, terminated or truncated
        returns.append(total)
    return float(np.mean(returns))
