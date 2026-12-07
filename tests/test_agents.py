import gymnasium as gym
import numpy as np
import pytest
import torch

from mint.agents import AGENTS
from mint.replay import FrameStackReplayBuffer, ReplayBuffer

BOX_OBS = gym.spaces.Box(-np.inf, np.inf, (5,), np.float32)
BOX_ACT = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)


@pytest.mark.parametrize("name", ["sac", "sac_mint", "td3", "td3_mint"])
def test_continuous_agents_train(name):
    agent_cls, cfg_cls = AGENTS[name]
    cfg = cfg_cls(batch_size=8, update_after=20, hidden_dims=(16, 16))
    agent = agent_cls(BOX_OBS, BOX_ACT, cfg, device="cpu")
    buf = ReplayBuffer(200, (5,), (2,))
    obs = np.zeros(5, np.float32)
    for t in range(60):
        a = agent.act(obs)
        assert a.shape == (2,) and np.all(np.abs(a) <= 1.0)
        nxt = np.random.randn(5).astype(np.float32)
        buf.add(obs, a, 1.0, nxt, False, t % 25 == 24, agent.behavior_log_prob(obs, a))
        agent.observe(buf)
        obs = nxt
    stats = agent.pop_stats()
    assert np.isfinite(stats["critic_loss"])


def test_sac_log_prob_matches_sampling_density():
    agent_cls, cfg_cls = AGENTS["sac"]
    agent = agent_cls(BOX_OBS, BOX_ACT, cfg_cls(hidden_dims=(16, 16)), device="cpu")
    obs = torch.randn(64, 5)
    a, logp = agent.actor(obs)
    torch.testing.assert_close(agent.actor.log_prob(obs, a), logp, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("name", ["drq", "drq_mint"])
def test_drq_agents_train(name):
    agent_cls, cfg_cls = AGENTS[name]
    cfg = cfg_cls(batch_size=4, update_after=30, update_horizon=3)
    frame_space = gym.spaces.Box(0, 255, (84, 84), np.uint8)
    agent = agent_cls(frame_space, gym.spaces.Discrete(4), cfg, device="cpu")
    buf = FrameStackReplayBuffer(100, (84, 84), stack=4)
    obs = np.zeros((4, 84, 84), np.uint8)
    for t in range(40):
        a = agent.act(obs, agent.epsilon())
        frame = np.random.randint(0, 256, (84, 84), np.uint8)
        buf.add(obs[-1], a, 1.0, frame, t % 15 == 14, t % 15 == 14)
        agent.observe(buf)
        obs = np.concatenate([obs[1:], frame[None]])
    assert np.isfinite(agent.pop_stats()["loss"])


def test_drq_mint_with_lambda_zero_is_one_step():
    agent_cls, cfg_cls = AGENTS["drq_mint"]
    agent = agent_cls(
        gym.spaces.Box(0, 255, (84, 84), np.uint8),
        gym.spaces.Discrete(3),
        cfg_cls(lambda_=0.0, aug_pad=0, target_clamp=0.0, update_horizon=4),
        device="cpu",
    )
    from mint.replay import Batch

    B, L = 5, 4
    obs = torch.randint(0, 256, (B, L, 4, 84, 84), dtype=torch.uint8)
    nxt = torch.randint(0, 256, (B, L, 4, 84, 84), dtype=torch.uint8)
    act = torch.randint(0, 3, (B, L))
    r, d = torch.randn(B, L), torch.zeros(B, L)
    with torch.no_grad():
        got = agent.compute_target(Batch(obs, act, r, nxt, d, d, torch.zeros(B, L)))
        s1 = torch.cat([obs, nxt[:, -1:]], 1)[:, 1].float() / 255
        v1 = agent.q_target(s1).gather(-1, agent.q(s1).argmax(-1, keepdim=True)).squeeze(-1)
    torch.testing.assert_close(got, r[:, 0] + 0.99 * v1)


def test_sac_log_prob_is_density_over_scaled_actions():
    """With act_limit c the density of a = c * tanh(u) carries the 1/c^d Jacobian."""
    agent_cls, cfg_cls = AGENTS["sac"]
    small = gym.spaces.Box(-0.4, 0.4, (2,), np.float32)
    agent = agent_cls(BOX_OBS, small, cfg_cls(hidden_dims=(16, 16)), device="cpu")
    obs = torch.randn(64, 5)
    a, logp_unscaled = agent.actor(obs)
    expected = logp_unscaled - 2 * np.log(0.4)
    torch.testing.assert_close(agent.actor.log_prob(obs, a), expected, atol=1e-3, rtol=1e-3)


def test_clipped_gaussian_log_prob_matches_sampling():
    """Masses at the bounds and the interior density match Monte Carlo frequencies."""
    from mint.agents.td3 import clipped_gaussian_log_prob

    torch.manual_seed(0)
    mean = torch.tensor([0.95, -0.2])
    std, c, low, high = 0.2, 0.5, torch.tensor(-1.0), torch.tensor(1.0)
    eps = (std * torch.randn(400_000, 2)).clamp(-c, c)
    a = (mean + eps).clamp(low, high)
    # mass at the upper bound in dim 0
    lp_hi = clipped_gaussian_log_prob(torch.tensor([[1.0]]), mean[:1], std, low, high, noise_clip=c)
    freq = (a[:, 0] >= 1.0).float().mean()
    assert abs(lp_hi.exp().item() - freq.item()) < 3e-3
    # interior density in dim 1 against a histogram bin
    x, w = -0.1, 0.01
    lp = clipped_gaussian_log_prob(torch.tensor([[x]]), mean[1:], std, low, high, noise_clip=c)
    freq = ((a[:, 1] > x - w / 2) & (a[:, 1] < x + w / 2)).float().mean() / w
    assert abs(lp.exp().item() - freq.item()) / freq.item() < 0.05
    # outside mean ± c the clipped-noise law has no density
    far = clipped_gaussian_log_prob(torch.tensor([[0.5]]), mean[1:], std, low, high, noise_clip=c)
    assert far.item() == float("-inf")
