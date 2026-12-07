import torch

from mint.targets import mint_backup, sample_trace


def _reference(reward, done, trace, v_next, q_next, gamma, lam):
    """Direct sum over steps of the truncated λ-return."""
    B, L = reward.shape
    out = torch.zeros(B)
    for b in range(B):
        alive = 1.0
        for t in range(L):
            w = (gamma * lam) ** t * trace[b, t] * alive
            corr = lam * trace[b, t + 1] * q_next[b, t] if t < L - 1 else 0.0
            out[b] += w * (reward[b, t] + gamma * (1 - done[b, t]) * (v_next[b, t] - corr))
            alive *= 1 - done[b, t]
    return out


def _inputs(B=8, L=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    reward = torch.randn(B, L, generator=g)
    done = (torch.rand(B, L, generator=g) < 0.2).float()
    v_next = torch.randn(B, L, generator=g)
    q_next = torch.randn(B, L - 1, generator=g)
    return reward, done, v_next, q_next


def test_backup_matches_direct_sum():
    reward, done, v_next, q_next = _inputs()
    keep = (torch.rand(8, 6, generator=torch.Generator().manual_seed(1)) < 0.7).float()
    keep[:, 0] = 1.0
    trace = torch.cumprod(keep, 1)
    got = mint_backup(reward, done, trace, v_next, q_next, 0.99, 0.9)
    torch.testing.assert_close(got, _reference(reward, done, trace, v_next, q_next, 0.99, 0.9))


def test_lambda_zero_is_one_step():
    reward, done, v_next, q_next = _inputs()
    trace = torch.ones(8, 6)
    got = mint_backup(reward, done, trace, v_next, q_next, 0.99, 0.0)
    torch.testing.assert_close(got, reward[:, 0] + 0.99 * (1 - done[:, 0]) * v_next[:, 0])


def test_trace_is_one_step_when_policies_agree():
    log_p = torch.randn(4, 5)
    trace, p_hat = sample_trace(log_p, log_p, torch.zeros(4, 5), k_max=None)
    assert torch.all(p_hat == 0)
    assert torch.all(trace.sum(1) == 1)


def test_trace_respects_cap_and_episode_end():
    log_pi = torch.full((3, 8), -50.0)  # π << β: the trace always continues
    end = torch.zeros(3, 8)
    end[1, 2] = 1.0  # time limit at step 2 of row 1
    trace, _ = sample_trace(log_pi, torch.zeros(3, 8), end, k_max=5)
    assert trace.sum(1).tolist() == [5.0, 3.0, 5.0]


def test_steps_after_episode_end_are_masked():
    reward, v_next, q_next = torch.ones(1, 4), torch.ones(1, 4), torch.ones(1, 3)
    done = torch.tensor([[0.0, 1.0, 0.0, 0.0]])  # episode ends at step 1
    got = mint_backup(reward, done, torch.ones(1, 4), v_next, q_next, 1.0, 1.0)
    # t=0: r + (V - λQ) = 1 ; t=1: r = 1 ; steps 2, 3 belong to the next episode
    torch.testing.assert_close(got, torch.tensor([2.0]))


def test_cap_leaves_no_unmatched_correction():
    """When K_max ends the trace, the last kept step bootstraps with V only."""
    reward, done, v_next, q_next = (
        torch.zeros(1, 4),
        torch.zeros(1, 4),
        torch.ones(1, 4),
        torch.ones(1, 3),
    )
    trace = torch.tensor([[1.0, 1.0, 0.0, 0.0]])  # K̂ = 2
    got = mint_backup(reward, done, trace, v_next, q_next, 1.0, 1.0)
    # t=0: γ(V - λQ) = 0 ; t=1: γ V = 1 (no -λQ term since c_2 = 0)
    torch.testing.assert_close(got, torch.tensor([1.0]))
