"""MINT trace sampling and the truncated multi-step backup for continuous control.

Notation for a sampled window of L consecutive steps t = 0..L-1 starting at the
anchor (s_0, a_0):

    p̂_t = 1 - min(1, π(a_t|s_t) / β(a_t|s_t))       disagreement probability
    Â_t ~ Bernoulli(p̂_t),  Â_0 = 1                   trace continues past t
    c_t = Π_{i<=t} Â_i                                trace indicator
    K̂  = min(K_max, Σ_t c_t)                          adaptive horizon

    target = Σ_t (γλ)^t c_t m_t [ r_t + γ(1-d_t) (V(s_{t+1}) - λ c_{t+1} Q(s_{t+1}, a_{t+1})) ]

where m_t = Π_{i<t}(1-d_i) masks steps after a terminal and the last step of the
window has no -λQ term. With λ = 0 this is the 1-step target.
"""

from __future__ import annotations

import torch


def sample_trace(
    log_pi: torch.Tensor,
    log_beta: torch.Tensor,
    episode_end: torch.Tensor,
    k_max: int | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample the MINT trace indicator c_t.

    Args:
        log_pi: (B, L) log π(a_t|s_t) under the target policy.
        log_beta: (B, L) log β(a_t|s_t) recorded when a_t was collected.
        episode_end: (B, L) 1 where the episode ended at step t (terminal or time
            limit). The trace never continues into the next episode.
        k_max: hard cap on the number of kept steps, or None for no cap.

    Returns:
        trace: (B, L) float, c_t in {0, 1}, non-increasing in t, c_0 = 1.
        p_hat: (B, L) disagreement probabilities.
    """
    log_ratio = (log_pi - log_beta).clamp(max=0.0)  # log min(1, π/β)
    p_hat = (1.0 - torch.exp(log_ratio)).clamp(0.0, 1.0)

    keep = (torch.rand_like(p_hat) < p_hat).to(p_hat.dtype)
    keep[:, 0] = 1.0
    keep[:, 1:] = keep[:, 1:] * (1.0 - episode_end[:, :-1].to(p_hat.dtype))

    trace = torch.cumprod(keep, dim=1)
    if k_max is not None and k_max < trace.shape[1]:
        trace[:, k_max:] = 0.0
    return trace, p_hat


def mint_backup(
    reward: torch.Tensor,
    done: torch.Tensor,
    trace: torch.Tensor,
    v_next: torch.Tensor,
    q_next: torch.Tensor,
    gamma: float,
    lambda_: float,
) -> torch.Tensor:
    """Truncated λ-return target for Q(s_0, a_0).

    Args:
        reward, done: (B, L) rewards and terminal flags.
        trace: (B, L) trace indicator from `sample_trace`.
        v_next: (B, L) V(s_{t+1}) under the target policy (soft value for SAC).
        q_next: (B, L-1) Q_target(s_{t+1}, a_{t+1}) for the stored next action.
        gamma, lambda_: discount and trace decay.

    Returns:
        (B,) backup target.
    """
    B, L = reward.shape
    not_done = 1.0 - done
    ones = torch.ones(B, 1, device=reward.device, dtype=reward.dtype)
    alive = torch.cumprod(torch.cat([ones, not_done[:, :-1]], dim=1), dim=1)  # m_t

    steps = torch.arange(L, device=reward.device, dtype=reward.dtype)
    weight = (gamma * lambda_) ** steps * trace * alive  # (B, L)

    # The -λQ(s_{t+1}, a_{t+1}) term pairs with the TD error at t+1, so it is kept
    # only if step t+1 is still in the trace (c_{t+1}, which includes the K_max cap).
    zero = torch.zeros(B, 1, device=reward.device, dtype=reward.dtype)
    correction = torch.cat([lambda_ * trace[:, 1:] * q_next, zero], dim=1)
    td = reward + gamma * not_done * (v_next - correction)
    return (weight * td).sum(dim=1)
