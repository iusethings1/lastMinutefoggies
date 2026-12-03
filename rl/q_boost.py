"""Expected-SARSA advantage estimation for a complete, alternating game."""

import torch


@torch.no_grad()
def q_boosting(rewards, chosen_q, expected_q, gamma=1., trace_lambda=1.):
    """Return Q-boosted advantages and Q targets on the full ply sequence.

    Express all rewards and Q values from one fixed player's perspective,
    including opponent plies. At each ply, expected_q is the expectation of
    the centralized critic under the acting player's masked rollout policy.
    Bootstrap with zero at the end of this complete game. Use only the
    learner's plies from the returned advantages for its policy update.

    Implements equations 3.2 and 3.3 from https://arxiv.org/abs/2605.19235.
    """
    chosen_q = torch.as_tensor(chosen_q, dtype=torch.float32)
    rewards = torch.as_tensor(rewards, dtype=chosen_q.dtype, device=chosen_q.device)
    expected_q = torch.as_tensor(expected_q, dtype=chosen_q.dtype, device=chosen_q.device)
    if chosen_q.ndim != 1 or chosen_q.numel() == 0 or not rewards.shape == chosen_q.shape == expected_q.shape:
        raise ValueError('Expected three equal nonempty vectors of per-ply values')
    if not 0 <= gamma <= 1 or not 0 <= trace_lambda <= 1:
        raise ValueError('Gamma and trace lambda must be in [0, 1]')

    next_q = torch.cat((expected_q[1:], expected_q.new_zeros(1)))
    residuals = rewards + gamma * next_q - chosen_q
    trace = torch.empty_like(residuals)
    following = residuals.new_zeros(())
    for ply in reversed(range(len(residuals))):
        following = residuals[ply] + gamma * trace_lambda * following
        trace[ply] = following
    q_targets = chosen_q + trace
    return q_targets - expected_q, q_targets
