"""Approximate symmetric zero-sum meta-strategies, with measured residuals."""
import numpy as np


def solve(payoffs, iterations=20000, exploration=0.0):
    """Regret matching in the restricted color-averaged game, not the full game.

    Averaged row/column strategies are symmetrized for the common population.
    A reported residual is essential: finite iterations do not certify exact Nash.
    """
    a = np.asarray(payoffs, dtype=np.float64)
    if (a.ndim != 2 or not len(a) or a.shape[0] != a.shape[1]
            or not np.isfinite(a).all() or not np.allclose(a, -a.T, atol=1e-10)):
        raise ValueError('Expected a finite nonempty antisymmetric payoff matrix')
    if iterations < 1 or not 0 <= exploration < 1:
        raise ValueError('Invalid solver iterations or exploration')
    n = len(a)
    row_regret = np.zeros(n); col_regret = np.zeros(n)
    row_sum = np.zeros(n); col_sum = np.zeros(n)
    def policy(regrets):
        positive = np.maximum(regrets, 0)
        return positive / positive.sum() if positive.sum() else np.ones(n) / n
    for _ in range(iterations):
        row, col = policy(row_regret), policy(col_regret)
        row_payoff, col_payoff = a @ col, -(row @ a)
        row_regret += row_payoff - row @ row_payoff
        col_regret += col_payoff - col @ col_payoff
        row_sum += row; col_sum += col
    row, col = row_sum / iterations, col_sum / iterations
    raw = (row + col) / 2
    mixture = (1-exploration)*raw + exploration/n
    # Because A is antisymmetric, p^T A p=0. max(Ap) is the restricted
    # best-response improvement; twice that is the symmetric Nash gap.
    residual = float(np.max(a @ mixture))
    return dict(solver='regret_matching', iterations=iterations,
                exploration=exploration, probabilities=mixture.tolist(),
                unsmoothed_probabilities=raw.tolist(),
                restricted_best_response_gain=max(0., residual),
                symmetric_nash_gap=max(0., 2*residual),
                row_column_gap=max(0., float(np.max(a @ col)-np.min(row @ a))),
                warning='Restricted empirical-game residual, not full-game exploitability')
