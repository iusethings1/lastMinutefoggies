"""Pure score, bootstrap and latency summaries with explicit sampling units."""

from collections import Counter
from itertools import combinations
import numpy as np


def interval(deltas):
    rng = np.random.default_rng(523871)
    pairs = deltas.shape[1]
    replicates = [
        block[rng.integers(pairs, size=(12000, pairs))].mean(1) for block in deltas
    ]
    return np.quantile(np.mean(replicates, axis=0), [0.025, 0.975]).tolist()


def effect(student, prior):
    delta = student - prior
    return dict(
        student=float(student.mean()),
        prior=float(prior.mean()),
        gain=float(delta.mean()),
        interval=interval(delta),
    )


def score_delta(delta):
    rng = np.random.default_rng(113)
    draws = rng.integers(len(delta), size=(8000, len(delta)))
    return dict(
        top_choice_score_delta=float(delta.mean()),
        root_bootstrap_95=np.quantile(delta[draws].mean(1), [0.025, 0.975]).tolist(),
    )


def top_delta(values, labels):
    preferred = values == values.max(1, keepdims=True)
    return (preferred * labels).sum(1) / preferred.sum(1) - labels[:, 0]


def compare(values, labels):
    i, j = np.triu_indices(4, 1)
    target = labels[:, i] - labels[:, j]
    predicted = values[:, i] - values[:, j]
    valid = target != 0
    correct = (predicted * target > 0) + 0.5 * (predicted == 0)
    return dict(
        pair_accuracy=float(correct[valid].mean()),
        non_tied_pairs=int(valid.sum()),
        **score_delta(top_delta(values, labels)),
    )


def split_half(labels):
    """Select on one seed half, evaluate on the other, then reverse roles."""
    halves = np.split(labels, 2, axis=3)
    first, second = (half.mean((2, 3)) for half in halves)
    first_centered = first - first.mean(1, keepdims=True)
    second_centered = second - second.mean(1, keepdims=True)
    signal = (first_centered * second_centered).mean()
    second_moment = (first_centered**2 + second_centered**2).mean() / 2
    forward = compare(first, second)
    reverse = compare(second, first)
    budget_curve = {}
    for budget in (1, 2, 4, halves[0].shape[3]):
        subsets = list(combinations(range(halves[0].shape[3]), budget))
        fold_deltas = [
            np.mean(
                [
                    top_delta(half[:, :, :, indices].mean((2, 3)), target)
                    for indices in subsets
                ],
                axis=0,
            )
            for half, target in zip(halves, (second, first))
        ]
        budget_curve[budget] = score_delta(np.mean(fold_deltas, axis=0))
    return dict(
        centered_signal_fraction=float(signal / second_moment),
        forward=forward,
        reverse=reverse,
        cross_fit=score_delta(
            (top_delta(first, second) + top_delta(second, first)) / 2
        ),
        budget_curve=budget_curve,
    )


def risk_summary(games):
    scores = np.array([g["score"] for g in games])
    timing = {
        role: np.quantile(
            [t for g in games for t in g[f"{role}_seconds"]], [0.5, 0.95, 0.99]
        ).tolist()
        for role in ("risk", "control")
    }
    return dict(
        games=len(games),
        wins=int((scores == 1).sum()),
        losses=int((scores == 0).sum()),
        draws=int((scores == 0.5).sum()),
        score=float(scores.mean()),
        mean_plies=float(np.mean([g["plies"] for g in games])),
        reasons=dict(Counter(g["reason"] for g in games)),
        decision_latency_seconds_p50_p95_p99=timing,
    )


def bootstrap(pairs, pairs_per_block=10):
    rng = np.random.default_rng(71224)
    samples = [
        block[rng.integers(pairs_per_block, size=(8000, pairs_per_block))].mean(1)
        for block in pairs.reshape(-1, pairs_per_block)
    ]
    return np.quantile(np.mean(samples, axis=0), [0.025, 0.975]).tolist()


def preference_scores(rows, pairs=10):
    return np.asarray([g["score"] for g in rows]).reshape(-1, pairs, 2).mean(2)


def preference_summary(rows, prior, pairs_per_block=10):
    pairs = preference_scores(rows, pairs_per_block)
    delta = pairs - preference_scores(prior, pairs_per_block)
    times = [t for g in rows for t in g["seconds"]]
    kl = [v for g in rows for v in g["kl"]]
    return dict(
        wld=[sum(g["score"] == x for g in rows) for x in (1.0, 0.0, 0.5)],
        score=float(pairs.mean()),
        interval=bootstrap(pairs, pairs_per_block),
        versus_prior=float(delta.mean()),
        versus_prior_interval=bootstrap(delta, pairs_per_block),
        p50_p95=np.quantile(times, [0.5, 0.95]).tolist(),
        mean_kl=float(np.mean(kl)) if kl else 0.0,
    )
