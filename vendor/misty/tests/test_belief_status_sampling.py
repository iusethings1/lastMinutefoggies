"""Belief status, exact-mode resource limit and root sampling (Obscuro parity K1.1, K1.3)."""

from __future__ import annotations

from collections import Counter

import chess
import pytest

from fow_chess.observation import observation_from_transition
from fow_chess.p_enum import BeliefResourceExhausted, PEnumerator, belief_fen

PATHS = pytest.mark.parametrize("rust", [False, True], ids=["python-set", "rust-state"])


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("FOW_BOTTOMK_EXPANSION", raising=False)
    monkeypatch.delenv("FOW_BELIEF_EXACT_LIMIT", raising=False)


def black_after_e4(rust: bool, **kwargs) -> PEnumerator:
    """Black's belief after 1.e4: all 20 White first moves are invisible to Black."""
    if rust:
        pytest.importorskip("fow_rust")
    e = PEnumerator(chess.BLACK, use_rust_state=rust, **kwargs)
    prev = chess.Board()
    nxt = prev.copy()
    nxt.push_uci("e2e4")
    e.update_opp_move(observation_from_transition(prev, nxt, chess.BLACK))
    return e


@PATHS
def test_exact_status_and_size(rust):
    e = black_after_e4(rust)
    assert e.uses_rust_state is rust
    assert e.size == 20 and e.status == "exact"


@PATHS
def test_cap_reports_downsampled(rust):
    import random

    e = black_after_e4(rust, max_size=5, rng=random.Random(0))
    assert e.size == 5 and e.status == "downsampled"


@PATHS
def test_exact_limit_raises_instead_of_truncating(rust, monkeypatch):
    monkeypatch.setenv("FOW_BELIEF_EXACT_LIMIT", "10")
    with pytest.raises(BeliefResourceExhausted):
        black_after_e4(rust)


@PATHS
def test_exact_limit_ignored_when_capped(rust, monkeypatch):
    monkeypatch.setenv("FOW_BELIEF_EXACT_LIMIT", "10")
    assert black_after_e4(rust, max_size=5).size == 5


@PATHS
def test_contains_matches_membership(rust):
    e = black_after_e4(rust)
    truth = chess.Board()
    truth.push_uci("e2e4")
    assert truth in e
    absent = chess.Board()
    absent.push_uci("e2e3")
    absent.push_uci("e7e5")
    assert absent not in e


def test_rust_index_of_after_unsorted_downsample():
    import random

    e = black_after_e4(True, max_size=7, rng=random.Random(3))
    fens = e._pstate.all_positions()
    assert [e._pstate.index_of(f) for f in fens] == list(range(7))


@PATHS
def test_sampling_distinct_excluded_deterministic(rust):
    e = black_after_e4(rust)
    pool = sorted(e.positions)
    excluded = pool[:4] + ["8/8/8/8/8/8/8/K6k w - - 0 1"]  # last one is not in P
    a = e.sample_without_replacement(10, seed=7, excluded=excluded)
    assert a == e.sample_without_replacement(10, seed=7, excluded=excluded)
    assert a != e.sample_without_replacement(10, seed=8, excluded=excluded)
    assert len(a) == len(set(a)) == 10
    assert set(a) <= set(pool) - set(excluded)
    rest = e.sample_without_replacement(100, seed=7, excluded=excluded)
    assert sorted(rest) == sorted(set(pool) - set(excluded))  # clamped to |P \ excluded|


@PATHS
def test_sampling_accepts_boards_in_excluded(rust):
    e = black_after_e4(rust)
    truth = chess.Board()
    truth.push_uci("e2e4")
    out = e.sample_without_replacement(19, seed=1, excluded=[truth])
    assert belief_fen(truth) not in out and len(out) == 19


@PATHS
def test_sampling_is_uniform(rust):
    e = black_after_e4(rust)
    excluded = sorted(e.positions)[:3]
    counts = Counter(
        fen for seed in range(3400)
        for fen in e.sample_without_replacement(1, seed=seed, excluded=excluded)
    )
    assert len(counts) == 17
    expected = 3400 / 17
    chi2 = sum((c - expected) ** 2 / expected for c in counts.values())
    assert chi2 < 39.25  # chi-square, 16 dof, p = 0.001
