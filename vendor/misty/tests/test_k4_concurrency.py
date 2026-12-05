"""1 solver + 2 expander threads on one EqEngine (Obscuro parity K4).

A fake evaluator (material values plus random latency) stands in for
Stockfish so the stress test runs anywhere. The invariants are those of
akshat_improvements.md K4: no duplicate children, no invalid ids, every
published child carries a leaf value, strategies stay normalised.
"""

from __future__ import annotations

import math
import random
import time

import chess
import pytest

from fow_chess.cfr import gt_cfr

fow_rust = pytest.importorskip("fow_rust")

# These roots are one genuine private White infoset, not unrelated FENs
# with different own pieces/legal actions forced into the same native id0.
def _compatible_fens():
    from fow_chess.observation import observation_from_transition
    roots, signatures = [], []
    for hidden in ('b7b6', 'g7g6', 'h7h6', 'g8f6'):
        board = chess.Board();board.push_uci('e2e3')
        before = board.copy();board.push_uci(hidden)
        obs = observation_from_transition(before, board, chess.WHITE)
        signatures.append((int(obs.visibility_mask), obs.visible_pieces,
                           frozenset(m.uci() for m in board.pseudo_legal_moves)))
        roots.append(board.fen(en_passant='fen'))
    assert all(signature == signatures[0] for signature in signatures)
    return roots


FENS = _compatible_fens()


class FakeEval:
    def __init__(self, seed):
        self.rng = random.Random(seed)

    def evaluate_children(self, board, perspective):
        time.sleep(self.rng.random() * 2e-4)  # Stockfish latency, GIL released
        return {}  # material fallback for every child


def build(seed=7):
    eng = fow_rust.EqEngine([0] * 624, 0)
    st = random.Random(seed).getstate()[1]
    eng.seed_select_rng(list(st[:624]), st[624])
    roots = [eng.add_root_from_fen(f) for f in FENS]
    return eng, roots


def check_tree(eng, n_roots):
    n = eng.scope_stats()["nodes"]
    parent_of = {}
    for node in range(n):
        keys, kids = eng.node_children(node)
        assert len(set(keys)) == len(keys), f"duplicate action at {node}"
        assert len(keys) == len(kids)
        for k in kids:
            assert 0 <= k < n, f"invalid child id {k}"
            assert k not in parent_of, f"node {k} published twice"
            parent_of[k] = node
            assert math.isfinite(eng.node_leaf_value(k))
        if kids:
            strat = eng.current_strategy(eng.node_infoset(node), keys)
            assert abs(sum(strat) - 1) < 1e-9 and min(strat) >= 0
    assert n - len(parent_of) == n_roots  # every non-root has exactly one parent


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_concurrent_publication_invariants(seed):
    eng, roots = build(seed)
    sizes = [1] * len(roots)
    stats = gt_cfr._concurrent_grow(
        eng, roots, sizes, evaluators=[FakeEval(seed), FakeEval(seed + 100)],
        perspective=chess.WHITE, rules=gt_cfr._DEFAULT_RULES, persp_white=True,
        local_seed=True, prune=True, iterations=10**9, expansion_budget=1500,
        expansions_done=0, time_budget_seconds=None, t_start=time.monotonic(),
        kluss_k=None, kluss_soft=False)
    assert stats["expansions"] == 1500
    assert stats["passes"] > 0
    internal = sum(1 for node in range(eng.scope_stats()["nodes"]) if eng.node_children(node)[0])
    assert internal == stats["expansions"]  # each expansion published exactly one node's children
    check_tree(eng, len(roots))


def test_refinement_window_stops_expanders_first():
    eng, roots = build()
    t0 = time.monotonic()
    stats = gt_cfr._concurrent_grow(
        eng, roots, [1] * len(roots), evaluators=[FakeEval(1), FakeEval(2)],
        perspective=chess.WHITE, rules=gt_cfr._DEFAULT_RULES, persp_white=True,
        local_seed=False, prune=False, iterations=10**9, expansion_budget=10**9,
        expansions_done=0, time_budget_seconds=0.6, t_start=t0, kluss_k=None, kluss_soft=False)
    assert time.monotonic() - t0 >= 0.6  # the solver used the whole budget
    assert stats["passes"] > 0 and stats["expansions"] > 0
    # the last publication happened before the refinement window (last 10%)
    assert stats["last_publish"] <= t0 + 0.6 * 0.9 + 0.05
    check_tree(eng, len(roots))


def test_workers_toggle_validates(monkeypatch):
    monkeypatch.setenv("FOW_WORKERS", "2")
    with pytest.raises(ValueError):
        gt_cfr._k4_workers()
