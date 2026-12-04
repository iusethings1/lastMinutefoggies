"""One-sided GT-CFR leaf selection on small EqEngine trees (Obscuro parity K3).

Paper §C.4: the exploring player picks uniformly over the support of its
current strategy with probability 1/2 and by PUCT otherwise; the other player
samples its current (equilibrium) strategy. gt_cfr alternates the exploring
side every iteration (``select_leaf(root, t % 2 == 0)``).
"""

from __future__ import annotations

import random
from collections import Counter

import pytest

fow_rust = pytest.importorskip("fow_rust")


def engine(seed=1):
    eng = fow_rust.EqEngine([0] * 624, 0)
    state = random.Random(seed).getstate()[1]
    eng.seed_select_rng(list(state[:624]), state[624])
    return eng


def two_ply(eng, root_keys=(1, 2, 3), reply_keys=(10, 11)):
    """White root (infoset 0) -> black nodes (infoset 1 + i) -> leaves."""
    root = eng.add_node(True, False, 0.0, 0.0, 0)
    mids, leaves = [], {}
    for i, k in enumerate(root_keys):
        mid = eng.add_node(False, False, 0.0, 0.0, 1 + i)
        kids = [eng.add_node(True, False, 0.0, 0.0, 100) for _ in reply_keys]
        eng.link_children(mid, list(reply_keys), kids)
        mids.append(mid)
        leaves.update({kid: (k, rk) for rk, kid in zip(reply_keys, kids)})
    eng.link_children(root, list(root_keys), mids)
    return root, leaves


def test_exploring_player_mixes_uniform_support_and_puct():
    eng = engine()
    root, leaves = two_ply(eng)
    eng.seed_regret(0, 1, 1.0)
    eng.seed_regret(0, 2, 1.0)  # support {1, 2}; key 3 has zero probability
    n = 8000
    picks = Counter(leaves[eng.select_leaf(root, True)][0] for _ in range(n))
    # Uniform half: 1/2 each over {1, 2}. PUCT half: with no statistics all
    # scores tie and the first key wins. So key 1: .75, key 2: .25, key 3: 0.
    assert picks[1] / n == pytest.approx(0.75, abs=0.03)
    assert picks[2] / n == pytest.approx(0.25, abs=0.03)
    assert picks[3] == 0


def test_non_exploring_player_samples_its_strategy():
    eng = engine()
    root, leaves = two_ply(eng, root_keys=(1,))
    eng.seed_regret(1, 10, 3.0)
    eng.seed_regret(1, 11, 1.0)
    n = 8000
    picks = Counter(leaves[eng.select_leaf(root, True)][1] for _ in range(n))
    assert picks[10] / n == pytest.approx(0.75, abs=0.03)
    eng.seed_regret(1, 11, 0.0)  # a zero-probability reply is never entered
    assert all(leaves[eng.select_leaf(root, True)][1] == 10 for _ in range(1000))


def test_terminal_subtrees_are_not_selected():
    eng = engine()
    root = eng.add_node(True, False, 0.0, 0.0, 0)
    eng.link_children(root, [1, 2], [eng.add_node(False, True, 0.0, 1.0, 0) for _ in range(2)])
    assert eng.select_leaf(root, True) is None or eng.node_is_terminal(eng.select_leaf(root, True)) is False
    terminal = eng.add_node(True, True, 0.0, -1.0, 0)
    assert eng.select_leaf(terminal, True) is None


def test_puct_visit_counts_come_from_equilibrium_passes():
    """Deviation (docs/obscuro_parity.md, K3): N(I, a) in PUCT counts full-width
    equilibrium-pass visits, so every action of an infoset has the same count
    and the exploration bonus differs only through the variance estimate.
    Selection walks do not count."""
    eng = engine()
    root, _ = two_ply(eng)
    for _ in range(7):
        eng.equilibrium_pass_cf([root], True, [1.0])
    for _ in range(50):
        eng.select_leaf(root, True)
    assert [eng.visit_count_get(0, k) for k in (1, 2, 3)] == [7, 7, 7]
