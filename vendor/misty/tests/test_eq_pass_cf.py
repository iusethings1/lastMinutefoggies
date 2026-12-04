"""EqEngine PCFR+ vs the reference solver on Kuhn poker (Obscuro parity K1.4).

Kuhn's uniform deal maps onto six equally weighted EqEngine roots, and its
infosets hold nodes with unequal opponent reach -- the case the counterfactual
weighting is for. The independent judge is ``cfr/exploitability.py``.
"""

from __future__ import annotations

import pytest

from fow_chess.cfr.exploitability import nash_gap
from fow_chess.cfr.reference_pcfr import GameTree, ReferencePCFRPlus
from test_cfr_kuhn import KuhnRoot
from test_reference_pcfr import Worlds

fow_rust = pytest.importorskip("fow_rust")


def load(tree: GameTree):
    """Load a tree whose root is a chance node as EqEngine roots (weights: ``root_weights``)."""
    eng = fow_rust.EqEngine([0] * 624, 0)
    iset_id = {key: i for i, key in enumerate(tree.actions)}
    action_id: dict = {}

    def add(idx):
        node = tree.nodes[idx]
        if node.kind == "terminal":
            return eng.add_node(True, True, 0.0, node.utility, 0)
        nid = eng.add_node(node.player == tree.players[0], False, 0.0, 0.0, iset_id[node.infoset])
        keys = [action_id.setdefault(a, len(action_id)) for a, _, _ in node.children]
        eng.link_children(nid, keys, [add(c) for _, c, _ in node.children])
        return nid

    root = tree.nodes[0]
    assert root.kind == "chance"
    roots = [add(c) for _, c, _ in root.children]
    return eng, roots, iset_id, action_id


def root_weights(tree: GameTree):
    return [p for _, _, p in tree.nodes[0].children]


def current_profile(eng, tree, iset_id, action_id):
    return {
        key: dict(zip(acts, eng.current_strategy(iset_id[key], [action_id[a] for a in acts])))
        for key, acts in tree.actions.items()
    }


@pytest.fixture
def kuhn():
    return GameTree(KuhnRoot())


def test_cf_pass_matches_reference_iterates(kuhn):
    eng, roots, iset_id, action_id = load(kuhn)
    ref = ReferencePCFRPlus(kuhn)
    weights = [1 / len(roots)] * len(roots)
    for _ in range(300):
        eng.equilibrium_pass_cf(roots, True, weights)
        ref.solve_iteration()
        rust = current_profile(eng, kuhn, iset_id, action_id)
        for key, strat in rust.items():
            for a, p in strat.items():
                assert p == pytest.approx(ref.current[key][a], abs=1e-12)


def test_cf_pass_converges_to_nash(kuhn):
    eng, roots, iset_id, action_id = load(kuhn)
    for _ in range(500):
        eng.equilibrium_pass_cf(roots, True, [1.0] * len(roots))
    profile = current_profile(eng, kuhn, iset_id, action_id)
    assert nash_gap(kuhn, profile) < 1e-6
    assert kuhn.value(profile) == pytest.approx(-1 / 18, abs=1e-6)


def test_cf_pass_rejects_mismatched_weights(kuhn):
    eng, roots, _, _ = load(kuhn)
    with pytest.raises(ValueError):
        eng.equilibrium_pass_cf(roots, True, [1.0])


@pytest.mark.xfail(strict=True, reason=(
    "Known deviation (docs/obscuro_parity.md): the legacy full-CFV pass omits "
    "counterfactual-reach weighting and thresholds regret per node visit; on "
    "Kuhn its Nash gap stays near 0.33"))
@pytest.mark.parametrize("mode", ["two_pass_full", "merged"])
def test_legacy_full_cfv_pass_converges(kuhn, mode):
    eng, roots, iset_id, action_id = load(kuhn)
    for _ in range(1000):
        if mode == "merged":
            eng.equilibrium_pass_merged(roots, True)
        else:
            eng.equilibrium_pass_with(roots, True, True)
    assert nash_gap(kuhn, current_profile(eng, kuhn, iset_id, action_id)) < 0.05


def stats(eng, tree, iset_id, action_id):
    return {
        (key, a): (eng.regret_get(iset_id[key], action_id[a]), eng.last_regret_get(iset_id[key], action_id[a]))
        for key, acts in tree.actions.items() for a in acts
    }


@pytest.mark.parametrize("game", [KuhnRoot, Worlds])  # Worlds leaves whole infosets unreached
def test_zero_reach_pruning_matches_unpruned_and_reference(game):
    tree = GameTree(game())
    full, roots, iset_id, action_id = load(tree)
    pruned, roots_p, _, _ = load(tree)
    ref = ReferencePCFRPlus(tree, prune_zero_reach=True)
    weights = root_weights(tree)
    for _ in range(300):
        full.equilibrium_pass_cf(roots, True, weights)
        pruned.equilibrium_pass_cf(roots_p, True, weights, prune_zero_reach=True)
        ref.solve_iteration()
        assert stats(full, tree, iset_id, action_id) == stats(pruned, tree, iset_id, action_id)
        rust = current_profile(pruned, tree, iset_id, action_id)
        for key, strat in rust.items():
            for a, p in strat.items():
                assert p == pytest.approx(ref.current[key][a], abs=1e-12)
    visited = full.scope_stats()["infoset_visits"], pruned.scope_stats()["infoset_visits"]
    assert visited[1] < visited[0]
