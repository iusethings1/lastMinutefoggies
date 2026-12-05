"""Stable ids, retain/remap and snapshots on EqEngine (Obscuro parity M2 storage).

The keep-sets here are provisional mocks (whole subtrees and leaf cuts); the
real retention policy is the subgame builder's (Jesus's KLUSS fixtures).
"""

from __future__ import annotations

import pytest

from fow_chess.cfr.reference_pcfr import GameTree
from fow_chess.cfr.tree_store import TreeStore
from test_cfr_kuhn import KuhnRoot

fow_rust = pytest.importorskip("fow_rust")


def add_tree(eng, tree, sign=1.0):
    """Add ``tree``'s chance children as roots; infoset/action ids are shared
    between calls, so a second copy shares every infoset with the first."""
    iset_id = {key: i for i, key in enumerate(sorted(tree.actions, key=repr))}
    action_id = {a: i for i, a in enumerate(sorted({a for acts in tree.actions.values() for a in acts}))}

    def add(idx):
        node = tree.nodes[idx]
        if node.kind == "terminal":
            return eng.add_node(True, True, 0.0, sign * node.utility, 0)
        nid = eng.add_node(node.player == tree.players[0], False, 0.0, 0.0, iset_id[node.infoset])
        eng.link_children(nid, [action_id[a] for a, _, _ in node.children], [add(c) for _, c, _ in node.children])
        return nid

    return [add(c) for _, c, _ in tree.nodes[0].children], iset_id, action_id


def subtree(eng, root):
    out, stack = [], [root]
    while stack:
        n = stack.pop()
        out.append(n)
        stack.extend(eng.node_children(n)[1])
    return out


def regrets(eng, iset_id, action_id, iset_map=None):
    m = iset_map or {i: i for i in iset_id.values()}
    return {(k, a): eng.regret_get(m[i], action_id[a]) for k, i in iset_id.items() for a in action_id
            if i in m}


@pytest.fixture
def kuhn():
    return GameTree(KuhnRoot())


def test_excluded_nodes_have_no_effect(kuhn):
    eng = fow_rust.EqEngine([0] * 624, 0)
    kept_roots, iset_id, action_id = add_tree(eng, kuhn)
    junk_roots, _, _ = add_tree(eng, kuhn, sign=-1.0)  # shares every infoset
    w = [1 / 12] * 12
    for _ in range(25):  # junk contaminates the shared infosets
        eng.equilibrium_pass_cf(kept_roots + junk_roots, True, w)
    store = TreeStore(eng)
    keep = store.stable_ids(n for r in kept_roots for n in subtree(eng, r))
    view, remap = store.retain_and_remap(keep)
    assert view.nodes == len(keep) and len(view.root_ids) == 6

    fresh = fow_rust.EqEngine([0] * 624, 0)
    fresh_roots, _, _ = add_tree(fresh, kuhn)
    for _ in range(100):
        eng.equilibrium_pass_cf(list(view.root_ids), True, [1 / 6] * 6)
        fresh.equilibrium_pass_cf(fresh_roots, True, [1 / 6] * 6)
        assert regrets(eng, iset_id, action_id, remap.infoset) == regrets(fresh, iset_id, action_id)
    assert eng.scope_stats()["nodes"] == fresh.scope_stats()["nodes"]


def test_stable_ids_survive_three_remaps(kuhn):
    eng = fow_rust.EqEngine([0] * 624, 0)
    roots, _, _ = add_tree(eng, kuhn)
    store = TreeStore(eng)
    all_stable = set(store.stable_ids(range(eng.scope_stats()["nodes"])))
    keep = set(store.stable_ids(n for r in roots for n in subtree(eng, r)))
    gen = eng.tree_generation()
    for step in range(3):
        view, _ = store.retain_and_remap(sorted(keep))
        assert eng.tree_generation() == gen + step + 1
        survivors = store.stable_ids(range(view.nodes))
        assert set(survivors) == keep
        # the dense ids now point at the same stable ids, and new nodes get fresh ids
        new = eng.add_node(True, True, 0.0, 0.0, 0)
        (fresh_id,) = store.stable_ids([new])
        assert fresh_id not in all_stable
        all_stable.add(fresh_id)
        # next round: drop one root subtree
        drop = set(store.stable_ids(subtree(eng, view.root_ids[0])))
        keep -= drop


def test_partial_child_set_is_rejected(kuhn):
    eng = fow_rust.EqEngine([0] * 624, 0)
    roots, _, _ = add_tree(eng, kuhn)
    keys, children = eng.node_children(roots[0])
    keep = TreeStore(eng).stable_ids([roots[0], children[0]])
    with pytest.raises(ValueError, match="keeps 1 of 2 children"):
        eng.retain_and_remap(keep)


def test_dropping_all_children_makes_a_leaf(kuhn):
    eng = fow_rust.EqEngine([0] * 624, 0)
    roots, _, _ = add_tree(eng, kuhn)
    store = TreeStore(eng)
    view, _ = store.retain_and_remap(store.stable_ids([roots[0]]))
    assert view.nodes == 1 and eng.node_children(view.root_ids[0]) == ([], [])


def test_snapshot_is_immutable_under_later_passes(kuhn):
    eng = fow_rust.EqEngine([0] * 624, 0)
    roots, _, _ = add_tree(eng, kuhn)
    for _ in range(5):
        eng.equilibrium_pass_cf(roots, True, [1 / 6] * 6)
    store = TreeStore(eng)
    snap = store.snapshot(roots, True)
    frozen = {i: dict(a) for i, a in snap.strategies.items()}, snap.root_values
    for _ in range(50):
        eng.equilibrium_pass_cf(roots, True, [1 / 6] * 6)
    assert ({i: dict(a) for i, a in snap.strategies.items()}, snap.root_values) == frozen
    assert store.snapshot(roots, True).strategies != snap.strategies
    with pytest.raises(TypeError):
        snap.strategies[0] = {}
