"""Stable-id tree storage over the Rust ``EqEngine`` (Obscuro parity, M2).

Akshat-owned objects of the shared contract (akshat_improvements.md):
``TreeView``, ``IdRemap`` and ``SearchSnapshot``. Which nodes to retain is the
subgame builder's decision (Jesus); this module only carries it out.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Iterable, Mapping


@dataclass(frozen=True)
class IdRemap:
    generation: int
    node: Mapping[int, int]      # old dense id -> new dense id (kept nodes only)
    infoset: Mapping[int, int]   # old infoset id -> new infoset id


@dataclass(frozen=True)
class TreeView:
    generation: int
    root_ids: tuple[int, ...]         # dense ids, valid until the next remap
    root_stable_ids: tuple[int, ...]  # stable ids, valid for the tree's lifetime
    nodes: int


@dataclass(frozen=True)
class SearchSnapshot:
    generation: int
    nodes: int
    cf_iteration: int
    strategies: Mapping[int, Mapping[int, float]]  # infoset -> action key -> prob
    root_stable_ids: tuple[int, ...]
    root_values: tuple[float, ...]                 # perspective POV


class TreeStore:
    def __init__(self, eng):
        self.eng = eng

    def stable_ids(self, dense: Iterable[int]) -> list[int]:
        return self.eng.stable_ids(list(dense))

    def retain_and_remap(self, keep_stable: Iterable[int], reset_regrets: bool = True
                         ) -> tuple[TreeView, IdRemap]:
        roots, node_pairs, iset_pairs = self.eng.retain_and_remap(list(keep_stable), reset_regrets)
        dense_roots = tuple(self.eng.dense_ids(roots))
        gen = self.eng.tree_generation()
        view = TreeView(gen, dense_roots, tuple(roots), len(node_pairs))
        return view, IdRemap(gen, MappingProxyType(dict(node_pairs)), MappingProxyType(dict(iset_pairs)))

    def snapshot(self, root_ids: Iterable[int], perspective_white: bool) -> SearchSnapshot:
        d = self.eng.snapshot(list(root_ids), perspective_white)
        strategies = MappingProxyType({i: MappingProxyType(dict(a)) for i, a in d["strategies"].items()})
        return SearchSnapshot(d["generation"], d["nodes"], d["cf_iteration"], strategies,
                              tuple(d["root_stable_ids"]), tuple(d["root_values"]))
