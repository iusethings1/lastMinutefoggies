"""Reference full-width PCFR+ for small two-player zero-sum games (K1.4).

An independent, deliberately simple solver used to check the production
solver (``EqEngine`` in fow_rust, ``tabular.py``) and to validate equilibria
on toy games. Not used in play.

Algorithm (Farina, Kroer and Sandholm 2021, predictive CFR+), full width with
alternating updates: player 0 updates against the current opponent strategy,
then player 1 against player 0's new strategy. For each infoset I of the
updating player with instantaneous counterfactual regret r_t:

    R_t      = max(R_{t-1} + r_t, 0)
    x_{t+1}  ∝ max(R_t + r_t, 0)     (prediction m_{t+1} = r_t)

uniform when that vector is all zero. ``last_iterate`` is the strategy each
player actually played in the final iteration; ``average`` uses quadratic
weights t^2 (Farina et al. 2021). Zero counterfactual reach yields a zero
regret update, so an unreachable infoset keeps its previous strategy.

Game interface: the duck type from ``cfr/tabular.py`` (``is_terminal``,
``terminal_value(player)``, ``legal_moves()``, ``info_set_id()``,
``apply(action)``, ``to_move``), plus chance nodes with ``is_chance`` and
``chance_outcomes() -> [(outcome, prob)]``. The tree is expanded once.

``prune_zero_reach=True`` is partial pruning (App. C.6; Brown and Sandholm
2015): opponent and chance branches with probability exactly 0 are skipped.
Their counterfactual reach is 0, so the regrets and the last iterate are
unchanged; the PCFR+ prediction of a skipped infoset is set to 0, as an
unpruned pass would. The average strategy is not maintained exactly: own-reach
accumulation inside skipped subtrees is lost.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from .solver_api import IterationResult, SolverState, Strategy


@dataclass
class _Node:
    kind: str  # "chance" | "decision" | "terminal"
    player: object = None
    infoset: object = None
    children: list = None  # [(action_or_outcome, child_index, prob_or_None)]
    utility: float = 0.0  # players[0]'s utility at terminals
    depth: int = 0


class GameTree:
    """Explicit tree of a small game; utilities from ``players[0]``'s view."""

    def __init__(self, root, players=(0, 1)):
        self.players = tuple(players)
        self.nodes: list[_Node] = []
        self.actions: dict = {}  # infoset -> action list
        self.owner: dict = {}  # infoset -> player
        self._build(root, 0)

    def _build(self, game_node, depth) -> int:
        idx = len(self.nodes)
        if getattr(game_node, "is_chance", False):
            node = _Node("chance", children=[], depth=depth)
            self.nodes.append(node)
            for outcome, prob in game_node.chance_outcomes():
                node.children.append((outcome, self._build(game_node.apply(outcome), depth + 1), prob))
        elif game_node.is_terminal:
            self.nodes.append(_Node("terminal", utility=float(game_node.terminal_value(self.players[0])), depth=depth))
        else:
            key, player, moves = game_node.info_set_id(), game_node.to_move, list(game_node.legal_moves())
            if self.actions.setdefault(key, moves) != moves or self.owner.setdefault(key, player) != player:
                raise ValueError(f"infoset {key!r}: inconsistent actions or owner")
            node = _Node("decision", player=player, infoset=key, children=[], depth=depth)
            self.nodes.append(node)
            for a in moves:
                node.children.append((a, self._build(game_node.apply(a), depth + 1), None))
        return idx

    def sign(self, player) -> float:
        return 1.0 if player == self.players[0] else -1.0

    def value(self, profile: Strategy, idx: int = 0) -> float:
        """Expected players[0] utility when both players follow ``profile``."""
        node = self.nodes[idx]
        if node.kind == "terminal":
            return node.utility
        if node.kind == "chance":
            return sum(p * self.value(profile, c) for _, c, p in node.children)
        strat = profile[node.infoset]
        return sum(strat[a] * self.value(profile, c) for a, c, _ in node.children if strat[a] > 0)


def _normalize(vec: dict) -> dict:
    total = sum(vec.values())
    return {a: v / total for a, v in vec.items()} if total > 0 else {a: 1.0 / len(vec) for a in vec}


class ReferencePCFRPlus:
    """Stable single-threaded reference solver: ``solve_iteration`` per call."""

    def __init__(self, tree: GameTree, prune_zero_reach: bool = False):
        self.tree = tree
        self.prune_zero_reach = prune_zero_reach
        self.nodes_visited = 0
        self.state = SolverState()
        for key, acts in tree.actions.items():
            self.state.regret[key] = {a: 0.0 for a in acts}
            self.state.last_instant_regret[key] = {a: 0.0 for a in acts}
            self.state.strategy_sum[key] = {a: 0.0 for a in acts}
        self.current: Strategy = {k: _normalize(dict.fromkeys(a, 0.0)) for k, a in tree.actions.items()}

    def _predicted(self, key) -> dict:
        r, m = self.state.regret[key], self.state.last_instant_regret[key]
        return _normalize({a: max(r[a] + m[a], 0.0) for a in r})

    def _traverse(self, idx, player, own_reach, cf_reach, cfv, reach, cfr_acc):
        """Return ``player``'s expected utility below ``idx``; accumulate CFVs."""
        node = self.tree.nodes[idx]
        self.nodes_visited += 1
        if node.kind == "terminal":
            return self.tree.sign(player) * node.utility
        prune = self.prune_zero_reach
        if node.kind == "chance":
            return sum(p * self._traverse(c, player, own_reach, cf_reach * p, cfv, reach, cfr_acc)
                       for _, c, p in node.children if not (prune and p == 0))
        strat = self.current[node.infoset]
        if node.player != player:
            return sum(strat[a] * self._traverse(c, player, own_reach, cf_reach * strat[a], cfv, reach, cfr_acc)
                       for a, c, _ in node.children if not (prune and strat[a] == 0))
        values = {a: self._traverse(c, player, own_reach * strat[a], cf_reach, cfv, reach, cfr_acc)
                  for a, c, _ in node.children}
        node_value = sum(strat[a] * values[a] for a in values)
        acc = cfv.setdefault(node.infoset, dict.fromkeys(values, 0.0))
        for a, v in values.items():
            acc[a] += cf_reach * v
        cfr_acc[node.infoset] = cfr_acc.get(node.infoset, 0.0) + cf_reach
        reach[node.infoset] = own_reach
        return node_value

    def solve_iteration(self) -> IterationResult:
        t0 = time.monotonic()
        state = self.state
        state.iteration += 1
        t = state.iteration
        played: Strategy = {}
        cfv, reach, cf_reach = {}, {}, {}
        for player in self.tree.players:
            pcfv: dict = {}
            self._traverse(0, player, 1.0, 1.0, pcfv, reach, cf_reach)
            for key, vals in pcfv.items():
                strat = self.current[key]
                node_value = sum(strat[a] * vals[a] for a in vals)
                for a in vals:
                    r = vals[a] - node_value
                    state.regret[key][a] = max(state.regret[key][a] + r, 0.0)
                    state.last_instant_regret[key][a] = r
                for a in vals:
                    state.strategy_sum[key][a] += t * t * reach[key] * strat[a]
                played[key] = dict(strat)
                self.current[key] = self._predicted(key)
            for key, owner in self.tree.owner.items():  # pruned: zero cf reach, so r = 0
                if owner == player and key not in pcfv:
                    played[key] = dict(self.current[key])
                    state.last_instant_regret[key] = dict.fromkeys(state.last_instant_regret[key], 0.0)
                    self.current[key] = self._predicted(key)
            cfv.update(pcfv)
        for key in self.tree.actions:  # unreachable infosets keep their strategy
            played.setdefault(key, dict(self.current[key]))
        return IterationResult(
            last_iterate=played,
            average=self.average(),
            value=self.tree.value(played),
            cfv=cfv,
            reach=reach,
            cf_reach=cf_reach,
            iteration=t,
            elapsed_s=time.monotonic() - t0,
        )

    def average(self) -> Strategy:
        return {k: _normalize(dict(v)) for k, v in self.state.strategy_sum.items()}

    def solve(self, iterations: int) -> IterationResult:
        result = None
        for _ in range(iterations):
            result = self.solve_iteration()
        return result
