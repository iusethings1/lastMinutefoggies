"""Reference full-width PCFR+ and Nash-gap checks (Obscuro parity K1.4)."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from fow_chess.cfr.exploitability import best_response_value, nash_gap
from fow_chess.cfr.reference_pcfr import GameTree, ReferencePCFRPlus
from test_cfr_kuhn import KuhnRoot

J, Q, K = 0, 1, 2


@pytest.fixture(scope="module")
def kuhn():
    tree = GameTree(KuhnRoot())
    solver = ReferencePCFRPlus(tree)
    gaps = []
    for _ in range(2000):
        result = solver.solve_iteration()
        if result.iteration in (10, 100, 2000):
            gaps.append(nash_gap(tree, result.average))
    return tree, result, gaps


def test_kuhn_tree_has_12_infosets(kuhn):
    tree, _, _ = kuhn
    assert len(tree.actions) == 12


def test_kuhn_average_value_and_gap(kuhn):
    tree, result, gaps = kuhn
    assert tree.value(result.average) == pytest.approx(-1 / 18, abs=1e-3)
    assert gaps[-1] < 1e-3
    assert gaps[0] > gaps[1] > gaps[2]


def test_kuhn_player1_unique_equilibrium_actions(kuhn):
    # Player 1's equilibrium strategy in Kuhn poker is unique.
    _, result, _ = kuhn
    avg = result.average
    assert avg[(1, J, ("bet",))]["fold"] == pytest.approx(1, abs=1e-2)
    assert avg[(1, Q, ("bet",))]["call"] == pytest.approx(1 / 3, abs=1e-2)
    assert avg[(1, K, ("bet",))]["call"] == pytest.approx(1, abs=1e-2)
    assert avg[(1, J, ("check",))]["bet"] == pytest.approx(1 / 3, abs=1e-2)
    assert avg[(1, K, ("check",))]["bet"] == pytest.approx(1, abs=1e-2)


def test_last_iterate_gap_is_reported_not_assumed(kuhn):
    tree, result, _ = kuhn
    gap = nash_gap(tree, result.last_iterate)
    assert gap >= -1e-12  # a valid gap; convergence of the last iterate is not asserted


# -- matching pennies: exact Nash-gap values ---------------------------------


@dataclass(frozen=True)
class Pennies:
    history: tuple = ()
    is_chance: bool = False

    @property
    def to_move(self):
        return len(self.history)

    @property
    def is_terminal(self):
        return len(self.history) == 2

    def terminal_value(self, player):
        u0 = 1.0 if self.history[0] == self.history[1] else -1.0
        return u0 if player == 0 else -u0

    def legal_moves(self):
        return ["H", "T"]

    def info_set_id(self):
        return self.to_move  # player 1 does not see player 0's coin

    def apply(self, a):
        return Pennies(self.history + (a,))


def test_matching_pennies_gaps():
    tree = GameTree(Pennies())
    uniform = {0: {"H": 0.5, "T": 0.5}, 1: {"H": 0.5, "T": 0.5}}
    pure = {0: {"H": 1.0, "T": 0.0}, 1: {"H": 1.0, "T": 0.0}}
    assert nash_gap(tree, uniform) == pytest.approx(0)
    assert best_response_value(tree, pure, 0) == pytest.approx(1)
    assert best_response_value(tree, pure, 1) == pytest.approx(-1)
    assert nash_gap(tree, pure) == pytest.approx(2)


# -- synthetic multi-root game: nonuniform chance over hidden root worlds -----

PAYOFF = {  # world -> (p0 action, p1 action) -> u0
    0: {("L", "l"): 2, ("L", "r"): -1, ("R", "l"): -2, ("R", "r"): 1},
    1: {("L", "l"): -1, ("L", "r"): 3, ("R", "l"): 0, ("R", "r"): -2},
    2: {("L", "l"): 1, ("L", "r"): 0, ("R", "l"): -3, ("R", "r"): 4},
}


@dataclass(frozen=True)
class Worlds:
    """Chance picks a hidden world; P0 acts blind; P1 sees world and P0's move."""

    world: int | None = None
    history: tuple = ()

    @property
    def is_chance(self):
        return self.world is None

    def chance_outcomes(self):
        return [(0, 0.5), (1, 0.3), (2, 0.2)]

    @property
    def to_move(self):
        return len(self.history)

    @property
    def is_terminal(self):
        return len(self.history) == 2

    def terminal_value(self, player):
        u0 = PAYOFF[self.world][self.history]
        return u0 if player == 0 else -u0

    def legal_moves(self):
        return ["L", "R"] if not self.history else ["l", "r"]

    def info_set_id(self):
        return ("p0",) if not self.history else ("p1", self.world, self.history)

    def apply(self, a):
        return Worlds(a, ()) if self.is_chance else Worlds(self.world, self.history + (a,))


def test_multi_root_chance_game_converges():
    tree = GameTree(Worlds())
    result = ReferencePCFRPlus(tree).solve(3000)
    assert nash_gap(tree, result.average) < 1e-3
    # P1 sees everything, so P1 best-responds per world; check it is pure.
    for key, strat in result.average.items():
        if key[0] == "p1":
            assert max(strat.values()) == pytest.approx(1, abs=1e-2)


def test_solver_is_deterministic():
    a = ReferencePCFRPlus(GameTree(Worlds())).solve(50)
    b = ReferencePCFRPlus(GameTree(Worlds())).solve(50)
    assert a.last_iterate == b.last_iterate and a.average == b.average


# -- zero counterfactual reach produces a zero regret update -----------------


@dataclass(frozen=True)
class Dominated:
    """P0's R is strictly dominated; P1's infoset after R loses all reach."""

    history: tuple = ()
    is_chance: bool = False

    @property
    def to_move(self):
        return len(self.history)

    @property
    def is_terminal(self):
        return len(self.history) == 2

    def terminal_value(self, player):
        u0 = {("L", "a"): 1, ("L", "b"): 2, ("R", "a"): -5, ("R", "b"): -3}[self.history]
        return u0 if player == 0 else -u0

    def legal_moves(self):
        return ["L", "R"] if not self.history else ["a", "b"]

    def info_set_id(self):
        return self.history

    def apply(self, a):
        return Dominated(self.history + (a,))


def test_zero_reach_infoset_keeps_regret():
    solver = ReferencePCFRPlus(GameTree(Dominated()))
    for _ in range(5):
        result = solver.solve_iteration()
    assert result.last_iterate[()]["R"] == 0.0
    assert result.cf_reach[("R",)] == 0.0
    frozen = dict(solver.state.regret[("R",)])
    result = solver.solve_iteration()
    assert result.cfv[("R",)] == {"a": 0.0, "b": 0.0}
    assert solver.state.regret[("R",)] == frozen


# -- partial (zero-reach) pruning: exact for regrets and the last iterate -----


@pytest.mark.parametrize("game", [KuhnRoot, Worlds, Dominated])
def test_zero_reach_pruning_matches_unpruned(game):
    full = ReferencePCFRPlus(GameTree(game()))
    pruned = ReferencePCFRPlus(GameTree(game()), prune_zero_reach=True)
    for _ in range(300):
        a, b = full.solve_iteration(), pruned.solve_iteration()
        assert a.last_iterate == b.last_iterate
        assert full.state.regret == pruned.state.regret
        assert full.state.last_instant_regret == pruned.state.last_instant_regret
        assert full.current == pruned.current
    assert pruned.nodes_visited < full.nodes_visited
