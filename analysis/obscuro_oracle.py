"""Independent exact zero-sum oracle for tiny perfect-recall games.

Pure plans enforce information constraints. Normal-form minimax is solved by
rational LP vertex enumeration, not CFR, Misty traversal, or a neural evaluator.
This is deliberately exponential reference infrastructure, not a live solver.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations, product
from math import comb, prod
from typing import Union


def rational(value):
    """Keep supplied decimal literals decimal rather than binary-float fractions."""
    return value if isinstance(value, Fraction) else Fraction(str(value))


def _distribution(values, size):
    result = tuple(map(rational, values))
    if len(result) != size or any(x < 0 for x in result) or sum(result) != 1:
        raise ValueError("Expected a nonnegative probability distribution summing to one")
    return result


def _matrix(payoffs):
    matrix = tuple(tuple(map(rational, row)) for row in payoffs)
    if not matrix or not matrix[0] or any(len(row) != len(matrix[0]) for row in matrix):
        raise ValueError("Expected a nonempty rectangular payoff matrix")
    return matrix


def _linear_solve(rows, rhs):
    """Exact Gauss-Jordan elimination; singular active constraints are skipped."""
    n = len(rhs)
    work = [list(row) + [value] for row, value in zip(rows, rhs)]
    for col in range(n):
        pivot = next((i for i in range(col, n) if work[i][col]), None)
        if pivot is None:
            return None
        work[col], work[pivot] = work[pivot], work[col]
        scale = work[col][col]
        work[col] = [x / scale for x in work[col]]
        for i in range(n):
            if i == col:
                continue
            scale = work[i][col]
            work[i] = [x - scale * y for x, y in zip(work[i], work[col])]
    return tuple(row[-1] for row in work)


def _maximin(matrix, max_vertices):
    """max v subject to p>=0, sum p=1 and p*A[:,j]>=v for every j."""
    m, n = len(matrix), len(matrix[0])
    if comb(m + n, m) > max_vertices:
        raise ValueError("Game exceeds the tiny-oracle vertex budget")
    zero = Fraction(0)
    # Each candidate vertex fixes m inequalities in addition to sum(p)=1.
    constraints = []
    for i in range(m):
        constraints.append(tuple(Fraction(i == k) for k in range(m)) + (zero,))
    for j in range(n):
        constraints.append(tuple(matrix[i][j] for i in range(m)) + (Fraction(-1),))
    best = None
    for active in combinations(constraints, m):
        solution = _linear_solve([(Fraction(1),) * m + (zero,), *active],
                                 [Fraction(1), *([zero] * m)])
        if solution is None:
            continue
        policy, value = solution[:-1], solution[-1]
        if any(p < 0 for p in policy):
            continue
        if any(sum(policy[i] * matrix[i][j] for i in range(m)) < value for j in range(n)):
            continue
        if best is None or value > best[1]:
            best = policy, value
    if best is None:
        raise ArithmeticError("No feasible minimax vertex found")
    return best


@dataclass(frozen=True)
class ProfileMetrics:
    value: Fraction
    best_row_value: Fraction
    best_column_value: Fraction
    row_gain: Fraction
    column_gain: Fraction
    nash_gap: Fraction


def profile_metrics(payoffs, row, column):
    """Exact unilateral deviations: row maximizes, column minimizes our utility."""
    matrix = _matrix(payoffs)
    m, n = len(matrix), len(matrix[0])
    p, q = _distribution(row, m), _distribution(column, n)
    value = sum(p[i] * q[j] * matrix[i][j] for i in range(m) for j in range(n))
    high = max(sum(q[j] * matrix[i][j] for j in range(n)) for i in range(m))
    low = min(sum(p[i] * matrix[i][j] for i in range(m)) for j in range(n))
    return ProfileMetrics(value, high, low, high-value, value-low, high-low)


@dataclass(frozen=True)
class Equilibrium:
    row: tuple[Fraction, ...]
    column: tuple[Fraction, ...]
    value: Fraction


def solve_zero_sum(payoffs, *, max_vertices=100000):
    matrix = _matrix(payoffs)
    if max(len(matrix), len(matrix[0])) > 12:
        raise ValueError("Game exceeds the tiny-oracle action budget (12 per player)")
    row, value = _maximin(matrix, max_vertices)
    # Solve the dual via the opponent's maximization game -A^T.
    negated_transpose = tuple(tuple(-matrix[i][j] for i in range(len(matrix)))
                             for j in range(len(matrix[0])))
    column, opponent_value = _maximin(negated_transpose, max_vertices)
    if value != -opponent_value or profile_metrics(matrix, row, column).nash_gap != 0:
        raise ArithmeticError("Primal/dual or best-response certificate disagrees")
    return Equilibrium(row, column, value)


@dataclass(frozen=True)
class Terminal:
    value: Fraction  # Utility to player 0, not the active player.


@dataclass(frozen=True)
class Decision:
    player: int
    infoset: str
    actions: tuple[tuple[str, Node], ...]


@dataclass(frozen=True)
class Chance:
    outcomes: tuple[tuple[Fraction, Node], ...]


Node = Union[Terminal, Decision, Chance]


@dataclass(frozen=True)
class NormalForm:
    payoffs: tuple[tuple[Fraction, ...], ...]
    row_plans: tuple[dict[str, str], ...]
    column_plans: tuple[dict[str, str], ...]


def normal_form(root: Node, *, max_plans=256):
    """Enumerate complete deterministic plans, with one action per infoset.

    The caller supplies information partitions. Validate consistent legal actions
    and perfect recall instead of inferring infosets from physical state.
    """
    infosets = ({}, {})
    recalls = ({}, {})

    def visit(node, memory, ancestors):
        if id(node) in ancestors:
            raise ValueError("Game must be an acyclic finite tree/DAG")
        ancestors = ancestors | {id(node)}
        if isinstance(node, Terminal):
            rational(node.value)
        elif isinstance(node, Chance):
            _distribution([p for p, _ in node.outcomes], len(node.outcomes))
            for _, child in node.outcomes:
                visit(child, memory, ancestors)
        elif isinstance(node, Decision):
            if node.player not in (0, 1) or not node.actions:
                raise ValueError("Decision needs player 0/1 and at least one action")
            actions = tuple(a for a, _ in node.actions)
            if len(set(actions)) != len(actions):
                raise ValueError("Duplicate action in infoset")
            known = infosets[node.player].setdefault(node.infoset, actions)
            if set(known) != set(actions):
                raise ValueError("Infoset has inconsistent legal actions")
            prior = recalls[node.player].setdefault(node.infoset, memory[node.player])
            if prior != memory[node.player]:
                raise ValueError("Infoset violates perfect recall of own decisions/actions")
            for action, child in node.actions:
                next_memory = list(memory)
                next_memory[node.player] += ((node.infoset, action),)
                visit(child, tuple(next_memory), ancestors)
        else:
            raise TypeError("Unknown game node")

    visit(root, ((), ()), frozenset())

    def plans(partition):
        keys = tuple(partition)
        if prod(len(partition[k]) for k in keys) > max_plans:
            raise ValueError("Game exceeds the tiny-oracle pure-plan budget")
        return tuple(dict(zip(keys, actions)) for actions in product(*(partition[k] for k in keys)))

    row, column = plans(infosets[0]), plans(infosets[1])

    def payoff(node, strategies):
        if isinstance(node, Terminal):
            return rational(node.value)
        if isinstance(node, Chance):
            return sum(rational(p) * payoff(child, strategies) for p, child in node.outcomes)
        chosen = strategies[node.player][node.infoset]
        return payoff(next(child for action, child in node.actions if action == chosen), strategies)

    matrix = tuple(tuple(payoff(root, (p, q)) for q in column) for p in row)
    return NormalForm(matrix, row, column)
