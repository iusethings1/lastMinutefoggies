"""P5 explicit Maxmargin game and same-turn continuous root transition reference.

This module consumes validated root policies; it does not implement native
PCFR+ or convert arbitrary mixed plans into behavioral continuation policies.
The saved OLD blueprint remains separate from current continuation policies.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json

from analysis.obscuro_oracle import Decision, normal_form, rational, solve_zero_sum
from analysis.obscuro_resolve import ResolveGadget, SharedContinuation
from analysis.obscuro_reuse import InfoPolicy


MAXMARGIN_ROOT = ("maxmargin-root",)


def _probabilities(values, keys, *, normalized):
    """Copy named probabilities exactly; never clamp or renormalize inputs."""
    pairs = tuple(values.items()) if hasattr(values, "items") else tuple(values)
    result = tuple(sorted((key, rational(value)) for key, value in pairs))
    mapping = dict(result)
    if (len(mapping) != len(result) or set(mapping) != set(keys)
            or any(not 0 <= p <= 1 for p in mapping.values())
            or (normalized and sum(mapping.values()) != 1)):
        raise ValueError("Root probabilities must cover exactly the expected keys and valid mass")
    return result


def continuation_fingerprint(continuation):
    """Identity of OLD blueprint, topology, root partitions/weights and alternates."""
    return hashlib.sha256(json.dumps(dict(
        blueprint=continuation.snapshot.profile_fingerprint(),
        groups=[(g.infoset, g.histories, [(h, str(p)) for h, p in g.chance],
                 str(g.alternate_us), str(g.opponent_sequence_reach)) for g in continuation.groups],
    ), sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class MaxmarginSolution:
    normal_form: object
    equilibrium: object
    margin_objective_us: Fraction
    game_id: str


@dataclass(frozen=True)
class MaxmarginGadget:
    continuation: SharedContinuation

    def oracle_game(self):
        # Opponent selects J. Our payoff adjustment is -alternate_us(J),
        # so the full game's value is exactly the minimum-margin objective.
        return Decision(1, MAXMARGIN_ROOT, tuple(
            (g.infoset, self.continuation.group_game(g, shift_us=-g.alternate_us))
            for g in self.continuation.groups))

    def solve(self):
        nf = normal_form(self.oracle_game())
        equilibrium = solve_zero_sum(nf.payoffs)
        return MaxmarginSolution(nf, equilibrium, equilibrium.value,
                                 continuation_fingerprint(self.continuation))


def _root_marginal(solution, infoset, actions):
    """Marginal of an opponent root decision before any own decision sequence.

    Only gadget-root policies are extracted. Applying this marginal formula at
    arbitrary continuation infosets would require own-sequence conditioning.
    """
    plans = solution.normal_form.column_plans
    weights = tuple(map(rational, solution.equilibrium.column))
    if (len(plans) != len(weights) or any(p < 0 for p in weights) or sum(weights) != 1
            or any(infoset not in plan or plan[infoset] not in actions for plan in plans)):
        raise ValueError("Solution lacks a valid gadget-root plan distribution")
    return {action: sum(p for plan, p in zip(plans, weights) if plan[infoset] == action)
            for action in actions}


def maxmargin_root_policy(solution, continuation):
    if (solution.game_id != continuation_fingerprint(continuation)
            or solution.normal_form != normal_form(MaxmarginGadget(continuation).oracle_game())):
        raise ValueError("Stale Maxmargin solution belongs to a different root game")
    return _root_marginal(solution, MAXMARGIN_ROOT, tuple(g.infoset for g in continuation.groups))


def resolve_enter_policy(solution, continuation):
    # P4's solution has no context-ID field; compare its complete bounded normal
    # form to the requested game rather than trusting matching root labels.
    if solution.normal_form != normal_form(ResolveGadget(continuation).oracle_game()):
        raise ValueError("Stale Resolve solution belongs to a different root game")
    return {g.infoset: _root_marginal(solution, ("resolve-enter", g.infoset), ("exit", "play"))["play"]
            for g in continuation.groups}


@dataclass(frozen=True)
class RootTransition:
    game_id: str
    alpha: tuple[tuple[str, Fraction], ...]
    resolve_enter: tuple[tuple[str, Fraction], ...]
    maxmargin_policy: tuple[tuple[str, Fraction], ...]
    pmax: Fraction
    weights: tuple[tuple[str, Fraction], ...]
    mode: str

    def __post_init__(self):
        alpha_pairs = tuple(self.alpha)
        keys = tuple(key for key, _ in alpha_pairs)
        if not keys or not isinstance(self.game_id, str) or not self.game_id:
            raise ValueError("Transition needs root identities and game provenance")
        alpha = _probabilities(alpha_pairs, keys, normalized=True)
        enters = _probabilities(self.resolve_enter, keys, normalized=False)
        maximum = _probabilities(self.maxmargin_policy, keys, normalized=True)
        weights = _probabilities(self.weights, keys, normalized=False)
        pmax = rational(self.pmax)
        prior, entry, mm = dict(alpha), dict(enters), dict(maximum)
        expected = tuple((j, pmax*prior[j]*entry[j] + (1-pmax)*mm[j]) for j, _ in alpha)
        mode = "maxmargin" if pmax == 0 else "resolve" if pmax == 1 else "blend"
        if pmax != max(entry.values()) or weights != expected or self.mode != mode:
            raise ValueError("Transition receipt disagrees with continuous root formula/mode")
        for name, value in (("alpha", alpha), ("resolve_enter", enters),
                            ("maxmargin_policy", maximum), ("weights", weights), ("pmax", pmax)):
            object.__setattr__(self, name, value)

    @property
    def mass(self):
        return sum(p for _, p in self.weights)


def blend_root_policies(continuation, resolve_enter, maxmargin_policy):
    """Figure 10's unnormalized blend, including exact endpoint classification."""
    keys = tuple(g.infoset for g in continuation.groups)
    enters = _probabilities(resolve_enter, keys, normalized=False)
    maximum = _probabilities(maxmargin_policy, keys, normalized=True)
    alpha = ResolveGadget(continuation).distribution.alpha
    enter, mm, prior = dict(enters), dict(maximum), dict(alpha)
    pmax = max(enter.values())
    weights = tuple((j, pmax*prior[j]*enter[j] + (1-pmax)*mm[j]) for j in keys)
    mode = "maxmargin" if pmax == 0 else "resolve" if pmax == 1 else "blend"
    return RootTransition(continuation_fingerprint(continuation), alpha, enters, maximum,
                          pmax, weights, mode)


@dataclass(frozen=True)
class ContinuationPolicy:
    """Current behavioral policies, separate from the immutable old blueprint."""
    records: tuple[InfoPolicy, ...]

    def __post_init__(self):
        copied = tuple(InfoPolicy(p.player, p.infoset, tuple(p.actions)) for p in self.records)
        object.__setattr__(self, "records", tuple(sorted(copied, key=lambda p: (p.player, p.infoset))))
        if len({(p.player, p.infoset) for p in copied}) != len(copied):
            raise ValueError("One current policy per continuation infoset is required")

    def policy_map(self):
        return {(p.player, p.infoset): dict(p.actions) for p in self.records}

    def fingerprint(self):
        return hashlib.sha256(json.dumps([(p.player, p.infoset, sorted((a, str(v)) for a, v in p.actions))
                                         for p in self.records]).encode()).hexdigest()


def _current_policy(continuation, supplied):
    nodes = continuation.snapshot.forest.by_id()
    active = continuation.snapshot.forest.descendants(
        h for group in continuation.groups for h in group.histories)
    expected = {}
    for h in active:
        n = nodes[h]
        if n.role in ("us", "opponent"):
            player = 0 if n.role == "us" else 1
            expected[(player, n.infosets[player])] = {e.action for e in n.edges}
    if isinstance(supplied, ContinuationPolicy):
        policy = ContinuationPolicy(supplied.records)
    else:
        policy = ContinuationPolicy(tuple(InfoPolicy(p, info, tuple(distribution.items()))
                                          for (p, info), distribution in supplied.items()))
    mapping = policy.policy_map()
    if set(mapping) != set(expected) or any(set(mapping[key]) != actions for key, actions in expected.items()):
        raise ValueError("Current policy must cover exactly active continuation infosets/actions")
    return policy


@dataclass(frozen=True)
class SearchStep:
    iteration: int
    transition: RootTransition
    policy: ContinuationPolicy

    def __post_init__(self):
        if type(self.iteration) is not int or self.iteration <= 0:
            raise ValueError("Search iteration must be a positive integer")
        if not isinstance(self.transition, RootTransition) or not isinstance(self.policy, ContinuationPolicy):
            raise ValueError("Search step requires validated transition and continuation policy records")


class GadgetSearch:
    """Reference receipts for solver-supplied root/current policies during a turn.

    Both gadget views retain the same continuation. This controller neither
    computes regret updates nor resets continuation policies when modes change.
    Start a NEW instance for changed root objective/scope/alternate semantics.
    """
    def __init__(self, continuation, current_policy=None):
        self._continuation = continuation
        self._resolve = ResolveGadget(continuation)
        self._maxmargin = MaxmarginGadget(continuation)
        self._game_id = continuation_fingerprint(continuation)
        if current_policy is None:
            all_policies = continuation.snapshot.policy_map()
            active = continuation.snapshot.forest.descendants(
                h for group in continuation.groups for h in group.histories)
            required = {(0 if n.role == "us" else 1, n.infosets[0 if n.role == "us" else 1])
                        for n in continuation.snapshot.forest.nodes
                        if n.history in active and n.role in ("us", "opponent")}
            current_policy = {key: value for key, value in all_policies.items() if key in required}
        self._current_policy = _current_policy(continuation, current_policy)
        self._history = ()

    continuation = property(lambda self: self._continuation)
    resolve = property(lambda self: self._resolve)
    maxmargin = property(lambda self: self._maxmargin)
    game_id = property(lambda self: self._game_id)
    current_policy = property(lambda self: self._current_policy)
    history = property(lambda self: self._history)

    def step(self, resolve_enter, maxmargin_policy, *, current_policy=None, expected_game_id=None):
        if (continuation_fingerprint(self.continuation) != self.game_id
                or (expected_game_id is not None and expected_game_id != self.game_id)):
            raise ValueError("Changed scope/objective requires a new search and optimizer context")
        transition = blend_root_policies(self.continuation, resolve_enter, maxmargin_policy)
        policy = self.current_policy if current_policy is None else _current_policy(self.continuation, current_policy)
        result = SearchStep(len(self.history)+1, transition, policy)
        self._current_policy = policy
        self._history += (result,)
        return result
