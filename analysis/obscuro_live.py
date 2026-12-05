"""Experimental finite-horizon native chess integration with persistent blueprints.

Owns modeled histories, never an actual hidden board. The full historical model
is retained for old reach/gift evaluation while a fresh optimizer sees ONLY the
current KLUSS continuation. Full-width finite horizons are a declared development
alternative to incremental GT-CFR, not a benchmark reproduction profile.
"""
from dataclasses import dataclass, replace
from fractions import Fraction
import time

from analysis.obscuro_chess_game import build_chess_game, build_modeled_chess_game, close_archived_infosets
from analysis.obscuro_commit import TimedStep, commit_last
from analysis.obscuro_kluss import HistoryForest
from analysis.obscuro_native_adapter import NativeGame, NativeGadgetSearch
from analysis.obscuro_oracle import Chance, Decision, Terminal
from analysis.obscuro_resolve import SharedContinuation, retained_root_groups
from analysis.obscuro_reuse import freeze_blueprint


def snapshot_game(snapshot):
    nodes = snapshot.forest.by_id()
    def build(history):
        n = nodes[history]
        if n.role in ('terminal', 'leaf'):
            return Terminal(n.value_us)
        if n.role == 'chance':
            return Chance(tuple((e.probability, build(e.child)) for e in n.edges))
        player = 0 if n.role == 'us' else 1
        return Decision(player, n.infosets[player],
                        tuple((e.action, build(e.child)) for e in n.edges))
    return Chance(tuple((p, build(h)) for h, p in snapshot.root_weights))


def capture_policy(snapshot, policy, *, version):
    combined = snapshot.policy_map()
    if not set(policy) <= set(combined):
        raise ValueError('Native policy contains an unknown canonical infoset')
    combined.update(policy)
    return freeze_blueprint(snapshot.forest, dict(snapshot.root_weights), combined,
        snapshot.evidence_map(), version=version, objective=snapshot.objective)


def expansion_policy(game, evaluator, *, old_snapshot=None, active=None):
    """C.5 deterministic first-history best-child seed, once per infoset.

    Existing infosets retain their separate old behavioral seed, never their
    optimizer. For each genuinely new infoset the first stable history ID owns
    initialization, so hidden worlds cannot overwrite a shared minimizer.
    """
    nodes, values = game.snapshot.forest.by_id(), game.child_value_map()
    old = {} if old_snapshot is None else old_snapshot.policy_map()
    recorded = game.snapshot.policy_map()
    policies = {}
    from referee import FowBoard
    for h in sorted(nodes):
        if active is not None and h not in active:
            continue
        n = nodes[h]
        if n.role not in ('us', 'opponent'):
            continue
        player = 0 if n.role == 'us' else 1
        key = (player, n.infosets[player])
        if key in policies:
            continue
        if key in old:
            policies[key] = old[key]
            continue
        choices = values.get(h)
        if choices is None:
            # Historical nodes already captured in the snapshot use their
            # recorded policy. Only this build's expanded nodes are seeded.
            policies[key] = recorded[key]
            continue
        sign = 1 if player == 0 else -1
        best = min(choices, key=lambda a: (-sign*choices[a], a))
        policies[key] = {e.action: Fraction(e.action == best) for e in n.edges}
    return policies


@dataclass(frozen=True)
class LiveResult:
    move: str
    mode: str
    iterations: int
    belief_histories: int
    model_nodes: int
    active_nodes: int
    exactness: str
    trace: object
    elapsed_seconds: float
    search_elapsed_seconds: Fraction


class NativeChessSession:
    def __init__(self, *, evaluator, horizon=2, max_nodes=50000, k=2, seed=0):
        if type(horizon) is not int or horizon < 2:
            raise ValueError('Persistent turn integration needs a horizon of at least two plies')
        if type(seed) is not int:
            raise ValueError('Integer seed required')
        self.evaluator, self.horizon, self.max_nodes = evaluator, horizon, max_nodes
        self.k, self.seed, self.turn = k, seed, 0
        self.saved = None
        self.history_records = {}

    def _prepare(self, belief):
        if self.saved is None:
            game = build_chess_game(belief, horizon=self.horizon,
                leaf_evaluator=self.evaluator, max_nodes=self.max_nodes, version='initial')
            return game, None
        old = self.saved
        old_nodes = old.forest.by_id()
        current = tuple(h.history for h in belief.histories)
        if not set(current) <= old_nodes.keys():
            raise ValueError('Observed history was not modeled; explicit new-root supplementation required')
        if any(old.evidence_map()[h.history][0] != belief.current_private for h in belief.histories):
            raise ValueError('Old-model private evidence disagrees with current observation')
        knowledge = old.forest.knowledge_set(current, self.k)
        active = old.forest.descendants(knowledge)
        children = {e.child for h in active for e in old_nodes[h].edges}
        frontier = tuple(sorted(active - children))
        # Historical groups are computed BEFORE extending any old leaf or
        # changing policies. No rebased root weights can invent omitted reach.
        groups = retained_root_groups(old, frontier)
        records = tuple(self.history_records[h] for h in frontier)
        expanded = build_modeled_chess_game(records, perspective=belief.perspective,
            current_private=belief.current_private, horizon=self.horizon, neighbor_horizon=1,
            leaf_evaluator=self.evaluator, max_nodes=self.max_nodes,
            version='expanded-%s' % self.turn, exactness=belief.exactness)
        replacing = old.forest.descendants(frontier)
        keep = tuple(n for n in old.forest.nodes if n.history not in replacing)
        forest = HistoryForest(keep + expanded.snapshot.forest.nodes)
        if len(forest.nodes) > self.max_nodes:
            from analysis.obscuro_chess_game import ResourceLimit
            raise ResourceLimit('Historical model node limit exceeded; no pruning or belief truncation')
        evidence = {h: v for h, v in old.evidence_map().items() if h not in replacing}
        evidence.update(expanded.snapshot.evidence_map())
        policies = old.policy_map()
        # Remove policies no longer present, then initialize genuinely new
        # acting infosets; old policies remain historical blueprint evidence.
        policies.update(expanded.snapshot.policy_map())
        needed = {(0 if n.role == 'us' else 1, n.infosets[0 if n.role == 'us' else 1])
                  for n in forest.nodes if n.role in ('us', 'opponent')}
        policies = {key: value for key, value in policies.items() if key in needed}
        merged = freeze_blueprint(forest, dict(old.root_weights), policies, evidence,
            version='model-%s' % self.turn, objective=old.objective)
        game = close_archived_infosets(replace(expanded, snapshot=merged),
            self.history_records, perspective=belief.perspective,
            leaf_evaluator=self.evaluator, max_nodes=self.max_nodes,
            version='archive-closed-%s' % self.turn)
        return game, groups

    def choose(self, belief, legal_actions, *, iterations=100, budget_seconds=None):
        """Use a finite iteration budget or explicit search wall budget.

        Game construction precedes the search timer (reported total includes it).
        Every completed native iterate is timestamped. If a pass overruns a wall
        budget, its actual duration is retained and support is measured against
        the requested budget; the driver does not clamp timestamps.
        """
        if type(iterations) is not int or iterations < 1:
            raise ValueError('Positive iteration limit required')
        if budget_seconds is not None and (not isinstance(budget_seconds, (int, float))
                or isinstance(budget_seconds, bool) or not 0 < budget_seconds < float('inf')):
            raise ValueError('Finite positive search budget required')
        total_started = time.monotonic()
        game, groups = self._prepare(belief)
        legal = tuple(legal_actions)
        seed = self.seed + self.turn
        started = time.monotonic_ns()
        if groups is None:
            # First turn has no historical blueprint/v*. Solve the initial
            # bounded game directly, with an explicit initialization trace.
            native = NativeGame(snapshot_game(game.snapshot), seed=seed,
                                initial_policy=expansion_policy(game, self.evaluator))
            for iteration in range(iterations):
                policy = native.step()
                if budget_seconds is not None and (time.monotonic_ns()-started)/1e9 >= budget_seconds:
                    break
            current = policy[(0, game.current_infoset)]
            move = min(current, key=lambda a: (-current[a], a))
            if move not in legal:
                raise ValueError('Initial-game proposal is outside executable legal actions')
            trace = dict(mode='initial-game', proposal=move, committed=move,
                         policy={a: str(p) for a, p in sorted(current.items())},
                         current_infoset=game.current_infoset)
            mode, count, active_count = 'initial-game', iteration+1, len(game.snapshot.forest.nodes)
        else:
            shared = SharedContinuation(game.snapshot, groups)
            active = game.snapshot.forest.descendants(h for g in groups for h in g.histories)
            keys = {(0 if n.role == 'us' else 1, n.infosets[0 if n.role == 'us' else 1])
                    for h, n in game.snapshot.forest.by_id().items()
                    if h in active and n.role in ('us', 'opponent')}
            initial = {key: p for key, p in expansion_policy(game, self.evaluator,
                          old_snapshot=self.saved, active=active).items() if key in keys}
            native = NativeGadgetSearch(shared, seed=seed, initial_policy=initial)
            timed = []
            for iteration in range(iterations):
                step = native.step()
                elapsed = Fraction(time.monotonic_ns()-started, 10**9)
                timed.append(TimedStep(step, elapsed))
                if budget_seconds is not None and elapsed >= Fraction(str(budget_seconds)):
                    break
            # Iteration-limited runs have an observed elapsed search budget.
            # Wall-limited overruns must remain visible. commit_last accepts
            # actual completion past the nominal cutoff explicitly (see driver).
            budget = timed[-1].elapsed_seconds if budget_seconds is None else Fraction(str(budget_seconds))
            trace = commit_last(native.controller, shared, game.current_infoset,
                timed, budget_seconds=budget, legal_actions=legal, seed=seed,
                current_histories=game.current_histories, allow_final_overrun=True)
            move, mode, count = trace.committed, trace.mode, len(timed)
            active_count = len(game.snapshot.forest.descendants(h for g in groups for h in g.histories))
            policy = native.current_policy()
        captured = capture_policy(game.snapshot, policy, version='solved-%s' % self.turn)
        self.saved = captured
        self.history_records.update(game.history_map())
        self.turn += 1
        return LiveResult(move, mode, count, len(belief.histories), len(captured.forest.nodes),
            active_count, belief.exactness, trace, time.monotonic()-total_started,
            Fraction(time.monotonic_ns()-started, 10**9))
