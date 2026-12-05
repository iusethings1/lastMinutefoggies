"""Exact feasible COURSE STATES, separately from modeled private search histories.

Different enemy histories reaching the same future-relevant game state merge.
The stored enemy private history is only a feasible representative; a newly
sampled search root explicitly assumes enemy perfect information (C.1). It is
never substituted for an old retained search history or a Bayesian posterior.
"""
from collections import Counter
from dataclasses import dataclass, replace

import chess
from referee import fow_moves, observation, outcome, position_key
from analysis.obscuro_chess_game import (ExactBelief, ChessHistory, ResourceLimit,
    InconsistentObservation, _advance_history, _validate_history, _view, _positive_int)


def relevant_positions(record):
    """Repetition keys since the last irreversible transition.

    Captures/pawn moves reset the halfmove clock. Earlier positions cannot be
    revisited after either. Castling rights only disappear, so keys with older
    rights cannot recur either. This uses referee keys, never orthodox check/EP
    legality; retaining extra EP keys is conservative and exact.
    """
    board = record.board()
    tail = record.positions[-(board.halfmove_clock+1):]
    rights = position_key(board)[2]
    return tuple(p for p in tail if p[2] == rights)


def course_state_key(record):
    return (record.fen, tuple(sorted((repr(p), n) for p, n in Counter(relevant_positions(record)).items())))


@dataclass(frozen=True)
class ExactStateBelief:
    perspective: bool
    histories: tuple
    max_states: int
    provenance: str = 'explicit-state-support'

    def __post_init__(self):
        object.__setattr__(self, 'histories', tuple(self.histories))
        _positive_int(self.max_states, 'max_states')
        if (type(self.perspective) is not bool or not self.histories
                or len(self.histories) > self.max_states
                or any(not isinstance(h, ChessHistory) for h in self.histories)):
            raise ValueError('Complete state support needs typed representatives within its resource bound')
        if len({course_state_key(h) for h in self.histories}) != len(self.histories):
            raise ValueError('Duplicate future-relevant states in projected belief')
        if len({h.private[0] for h in self.histories}) != 1:
            raise ValueError('State support must share the actual complete private observation/action history')
        for h in self.histories:
            _validate_history(h, self.perspective)

    @classmethod
    def initial(cls, perspective, *, max_states=100000):
        initial = ExactBelief.initial(perspective)
        return cls(perspective, initial.histories, max_states, 'enumerated-from-known-start')

    @property
    def current_private(self):
        return self.histories[0].private[0]

    @property
    def current_observation(self):
        return next(e.value for e in reversed(self.current_private.events)
                    if e.kind == 'observation' and len(e.value) == 64)

    @property
    def exactness(self):
        return ('exact-compatible-course-states-from-known-start' if self.provenance == 'enumerated-from-known-start'
                else 'explicit-state-support-completeness-not-established')

    @property
    def state_keys(self):
        """course_state_key of each history, aligned with ``histories``."""
        keys = self.__dict__.get('_keys')
        if keys is None:
            keys = tuple(course_state_key(h) for h in self.histories)
            object.__setattr__(self, '_keys', keys)
        return keys

    @property
    def size(self):
        return len(self.histories)

    def sample_roots(self, rng, need, represented):
        """Uniform sample without replacement of states not represented by
        the given records, in key order (C.1 root supplementation)."""
        excluded = {course_state_key(r) for r in represented}
        pool = dict(zip(self.state_keys, self.histories))
        candidates = [pool[key] for key in sorted(pool) if key not in excluded]
        return rng.sample(candidates, min(need, len(candidates)))

    def advance(self, view, *, own_action=None, ongoing=True):
        """Same result as ``advance_reference``, without redundant work.

        Each parent board is parsed once and children are pushed on copies; our
        observation filters a child before its history is built; the history
        is built once with its projected repetition positions; and the result
        skips __post_init__ re-validation, whose invariants hold by
        construction (unique keys, canonical observations, shared private[0]).
        Post-terminal modelling (ongoing=False) uses the reference path.
        """
        if ongoing is not True:
            return self.advance_reference(view, own_action=own_action, ongoing=ongoing)
        view = _view(view)
        boards = [h.board() for h in self.histories]
        turns = {b.turn for b in boards}
        if len(turns) != 1:
            raise ValueError('Feasible states must have one public turn')
        own = next(iter(turns)) == self.perspective
        if own != (own_action is not None):
            raise ValueError('Own action is required exactly on our move transition')
        if own and (not isinstance(own_action, str) or chess.Move.from_uci(own_action).uci() != own_action):
            raise ValueError('Canonical UCI own action required')
        persp = self.perspective
        actor = 0 if own else 1
        compatible = {}
        for record, board in zip(self.histories, boards):
            if outcome(board, Counter(record.positions)) is not None:
                continue
            actions = sorted(m.uci() for m in fow_moves(board))
            if own:
                if own_action not in actions:
                    raise ValueError('Own executable action must be legal in every feasible state')
                actions = (own_action,)
            for action in actions:
                child_board = board.copy(stack=False)
                child_board.push(chess.Move.from_uci(action))
                ours = observation(child_board, persp)
                if ours != view:
                    continue
                last = position_key(child_board)
                positions = record.positions + (last,)
                if outcome(child_board, Counter(positions)) is not None:
                    continue
                private = list(record.private)
                private[actor] = private[actor].act(action)
                private[0] = private[0].observe(ours)
                private[1] = private[1].observe(observation(child_board, not persp))
                tail = positions[-(child_board.halfmove_clock+1):]
                relevant = tuple(q for q in tail if q[2] == last[2])
                child = ChessHistory(record.history + '/' + action, child_board.fen(en_passant='fen'),
                                     tuple(private), relevant)
                key = (child.fen, tuple(sorted((repr(q), n) for q, n in Counter(relevant).items())))
                previous = compatible.get(key)
                if previous is None or child.history < previous.history:
                    compatible[key] = child
                if len(compatible) > self.max_states:
                    raise ResourceLimit('Exact feasible-state limit exceeded; no support truncation performed')
        if not compatible:
            raise InconsistentObservation('No feasible state after private observation')
        keys = tuple(sorted(compatible))
        result = object.__new__(ExactStateBelief)
        for name, value in (('perspective', persp), ('histories', tuple(compatible[k] for k in keys)),
                            ('max_states', self.max_states), ('provenance', self.provenance), ('_keys', keys)):
            object.__setattr__(result, name, value)
        return result

    def advance_reference(self, view, *, own_action=None, ongoing=True):
        view = _view(view)
        if type(ongoing) is not bool:
            raise ValueError('Explicit boolean public continuation status required')
        turns = {h.board().turn for h in self.histories}
        if len(turns) != 1:
            raise ValueError('Feasible states must have one public turn')
        own = next(iter(turns)) == self.perspective
        if own != (own_action is not None):
            raise ValueError('Own action is required exactly on our move transition')
        if own and (not isinstance(own_action, str) or chess.Move.from_uci(own_action).uci() != own_action):
            raise ValueError('Canonical UCI own action required')
        compatible = {}
        for record in self.histories:
            board = record.board()
            if outcome(board, Counter(record.positions)) is not None:
                continue
            actions = sorted(m.uci() for m in fow_moves(board))
            if own:
                if own_action not in actions:
                    raise ValueError('Own executable action must be legal in every feasible state')
                actions = (own_action,)
            for action in actions:
                child = _advance_history(record, action, self.perspective)
                next_board = child.board()
                if observation(next_board, self.perspective) != view:
                    continue
                if ongoing and outcome(next_board, Counter(child.positions)) is not None:
                    continue
                child = replace(child, positions=relevant_positions(child))
                key = course_state_key(child)
                previous = compatible.get(key)
                if previous is None or child.history < previous.history:
                    compatible[key] = child
                if len(compatible) > self.max_states:
                    raise ResourceLimit('Exact feasible-state limit exceeded; no support truncation performed')
        if not compatible:
            raise InconsistentObservation('No feasible state after private observation')
        return ExactStateBelief(self.perspective,
            tuple(compatible[k] for k in sorted(compatible)), self.max_states, self.provenance)


class NativeStateBelief:
    """``ExactStateBelief`` backed by ``fow_rust.CourseStateBelief``.

    Same exact support, representatives and key order (differential tests in
    ``analysis/test_obscuro_native_belief.py``), without materializing every
    state: records are built only for sampled roots, and the opponent's
    private history is replayed natively along the representative history.
    """

    def __init__(self, perspective, native, current_private, max_states, provenance):
        self.perspective, self.max_states, self.provenance = perspective, max_states, provenance
        self._native, self.current_private = native, current_private

    @classmethod
    def initial(cls, perspective, *, max_states=100000):
        import fow_rust
        _positive_int(max_states, 'max_states')
        reference = ExactStateBelief.initial(perspective, max_states=max_states)
        return cls(perspective, fow_rust.CourseStateBelief(perspective, max_states),
                   reference.current_private, max_states, reference.provenance)

    current_observation = ExactStateBelief.current_observation
    exactness = ExactStateBelief.exactness

    @property
    def size(self):
        return self._native.size()

    def record(self, i):
        from analysis.obscuro_reuse import PrivateEvent, PrivateHistory
        history, fen, positions, events = self._native.record(i)
        opponent = PrivateHistory(tuple(PrivateEvent(kind, value) for kind, value in events))
        return ChessHistory(history, fen, (self.current_private, opponent), tuple(positions))

    @property
    def histories(self):
        """Every state, materialized (costly: for tests and small beliefs)."""
        return tuple(self.record(i) for i in range(self.size))

    def sample_roots(self, rng, need, represented):
        """Same draw as ``ExactStateBelief.sample_roots`` for the same rng."""
        excluded = sorted({i for r in represented
                           if (i := self._native.index_of(r.fen, list(relevant_positions(r)))) is not None})
        available = self.size - len(excluded)
        out = []
        for j in rng.sample(range(available), min(need, available)):
            for e in excluded:  # candidate j -> state index, skipping excluded
                if e <= j:
                    j += 1
                else:
                    break
            out.append(self.record(j))
        return out

    def advance(self, view, *, own_action=None, ongoing=True):
        if ongoing is not True:
            raise ValueError('Native belief models ongoing play only; use ExactStateBelief.advance_reference')
        view = _view(view)
        result = self._native.advance(view, own_action)
        if result == 'limit':
            raise ResourceLimit('Exact feasible-state limit exceeded; no support truncation performed')
        if result == 'empty':
            raise InconsistentObservation('No feasible state after private observation')
        private = self.current_private
        if own_action is not None:
            private = private.act(own_action)
        return NativeStateBelief(self.perspective, result, private.observe(view),
                                 self.max_states, self.provenance)
