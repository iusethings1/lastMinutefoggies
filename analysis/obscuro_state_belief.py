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
