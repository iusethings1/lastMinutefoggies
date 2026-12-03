"""One-ply risk beliefs from legal observations, with explicit approximation.

The default transition prior is uniform over ALL opponent pseudo-legal moves.
An optional history-conditioned opponent model is mixed with uniform mass
before conditioning on the next observation and continuation of the game.
With that model enabled, complete paths remain distinct, including paths with
the same board but different opponent information.
"""
from collections import Counter
from dataclasses import dataclass
import math
import random
import time

import chess
from referee import FowBoard, fow_moves, observation, outcome, position_key
from starters.shared.moves import ObservationTracker


class TrackingStopped(RuntimeError):
    """Support or compute budget failed; callers must use their base policy."""


@dataclass
class BeliefState:
    board: FowBoard
    repetitions: Counter
    weight: float
    history: tuple = ()


def state_key(board, repetitions):
    """Complete future-rule state; distinguish halfmove/repetition context."""
    repetition_key = tuple(sorted((fen, int(turn), rights, -1 if ep is None else ep, count)
                                  for (fen, turn, rights, ep), count in repetitions.items()))
    # Fullmove number has no effect on the game; received ply supplies game cap.
    return (board.board_fen(), bool(board.turn), int(board.castling_rights),
            board.ep_square, board.halfmove_clock, repetition_key)


def observed_placement(view, side):
    """Necessary bitboard constraints before the exact visibility check."""
    seen = {}
    for square, symbol in enumerate(view):
        if symbol != '?':
            seen[symbol] = seen.get(symbol,0) | chess.BB_SQUARES[square]
    own = 0
    pieces = []
    for symbol, squares in seen.items():
        if symbol == '-':
            continue
        piece = chess.Piece.from_symbol(symbol)
        if piece.color == side:
            own |= squares
        pieces.append((piece.piece_type,piece.color,squares))
    return own,seen.get('-',0),pieces


def matches_visibility(board, side, expected):
    """Check the visibility mask after matching all observed square contents."""
    view_board = board
    if side != board.turn:
        view_board = board.copy(stack=False)
        view_board.turn = side
        view_board.ep_square = None
    visible = view_board.occupied_co[side]
    for move in view_board.generate_pseudo_legal_moves():
        target = chess.BB_SQUARES[move.to_square]
        if not (target & expected):
            return False
        visible |= target
        if view_board.ep_square is not None and view_board.is_en_passant(move):
            captured = move.to_square - 8 if side else move.to_square + 8
            visible |= chess.BB_SQUARES[captured]
    return visible == expected


class CompatibleBelief:
    """Start at the public initial position; consume every own observation.

    max_states=None retains exact support under the specified transition prior.
    A cap applies seeded multinomial resampling only AFTER complete conditioning.
    max_expansions/deadline never silently turn a partial expansion into a belief:
    exceeding either stops tracking and makes risk unavailable.
    """
    def __init__(self, side, *, max_states=256, max_expansions=50000, seed=0,
                 max_plies=1000, keep_histories=False, opponent_prior=None,
                 prior_uniform=0.05):
        if max_states is not None and max_states < 1:
            raise ValueError('max_states must be positive or None')
        if max_expansions < 1 or max_plies < 1:
            raise ValueError('Budgets must be positive')
        if not math.isfinite(prior_uniform) or not 0 < prior_uniform <= 1:
            raise ValueError('prior_uniform must be in (0, 1]')
        if opponent_prior is not None and not callable(opponent_prior):
            raise TypeError('opponent_prior must be callable')
        self.side = bool(side)
        board = FowBoard()
        self.states = [BeliefState(board, Counter({position_key(board): 1}), 1.)]
        self.max_states, self.max_expansions, self.max_plies = max_states, max_expansions, max_plies
        self.rng = random.Random(seed)
        self.tracker = ObservationTracker(self.side)
        self.ply = None
        self.pending_move = None
        self.approximate = False
        self.stopped_reason = None
        self.events = []
        self.opponent_prior = opponent_prior
        self.prior_uniform = prior_uniform
        self.keep_histories = keep_histories or opponent_prior is not None
        self.last_expansions = 0

    def _opponent_probabilities(self, history, moves, deadline):
        """Normalize model scores on the full move set, then add support mass.

        The callable receives only a hypothetical UCI path and an immutable
        move tuple, never the new observation being conditioned on. Its output
        must be finite, nonnegative scores aligned with that tuple.
        """
        if not moves:
            return []
        if self.opponent_prior is None or self.prior_uniform == 1:
            return [1 / len(moves)] * len(moves)
        if deadline is not None and time.monotonic() >= deadline:
            self._stop('deadline')
        try:
            scores = [float(p) for p in self.opponent_prior(history, tuple(moves))]
        except TimeoutError:
            self._stop('deadline')
        if deadline is not None and time.monotonic() >= deadline:
            self._stop('deadline')
        if (len(scores) != len(moves)
                or any(not math.isfinite(p) or p < 0 for p in scores)
                or not any(scores)):
            raise ValueError('Opponent prior must return one finite nonnegative score per move, with positive mass')
        # Rescale first so even very large finite scores cannot overflow.
        scale = max(scores)
        total = math.fsum(p / scale for p in scores)
        epsilon = self.prior_uniform
        return [(1 - epsilon) * (p / scale) / total + epsilon / len(moves)
                for p in scores]

    def _stop(self, reason):
        self.stopped_reason = reason
        self.states = []
        raise TrackingStopped(reason)

    def _active(self):
        if self.stopped_reason is not None:
            raise TrackingStopped(self.stopped_reason)

    def record_move(self, move):
        self._active()
        if self.ply is None or (self.ply % 2 == 0) != self.side:
            raise ValueError('Own move can only follow an own-turn observation')
        if self.pending_move is not None:
            raise ValueError('Own move already recorded for this turn')
        move = chess.Move.from_uci(move) if isinstance(move, str) else move
        # Includes visibly suicidal moves: actual execution is observed evidence.
        from starters.shared.moves import candidates
        raw = candidates(self.tracker.current, self.side, self.tracker.rights,
                         self.tracker.previous, apply_king_safety=False)[1]
        if move not in raw:
            raise ValueError('Own move is unavailable from observation history')
        self.pending_move = move
        self.tracker.record_move(move)
        # Do not remove terminal possibilities until another observation arrives.

    def observe(self, view, ply, *, deadline=None):
        self.last_expansions = 0
        self._active()
        expected = 0 if self.ply is None else self.ply + 1
        if ply != expected:
            raise ValueError('Every consecutive own observation is required')
        if len(view) != 64 or not set(view) <= set('?-PNBRQKpnbrqk'):
            raise ValueError('Invalid observation')
        start = time.monotonic()
        if deadline is not None and start >= deadline:
            self._stop('deadline')
        if ply >= self.max_plies:
            self._stop('observation_after_move_cap')
        if self.ply is None:
            if observation(self.states[0].board, self.side) != view:
                self._stop('initial_observation_mismatch')
            self.ply = 0
            self.tracker.observe(view)
            event = dict(ply=0, states=1, expansions=0, observation_likelihood=1.,
                         resampled=False, approximate=False, seconds=time.monotonic()-start)
            self.events.append(event)
            return event
        previous_ours = (self.ply % 2 == 0) == self.side
        if previous_ours and self.pending_move is None:
            raise ValueError('Missing previously executed own move')
        own_squares, empty_squares, known_pieces = observed_placement(view,self.side)
        visible_pieces = 0
        for _, _, squares in known_pieces:
            visible_pieces |= squares
        visible = visible_pieces | empty_squares
        expanded, survivors = 0, {}
        for parent in self.states:
            moves = [self.pending_move] if previous_ours else fow_moves(parent.board)
            probabilities = ([1.] if previous_ours else
                             self._opponent_probabilities(parent.history, moves, deadline))
            previous = parent.board
            required = (previous.occupied_co[self.side] ^ own_squares) | (previous.occupied & empty_squares)
            for kind, color, squares in known_pieces:
                required |= squares & ~previous.pieces_mask(kind, color)
            for move, probability in zip(moves, probabilities):
                edge_weight = parent.weight * probability
                if expanded >= self.max_expansions:
                    self._stop('expansion_budget')
                if deadline is not None and time.monotonic() >= deadline:
                    self._stop('deadline')
                expanded += 1
                self.last_expansions = expanded
                origin, destination = chess.BB_SQUARES[move.from_square], chess.BB_SQUARES[move.to_square]
                if (origin & visible_pieces or destination & empty_squares
                        or required & ~(origin | destination)):
                    # Castling and en passant can change squares beyond the two endpoints.
                    if not ((origin & previous.kings and previous.is_castling(move))
                            or (move.to_square == previous.ep_square and previous.is_en_passant(move))):
                        continue
                board = previous.copy(stack=False)
                if previous_ours and move not in fow_moves(board):
                    continue
                board.push(move)
                if (board.occupied_co[self.side] != own_squares or board.occupied & empty_squares
                        or any(board.pieces_mask(kind,color) & squares != squares
                               for kind,color,squares in known_pieces)):
                    continue
                if not matches_visibility(board, self.side, visible):
                    continue
                counts = parent.repetitions.copy()
                counts[position_key(board)] += 1
                # A new nonterminal observation itself is evidence of survival.
                if outcome(board, counts) is not None:
                    continue
                history = (*parent.history, move.uci()) if self.keep_histories else ()
                # The complete path determines the rule state from the public initial position.
                key = history if self.keep_histories else state_key(board, counts)
                if key in survivors:
                    survivors[key].weight += edge_weight
                else:
                    survivors[key] = BeliefState(board, counts, edge_weight, history)
        if not survivors:
            self._stop('particle_depletion' if self.approximate else 'inconsistent_observation')
        states = list(survivors.values())
        likelihood = math.fsum(s.weight for s in states)
        for state in states:
            state.weight /= likelihood
        resampled = self.max_states is not None and len(states) > self.max_states
        distinct_before = len(states)
        if resampled:
            draws = self.rng.choices(range(len(states)), weights=[s.weight for s in states], k=self.max_states)
            frequencies = Counter(draws)
            states = [BeliefState(states[i].board, states[i].repetitions, n/self.max_states, states[i].history)
                      for i, n in frequencies.items()]
            self.approximate = True
        self.states = states
        self.ply = ply
        self.pending_move = None
        self.tracker.observe(view)
        event = dict(ply=ply, states=len(states), states_before_resampling=distinct_before,
                     expansions=expanded, observation_likelihood=likelihood,
                     resampled=resampled, approximate=self.approximate,
                     effective_sample_size=1/math.fsum(s.weight*s.weight for s in states),
                     seconds=time.monotonic()-start)
        self.events.append(event)
        return event

    def immediate_loss_risk(self, moves, *, deadline=None):
        """Estimate exact terminal king-loss risk under CURRENT approximate prior.

        Does not update support, random state, observations, or pending actions.
        No learned values, rollout policy, or full-board input is accepted.
        """
        self._active()
        if self.ply is None or (self.ply % 2 == 0) != self.side or self.pending_move is not None:
            raise ValueError('Risk query requires an unacted own-turn observation')
        from starters.shared.moves import candidates
        raw = set(candidates(self.tracker.current, self.side, self.tracker.rights,
                             self.tracker.previous, apply_king_safety=False)[1])
        if len(set(moves)) != len(moves) or not set(moves) <= raw:
            raise ValueError('Risk candidates must be unique observation-available moves')
        result = {move.uci(): 0. for move in moves}
        for state in self.states:
            for move in moves:
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError('Risk deadline; discard incomplete values and use prior')
                board = state.board.copy(stack=False)
                board.push(move)
                king = board.king(self.side)
                # This is the first terminal priority in referee.outcome.
                lost = king is None or board.is_attacked_by(not self.side, king)
                result[move.uci()] += state.weight * int(lost)
        return result
