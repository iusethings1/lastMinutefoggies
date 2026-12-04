"""Misty's belief against the course referee (Obscuro parity K1.2).

The referee (``referee.py``) is an independent rules implementation and is
what live games use. Observations reach Misty only as referee view strings
converted by ``arena.misty_observation``, so that path is what is tested:

* exhaustive shallow histories: the exact belief equals the set of final
  boards of every history the player cannot tell apart (same own moves and
  same view strings), on both belief storage paths;
* long seeded games biased toward captures, castling, en passant and
  promotion, plus the recorded fixture games: the true board is always in the
  exact belief.

    python -m unittest bots.misty.test_belief_oracle -v
"""

from collections import Counter, defaultdict
from pathlib import Path
import json
import random
import unittest

import chess

from bots.misty.arena import misty_observation
from fow_chess.p_enum import PEnumerator, belief_fen
from referee import FowBoard, fow_moves, observation, outcome

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "vendor/misty/tests/fixtures/games/fow-eval-seed1"


def replay(moves, side, use_rust_state, checker=None):
    """Feed ``side``'s referee views through arena's conversion into a belief."""
    board = FowBoard()
    belief = PEnumerator(side, use_rust_state=use_rust_state)
    previous, last_own = observation(board, side), None
    for move in moves:
        mover = board.turn
        board.push(move)
        view = observation(board, side)
        obs = misty_observation(view, previous, side, mover != side, last_own)
        if mover == side:
            belief.update_own_move(move, obs)
            last_own = move
        else:
            belief.update_opp_move(obs)
        previous = view
        if checker:
            checker(board, belief)
    return belief


def histories(depth):
    """Every referee move sequence of ``depth`` plies that keeps the game going."""
    frontier = [()]
    for _ in range(depth):
        nxt = []
        for hist in frontier:
            board = FowBoard()
            for m in hist:
                board.push(m)
            for m in fow_moves(board):
                after = board.copy()
                after.push(m)
                if outcome(after, Counter()) is None:
                    nxt.append(hist + (m,))
        frontier = nxt
    return frontier


def indistinguishable_classes(depth, side):
    """Group histories by what ``side`` knows: own moves and view strings."""
    classes = defaultdict(list)
    for hist in histories(depth):
        board, key = FowBoard(), []
        for m in hist:
            mover = board.turn
            board.push(m)
            key.append((m.uci() if mover == side else None, observation(board, side)))
        classes[tuple(key)].append((hist, belief_fen(board)))
    return classes


class ExhaustiveShallowHistories(unittest.TestCase):
    def check(self, depth, use_rust_state):
        for side in (chess.WHITE, chess.BLACK):
            classes = indistinguishable_classes(depth, side)
            for members in classes.values():
                expected = {fen for _, fen in members}
                got = set(replay(members[0][0], side, use_rust_state).positions)
                self.assertEqual(got, expected, f"depth={depth} side={side} history={members[0][0]}")

    def test_depth_1_to_3_python_set(self):
        for depth in (1, 2, 3):
            self.check(depth, use_rust_state=False)

    def test_depth_1_to_3_rust_state(self):
        for depth in (1, 2, 3):
            self.check(depth, use_rust_state=True)


def biased_game(seed, plies=120):
    """A seeded referee game that prefers special, pawn and capturing moves."""
    rng, board, moves = random.Random(seed), FowBoard(), []
    special = Counter()
    for _ in range(plies):
        options = fow_moves(board)
        if not options:
            break
        rare = [m for m in options if board.is_castling(m) or board.is_en_passant(m) or m.promotion]
        pawns = [m for m in options if board.piece_type_at(m.from_square) == chess.PAWN]
        captures = [m for m in options if board.is_capture(m)]
        roll = rng.random()
        pool = (rare if rare and roll < 0.8 else pawns if pawns and roll < 0.6
                else captures if captures and roll < 0.8 else options)
        move = rng.choice(pool)
        special["castling"] += board.is_castling(move)
        special["en_passant"] += board.is_en_passant(move)
        special["promotion"] += bool(move.promotion)
        board.push(move)
        moves.append(move)
        if outcome(board, Counter()) is not None:
            break
    return moves, special


class TruthInExactBelief(unittest.TestCase):
    MAX_BELIEF = 3_000_000  # stop a side once exact |P| exceeds this (resource, not correctness)

    def assert_truth_always_in(self, moves, label):
        for side in (chess.WHITE, chess.BLACK):
            def check(board, belief):
                if belief.size > self.MAX_BELIEF:
                    raise _Stop
                self.assertEqual(belief.status, "exact")
                self.assertIn(board, belief, f"{label} side={side} ply={len(board.move_stack)}")
            try:
                replay(moves, side, use_rust_state=True, checker=check)
            except _Stop:
                pass

    def test_biased_random_games(self):
        seen = Counter()
        for seed in range(30):
            moves, special = biased_game(seed)
            seen.update(special)
            self.assert_truth_always_in(moves, f"seed={seed}")
        for kind in ("castling", "en_passant", "promotion"):
            self.assertGreater(seen[kind], 0, f"no {kind} exercised")

    def test_fixture_games(self):
        promo = {"queen": "q", "rook": "r", "bishop": "b", "knight": "n"}
        for path in sorted(FIXTURES.glob("*.jsonl")):
            moves = []
            for line in path.read_text().splitlines():
                event = json.loads(line) if line.strip() else {}
                if event.get("type") == "move-played":
                    mv = event["move"]
                    suffix = promo[mv["promotion"].lower()] if mv.get("promotion") else ""
                    moves.append(chess.Move.from_uci(mv["from"] + mv["to"] + suffix))
            self.assert_truth_always_in(moves, path.name)


class _Stop(Exception):
    pass


if __name__ == "__main__":
    unittest.main()
