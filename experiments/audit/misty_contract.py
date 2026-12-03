"""Check the Misty adapter's observation and action contract on arena replays."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import chess
import fow_rust
from fow_chess.observation import observation_from_transition
from fow_chess.visibility import visible_squares

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from referee import FowBoard, fow_moves, observation, outcome, position_key
from starters.shared.moves import ObservationTracker, candidates
from bots.misty.arena import misty_observation


def main():
    directory = ROOT / "out/experiments/current-arena-holdout-20261112"
    manifest = json.loads((directory / "manifest.json").read_text())
    assert hasattr(fow_rust, "visible_squares_bb")
    counts, differences = Counter(), []
    for record in manifest["replays"]:
        path = directory / record["file"]
        raw = path.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == record["sha256"]
        replay = json.loads(raw)
        board = FowBoard()
        trackers = {side: ObservationTracker(side) for side in (True, False)}
        last = {side: None for side in trackers}
        repetitions = Counter({position_key(board): 1})
        previous = None
        frames = replay["frames"]
        for ply, frame in enumerate(frames[:-1]):
            assert frame["ply"] == ply
            for side, tracker in trackers.items():
                color = "white" if side else "black"
                view = frame[color]
                assert view == observation(board, side)
                tracker.observe(view)
                opponent_moved = bool(ply and board.turn == side)
                adapted = misty_observation(
                    view, tracker.previous, side, opponent_moved, last[side]
                )
                if visible_squares(board, side) != adapted.visibility_mask:
                    differences.append([replay["id"], ply, color, "visibility"])
                if opponent_moved:
                    native = observation_from_transition(previous, board, side)
                    if adapted.own_capture_square != native.own_capture_square:
                        differences.append([replay["id"], ply, color, "capture"])
                    if adapted.opp_capture_landing_square is not None:
                        if (
                            adapted.opp_capture_landing_square
                            != native.opp_capture_landing_square
                        ):
                            differences.append([replay["id"], ply, color, "landing"])
                    counts["ambiguous_landing"] += (
                        adapted.opp_capture_landing_square is None
                        and native.opp_capture_landing_square is not None
                    )
                counts["views"] += 1
            tracker = trackers[board.turn]
            _, inferred = candidates(
                tracker.current,
                board.turn,
                tracker.rights,
                tracker.previous,
                apply_king_safety=False,
            )
            actual = set(fow_moves(board))
            if set(inferred) != actual:
                differences.append(
                    [
                        replay["id"],
                        ply,
                        "white" if board.turn else "black",
                        "actions",
                        sorted(m.uci() for m in actual - set(inferred)),
                        sorted(m.uci() for m in set(inferred) - actual),
                    ]
                )
            counts["decisions"] += 1
            counts["castle_available"] += any(
                board.is_castling(move) for move in actual
            )
            counts["en_passant_available"] += any(
                board.is_en_passant(move) for move in actual
            )
            move = board.parse_uci(frames[ply + 1]["move"])
            tracker.record_move(move)
            last[board.turn] = move
            previous = board.copy(stack=False)
            board.push(move)
            repetitions[position_key(board)] += 1
        canonical = outcome(board, repetitions)
        if canonical is not None:
            assert canonical == (replay["result"], replay["reason"])
            counts[canonical[1]] += 1
        else:
            counts["other_recorded_end"] += 1
        counts["games"] += 1
    result = dict(counts=counts, differences=differences)
    print(json.dumps(result, indent=2))
    if differences:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
