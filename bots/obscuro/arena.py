"""Run the pinned JS chess engine from the canonical observation wire."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import chess

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from starters.shared.moves import OBSERVATION_CHARACTERS, ObservationTracker, candidates

SOURCE = ROOT / "out/external/obscuro-chess-008841f"
WORKER = ROOT / "bots/obscuro/worker.mjs"


def frame(tracker, ply):
    board, legal = candidates(
        tracker.current,
        tracker.side,
        tracker.rights,
        tracker.previous,
        apply_king_safety=False,
    )
    return dict(
        ply=ply,
        view=tracker.current,
        kingSide=board.has_kingside_castling_rights(tracker.side),
        queenSide=board.has_queenside_castling_rights(tracker.side),
        ep=None if board.ep_square is None else chess.square_name(board.ep_square),
    ), legal


def worker(color, seed, budget, *, audit=False):
    argv = ["node", str(WORKER), str(SOURCE), color, str(seed), str(budget)]
    if audit:
        argv.append("--audit")
    return subprocess.Popen(
        argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1
    )


def exchange(process, payload):
    print(json.dumps(payload, separators=(",", ":")), file=process.stdin, flush=True)
    line = process.stdout.readline()
    if not line:
        raise RuntimeError("Obscuro worker closed before returning a response")
    return json.loads(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--budget-ms", type=int, default=500)
    parser.add_argument("--telemetry", type=Path)
    args = parser.parse_args()
    if sys.stdin.readline().strip() != "fow":
        raise ValueError("Expected fow header")
    color, _, _ = sys.stdin.readline().split()
    side = color == "w"
    tracker = ObservationTracker(side)
    process = worker("white" if side else "black", args.seed, args.budget_ms)
    try:
        if process.stdout.readline().strip() != "ready":
            raise RuntimeError("Obscuro worker failed to initialize")
        print("ready", flush=True)
        ply, pending = 0, []
        for raw in sys.stdin:
            line = raw.strip()
            if len(line) == 64 and set(line) <= OBSERVATION_CHARACTERS:
                tracker.observe(line)
                pending.append(frame(tracker, ply))
                ply += 1
                continue
            float(line)
            root, legal = pending[-1]
            reply = exchange(
                process,
                dict(
                    root=root,
                    frames=[row for row, _ in pending[:-1]],
                    legal=[move.uci() for move in legal],
                ),
            )
            move = chess.Move.from_uci(reply["move"])
            if move not in legal:
                raise ValueError(
                    "Obscuro returned an action outside the referee-compatible move list"
                )
            tracker.record_move(move)
            if args.telemetry:
                with args.telemetry.open("a") as log:
                    print(json.dumps(dict(reply, ply=ply - 1)), file=log)
            print("move " + move.uci(), flush=True)
            pending.clear()
    finally:
        process.stdin.close()
        try:
            process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        process.stdout.close()


if __name__ == "__main__":
    main()
