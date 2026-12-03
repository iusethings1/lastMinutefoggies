"""Sample hidden-attack decisions from disjoint archived games and label causal risk."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import random
import sys

import chess

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from fow_chess.p_enum.enumerator import PEnumerator
from referee import FowBoard, fow_moves, observation
from rl.storage import training_lock
from analysis.replays import actor_inputs
from experiments.collect.misty_teacher import (
    ARCHIVE,
    BELIEF_CAP,
    MISTY_COMMIT,
    OUT as TEACHER,
    SITE,
    WORLDS,
    risks,
    root_inputs,
)
from experiments.common import digest, save

OUT = TEACHER / "tactical-roots"
SEED = 2472927
COUNTS = {"train": 256, "validation": 64}


class Observations:
    def __init__(self, side, seed):
        self.enumerator = PEnumerator(
            side,
            starting_board=FowBoard(),
            max_size=BELIEF_CAP,
            rng=random.Random(seed),
            use_rust_state=True,
        )
        assert self.enumerator.uses_rust_state

    def observe_own_move(self, move, view):
        self.enumerator.update_own_move(move, view)

    def observe_opp_move(self, view):
        self.enumerator.update_opp_move(view)


def dangerous_root(replay, positions, rng):
    frames = replay["frames"]
    candidates = list(set(positions) | {len(frames) - 2})
    rng.shuffle(candidates)
    board, boards = FowBoard(), {}
    selected = set(candidates)
    for ply in range(max(candidates) + 1):
        if ply in selected:
            boards[ply] = board.copy(stack=False)
        board.push_uci(frames[ply + 1]["move"])
    for ply in candidates:
        board = boards[ply]
        side = board.turn
        color = "white" if side else "black"
        view = frames[ply][color]
        assert observation(board, side) == view
        _, moves = actor_inputs(replay, ply, side)
        assert set(moves) <= set(fow_moves(board))
        hidden, safe = 0, 0
        for move in moves:
            board.push(move)
            royal = board.king(side)
            attackers = board.attackers(not side, royal) if royal is not None else ()
            if attackers:
                hidden += all(view[square] == "?" for square in attackers)
            else:
                safe += 1
            board.pop()
        if hidden and safe:
            return ply, hidden, safe
    return None


def candidates_for(part):
    blocked = set()
    for folder in (TEACHER, TEACHER / "train", TEACHER / "validation"):
        manifest = json.loads((folder / "manifest.json").read_text())
        blocked.update(r["source"]["trajectory"] for r in manifest["roots"])
    archive = json.loads(ARCHIVE.read_text())
    rng = random.Random(SEED if part == "train" else SEED + 1)
    entries = [r for r in archive["games"][part] if r["trajectory"] not in blocked]
    rng.shuffle(entries)
    output = []
    for source in entries:
        file = ROOT / "game_data" / source["file"]
        assert digest(file) == source["sha256"]
        replay = json.loads(file.read_text())
        selection = dangerous_root(replay, source["positions"], rng)
        if selection is not None:
            ply, hidden, safe = selection
            output.append(
                dict(
                    index=len(output),
                    source=source,
                    ply=ply,
                    hidden_fatal=hidden,
                    surviving=safe,
                )
            )
        if len(output) == COUNTS[part]:
            break
    assert len(output) == COUNTS[part]
    return output


def collect(task):
    root, output = task
    path = output / f"{root['index']:05}.json"
    if path.exists():
        return json.loads(path.read_text())
    file = ROOT / "game_data" / root["source"]["file"]
    assert digest(file) == root["source"]["sha256"]
    replay = json.loads(file.read_text())
    seed = SEED + 103 * root["index"]
    belief = Observations(root["ply"] % 2 == 0, seed)
    try:
        view, tokens = root_inputs(replay, root["ply"], belief)
    except RuntimeError as error:
        if not str(error).startswith("P became empty after "):
            raise
        result = dict(status="belief_exhausted", index=root["index"])
    else:
        moves = [m for m in view.own_legal_moves if m.promotion in (None, chess.QUEEN)]
        worlds, fatal, _ = risks(belief.enumerator, moves, seed + 1)
        assert worlds
        result = dict(
            status="ok",
            index=root["index"],
            belief=belief.enumerator.size,
            worlds=worlds,
            tokens=tokens,
            moves=[m.from_square * 64 + m.to_square for m in moves],
            risk=[fatal[m] / worlds for m in moves],
        )
    save(path, result)
    return result


def run(part, output, workers):
    os.environ["FOW_BOTTOMK_EXPANSION"] = "1"
    path = output / "manifest.json"
    inputs = {
        str(p.relative_to(ROOT)): digest(p)
        for p in (
            Path(__file__),
            ARCHIVE,
            SITE / "fow_rust.so",
            TEACHER / "manifest.json",
            TEACHER / "train/manifest.json",
            TEACHER / "validation/manifest.json",
            ROOT / "experiments/collect/misty_teacher.py",
            ROOT / "referee.py",
        )
    }
    settings = dict(
        partition=part,
        seed=SEED,
        belief_cap=BELIEF_CAP,
        worlds=WORLDS,
        count=COUNTS[part],
        misty_commit=MISTY_COMMIT,
        inputs=inputs,
    )
    if path.exists():
        manifest = json.loads(path.read_text())
        assert manifest["settings"] == settings
        roots = manifest["roots"]
    else:
        roots = candidates_for(part)
        save(path, dict(settings=settings, roots=roots))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        data = list(pool.map(collect, ((r, output) for r in roots)))
    assert [row["index"] for row in data] == [root["index"] for root in roots]
    records = {
        f"{r['index']:05}.json": digest(output / f"{r['index']:05}.json") for r in data
    }
    status = Counter(r["status"] for r in data)
    labeled_with_danger = sum(any(x > 0 for x in r.get("risk", ())) for r in data)
    save(
        output / "collection.json",
        dict(
            records=records,
            statuses=dict(status),
            labeled_with_danger=labeled_with_danger,
            manifest_sha256=digest(path),
        ),
    )
    print(part, dict(status), labeled_with_danger, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("partition", choices=COUNTS)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    directory = OUT / args.partition
    with training_lock(directory):
        run(args.partition, directory, args.workers)
