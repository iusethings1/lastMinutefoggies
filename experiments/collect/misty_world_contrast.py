"""Collect true and compatible boards for an observation-conditioned world ranker."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import json
import os
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from referee import FowBoard, observation, position_key
from rl.storage import training_lock
from experiments.collect.misty_tactical_roots import Observations
from experiments.collect.misty_teacher import (
    BELIEF_CAP,
    MISTY_COMMIT,
    OUT as TEACHER,
    SITE,
    root_inputs,
)
from experiments.common import digest, save

OUT = TEACHER / "world-contrast"
WORLDS, SEED = 48, 2527583


def collect(task):
    source, output = task
    index = source["index"]
    file = output / f"{index:05}.json"
    if file.exists():
        row = json.loads(file.read_text())
        assert row["index"] == index
        return row
    raw = source["source"]
    game = ROOT / "game_data" / raw["file"]
    assert digest(game) == raw["sha256"]
    replay = json.loads(game.read_text())
    ply = source["ply"]
    side = ply % 2 == 0
    color = "white" if side else "black"
    seed = SEED + 233 * index
    belief = Observations(side, seed)
    try:
        _, tokens = root_inputs(replay, ply, belief)
    except RuntimeError as error:
        if not str(error).startswith("P became empty after "):
            raise
        row = dict(index=index, status="exhausted")
    else:
        board = FowBoard()
        for frame in replay["frames"][1 : ply + 1]:
            board.push_uci(frame["move"])
        current = replay["frames"][ply][color]
        assert observation(board, side) == current
        true = position_key(board)
        fens = belief.enumerator.sample_root_fens(n=WORLDS, rng=random.Random(seed + 1))
        for fen in fens:
            candidate = FowBoard(fen)
            assert observation(candidate, side) == current
        negatives = [fen for fen in fens if position_key(FowBoard(fen)) != true]
        row = dict(
            index=index,
            status="ok" if negatives else "singleton",
            ply=ply,
            side=color,
            tokens=tokens,
            observed=current,
            truth=board.fen(en_passant="fen"),
            negatives=negatives,
            size=belief.enumerator.size,
            sampled_true=len(fens) != len(negatives),
        )
    save(file, row)
    return row


def run(partition, workers):
    os.environ["FOW_BOTTOMK_EXPANSION"] = "1"
    source = TEACHER / partition / "manifest.json"
    roots = json.loads(source.read_text())["roots"]
    output = OUT / partition
    manifest = dict(
        partition=partition,
        roots=roots,
        source_sha256=digest(source),
        worlds=WORLDS,
        seed=SEED,
        cap=BELIEF_CAP,
        misty_commit=MISTY_COMMIT,
        files={
            str(file.relative_to(ROOT)): digest(file)
            for file in (
                Path(__file__),
                SITE / "fow_rust.so",
                ROOT / "referee.py",
                ROOT / "experiments/collect/misty_tactical_roots.py",
                ROOT / "experiments/collect/misty_teacher.py",
            )
        },
    )
    path = output / "manifest.json"
    if path.exists():
        assert json.loads(path.read_text()) == manifest
    else:
        save(path, manifest)
    records, status = {}, Counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, row in enumerate(pool.map(collect, ((root, output) for root in roots))):
            name = f"{row['index']:05}.json"
            records[name] = digest(output / name)
            status[row["status"]] += 1
            if (i + 1) % 32 == 0:
                print(partition, i + 1, dict(status), flush=True)
    save(
        output / "collection.json",
        dict(records=records, statuses=dict(status), manifest_sha256=digest(path)),
    )
    print(partition, dict(status), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("train", "validation"))
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    with training_lock(OUT / args.part):
        run(args.part, args.workers)
