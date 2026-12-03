"""Collect game-disjoint leaf-value labels under a frozen opponent mixture."""

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rl.game import play_game
from rl.policy import load_policy
from experiments.components.policy_agent import Agent
from experiments.common import digest, save
from experiments.components.risk_model import ACTOR, ACTOR_HASH

OUT = ACTOR.parents[2] / "leaf-value-20261111"
SYMBOLS = "PNBRQKpnbrqk-"
ACTORS = [ACTOR, ACTOR.parent / "00.pt", ACTOR.parent / "03.pt"]
HASHES = [
    ACTOR_HASH,
    "59825aef7712e72a46f599ca1ae2f0a96065ab120c6b7a360d38b7c5914218a3",
    "e042542d475014df46cb64025c901a0198ad8826d4e49292ef76a16bb05a34c3",
]
MODELS = []


def board_tokens(board, side):
    relative = board if side else board.swapcase()
    return [SYMBOLS.index(c) for c in relative]


class Recorder(Agent):
    def __init__(self, model, seed):
        super().__init__(model, 0.9, seed)
        self.positions = []

    def observe(self, view, ply):
        super().observe(view, ply)
        self.ply = ply

    def act(self, remaining):
        self.positions.append(
            (self.ply, self.boosted_history.encoded_tokens(self.tracker.rights))
        )
        return super().act(remaining)


def setup(paths):
    torch.set_num_threads(1)
    for path in paths:
        model, saved = load_policy(path)
        assert model.boosted and saved["update"] == 320
        MODELS.append(model.requires_grad_(False))


def block(part, opponent, number, pairs):
    path = OUT / f"{part}-{opponent}-{number}.json"
    records = json.loads(path.read_text()) if path.exists() else []
    for i in range(len(records), 2 * pairs):
        pair, color = divmod(i, 2)
        seed = (
            5830000
            + 100000 * (part == "validation")
            + 10000 * opponent
            + 100 * number
            + pair
        )
        side = color == 0
        player = Recorder(MODELS[0], 2 * seed)
        other = Agent(MODELS[opponent], 0.9, 2 * seed + 1)
        white, black = (player, other) if side else (other, player)
        replay = play_game(
            lambda: white, lambda: black, base=180, increment=2, max_plies=1000
        )
        result = replay["result"]
        if replay.get("failedSide") or result not in ("1-0", "0-1", "1/2-1/2"):
            save(OUT / f"failure-{part}-{opponent}-{number}-{i}.json", replay)
            raise RuntimeError(replay["reason"])
        rng = random.Random(seed * 2 + color)
        selected = sorted(
            rng.sample(range(len(player.positions)), min(12, len(player.positions)))
        )
        positions = []
        for pos in selected:
            ply, tokens = player.positions[pos]
            assert (ply % 2 == 0) == side
            frame = replay["frames"][ply]
            positions.append(
                dict(ply=ply, tokens=tokens, board=board_tokens(frame["board"], side))
            )
        label = (
            1
            if result == "1/2-1/2"
            else (2 if result == ("1-0" if side else "0-1") else 0)
        )
        records.append(
            dict(
                partition=part,
                opponent=opponent,
                block=number,
                seed=seed,
                white=side,
                result=result,
                wdl=label,
                plies=len(replay["frames"]) - 1,
                reason=replay["reason"],
                positions=positions,
            )
        )
        save(path, records)
    print(part, opponent, number, len(records), flush=True)
    return records


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    snapshots = OUT / "snapshots"
    snapshots.mkdir(exist_ok=True)
    import shutil

    for path, sha in zip(ACTORS, HASHES):
        assert digest(path) == sha
        dst = snapshots / path.name
        if not dst.exists():
            shutil.copyfile(path, dst)
        assert digest(dst) == sha
    manifest = dict(
        actor_hashes=HASHES,
        actors=[str(p.relative_to(ROOT)) for p in ACTORS],
        games_by_opponent=dict(train=200, validation=50),
        positions_per_game=12,
        max_plies=1000,
        clock=[180, 2],
        temperature=0.9,
        runner_sha256=digest(Path(__file__)),
    )
    if (OUT / "manifest.json").exists():
        assert json.loads((OUT / "manifest.json").read_text()) == manifest
    else:
        save(OUT / "manifest.json", manifest)
    start = time.monotonic()
    with ProcessPoolExecutor(
        max_workers=4,
        initializer=setup,
        initargs=([snapshots / p.name for p in ACTORS],),
    ) as pool:
        jobs = [
            pool.submit(block, part, opponent, i, pairs)
            for part, blocks, pairs in [("train", 5, 20), ("validation", 5, 5)]
            for opponent in range(3)
            for i in range(blocks)
        ]
        records = [r for job in jobs for r in job.result()]
    assert len({(r["seed"], r["white"]) for r in records}) == len(records) == 750
    for part in ("train", "validation"):
        rows = [
            (i, r, p)
            for i, r in enumerate(records)
            if r["partition"] == part
            for p in r["positions"]
        ]
        np.savez_compressed(
            OUT / f"{part}.npz",
            tokens=np.asarray([p["tokens"] for _, _, p in rows], np.uint8),
            board=np.asarray([p["board"] for _, _, p in rows], np.uint8),
            wdl=[r["wdl"] for _, r, _ in rows],
            ply=[p["ply"] for _, _, p in rows],
            game=[i for i, _, _ in rows],
            opponent=[r["opponent"] for _, r, _ in rows],
        )
    assert all(digest(path) == sha for path, sha in zip(ACTORS, HASHES))
    save(
        OUT / "collection.json",
        dict(
            games=len(records),
            seconds=time.monotonic() - start,
            partition_hashes={
                p: digest(OUT / f"{p}.npz") for p in ("train", "validation")
            },
        ),
    )


if __name__ == "__main__":
    main()
