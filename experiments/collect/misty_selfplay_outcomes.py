"""Run paired continuations from the indexed Misty self-play corpus."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
from itertools import combinations
from statistics import fmean, stdev
import sys

import chess

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rl.game import play_game
from rl.storage import training_lock
from experiments.collect.misty_selfplay import (
    DEFAULT_STOCKFISH,
    FrozenPolicy,
    identity,
    initialize,
    misty,
)
from experiments.common import digest, save_compact as save

BOT = ROOT / "bots/misty/prefix.py"
OPPONENTS = ("misty", "medium320")


class PrefixPolicy(FrozenPolicy):
    def __init__(self, name, seed, forced):
        super().__init__(name, seed)
        self.forced = forced

    def observe(self, view, ply):
        super().observe(view, ply)
        self.ply = ply

    def act(self, remaining):
        if self.ply >= len(self.forced):
            return super().act(remaining)
        move = chess.Move.from_uci(self.forced[self.ply])
        self.tracker.record_move(move)
        self.boosted_history.record_move(move)
        return move.uci()


def source_roots(args):
    index = args.output / "index.json"
    rows = json.loads(index.read_text())["records"]
    shard = f"shard-{args.shard:04d}"
    rng = random.Random(args.seed + args.shard)
    selected = []
    for partition in ("train", "validation"):
        eligible = [
            row
            for row in rows
            if row["partition"] == partition
            and row["roots"]
            and Path(row["file"]).parts[0] == shard
        ]
        rng.shuffle(eligible)
        limit = args.roots_per_split
        for row in eligible:
            if limit == 0:
                break
            source = args.output / row["file"]
            if digest(source) != row["sha256"]:
                raise ValueError(f"Source game changed: {source}")
            game = json.loads(source.read_text())
            roots = [root for root in game["roots"] if len(root["candidates"]) >= 2]
            if not roots:
                continue
            tactical = [root for root in roots if root["stratum"] == "hidden_attack"]
            ordinary = [root for root in roots if root["stratum"] != "hidden_attack"]
            preferred = tactical if limit % 2 else ordinary
            root = rng.choice(preferred or roots)
            frames = game["replay"]["frames"]
            prefix = [frame["move"] for frame in frames[1 : root["ply"] + 1]]
            if len(prefix) != root["ply"] or root["ply"] + 1 >= args.max_plies:
                raise ValueError("Invalid branch root or move cap")
            selected.append(
                dict(
                    source=row["file"],
                    source_sha256=row["sha256"],
                    partition=partition,
                    prefix=prefix,
                    side=root["side"],
                    ply=root["ply"],
                    stratum=root["stratum"],
                    candidates=root["candidates"],
                )
            )
            limit -= 1
    return selected


def play(task):
    args, folder, root, branch, opponent, repeat, index = task
    stem = f"{index:04d}-{branch}-{opponent}-{repeat:03d}"
    path = folder / f"{stem}.json"
    if path.exists():
        return stem
    forced = [*root["prefix"], root["candidates"][branch]]
    prefix_file = folder / f"prefix-{index:04d}-{branch}.json"
    # Keep the same random seeds across all candidate branches and both continuation arms.
    seed = args.seed + args.shard * 1_000_000 + index * 1000 + repeat
    extra = ("--forced-prefix", str(prefix_file))
    main = misty(args, 2 * seed, extra, bot=BOT)
    other = (
        misty(args, 2 * seed + 1, extra, bot=BOT)
        if opponent == "misty"
        else lambda: PrefixPolicy(opponent, 2 * seed + 1, forced)
    )
    side = root["side"]
    white, black = (main, other) if side == "white" else (other, main)
    names = ("misty", opponent) if side == "white" else (opponent, "misty")
    game = play_game(
        white,
        black,
        base=180.0,
        increment=2.0,
        max_plies=args.max_plies,
        match_id=f"branch-{seed}-{branch}-{opponent}",
        white_name=names[0],
        black_name=names[1],
    )
    moves = [frame["move"] for frame in game["frames"][1:]]
    result = game["result"]
    if (
        game.get("failedSide")
        or result not in ("1-0", "0-1", "1/2-1/2")
        or moves[: len(forced)] != forced
    ):
        save(folder / f"failure-{stem}.json", game)
        raise RuntimeError(f"{stem}: invalid continuation ({game['reason']})")
    score = (
        0.5
        if result == "1/2-1/2"
        else float(result == ("1-0" if side == "white" else "0-1"))
    )
    save(
        path,
        dict(
            root=index,
            branch=branch,
            action=forced[-1],
            opponent=opponent,
            repeat=repeat,
            seed=seed,
            result=result,
            score=score,
            reason=game["reason"],
            moves_after_action=moves[len(forced) :],
            clocks=game["frames"][-1]["clocks"],
        ),
    )
    return stem


def run(args):
    selected = source_roots(args)
    folder = args.output / "branches" / f"shard-{args.shard:04d}"
    config = dict(
        runtime=identity(args),
        shard=args.shard,
        index_sha256=digest(args.output / "index.json"),
        roots=selected,
        repeats=args.repeats,
        opponents=list(OPPONENTS),
        code={file.name: digest(file) for file in (Path(__file__), BOT)},
    )
    with training_lock(folder):
        manifest = folder / "manifest.json"
        if manifest.exists() and json.loads(manifest.read_text()) != config:
            raise ValueError(f"Branch settings changed: {manifest}")
        if not manifest.exists():
            save(manifest, config)
        tasks = []
        for index, root in enumerate(selected):
            for branch, action in enumerate(root["candidates"]):
                save(
                    folder / f"prefix-{index:04d}-{branch}.json",
                    [*root["prefix"], action],
                )
                tasks.extend(
                    (args, folder, root, branch, opponent, repeat, index)
                    for opponent in OPPONENTS
                    for repeat in range(args.repeats)
                )
        with ProcessPoolExecutor(
            max_workers=args.workers, initializer=initialize
        ) as pool:
            records = {}
            for i, stem in enumerate(pool.map(play, tasks, chunksize=1), start=1):
                name = f"{stem}.json"
                records[name] = digest(folder / name)
                if i % 16 == 0 or i == len(tasks):
                    print(f"{i}/{len(tasks)} continuations", flush=True)
        save(
            folder / "complete.json",
            dict(
                manifest_sha256=digest(manifest),
                games=len(records),
                roots=dict(Counter(root["partition"] for root in selected)),
                records=records,
            ),
        )


def index(args):
    directory = args.output / "branches"
    source_hash = digest(args.output / "index.json")
    seen, roots, count = set(), [], 0
    repeatability = {"train": Counter(), "validation": Counter()}
    for path in sorted(directory.glob("shard-*/complete.json")):
        manifest = path.with_name("manifest.json")
        complete, plan = json.loads(path.read_text()), json.loads(manifest.read_text())
        if (
            digest(manifest) != complete["manifest_sha256"]
            or plan["index_sha256"] != source_hash
        ):
            raise ValueError(f"Branch provenance mismatch: {manifest}")
        seen.add(plan["shard"])
        repeats = plan["repeats"]
        for index, root in enumerate(plan["roots"]):
            scores = {}
            for opponent in plan["opponents"]:
                per_action = []
                for branch, action in enumerate(root["candidates"]):
                    samples = []
                    for repeat in range(repeats):
                        name = f"{index:04d}-{branch}-{opponent}-{repeat:03d}.json"
                        file = path.with_name(name)
                        if digest(file) != complete["records"][name]:
                            raise ValueError(f"Continuation artifact changed: {file}")
                        row = json.loads(file.read_text())
                        if (
                            row["root"],
                            row["action"],
                            row["opponent"],
                            row["repeat"],
                        ) != (index, action, opponent, repeat):
                            raise ValueError(f"Continuation identity mismatch: {file}")
                        samples.append(row["score"])
                        count += 1
                    per_action.append(samples)
                scores[opponent] = per_action
            pairs = []
            for left, right in combinations(range(len(root["candidates"])), 2):
                differences = [
                    a - b
                    for group in scores.values()
                    for a, b in zip(group[left], group[right])
                ]
                stderr = (
                    stdev(differences) / len(differences) ** 0.5
                    if len(differences) > 1
                    else None
                )
                pairs.append(
                    dict(
                        left=left,
                        right=right,
                        difference=fmean(differences),
                        stderr=stderr,
                    )
                )
                half = repeats // 2
                if half:
                    first = sum(
                        sum(
                            a - b
                            for a, b in zip(group[left][:half], group[right][:half])
                        )
                        for group in scores.values()
                    )
                    last = sum(
                        sum(
                            a - b
                            for a, b in zip(group[left][half:], group[right][half:])
                        )
                        for group in scores.values()
                    )
                    if first and last:
                        tally = repeatability[root["partition"]]
                        tally["comparable"] += 1
                        tally["agreed"] += int(first * last > 0)
            roots.append(
                dict(
                    source=root["source"],
                    source_sha256=root["source_sha256"],
                    ply=root["ply"],
                    partition=root["partition"],
                    stratum=root["stratum"],
                    candidates=root["candidates"],
                    scores=scores,
                    pairs=pairs,
                )
            )
    if seen != set(range(args.expected_shards)):
        raise ValueError(
            f"Expected branch shards 0 through {args.expected_shards - 1}, got {sorted(seen)}"
        )
    save(
        directory / "index.json",
        dict(
            source_index_sha256=source_hash,
            games=count,
            split_half={name: dict(tally) for name, tally in repeatability.items()},
            roots=roots,
        ),
    )
    print(f"{count} paired continuations across {len(roots)} roots", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stockfish", type=Path, default=DEFAULT_STOCKFISH)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--roots-per-split", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--seed", type=int, default=47000000000)
    parser.add_argument("--budget", type=float, default=0.5)
    parser.add_argument("--max-plies", type=int, default=1000)
    parser.add_argument("--index", action="store_true")
    parser.add_argument("--expected-shards", type=int, default=32)
    args = parser.parse_args()
    if (
        not 0 <= args.shard < 10000
        or args.seed < 0
        or not 1 <= args.repeats < 1000
        or not 1 <= args.roots_per_split <= 500
    ):
        parser.error("Invalid shard, seed, repeat count or root count")
    if (
        not 0 < args.budget < float("inf")
        or min(args.workers, args.max_plies, args.expected_shards) < 1
    ):
        parser.error("Invalid search budget, worker count or move limit")
    args.stockfish = args.stockfish.resolve()
    args.pairs = 0
    (index if args.index else run)(args)
