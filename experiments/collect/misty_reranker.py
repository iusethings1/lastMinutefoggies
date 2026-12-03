"""Collect native candidate snapshots and independent paired Misty continuations."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.common import load
from rl.storage import training_lock
from experiments.collect import misty_selfplay as source
from experiments.collect import misty_selfplay_outcomes as continuation


def checked(path, expected):
    if source.digest(path) != expected:
        raise ValueError(f"Artifact changed: {path}")
    return load(path)


def planned_roots(args):
    index = load(args.source / "index.json")
    rng = random.Random(args.seed + args.shard)
    roots = []
    for partition, limit in (
        ("train", args.train_roots),
        ("validation", args.validation_roots),
        ("test", args.test_roots),
    ):
        rows = [
            r
            for r in index["records"]
            if r["partition"] == partition
            and r["roots"]
            and Path(r["file"]).parts[0] == f"shard-{args.shard:04d}"
        ]
        rng.shuffle(rows)
        for row in rows[:limit]:
            game = checked(args.source / row["file"], row["sha256"])
            candidates = [r for r in game["roots"] if r["ply"] + 1 < args.max_plies]
            if not candidates:
                continue
            root = rng.choice(candidates)
            roots.append(
                dict(
                    source=row["file"],
                    source_sha256=row["sha256"],
                    partition=partition,
                    ply=root["ply"],
                    side=root["side"],
                    stratum=root["stratum"],
                    source_seed=game["seed"],
                )
            )
    return roots


def probe(args, root, index):
    from bots.misty.features import root_inputs, snapshot
    from bots.misty.arena import PROFILES

    game = checked(args.source / root["source"], root["source_sha256"])
    seed = args.seed + args.shard * 1_000_000 + index * 1000
    strategy = PROFILES["v1.6"].build_strategy(
        seed=seed,
        time_budget_seconds=args.budget,
        p_max_size=500000,
        capture_telemetry=False,
    )
    try:
        strategy.reset(root["side"] == "white")
        try:
            view, tokens = root_inputs(game["replay"], root["ply"], strategy)
            recorded = next(r for r in game["roots"] if r["ply"] == root["ply"])
            if tokens != recorded["tokens"]:
                raise ValueError(
                    "Reconstructed player history disagrees with the source root"
                )
        except RuntimeError as error:
            if str(error).startswith("P became empty after "):
                return dict(status="belief_exhausted", error=str(error))
            raise
        return snapshot(strategy, view, tokens, source.MODELS["best320"], seed + 71)
    finally:
        strategy.close()


def collect_root(task):
    args, root, index = task
    folder = args.output / f"shard-{args.shard:04d}" / f"root-{index:04d}"
    folder.mkdir(exist_ok=True)
    if (folder / "complete.json").exists():
        done = load(folder / "complete.json")
        for filename, expected in done["records"].items():
            checked(folder / filename, expected)
        return folder.name, source.digest(folder / "complete.json")
    path = folder / "probe.json"
    if not path.exists():
        result = probe(args, root, index)
        source.save(path, dict(root=root, probe=result))
    stored = load(path)
    if stored["root"] != root:
        raise ValueError("Cached root identity changed")
    result = stored["probe"]
    records = {"probe.json": source.digest(path)}
    if result["status"] == "ok":
        game = checked(args.source / root["source"], root["source_sha256"])
        prefix = [
            frame["move"] for frame in game["replay"]["frames"][1 : root["ply"] + 1]
        ]
        plan = dict(root, prefix=prefix, candidates=result["candidates"])
        for branch, action in enumerate(plan["candidates"]):
            source.save(folder / f"prefix-{index:04d}-{branch}.json", [*prefix, action])
            for repeat in range(args.repeats):
                task = (args, folder, plan, branch, "misty", repeat, index)
                for attempt in range(2):
                    try:
                        stem = continuation.play(task)
                        break
                    except RuntimeError:
                        failure = (
                            folder
                            / f"failure-{index:04d}-{branch}-misty-{repeat:03d}.json"
                        )
                        if (
                            attempt
                            or not failure.exists()
                            or load(failure)["reason"] != "Time forfeit"
                        ):
                            raise
                        print(
                            f"Retrying time forfeit at {folder.name}, action {branch}, seed {repeat}",
                            flush=True,
                        )
                filename = f"{stem}.json"
                row = load(folder / filename)
                if (
                    row["root"],
                    row["branch"],
                    row["action"],
                    row["repeat"],
                    row["opponent"],
                ) != (index, branch, action, repeat, "misty"):
                    raise ValueError("Cached continuation identity changed")
                records[filename] = source.digest(folder / filename)
            print(
                f"{args.shard}/{index}: action {branch + 1}/{len(plan['candidates'])}, {args.repeats} continuations saved",
                flush=True,
            )
    source.save(
        folder / "complete.json", dict(records=records, status=result["status"])
    )
    print(
        f"{args.shard}/{index}: {root['partition']} {result['status']}, {len(records) - 1} continuations",
        flush=True,
    )
    return folder.name, source.digest(folder / "complete.json")


def runtime(args):
    config = source.identity(args)
    files = (
        "experiments/collect/misty_reranker.py",
        "bots/misty/features.py",
        "experiments/collect/misty_selfplay_outcomes.py",
        "bots/misty/prefix.py",
    )
    return dict(
        runtime=config,
        code={name: source.digest(ROOT / name) for name in files},
        environment={
            key: value for key, value in os.environ.items() if key.startswith("FOW_")
        },
        source_index_sha256=source.digest(args.source / "index.json"),
        repeats=args.repeats,
        train_roots=args.train_roots,
        validation_roots=args.validation_roots,
        test_roots=args.test_roots,
    )


def collect(args):
    os.environ["FOW_V2_CLOCK_TIME"] = "0"
    os.environ["FOW_STOCKFISH"] = str(args.stockfish)
    roots = planned_roots(args)
    config = dict(runtime(args), shard=args.shard, roots=roots)
    folder = args.output / f"shard-{args.shard:04d}"
    with training_lock(folder):
        manifest = folder / "manifest.json"
        if manifest.exists() and load(manifest) != config:
            raise ValueError(
                "Campaign settings or code changed. Use a new output directory."
            )
        if not manifest.exists():
            source.save(manifest, config)
        with ProcessPoolExecutor(
            max_workers=args.workers, initializer=source.initialize
        ) as pool:
            results = list(
                pool.map(
                    collect_root, ((args, root, i) for i, root in enumerate(roots))
                )
            )
        source.save(
            folder / "complete.json",
            dict(manifest_sha256=source.digest(manifest), records=dict(results)),
        )


def index(args):
    from bots.misty.features import FEATURES

    rows, statuses, shards, campaign = [], Counter(), set(), None
    for path in sorted(args.output.glob("shard-*/complete.json")):
        complete = load(path)
        plan = checked(path.with_name("manifest.json"), complete["manifest_sha256"])
        config = {k: v for k, v in plan.items() if k not in ("roots", "shard")}
        if campaign is not None and campaign != config:
            raise ValueError("Shards have different campaign identities")
        campaign = config
        shards.add(plan["shard"])
        if len(complete["records"]) != len(plan["roots"]):
            raise ValueError("Incomplete root list")
        for root_index, root in enumerate(plan["roots"]):
            name = f"root-{root_index:04d}"
            directory = path.parent / name
            done = checked(directory / "complete.json", complete["records"][name])
            data = checked(directory / "probe.json", done["records"]["probe.json"])
            if data["root"] != root:
                raise ValueError("Root provenance mismatch")
            probe_data = data["probe"]
            statuses[f"{root['partition']}/{probe_data['status']}"] += 1
            if probe_data["status"] != "ok":
                continue
            scores = []
            for branch, action in enumerate(probe_data["candidates"]):
                samples = []
                for repeat in range(plan["repeats"]):
                    filename = f"{root_index:04d}-{branch}-misty-{repeat:03d}.json"
                    row = checked(directory / filename, done["records"][filename])
                    expected_seed = (
                        plan["runtime"]["seed"]
                        + plan["shard"] * 1_000_000
                        + root_index * 1000
                        + repeat
                    )
                    if (
                        row["action"],
                        row["branch"],
                        row["root"],
                        row["repeat"],
                        row["opponent"],
                        row["seed"],
                    ) != (action, branch, root_index, repeat, "misty", expected_seed):
                        raise ValueError("Continuation identity mismatch")
                    if row["reason"] == "Move limit reached":
                        raise ValueError(
                            "Capped outcomes cannot be used as terminal score labels"
                        )
                    if row["score"] not in (0.0, 0.5, 1.0):
                        raise ValueError("Invalid score")
                    samples.append(row["score"])
                scores.append(samples)
            rows.append(dict(root=root, **probe_data, scores=scores))
    if shards != set(range(args.expected_shards)):
        raise ValueError(
            f"Expected {args.expected_shards} shards. Found {sorted(shards)}"
        )
    source.save(
        args.output / "index.json",
        dict(
            campaign=campaign,
            statuses=dict(statuses),
            feature_names=list(FEATURES),
            rows=rows,
        ),
    )
    print(
        f"{len(rows)} roots, {sum(len(r['scores']) * len(r['scores'][0]) for r in rows)} continuations",
        flush=True,
    )
    print(dict(statuses), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=ROOT / "out/experiments/misty-orcd-v1"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "out/experiments/misty-reranker-v1"
    )
    parser.add_argument("--stockfish", type=Path, default=source.DEFAULT_STOCKFISH)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--train-roots", type=int, default=4)
    parser.add_argument("--validation-roots", type=int, default=2)
    parser.add_argument("--test-roots", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=16)
    parser.add_argument("--seed", type=int, default=61000000000)
    parser.add_argument("--budget", type=float, default=0.5)
    parser.add_argument("--max-plies", type=int, default=1000)
    parser.add_argument("--expected-shards", type=int, default=32)
    parser.add_argument("--index", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if (
        min(args.workers, args.repeats, args.max_plies, args.expected_shards) < 1
        or args.repeats % 2
    ):
        parser.error(
            "Positive workers, even positive repeats, and positive limits are required"
        )
    if min(
        args.train_roots, args.validation_roots, args.test_roots, args.shard, args.seed
    ) < 0 or not 0 < args.budget < float("inf"):
        parser.error("Invalid root count, shard, seed or budget")
    args.source, args.output, args.stockfish = (
        args.source.resolve(),
        args.output.resolve(),
        args.stockfish.resolve(),
    )
    args.pairs = 0
    if args.check_only:
        runtime(args)
        source.initialize()
        print(
            f"Preflight passed. Shard {args.shard} plans {len(planned_roots(args))} roots.",
            flush=True,
        )
    else:
        (index if args.index else collect)(args)
