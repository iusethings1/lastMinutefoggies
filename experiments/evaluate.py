"""Compare frozen policies and observation-wire bots with one explicit protocol.

Use --roster for a JSON list of policy, command, Misty or agent-factory entries.
Games are color paired, use the canonical referee and retain full replays.
This runner does not select or promote training checkpoints.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import importlib
import itertools
import json
import math
from pathlib import Path
import random
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.common import digest, load, save
from rl.storage import training_lock

_MODELS = {}
_SETUPS = {}


def location(value):
    path = Path(value)
    return (ROOT / path).resolve() if not path.is_absolute() else path.resolve()


def command_location(value):
    """Python venv identity depends on its executable path, not its realpath."""
    path = Path(value).expanduser()
    return (ROOT / path).absolute() if not path.is_absolute() else path.absolute()


def symbol(name):
    module, attribute = name.split(":", 1)
    return getattr(importlib.import_module(module), attribute)


def read_roster(path):
    document = load(path)
    if isinstance(document, dict):
        document = document["players"]
    if not isinstance(document, list) or len(document) < 2:
        raise ValueError("A roster needs at least two players")
    roster = []
    for row in document:
        if isinstance(row, list) and len(row) == 3:
            row = dict(label=row[0], path=row[1], best=row[2])
        row = dict(row)
        row.setdefault("type", "policy" if "path" in row else "command")
        if not isinstance(row.get("label"), str) or not row["label"]:
            raise ValueError("Every player needs a nonempty label")
        if row["type"] not in {"policy", "command", "misty", "factory"}:
            raise ValueError("Player type must be policy, command, misty or factory")
        roster.append(row)
    if len({row["label"] for row in roster}) != len(roster):
        raise ValueError("Player labels must be unique")
    return roster


def protocol(args):
    return dict(
        pairs=args.pairs,
        seed=args.seed,
        base_time=args.base_time,
        increment=args.increment,
        max_plies=args.max_plies,
    )


def prepare(args, requested, folder):
    """Freeze input policies once; a resume continues using these snapshots."""
    path = folder / "manifest.json"
    identity = dict(requested=requested, protocol=protocol(args), shard=args.shard)
    if path.exists():
        manifest = load(path)
        if any(manifest[key] != value for key, value in identity.items()):
            raise ValueError("Comparison settings changed; use a new output directory")
        verify(manifest, folder)
        return manifest
    from rl.policy import load_policy

    roster = []
    for index, item in enumerate(requested):
        entry = dict(item)
        entry["artifacts"] = {
            str(location(name)): digest(location(name))
            for name in item.get("artifacts", [])
        }
        if entry["type"] == "policy" or entry.get("checkpoint"):
            key = "path" if entry["type"] == "policy" else "checkpoint"
            source = location(entry[key])
            checksum = digest(source)
            snapshot = folder / "snapshots" / f"{index:03d}.pt"
            snapshot.parent.mkdir(exist_ok=True)
            temporary = snapshot.with_suffix(".tmp")
            shutil.copy2(source, temporary)
            if digest(temporary) != checksum or digest(source) != checksum:
                raise ValueError("Checkpoint changed while snapshotting")
            temporary.replace(snapshot)
            _, metadata = load_policy(snapshot, best=entry.get("best", False))
            if (
                "expected_update" in entry
                and metadata.get("update") != entry["expected_update"]
            ):
                raise ValueError(f"Unexpected update for {entry['label']}")
            entry.update(
                snapshot=str(snapshot.relative_to(folder)),
                snapshot_sha256=checksum,
                source_sha256=checksum,
            )
            entry.pop(key)
        if entry["type"] == "command":
            argv = entry.get("argv")
            if (
                not isinstance(argv, list)
                or not argv
                or not all(isinstance(a, str) for a in argv)
            ):
                raise ValueError("Command players need a nonempty argv string list")
            argv = list(argv)
            entry["argv"] = argv
            for index_, value in enumerate(argv):
                try:
                    candidate = command_location(value)
                    if index_ == 0 and not candidate.is_file():
                        executable = shutil.which(value)
                        if executable:
                            candidate = command_location(executable)
                    if candidate.is_file():
                        argv[index_] = str(candidate)
                        entry["artifacts"][str(candidate)] = digest(candidate)
                except OSError:
                    pass  # A literal command argument need not be a filename.
        elif entry["type"] == "misty":
            from experiments.collect import misty_selfplay as source

            settings = argparse.Namespace(**vars(args))
            settings.budget = entry.get("budget", args.budget)
            settings.stockfish = location(entry.get("stockfish", args.stockfish))
            entry["runtime"] = source.identity(settings)
            entry["stockfish"] = str(settings.stockfish)
            entry["budget"] = settings.budget
            entry["python"] = str(command_location(entry.get("python", sys.executable)))
            entry["bot"] = str(location(entry.get("bot", "bots/misty/arena.py")))
            entry["artifacts"][entry["bot"]] = digest(entry["bot"])
            if entry.get("fit"):
                from bots.misty.reranker import load_models

                entry["fit"] = str(location(entry["fit"]))
                load_models(Path(entry["fit"]), entry.get("arm", "history"))
                for fit_file in Path(entry["fit"]).glob("*.pt"):
                    entry["artifacts"][str(fit_file)] = digest(fit_file)
                for name in ("manifest.json", "results.json"):
                    fit_file = Path(entry["fit"]) / name
                    entry["artifacts"][str(fit_file)] = digest(fit_file)
        elif entry["type"] == "factory":
            import inspect

            factory = symbol(entry["factory"])
            name = inspect.getsourcefile(factory)
            if name:
                entry["artifacts"][name] = digest(name)
            if entry.get("prior_checkpoint"):
                origin = location(entry["prior_checkpoint"])
                snapshot = folder / "snapshots" / f"{index:03d}-prior.pt"
                snapshot.parent.mkdir(exist_ok=True)
                checksum = digest(origin)
                shutil.copy2(origin, snapshot)
                if digest(snapshot) != checksum or digest(origin) != checksum:
                    raise ValueError("Prior changed while snapshotting")
                entry.update(
                    prior_snapshot=str(snapshot.relative_to(folder)),
                    prior_sha256=checksum,
                )
        roster.append(entry)
    manifest = dict(
        schema=1, **identity, roster=roster, runner_sha256=digest(Path(__file__))
    )
    save(path, manifest)
    return manifest


def verify(manifest, folder):
    if manifest["runner_sha256"] != digest(Path(__file__)):
        raise ValueError(
            "Comparison runner changed; restore its recorded source or use a new output"
        )
    for entry in manifest["roster"]:
        if (
            entry.get("prior_snapshot")
            and digest(folder / entry["prior_snapshot"]) != entry["prior_sha256"]
        ):
            raise ValueError("Frozen opponent prior changed")
        if (
            entry.get("snapshot")
            and digest(folder / entry["snapshot"]) != entry["snapshot_sha256"]
        ):
            raise ValueError("Frozen policy snapshot changed")
        for path, expected in entry["artifacts"].items():
            if digest(path) != expected:
                raise ValueError(f"Frozen comparison artifact changed: {path}")


def player(entry, seed, folder, telemetry):
    from rl.game import Command
    from rl.policy import PolicyAgent, load_policy

    model = None
    if entry.get("snapshot"):
        key = (str(folder / entry["snapshot"]), entry.get("best", False))
        if key not in _MODELS:
            _MODELS[key] = load_policy(key[0], best=key[1])[0].requires_grad_(False)
        model = _MODELS[key]
    if entry["type"] == "policy":
        temperature = float(entry.get("temperature", 0.9))
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Policy temperature must be finite and positive")
        return lambda: PolicyAgent(model, temperature)
    if entry["type"] == "misty":
        from experiments.collect.misty_selfplay import CHECKPOINTS

        extra = list(entry.get("extra", []))
        if entry.get("fit"):
            extra += [
                "--reranker-fit",
                entry["fit"],
                "--reranker-arm",
                entry.get("arm", "history"),
                "--reranker-telemetry",
                str(telemetry),
            ]
        return Command(
            tuple(
                [
                    "env",
                    "RAYON_NUM_THREADS=1",
                    "OMP_NUM_THREADS=1",
                    "MKL_NUM_THREADS=1",
                    f"FOW_STOCKFISH={entry['stockfish']}",
                    entry["python"],
                    entry["bot"],
                    "--profile",
                    entry.get("profile", "v1.6"),
                    "--budget",
                    str(entry["budget"]),
                    "--belief-cap",
                    str(entry.get("belief_cap", 500000)),
                    "--seed",
                    str(seed),
                    "--fallback-checkpoint",
                    str(CHECKPOINTS["best320"][0]),
                    *extra,
                ]
            )
        )
    if entry["type"] == "command":
        substitutions = {
            "seed": str(seed),
            "telemetry": str(telemetry),
            "root": str(ROOT),
        }
        argv = []
        for argument in entry["argv"]:
            for key, value in substitutions.items():
                argument = argument.replace("{" + key + "}", value)
            argv.append(argument)
        return Command(tuple(argv))
    setup = entry.get("setup")
    if setup:
        import numpy as np
        import torch

        setup_seed = int(entry.get("setup_seed", 0))
        settings = json.dumps(
            (entry.get("setup_kwargs", {}), setup_seed), sort_keys=True
        )
        if setup in _SETUPS and _SETUPS[setup] != settings:
            raise ValueError(
                "A shared setup function cannot use conflicting settings in one worker"
            )
        if setup not in _SETUPS:
            python_state, numpy_state = random.getstate(), np.random.get_state()
            try:
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(setup_seed)
                    random.seed(setup_seed)
                    np.random.seed(setup_seed % 2**32)
                    symbol(setup)(**entry.get("setup_kwargs", {}))
            finally:
                random.setstate(python_state)
                np.random.set_state(numpy_state)
            _SETUPS[setup] = settings
    kwargs = dict(entry.get("kwargs", {}), seed=seed)
    if model is not None:
        kwargs["model"] = model
    if entry.get("prior_snapshot"):
        from search.opponent_prior import MistyStudentPrior

        kwargs["opponent_prior"] = MistyStudentPrior(folder / entry["prior_snapshot"])
    factory = symbol(entry["factory"])
    return lambda: factory(**kwargs)


def game(task):
    """A complete canonical-referee game; the pair shares its comparison seed."""
    import torch
    import numpy as np
    from rl.game import play_game

    torch.set_num_threads(1)

    folder, manifest, matchup, pair, reverse = task
    folder = Path(folder)
    a, b = tuple(itertools.combinations(range(len(manifest["roster"])), 2))[matchup]
    white, black = (b, a) if reverse else (a, b)
    seed = manifest["protocol"]["seed"] + (
        ((manifest["shard"] or 0) * math.comb(len(manifest["roster"]), 2) + matchup)
        * manifest["protocol"]["pairs"]
        + pair
    )
    filename = f"{matchup:03d}-{pair:05d}-{int(reverse)}.json"
    path = folder / "games" / filename
    plan_sha256 = digest(folder / "manifest.json")
    identity = dict(
        matchup=matchup,
        pair=pair,
        reverse=reverse,
        seed=seed,
        white=manifest["roster"][white]["label"],
        black=manifest["roster"][black]["label"],
        manifest_sha256=plan_sha256,
    )
    if path.exists():
        saved = load(path)
        if any(saved[key] != value for key, value in identity.items()):
            raise ValueError("Saved game identity changed")
        validate_game(saved)
        return filename, digest(path)
    verify(manifest, folder)
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            random.seed(seed)
            np.random.seed(seed % 2**32)
            factories = [
                player(
                    manifest["roster"][i],
                    seed * (len(manifest["roster"]) + 1) + i,
                    folder,
                    path.with_suffix(f".{i}.jsonl"),
                )
                for i in (white, black)
            ]
            cfg = manifest["protocol"]
            agents = {}

            def capture(factory, label):
                if not callable(factory):
                    return factory

                def create():
                    agents[label] = factory()
                    return agents[label]

                return create

            factories = [
                capture(factory, identity[side])
                for factory, side in zip(factories, ("white", "black"))
            ]
            replay = play_game(
                *factories,
                white_name=identity["white"],
                black_name=identity["black"],
                base=cfg["base_time"],
                increment=cfg["increment"],
                max_plies=cfg["max_plies"],
            )
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
    diagnostics = {}
    for label, agent in agents.items():
        if hasattr(agent, "events"):
            timings = getattr(agent, "seconds", [])
            diagnostics[label] = dict(
                decisions=len(agent.events),
                failure=getattr(agent, "failure", None),
                statuses=dict(Counter(event["status"] for event in agent.events)),
                changed_by_search=sum(
                    event.get("kl", 0.0) > 1e-10 for event in agent.events
                ),
                mean_ms=1000 * sum(timings) / len(timings) if timings else None,
                events=agent.events,
            )
    row = dict(**identity, replay=replay, diagnostics=diagnostics)
    if replay["result"] not in {"1-0", "0-1", "1/2-1/2"}:
        save(path.with_name("failure-" + filename), row)
    validate_game(row)
    save(path, row)
    print(
        identity["white"],
        "vs",
        identity["black"],
        "seed",
        seed,
        replay["result"],
        flush=True,
    )
    return filename, digest(path)


def validate_game(row):
    replay = row["replay"]
    if replay["result"] not in {"1-0", "0-1", "1/2-1/2"}:
        raise ValueError("Game has no terminal result; it cannot be scored")


def summarize(rows, *, include_matchups=True):
    """Count forfeits in the score and expose them separately; bootstrap pairs."""
    labels = sorted({r[side] for r in rows for side in ("white", "black")})
    standings = {}
    for label in labels:
        selected = [r for r in rows if label in (r["white"], r["black"])]
        counts = Counter(wins=0, losses=0, draws=0, failures=0)
        colors = {
            side: Counter(wins=0, losses=0, draws=0) for side in ("white", "black")
        }
        pairs, opponents = {}, {}
        reasons = Counter()
        for row in selected:
            replay = row["replay"]
            side = "white" if row["white"] == label else "black"
            result = replay["result"]
            outcome = (
                "draws"
                if result == "1/2-1/2"
                else "wins"
                if (result == "1-0") == (side == "white")
                else "losses"
            )
            counts[outcome] += 1
            counts["failures"] += int(replay.get("failedSide") == side)
            colors[side][outcome] += 1
            reasons[replay["reason"]] += 1
            key = (row["seed"], row["matchup"], row["pair"])
            group = pairs.setdefault(key, {})
            if side in group:
                raise ValueError("Repeated player/color in a comparison pair")
            group[side] = {"wins": 1.0, "draws": 0.5, "losses": 0.0}[outcome]
            other = row["black"] if side == "white" else row["white"]
            opponents.setdefault(other, []).append(group[side])
        if any(set(p) != {"white", "black"} for p in pairs.values()):
            raise ValueError("Incomplete comparison color pair")
        values = [sum(p.values()) / 2 for p in pairs.values()]
        rng = random.Random(18191)
        bootstrap = sorted(
            sum(rng.choices(values, k=len(values))) / len(values) for _ in range(2000)
        )
        standings[label] = dict(
            counts,
            games=len(selected),
            score=sum(values) / len(values),
            paired_interval=[bootstrap[49], bootstrap[1949]],
            by_color={side: dict(c) for side, c in colors.items()},
            reasons=dict(reasons),
            opponent_scores={name: sum(v) / len(v) for name, v in opponents.items()},
        )
    result = dict(
        games=len(rows),
        standings=standings,
        failures=[
            {key: row[key] for key in ("seed", "white", "black")}
            | {
                "failure": row["replay"]["failedSide"],
                "reason": row["replay"]["reason"],
            }
            for row in rows
            if row["replay"].get("failedSide")
        ],
    )
    if include_matchups:
        groups = {}
        for row in rows:
            groups.setdefault(row["matchup"], []).append(row)
        result["matchups"] = {
            str(matchup): summarize(group, include_matchups=False)
            for matchup, group in sorted(groups.items())
        }
    return result


def records(folder, done):
    if digest(folder / "manifest.json") != done["manifest_sha256"]:
        raise ValueError("Comparison manifest changed")
    rows = []
    for name, expected in done["records"].items():
        path = folder / "games" / name
        if digest(path) != expected:
            raise ValueError("Saved game changed")
        row = load(path)
        validate_game(row)
        if row["manifest_sha256"] != done["manifest_sha256"]:
            raise ValueError("Saved game has a different manifest")
        rows.append(row)
    manifest = load(folder / "manifest.json")
    expected = math.comb(len(manifest["roster"]), 2) * manifest["protocol"]["pairs"] * 2
    if len(rows) != expected:
        raise ValueError("Comparison has an incomplete game count")
    return rows


def run(args, requested):
    folder = (
        args.output if args.shard is None else args.output / f"shard-{args.shard:04d}"
    )
    with training_lock(folder):
        manifest = prepare(args, requested, folder)
        if args.prepare_only:
            print(folder / "manifest.json")
            return
        path = folder / "complete.json"
        if path.exists():
            rows = records(folder, load(path))
        else:
            (folder / "games").mkdir(exist_ok=True)
            tasks = [
                (str(folder), manifest, matchup, pair, reverse)
                for matchup in range(math.comb(len(manifest["roster"]), 2))
                for pair in range(args.pairs)
                for reverse in (False, True)
            ]
            if args.workers == 1:
                completed = dict(map(game, tasks))
            else:
                with ProcessPoolExecutor(max_workers=args.workers) as pool:
                    completed = dict(pool.map(game, tasks))
            done = dict(
                manifest_sha256=digest(folder / "manifest.json"), records=completed
            )
            rows = records(folder, done)
            save(path, done)
        result = dict(status="completed", **summarize(rows))
        save(folder / "results.json", result)
        print(json.dumps(result, indent=2))


def index(args):
    rows, configurations = [], []
    for shard in range(args.expected_shards):
        folder = args.output / f"shard-{shard:04d}"
        manifest = load(folder / "manifest.json")
        if manifest["shard"] != shard:
            raise ValueError("Shard identity changed")
        configuration = {
            k: manifest[k] for k in ("requested", "roster", "protocol", "runner_sha256")
        }
        configurations.append(configuration)
        rows.extend(records(folder, load(folder / "complete.json")))
    if any(c != configurations[0] for c in configurations):
        raise ValueError("Incompatible comparison shards")
    result = dict(status="completed", **summarize(rows), config=configurations[0])
    save(args.output / "results.json", result)
    print(json.dumps(result, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roster", type=Path)
    parser.add_argument("--output", "--out", type=Path, required=True)
    parser.add_argument("--pairs", type=int, help="Color pairs per matchup per shard")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--base-time", type=float, default=180.0)
    parser.add_argument("--increment", type=float, default=2.0)
    parser.add_argument("--max-plies", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--shard", type=int)
    parser.add_argument("--expected-shards", type=int, default=8)
    parser.add_argument("--index", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--preset", choices=("misty-reranker", "opponent-prior"))
    parser.add_argument(
        "--prior",
        type=Path,
        default=ROOT / "out/experiments/misty-opponent-prior-20261119/prior.pt",
    )
    parser.add_argument("--fit", type=Path)
    parser.add_argument(
        "--arm", choices=("history", "native_features"), default="history"
    )
    parser.add_argument(
        "--stockfish",
        type=Path,
        default=ROOT / "out/external/stockfish14/src/stockfish",
    )
    parser.add_argument("--budget", type=float, default=0.5)
    args = parser.parse_args(argv)
    if args.pairs is None:
        args.pairs = {"misty-reranker": 4, "opponent-prior": 50}.get(args.preset, 10)
    if args.seed is None:
        args.seed = {"misty-reranker": 63000000000, "opponent-prior": 66119000}.get(
            args.preset, 9137
        )
    if (
        min(args.pairs, args.max_plies, args.workers, args.expected_shards) < 1
        or args.seed < 0
    ):
        parser.error("Counts must be positive and seed nonnegative")
    if args.shard is not None and not 0 <= args.shard < args.expected_shards:
        parser.error("Shard must be within expected-shards")
    if not (
        math.isfinite(args.base_time)
        and args.base_time > 0
        and math.isfinite(args.increment)
        and args.increment >= 0
        and math.isfinite(args.budget)
        and args.budget > 0
    ):
        parser.error("Invalid clocks or search budget")
    args.output = args.output.resolve()
    if args.index:
        return index(args)
    if args.preset == "opponent-prior":
        from experiments.collect.misty_selfplay import CHECKPOINTS

        shared = dict(
            type="factory",
            factory="experiments.components.search_agent:SearchAgent",
            checkpoint=str(CHECKPOINTS["best320"][0]),
            expected_update=320,
            kwargs=dict(mode="multinomial", search_budget=args.budget),
            artifacts=[
                "search/belief.py",
                "search/recovering_belief.py",
                "search/opponent_prior.py",
                "search/prior_network.py",
                "search/two_ply.py",
                "search/root_update.py",
                "experiments/components/policy_agent.py",
            ],
        )
        requested = [
            dict(
                shared,
                label="misty_prior_search",
                prior_checkpoint=str(args.prior.resolve()),
            ),
            dict(shared, label="uniform_search"),
            dict(label="native_misty", type="misty"),
        ]
    elif args.preset:
        if not args.fit:
            parser.error("Misty reranker comparison requires --fit")
        if args.shard is None:
            args.shard = 0
        requested = [
            dict(
                label="reranker",
                type="misty",
                bot="bots/misty/reranker.py",
                fit=str(args.fit.resolve()),
                arm=args.arm,
            ),
            dict(label="native", type="misty"),
        ]
    elif args.roster:
        requested = read_roster(args.roster)
    else:
        parser.error("Choose an explicit --roster or --preset")
    return run(args, requested)


if __name__ == "__main__":
    main()
