"""Generate sharded canonical Misty games and causal action-training roots."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys

import chess
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.common import digest
from experiments.common import save_compact as save
from referee import FowBoard, fow_moves, observation, outcome, position_key
from rl.game import Command, play_game
from rl.policy import PolicyAgent, load_policy
from rl.storage import training_lock
from starters.shared.boosted_features import BoostedHistory, boosted_planes
from starters.shared.moves import ObservationTracker, candidates

MISTY_REV = "5ba2c31e52868ba79e34e3eb2e042e14847ab4a9"
EXTERNAL = ROOT / "out/external"
DEFAULT_STOCKFISH = EXTERNAL / "stockfish14/src/stockfish"
NET_HASH = "3475407dc19973ea44467678634cce023d620e419770c111cc8937fe6689ec87"
BOT = ROOT / "bots/misty/arena.py"
PANEL = ROOT / "out/experiments/psro-best3900-fresh-panel-20261111/snapshots"
CHECKPOINTS = {
    "best320": (
        ROOT
        / "out/experiments/top-eleven-policies-round-robin-5400-20261107/snapshots/06.pt",
        "c7177b79558e202e3a0663648b138f87679912a96b397482ac3a6824d629e601",
        320,
        0.6,
    ),
    "medium320": (
        PANEL / "medium320.pt",
        "79e7799c0ddf4c1442cb5349fd9758cc24aee3dca5d29213abc7376b2e2c4957",
        320,
        0.9,
    ),
    "psro3900": (
        PANEL / "psro3900.pt",
        "520db64d5f6c21079115b5519831be13339a61d8d927c3e67e2c31518bad407a",
        3900,
        0.9,
    ),
}
MIX = (
    "misty",
    "misty",
    "misty",
    "misty",
    "best320",
    "best320",
    "medium320",
    "psro3900",
)
SCHEMA = 1
MODELS = {}


def initialize():
    torch.set_num_threads(1)
    for name, (path, _, update, _) in CHECKPOINTS.items():
        model, metadata = load_policy(path)
        if (
            metadata["update"] != update
            or not model.boosted
            or hasattr(model, "memory")
        ):
            raise ValueError(f"Unexpected frozen policy: {name}")
        MODELS[name] = model.requires_grad_(False).eval()


class FrozenPolicy(PolicyAgent):
    def __init__(self, name, seed):
        super().__init__(MODELS[name], CHECKPOINTS[name][3])
        self.rng = torch.Generator().manual_seed(seed)

    @torch.inference_mode()
    def act(self, remaining):
        moves = [
            move
            for move in self.tracker.legal_moves()
            if move.promotion in (None, chess.QUEEN)
        ]
        if not moves:
            raise RuntimeError("Frozen policy has no observation-derived legal move")
        ids = [move.from_square * 64 + move.to_square for move in moves]
        tokens = self.boosted_history.encoded_tokens(self.tracker.rights)
        logits = self.model(boosted_planes(torch.tensor([tokens], dtype=torch.uint8)))[
            0
        ][0, ids]
        move = moves[
            int(
                torch.multinomial(
                    (logits.double() / self.temperature).softmax(0),
                    1,
                    generator=self.rng,
                )
            )
        ]
        self.tracker.record_move(move)
        self.boosted_history.record_move(move)
        return move.uci()


def misty(args, seed, extra=(), bot=BOT):
    return Command(
        (
            "env",
            "RAYON_NUM_THREADS=1",
            "OMP_NUM_THREADS=1",
            "MKL_NUM_THREADS=1",
            f"FOW_STOCKFISH={args.stockfish}",
            sys.executable,
            str(bot),
            "--profile",
            "v1.6",
            "--budget",
            str(args.budget),
            "--belief-cap",
            "500000",
            "--seed",
            str(seed),
            "--fallback-checkpoint",
            str(CHECKPOINTS["best320"][0]),
            *extra,
        )
    )


def split_for(seed, opponent):
    if opponent == "psro3900":
        return "opponent_holdout"
    bucket = int(hashlib.sha256(str(seed).encode()).hexdigest()[:8], 16) % 10
    return "validation" if bucket == 8 else "test" if bucket == 9 else "train"


def action_labels(board, view, legal):
    side = board.turn
    labels = {}
    for move in legal:
        board.push(move)
        try:
            king = board.king(side)
            attackers = (
                list(board.attackers(not side, king)) if king is not None else []
            )
            labels[move.uci()] = dict(
                fatal=king is None or bool(attackers),
                hidden_attack=bool(attackers)
                and all(view[sq] == "?" for sq in attackers),
            )
        finally:
            board.pop()
    return labels


@torch.inference_mode()
def analyze(replay, seed, misty_colors):
    board = FowBoard()
    tracker = {side: ObservationTracker(side) for side in (True, False)}
    history = {side: BoostedHistory(side) for side in tracker}
    repetitions = Counter({position_key(board): 1})
    frames = replay["frames"]
    rng = random.Random(seed)
    eligible = [i for i in range(6, len(frames) - 1) if (i % 2 == 0) in misty_colors]
    boundaries = [i * len(eligible) // 3 for i in range(4)]
    ordinary = {
        rng.choice(eligible[lo:hi]): label
        for lo, hi, label in zip(
            boundaries, boundaries[1:], ("early", "middle", "late")
        )
        if lo < hi
    }
    tactical, seen_tactical, roots = None, 0, []
    for ply, (before, after) in enumerate(zip(frames, frames[1:])):
        if before["ply"] != ply or outcome(board, repetitions) is not None:
            raise ValueError(f"Invalid replay position at ply {ply}")
        for side, color in ((True, "white"), (False, "black")):
            view = before[color]
            if view != observation(board, side):
                raise ValueError(f"Observation mismatch at ply {ply} for {color}")
            tracker[side].observe(view)
            history[side].observe(view, ply)
        move = board.parse_uci(after["move"])
        side = board.turn
        t = tracker[side]
        if ply >= 6 and side in misty_colors:
            legal = candidates(
                t.current, side, t.rights, t.previous, apply_king_safety=False
            )[1]
            if set(legal) != set(fow_moves(board)):
                raise ValueError(
                    f"Observation-derived legal actions mismatch at ply {ply}"
                )
            labels = action_labels(board, t.current, legal)
            tag = ordinary.get(ply)
            keep_tactical = False
            if (
                tag is None
                and any(row["hidden_attack"] for row in labels.values())
                and any(not row["fatal"] for row in labels.values())
            ):
                seen_tactical += 1
                keep_tactical = rng.randrange(seen_tactical) == 0
            if tag or keep_tactical:
                tokens = history[side].encoded_tokens(t.rights)
                policy_moves = [
                    m for m in t.legal_moves() if m.promotion in (None, chess.QUEEN)
                ]
                ids = [m.from_square * 64 + m.to_square for m in policy_moves]
                logits = MODELS["best320"](
                    boosted_planes(torch.tensor([tokens], dtype=torch.uint8))
                )[0][0, ids]
                ranked = [
                    policy_moves[i].uci()
                    for i in torch.argsort(logits, descending=True, stable=True)[
                        :3
                    ].tolist()
                ]
                root = dict(
                    ply=ply,
                    side="white" if side else "black",
                    stratum=tag or "hidden_attack",
                    tokens=tokens,
                    legal=labels,
                    played=move.uci(),
                    candidates=list(dict.fromkeys([move.uci(), *ranked])),
                )
                if tag:
                    roots.append(root)
                else:
                    tactical = root
        t.record_move(move)
        history[side].record_move(move)
        board.push(move)
        repetitions[position_key(board)] += 1
    if replay["reason"] != "Move limit reached" and outcome(board, repetitions) != (
        replay["result"],
        replay["reason"],
    ):
        raise ValueError("Replay terminal result disagrees with canonical rules")
    if tactical:
        roots.append(tactical)
    return sorted(roots, key=lambda root: root["ply"])


def play(task):
    args, folder, pair, color = task
    opponent = MIX[pair % len(MIX)]
    seed = args.seed + args.shard * 1_000_000 + pair
    stem = f"{pair:05d}-{color}"
    path = folder / f"{stem}.json"
    if path.exists():
        existing = json.loads(path.read_text())
        if (existing["seed"], existing["opponent"], existing["misty_side"]) != (
            seed,
            opponent,
            color,
        ):
            raise ValueError(f"Cached game identity mismatch: {path}")
        return stem, existing["result"], len(existing["roots"])
    main = misty(args, 2 * seed)
    other = (
        misty(args, 2 * seed + 1)
        if opponent == "misty"
        else lambda: FrozenPolicy(opponent, 2 * seed + 1)
    )
    white, black = (main, other) if color == "white" else (other, main)
    names = ("misty", opponent) if color == "white" else (opponent, "misty")
    replay = play_game(
        white,
        black,
        base=180.0,
        increment=2.0,
        max_plies=args.max_plies,
        match_id=f"{seed}-{color}",
        white_name=names[0],
        black_name=names[1],
    )
    if replay.get("failedSide") or replay["result"] not in ("1-0", "0-1", "1/2-1/2"):
        save(folder / f"failure-{stem}.json", replay)
        raise RuntimeError(f"{stem}: {replay['reason']}")
    frames = replay["frames"]
    compact = {
        key: replay[key]
        for key in ("id", "white", "black", "result", "reason", "timeControl", "frames")
    }
    compact["rulesVersion"] = "fow-v1"
    trajectory = hashlib.sha256(
        " ".join(frame["move"] for frame in frames[1:]).encode()
    ).hexdigest()
    colors = {True, False} if opponent == "misty" else {color == "white"}
    roots = analyze(compact, 2 * seed + int(color == "black"), colors)
    save(
        path,
        dict(
            seed=seed,
            misty_side=color,
            opponent=opponent,
            partition=split_for(seed, opponent),
            trajectory=trajectory,
            result=replay["result"],
            roots=roots,
            replay=compact,
        ),
    )
    return stem, replay["result"], len(roots)


def identity(args):
    import fow_rust
    import fow_chess
    from fow_chess.rust_health import available

    native = Path(fow_rust.__file__).resolve()
    package = Path(fow_chess.__file__).resolve().parent
    if not available() or not hasattr(fow_rust, "PEnumState"):
        raise RuntimeError("Misty native belief tracking is unavailable")
    if native.suffix != ".so":
        binaries = list(native.parent.glob("fow_rust*.so"))
        if len(binaries) != 1:
            raise RuntimeError(
                f"Could not identify the Misty extension binary under {native.parent}"
            )
        native = binaries[0]
    for name, (path, expected, _, _) in CHECKPOINTS.items():
        if digest(path) != expected:
            raise ValueError(f"Frozen checkpoint hash mismatch: {name}")
    net = args.stockfish.with_name("nn-3475407dc199.nnue")
    if digest(net) != NET_HASH:
        raise ValueError("Unexpected Stockfish evaluation network")
    output = subprocess.check_output(
        [str(args.stockfish)], input="uci\nquit\n", text=True, timeout=15
    )
    if "id name Stockfish 14\n" not in output or "uciok" not in output:
        raise ValueError("Expected a working Stockfish 14 executable")
    deps = (
        Path(__file__),
        BOT,
        ROOT / "referee.py",
        ROOT / "rl/game.py",
        ROOT / "rl/policy.py",
        ROOT / "bots/misty/fallback.py",
        ROOT / "starters/shared/moves.py",
        ROOT / "starters/shared/model.py",
        ROOT / "starters/shared/boosted_features.py",
        ROOT / "starters/shared/observation_history.py",
        ROOT / "training/datasets.py",
        ROOT / "training/artifacts.py",
        ROOT / "rl/storage.py",
    )
    return dict(
        schema=SCHEMA,
        misty=MISTY_REV,
        profile="v1.6",
        belief_cap=500000,
        stockfish_sha256=digest(args.stockfish),
        nnue_sha256=NET_HASH,
        rust_sha256=digest(native),
        misty_files={
            str(path.relative_to(package)): digest(path)
            for path in sorted(package.rglob("*"))
            if path.suffix in (".py", ".json")
        },
        checkpoints={
            name: dict(sha256=spec[1], update=spec[2], temperature=spec[3])
            for name, spec in CHECKPOINTS.items()
        },
        code={str(path.relative_to(ROOT)): digest(path) for path in deps},
        python=sys.version.split()[0],
        torch=str(torch.__version__),
        budget=args.budget,
        max_plies=args.max_plies,
        clock=[180, 2],
        mix=list(MIX),
        seed=args.seed,
        pairs=args.pairs,
    )


def collect(args):
    config = identity(args)
    if args.check_only:
        initialize()
        print(
            "Verified Stockfish 14, native Misty and all three frozen checkpoints",
            flush=True,
        )
        return
    folder = args.output / f"shard-{args.shard:04d}"
    with training_lock(folder):
        manifest = folder / "manifest.json"
        expected = dict(config, shard=args.shard)
        if manifest.exists() and json.loads(manifest.read_text()) != expected:
            raise ValueError(f"Shard settings changed: {manifest}")
        if not manifest.exists():
            save(manifest, expected)
        tasks = [
            (args, folder, pair, color)
            for pair in range(args.pairs)
            for color in ("white", "black")
        ]
        with ProcessPoolExecutor(
            max_workers=args.workers, initializer=initialize
        ) as pool:
            rows = []
            for stem, result, count in pool.map(play, tasks, chunksize=1):
                rows.append((stem, result, count))
                print(f"{stem} {result} roots={count}", flush=True)
        save(
            folder / "complete.json",
            dict(
                manifest_sha256=digest(manifest),
                games=len(rows),
                roots=sum(row[2] for row in rows),
                results=dict(Counter(row[1] for row in rows)),
                records={
                    f"{row[0]}.json": digest(folder / f"{row[0]}.json") for row in rows
                },
            ),
        )


def index(args):
    index_rows, campaign, shards = {}, None, set()
    precedence = {"train": 0, "validation": 1, "test": 2, "opponent_holdout": 3}
    duplicates = 0
    for path in sorted(args.output.glob("shard-*/complete.json")):
        manifest = path.with_name("manifest.json")
        complete, config = (
            json.loads(path.read_text()),
            json.loads(manifest.read_text()),
        )
        if digest(manifest) != complete["manifest_sha256"]:
            raise ValueError(f"Shard manifest changed: {manifest}")
        shards.add(config.pop("shard"))
        if campaign is not None and config != campaign:
            raise ValueError(f"Shard uses a different campaign: {manifest}")
        campaign = config
        for filename, expected in complete["records"].items():
            file = path.with_name(filename)
            if digest(file) != expected:
                raise ValueError(f"Game artifact changed: {file}")
            game = json.loads(file.read_text())
            key, part = game["trajectory"], game["partition"]
            old = index_rows.get(key)
            if old:
                duplicates += 1
                if precedence[old["partition"]] >= precedence[part]:
                    continue
            index_rows[key] = dict(
                file=str(file.relative_to(args.output)),
                sha256=expected,
                partition=part,
                opponent=game["opponent"],
                roots=[r["ply"] for r in game["roots"]],
            )
    if shards != set(range(args.expected_shards)):
        raise ValueError(
            f"Expected shards 0 through {args.expected_shards - 1}, got {sorted(shards)}"
        )
    counts = Counter(row["partition"] for row in index_rows.values())
    root_counts = Counter()
    for row in index_rows.values():
        root_counts[row["partition"]] += len(row["roots"])
    save(
        args.output / "index.json",
        dict(
            schema=SCHEMA,
            shards=sorted(shards),
            duplicates=duplicates,
            games=dict(counts),
            roots=dict(root_counts),
            records=list(index_rows.values()),
        ),
    )
    print(
        f"{len(index_rows)} unique games, {sum(root_counts.values())} roots, {duplicates} duplicates",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stockfish", type=Path, default=DEFAULT_STOCKFISH)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--pairs", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2800000)
    parser.add_argument("--budget", type=float, default=0.5)
    parser.add_argument("--max-plies", type=int, default=1000)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--index", action="store_true")
    parser.add_argument("--expected-shards", type=int, default=32)
    args = parser.parse_args()
    if not 0 <= args.shard < 10000 or not 0 < args.pairs < 1_000_000 or args.seed < 0:
        parser.error("Invalid shard, pair count or campaign seed")
    if (
        not 0 < args.budget < float("inf")
        or min(args.workers, args.max_plies, args.expected_shards) < 1
    ):
        parser.error(
            "Budget, workers, move limit and expected shard count must be positive"
        )
    args.stockfish = args.stockfish.resolve()
    (index if args.index else collect)(args)


if __name__ == "__main__":
    main()
