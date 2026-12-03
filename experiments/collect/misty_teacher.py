"""Collect all-action values and sampled risk from Misty on causal replay prefixes."""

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
from referee import FowBoard
from rl.storage import training_lock
from starters.shared.boosted_features import BoostedHistory
from starters.shared.moves import ObservationTracker, candidates
from experiments.common import digest, save
from experiments.components.misty_config import (
    BELIEF_CAP,
    MISTY_COMMIT,
    PROFILE,
    SITE,
    STOCKFISH,
)
from experiments.components.misty_config import LOCKED_ACTION_VALUES as LOCKED
from bots.misty.arena import PROFILES, PerspectiveView, misty_observation

OUT = ROOT / "out/experiments/misty-action-teacher-20261112"
ARCHIVE = ROOT / "out/experiments/fow-board-value-20261112/manifest.json"
SEEDS = (2442311, 2442313)
ROUNDS, WORLDS = 768, 128


def root_inputs(replay, ply, strategy):
    side = ply % 2 == 0
    color = "white" if side else "black"
    tracker, history = ObservationTracker(side), BoostedHistory(side)
    previous = last_move = None
    for index, frame in enumerate(replay["frames"][: ply + 1]):
        view = frame[color]
        assert frame["ply"] == index
        tracker.observe(view)
        history.observe(view, index)
        if index:
            opponent_moved = ((index - 1) % 2 == 0) != side
            obs = misty_observation(view, previous, side, opponent_moved, last_move)
            if opponent_moved:
                strategy.observe_opp_move(obs)
            else:
                strategy.observe_own_move(last_move, obs)
        if index < ply and (index % 2 == 0) == side:
            last_move = chess.Move.from_uci(replay["frames"][index + 1]["move"])
            tracker.record_move(last_move)
            history.record_move(last_move)
        previous = view
    legal = candidates(
        tracker.current, side, tracker.rights, tracker.previous, apply_king_safety=False
    )[1]
    obs = misty_observation(tracker.current, None, side, False, None)
    view = PerspectiveView(
        side, legal, obs.visibility_mask, obs.visible_pieces, 180_000, 2000
    )
    return view, history.encoded_tokens(tracker.rights)


def risks(enumerator, moves, seed):
    fens = enumerator.sample_root_fens(n=WORLDS, rng=random.Random(seed))
    counts, immediate_wins = Counter(), Counter()
    for fen in fens:
        board = FowBoard(fen)
        assert set(moves) <= set(board.pseudo_legal_moves)
        for move in moves:
            board.push(move)
            own = board.king(not board.turn)
            enemy = board.king(board.turn)
            if own is None or board.is_attacked_by(board.turn, own):
                counts[move] += 1
            elif enemy is None:
                immediate_wins[move] += 1
            board.pop()
    return len(fens), counts, immediate_wins


def trial(replay, root, seed, risk=True):
    ply = root["ply"]
    strategy = PROFILES[PROFILE].build_strategy(
        seed=seed,
        time_budget_seconds=None,
        p_max_size=BELIEF_CAP,
        iterations=ROUNDS,
        capture_telemetry=False,
    )
    try:
        strategy.reset(ply % 2 == 0)
        try:
            view, tokens = root_inputs(replay, ply, strategy)
        except RuntimeError as exc:
            if not str(exc).startswith("P became empty after "):
                raise
            return dict(status="belief_exhausted", error=str(exc))
        engine = strategy._engine
        chosen = strategy.pick_move(view)
        legal = view.own_legal_moves
        assert chosen in legal
        solution = engine.last_solution
        if solution is None:
            return dict(status="opening_book", chosen=chosen.uci())
        legal_set = set(legal)
        outside = [
            m.uci() for m in solution.action_values_at_root if m not in legal_set
        ]
        if risk:
            count, lost, won = risks(engine.enumerator, legal, seed + 1)
        else:
            count, lost, won = 0, {}, {}
        actions = {
            m.uci(): dict(
                value=solution.action_values_at_root.get(m),
                policy=solution.strategy_at_root.get(m, 0.0),
                fatal=lost.get(m, 0),
                immediate_win=won.get(m, 0),
            )
            for m in legal
        }
        assert all(
            float(a["value"]) == a["value"] and abs(a["value"]) < 10
            for a in actions.values()
            if a["value"] is not None
        )
        return dict(
            status="ok",
            chosen=chosen.uci(),
            actions=actions,
            outside=outside,
            worlds=count,
            belief=engine.enumerator.size,
            iterations=solution.iterations,
            solver_roots=solution.n_roots,
            tokens=tokens,
        )
    finally:
        strategy.close()


def row(task):
    root, directory, repeats, risk = task
    destination = directory / f"{root['index']:05}.json"
    if destination.exists():
        return json.loads(destination.read_text())
    source = root["source"]
    path = ROOT / "game_data" / source["file"]
    assert digest(path) == source["sha256"]
    replay = json.loads(path.read_text())
    runs = [
        trial(replay, root, base + 101 * root["index"], risk=risk)
        for base in SEEDS[:repeats]
    ]
    info = dict(index=root["index"], runs=runs)
    save(destination, info)
    print(root["index"], [r["status"] for r in runs], flush=True)
    return info


def roots_for(args, source):
    if args.partition == "locked":
        return [r for r in source["roots"] if r["partition"] == "validation"][
            : args.limit
        ]
    manifest = json.loads(ARCHIVE.read_text())
    blocked = {r["source"]["trajectory"] for r in source["roots"]}
    choices = [
        r for r in manifest["games"][args.partition] if r["trajectory"] not in blocked
    ]
    random.Random(2442317).shuffle(choices)
    selected = []
    for entry in choices:
        valid = [p for p in entry["positions"] if 10 <= p <= 80]
        if not valid:
            continue
        generator = random.Random(2442321 + len(selected))
        ply = generator.choice(valid)
        selected.append(dict(index=len(selected), ply=ply, source=entry))
        if len(selected) == args.limit:
            break
    assert len(selected) == args.limit
    return selected


def run(args):
    os.environ["FOW_V2_CLOCK_TIME"] = "0"
    source = LOCKED / "manifest.json"
    roots = roots_for(args, json.loads(source.read_text()))
    inputs = [
        Path(__file__),
        STOCKFISH,
        SITE / "fow_rust.so",
        ROOT / "bots/misty/arena.py",
        ROOT / "starters/shared/moves.py",
        source,
    ]
    if args.partition != "locked":
        inputs.append(ARCHIVE)
    manifest = dict(
        roots=roots,
        partition=args.partition,
        repetitions=args.repeats,
        rounds=ROUNDS,
        risk_worlds=WORLDS if args.risk else 0,
        seeds=list(SEEDS),
        profile=PROFILE,
        belief_cap=BELIEF_CAP,
        misty_commit=MISTY_COMMIT,
        inputs={str(p.relative_to(ROOT)): digest(p) for p in inputs},
    )
    path = args.output / "manifest.json"
    if path.exists():
        assert json.loads(path.read_text()) == manifest
    else:
        save(path, manifest)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = ((root, args.output, args.repeats, args.risk) for root in roots)
        rows = list(pool.map(row, tasks))
    assert [r["index"] for r in rows] == [r["index"] for r in roots]
    statuses = Counter(t["status"] for r in rows for t in r["runs"])
    save(
        args.output / "collection.json",
        dict(
            statuses=dict(statuses),
            manifest_sha256=digest(path),
            records=[f"{r['index']:05}.json" for r in rows],
        ),
    )
    print(dict(statuses), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument(
        "--partition", choices=("locked", "train", "validation"), default="locked"
    )
    parser.add_argument("--limit", type=int, default=64)
    parser.add_argument("--repeats", type=int, choices=(1, 2), default=2)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--risk", action=argparse.BooleanOptionalAction, default=True)
    options = parser.parse_args()
    with training_lock(options.output):
        run(options)
