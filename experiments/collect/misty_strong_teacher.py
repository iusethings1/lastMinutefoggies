"""Collect matched shallow and deeper search targets on strong self-play games."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from referee import FowBoard, fow_moves, observation
from rl.storage import training_lock
from experiments.collect import misty_teacher as teacher
from experiments.components.risk_labels import truth_labels
from experiments.common import digest, save

OUT = teacher.OUT / "strong-teacher"
SOURCE_NAMES = ("misty-clock-scale-20261112", "misty-king-rescue-20261112")
DEEP, SHALLOW = 4096, 768
SEEDS = (2591801, 2591833)
SELECTION_SEED = 2590071


def planned_roots(game, seed):
    frames = game["frames"]
    final = len(frames) - 2
    if final < 8:
        return []
    rng = random.Random(seed)
    ordinary = set()
    for lo, hi in (
        (6, min(final, 24)),
        (min(final, 25), min(final, 56)),
        (min(final, 57), final),
    ):
        ordinary.add(rng.randint(lo, hi))
    current = FowBoard()
    tactical = []
    for ply, frame in enumerate(frames[:-1]):
        side = current.turn
        color = "white" if side else "black"
        if ply >= 6:
            view = frame[color]
            assert observation(current, side) == view
            safe, hidden_fatal = False, False
            for move in fow_moves(current):
                current.push(move)
                try:
                    king = current.king(side)
                    attackers = current.attackers(not side, king)
                    safe |= not bool(attackers)
                    hidden_fatal |= bool(attackers) and all(
                        view[square] == "?" for square in attackers
                    )
                finally:
                    current.pop()
                if safe and hidden_fatal:
                    tactical.append(ply)
                    break
        current.push_uci(frames[ply + 1]["move"])
    tactical = [ply for ply in tactical if ply not in ordinary]
    chosen = [(ply, "ordinary") for ply in sorted(ordinary)]
    if tactical:
        chosen.append((rng.choice(tactical), "hidden_attack"))
    return chosen


def source_roots():
    roots, identities = [], {}
    for name in SOURCE_NAMES:
        folder = ROOT / "out" / "experiments" / name
        audit = folder / "audit.json"
        match = folder / "results.json"
        assert json.loads(audit.read_text())["results_sha256"] == digest(match)
        identities[name] = digest(audit)
        result = json.loads(match.read_text())
        games = result["games"] if "games" in result else result["rows"]
        selected = sorted({row["seed"] for row in games})
        validation = set(random.Random(SELECTION_SEED).sample(selected, 2))
        for item in games:
            path = folder / f"{item['seed']}-{item['color']}.json"
            stored = json.loads(path.read_text())
            assert stored["summary"] == item and item["failure"] is None
            partition = "validation" if item["seed"] in validation else "train"
            for ply, tag in planned_roots(
                stored["replay"], SELECTION_SEED + len(roots)
            ):
                roots.append(
                    dict(
                        index=len(roots),
                        file=str(path.relative_to(ROOT)),
                        sha256=digest(path),
                        ply=ply,
                        tag=tag,
                        partition=partition,
                    )
                )
    return roots, identities


def collect(root):
    path = OUT / f"{root['index']:04}.json"
    if path.exists():
        row = json.loads(path.read_text())
        assert row["root"] == root
        return row
    source = ROOT / root["file"]
    assert digest(source) == root["sha256"]
    replay = json.loads(source.read_text())["replay"]
    depths = (SHALLOW, DEEP) if root["partition"] == "validation" else (DEEP,)
    answers = {}
    for depth in depths:
        teacher.ROUNDS = depth
        answers[str(depth)] = [
            teacher.trial(replay, root, seed, risk=True) for seed in SEEDS
        ]
    board = FowBoard()
    for frame in replay["frames"][1 : root["ply"] + 1]:
        board.push_uci(frame["move"])
    moves = fow_moves(board)
    labels = truth_labels(board, Counter(), moves).astype(bool).tolist()
    true_danger = {move.uci(): danger for move, danger in zip(moves, labels)}
    for runs in answers.values():
        for run in runs:
            if run["status"] == "ok":
                assert set(run["actions"]) == set(true_danger)
    row = dict(root=root, answers=answers, true_danger=true_danger)
    save(path, row)
    return row


def run():
    roots, identities = source_roots()
    manifest = dict(
        roots=roots,
        source_audits=identities,
        seeds=SEEDS,
        deep=DEEP,
        shallow=SHALLOW,
        profile=teacher.PROFILE,
        misty_commit=teacher.MISTY_COMMIT,
        cap=teacher.BELIEF_CAP,
        runner_sha256=digest(Path(__file__)),
        teacher_sha256=digest(Path(teacher.__file__)),
        stockfish_sha256=digest(teacher.STOCKFISH),
        native_sha256=digest(teacher.SITE / "fow_rust.so"),
    )
    path = OUT / "manifest.json"
    if path.exists():
        assert json.loads(path.read_text()) == json.loads(json.dumps(manifest))
    else:
        save(path, manifest)
    status, records = Counter(), {}
    with ProcessPoolExecutor(max_workers=1) as pool:
        for i, row in enumerate(pool.map(collect, roots)):
            filename = f"{row['root']['index']:04}.json"
            records[filename] = digest(OUT / filename)
            for depth, runs in row["answers"].items():
                status.update(
                    f"{row['root']['partition']}/{depth}/{run['status']}"
                    for run in runs
                )
            if (i + 1) % 8 == 0:
                print(i + 1, dict(status), flush=True)
    save(
        OUT / "collection.json",
        dict(records=records, statuses=dict(status), manifest_sha256=digest(path)),
    )
    print(dict(status), flush=True)


if __name__ == "__main__":
    with training_lock(OUT):
        run()
