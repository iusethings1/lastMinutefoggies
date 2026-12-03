"""Collect full-board Fog of War outcomes and Stockfish leaf labels."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import sys

import chess
import chess.engine
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from referee import FowBoard, observation
from rl.storage import training_lock
from experiments.components.misty_config import STOCKFISH
from experiments.common import digest, save
from experiments.components.risk_model import DATA

OUT = ROOT / "out/experiments/fow-board-value-20261112"
COUNT = {"train": 4096, "validation": 512}
CUTOFF = "2026-10-22"
SEED = 2411252
POSITIONS = 8
REASONS = {"King capturable", "Threefold repetition", "50-move rule", "No legal moves"}
SYMBOLS = "-PNBRQKpnbrqk"


def board_features(board):
    """Use the viewpoint of the hypothetical side to move."""
    if board.turn == chess.BLACK:
        board = board.copy(stack=False)
        board.apply_mirror()
    pieces = [
        SYMBOLS.index(piece.symbol()) if (piece := board.piece_at(i)) else 0
        for i in range(64)
    ]
    visible = [
        [int(c != "?") for c in observation(board, side)] for side in (True, False)
    ]
    rights = [int(board.has_kingside_castling_rights(side)) for side in (True, False)]
    rights += [int(board.has_queenside_castling_rights(side)) for side in (True, False)]
    return (
        pieces,
        visible,
        rights,
        64 if board.ep_square is None else board.ep_square,
        min(100, board.halfmove_clock),
    )


def select_games():
    audit = json.loads((DATA / "manifest.json").read_text())["partitions"][
        "validation"
    ]["sources"]
    blocked = {record["file"] for record in audit}
    seen = {record["trajectory"] for record in audit}
    pool = sorted((ROOT / "game_data").glob("*.json"))
    rng = random.Random(SEED)
    rng.shuffle(pool)
    selected = {name: [] for name in COUNT}
    for path in pool:
        if path.name in blocked:
            continue
        raw = path.read_bytes()
        replay = json.loads(raw)
        if (
            replay.get("rulesVersion") != "fow-v1"
            or replay.get("reason") not in REASONS
            or replay["result"] not in ("1-0", "0-1", "1/2-1/2")
        ):
            continue
        part = "train" if replay["createdAt"] < CUTOFF else "validation"
        if len(selected[part]) == COUNT[part]:
            continue
        frames = replay["frames"]
        end = min(200, len(frames) - 1)
        if end < 24:
            continue
        trajectory = hashlib.sha256(
            json.dumps(
                [replay["rulesVersion"], [f.get("move") for f in frames]],
                separators=(",", ":"),
            ).encode()
        ).hexdigest()
        if trajectory in seen:
            continue
        seen.add(trajectory)
        positions = [
            rng.choice(
                range(
                    5 + (end - 5) * i // POSITIONS, 5 + (end - 5) * (i + 1) // POSITIONS
                )
            )
            for i in range(POSITIONS)
        ]
        selected[part].append(
            dict(
                file=path.name,
                sha256=hashlib.sha256(raw).hexdigest(),
                trajectory=trajectory,
                date=replay["createdAt"],
                positions=positions,
            )
        )
        if all(len(selected[p]) == n for p, n in COUNT.items()):
            break
    assert all(len(selected[p]) == n for p, n in COUNT.items())
    return selected


def label(index, source, engine):
    path = ROOT / "game_data" / source["file"]
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == source["sha256"]
    replay = json.loads(raw)
    frames, result = replay["frames"], replay["result"]
    board = FowBoard()
    rows = []
    targets = set(source["positions"])
    for ply in range(max(targets) + 1):
        if ply in targets:
            frame = frames[ply]
            assert frame["white"] == observation(board, True) and frame[
                "black"
            ] == observation(board, False)
            orthodox = chess.Board(board.fen(en_passant="fen"))
            cp = np.nan
            if orthodox.is_valid():
                score = engine.analyse(
                    orthodox, chess.engine.Limit(depth=1), game=index
                )["score"]
                cp = score.pov(board.turn).score(mate_score=10_000)
            win = "1-0" if board.turn else "0-1"
            target = 1 if result == "1/2-1/2" else 2 if result == win else 0
            rows.append((*board_features(board), target, cp, index, ply))
        board.push(board.parse_uci(frames[ply + 1]["move"]))
    assert len(rows) == POSITIONS
    return rows


def block(out, part, number, records):
    path = out / f"{part}-{number:02d}.npz"
    if path.exists():
        return path
    with chess.engine.SimpleEngine.popen_uci(str(STOCKFISH)) as engine:
        assert engine.id["name"] == "Stockfish 14"
        engine.configure({"Threads": 1, "Hash": 16})
        rows = [r for index, record in records for r in label(index, record, engine)]
    pieces, visible, rights, ep, clock, targets, cp, game, ply = zip(*rows)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            pieces=np.asarray(pieces, dtype=np.uint8),
            visible=np.asarray(visible, dtype=np.uint8),
            rights=np.asarray(rights, dtype=np.uint8),
            ep=np.asarray(ep, dtype=np.uint8),
            clock=np.asarray(clock, dtype=np.uint8),
            target=np.asarray(targets, dtype=np.int64),
            cp=np.asarray(cp, dtype=np.float32),
            game=game,
            ply=ply,
        )
    temporary.replace(path)
    print(part, number, len(rows), flush=True)
    return path


def run():
    manifest_path = OUT / "manifest.json"
    settings = dict(
        counts=COUNT,
        cutoff=CUTOFF,
        seed=SEED,
        positions_per_game=POSITIONS,
        stockfish_sha256=digest(STOCKFISH),
        audit_source_sha256=digest(DATA / "manifest.json"),
        dependencies={
            name: digest(ROOT / name)
            for name in ("experiments/collect/fow_board_value.py", "referee.py")
        },
    )
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        assert manifest["settings"] == settings
    else:
        manifest = dict(settings=settings, games=select_games())
        save(manifest_path, manifest)
    jobs = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for part, games in manifest["games"].items():
            indexed = list(enumerate(games))
            for i in range(0, len(indexed), 128):
                jobs.append(
                    (
                        part,
                        pool.submit(block, OUT, part, i // 128, indexed[i : i + 128]),
                    )
                )
        completed = [(part, job.result()) for part, job in jobs]
    counts, missing = Counter(), Counter()
    for part, path in completed:
        with np.load(path) as data:
            counts[part] += len(data["cp"])
            missing[part] += int((~np.isfinite(data["cp"])).sum())
    assert counts == {p: n * POSITIONS for p, n in COUNT.items()}
    save(
        OUT / "collection.json",
        dict(
            positions=dict(counts),
            unavailable_cp=dict(missing),
            files={path.name: digest(path) for _, path in completed},
            manifest_sha256=digest(manifest_path),
        ),
    )


if __name__ == "__main__":
    with training_lock(OUT):
        run()
