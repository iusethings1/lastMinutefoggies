"""Fine-tune world probabilities using actual action danger as an auxiliary target."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import chess
import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.learning import update_parameters
from referee import FowBoard, fow_moves
from rl.storage import training_lock
from starters.shared.moves import ObservationTracker, candidates
from experiments.components.risk_labels import average_precision, truth_labels
from experiments.components.world_weights import FLOOR, OUT as HOLDOUT, weights
from experiments.common import digest, save
from experiments.train.misty_world_ranker import (
    CONFIG,
    OUT as FIT,
    SOURCE,
    WorldRanker,
    encode_board,
    orient_tokens,
)

OUT = SOURCE / "tactical-weights"
SETTINGS = dict(
    epochs=8, lr=1e-4, weight_decay=1e-3, batch=8, auxiliary=1.0, uniform_floor=FLOOR
)


def load_root(task):
    path, expected, root = task
    assert digest(path) == expected
    row = json.loads(path.read_text())
    if row["status"] != "ok":
        return None
    side = row["side"] == "white"
    raw = root["source"]
    source = ROOT / "game_data" / raw["file"]
    assert digest(source) == raw["sha256"]
    replay = json.loads(source.read_text())
    tracker = ObservationTracker(side)
    frames = replay["frames"]
    for ply, frame in enumerate(frames[: row["ply"] + 1]):
        tracker.observe(frame[row["side"]])
        if ply < row["ply"] and (ply % 2 == 0) == side:
            tracker.record_move(chess.Move.from_uci(frames[ply + 1]["move"]))
    assert tracker.current == row["observed"]
    _, moves = candidates(
        tracker.current, side, tracker.rights, tracker.previous, apply_king_safety=False
    )
    true = FowBoard(row["truth"])
    move_set = set(moves)
    assert move_set == set(fow_moves(true))
    actual = truth_labels(true, Counter(), moves).astype(bool)
    truth = encode_board(row["truth"], side)
    records, aux = orient_tokens(row["tokens"], side)
    fens = list(row["negatives"])
    if row["sampled_true"]:
        fens.append(row["truth"])
    pool = {}
    for fen in fens:
        encoded = encode_board(fen, side)
        if encoded not in pool:
            board = FowBoard(fen)
            assert move_set == set(fow_moves(board))
            pool[encoded] = truth_labels(board, Counter(), moves).astype(bool)
    if not pool:
        return None
    contrast = np.asarray(
        [truth, *(board for board in pool if board != truth)], dtype=np.int64
    )
    if len(contrast) < 2:
        return None
    return dict(
        records=records,
        aux=aux,
        contrast=contrast,
        boards=np.asarray(list(pool), dtype=np.int64),
        risk=np.stack(list(pool.values())),
        actual=actual,
        trajectory=raw["trajectory"],
    )


def prepare(family, part):
    directory = SOURCE / part if family == "ordinary" else SOURCE / "tactical" / part
    source = directory / "collection.json"
    manifest = directory / "manifest.json"
    entries = json.loads(source.read_text())
    assert entries["manifest_sha256"] == digest(manifest)
    roots = json.loads(manifest.read_text())["roots"]
    tasks = [
        (
            directory / f"{root['index']:05}.json",
            entries["records"][f"{root['index']:05}.json"],
            root,
        )
        for root in roots
    ]
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = [
            row for row in pool.map(load_root, tasks, chunksize=4) if row is not None
        ]
    file = OUT / f"{family}-{part}.pt"
    torch.save(
        [
            {
                key: torch.from_numpy(value) if isinstance(value, np.ndarray) else value
                for key, value in row.items()
            }
            for row in rows
        ],
        file,
    )
    save(
        OUT / f"{family}-{part}.json",
        dict(
            roots=len(rows),
            source_sha256=digest(source),
            artifact_sha256=digest(file),
            runner_sha256=digest(Path(__file__)),
        ),
    )
    print(family, part, len(rows), flush=True)


def batch(rows):
    b = len(rows)
    boards = max(len(row["boards"]) for row in rows)
    width = max(len(row["contrast"]) for row in rows)
    actions = max(len(row["actual"]) for row in rows)
    proposed = torch.full((b, boards, 64), 13, dtype=torch.long)
    world_mask = torch.zeros((b, boards), dtype=torch.bool)
    contrast = torch.full((b, width, 64), 13, dtype=torch.long)
    contrast_mask = torch.zeros((b, width), dtype=torch.bool)
    risk = torch.zeros((b, boards, actions))
    actual = torch.zeros((b, actions), dtype=torch.bool)
    action_mask = torch.zeros((b, actions), dtype=torch.bool)
    for i, row in enumerate(rows):
        n, m, a = len(row["boards"]), len(row["contrast"]), len(row["actual"])
        proposed[i, :n] = row["boards"]
        world_mask[i, :n] = True
        contrast[i, :m] = row["contrast"]
        contrast_mask[i, :m] = True
        risk[i, :n, :a] = row["risk"]
        actual[i, :a] = row["actual"]
        action_mask[i, :a] = True
    return (
        torch.stack([row["records"] for row in rows]),
        torch.stack([row["aux"] for row in rows]),
        proposed,
        world_mask,
        contrast,
        contrast_mask,
        risk,
        actual,
        action_mask,
    )


def eval_batch(model, rows):
    (
        records,
        aux,
        proposed,
        world_mask,
        contrast,
        contrast_mask,
        fatal,
        actual,
        actions,
    ) = batch(rows)
    all_boards = torch.cat((contrast, proposed), dim=1)
    all_mask = torch.cat((contrast_mask, world_mask), dim=1)
    scores, logits, hidden = model(records, aux, all_boards, all_mask)
    ranking, sampled = scores.split((contrast.shape[1], proposed.shape[1]), dim=1)
    target = torch.zeros(len(rows), dtype=torch.long)
    nll = F.cross_entropy(ranking, target)
    piece = F.cross_entropy(logits[hidden], contrast[:, 0][hidden])
    sizes = world_mask.sum(1, keepdim=True)
    distribution = FLOOR * world_mask / sizes + (1 - FLOOR) * sampled.softmax(1)
    danger = (distribution[:, :, None] * fatal).sum(1)
    counts = fatal.sum(1)
    usable = actions & (counts > 0) & (counts < sizes)
    positive = usable & actual
    negative = usable & ~actual
    bce = F.binary_cross_entropy(
        danger.clamp(1e-6, 1 - 1e-6), actual.float(), reduction="none"
    )
    tactical = (
        bce[positive].sum() / positive.sum().clamp_min(1)
        + bce[negative].sum() / negative.sum().clamp_min(1)
    ) * 0.5
    return nll, piece, tactical, danger, actual, actions, positive


@torch.inference_mode()
def validate(model, partitions):
    model.eval()
    metrics = {}
    for name, rows in partitions.items():
        pred, labels, values = [], [], []
        used = 0
        for start in range(0, len(rows), SETTINGS["batch"]):
            subset = rows[start : start + SETTINGS["batch"]]
            nll, _, tactical, danger, target, valid, positive = eval_batch(
                model, subset
            )
            pred.extend(danger[valid].tolist())
            labels.extend(target[valid].tolist())
            values.append((len(subset), float(nll), float(tactical)))
            used += int(positive.sum())
        p, y = np.asarray(pred), np.asarray(labels)
        metrics[name] = dict(
            nll=sum(n * v for n, v, _ in values) / len(rows),
            tactical=sum(n * v for n, _, v in values) / len(rows),
            brier=float(np.mean(np.square(p - y))),
            ap=average_precision(y, p) if y.any() else None,
            supported_positives=used,
            positives=int(y.sum()),
        )
    return metrics


def fit(mode, base, train, validation):
    seed = base["seed"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    checkpoint = FIT / base["file"]
    assert digest(checkpoint) == base["sha256"]
    initial = torch.load(checkpoint, weights_only=True, map_location="cpu")
    model = WorldRanker(joint=False)
    model.load_state_dict(initial["state_dict"])
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=SETTINGS["lr"], weight_decay=SETTINGS["weight_decay"]
    )
    trace, best, best_state = [], None, None
    for epoch in range(SETTINGS["epochs"] + 1):
        metrics = validate(model, validation)
        selection = metrics["ordinary"]["nll"] + metrics["tactical"]["tactical"]
        row = dict(epoch=epoch, metrics=metrics, selection=selection)
        trace.append(row)
        if best is None or selection < best["selection"]:
            best, best_state = (
                row,
                {
                    key: value.detach().clone()
                    for key, value in model.state_dict().items()
                },
            )
        if epoch == SETTINGS["epochs"]:
            break
        model.train()
        order = rng.permutation(len(train))
        for start in range(0, len(order), SETTINGS["batch"]):
            subset = [train[i] for i in order[start : start + SETTINGS["batch"]]]
            nll, pieces, tactical, *_ = eval_batch(model, subset)
            loss = nll + CONFIG["piece_loss"] * pieces
            if mode == "tactical":
                loss = loss + SETTINGS["auxiliary"] * tactical
            update_parameters(
                loss, optimizer, model.parameters(), 1.0, set_to_none=True
            )
        if epoch % 2 == 0:
            print(mode, seed, row, flush=True)
    path = OUT / f"{mode}-{seed}.pt"
    torch.save(dict(state_dict=best_state, config=CONFIG, mode=mode), path)
    return dict(
        mode=mode,
        seed=seed,
        selected=best,
        trace=trace,
        file=path.name,
        sha256=digest(path),
    )


def load_data(family, part):
    file = OUT / f"{family}-{part}.pt"
    summary = json.loads((OUT / f"{family}-{part}.json").read_text())
    assert summary["artifact_sha256"] == digest(file)
    rows = torch.load(file, weights_only=True, map_location="cpu")
    assert len(rows) == summary["roots"]
    return rows, summary


def run():
    torch.set_num_threads(2)
    groups, identities = {}, {}
    for family in ("ordinary", "tactical"):
        for part in ("train", "validation"):
            groups[family, part], identities[f"{family}-{part}"] = load_data(
                family, part
            )
    seen = [row["trajectory"] for rows in groups.values() for row in rows]
    assert len(seen) == len(set(seen))
    train = groups["ordinary", "train"] + groups["tactical", "train"]
    validation = {
        family: groups[family, "validation"] for family in ("ordinary", "tactical")
    }
    source = FIT / "results.json"
    starts = [
        row
        for row in json.loads(source.read_text())["results"]
        if row["mode"] == "marginal"
    ]
    manifest = dict(
        partitions=identities,
        settings=SETTINGS,
        base_sha256=digest(source),
        runner_sha256=digest(Path(__file__)),
    )
    save(OUT / "fit-manifest.json", manifest)
    results = [
        fit(mode, base, train, validation)
        for mode in ("contrast", "tactical")
        for base in starts
    ]
    save(
        OUT / "results.json",
        dict(results=results, manifest_sha256=digest(OUT / "fit-manifest.json")),
    )


def audit():
    torch.set_num_threads(2)
    source = OUT / "results.json"
    result = json.loads(source.read_text())
    assert result["manifest_sha256"] == digest(OUT / "fit-manifest.json")
    arms = {"contrast": [], "tactical": []}
    for row in result["results"]:
        file = OUT / row["file"]
        assert digest(file) == row["sha256"]
        net = WorldRanker(joint=False).eval()
        net.load_state_dict(
            torch.load(file, weights_only=True, map_location="cpu")["state_dict"]
        )
        arms[row["mode"]].append(net)
    collection = json.loads((HOLDOUT / "collection.json").read_text())
    rows = []
    for name, expected in collection["records"].items():
        file = HOLDOUT / name
        assert digest(file) == expected
        row = json.loads(file.read_text())
        if row["status"] != "ok":
            continue
        _, distributions = weights(row, arms)
        actual = np.asarray(row["actual"], dtype=bool)
        samples = np.asarray([list(flags) for flags in row["fatalities"]], dtype=float)
        estimates = {
            mode: (dist[:, None] * samples).sum(0)
            for mode, dist in distributions.items()
        }
        rows.append((row, actual, estimates))
    summary = {}
    for partition in ("terminal", "ordinary"):
        group = [
            record for record in rows if record[0]["root"]["partition"] == partition
        ]
        y = np.concatenate([actual for _, actual, _ in group])
        summary[partition] = {}
        for mode in ("uniform", *arms):
            p = np.concatenate([estimates[mode] for _, _, estimates in group])
            rescues = sum(
                bool(
                    actual[row["played"]]
                    and (~actual).any()
                    and estimates[mode][~actual].min() < estimates[mode][row["played"]]
                )
                for row, actual, estimates in group
            )
            summary[partition][mode] = dict(
                brier=float(np.square(p - y).mean()),
                ap=average_precision(y, p) if y.any() else None,
                lower_risk_survivors=rescues,
            )
    save(
        OUT / "strong-audit.json",
        dict(
            summary=summary,
            fit_sha256=digest(source),
            runner_sha256=digest(Path(__file__)),
        ),
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("ordinary", "tactical", "fit", "audit"))
    parser.add_argument("--part", choices=("train", "validation"))
    args = parser.parse_args()
    with training_lock(OUT):
        if args.step in ("ordinary", "tactical"):
            for part in (args.part,) if args.part else ("train", "validation"):
                prepare(args.step, part)
        else:
            (run if args.step == "fit" else audit)()
