"""Train an observation-history action model on replicated Misty search values."""

import argparse
import json
from pathlib import Path
import sys

import chess
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.learning import update_parameters
from rl.storage import training_lock
from experiments.common import digest, save
from experiments.train.misty_action_student import OUT as TEACHER, load, root_target
from experiments.train.misty_world_ranker import (
    CONFIG as ENCODER,
    OUT as WORLD,
    WorldRanker,
    orient_tokens,
)

OUT = TEACHER / "recurrent-actions"
STRONG = TEACHER / "strong-teacher"
SETTINGS = dict(
    archive_epochs=12,
    strong_epochs=8,
    batch=16,
    lr=2e-4,
    strong_lr=8e-5,
    wd=1e-3,
    gap=0.08,
    rank_scale=0.12,
    rank_weight=0.25,
    risk_weight=0.25,
)
ARMS = ("regression", "rank")


class ActionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = WorldRanker(joint=False)
        width = ENCODER["width"]
        self.actions = nn.Sequential(
            nn.Linear(3 * width, 128), nn.SiLU(), nn.Linear(128, 2)
        )
        nn.init.zeros_(self.actions[-1].weight)
        with torch.no_grad():
            self.actions[-1].bias[:] = torch.tensor([0.0, -3.18])

    def forward(self, records, aux, moves):
        context = self.encoder.observation(records, aux)
        i = torch.arange(len(context), device=context.device)[:, None]
        start, end = moves // 64, moves % 64
        root = context.mean(1)[:, None].expand(-1, moves.shape[1], -1)
        return self.actions(torch.cat((context[i, start], context[i, end], root), 2))


def prepare(row):
    side = bool(row["tokens"][2 + 69])
    records, aux = orient_tokens(row["tokens"], side)
    moves = np.array(row["moves"])
    if not side:
        moves = ((moves // 64) ^ 56) * 64 + ((moves % 64) ^ 56)
    target = np.asarray(row["value"], dtype=np.float32)
    return tuple(
        torch.from_numpy(item)
        for item in (
            records,
            aux,
            moves,
            target,
            np.asarray(row["risk"], dtype=np.float32),
            np.asarray(row.get("actual", row["risk"]), dtype=np.float32),
        )
    )


def batch(rows):
    size = max(len(row[2]) for row in rows)
    shape = len(rows), size
    valid = torch.zeros(shape, dtype=torch.bool)
    moves = torch.zeros(shape, dtype=torch.long)
    value, risk, actual = [torch.zeros(shape) for _ in range(3)]
    for i, (_, _, m, q, p, a) in enumerate(rows):
        n = len(m)
        valid[i, :n] = True
        moves[i, :n], value[i, :n], risk[i, :n], actual[i, :n] = m, q, p, a
    return (
        torch.stack([r[0] for r in rows]),
        torch.stack([r[1] for r in rows]),
        moves,
        value,
        risk,
        actual,
        valid,
    )


def terms(model, rows):
    records, aux, moves, target, risk, actual, valid = batch(rows)
    value, logit = model(records, aux, moves).unbind(2)

    def center(array):
        return array - ((array * valid).sum(1) / valid.sum(1))[:, None]

    regression = F.smooth_l1_loss(center(value)[valid], center(target)[valid], beta=0.1)
    gaps = target[:, :, None] - target[:, None, :]
    pairs = (gaps >= SETTINGS["gap"]) & valid[:, :, None] & valid[:, None, :]
    scaled = (value[:, :, None] - value[:, None, :]) / SETTINGS["rank_scale"]
    weights = gaps.masked_fill(~pairs, 0.0)
    rank = (F.softplus(-scaled) * weights).sum() / weights.sum().clamp_min(0.08)
    danger = F.binary_cross_entropy_with_logits(
        logit[valid], (0.75 * risk + 0.25 * actual)[valid]
    )
    return regression, rank, danger, value, target, valid, pairs, scaled


@torch.inference_mode()
def evaluate(model, validation):
    model.eval()
    regrets, fatal, ranks = [], [], []
    wins = comparisons = 0
    for start in range(0, len(validation), SETTINGS["batch"]):
        rows = validation[start : start + SETTINGS["batch"]]
        _, rank, _, value, target, valid, pairs, scaled = terms(model, rows)
        chosen = value.masked_fill(~valid, -torch.inf).argmax(1)
        for index, action in enumerate(chosen.tolist()):
            n = int(valid[index].sum())
            regrets.append(float(target[index, :n].max() - target[index, action]))
            fatal.append(float(rows[index][5][action]))
        wins += int((pairs & (scaled > 0)).sum())
        comparisons += int(pairs.sum())
        ranks.append(float(rank))
    return dict(
        regret=float(np.mean(regrets)),
        pair_accuracy=wins / comparisons,
        pair_count=comparisons,
        chosen_risk=float(np.mean(fatal)),
        rank_loss=float(np.mean(ranks)),
    )


def fit(arm, base, train, validation, step):
    seed = base["seed"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = ActionModel()
    base_file = (WORLD if step == "archive" else OUT) / base["file"]
    assert digest(base_file) == base["sha256"]
    checkpoint = torch.load(base_file, weights_only=True, map_location="cpu")
    if step == "archive":
        model.encoder.load_state_dict(checkpoint["state_dict"])
    else:
        model.load_state_dict(checkpoint["state_dict"])
    lr = SETTINGS["lr"] if step == "archive" else SETTINGS["strong_lr"]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=SETTINGS["wd"])
    epochs = SETTINGS[f"{step}_epochs"]
    best, saved, trace = None, None, []
    for epoch in range(epochs + 1):
        row = dict(epoch=epoch, **evaluate(model, validation))
        trace.append(row)
        if best is None or row["regret"] < best["regret"]:
            best = row
            saved = {
                key: value.detach().clone() for key, value in model.state_dict().items()
            }
        if epoch % 4 == 0 or epoch == epochs:
            print(step, arm, seed, row, flush=True)
        if epoch == epochs:
            break
        model.train()
        order = rng.permutation(len(train))
        for start in range(0, len(order), SETTINGS["batch"]):
            rows = [train[i] for i in order[start : start + SETTINGS["batch"]]]
            regression, rank, danger, *_ = terms(model, rows)
            objective = regression + SETTINGS["risk_weight"] * danger
            if arm == "rank":
                objective = objective + SETTINGS["rank_weight"] * rank
            update_parameters(objective, opt, model.parameters(), 1.0, set_to_none=True)
    path = OUT / f"{step}-{arm}-{seed}.pt"
    torch.save(
        dict(state_dict=saved, arm=arm, seed=seed, step=step, settings=SETTINGS), path
    )
    return dict(
        arm=arm,
        seed=seed,
        file=path.name,
        sha256=digest(path),
        selected=best,
        trace=trace,
    )


def load_strong():
    source = STRONG / "collection.json"
    document = json.loads(source.read_text())
    assert document["manifest_sha256"] == digest(STRONG / "manifest.json")
    manifest = json.loads((STRONG / "manifest.json").read_text())
    groups = {"train": [], "validation": []}
    games = {"train": set(), "validation": set()}
    for name, expected in document["records"].items():
        file = STRONG / name
        assert digest(file) == expected
        row = json.loads(file.read_text())
        root = row["root"]
        assert manifest["roots"][root["index"]] == root
        runs = row["answers"][str(manifest["deep"])]
        if not all(run["status"] == "ok" for run in runs):
            continue
        example = root_target(runs)
        if example is None:
            continue
        side = bool(example["tokens"][2 + 69])
        labels = {}
        for uci, value in row["true_danger"].items():
            move = chess.Move.from_uci(uci)
            if move.promotion in (None, chess.QUEEN):
                labels[move.from_square * 64 + move.to_square] = float(value)
        assert side == (root["ply"] % 2 == 0)
        example["actual"] = [labels[key] for key in example["moves"]]
        part = root["partition"]
        groups[part].append(example)
        games[part].add(root["file"])
    assert not (games["train"] & games["validation"])
    return groups["train"], groups["validation"], dict(collection_sha256=digest(source))


def run(step):
    torch.set_num_threads(2)
    if step == "archive":
        train, train_id = load(TEACHER / "train", "train")
        validation, val_id = load(TEACHER / "validation", "validation")
        assert len({r["trajectory"] for r in train + validation}) == len(train) + len(
            validation
        )
        identity = dict(train=train_id, validation=val_id)
        source = WORLD / "results.json"
        starts = {
            arm: [
                r
                for r in json.loads(source.read_text())["results"]
                if r["mode"] == "marginal"
            ]
            for arm in ARMS
        }
    else:
        train, validation, identity = load_strong()
        source = OUT / "archive-results.json"
        starts = {
            arm: [
                r for r in json.loads(source.read_text())["results"] if r["arm"] == arm
            ]
            for arm in ARMS
        }
    manifest = dict(
        step=step,
        settings=SETTINGS,
        roots=[len(train), len(validation)],
        source=identity,
        starts_sha256=digest(source),
        runner_sha256=digest(Path(__file__)),
    )
    save(OUT / f"{step}-manifest.json", manifest)
    train, validation = list(map(prepare, train)), list(map(prepare, validation))
    results = [
        fit(arm, base, train, validation, step) for arm in ARMS for base in starts[arm]
    ]
    save(
        OUT / f"{step}-results.json",
        dict(results=results, manifest_sha256=digest(OUT / f"{step}-manifest.json")),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("archive", "strong"))
    args = parser.parse_args()
    with training_lock(OUT):
        run(args.step)
