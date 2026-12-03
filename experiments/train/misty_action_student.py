"""Distill Misty's all-action rankings, with a matched sampled-risk auxiliary."""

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
from experiments.learning import atomic_checkpoint as write_checkpoint
from rl.policy import load_policy
from rl.storage import training_lock
from starters.shared.boosted_features import boosted_planes
from experiments.common import digest, save
from experiments.components.risk_model import ACTOR, ACTOR_HASH, RiskHead

OUT = ROOT / "out/experiments/misty-action-teacher-20261112"
CONFIG = dict(
    seed=2443329,
    batch=32,
    epochs=8,
    lr=3e-4,
    weight_decay=1e-3,
    value_temperature=0.18,
    risk_weight=0.75,
    prior_uniform=0.05,
)
MODES = ("policy", "policy-risk")


class Student(RiskHead):
    def __init__(self, feature_dim):
        super().__init__(feature_dim, True)
        self.out[-1] = nn.Linear(self.out[-1].in_features, 2)
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)


def root_target(runs):
    successful = [r for r in runs if r["status"] == "ok"]
    if not successful:
        return None
    first = successful[0]
    assert all(
        r["tokens"] == first["tokens"]
        and r["actions"].keys() == first["actions"].keys()
        for r in successful
    )
    moves, target, risk, chosen = [], [], [], []
    n_worlds = sum(r["worlds"] for r in successful)
    for uci in first["actions"]:
        move = chess.Move.from_uci(uci)
        if move.promotion not in (None, chess.QUEEN):
            continue
        values = [r["actions"][uci]["value"] for r in successful]
        if any(v is None for v in values):
            continue
        moves.append(move.from_square * 64 + move.to_square)
        target.append(float(np.mean(values)))
        risk.append(
            sum(r["actions"][uci]["fatal"] for r in successful) / n_worlds
            if n_worlds
            else 0.0
        )
        chosen.append(sum(r["chosen"] == uci for r in successful))
    if len(moves) < 2:
        return None
    assert len(set(moves)) == len(moves) and n_worlds
    return dict(
        tokens=first["tokens"], moves=moves, value=target, risk=risk, chosen=chosen
    )


def load(directory, part):
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    collection = json.loads((directory / "collection.json").read_text())
    assert manifest["partition"] == part and collection["manifest_sha256"] == digest(
        manifest_path
    )
    assert len(manifest["roots"]) == len(collection["records"])
    rows, hashes = [], {}
    for source, filename in zip(manifest["roots"], collection["records"]):
        path = directory / filename
        entry = json.loads(path.read_text())
        assert entry["index"] == source["index"]
        example = root_target(entry["runs"])
        hashes[filename] = digest(path)
        if example is not None:
            rows.append(dict(example, trajectory=source["source"]["trajectory"]))
    return rows, dict(
        manifest_sha256=digest(manifest_path), record_hashes=hashes, roots=len(rows)
    )


@torch.inference_mode()
def features(actor, rows):
    tokens = torch.tensor([r["tokens"] for r in rows], dtype=torch.uint8)
    hidden, views, logits = [], [], []
    for batch in tokens.split(32):
        x = boosted_planes(batch)
        p, _, h = actor(x)
        hidden.append(h)
        views.append(torch.cat((x[:, :14], x[:, -19:]), 1))
        logits.append(p / 0.9)
    return torch.cat(hidden), torch.cat(views), torch.cat(logits)


def prepare(actor, rows):
    x, board, logits = features(actor, rows)
    width = max(len(r["moves"]) for r in rows)
    moves = torch.zeros((len(rows), width), dtype=torch.int64)
    valid = torch.zeros_like(moves, dtype=torch.bool)
    value, risk, chosen = (
        torch.zeros_like(moves, dtype=torch.float32) for _ in range(3)
    )
    for i, row in enumerate(rows):
        n = len(row["moves"])
        moves[i, :n] = torch.tensor(row["moves"])
        valid[i, :n] = True
        for values, name in ((value, "value"), (risk, "risk"), (chosen, "chosen")):
            values[i, :n] = torch.tensor(row[name])
    prior = (logits.gather(1, moves).masked_fill(~valid, -torch.inf)).softmax(1)
    uniform = valid.float() / valid.sum(1, keepdim=True)
    prior = (1 - CONFIG["prior_uniform"]) * prior + CONFIG["prior_uniform"] * uniform
    target = (
        value.masked_fill(~valid, -torch.inf) / CONFIG["value_temperature"]
    ).softmax(1)
    seen = chosen.sum(1, keepdim=True)
    target = torch.where(
        seen > 0, 0.8 * target + 0.2 * chosen / seen.clamp_min(1), target
    )
    return dict(
        x=x.clone(),
        board=board.clone(),
        moves=moves,
        valid=valid,
        risk=risk,
        value=value,
        prior=prior.clamp_min(1e-8).log(),
        target=target,
    )


def predict(model, data, ids):
    moves = data["moves"][ids]
    row, slot = data["valid"][ids].nonzero(as_tuple=True)
    prediction = model(data["x"][ids], data["board"][ids], row, moves[row, slot])
    assert prediction.shape == (len(row), 2)
    outputs = prediction.new_zeros((*moves.shape, 2))
    outputs[row, slot] = prediction
    return outputs


def loss_values(predictions, part, ids):
    valid = part["valid"][ids]
    logits = (part["prior"][ids] + predictions[..., 0]).masked_fill(~valid, -torch.inf)
    log_policy = F.log_softmax(logits, 1).masked_fill(~valid, 0.0)
    target = part["target"][ids]
    loss = -(target * log_policy).sum(1).mean()
    risk = F.binary_cross_entropy_with_logits(
        predictions[..., 1][valid], part["risk"][ids][valid]
    )
    return loss, risk, logits


@torch.no_grad()
def validate(model, part):
    model.eval()
    ids = torch.arange(len(part["moves"]))
    prediction = torch.cat([predict(model, part, rows) for rows in ids.split(128)])
    ce, risk, logits = loss_values(prediction, part, ids)
    target = part["target"]
    goal = part["value"]
    regret = (
        goal.masked_fill(~part["valid"], -torch.inf).max(1).values
        - goal.gather(1, logits.argmax(1, keepdim=True)).flatten()
    )
    entropy = -(target * target.clamp_min(1e-8).log()).sum(1).mean()
    return dict(
        policy_kl=float(ce - entropy),
        risk_bce=float(risk),
        mean_teacher_regret=float(regret.mean()),
        top1_agreement=float((logits.argmax(1) == target.argmax(1)).float().mean()),
    )


def fit(name, train, dev, output, moments):
    torch.manual_seed(CONFIG["seed"])
    model = Student(train["x"].shape[1])
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"]
    )
    trace = [dict(epoch=0, **validate(model, dev))]
    path = output / f"{name}.pt"
    best = trace[0]
    checkpoint = lambda epoch: dict(
        state_dict=model.state_dict(),
        mean=moments[0],
        std=moments[1],
        actor_sha256=ACTOR_HASH,
        epoch=epoch,
        config=CONFIG,
    )
    torch.save(checkpoint(0), path)
    for epoch in range(1, CONFIG["epochs"] + 1):
        model.train()
        for ids in torch.randperm(len(train["moves"])).split(CONFIG["batch"]):
            prediction = predict(model, train, ids)
            ce, risk, _ = loss_values(prediction, train, ids)
            objective = (
                ce + CONFIG["risk_weight"] * risk if name == "policy-risk" else ce
            )
            update_parameters(
                objective, optimizer, model.parameters(), 1.0, set_to_none=True
            )
        row = dict(epoch=epoch, **validate(model, dev))
        trace.append(row)
        if row["policy_kl"] < best["policy_kl"]:
            best = row
            write_checkpoint(path, checkpoint(epoch), suffix=".tmp")
        print(name, row, flush=True)
    return dict(file=path.name, sha256=digest(path), best=best, trace=trace)


def run(args):
    torch.set_num_threads(2)
    assert digest(ACTOR) == ACTOR_HASH
    actor, _ = load_policy(ACTOR)
    actor.requires_grad_(False)
    training, train_id = load(args.train, "train")
    validation, val_id = load(args.validation, "validation")
    assert not {r["trajectory"] for r in training} & {
        r["trajectory"] for r in validation
    }
    train, dev = prepare(actor, training), prepare(actor, validation)
    mean, std = train["x"].mean(0), train["x"].std(0).clamp_min(0.05)
    for part in (train, dev):
        part["x"] = ((part["x"] - mean) / std).clamp(-10, 10)
    models = {mode: fit(mode, train, dev, args.output, (mean, std)) for mode in MODES}
    save(
        args.output / "fit.json",
        dict(
            models=models,
            train=train_id,
            validation=val_id,
            actor_sha256=ACTOR_HASH,
            settings=CONFIG,
            runner_sha256=digest(Path(__file__)),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=OUT / "train")
    parser.add_argument("--validation", type=Path, default=OUT / "validation")
    parser.add_argument("--output", type=Path, default=OUT / "student")
    args = parser.parse_args()
    with training_lock(args.output):
        run(args)
