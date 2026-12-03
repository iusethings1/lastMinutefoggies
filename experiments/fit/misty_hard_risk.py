"""Test targeted danger ranking while calibrating on ordinary positions."""

import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.learning import update_parameters
from rl.policy import load_policy
from rl.storage import training_lock
from experiments.audit.misty_action_student import MATCHES, terminal_roots
from experiments.common import digest, save
from experiments.fit.misty_tactical_risk import (
    BATCH,
    EPOCHS,
    Head,
    LR,
    PAIR_WEIGHT,
    SEEDS,
    attach,
    audit,
    metrics,
    probabilities,
    ranking_loss,
    true_roots,
)
from experiments.train.misty_action_student import (
    ACTOR,
    ACTOR_HASH,
    OUT as TEACHER,
    load,
    prepare,
)

HARD = TEACHER / "tactical-roots"
OUT = TEACHER / "hard-risk"


def load_hard(part):
    directory = HARD / part
    source = directory / "manifest.json"
    manifest = json.loads(source.read_text())
    path = directory / "collection.json"
    collection = json.loads(path.read_text())
    assert (
        manifest["settings"]["partition"] == part
        and digest(source) == collection["manifest_sha256"]
    )
    rows = []
    for root in manifest["roots"]:
        filename = f"{root['index']:05}.json"
        file = directory / filename
        assert digest(file) == collection["records"][filename]
        record = json.loads(file.read_text())
        assert record["index"] == root["index"]
        if record["status"] == "ok":
            n = len(record["moves"])
            rows.append(
                dict(
                    tokens=record["tokens"],
                    moves=record["moves"],
                    risk=record["risk"],
                    value=[0.0] * n,
                    chosen=[0.0] * n,
                    trajectory=root["source"]["trajectory"],
                )
            )
    return rows, dict(
        manifest_sha256=digest(source), collection_sha256=digest(path), roots=len(rows)
    )


@torch.inference_mode()
def validate(model, dev, hard):
    regular = probabilities(model, dev)
    difficult = probabilities(model, hard)
    ranking = float(
        ranking_loss(
            difficult.clamp(1e-7, 1 - 1e-7).logit(), hard["risk"], hard["valid"]
        )
    )
    result = metrics(regular[dev["valid"]], dev["risk"][dev["valid"]])
    return dict(
        result,
        hard_ranking_loss=ranking,
        selection_score=result["bce"] + PAIR_WEIGHT * ranking,
    )


def fit(train, dev, hard_train, hard_dev, prevalence, use_hard, seed):
    torch.manual_seed(seed)
    model = Head(train["x"].shape[1], prevalence, True)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-3)
    hard_rng = torch.Generator().manual_seed(seed + 101)
    trace, selected, state = [], None, None
    for epoch in range(EPOCHS + 1):
        model.eval()
        val = dict(epoch=epoch, **validate(model, dev, hard_dev))
        trace.append(val)
        if selected is None or val["selection_score"] < selected["selection_score"]:
            selected = val
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch == EPOCHS:
            break
        model.train()
        order = torch.randperm(len(train["moves"]))
        hard_order = torch.randperm(len(hard_train["moves"]), generator=hard_rng)
        for step, ids in enumerate(order.split(BATCH)):
            logits = model(train, ids)
            target, valid = train["risk"][ids], train["valid"][ids]
            loss = F.binary_cross_entropy_with_logits(logits[valid], target[valid])
            ranking = ranking_loss(logits, target, valid)
            if use_hard:
                locations = (step * BATCH + torch.arange(BATCH)) % len(hard_order)
                idx = hard_order[locations]
                extra = ranking_loss(
                    model(hard_train, idx),
                    hard_train["risk"][idx],
                    hard_train["valid"][idx],
                )
                ranking = 0.5 * (ranking + extra)
            update_parameters(
                loss + PAIR_WEIGHT * ranking,
                opt,
                model.parameters(),
                1.0,
                set_to_none=True,
            )
    model.load_state_dict(state)
    return model.eval(), selected, trace


def run():
    torch.set_num_threads(1)
    assert digest(ACTOR) == ACTOR_HASH
    actor, _ = load_policy(ACTOR)
    actor.requires_grad_(False)
    train, train_id = load(TEACHER / "train", "train")
    dev, dev_id = load(TEACHER / "validation", "validation")
    hard_train, hard_train_id = load_hard("train")
    hard_dev, hard_dev_id = load_hard("validation")
    partitions = (train, dev, hard_train, hard_dev)
    assert len({r["trajectory"] for rows in partitions for r in rows}) == sum(
        map(len, partitions)
    )
    locked = true_roots()
    terminal, _ = terminal_roots(MATCHES / "terminal-audit.json")
    datasets = [prepare(actor, rows) for rows in (*partitions, locked, terminal)]
    train_data, dev_data, hard_data, hard_validation, locked_data, terminal_data = (
        datasets
    )
    mean, std = train_data["x"].mean(0), train_data["x"].std(0).clamp_min(0.05)
    for data, rows in zip(datasets, (*partitions, locked, terminal)):
        attach(data, rows, mean, std)
    prevalence = float(train_data["risk"][train_data["valid"]].mean())
    result = {}
    for name in ("ordinary", "hard-rank"):
        records, locked_preds, terminal_preds, dev_preds = [], [], [], []
        for seed in SEEDS:
            model, selected, trace = fit(
                train_data,
                dev_data,
                hard_data,
                hard_validation,
                prevalence,
                name == "hard-rank",
                seed,
            )
            path = OUT / f"{name}-{seed}.pt"
            torch.save(
                dict(
                    state_dict=model.state_dict(),
                    geometry=True,
                    mean=mean,
                    std=std,
                    actor_sha256=ACTOR_HASH,
                    prevalence=prevalence,
                    epoch=selected["epoch"],
                ),
                path,
            )
            records.append(
                dict(
                    file=path.name,
                    sha256=digest(path),
                    seed=seed,
                    selected=selected,
                    trace=trace,
                )
            )
            print(name, seed, selected, flush=True)
            locked_preds.append(probabilities(model, locked_data))
            terminal_preds.append(probabilities(model, terminal_data))
            dev_preds.append(probabilities(model, dev_data))
        p = torch.stack(dev_preds).mean(0)[dev_data["valid"]]
        result[name] = dict(
            runs=records,
            validation=metrics(p, dev_data["risk"][dev_data["valid"]]),
            locked=audit(torch.stack(locked_preds).mean(0), locked_data, locked),
            terminal=audit(
                torch.stack(terminal_preds).mean(0), terminal_data, terminal
            ),
        )
    save(
        OUT / "results.json",
        dict(
            results=result,
            actor_sha256=ACTOR_HASH,
            train=train_id,
            validation=dev_id,
            hard_train=hard_train_id,
            hard_validation=hard_dev_id,
            dependencies={
                name: digest(ROOT / name)
                for name in (
                    "experiments/fit/misty_hard_risk.py",
                    "experiments/fit/misty_tactical_risk.py",
                    "experiments/train/misty_action_student.py",
                )
            },
            locked_sha256=digest(TEACHER / "risk-audit.json"),
            terminal_sha256=digest(MATCHES / "terminal-audit.json"),
        ),
    )


if __name__ == "__main__":
    with training_lock(OUT):
        run()
