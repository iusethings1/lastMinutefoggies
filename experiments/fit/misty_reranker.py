"""Fit paired score corrections and evaluate independent-seed move choices."""

import argparse
from collections import Counter, defaultdict
import copy
import json
from pathlib import Path
import random
import sys

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.learning import update_parameters
from experiments.learning import atomic_checkpoint as write_checkpoint
from rl.storage import training_lock
from experiments.common import digest, save_compact as save
from bots.misty.features import FEATURES, Reranker


def prepared(row):
    return dict(
        row=row,
        features=torch.tensor(row["features"], dtype=torch.float32),
        context=torch.tensor(row["context"], dtype=torch.float32),
        scores=torch.tensor(row["scores"], dtype=torch.float32),
    )


def scores_for(model, item):
    return model(item["features"], item["context"])


def pair_loss(model, item):
    predicted = scores_for(model, item)
    target = item["scores"].mean(1)
    left, right = torch.triu_indices(len(predicted), len(predicted), offset=1)
    regression = F.smooth_l1_loss(
        predicted[left] - predicted[right], target[left] - target[right], beta=0.25
    )
    prior = -0.5 * torch.relu(-item["features"][:, 2]) - 0.02 * (
        1.0 - item["features"][:, 7]
    )
    return regression + 0.01 * (predicted - prior).square().mean()


def selected(values):
    # Preserve native choice for ties, including unresolved continuation outcomes.
    return (
        0
        if values[0] == max(values)
        else max(range(len(values)), key=values.__getitem__)
    )


@torch.inference_mode()
def validation_gain(model, rows):
    model.eval()
    differences = []
    for item in rows:
        half = item["scores"].shape[1] // 2
        choice = int(scores_for(model, item).argmax())
        means = item["scores"][:, :half].mean(1)
        differences.append(float(means[choice] - means[0]))
    return sum(differences) / len(differences)


def fit(args, arm, seed, groups):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = Reranker(len(groups["train"][0]["context"]), arm == "history")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    best, state, trace, steps = None, None, [], 0
    for epoch in range(args.epochs + 1):
        score = validation_gain(model, groups["validation"])
        trace.append(
            dict(epoch=epoch, validation_selection_gain=score, optimizer_steps=steps)
        )
        if best is None or score > best["validation_selection_gain"]:
            best, state = trace[-1], copy.deepcopy(model.state_dict())
        if epoch == args.epochs:
            break
        model.train()
        order = list(groups["train"])
        rng.shuffle(order)
        for start in range(0, len(order), 16):
            batch = order[start : start + 16]
            objective = torch.stack([pair_loss(model, item) for item in batch]).mean()
            if not torch.isfinite(objective):
                raise ValueError("Nonfinite training objective")
            update_parameters(
                objective, optimizer, model.parameters(), 1.0, set_to_none=True
            )
            steps += 1
    model.load_state_dict(state)
    model.eval()
    checkpoint = dict(
        state_dict=state,
        arm=arm,
        seed=seed,
        selected=best,
        context_size=len(groups["train"][0]["context"]),
        feature_names=list(FEATURES),
        index_sha256=digest(args.input / "index.json"),
    )
    path = args.output / f"{arm}-{seed}.pt"
    write_checkpoint(path, checkpoint, suffix=".tmp")
    print(arm, seed, best, flush=True)
    return model, dict(
        arm=arm,
        seed=seed,
        selected=best,
        file=path.name,
        sha256=digest(path),
        trace=trace,
    )


def interval(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["source_seed"]].append(row["gain"])
    clusters = list(groups.values())
    rng = random.Random(19182)
    samples = []
    for _ in range(2000):
        values = [
            value
            for cluster in rng.choices(clusters, k=len(clusters))
            for value in cluster
        ]
        samples.append(sum(values) / len(values))
    samples.sort()
    return dict(
        gain=sum(row["gain"] for row in rows) / len(rows),
        interval=[samples[49], samples[1949]],
        roots=len(rows),
        source_pairs=len(clusters),
        changed=sum(row["changed"] for row in rows),
    )


@torch.inference_mode()
def evaluate(models, groups):
    output, decisions = {}, []
    for partition in ("validation", "test"):
        samples = defaultdict(list)
        for item in groups[partition]:
            row, scores = item["row"], item["scores"]
            half = scores.shape[1] // 2
            selection, confirmation = scores[:, :half].mean(1), scores[:, half:].mean(1)
            choices = dict(
                native=0,
                native_value=int(item["features"][:, 0].argmax()),
                independent_seed_alternative=selected(selection.tolist()),
            )
            for arm, ensemble in models.items():
                prediction = torch.stack(
                    [scores_for(model, item) for model in ensemble]
                ).mean(0)
                choices[arm] = int(prediction.argmax())
            for arm, choice in choices.items():
                record = dict(
                    partition=partition,
                    arm=arm,
                    source=row["root"]["source"],
                    source_seed=row["root"]["source_seed"],
                    ply=row["root"]["ply"],
                    choice=row["candidates"][choice],
                    native=row["native"],
                    gain=float(confirmation[choice] - confirmation[0]),
                    changed=choice != 0,
                    native_confirmation_score=float(confirmation[0]),
                    chosen_confirmation_score=float(confirmation[choice]),
                )
                samples[arm].append(record)
                decisions.append(record)
        output[partition] = {arm: interval(records) for arm, records in samples.items()}
    return output, decisions


def run(args):
    document = json.loads((args.input / "index.json").read_text())
    if document["feature_names"] != list(FEATURES):
        raise ValueError("Feature schema changed")
    if document["campaign"]["repeats"] < 4:
        raise ValueError(
            "At least two independent seeds per half are required for fitting"
        )
    groups = {name: [] for name in ("train", "validation", "test")}
    seen, pair_splits = set(), {}
    for row in document["rows"]:
        key = row["root"]["source"], row["root"]["ply"]
        part, seed = row["root"]["partition"], row["root"]["source_seed"]
        if key in seen or row["candidates"][0] != row["native"]:
            raise ValueError("Duplicate root or misplaced baseline")
        seen.add(key)
        if seed in pair_splits and pair_splits[seed] != part:
            raise ValueError("A source color pair crosses partitions")
        pair_splits[seed] = part
        item = prepared(row)
        if not all(
            torch.isfinite(item[name]).all()
            for name in ("features", "context", "scores")
        ):
            raise ValueError("Nonfinite input")
        if item["scores"].shape != (
            len(row["candidates"]),
            document["campaign"]["repeats"],
        ):
            raise ValueError("Unexpected continuation count")
        groups[part].append(item)
    if any(not rows for rows in groups.values()):
        raise ValueError(
            f"All partitions need successful roots: { {k: len(v) for k, v in groups.items()} }"
        )
    manifest = dict(
        index_sha256=digest(args.input / "index.json"),
        epochs=args.epochs,
        seeds=[1831, 1837],
        lr=0.001,
        weight_decay=0.001,
        batch=16,
        gradient_clip=1.0,
        loss="paired SmoothL1 beta=0.25 plus residual L2=0.01",
        split_counts={k: len(v) for k, v in groups.items()},
        code={
            name: digest(ROOT / name)
            for name in (
                "experiments/fit/misty_reranker.py",
                "bots/misty/features.py",
            )
        },
    )
    with training_lock(args.output):
        path = args.output / "manifest.json"
        if path.exists() and json.loads(path.read_text()) != manifest:
            raise ValueError("Fit identity changed. Use a new output directory.")
        save(path, manifest)
        if (args.output / "results.json").exists():
            result = json.loads((args.output / "results.json").read_text())
            if result["manifest_sha256"] != digest(path):
                raise ValueError("Saved results identity changed")
            for row in result["fits"]:
                if digest(args.output / row["file"]) != row["sha256"]:
                    raise ValueError("Saved checkpoint changed")
            print(json.dumps(result["confirmation"], indent=2))
            return
        models, fits = {}, []
        for arm in ("native_features", "history"):
            models[arm] = []
            for seed in manifest["seeds"]:
                model, record = fit(args, arm, seed, groups)
                models[arm].append(model)
                fits.append(record)
        confirmation, decisions = evaluate(models, groups)
        save(args.output / "decisions.json", decisions)
        save(
            args.output / "results.json",
            dict(
                manifest_sha256=digest(path),
                fits=fits,
                confirmation=confirmation,
                decisions_sha256=digest(args.output / "decisions.json"),
            ),
        )
        print(json.dumps(confirmation, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=ROOT / "out/experiments/misty-reranker-v1"
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.epochs < 1 or args.threads < 1:
        parser.error("Positive epochs and thread count are required")
    torch.set_num_threads(args.threads)
    args.output = args.output or args.input / "fit"
    run(args)
