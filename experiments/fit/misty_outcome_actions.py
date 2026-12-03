"""Fit a residual action value directly to paired terminal game outcomes."""

import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.learning import update_parameters
from rl.policy import load_policy
from rl.storage import training_lock
from starters.shared.boosted_features import boosted_planes
from analysis.replays import actor_inputs
from experiments.statistics import compare, score_delta, top_delta
from experiments.common import digest, save
from experiments.fit.misty_recurrent_actions import (
    ActionModel,
    OUT as ACTION,
    TEACHER,
    prepare,
)
from experiments.train.misty_action_student import ACTOR, ACTOR_HASH
from experiments.train.misty_world_ranker import CONFIG as ENCODER

SOURCE = TEACHER / "outcome-targets"
LOCKED = TEACHER / "action-continuations"
OUT = SOURCE / "fits"
SETTINGS = dict(
    epochs=20, batch=16, lr=3e-4, wd=1e-3, anchor=0.15, scale=0.18, noise_floor=0.04
)
ARMS = ("plain", "paired_uncertainty")


def load(folder):
    manifest = folder / "manifest.json"
    data = json.loads(manifest.read_text())
    report = json.loads(
        (folder / ("summary.json" if folder == SOURCE else "results.json")).read_text()
    )
    assert report["manifest_sha256"] == digest(manifest)
    file = folder / "scores.npz"
    assert digest(file) == report["scores_sha256"]
    with np.load(file, allow_pickle=False) as arrays:
        roots = data["roots"]
        assert arrays["indices"].tolist() == [root["index"] for root in roots]
        return roots, arrays["returns"], digest(file)


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(3 * ENCODER["width"], 96), nn.SiLU(), nn.Linear(96, 1)
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, features):
        return self.head(features).squeeze(2)


@torch.no_grad()
def frozen_features(model, actor, roots):
    features, values, priors = [], [], []
    for root in roots:
        source = ROOT / root["root"]["file"]
        assert digest(source) == root["root"]["sha256"]
        game = json.loads(source.read_text())["replay"]
        tokens, legal = actor_inputs(game, root["ply"], root["side"] == "white")
        by_uci = {move.uci(): move.from_square * 64 + move.to_square for move in legal}
        ids = [by_uci[uci] for uci in root["actions"]]
        if "tokens" in root:
            assert tokens == root["tokens"] and ids == root["move_ids"]
        zeros = [0.0] * 4
        observations, aux, moves, *_ = prepare(
            dict(tokens=tokens, moves=ids, value=zeros, risk=zeros)
        )
        context = model.encoder.observation(observations[None], aux[None])
        vector = torch.cat(
            (
                context[:, moves // 64],
                context[:, moves % 64],
                context.mean(1)[:, None].expand(-1, len(moves), -1),
            ),
            dim=2,
        )
        scores = model.actions(vector)[0, :, 0]
        full_ids = list(by_uci.values())
        full = actor(boosted_planes(torch.tensor([tokens], dtype=torch.uint8)))[0][
            0, full_ids
        ]
        p = 0.95 * (full.double() / 0.9).softmax(0) + 0.05 / len(full_ids)
        priors.append(p[[full_ids.index(i) for i in ids]].log().float())
        features.append(vector[0])
        values.append(scores)
    return tuple(torch.stack(rows).clone() for rows in (features, values, priors))


def pairs(returns):
    i, j = torch.triu_indices(4, 4, 1)
    paired = 2 * (returns[:, i] - returns[:, j]).flatten(2)
    difference = paired.mean(2)
    stderr = paired.std(2, unbiased=True) / paired.shape[2] ** 0.5
    weight = difference.square() / (
        difference.square() + stderr.square() + SETTINGS["noise_floor"] ** 2
    )
    return i, j, difference, weight


def metrics(scores, target):
    return compare(scores.detach().numpy(), target.numpy())


def fit(arm, seed, train, validation, returns, labels):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    correction = Correction()
    opt = torch.optim.AdamW(
        correction.parameters(), lr=SETTINGS["lr"], weight_decay=SETTINGS["wd"]
    )
    i, j, target, weights = pairs(returns)
    features, base, _ = train
    validation_features, validation_base, validation_prior = validation
    best, state, trace = None, None, []
    for epoch in range(SETTINGS["epochs"] + 1):
        correction.eval()
        with torch.inference_mode():
            score = (
                validation_prior
                + (validation_base + correction(validation_features))
                / SETTINGS["scale"]
            )
            row = dict(epoch=epoch, **metrics(score, labels))
        trace.append(row)
        if (
            best is None
            or row["top_choice_score_delta"] > best["top_choice_score_delta"]
        ):
            best = row
            state = {
                name: param.detach().clone()
                for name, param in correction.state_dict().items()
            }
        if epoch == SETTINGS["epochs"]:
            break
        correction.train()
        order = rng.permutation(len(features))
        for start in range(0, len(order), SETTINGS["batch"]):
            indices = torch.tensor(order[start : start + SETTINGS["batch"]])
            delta = correction(features[indices])
            estimate = base[indices] + delta
            error = F.smooth_l1_loss(
                estimate[:, i] - estimate[:, j],
                target[indices],
                beta=0.15,
                reduction="none",
            )
            if arm == "paired_uncertainty":
                weight = weights[indices]
                objective = (error * weight).sum() / weight.sum().clamp_min(1.0)
            else:
                objective = error.mean()
            update_parameters(objective, opt, set_to_none=True, max_norm=None)
            opt.step()
    correction.load_state_dict(state)
    file = OUT / f"{arm}-{seed}.pt"
    torch.save(dict(state_dict=state, arm=arm, settings=SETTINGS), file)
    return correction.eval(), dict(
        seed=seed,
        arm=arm,
        selected=best,
        trace=trace,
        file=file.name,
        sha256=digest(file),
    )


def run():
    torch.set_num_threads(2)
    roots, scores, labels_hash = load(SOURCE)
    locked, locked_scores, locked_hash = load(LOCKED)
    assert not (
        {row["root"]["file"] for row in roots} & {row["root"]["file"] for row in locked}
    )
    train_ids = [i for i, root in enumerate(roots) if root["partition"] == "train"]
    val_ids = [i for i, root in enumerate(roots) if root["partition"] == "validation"]
    assert not (
        {roots[i]["root"]["file"] for i in train_ids}
        & {roots[i]["root"]["file"] for i in val_ids}
    )
    base_fit = ACTION / "archive-results.json"
    fits = json.loads(base_fit.read_text())
    assert fits["manifest_sha256"] == digest(ACTION / "archive-manifest.json")
    assert digest(ACTOR) == ACTOR_HASH
    actor, _ = load_policy(ACTOR)
    actor.eval()
    starts = [row for row in fits["results"] if row["arm"] == "regression"]
    manifest = dict(
        settings=SETTINGS,
        roots=[len(train_ids), len(val_ids), len(locked)],
        label_sha256=labels_hash,
        locked_sha256=locked_hash,
        starts_sha256=digest(base_fit),
        runner_sha256=digest(Path(__file__)),
    )
    save(OUT / "manifest.json", manifest)
    all_results, predictions = [], {arm: [] for arm in ("prior", "archive", *ARMS)}
    for checkpoint in starts:
        file = ACTION / checkpoint["file"]
        assert digest(file) == checkpoint["sha256"]
        model = ActionModel().eval()
        model.load_state_dict(
            torch.load(file, weights_only=True, map_location="cpu")["state_dict"]
        )
        features = frozen_features(model, actor, roots)
        train = tuple(value[train_ids] for value in features)
        validation = tuple(value[val_ids] for value in features)
        heldout, base, prior = frozen_features(model, actor, locked)
        predictions["prior"].append(prior)
        predictions["archive"].append(prior + base / SETTINGS["scale"])
        for arm in ARMS:
            correction, record = fit(
                arm,
                checkpoint["seed"],
                train,
                validation,
                torch.tensor(scores[train_ids], dtype=torch.float32),
                torch.tensor(scores[val_ids].mean((2, 3)), dtype=torch.float32),
            )
            with torch.inference_mode():
                predictions[arm].append(
                    prior + (base + correction(heldout)) / SETTINGS["scale"]
                )
            all_results.append(record)
            print(arm, checkpoint["seed"], record["selected"], flush=True)
    expected = locked_scores.mean((2, 3))
    scores = {
        arm: torch.stack(items).mean(0).numpy() for arm, items in predictions.items()
    }
    reference = top_delta(scores["prior"], expected)
    summary = {
        arm: dict(
            **compare(values, expected),
            vs_prior=score_delta(top_delta(values, expected) - reference),
        )
        for arm, values in scores.items()
    }
    save(
        OUT / "results.json",
        dict(
            results=all_results,
            locked=summary,
            manifest_sha256=digest(OUT / "manifest.json"),
        ),
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    with training_lock(OUT):
        run()
