"""Audit frozen Misty students on held-out action outcomes and fatal mistakes."""

import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rl.policy import load_policy
from analysis.replays import actor_inputs
from experiments.artifacts import LEAF_RANK_REPEATS as REPEATS
from experiments.statistics import compare, score_delta, top_delta
from experiments.common import digest, save
from experiments.components.misty_config import OUT as MATCHES
from experiments.train.misty_action_student import (
    ACTOR,
    ACTOR_HASH,
    OUT,
    Student,
    predict,
    prepare,
)

FITTED = OUT / "student"


def terminal_roots(path):
    document = json.loads(path.read_text())
    rows, groups = [], []
    for group, data in document.items():
        for row in data["rows"]:
            file = MATCHES / group / row["file"]
            assert digest(file) == row["source_sha256"]
            game = json.loads(file.read_text())["replay"]
            tokens, moves = actor_inputs(
                game, row["decision_ply"], row["losing_side"] == "white"
            )
            assert {m.uci() for m in moves} == set(
                row["actions"]["deployed_queen_only"]
            )
            candidates = [m.from_square * 64 + m.to_square for m in moves]
            fatal = [m.uci() in row["actions"]["fatal"] for m in moves]
            groups.append(group)
            rows.append(
                dict(
                    tokens=tokens,
                    moves=candidates,
                    risk=fatal,
                    value=[0.0] * len(moves),
                    chosen=[0.0] * len(moves),
                )
            )
    return rows, groups


def locked_roots(path):
    manifest = json.loads(path.read_text())
    assert manifest["partition"] == "locked"
    labels = REPEATS / "scores.npz"
    assert (
        digest(labels)
        == json.loads((REPEATS / "summary.json").read_text())["scores_sha256"]
    )
    with np.load(labels, allow_pickle=False) as arrays:
        values = dict(
            zip(arrays["root_indices"].tolist(), arrays["returns"].mean((2, 3)))
        )
    rows = []
    for root in manifest["roots"]:
        game = ROOT / "game_data" / root["source"]["file"]
        assert digest(game) == root["source"]["sha256"]
        replay = json.loads(game.read_text())
        tokens, moves = actor_inputs(replay, root["ply"], root["side"] == "white")
        assert all(move in {m.uci() for m in moves} for move in root["actions"])
        choices = [m.from_square * 64 + m.to_square for m in moves]
        rows.append(
            dict(
                tokens=tokens,
                moves=choices,
                risk=[0.0] * len(choices),
                value=[0.0] * len(choices),
                chosen=[0.0] * len(choices),
                selected=[choices.index(i) for i in root["action_indices"]],
                outcomes=values[root["index"]],
            )
        )
    return rows, digest(labels)


def normalize(data, checkpoint):
    result = dict(data)
    result["x"] = ((data["x"] - checkpoint["mean"]) / checkpoint["std"]).clamp(-10, 10)
    return result


@torch.inference_mode()
def logits(model, data):
    ids = torch.arange(len(data["moves"]))
    prediction = (
        torch.cat([predict(model, data, part) for part in ids.split(64)])
        if model is not None
        else 0.0
    )
    logits = data["prior"] + (prediction[..., 0] if model is not None else 0.0)
    return logits.masked_fill(~data["valid"], -torch.inf)


def terminal_metrics(scores, data, groups):
    probabilities = scores.softmax(1)
    risk = data["risk"].bool()
    valid = data["valid"]
    groups = np.array(groups)
    result = {}
    for name in np.unique(groups):
        available = torch.from_numpy(groups == name) & (valid & ~risk).any(1)
        n = int(available.sum())
        mass = (probabilities * risk).sum(1)
        survival = []
        for k in (1, 4, 8):
            order = scores.argsort(1, descending=True)[:, :k]
            survives = (valid & ~risk).gather(1, order).any(1)
            survival.append(int((survives & available).sum()))
        result[name] = dict(
            escapable=n,
            fatal_mass=float(mass[available].mean()),
            survivor_in_top=survival,
        )
    return result


def main():
    torch.set_num_threads(1)
    assert digest(ACTOR) == ACTOR_HASH
    actor, _ = load_policy(ACTOR)
    actor.requires_grad_(False)
    terminal_source = MATCHES / "terminal-audit.json"
    locked_source = OUT / "manifest.json"
    terminal, groups = terminal_roots(terminal_source)
    locked, labels_sha256 = locked_roots(locked_source)
    terminals, roots = prepare(actor, terminal), prepare(actor, locked)
    selected = torch.tensor([r["selected"] for r in locked])
    labels = np.array([r["outcomes"] for r in locked])
    baseline = logits(None, roots).gather(1, selected).numpy()
    results = {
        "best320": dict(
            terminal=terminal_metrics(logits(None, terminals), terminals, groups),
            locked=compare(baseline, labels),
        )
    }
    fit_path = FITTED / "fit.json"
    fit = json.loads(fit_path.read_text())
    assert fit["actor_sha256"] == ACTOR_HASH
    for name, identity in fit["models"].items():
        path = FITTED / identity["file"]
        assert digest(path) == identity["sha256"]
        checkpoint = torch.load(path, weights_only=True, map_location="cpu")
        assert checkpoint["actor_sha256"] == ACTOR_HASH
        model = Student(roots["x"].shape[1])
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        locked_scores = (
            logits(model, normalize(roots, checkpoint)).gather(1, selected).numpy()
        )
        results[name] = dict(
            terminal=terminal_metrics(
                logits(model, normalize(terminals, checkpoint)), terminals, groups
            ),
            locked=compare(locked_scores, labels),
            vs_prior=score_delta(
                top_delta(locked_scores, labels) - top_delta(baseline, labels)
            ),
        )
    save(
        FITTED / "audit.json",
        dict(
            results=results,
            fit_sha256=digest(fit_path),
            labels_sha256=labels_sha256,
            terminal_source_sha256=digest(terminal_source),
            locked_source_sha256=digest(locked_source),
            runner_sha256=digest(Path(__file__)),
        ),
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
