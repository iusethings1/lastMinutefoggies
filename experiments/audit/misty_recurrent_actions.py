"""Evaluate recurrent action scores against frozen paired game continuations."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rl.policy import load_policy
from experiments.statistics import compare, score_delta, top_delta
from experiments.audit.misty_action_student import (
    MATCHES,
    locked_roots,
    terminal_metrics,
    terminal_roots,
)
from experiments.common import digest, save
from experiments.fit.misty_recurrent_actions import (
    ARMS,
    OUT,
    SETTINGS,
    TEACHER,
    ActionModel,
    batch,
    prepare,
)
from experiments.train.misty_action_student import (
    ACTOR,
    ACTOR_HASH,
    prepare as actor_inputs,
)

VALUE_TEMPERATURE = 0.18


@torch.inference_mode()
def predict(model, rows, width):
    output = torch.zeros((len(rows), width, 2))
    for start in range(0, len(rows), SETTINGS["batch"]):
        subset = rows[start : start + SETTINGS["batch"]]
        records, aux, moves, *_ = batch(subset)
        prediction = model(records, aux, moves)
        output[start : start + len(subset), : moves.shape[1]] = prediction
    return output


def run(step):
    torch.set_num_threads(2)
    assert digest(ACTOR) == ACTOR_HASH
    actor, _ = load_policy(ACTOR)
    actor.eval().requires_grad_(False)
    source = OUT / f"{step}-results.json"
    fits = json.loads(source.read_text())
    assert fits["manifest_sha256"] == digest(OUT / f"{step}-manifest.json")
    locked_source = TEACHER / "manifest.json"
    terminal_source = MATCHES / "terminal-audit.json"
    locked, labels_hash = locked_roots(locked_source)
    terminal, groups = terminal_roots(terminal_source)
    examples = {
        part: list(map(prepare, rows))
        for part, rows in (("locked", locked), ("terminal", terminal))
    }
    context = {
        part: actor_inputs(actor, rows)
        for part, rows in (("locked", locked), ("terminal", terminal))
    }
    candidates = torch.tensor([row["selected"] for row in locked])
    targets = np.array([row["outcomes"] for row in locked])
    prior = {
        part: data["prior"].masked_fill(~data["valid"], -torch.inf)
        for part, data in context.items()
    }
    baseline = prior["locked"].gather(1, candidates).numpy()
    results = dict(
        best320=dict(
            locked=compare(baseline, targets),
            terminal=terminal_metrics(prior["terminal"], context["terminal"], groups),
        )
    )
    for arm in ARMS:
        rows = [record for record in fits["results"] if record["arm"] == arm]
        predictions = {part: [] for part in examples}
        for row in rows:
            file = OUT / row["file"]
            assert digest(file) == row["sha256"]
            checkpoint = torch.load(file, map_location="cpu", weights_only=True)
            assert (
                checkpoint["settings"] == SETTINGS
                and checkpoint["step"] == step
                and checkpoint["arm"] == arm
            )
            model = ActionModel()
            model.load_state_dict(checkpoint["state_dict"])
            model.eval()
            for part, subset in examples.items():
                predictions[part].append(predict(model, subset, prior[part].shape[1]))
        values = {
            part: torch.stack(items).mean(0)[..., 0] / VALUE_TEMPERATURE
            for part, items in predictions.items()
        }
        for name, with_prior in (("standalone", False), ("prior", True)):
            scores = {
                part: ((score + prior[part]) if with_prior else score).masked_fill(
                    ~context[part]["valid"], -torch.inf
                )
                for part, score in values.items()
            }
            locked_scores = scores["locked"].gather(1, candidates).numpy()
            results[f"{arm}-{name}"] = dict(
                locked=compare(locked_scores, targets),
                vs_best320=score_delta(
                    top_delta(locked_scores, targets) - top_delta(baseline, targets)
                ),
                terminal=terminal_metrics(
                    scores["terminal"], context["terminal"], groups
                ),
            )
    save(
        OUT / f"{step}-audit.json",
        dict(
            results=results,
            fit_sha256=digest(source),
            labels_sha256=labels_hash,
            locked_sha256=digest(locked_source),
            terminal_sha256=digest(terminal_source),
            value_temperature=VALUE_TEMPERATURE,
            runner_sha256=digest(Path(__file__)),
        ),
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("archive", "strong"))
    run(parser.parse_args().step)
