"""Score Misty's causal root labels against locked rollout outcomes."""

import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.artifacts import LEAF_RANK_REPEATS as REPEATS
from experiments.statistics import compare, score_delta, top_delta
from experiments.components.misty_config import STOCKFISH_LEAF_RESULTS as STOCKFISH
from experiments.common import digest, save

DEFAULT = ROOT / "out/experiments/misty-action-teacher-20261112"


def agreement(a, b):
    pairs = [
        (i, j)
        for i, j in combinations(range(len(a)), 2)
        if a[i] != a[j] and b[i] != b[j]
    ]
    return sum(np.sign(a[i] - a[j]) == np.sign(b[i] - b[j]) for i, j in pairs), len(
        pairs
    )


def run(directory):
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    collection = json.loads((directory / "collection.json").read_text())
    assert collection["manifest_sha256"] == digest(manifest_path)
    assert manifest["partition"] == "locked"
    scores = REPEATS / "scores.npz"
    assert (
        digest(scores)
        == json.loads((REPEATS / "summary.json").read_text())["scores_sha256"]
    )
    with np.load(scores, allow_pickle=False) as archive:
        scores_by_index = dict(
            zip(archive["root_indices"].tolist(), archive["returns"].mean((2, 3)))
        )
    baseline_path = STOCKFISH / "results.json"
    baseline = json.loads(baseline_path.read_text())
    assert baseline["labels_sha256"] == digest(scores)
    stockfish = {
        r["index"]: r["arms"]["stockfish14"]["values"] for r in baseline["rows"]
    }
    statuses, rows = Counter(), []
    assert len(manifest["roots"]) == len(collection["records"])
    for root, filename in zip(manifest["roots"], collection["records"]):
        row = json.loads((directory / filename).read_text())
        assert row["index"] == root["index"]
        runs = row["runs"]
        statuses.update(r["status"] for r in runs)
        if not all(r["status"] == "ok" for r in runs):
            continue
        first = runs[0]
        assert all(
            r["tokens"] == first["tokens"]
            and set(r["actions"]) == set(first["actions"])
            for r in runs
        )
        actions = root["actions"]
        if any(r["actions"][m]["value"] is None for r in runs for m in actions):
            statuses["missing_locked_action"] += 1
            continue
        predictions = np.array(
            [[r["actions"][m]["value"] for m in actions] for r in runs]
        )
        denominator = sum(r["worlds"] for r in runs)
        risk = (
            None
            if denominator == 0
            else [
                sum(r["actions"][m]["fatal"] for r in runs) / denominator
                for m in actions
            ]
        )
        rows.append(
            dict(
                index=row["index"],
                restricted_values=predictions.tolist(),
                risk=risk,
                stockfish=stockfish[row["index"]],
                legal=len(first["actions"]),
                worlds=denominator,
                outside_total=sum(len(r["outside"]) for r in runs),
                chosen_in_locked=sum(r["chosen"] in actions for r in runs),
                full_action_coverage=[
                    sum(a["value"] is not None for a in r["actions"].values())
                    for r in runs
                ],
            )
        )
    if not rows:
        raise ValueError("Misty produced no paired labels on the locked actions")
    target = np.array([scores_by_index[r["index"]] for r in rows])
    values = np.array([r["restricted_values"] for r in rows])
    frozen = np.array([r["stockfish"] for r in rows])
    misty = values.mean(1)
    report = dict(
        roots_selected=len(manifest["roots"]),
        roots_compared=len(rows),
        statuses=dict(statuses),
        misty=compare(misty, target),
        stockfish=compare(frozen, target),
        misty_minus_stockfish=score_delta(
            top_delta(misty, target) - top_delta(frozen, target)
        ),
        mean_legal_actions=float(np.mean([r["legal"] for r in rows])),
        mean_action_coverage=float(
            np.mean([np.mean(r["full_action_coverage"]) / r["legal"] for r in rows])
        ),
        chosen_in_locked=sum(r["chosen_in_locked"] for r in rows),
        outside_total=sum(r["outside_total"] for r in rows),
    )
    if values.shape[1] == 2:
        pairs = [agreement(first, second) for first, second in values]
        correct, n = map(sum, zip(*pairs))
        report.update(
            repeat_pair_agreement=correct / n if n else None,
            repeat_non_tied_pairs=n,
            repeat_top_choice_agreement=float(
                np.mean(values[:, 0].argmax(1) == values[:, 1].argmax(1))
            ),
        )
    save(
        directory / "audit.json",
        dict(
            report=report,
            rows=rows,
            collection_sha256=digest(directory / "collection.json"),
            stockfish_sha256=digest(baseline_path),
            scores_sha256=digest(scores),
            runner_sha256=digest(Path(__file__)),
        ),
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=DEFAULT)
    run(parser.parse_args().directory)
