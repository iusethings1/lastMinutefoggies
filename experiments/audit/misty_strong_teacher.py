"""Audit deeper Misty labels using independent teacher seeds and the same roots."""

from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.statistics import score_delta
from experiments.common import digest, save

OUT = ROOT / "out/experiments/misty-action-teacher-20261112/strong-teacher"


def values(run, moves):
    return np.array([run["actions"][move]["value"] for move in moves], dtype=float)


def compare(row, depths):
    solves = [row["answers"][str(depth)] for depth in depths]
    if any(run["status"] != "ok" for pair in solves for run in pair):
        return None
    moves = sorted(
        set.intersection(*(set(run["actions"]) for pair in solves for run in pair))
    )
    moves = [
        move
        for move in moves
        if all(
            run["actions"][move]["value"] is not None for pair in solves for run in pair
        )
    ]
    if len(moves) < 2:
        return None
    fatal = np.array([row["true_danger"][move] for move in moves])
    arrays = np.array([[values(run, moves) for run in pair] for pair in solves])
    deep = arrays[1]
    i, j = np.triu_indices(len(moves), k=1)
    result = {}
    for depth, array, pair in zip(depths, arrays, solves):
        diff = array[:, i] - array[:, j]
        informative = (np.abs(diff) > 1e-8).all(axis=0)
        agree = int(((diff[0] * diff[1] > 0) & informative).sum())
        top = array.argmax(1)
        self_score = (deep[1, top[0]] + deep[0, top[1]]) / 2
        result[str(depth)] = dict(
            agree=agree,
            comparable=int(informative.sum()),
            top_agree=bool(top[0] == top[1]),
            cross_depth_value=float(self_score),
            top_fatal=float(fatal[top].mean()),
            iterations=[run["iterations"] for run in pair],
        )
    return dict(
        index=row["root"]["index"],
        tag=row["root"]["tag"],
        count=len(moves),
        depths=result,
    )


def main():
    source = OUT / "collection.json"
    data = json.loads(source.read_text())
    manifest_path = OUT / "manifest.json"
    assert data["manifest_sha256"] == digest(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    depths = manifest["shallow"], manifest["deep"]
    results, labels, states = [], Counter(), Counter()
    for name, expected in data["records"].items():
        file = OUT / name
        assert digest(file) == expected
        row = json.loads(file.read_text())
        root = row["root"]
        assert manifest["roots"][root["index"]] == root
        for depth, runs in row["answers"].items():
            states.update(
                f"{root['partition']}/{depth}/{run['status']}" for run in runs
            )
        if root["partition"] == "validation":
            result = compare(row, depths)
            if result:
                results.append(result)
        else:
            best = row["answers"][str(depths[1])]
            labels.update(
                {
                    "roots_with_complete_pair": int(
                        all(run["status"] == "ok" for run in best)
                    ),
                    "roots_with_any": int(any(run["status"] == "ok" for run in best)),
                }
            )
    assert dict(states) == data["statuses"]
    summary = {}
    for group in ("all", "ordinary", "hidden_attack"):
        subset = [row for row in results if group == "all" or row["tag"] == group]
        if not subset:
            continue
        arms, scores = {}, []
        for depth in depths:
            stats = [row["depths"][str(depth)] for row in subset]
            comparisons = sum(row["comparable"] for row in stats)
            arms[str(depth)] = dict(
                agreement=sum(row["agree"] for row in stats) / comparisons
                if comparisons
                else None,
                comparable=comparisons,
                top_agreement=float(np.mean([row["top_agree"] for row in stats])),
                top_fatal=float(np.mean([row["top_fatal"] for row in stats])),
                median_iterations=float(
                    np.median([n for row in stats for n in row["iterations"]])
                ),
            )
            scores.append(np.array([row["cross_depth_value"] for row in stats]))
        summary[group] = dict(
            roots=len(subset),
            arms=arms,
            deeper_cross_seed_value=score_delta(scores[1] - scores[0]),
        )
    save(
        OUT / "audit.json",
        dict(
            summary=summary,
            rows=results,
            train_support=dict(labels),
            source_sha256=digest(source),
            runner_sha256=digest(Path(__file__)),
        ),
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
