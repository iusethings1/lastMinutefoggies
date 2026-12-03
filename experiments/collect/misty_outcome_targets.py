"""Collect paired terminal game outcomes for recurrent action training."""

from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rl.policy import load_policy
from rl.storage import training_lock
from starters.shared.boosted_features import boosted_planes
from experiments.components import continuation_labels as rollout
from analysis.replays import actor_inputs
from experiments.statistics import split_half
from experiments.common import digest, save
from experiments.components.outcome_players import PSRO, initialize
from experiments.fit.misty_recurrent_actions import STRONG, TEACHER
from experiments.train.misty_action_student import ACTOR, ACTOR_HASH

OUT = TEACHER / "outcome-targets"
SAMPLES, SEED = 8, 2641273


@torch.inference_mode()
def roots():
    source = STRONG / "collection.json"
    collected = json.loads(source.read_text())
    manifest = json.loads((STRONG / "manifest.json").read_text())
    assert collected["manifest_sha256"] == digest(STRONG / "manifest.json")
    assert digest(ACTOR) == ACTOR_HASH
    actor, _ = load_policy(ACTOR)
    actor.eval()
    output, skipped = [], []
    for filename, expected in collected["records"].items():
        file = STRONG / filename
        assert digest(file) == expected
        item = json.loads(file.read_text())
        root = item["root"]
        assert manifest["roots"][root["index"]] == root
        runs = item["answers"][str(manifest["deep"])]
        if not all(row["status"] == "ok" for row in runs):
            skipped.append(root["index"])
            continue
        replay_path = ROOT / root["file"]
        assert digest(replay_path) == root["sha256"]
        replay = json.loads(replay_path.read_text())["replay"]
        ply = root["ply"]
        side = ply % 2 == 0
        tokens, legal = actor_inputs(replay, ply, side)
        moves = [
            move
            for move in legal
            if all(run["actions"][move.uci()]["value"] is not None for run in runs)
        ]
        if len(moves) < 4:
            skipped.append(root["index"])
            continue
        assert all(row["tokens"] == tokens for row in runs)
        values = np.array(
            [[row["actions"][move.uci()]["value"] for move in moves] for row in runs]
        ).mean(0)
        move_ids = [move.from_square * 64 + move.to_square for move in moves]
        logits = actor(boosted_planes(torch.tensor([tokens], dtype=torch.uint8)))[0][
            0, move_ids
        ]
        prior = np.argsort(-logits.numpy(), kind="stable").tolist()
        teacher = np.argsort(-values, kind="stable").tolist()
        selected = list(dict.fromkeys((prior[0], teacher[0], prior[1], teacher[1])))
        selected.extend(index for index in teacher if index not in selected)
        selected = selected[:4]
        actions = [moves[index].uci() for index in selected]
        output.append(
            dict(
                root=root,
                index=root["index"],
                partition=root["partition"],
                ply=ply,
                side="white" if side else "black",
                prefix=[frame["move"] for frame in replay["frames"][1 : ply + 1]],
                tokens_sha256=hashlib.sha256(bytes(tokens)).hexdigest(),
                tokens=tokens,
                actions=actions,
                move_ids=[move_ids[index] for index in selected],
                value=[float(values[index]) for index in selected],
                actual=[float(item["true_danger"][move]) for move in actions],
                risk=[
                    sum(run["actions"][move]["fatal"] for run in runs)
                    / sum(run["worlds"] for run in runs)
                    for move in actions
                ],
            )
        )
    return output, skipped, digest(source)


def run():
    torch.set_num_threads(2)
    panel = ROOT / "out/experiments/psro-best3900-fresh-panel-20261111/manifest.json"
    assert (
        digest(PSRO)
        == json.loads(panel.read_text())["identities"]["psro3900"]["snapshot_sha256"]
    )
    planned, skipped, source = roots()
    manifest = dict(
        roots=planned,
        skipped=skipped,
        strong_teacher_sha256=source,
        seed=SEED,
        samples_per_opponent=SAMPLES,
        clock=[180, 2],
        max_plies=1000,
        checkpoint_hashes={
            str(file.relative_to(ROOT)): digest(file) for file in (ACTOR, PSRO)
        },
        files={
            str(file.relative_to(ROOT)): digest(file)
            for file in (
                Path(__file__),
                Path(rollout.__file__),
                ROOT / "referee.py",
                ROOT / "rl/game.py",
                ROOT / "experiments/components/outcome_players.py",
            )
        },
    )
    path = OUT / "manifest.json"
    if path.exists():
        assert json.loads(path.read_text()) == manifest
    else:
        save(path, manifest)
    with ProcessPoolExecutor(max_workers=4, initializer=initialize) as pool:
        pending = [
            pool.submit(rollout.run_root, root, OUT, SEED, SAMPLES) for root in planned
        ]
        entries = [future.result() for future in pending]
    scores = np.array([[row["score"] for row in group] for group in entries]).reshape(
        -1, 4, 2, SAMPLES
    )
    file = OUT / "scores.npz"
    np.savez_compressed(
        file, returns=scores, indices=[root["index"] for root in planned]
    )
    summary = {}
    for part in ("train", "validation"):
        indices = [i for i, root in enumerate(planned) if root["partition"] == part]
        summary[part] = dict(roots=len(indices), **split_half(scores[indices]))
    save(
        OUT / "summary.json",
        dict(
            groups=summary,
            scores_sha256=digest(file),
            manifest_sha256=digest(path),
            games=int(scores.size),
        ),
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    with training_lock(OUT):
        run()
