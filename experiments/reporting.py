"""Reusable report formatting, figure persistence and balanced-PPO integrity audits."""

from contextlib import contextmanager
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from experiments.common import ROOT, digest as sha


def percent(value, digits=2):
    return f"{100 * value:.{digits}f}%"


def number(value, digits=5):
    return "unavailable" if value is None else f"{value:.{digits}f}"


def table_row(values):
    return "|" + "|".join(str(value) for value in values) + "|\n"


def save_figure(figure, path, *, layout_options=None, save_options=None):
    """Keep tight-layout, save and close ordering and all original options."""
    from matplotlib import pyplot as plt

    figure.tight_layout(**(layout_options or {}))
    figure.savefig(path, **(save_options or {}))
    plt.close(figure)


@contextmanager
def recipe_arguments(arguments):
    previous = sys.argv
    sys.argv = [previous[0], *arguments]
    try:
        yield
    finally:
        sys.argv = previous


def audit_balanced_ppo(output, *, pretrained=False, prior_path=None, previous_key=None):
    import torch
    from analysis.ppo import window
    from training.diagnostics import write_json

    OUT = Path(output)
    meta = json.loads((OUT / "pipeline.json").read_text())
    assert meta["status"] == "completed"
    path = Path(meta["canonical_checkpoint"])
    s = torch.load(path, map_location="cpu", weights_only=True)
    log = s["training_log"]
    rows = log["updates"]
    assert s["update"] == 400 and log["status"] == "completed" and (len(rows) == 400)
    assert len(list(path.parent.glob("*.pt"))) == 1
    assert all(
        (
            torch.isfinite(v).all().item()
            for v in s["state_dict"].values()
            if v.is_floating_point()
        )
    )
    assert all(
        (
            torch.isfinite(v).all().item()
            for v in s["best_policy"]["state_dict"].values()
            if v.is_floating_point()
        )
    )
    if pretrained:
        assert meta["pretrained_value_preserved_at_PPO_start"]
        assert "preserved outcome-supervised" in log["critic_initialization"]
    for p, h in meta["source_hashes"].items():
        assert sha(p) == h, "Source changed: " + p
    for p in meta["opponents"]:
        assert sha(p["path"]) == p["sha256"]
    assert log["source_sha256"] == meta["source_hashes"][meta["source"]]
    for row in rows:
        assert row["ppo"]["gae_lambda"] == 1 and len(row["rollout"]["games"]) == 16
        for opp in meta["opponents"]:
            games = [g for g in row["rollout"]["games"] if g["opponent"] == opp["path"]]
            assert len(games) == 8 and sum((g["color"] == "white" for g in games)) == 4
    outcomes = {}
    for opp in meta["opponents"]:
        games = [
            g
            for row in rows
            for g in row["rollout"]["games"]
            if g["opponent"] == opp["path"]
        ]
        from rl.metrics import game_summary

        outcomes[opp["label"]] = game_summary(games)
    benches = {
        label: json.loads((OUT / file).read_text())
        for (label, file) in [
            ("before", "before-ppo-benchmark.json"),
            ("latest", "latest400-benchmark.json"),
            ("best", "selected-best-benchmark.json"),
        ]
    }
    initial = torch.load(meta["source"], map_location="cpu", weights_only=True)
    bnkeys = [
        k
        for k in initial["state_dict"]
        if "running_mean" in k or "running_var" in k or "num_batches_tracked" in k
    ]
    bn_unchanged = all(
        (torch.equal(initial["state_dict"][k], s["state_dict"][k]) for k in bnkeys)
    )
    actor_delta = math.sqrt(
        sum(
            (
                float((s["state_dict"][k] - v).float().square().sum())
                for (k, v) in initial["state_dict"].items()
                if k.startswith(("encoder.", "policy.")) and v.is_floating_point()
            )
        )
    )
    result = dict(
        status="completed",
        updates=400,
        best_update=s["best_policy"]["update"],
        settings=s["settings"],
        checkpoint_sha256=sha(path),
        source_hashes_verified=True,
        frozen_opponents_verified=True,
        finite_latest_best=True,
        one_canonical_rl_file=True,
        BN_buffers_unchanged=bn_unchanged,
        actor_l2_change=actor_delta,
        whole=window(rows),
        first10=window(rows[:10]),
        first50=window(rows[:50]),
        last50=window(rows[-50:]),
        chunks50=[
            dict(end_update=(i + 1) * 50, **window(rows[i * 50 : (i + 1) * 50]))
            for i in range(8)
        ],
        training_by_opponent=outcomes,
        evaluations=log["evaluations"],
        benchmarks=benches,
        initial_features=log["activation_diagnostics"][0],
        final_features=log["activation_diagnostics"][-1],
        wall_seconds=log["wall_seconds"],
        pipeline_wall_seconds=meta["wall_seconds"],
    )
    prior = None
    if prior_path is not None:
        prior = json.loads((ROOT / prior_path).read_text())
        result = dict(
            pretrained_value_preserved=True,
            **{
                previous_key: dict(
                    benchmarks=prior["benchmarks"],
                    first50=prior["first50"],
                    last50=prior["last50"],
                )
            },
            **result,
        )
    write_json(OUT / "analysis.json", result)
    return SimpleNamespace(
        result=result,
        meta=meta,
        path=path,
        saved=s,
        log=log,
        rows=rows,
        outcomes=outcomes,
        benches=benches,
        bn_unchanged=bn_unchanged,
        actor_delta=actor_delta,
        prior=prior,
    )
