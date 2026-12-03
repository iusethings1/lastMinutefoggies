"""Pure PPO summaries; update averages and pooled decision statistics stay distinct."""

import json
import math
import statistics
from collections import Counter
from pathlib import Path

from .io import ROOT, write_json


def value_errors(values, *, allow_missing_ev=False):
    """Pool MSE/MAE by samples; explained variance remains an update average."""
    samples = sum((v["samples"] for v in values))
    mse = sum((v["mse"] * v["samples"] for v in values)) / samples
    ev = [
        v["explained_variance"] for v in values if v["explained_variance"] is not None
    ]
    return dict(
        mse=mse,
        rmse=math.sqrt(mse),
        mae=sum((v["mae"] * v["samples"] for v in values)) / samples,
        mean_update_explained_variance=statistics.mean(ev)
        if ev or not allow_missing_ev
        else None,
    )


def mean(rows, section, key):
    xs = [r[section].get(key) for r in rows]
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def legacy_window(rs):
    n = sum((len(r["rollout"]["games"]) for r in rs))
    w = sum((r["rollout"]["wins"] for r in rs))
    l = sum((r["rollout"]["losses"] for r in rs))
    draws = n - w - l
    ppo = {
        k: mean(rs, "ppo", k)
        for k in [
            "policy_loss",
            "value_loss",
            "total_loss",
            "endpoint_kl",
            "endpoint_entropy",
            "ratio_clip_fraction",
            "gradient_clipped_fraction",
            "pre_clip_gradient_l2",
            "gradient_global_max",
        ]
    }
    vf = {}
    for phase in ["monte_carlo_before", "monte_carlo_after"]:
        vf[phase] = value_errors(
            [r["ppo"]["value_fit"][phase] for r in rs], allow_missing_ev=True
        )
    return dict(
        updates=len(rs),
        games=n,
        wins=w,
        losses=l,
        draws=draws,
        score=(w + 0.5 * draws) / n,
        mean_reward=(w - l + 0.1 * draws) / n,
        mean_plies=mean(rs, "rollout", "mean_plies"),
        ppo=ppo,
        value_fit=vf,
    )


def summarize_run(folder, windows=None, include_pretraining=False):
    folder = Path(folder)
    d = json.loads((folder / "metrics.json").read_text())
    rows = d["updates"]
    ev = d["evaluations"]
    best = max(ev, key=lambda e: e["mean_score"]) if ev else None
    reasons = {}
    for r in rows:
        for k, v in r["rollout"]["reasons"].items():
            reasons[k] = reasons.get(k, 0) + v
    weighted_steps = sum((r["ppo"]["optimizer_steps"] for r in rows))
    result = dict(
        variant=folder.name,
        status=d["status"],
        completed=rows[-1]["update"],
        parameter_count=d["parameter_count"],
        settings=d["settings"],
        initial_eval=ev[0],
        best_eval=best,
        final_eval=ev[-1],
        all=legacy_window(rows),
        first50=legacy_window(rows[:50]),
        last50=legacy_window(rows[-50:]),
        total_decisions=sum((r["ppo"]["transitions"] for r in rows)),
        optimizer_steps=weighted_steps,
        early_stop_updates=sum((r["ppo"]["early_stop_kl"] for r in rows)),
        weighted_gradient_clip_fraction=sum(
            (
                r["ppo"]["gradient_clipped_fraction"] * r["ppo"]["optimizer_steps"]
                for r in rows
            )
        )
        / weighted_steps,
        largest_gradient=max((r["ppo"]["gradient_global_max"] for r in rows)),
        largest_kl=max((r["ppo"]["endpoint_kl"] for r in rows)),
        termination_reasons=reasons,
        rollout_seconds=sum((r["rollout_seconds"] for r in rows)),
        optimization_seconds=sum((r["optimization_seconds"] for r in rows)),
        wall_seconds=d.get("wall_seconds"),
        final_update=rows[-1],
        diagnostic_count=len(d["activation_diagnostics"]),
    )
    for name, (start, stop) in (windows or {}).items():
        selected = [
            r
            for r in rows
            if (start is None or r["update"] >= start)
            and (stop is None or r["update"] <= stop)
        ]
        if not selected:
            raise ValueError(f"Window {name!r} contains no updates")
        result[name] = legacy_window(selected)
    if include_pretraining:
        result["value_pretraining"] = d.get("value_pretraining", [])
    return result


def window(rows):
    total = sum((r["ppo"]["transitions"] for r in rows))
    n = len(rows)
    games = [g for r in rows for g in r["rollout"]["games"]]
    w = sum((g["outcome"] == "wins" for g in games))
    l = sum((g["outcome"] == "losses" for g in games))
    d = len(games) - w - l
    reasons = {}
    for g in games:
        reasons[g["reason"]] = reasons.get(g["reason"], 0) + 1
    vf = {}
    for mode in ["monte_carlo_before", "monte_carlo_after", "gae_before", "gae_after"]:
        vf[mode] = value_errors(
            [r["ppo"]["value_fit"][mode] for r in rows], allow_missing_ev=False
        )
    keys = [
        "policy_loss",
        "value_loss",
        "total_loss",
        "endpoint_kl",
        "endpoint_entropy",
        "ratio_clip_fraction",
        "pre_clip_gradient_l2",
    ]
    steps = sum((r["ppo"]["optimizer_steps"] for r in rows))
    return dict(
        updates=n,
        games=len(games),
        wins=w,
        losses=l,
        draws=d,
        score=(w + 0.5 * d) / len(games),
        reward=(w - l + 0.1 * d) / len(games),
        mean_plies=sum((g["plies"] for g in games)) / len(games),
        reasons=reasons,
        decisions=total,
        optimizer_steps=steps,
        ppo={k: sum((r["ppo"][k] for r in rows)) / n for k in keys},
        value_fit=vf,
        gradient_clip_fraction=sum(
            (
                r["ppo"]["gradient_clipped_fraction"] * r["ppo"]["optimizer_steps"]
                for r in rows
            )
        )
        / steps,
        gradient_max=max((r["ppo"]["gradient_global_max"] for r in rows)),
        kl_max=max((r["ppo"]["endpoint_kl"] for r in rows)),
        kl_early_stop_updates=sum((r["ppo"]["early_stop_kl"] for r in rows)),
        rollout_seconds=sum((r["rollout_seconds"] for r in rows)),
        optimization_seconds=sum((r["optimization_seconds"] for r in rows)),
    )


def pooled(vs):
    n = sum((v["samples"] for v in vs))
    mean = lambda k: sum((v[k] * v["samples"] for v in vs)) / n
    (pred, target) = (mean("prediction_mean"), mean("target_mean"))
    variance = (
        sum(((v["target_std"] ** 2 + v["target_mean"] ** 2) * v["samples"] for v in vs))
        / n
        - target**2
    )
    mse = mean("mse")
    bias = pred - target
    return dict(
        samples=n,
        mse=mse,
        rmse=math.sqrt(mse),
        mae=mean("mae"),
        prediction_mean=pred,
        target_mean=target,
        bias=bias,
        target_std=math.sqrt(max(0, variance)),
        pooled_explained_variance=None
        if variance < 1e-12
        else 1 - (mse - bias * bias) / variance,
    )


def game_summary(games):
    c = Counter((g["outcome"] for g in games))
    n = len(games)
    return dict(
        games=n,
        wins=c["wins"],
        losses=c["losses"],
        draws=c["draws"],
        score=(c["wins"] + 0.5 * c["draws"]) / n,
        mean_reward=sum((g["reward"] for g in games)) / n,
        mean_plies=sum((g["plies"] for g in games)) / n,
        reasons=dict(Counter((g["reason"] for g in games))),
    )


def extended_window(rows):
    w = window(rows)
    w["critic_pooled"] = {
        mode: pooled([r["ppo"]["value_fit"][mode] for r in rows])
        for mode in ["monte_carlo_before", "monte_carlo_after"]
    }
    games = [g for r in rows for g in r["rollout"]["games"]]
    w["by_color"] = {
        c: game_summary([g for g in games if g["color"] == c])
        for c in ["white", "black"]
    }
    w["by_opponent"] = {
        name: game_summary([g for g in games if Path(g["opponent"]).name == name])
        for name in sorted({Path(g["opponent"]).name for g in games})
    }
    w["games_at_most10plies"] = (
        game_summary([g for g in games if g["plies"] <= 10])
        if any((g["plies"] <= 10 for g in games))
        else None
    )
    w["seven_ply_black_wins"] = sum(
        (
            g["plies"] == 7 and g["color"] == "black" and (g["outcome"] == "wins")
            for g in games
        )
    )
    w["negative_fresh_ev_updates"] = sum(
        (
            r["ppo"]["value_fit"]["monte_carlo_before"]["explained_variance"]
            is not None
            and r["ppo"]["value_fit"]["monte_carlo_before"]["explained_variance"] < 0
            for r in rows
        )
    )
    w["layer_updates"] = {
        name: dict(
            median_relative_l2=statistics.median(
                (
                    r["ppo"]["layer_updates"][name]["relative_l2"]
                    for r in rows
                    if r["ppo"]["layer_updates"][name]["relative_l2"] is not None
                )
            ),
            max_relative_l2=max(
                (r["ppo"]["layer_updates"][name]["relative_l2"] or 0 for r in rows)
            ),
        )
        for name in rows[0]["ppo"]["layer_updates"]
    }
    return w


def analyze_pair(stage, run_root=None, output=None):
    """Reproduce the 400/800/1200 reports using one summarizer."""
    recipes = {
        400: ("paired-400-analysis.json", {}, False),
        800: (
            "paired-after-value-warmup-800-analysis.json",
            {
                "phase1": (None, 400),
                "phase2": (401, None),
                "phase2_first50": (401, 450),
                "phase2_first10": (401, 410),
            },
            True,
        ),
        1200: (
            "paired-lambda1-1200-analysis.json",
            {
                "phase1": (None, 400),
                "phase2": (801, None),
                "pre_change_last50": (751, 800),
                "phase2_first50": (801, 850),
                "phase2_first10": (801, 810),
            },
            True,
        ),
    }
    (filename, windows, warmup) = recipes[stage]
    run_root = Path(run_root or ROOT / "out/rl")
    result = {
        p.name: summarize_run(p, windows, warmup)
        for p in sorted(run_root.iterdir())
        if (p / "metrics.json").exists()
    }
    write_json(output or run_root / filename, result)
    for name, d in result.items():
        print(
            name,
            d["status"],
            d["completed"],
            "initial/best/final",
            d["initial_eval"]["mean_score"],
            d["best_eval"]["mean_score"],
            d["final_eval"]["mean_score"],
        )
        print(
            "first50",
            d["first50"]["score"],
            "last50",
            d["last50"]["score"],
            "all",
            d["all"]["score"],
        )
        print(
            "value first/last",
            d["first50"]["value_fit"]["monte_carlo_before"],
            d["last50"]["value_fit"]["monte_carlo_before"],
        )
        print("health last50", d["last50"]["ppo"])
    return result
