"""Calibration lag and causal constant baselines from saved critic moments."""

import math

import numpy as np

from .io import ROOT


def corr(a, b):
    (a, b) = (np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64))
    assert len(a) == len(b) and len(a) > 1
    (a, b) = (a - a.mean(), b - b.mean())
    den = math.sqrt(float(np.sum(a * a) * np.sum(b * b)))
    return float(np.sum(a * b)) / den if den > 1e-12 else None


def vectors(rows):
    before = [r["ppo"]["value_fit"]["monte_carlo_before"] for r in rows]
    after = [r["ppo"]["value_fit"]["monte_carlo_after"] for r in rows]
    return {
        "prediction": np.array([v["prediction_mean"] for v in before]),
        "target": np.array([v["target_mean"] for v in before]),
        "target_std": np.array([v["target_std"] for v in before]),
        "samples": np.array([v["samples"] for v in before]),
        "mse": np.array([v["mse"] for v in before]),
        "post": np.array([v["prediction_mean"] for v in after]),
    }


def summarize(rows):
    v = vectors(rows)
    (p, t, post) = (v["prediction"], v["target"], v["post"])
    (gap, shift) = (t - p, post - p)
    n = v["samples"]
    w = n / n.sum()
    (pm, tm) = (float(np.sum(w * p)), float(np.sum(w * t)))
    mse = float(np.sum(w * v["mse"]))
    target_var = float(np.sum(w * (v["target_std"] ** 2 + t**2)) - tm**2)
    return {
        "first_update": rows[0]["update"],
        "last_update": rows[-1]["update"],
        "updates": len(rows),
        "decisions": int(n.sum()),
        "correlation_prediction_current_target": corr(p, t),
        "correlation_prediction_previous_target": corr(p[1:], t[:-1]),
        "correlation_next_prediction_previous_postfit": corr(p[1:], post[:-1]),
        "correlation_fit_shift_current_error": corr(shift, gap),
        "zero_intercept_fit_shift_on_current_error_slope": float(
            np.sum(gap * shift) / np.sum(gap * gap)
        ),
        "mean_absolute_fit_prediction_shift": float(np.mean(np.abs(shift))),
        "mean_absolute_per_update_prediction_bias": float(np.mean(np.abs(gap))),
        "pooled_fresh_rmse": math.sqrt(mse),
        "pooled_fresh_ev": 1 - (mse - (pm - tm) ** 2) / target_var,
        "lag_correlations": {
            str(lag): corr(p[lag:], t[: len(t) - lag])
            for lag in [0, 1, 2, 3, 5, 10]
            if len(t) > lag + 1
        },
    }


def prequential_baselines(rows):
    """Same stored decisions, no trajectory generation or parameter fitting.

    Ignore update1 for all comparisons. The online baselines only use previous
    update moments. Their initial value is update1's target mean. The global
    target mean is a retrospective diagnostic with future information, not a
    proposed deployable baseline or held-out estimator.
    """
    v = vectors(rows)
    (t, n) = (v["target"], v["samples"])
    cumulative = np.cumsum(t * n)[:-1] / np.cumsum(n)[:-1]
    ema = [float(t[0])]
    for value in t[1:-1]:
        ema.append(0.95 * ema[-1] + 0.05 * float(value))
    global_mean = float(np.sum(t * n) / n.sum())
    predictions = {
        "zero": np.zeros(len(t) - 1),
        "previous_rollout_target_mean": t[:-1],
        "prior_cumulative_decision_weighted_target_mean": cumulative,
        "prior_target_ema_alpha_005": np.array(ema),
        "retrospective_global_target_mean_FUTURE_INFORMATION": np.full(
            len(t) - 1, global_mean
        ),
    }
    weights = n[1:] / n[1:].sum()
    mean_target = float(np.sum(weights * t[1:]))
    target_var = float(
        np.sum(weights * (v["target_std"][1:] ** 2 + t[1:] ** 2)) - mean_target**2
    )
    out = {}
    for key, p in predictions.items():
        mse = float(np.sum(weights * (v["target_std"][1:] ** 2 + (p - t[1:]) ** 2)))
        bias = float(np.sum(weights * (p - t[1:])))
        out[key] = {
            "rmse": math.sqrt(mse),
            "mse": mse,
            "pooled_ev": 1 - (mse - bias * bias) / target_var,
        }
    mse = float(np.sum(weights * v["mse"][1:]))
    bias = float(np.sum(weights * (v["prediction"][1:] - t[1:])))
    out["actual_fresh_critic"] = {
        "rmse": math.sqrt(mse),
        "mse": mse,
        "pooled_ev": 1 - (mse - bias * bias) / target_var,
    }
    return {
        "first_update": rows[1]["update"],
        "last_update": rows[-1]["update"],
        "decision_count": int(n[1:].sum()),
        "retrospective_global_mean": global_mean,
        "results": out,
    }


def analyze_calibration():
    import hashlib
    import json

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    OUT = ROOT / "out/experiments/recipe-audit-20261110"
    SOURCES = {
        "psro5000": "out/cluster/psro-thirteen-5000/learner/metrics.json",
        "fixed_adam5400": "out/rl/boosted-outcome-cnn-c64-h256-68076ee2fe/metrics.json",
        "fixed_adamw400": "out/experiments/boosted-outcome-wide-ppo-adamw-lr1e-5-400/run/metrics.json",
    }

    def main():
        OUT.mkdir(parents=True, exist_ok=True)
        report = {
            "analysis_date": "2026-11-10 America/New_York",
            "status": "Retrospective saved-moment analysis only; no games or training",
            "units": "Correlations and shift summaries weight PPO updates equally; each mean is over learner decisions. RMSE/EV and baseline comparisons pool decisions.",
            "limitations": [
                "Correlation supports calibration chasing but does not isolate learning rate, features, actor changes, or batch size as its cause.",
                "Rows within each PSRO response use a fixed opponent mixture; actor and critic still change every update.",
                "After-fit predictions reuse current rollout data and are not generalization measurements.",
                "Prior-target baselines have access to training outcomes, not information a standalone game agent receives; they are diagnostic control variates, not submission policies.",
                "The retrospective global-mean baseline uses future targets and is explicitly not a prequential or held-out estimate.",
                "The actual critic can discriminate states within a rollout even if its aggregate calibration resembles a lagged mean.",
                "With lambda1 and whole-rollout advantage centering, a constant value offset cancels from actor advantages exactly. Calibration lag alone therefore does not establish impaired policy gradients; shared value gradients, state-relative errors, and clipping interference remain separate hypotheses.",
                "AdamW400 differs in optimizer, decay, critic LR, hardware and trajectories; its comparison cannot isolate critic LR.",
                "These are descriptive correlations from one training trajectory per recipe; no independent-seed causal inference or IID p-values.",
            ],
            "runs": {},
        }
        runs = {}
        for name, relative in SOURCES.items():
            raw = (ROOT / relative).read_bytes()
            data = json.loads(raw)
            rows = data["updates"]
            assert all((r["update"] == i + 1 for (i, r) in enumerate(rows)))
            runs[name] = rows
            report["runs"][name] = {
                "source": relative,
                "source_sha256": hashlib.sha256(raw).hexdigest(),
                "full": summarize(rows),
                "first50": summarize(rows[:50]),
                "first400_or_less": summarize(rows[:400]),
                "last50": summarize(rows[-50:]),
                "last500_or_less": summarize(rows[-500:]),
                "baselines": prequential_baselines(rows),
            }
        psro = runs["psro5000"]
        report["runs"]["psro5000"]["fixed_mixture_response_blocks"] = [
            dict(round=i + 1, **summarize(psro[i * 500 : (i + 1) * 500]))
            for i in range(10)
        ]
        (OUT / "critic-calibration-lag.json").write_text(
            json.dumps(report, indent=2, allow_nan=False)
        )
        v = vectors(psro)
        (p, t) = (v["prediction"], v["target"])
        plt.rcParams.update({"font.size": 10})
        (fig, axes) = plt.subplots(2, 2, figsize=(13, 9))
        for ax, x, y, title in [
            (axes[0, 0], t, p, "Fresh prediction vs current rollout return"),
            (axes[0, 1], t[:-1], p[1:], "Fresh prediction vs PREVIOUS rollout return"),
        ]:
            ax.hexbin(x, y, gridsize=35, mincnt=1, cmap="Blues")
            ax.plot([-1, 1], [-1, 1], "--", color="#b8513e", alpha=0.7)
            ax.set(
                xlabel="Rollout mean discounted terminal return",
                ylabel="Fresh critic prediction mean",
                title=f"{title}\nr = {corr(x, y):.3f}; {len(x):,} updates",
                xlim=(-1, 1),
                ylim=(-1, 1),
            )
        blocks = report["runs"]["psro5000"]["fixed_mixture_response_blocks"]
        ax = axes[1, 0]
        ax.plot(
            range(1, 11),
            [b["correlation_prediction_current_target"] for b in blocks],
            marker="o",
            label="Current rollout target",
        )
        ax.plot(
            range(1, 11),
            [b["correlation_prediction_previous_target"] for b in blocks],
            marker="o",
            label="Previous rollout target",
        )
        ax.set(
            title="Lag survives within every fixed-mixture response",
            xlabel="PSRO response (500 updates each)",
            ylabel="Correlation of update means",
            ylim=(-0.1, 1),
            xticks=range(1, 11),
        )
        ax.legend(fontsize=9)
        ax = axes[1, 1]
        x = np.arange(4951, 5001)
        ax.plot(x, t[-50:], color="#cb6946", label="Current mean return", alpha=0.85)
        ax.plot(x, p[-50:], color="#2877a4", label="Fresh prediction mean", alpha=0.85)
        ax.plot(
            x,
            t[-51:-1],
            color="#558947",
            linestyle="--",
            label="Previous mean return",
            alpha=0.65,
        )
        ax.set(
            title="Last 50 updates: tracking the preceding rollout",
            xlabel="PPO update",
            ylabel="Mean value / discounted return",
        )
        ax.legend(fontsize=8)
        for ax in axes.flat:
            ax.grid(alpha=0.18)
        fig.suptitle(
            "PSRO critic calibration: 16 games per PPO update, value-head LR 1e−3\nSaved rollout moments; descriptive correlations, not a causal LR ablation",
            fontsize=13,
        )
        fig.text(
            0.5,
            0.012,
            "A constant value offset cancels under lambda1 + centered advantages; lag alone does not establish actor harm.",
            ha="center",
            fontsize=10,
        )
        fig.tight_layout(rect=(0, 0.035, 1, 0.94))
        fig.savefig(OUT / "critic-calibration-lag.png", dpi=160)
        plt.close(fig)
        print(
            json.dumps(
                {name: value["full"] for (name, value) in report["runs"].items()},
                indent=2,
            )
        )

    main()
