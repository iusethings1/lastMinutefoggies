"""Supervised epoch summaries, matched comparisons and inference probes."""

from .io import ROOT


def summarize_epoch(epoch):
    v = epoch["validation"]
    t = epoch["train"]
    acts = {}
    for name, stats in v["activation_stats"].items():
        values = sorted(
            [x["mean_absolute"] for x in stats.get("per_channel", [])], reverse=True
        )
        total = sum(values)
        acts[name] = {
            k: stats[k]
            for k in [
                "mean",
                "std",
                "zero_fraction",
                "nonfinite_count",
                "dormant_fraction",
            ]
            if k in stats
        }
        acts[name].update(
            top1_share=values[0] / total if total else None,
            top4_share=sum(values[:4]) / total if total else None,
        )
    return dict(
        epoch=epoch["epoch"],
        train={
            k: t[k] for k in ["loss", "top1", "top5", "total_loss", "outcome"] if k in t
        },
        validation={
            k: v[k] for k in ["loss", "top1", "top5", "total_loss", "outcome"] if k in v
        },
        legal=v["policy_probes"]["legal_moves"],
        gradients=t["gradient_global_l2"],
        layer_gradients=t["gradient_l2"],
        actual_update_ratios=t["update_to_weight"],
        activations=acts,
    )


def compare_pretraining(
    kind,
    run,
    baseline,
    output,
    *,
    expected_epochs=None,
    expected_best=None,
    expected_model=None,
    comparison_epoch=None,
):
    """Compare joint versus move-only training, or joint models of different widths.

    The returned schemas and plot layouts match the historical reports. Recipe
    and ordered split checks are required before any comparison is written.
    """
    from pathlib import Path

    import torch

    from .io import read_json, sha256, write_json

    (run, baseline, output) = (Path(run), Path(baseline), Path(output))
    (a, b) = (read_json(run / "metrics.json"), read_json(baseline / "metrics.json"))
    assert a["status"] == "completed"
    if kind == "width":
        assert b["status"] == "completed"
    if expected_epochs is not None:
        assert len(a["epochs"]) == expected_epochs
        if kind == "width":
            assert len(b["epochs"]) == expected_epochs
    splits = [read_json(p / "data_split.json") for p in (run, baseline)]
    equal = {
        k: [Path(p).name for p in splits[0][k]] == [Path(p).name for p in splits[1][k]]
        for k in ("train", "validation")
    }
    assert all(equal.values()), "Ordered data splits differ"
    recipe = [
        "learning_rate",
        "weight_decay",
        "betas",
        "epsilon",
        "gradient_clip_global_l2",
        "schedule",
        "warmup_updates",
        "total_optimizer_updates",
        "epochs",
        "batch_size",
        "seed",
        "train_positions",
        "validation_positions",
        "probe_positions",
    ]
    if kind == "joint":
        recipe.insert(0, "parameter_count")
    elif kind == "width":
        recipe.insert(0, "optimizer")
        recipe.append("training_objectives")
        for key, value in a["config"]["model_config"].items():
            if key not in ("channels", "hidden_size"):
                assert value == b["config"]["model_config"][key], key
    else:
        raise ValueError("Comparison kind must be joint or width")
    assert all((a["config"][k] == b["config"][k] for k in recipe)), (
        "Training recipes differ"
    )
    result = dict(
        run=run.name,
        status=a["status"],
        best_epoch=a["best_epoch"],
        matched_recipe_keys=recipe,
        config=a["config"],
        best=summarize_epoch(a["epochs"][a["best_epoch"] - 1]),
        final=summarize_epoch(a["epochs"][-1]),
        best_outcome_epoch=min(
            a["epochs"], key=lambda e: e["validation"]["outcome"]["mse"]
        )["epoch"],
    )
    if kind == "joint":
        result.update(
            baseline_best_epoch=b["best_epoch"],
            ordered_split_filenames_equal=equal,
            wall_seconds=a["wall_seconds"],
            baseline_wall_seconds=b["wall_seconds"],
            baseline_best=summarize_epoch(b["epochs"][b["best_epoch"] - 1]),
            curves={
                "joint": [summarize_epoch(e) for e in a["epochs"]],
                "move_only": [summarize_epoch(e) for e in b["epochs"]],
            },
        )
        if comparison_epoch is not None:
            result[f"baseline_epoch{comparison_epoch}"] = summarize_epoch(
                b["epochs"][comparison_epoch - 1]
            )
    else:
        result.update(
            medium_run=baseline.name,
            split_filenames_equal=equal,
            medium_config=b["config"],
            medium_best_epoch=b["best_epoch"],
            medium_best=summarize_epoch(b["epochs"][b["best_epoch"] - 1]),
            medium_final=summarize_epoch(b["epochs"][-1]),
            curves={
                "wide": [summarize_epoch(e) for e in a["epochs"]],
                "medium": [summarize_epoch(e) for e in b["epochs"]],
            },
            reported_wall_seconds=a["wall_seconds"],
            sum_epoch_seconds=sum(
                (
                    sum(
                        (
                            e.get(k, 0)
                            for k in (
                                "train_seconds",
                                "validation_seconds",
                                "diagnostics_seconds",
                            )
                        )
                    )
                    for e in a["epochs"]
                )
            ),
        )
    torch.set_num_threads(1)
    result["checkpoint_checks"] = {}
    for name in ("best_policy.pt", "last_policy.pt", "final_policy.pt"):
        path = run / name
        saved = torch.load(path, map_location="cpu", weights_only=True)
        epoch = (
            (expected_best if expected_best is not None else a["best_epoch"])
            if name == "best_policy.pt"
            else len(a["epochs"])
        )
        assert saved["epoch"] == epoch
        assert (
            saved["value_pretrained"] and saved["model_config"]["outcome_supervision"]
        )
        if expected_model:
            assert all(
                (saved["model_config"][k] == v for (k, v) in expected_model.items())
            )
        assert all(
            (
                torch.isfinite(v).all().item()
                for v in saved["state_dict"].values()
                if v.is_floating_point()
            )
        )
        result["checkpoint_checks"][name] = dict(
            epoch=epoch,
            finite=True,
            value_pretrained=saved["value_pretrained"],
            sha256=sha256(path),
        )
    write_json(output / "comparison.json", result)
    if kind == "joint":
        plot_joint_pretraining(a, b, result, output)
    else:
        plot_width_pretraining(a, b, result, output)
    print("Verified matched splits, recipes and finite checkpoints:", output)
    return result


def reproduce_pretraining(kind):
    if kind == "joint":
        run = ROOT / "out/experiments/boosted-outcome-cnn-28094904"
        baseline = ROOT / "out/experiments/boosted-cnn-28018186"
        return compare_pretraining(
            kind,
            run,
            baseline,
            run / "analysis",
            expected_epochs=50,
            expected_best=43,
            comparison_epoch=43,
        )
    run = ROOT / "out/experiments/boosted-outcome-wide-cnn-28107503"
    baseline = ROOT / "out/experiments/boosted-outcome-cnn-28094904"
    return compare_pretraining(
        kind,
        run,
        baseline,
        run / "analysis",
        expected_epochs=50,
        expected_model={"channels": 64, "hidden_size": 256},
    )


def plot_joint_pretraining(a, b, result, OUT):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    (fig, axs) = plt.subplots(3, 3, figsize=(16, 12))
    for label, m in [("Joint", a), ("Move-only", b)]:
        es = m["epochs"]
        xs = [e["epoch"] for e in es]
        axs[0, 0].plot(xs, [e["validation"]["loss"] for e in es], label=label)
        axs[0, 1].plot(
            xs, [100 * e["validation"]["top1"] for e in es], label=label + " full raw"
        )
        axs[0, 1].plot(
            xs,
            [
                100 * e["validation"]["policy_probes"]["legal_moves"]["legal_top1"]
                for e in es
            ],
            ls="--",
            alpha=0.6,
            label=label + " legal probe",
        )
        compact = result["curves"]["joint" if label == "Joint" else "move_only"]
        axs[1, 1].plot(
            xs,
            [100 * e["activations"]["encoder.6"]["top1_share"] for e in compact],
            label=label,
        )
        axs[1, 2].plot(
            xs, [e["activations"]["encoder.6"]["std"] for e in compact], label=label
        )
        for key, style in [("median", "-"), ("p95", "--")]:
            axs[2, 0].plot(
                xs,
                [e["train"]["gradient_global_l2"]["pre_clip"][key] for e in es],
                ls=style,
                label=label + " " + key,
            )
        axs[2, 1].plot(
            xs,
            [e["train"]["gradient_global_l2"]["pre_clip"]["max"] for e in es],
            label=label,
        )
    xs = [e["epoch"] for e in a["epochs"]]
    for split in ["train", "validation"]:
        es = [e[split]["outcome"] for e in a["epochs"]]
        axs[0, 2].plot(xs, [e["rmse"] for e in es], label=split)
        axs[1, 0].plot(xs, [e["explained_variance"] for e in es], label=split)
        axs[2, 2].plot(xs, [100 * e["win_loss_accuracy"] for e in es], label=split)
    axs[0, 2].axhline(
        a["epochs"][-1]["validation"]["outcome"]["training_mean_constant_mse"] ** 0.5,
        ls=":",
        color="gray",
        label="Train-mean constant, validation",
    )
    axs[2, 1].set_yscale("log")
    for ax, title in zip(
        axs.flat,
        [
            "Full-validation move CE",
            "Move accuracy (%)",
            "Historical outcome RMSE",
            "Historical outcome EV",
            "Largest dense-unit activity share (%)",
            "Dense activation standard deviation",
            "Global pre-clip gradient L2",
            "Largest global gradient per epoch",
            "Historical win/loss accuracy (%)",
        ],
    ):
        ax.set(title=title, xlabel="Epoch")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.2)
    fig.suptitle(
        "Same 32/128 boosted architecture and data: joint outcome supervision vs move-only"
    )
    fig.tight_layout()
    fig.savefig(OUT / "joint-vs-move-only.png", dpi=140)
    plt.close(fig)


def plot_width_pretraining(a, b, result, OUT):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    (fig, axs) = plt.subplots(3, 3, figsize=(16, 12))
    for label, data in [("wide", a), ("medium", b)]:
        es = data["epochs"]
        xs = [e["epoch"] for e in es]
        compact = result["curves"][label]
        series = [
            ([e["validation"]["loss"] for e in es], "Move validation CE"),
            (
                [100 * e["validation"]["top1"] for e in es],
                "Full-validation move accuracy (%)",
            ),
            (
                [
                    100 * e["validation"]["policy_probes"]["legal_moves"]["legal_top1"]
                    for e in es
                ],
                "Legal probe accuracy (%)",
            ),
            (
                [e["validation"]["outcome"]["rmse"] for e in es],
                "Historical outcome RMSE",
            ),
            (
                [e["validation"]["outcome"]["explained_variance"] for e in es],
                "Historical outcome EV",
            ),
            (
                [100 * e["activations"]["encoder.6"]["top1_share"] for e in compact],
                "Largest dense activity share (%)",
            ),
            (
                [e["train"]["gradient_global_l2"]["pre_clip"]["median"] for e in es],
                "Median pre-clip gradient",
            ),
            (
                [e["train"]["gradient_global_l2"]["pre_clip"]["max"] for e in es],
                "Max pre-clip gradient",
            ),
            (
                [e["activations"]["encoder.6"]["std"] for e in compact],
                "Dense activation standard deviation",
            ),
        ]
        for ax, (ys, title) in zip(axs.flat, series):
            ax.plot(xs, ys, label=label)
            ax.set(title=title, xlabel="Epoch")
            ax.grid(alpha=0.2)
            ax.legend()
    axs[2, 1].set_yscale("log")
    fig.suptitle("Joint move/outcome pretraining: wide64/256 versus medium32/128")
    fig.tight_layout()
    fig.savefig(OUT / "wide-vs-medium.png", dpi=140)
    plt.close(fig)


def analyze_boosted_snapshot():
    import hashlib
    import json
    from pathlib import Path

    import matplotlib
    import numpy as np
    import torch

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from rl.policy import load_policy
    from training.diagnostics import PolicyProbes

    B = ROOT / "out/experiments/boosted-cnn-28018186"
    R = ROOT / "out/experiments/residual-medium-27890681"
    OUT = B / "completed-run-analysis"
    OUT.mkdir(exist_ok=True)
    b = json.load(open(B / "metrics.json"))
    r = json.load(open(R / "metrics.json"))
    splits = [json.load(open(p / "data_split.json")) for p in (B, R)]
    equal = {
        k: [Path(x).name for x in splits[0][k]] == [Path(x).name for x in splits[1][k]]
        for k in ("train", "validation")
    }
    keys = [
        "optimizer",
        "learning_rate",
        "weight_decay",
        "betas",
        "epsilon",
        "gradient_clip_global_l2",
        "schedule",
        "warmup_updates",
        "total_optimizer_updates",
        "epochs",
        "batch_size",
        "seed",
        "train_games",
        "validation_games",
        "train_positions",
        "validation_positions",
        "probe_positions",
    ]
    matching = {k: b["config"][k] == r["config"][k] for k in keys}

    def activation(s):
        vals = np.array([v["mean_absolute"] for v in s["per_channel"]])
        return {
            k: s[k]
            for k in (
                "mean",
                "std",
                "zero_fraction",
                "dormant_fraction",
                "nonfinite_count",
            )
        } | {
            "top1_activity_share": float(vals.max() / vals.sum()),
            "top4_activity_share": float(np.sort(vals)[-4:].sum() / vals.sum()),
            "largest_channel": int(vals.argmax()),
            "largest_channel_stats": s["per_channel"][int(vals.argmax())],
        }

    def epoch(e):
        return {
            "epoch": e["epoch"],
            "lr": e["learning_rates"],
            "train_loss": e["train"]["loss"],
            "validation": {
                k: e["validation"][k] for k in ("loss", "top1", "top5", "positions")
            },
            "legal": e["validation"]["policy_probes"]["legal_moves"],
            "gradient_global": e["train"]["gradient_global_l2"],
            "activations": {
                k: activation(e["validation"]["activation_stats"][k])
                for k in (
                    "encoder.1",
                    "encoder.2.0.relu2",
                    "encoder.2.1.relu2",
                    "encoder.2.2.relu2",
                    "encoder.6",
                )
            },
            "layer_gradients": e["train"]["gradient_l2"],
            "update_ratios": e["train"]["update_to_weight"],
        }

    result = {
        "scope": "Completed 50-epoch boosted training run",
        "boosted_status": b["status"],
        "completed_epochs": len(b["epochs"]),
        "planned_epochs": b["config"]["epochs"],
        "ordered_split_filenames_equal": equal,
        "matching_recipe": matching,
        "boosted_parameter_count": b["config"]["parameter_count"],
        "residual_parameter_count": r["config"]["parameter_count"],
        "boosted_best": epoch(b["epochs"][b["best_epoch"] - 1]),
        "boosted_latest": epoch(b["epochs"][-1]),
        "residual_best": epoch(r["epochs"][r["best_epoch"] - 1]),
        "residual_epoch48": epoch(r["epochs"][47]),
        "curves": {
            "boosted": [epoch(e) for e in b["epochs"]],
            "residual": [epoch(e) for e in r["epochs"]],
        },
    }
    (OUT / "snapshot-analysis.json").write_text(json.dumps(result, indent=2))
    print("Splits", equal, "recipe", all(matching.values()), flush=True)
    print("gradient schema", result["boosted_latest"]["gradient_global"], flush=True)
    torch.set_num_threads(2)
    (model, saved) = load_policy(B / "best_policy.pt")
    result["checkpoint_checks"] = {}
    for name in ("best_policy.pt", "last_policy.pt"):
        ck = (
            saved
            if name == "best_policy.pt"
            else torch.load(B / name, map_location="cpu", weights_only=True)
        )
        result["checkpoint_checks"][name] = {
            "epoch": ck.get("epoch"),
            "finite": all(
                (
                    torch.isfinite(v).all().item()
                    for v in ck["state_dict"].values()
                    if v.is_floating_point()
                )
            ),
            "sha256": hashlib.sha256((B / name).read_bytes()).hexdigest(),
        }
    col = model.policy.weight[:, 72].detach()
    result["dominant_unit_policy_column"] = {
        "mean": col.mean().item(),
        "std_across_actions": col.std().item(),
        "other_columns_median_std": model.policy.weight.detach().std(0).median().item(),
    }
    paths = [ROOT / "game_data" / Path(x).name for x in splits[0]["validation"]]
    print("Building fixed 8192-position probe", flush=True)
    probes = PolicyProbes(paths, 8192, boosted=True)
    print("Evaluating intact selected best", flush=True)
    result["functional_probe"] = {
        "positions": probes.positions,
        "intact": probes.evaluate(model, "cpu"),
    }

    def remove_unit(module, inputs, output):
        value = output.clone()
        value[:, 72] = 0
        return value

    handle = model.encoder[6].register_forward_hook(remove_unit)
    print("Evaluating with dense channel72 zeroed (inference only)", flush=True)
    try:
        result["functional_probe"]["zero_dense_channel72"] = probes.evaluate(
            model, "cpu"
        )
    finally:
        handle.remove()
    (OUT / "snapshot-analysis.json").write_text(json.dumps(result, indent=2))
    print("Functional probe", result["functional_probe"], flush=True)
    (fig, axes) = plt.subplots(2, 3, figsize=(16, 9))
    for label, m in [("boosted", b), ("residual", r)]:
        es = m["epochs"]
        x = [e["epoch"] for e in es]
        axes[0, 0].plot(
            x, [e["validation"]["loss"] for e in es], label=label + " validation"
        )
        axes[0, 0].plot(
            x,
            [e["train"]["loss"] for e in es],
            ls="--",
            alpha=0.5,
            label=label + " train",
        )
        axes[0, 1].plot(
            x,
            [100 * e["validation"]["top1"] for e in es],
            label=label + " full validation",
        )
        axes[0, 1].plot(
            x,
            [
                100 * e["validation"]["policy_probes"]["legal_moves"]["legal_top1"]
                for e in es
            ],
            ls="--",
            label=label + " legal probe",
        )
        for stat in ("median", "p95"):
            axes[0, 2].plot(
                x,
                [e["train"]["gradient_global_l2"]["pre_clip"][stat] for e in es],
                ls="-" if stat == "median" else "--",
                label=label + " " + stat,
            )
        axes[1, 0].plot(
            x,
            [e["train"]["gradient_global_l2"]["pre_clip"]["max"] for e in es],
            label=label,
        )
        for key, title, ax in [
            (
                "encoder.2.2.relu2",
                "Largest final-trunk channel activity share",
                axes[1, 1],
            ),
            ("encoder.6", "Largest dense channel activity share", axes[1, 2]),
        ]:
            ax.plot(
                x,
                [
                    100
                    * activation(e["validation"]["activation_stats"][key])[
                        "top1_activity_share"
                    ]
                    for e in es
                ],
                label=label,
            )
    for ax, title in zip(
        axes.flat,
        [
            "Cross entropy",
            "Move prediction accuracy (%)",
            "Global gradient L2 before clipping",
            "Maximum global gradient per epoch",
            "Largest final-trunk channel activity share (%)",
            "Largest dense channel activity share (%)",
        ],
    ):
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    axes[0, 2].axhline(5, color="gray", ls=":")
    axes[1, 0].set_yscale("log")
    fig.suptitle("Boosted CNN and residual baseline: completed 50 epochs each")
    fig.tight_layout()
    fig.savefig(OUT / "training-comparison.png", dpi=150)
    plt.close(fig)
    print("Saved", OUT, flush=True)
