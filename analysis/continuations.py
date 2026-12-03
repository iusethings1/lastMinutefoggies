"""Integrity checks and plots for retained PPO continuation experiments."""

from .io import ROOT


def analyze_pair_continuation():
    import hashlib
    import json
    from pathlib import Path

    import torch

    from .ppo import window

    def main():
        result = {}
        for p in sorted((ROOT / "out/rl").glob("*/policy.pt")):
            s = torch.load(p, map_location="cpu", weights_only=True)
            log = s["training_log"]
            rows = log["updates"]
            assert (
                s["update"] == 2200
                and log["status"] == "completed"
                and (len(rows) == 2200)
            )
            assert list(p.parent.glob("*.pt")) == [p]
            assert all((torch.isfinite(v).all() for v in s["state_dict"].values()))
            assert all(
                (
                    torch.isfinite(v).all()
                    for v in s["best_policy"]["state_dict"].values()
                )
            )
            assert all((r["ppo"]["gae_lambda"] == 1 for r in rows[1200:]))
            src = Path(s["source_checkpoint"])
            src = src if src.is_absolute() else ROOT / src
            digest = hashlib.sha256(src.read_bytes()).hexdigest()
            assert digest == log["source_sha256"]
            old = json.loads(
                (ROOT / "out/rl/paired-lambda1-1200-analysis.json").read_text()
            )[p.parent.name]
            result[p.parent.name] = dict(
                completed=2200,
                status=log["status"],
                settings=s["settings"],
                checkpoint_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                original_source_sha256=digest,
                finite_latest_and_best=True,
                canonical_model_files=1,
                best_update=s["best_policy"]["update"],
                wall_seconds=log["wall_seconds"],
                phase=window(rows[1200:]),
                previous50=window(rows[1150:1200]),
                first50=window(rows[1200:1250]),
                last50=window(rows[-50:]),
                last200=window(rows[-200:]),
                chunks100=[
                    dict(
                        end_update=1300 + i * 100,
                        **window(rows[1200 + i * 100 : 1300 + i * 100]),
                    )
                    for i in range(10)
                ],
                evaluations=log["evaluations"],
                features1200=next(
                    (x for x in log["activation_diagnostics"] if x["update"] == 1200)
                ),
                features2200=log["activation_diagnostics"][-1],
                prior1200_best=old["best_eval"],
                recipe_changes=log.get("recipe_changes", []),
            )
        path = ROOT / "out/rl/paired-lambda1-2200-analysis.json"
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        for name, x in result.items():
            print(
                name,
                "phase",
                x["phase"]["wins"],
                x["phase"]["losses"],
                x["phase"]["draws"],
                "best",
                x["best_update"],
                "last50",
                x["last50"]["value_fit"]["monte_carlo_before"],
            )

    main()


def analyze_wide_continuation():
    import json
    from pathlib import Path

    import matplotlib
    import numpy as np
    import torch

    from .io import read_json as read
    from .io import sha256 as sha
    from .ppo import extended_window as summary
    from .ppo import game_summary, pooled

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BASE = ROOT / "out/experiments/boosted-outcome-wide-ppo-updates401-5400-cluster"
    OUT = BASE / "analysis"
    OUT.mkdir(exist_ok=True)
    POLICY = ROOT / "out/rl/boosted-outcome-cnn-c64-h256-68076ee2fe/policy.pt"
    OLD = (
        ROOT
        / "out/experiments/boosted-outcome-wide-cnn-ppo-400-balanced-frozen-opponents"
    )

    def main():
        torch.set_num_threads(1)
        meta = read(BASE / "pipeline.json")
        log = read(POLICY.parent / "metrics.json")
        before = read(BASE / "update400-metrics.json")
        prior = read(OLD / "analysis.json")
        saved = torch.load(POLICY, map_location="cpu", weights_only=True)
        assert (
            meta["status"] == log["status"] == "completed" and saved["update"] == 5400
        )
        rows = log["updates"]
        assert [r["update"] for r in rows] == list(range(1, 5401))
        assert saved["training_log"] == log
        assert before["updates"] == rows[:400]
        assert prior["checkpoint_sha256"] == meta["starting_checkpoint_sha256"]
        assert (
            len(list(POLICY.parent.glob("*.pt"))) == 1
            and saved["best_policy"]["update"] == 4800
        )
        finite = {}
        for name, state in [
            ("latest", saved["state_dict"]),
            ("best", saved["best_policy"]["state_dict"]),
        ]:
            finite[name] = all(
                (
                    torch.isfinite(v).all().item()
                    for v in state.values()
                    if v.is_floating_point()
                )
            )
            assert finite[name]
        source = (
            ROOT / "out/experiments/boosted-outcome-wide-cnn-28107503/best_policy.pt"
        )
        assert sha(source) == meta["source_sha256"] == log["source_sha256"]
        original = torch.load(source, map_location="cpu", weights_only=True)
        bn = [
            k
            for k in original["state_dict"]
            if any(
                (x in k for x in ["running_mean", "running_var", "num_batches_tracked"])
            )
        ]
        bn_fixed = {
            name: all((torch.equal(original["state_dict"][k], state[k]) for k in bn))
            for (name, state) in [
                ("latest", saved["state_dict"]),
                ("best", saved["best_policy"]["state_dict"]),
            ]
        }
        assert all(bn_fixed.values())
        for name, h in meta["frozen_hashes"].items():
            assert sha(OLD / "frozen-opponents" / name) == h
        protected = [
            "games_per_update",
            "max_plies",
            "base_time",
            "increment",
            "eval_every",
            "eval_games",
            "eval_seed",
            "seed",
            "gamma",
            "gae_lambda",
            "learning_rate",
            "value_learning_rate",
            "epochs",
            "minibatch_size",
            "clip_ratio",
            "value_coefficient",
            "entropy_coefficient",
            "max_grad_norm",
            "target_kl",
            "temperature",
        ]
        assert all((before["settings"][k] == log["settings"][k] for k in protected))
        for r in rows[400:]:
            p = r["ppo"]
            games = r["rollout"]["games"]
            assert len(games) == 16 and p["gae_lambda"] == 1 and (p["gamma"] == 0.99)
            cfg = p["config"]
            assert cfg == rows[399]["ppo"]["config"]
            for opp in meta["frozen_hashes"]:
                gs = [g for g in games if Path(g["opponent"]).name == opp]
                assert len(gs) == 8 and sum((g["color"] == "white" for g in gs)) == 4
            s = game_summary(games)
            assert all(
                (s[k] == r["rollout"][k] for k in ["wins", "losses", "draws", "score"])
            )
        assert rows[-1]["rollout"]["cumulative_games"] == 86400 and rows[-1]["rollout"][
            "cumulative_decisions"
        ] == sum((r["ppo"]["transitions"] for r in rows))
        benches = {
            "imitation": prior["benchmarks"]["before"],
            "latest400": prior["benchmarks"]["latest"],
            "best320": prior["benchmarks"]["best"],
            "latest5400": read(BASE / "latest5400-benchmark.json"),
            "best4800": read(BASE / "selected-best-benchmark.json"),
        }
        for name, b in benches.items():
            assert (
                b["games"] == 100 and (b["wins"] + 0.5 * b["draws"]) / 100 == b["score"]
            )
            assert b["seed"] == 572940
            for opp, g in b["opponents"].items():
                assert (
                    Path(opp).name in meta["frozen_hashes"]
                    and g["games"] == 50
                    and (g["failures"] == 0)
                )
                assert all(
                    (sum(g["by_color"][c].values()) == 25 for c in ["white", "black"])
                )
            outcomes = np.array(
                [1.0] * b["wins"] + [0.0] * b["losses"] + [0.5] * b["draws"]
            )
            se = float(outcomes.std(ddof=1) / 10)
            b["descriptive_game_interval95"] = [
                max(0, b["score"] - 1.96 * se),
                min(1, b["score"] + 1.96 * se),
            ]
            b["pooled_value"] = pooled(
                [g["value_monte_carlo"] for g in b["opponents"].values()]
            )
        phase = summary(rows[400:])
        old = summary(rows[:400])
        windows = {
            name: summary(selected)
            for (name, selected) in [
                ("pre400_last50", rows[350:400]),
                ("first10", rows[400:410]),
                ("first50", rows[400:450]),
                ("first500", rows[400:900]),
                ("last50", rows[-50:]),
                ("last500", rows[-500:]),
                ("last1000", rows[-1000:]),
            ]
        }
        chunks = [
            dict(end_update=end, **summary(rows[end - 100 : end]))
            for end in range(100, 5401, 100)
        ]
        groups = [
            {k: g[k] for k in ["lr", "betas", "eps", "weight_decay"]}
            for g in saved["optimizer_state_dict"]["param_groups"]
        ]
        assert (
            groups[0]["lr"] == 1e-05
            and groups[1]["lr"] == 0.001
            and all(
                (
                    g["weight_decay"] == 0
                    and g["eps"] == 1e-05
                    and (g["betas"] == (0.9, 0.999))
                    for g in groups
                )
            )
        )
        selections = log["evaluations"]
        assert max(selections, key=lambda e: e["mean_score"])["update"] == 4800
        oldtime = before["wall_seconds"]
        phasetime = log["wall_seconds"] - oldtime
        timing = dict(
            old_cpu_wall_seconds=oldtime,
            continuation_training_wall_seconds=phasetime,
            continuation_update_seconds=phasetime / 5000,
            old_cpu_update_seconds=oldtime / 400,
            speedup_update=oldtime / 400 / (phasetime / 5000),
            rollout_seconds=phase["rollout_seconds"],
            optimization_seconds=phase["optimization_seconds"],
            unattributed_seconds=phasetime
            - phase["rollout_seconds"]
            - phase["optimization_seconds"],
            pipeline_session_elapsed_seconds=meta["finished_unix"]
            - meta["sessions"][0]["started_unix"],
        )
        tournament = ROOT / "out/experiments/top-policies-round-robin-20261107"
        manifest = read(tournament / "manifest.json")
        retained = []
        entries = (
            manifest["policies"]
            if "policies" in manifest
            else manifest.get("entries", manifest.get("roster", []))
        )
        if isinstance(entries, dict):
            entries = list(entries.values())
        for entry in entries:
            if entry.get("label") in [
                "Wide outcome boosted best320",
                "Wide outcome boosted latest400",
            ]:
                rel = entry.get("snapshot") or entry.get("snapshot_path")
                p = tournament / rel
                t = torch.load(p, map_location="cpu", weights_only=True)
                retained.append(
                    dict(
                        label=entry["label"],
                        path=str(p.relative_to(ROOT)),
                        update=t.get("update"),
                        sha256=sha(p),
                        manifest_entry=entry,
                    )
                )
        common_probe = compare_probe(saved, retained)
        result = dict(
            common_probe_comparison=common_probe,
            status="completed",
            latest_update=5400,
            best_update=4800,
            initial_update=400,
            additional_updates=5000,
            checkpoints=dict(
                canonical_sha256=sha(POLICY),
                source_sha256=sha(source),
                finite=finite,
                BN_buffers_fixed=bn_fixed,
                one_canonical_file=True,
                historical_prefix_unchanged=True,
                starting_checkpoint_matches_prior_analysis=True,
                source_and_frozen_hashes_verified=True,
                retained_old_actors=retained,
            ),
            config=log["settings"],
            optimizer_parameter_groups=groups,
            model_config=saved["model_config"],
            parameter_count=log["parameter_count"],
            phase=phase,
            first400=old,
            windows=windows,
            chunks100=chunks,
            benchmarks=benches,
            timing=timing,
            initial_features=next(
                (d for d in log["activation_diagnostics"] if d["update"] == 400)
            ),
            final_features=log["activation_diagnostics"][-1],
            selection_evaluations=selections,
            best_selection_score=saved["best_score"],
            latest_selection_score=selections[-1]["mean_score"],
        )
        (OUT / "analysis.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
        plot(result)
        print(
            json.dumps(
                {
                    k: result[k]
                    for k in [
                        "latest_update",
                        "best_update",
                        "timing",
                        "optimizer_parameter_groups",
                    ]
                },
                indent=2,
            )
        )
        for name, w in [("phase", phase), *windows.items()]:
            print(
                name,
                json.dumps(
                    {
                        k: w[k]
                        for k in [
                            "score",
                            "reward",
                            "games",
                            "decisions",
                            "optimizer_steps",
                            "seven_ply_black_wins",
                            "kl_max",
                            "kl_early_stop_updates",
                            "gradient_clip_fraction",
                            "gradient_max",
                            "critic_pooled",
                        ]
                    }
                ),
            )

    def compare_probe(saved, retained):
        from torch.utils.data import DataLoader, TensorDataset

        from rl.policy import load_policy
        from training.diagnostics import final_histograms

        probe_path = POLICY.parent / "diagnostics/probe-tokens.pt"
        tokens = torch.load(probe_path, map_location="cpu", weights_only=True)
        result = dict(
            probe_sha256=sha(probe_path),
            positions=len(tokens),
            definition="Current downloaded diagnostic probe; not held-out validation. Recomputed all actors on this same probe/CPU to avoid unverified cross-machine probe continuity.",
            actors={},
        )
        older = next((m for m in retained if m["update"] == 400))
        for label, path, best in [
            ("latest400", ROOT / older["path"], False),
            ("latest5400", POLICY, False),
            ("best4800", POLICY, True),
        ]:
            (model, _) = load_policy(path, device="cpu", best=best)
            loader = DataLoader(
                TensorDataset(
                    tokens[:, None], torch.zeros(len(tokens), 1, dtype=torch.long)
                ),
                batch_size=64,
                shuffle=False,
                generator=torch.Generator().manual_seed(7980),
            )
            with torch.random.fork_rng(devices=[]):
                report = final_histograms(
                    model,
                    loader,
                    "cpu",
                    max_observations=len(tokens),
                    max_values_per_layer=50000,
                    seed=7980,
                )
            (OUT / (label + "-common-probe.json")).write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n"
            )
            features = {}
            for name, stats in report["activation_stats"].items():
                if name not in [
                    "encoder.1",
                    "encoder.2.2.relu2",
                    "encoder.6",
                    "policy",
                    "value",
                ]:
                    continue
                mass = sorted(
                    [c["mean_absolute"] for c in stats.get("per_channel", [])],
                    reverse=True,
                )
                total = sum(mass)
                features[name] = {
                    k: stats[k]
                    for k in [
                        "mean",
                        "std",
                        "zero_fraction",
                        "dormant_fraction",
                        "nonfinite_count",
                    ]
                    if k in stats
                }
                features[name]["top1_share"] = mass[0] / total if total else None
                features[name]["top4_share"] = sum(mass[:4]) / total if total else None
            result["actors"][label] = features
        return result

    def plot(a):
        chunks = a["chunks100"]
        xs = [x["end_update"] for x in chunks]
        (fig, axs) = plt.subplots(2, 2, figsize=(13, 8.5))
        ax = axs[0, 0]
        ax.plot(
            xs,
            [100 * x["score"] for x in chunks],
            label="Fresh training games:100-update blocks",
        )
        es = a["selection_evaluations"]
        ax.plot(
            [x["update"] for x in es],
            [100 * x["mean_score"] for x in es],
            alpha=0.3,
            label="Fixed-seed selector:40games",
        )
        for key, marker, color in [
            ("latest400", "o", "gray"),
            ("best4800", "D", "tab:green"),
            ("latest5400", "s", "tab:red"),
        ]:
            b = a["benchmarks"][key]
            ax.scatter(
                [b["selected_update"]],
                [100 * b["score"]],
                marker=marker,
                color=color,
                s=65,
                label=f"{key}:100games",
            )
        ax.set(
            title="Playing score versus the same frozen opponents", ylabel="Score (%)"
        )
        ax.legend(fontsize=7)
        ax = axs[0, 1]
        for mode, label in [
            ("monte_carlo_before", "Fresh rollout before fitting"),
            ("monte_carlo_after", "Same rollout after fitting"),
        ]:
            ax.plot(xs, [x["critic_pooled"][mode]["rmse"] for x in chunks], label=label)
        ax.set(
            title="Critic error against discounted terminal returns",
            ylabel="Decision-weighted RMSE",
        )
        ax.legend(fontsize=8)
        ax = axs[1, 0]
        ax.plot(
            xs,
            [
                x["value_fit"]["monte_carlo_before"]["mean_update_explained_variance"]
                for x in chunks
            ],
            label="Mean per-update EV",
        )
        ax.plot(
            xs,
            [
                x["critic_pooled"]["monte_carlo_before"]["pooled_explained_variance"]
                for x in chunks
            ],
            label="Pooled EV from moments",
            alpha=0.65,
        )
        ax.axhline(0, color="gray", lw=0.7)
        ax.set(title="Fresh critic signal stays modest", ylabel="Explained variance")
        ax.legend(fontsize=8)
        ax = axs[1, 1]
        ax.plot(xs, [x["ppo"]["endpoint_kl"] for x in chunks], label="Mean endpoint KL")
        ax.set(title="Policy update size and remaining stochasticity", ylabel="KL")
        right = ax.twinx()
        right.plot(
            xs,
            [x["ppo"]["endpoint_entropy"] for x in chunks],
            color="tab:orange",
            label="Entropy",
        )
        right.set_ylabel("Entropy (nats)")
        ax.legend(loc="upper left", fontsize=8)
        right.legend(loc="upper right", fontsize=8)
        for ax in axs.flat:
            ax.axvline(400, color="black", ls="--", lw=0.9)
            ax.set_xlabel("Total PPO updates")
            ax.grid(alpha=0.2)
        fig.suptitle(
            "Wide outcome CNN:400 CPU updates +5000 CUDA continuation updates\nFixed full-latest2200/residual-best1200 mixture; one training trajectory"
        )
        fig.tight_layout()
        fig.savefig(OUT / "scale-continuation.png", dpi=150)
        plt.close(fig)
        (fig, axs) = plt.subplots(1, 3, figsize=(14, 4.5))
        names = ["latest400", "best320", "latest5400", "best4800"]
        x = np.arange(4)
        for offset, opp in [
            (-0.18, "full-latest2200.pt"),
            (0.18, "residual-best1200.pt"),
        ]:
            ys = [
                100
                * next(
                    (
                        g["score"]
                        for (p, g) in a["benchmarks"][name]["opponents"].items()
                        if Path(p).name == opp
                    )
                )
                for name in names
            ]
            axs[0].bar(x + offset, ys, width=0.36, label=opp.replace(".pt", ""))
        axs[0].set(
            xticks=x,
            xticklabels=names,
            ylabel="Score (%)",
            ylim=(0, 100),
            title="50 games per opponent / actor",
        )
        axs[0].legend(fontsize=7)
        for color in ["white", "black"]:
            axs[1].plot(
                (xs := [z["end_update"] for z in a["chunks100"]]),
                [100 * z["by_color"][color]["score"] for z in a["chunks100"]],
                label=color,
            )
        axs[1].set(
            title="Fresh training score by learner color",
            ylabel="Score (%)",
            xlabel="Total PPO updates",
        )
        axs[1].legend()
        axs[2].plot(
            xs, [100 * z["seven_ply_black_wins"] / z["games"] for z in a["chunks100"]]
        )
        axs[2].set(
            title="Exactly7-ply black wins in training",
            ylabel="Share of all training games (%)",
            xlabel="Total PPO updates",
        )
        for ax in axs:
            ax.grid(axis="y", alpha=0.2)
        fig.tight_layout()
        fig.savefig(OUT / "opponents-and-openings.png", dpi=150)
        plt.close(fig)
        (fig, axs) = plt.subplots(2, 3, figsize=(14, 7))
        for label in ["latest400", "latest5400"]:
            report = read(OUT / (label + "-common-probe.json"))
            for ax, (kind, layer) in zip(
                axs.flat,
                [
                    ("weights", "encoder.0"),
                    ("weights", "encoder.5"),
                    ("weights", "policy"),
                    ("activations", "encoder.1"),
                    ("activations", "encoder.2.2.relu2"),
                    ("activations", "encoder.6"),
                ],
            ):
                h = report[kind][layer]
                counts = np.asarray(h["counts"])
                edges = np.asarray(h["bin_edges"])
                density = counts / counts.sum() / np.diff(edges)
                ax.stairs(density, edges, label=label)
                ax.set(
                    title=f"{kind}: {layer}",
                    xlabel="Value",
                    ylabel="Density (log scale)",
                    yscale="log",
                )
                ax.grid(alpha=0.2)
                ax.legend(fontsize=8)
        fig.suptitle(
            "Retained update400 versus latest5400: weights and same-probe activations\n512 current diagnostic observations; histogram densities are not feature importance"
        )
        fig.tight_layout()
        fig.savefig(OUT / "weights-and-common-probe.png", dpi=150)
        plt.close(fig)

    main()


def analyze_adamw():
    import json
    import math
    import os
    import statistics
    from datetime import datetime
    from pathlib import Path
    from zoneinfo import ZoneInfo

    from .io import read_json as read
    from .io import sha256 as sha
    from .ppo import window

    os.environ.setdefault("MPLCONFIGDIR", "/tmp/fow-matplotlib")
    import torch

    from rl.train_wide_adamw import FROZEN, OUT, RECIPE, SOURCE

    OLD = (
        ROOT
        / "out/experiments/boosted-outcome-wide-cnn-ppo-400-balanced-frozen-opponents"
    )
    OLD_RUN = ROOT / "out/rl/boosted-outcome-cnn-c64-h256-68076ee2fe"

    def pct(x):
        return f"{x:.2%}"

    def counts(r):
        return f"{r['wins']}/{r['losses']}/{r['draws']}"

    def audit_benchmark(data):
        n = data["games"]
        p = data["score"]
        assert n == 100 and abs((data["wins"] + 0.5 * data["draws"]) / n - p) < 1e-12
        assert data["seed"] == 572940
        for name, r in data["opponents"].items():
            assert r["games"] == 50 and (not r["failures"])
            assert all((sum(v.values()) == 25 for v in r["by_color"].values()))
            assert abs((r["wins"] + 0.5 * r["draws"]) / 50 - r["score"]) < 1e-12
        assert all(
            (
                sum((r[k] for r in data["opponents"].values())) == data[k]
                for k in ("wins", "losses", "draws")
            )
        )
        se = math.sqrt(
            (
                data["wins"] * (1 - p) ** 2
                + data["losses"] * p * p
                + data["draws"] * (0.5 - p) ** 2
            )
            / (n * (n - 1))
        )
        return dict(
            data,
            score_standard_error=se,
            score_interval95=[max(0.0, p - 1.96 * se), min(1.0, p + 1.96 * se)],
        )

    def summarize(log):
        rows = log["updates"]
        assert log["status"] == "completed" and len(rows) == 400
        for i, row in enumerate(rows, 1):
            assert row["update"] == i and row["ppo"]["gae_lambda"] == 1
            games = row["rollout"]["games"]
            assert len(games) == 16 and all(
                (g["outcome"] in ("wins", "losses", "draws") for g in games)
            )
            names = {g["opponent"] for g in games}
            assert len(names) == 2
            for name in names:
                selected = [g for g in games if g["opponent"] == name]
                assert (
                    len(selected) == 8
                    and sum((g["color"] == "white" for g in selected)) == 4
                )
            assert all(
                (
                    g["result"] in ("1-0", "0-1", "1/2-1/2")
                    and g["reason"]
                    in ("King capturable", "Threefold repetition", "Move limit reached")
                    for g in games
                )
            )
            for g in games:
                assert (
                    g["reward"]
                    == {"wins": 1.0, "losses": -1.0, "draws": 0.1}[g["outcome"]]
                )
                expected = (
                    "draws"
                    if g["result"] == "1/2-1/2"
                    else "wins"
                    if (g["result"] == "1-0") == (g["color"] == "white")
                    else "losses"
                )
                assert g["outcome"] == expected
        assert rows[-1]["rollout"]["cumulative_games"] == 6400
        out = dict(
            whole=window(rows),
            first50=window(rows[:50]),
            last50=window(rows[-50:]),
            chunks50=[
                dict(end_update=i + 50, **window(rows[i : i + 50]))
                for i in range(0, 400, 50)
            ],
            wall_seconds=log["wall_seconds"],
            device=log["actual_device"],
            torch_version=log["torch_version"],
            evaluations=log["evaluations"],
            initial_features=log["activation_diagnostics"][0],
            final_features=log["activation_diagnostics"][-1],
        )
        out["largest_kl_updates"] = [
            dict(
                update=r["update"],
                **{
                    k: r["ppo"][k]
                    for k in (
                        "endpoint_kl",
                        "approximate_kl",
                        "early_stop_kl",
                        "optimizer_steps",
                        "gradient_global_max",
                    )
                },
            )
            for r in sorted(rows, key=lambda r: -r["ppo"]["endpoint_kl"])[:7]
        ]
        out["endpoint_kl_exceeding_003"] = sum(
            (r["ppo"]["endpoint_kl"] > 0.03 for r in rows)
        )
        out["late_layer_relative_updates"] = {
            name: dict(
                mean=statistics.mean(
                    (r["ppo"]["layer_updates"][name]["relative_l2"] for r in rows[-50:])
                ),
                max=max(
                    (r["ppo"]["layer_updates"][name]["relative_l2"] for r in rows[-50:])
                ),
            )
            for name in ("encoder.0", "encoder.5", "policy", "value")
        }
        return out

    def main():
        torch.set_num_threads(1)
        checkpoint = OUT / "run/policy.pt"
        before_hash = sha(checkpoint)
        s = torch.load(checkpoint, map_location="cpu", weights_only=True)
        source = torch.load(SOURCE, map_location="cpu", weights_only=True)
        meta = read(OUT / "pipeline.json")
        log = read(OUT / "run/metrics.json")
        assert (
            meta["status"] == "completed"
            and meta["last_completed_update"] == s["update"] == 400
        )
        assert (
            log["updates"] == s["training_log"]["updates"]
            and log["evaluations"] == s["training_log"]["evaluations"]
        )
        assert (
            sha(SOURCE) == meta["source_sha256"] == log["source_sha256"]
            and source["epoch"] == 47
        )
        assert all(
            (
                sha(FROZEN / name) == digest
                for (name, digest) in meta["frozen_hashes"].items()
            )
        )
        assert all((s["settings"][k] == v for (k, v) in RECIPE.items()))
        assert all(
            (
                g["lr"] == 1e-05
                and g["weight_decay"] == 0.01
                and (tuple(g["betas"]) == (0.9, 0.999))
                and (g["eps"] == 1e-05)
                for g in s["optimizer_state_dict"]["param_groups"]
            )
        )
        assert (
            s["model_config"] == source["model_config"] and source["value_pretrained"]
        )
        for state in [s["state_dict"], s["best_policy"]["state_dict"]]:
            assert all(
                (
                    torch.isfinite(v).all().item()
                    for v in state.values()
                    if v.is_floating_point()
                )
            )
        bn = [
            k
            for k in source["state_dict"]
            if any(
                (t in k for t in ("running_mean", "running_var", "num_batches_tracked"))
            )
        ]
        assert all(
            (
                torch.equal(source["state_dict"][k], state[k])
                for state in [s["state_dict"], s["best_policy"]["state_dict"]]
                for k in bn
            )
        )
        new = summarize(log)
        old = summarize(read(OLD_RUN / "metrics.json"))
        new_bench = {
            k: audit_benchmark(read(OUT / f))
            for (k, f) in [
                ("before", "before-ppo-benchmark.json"),
                ("latest", "latest400-benchmark.json"),
                ("best", "selected-best-benchmark.json"),
            ]
        }
        old_bench = {
            k: audit_benchmark(read(OLD / f))
            for (k, f) in [
                ("before", "before-ppo-benchmark.json"),
                ("latest", "latest400-benchmark.json"),
                ("best", "selected-best-benchmark.json"),
            ]
        }
        assert all(
            (
                new_bench["before"][k] == old_bench["before"][k]
                for k in ("wins", "losses", "draws", "score")
            )
        )
        assert new_bench["best"]["selected_update"] == s["best_policy"]["update"] == 380
        incumbent = max(log["evaluations"], key=lambda r: r["mean_score"])
        assert incumbent["update"] == 380 and incumbent["mean_score"] == s["best_score"]
        result = dict(
            status="completed",
            checkpoint_sha256=before_hash,
            source_sha256=meta["source_sha256"],
            source_epoch=47,
            model_config=s["model_config"],
            parameter_count=log["parameter_count"],
            settings=s["settings"],
            best_update=380,
            best_selector_score=s["best_score"],
            latest_selector_score=log["evaluations"][-1]["mean_score"],
            source_and_opponent_hashes_verified=True,
            BN_buffers_unchanged=True,
            finite_latest_best=True,
            pipeline_elapsed_seconds=meta["finished_unix"]
            - meta["sessions"][0]["started_unix"],
            finished_new_york=datetime.fromtimestamp(
                meta["finished_unix"], ZoneInfo("America/New_York")
            ).isoformat(),
            adamw=new,
            adam=old,
            adamw_benchmarks=new_bench,
            adam_benchmarks=old_bench,
            comparison_limits="Optimizer, weight decay, value-head LR and CPU/CUDA execution change together; one training trajectory per recipe; repeated fixed evaluation seed.",
            initial_critic=log["critic_initialization"],
            sessions=meta["sessions"],
        )
        (OUT / "analysis.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
        make_plot(result)
        write_report(result)
        assert sha(checkpoint) == before_hash
        print(
            json.dumps(
                {
                    k: result[k]
                    for k in (
                        "best_update",
                        "best_selector_score",
                        "latest_selector_score",
                        "finished_new_york",
                    )
                },
                indent=2,
            )
        )
        print(
            "Latest AdamW / Adam benchmark:",
            new_bench["latest"]["score"],
            old_bench["latest"]["score"],
        )

    def make_plot(d):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        (fig, axes) = plt.subplots(2, 2, figsize=(12, 8.5))
        labels = ["Pre-PPO", "Latest400", "Selected best"]
        for offset, key, label, color in [
            (-0.18, "adam", "Adam; head LR1e-3", "tab:blue"),
            (0.18, "adamw", "AdamW; all LR1e-5", "tab:orange"),
        ]:
            bs = d[key + "_benchmarks"]
            ys = [bs[k]["score"] for k in ("before", "latest", "best")]
            es = [
                1.96 * bs[k]["score_standard_error"]
                for k in ("before", "latest", "best")
            ]
            axes[0, 0].bar(
                [i + offset for i in range(3)],
                ys,
                width=0.35,
                yerr=es,
                label=label,
                color=color,
                capsize=3,
            )
            for i, k in enumerate(("before", "latest", "best")):
                axes[0, 0].text(
                    i + offset,
                    ys[i] + es[i] + 0.015,
                    f"{ys[i]:.1%}\nu{bs[k]['selected_update']}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
            es = d[key]["evaluations"]
            axes[0, 1].plot(
                [r["update"] for r in es],
                [r["mean_score"] for r in es],
                label=label,
                color=color,
            )
            for ax, metric in [
                (axes[1, 0], "rmse"),
                (axes[1, 1], "mean_update_explained_variance"),
            ]:
                rows = d[key]["chunks50"]
                ax.plot(
                    [r["end_update"] for r in rows],
                    [r["value_fit"]["monte_carlo_before"][metric] for r in rows],
                    marker="o",
                    label=label,
                    color=color,
                )
        axes[0, 0].set(
            title="Repeated CPU benchmark: 100 games / actor\nApproximate 95% per-game intervals",
            ylim=(0, 1),
            ylabel="Game score",
        )
        axes[0, 0].set_xticks(range(3))
        axes[0, 0].set_xticklabels(labels)
        axes[0, 1].set(
            title="Checkpoint selector: 40 games / evaluation",
            ylim=(0, 1),
            xlabel="PPO update",
            ylabel="Game score",
        )
        axes[1, 0].set(
            title="Fresh-rollout critic RMSE (50-update blocks)",
            xlabel="PPO update",
            ylabel="Decision-weighted MC RMSE",
        )
        axes[1, 1].set(
            title="Fresh-rollout critic EV (50-update blocks)",
            xlabel="PPO update",
            ylabel="Mean per-update explained variance",
        )
        axes[1, 1].axhline(0, color="gray", lw=0.7)
        for ax in axes.flat:
            ax.legend(fontsize=8)
            ax.grid(alpha=0.2, axis="y")
        fig.suptitle(
            "Wide outcome CNN: combined recipe comparison\nSame source and opponents; optimizer + head LR + decay + execution device differ",
            fontsize=12,
        )
        fig.tight_layout()
        fig.savefig(OUT / "adam-vs-adamw-comparison.png", dpi=160)
        plt.close(fig)

    def write_report(d):
        lines = [
            '<a id="stage-71"></a>',
            "",
            "## 71. Wide outcome PPO: AdamW with one 1e-5 learning rate (2026-11-07; completed)",
            "",
            "This completion supersedes the setup-only status previously recorded here. Downloaded job28261782 completed 400 PPO updates /6400 fresh games. Latest is400; embedded selected best is380, chosen by the40-game selector at71.25%; latest400 scored50% on that selector. Checkpoint, pipeline, metrics and job log agree; stderr is empty. No new training, evaluation games or promotion was performed during this analysis.",
            "",
            "### Verified recipe and comparison scope",
            "",
            "Same selected wide outcome-pretrained epoch47 source (3,372,033 parameters,64/256,three residual blocks, 1819-plane boosted_v1 history) and exactly hashed frozen Full latest2200 /Residual best1200 opponents. Source SHA256: `"
            + d["source_sha256"]
            + "`. AdamW uses1e-5 for encoder/policy and value head, betas(0.9,0.999), epsilon1e-5,decay0.01,no schedule. Historical Adam uses encoder/policy1e-5,head1e-3,no decay. Both use16 games/update,8/opponent and4/color/opponent,gamma0.99,lambda1,4passes,minibatch128,clip0.2, value coefficient0.5 on half-MSE (effective0.25 raw MSE),entropy0.01,gradient clip0.5,target KL0.02 (minibatch stop above0.03),temperature0.9,seed7980,256-ply cap,180+2 clocks. Pretrained critic preserved; dropout disabled; BN buffers verified unchanged in latest and best. Latest/best tensors finite, source/opponent hashes valid, and metrics match the checkpoint training log.",
            "",
            "The new run trained on an NVIDIA L40S with CUDA and4 CPU threads; the old run trained on CPU with1 thread. This changes optimizer,weight decay,head LR and execution together. It is not an isolated AdamW or LR ablation.",
            "",
            "### Repeated before/after benchmark",
            "",
            "100 games per actor,50 per frozen opponent,25 per color/opponent,seed572940,temperature0.9,cap256,CPU1thread. The two pre-PPO benchmarks reproduce44W51L5D /46.5%. Intervals are approximate descriptive95% per-game intervals; they do not capture training-seed variation or provide a paired trajectory test. This seed has been repeatedly examined.",
            "",
            "|Recipe / snapshot|Update|W/L/D|Score|Approx.95% interval|Mean reward|",
            "|---|---:|---|---:|---|---:|",
        ]
        for recipe, label in [("adam", "Adam"), ("adamw", "AdamW")]:
            for key in ("before", "latest", "best"):
                r = d[recipe + "_benchmarks"][key]
                (lo, hi) = r["score_interval95"]
                lines.append(
                    f"|{label} {key}|{r['selected_update']}|{counts(r)}|{pct(r['score'])}|{pct(lo)}–{pct(hi)}|{r['mean_reward']:.4f}|"
                )
        lines += [
            "",
            "|AdamW snapshot|Opponent|W/L/D|Score|MC RMSE|MC MAE|MC EV|Mean plies|",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ]
        for key in ("before", "latest", "best"):
            for name, r in d["adamw_benchmarks"][key]["opponents"].items():
                v = r["value_monte_carlo"]
                lines.append(
                    f"|{key}|{Path(name).stem}|{counts(r)}|{pct(r['score'])}|{v['rmse']:.4f}|{v['mae']:.4f}|{v['explained_variance']:.4f}|{r['mean_plies']:.2f}|"
                )
        lines += [
            "",
            "### Learning and critic diagnostics",
            "",
            "Fresh rollout means predictions before fitting that batch. RMSE/MAE pool decision counts; EV is mean per-update EV. After-fit measurements use the same batch and are not held-out generalization. Different actors visit different state/target distributions.",
            "",
            "|Recipe / window|W/L/D|Training score|Fresh MC RMSE|Fresh MC MAE|Fresh MC EV|After-fit RMSE|Mean endpoint KL|Entropy (nats)|",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for recipe in ("adam", "adamw"):
            for key in ("whole", "first50", "last50"):
                r = d[recipe][key]
                v = r["value_fit"]["monte_carlo_before"]
                post = r["value_fit"]["monte_carlo_after"]
                lines.append(
                    f"|{recipe} {key}|{counts(r)}|{pct(r['score'])}|{v['rmse']:.4f}|{v['mae']:.4f}|{v['mean_update_explained_variance']:.4f}|{post['rmse']:.4f}|{r['ppo']['endpoint_kl']:.5f}|{r['ppo']['endpoint_entropy']:.4f}|"
                )
        lines += [
            "",
            "### Optimization, representation and runtime",
            "",
            "|Metric|Adam|AdamW|",
            "|---|---:|---:|",
        ]
        for label, key in [
            ("Learner decisions", "decisions"),
            ("Optimizer minibatch steps", "optimizer_steps"),
            ("KL early-stop updates", "kl_early_stop_updates"),
            ("Maximum endpoint approximate KL", "kl_max"),
            ("Maximum raw global gradient norm", "gradient_max"),
        ]:
            lines.append(
                f"|{label}|{d['adam']['whole'][key]:.6g}|{d['adamw']['whole'][key]:.6g}|"
            )
        lines += ["|Optimizer steps gradient-clipped|100%|100%|"]
        lines.append(
            f"|Updates with endpoint KL above0.03|{d['adam']['endpoint_kl_exceeding_003']}|{d['adamw']['endpoint_kl_exceeding_003']}|"
        )
        lines += [
            "",
            "Late50 mean per-update relative parameter change (L2 step /pre-step parameter L2):",
            "",
            "|Layer|Adam|AdamW|",
            "|---|---:|---:|",
        ]
        for name in ("encoder.0", "encoder.5", "policy", "value"):
            lines.append(
                f"|{name}|{d['adam']['late_layer_relative_updates'][name]['mean']:.6g}|{d['adamw']['late_layer_relative_updates'][name]['mean']:.6g}|"
            )
        lines += [
            "",
            "The lower head LR is reflected in a much smaller measured value-head step (approximately0.00702→0.0000831 relative L2 per update). Policy-head relative steps are larger (approximately1.07e-6→2.04e-6) despite the unchanged actor LR. Adam preconditioning, gradients and different trajectories make LR alone an incomplete measure of policy movement.",
        ]
        for key in ("adam", "adamw"):
            x = d[key]
            r = x["whole"]
            f = x["final_features"]["features"]
            lines.append(
                f"\n{key}: training wall {x['wall_seconds']:.1f}s ({x['wall_seconds'] / 60:.2f}min); terminations `{json.dumps(r['reasons'])}`; final trunk top1 activity {pct(f['encoder.2.2.relu2']['top1_activity_share'])}; trunk zeros {pct(f['encoder.2.2.relu2']['zero_fraction'])}; dense top1 {pct(f['encoder.6']['top1_activity_share'])}. Feature probes are each run’s own512 first-rollout observations, not a shared held-out input set."
            )
        lines += [
            "",
            f"AdamW pipeline elapsed {d['pipeline_elapsed_seconds']:.1f}s; finished {d['finished_new_york']} (America/New_York). The observed wall-time reduction includes GPU execution and different transition/optimizer counts; it is not an optimizer speed attribution.",
            "",
            "### Key takeaways and next decision",
            "",
            "1. **Latest AdamW is a promising benchmark challenger:**73% (72W26L2D), versus46.5% before PPO (+26.5points) and53.5% Adam latest (+19.5points). It scored78% against full and68% against residual, versus54%/53% for Adam latest. This is evidence on this repeated sample, not proof of general superiority or AdamW causality.",
            "",
            "2. **The selector did not identify the strongest checkpoint on this separate sample.** Selected-best380 scores54% here, below latest73%, despite its selector71.25% versus latest50%. Historical Adam best320 scored60.5%, so the new selected-best does not improve the old selected-best point estimate. Keep best/latest distinct; do not replace either based on this single post-hoc sample.",
            "",
            "3. **Lower critic LR did not establish better value learning.** AdamW first50→last50 fresh RMSE0.7680→0.7785 and EV0.0791→0.0443; Adam last50 RMSE0.7454 /EV0.0958. Latest benchmark EV is−0.0277/full and0.0032/residual. Improved latest game score coexists with weak outcome prediction; these trajectories do not isolate LR effects.",
            "",
            "4. **The new recipe is not uniformly more stable.** AdamW max endpoint KL0.46964 atupdate83 and0.19048 at370 exceed Adam’s0.06061 maximum; update370 did not trigger the minibatch early-stop flag. The stop checks pre-step minibatch KL, whereas endpoint KL is measured after optimization over the whole rollout, so0.03 is not a guaranteed bound. Both runs clip every optimizer step, and activation concentration persists. Finite tensors and continued useful play argue against calling this wholesale collapse, but small LR alone did not control every policy change.",
            "",
            "5. **Next evidence:** a balanced fresh-seed direct comparison of new latest400 versus new best380 and historical Adam best320/latest400, plus repeated frozen-incumbent benchmarks. This is proposed, not run here. For causal optimization conclusions, separately vary optimizer/decay and head LR on matched hardware and budgets. Do not automatically extend training, promote a checkpoint or transplant optimizer state from this analysis.",
            "",
            "### Artifacts",
            "",
            "- [Reproducible analysis](../analysis/continuations.py).",
            "- [Full derived analysis](../out/experiments/boosted-outcome-wide-ppo-adamw-lr1e-5-400/analysis.json).",
            "- [Pipeline and hashes](../out/experiments/boosted-outcome-wide-ppo-adamw-lr1e-5-400/pipeline.json).",
            "- Raw benchmark JSONs and latest/best resumable checkpoint: same experiment directory, `run/policy.pt`.",
            "- Original plots inspected: `run/value_quality.png`, `run/policy_health.png`.",
            "- Job logs: `logs/wide-adamw-28261782.out` /`.err` (empty stderr).",
            "- Operating commands remain in [docs/WIDE_ADAMW.md](../docs/WIDE_ADAMW.md).",
            "",
            "![Adam versus AdamW recipe comparison](../out/experiments/boosted-outcome-wide-ppo-adamw-lr1e-5-400/adam-vs-adamw-comparison.png)",
            "",
        ]
        section = "\n".join(lines).rstrip() + "\n"
        history = ROOT / "docs/RL_EXPERIMENT_HISTORY.md"
        text = history.read_text()
        start = text.index('<a id="stage-71"></a>')
        following = text.find('\n<a id="stage-', start + 1)
        history.write_text(
            text[:start] + section + (text[following:] if following >= 0 else "")
        )
        current = history.read_text()
        if "Completed AdamW wide400 comparison:" not in current:
            current = current.replace(
                "## Current takeaways\n",
                "## Current takeaways\n\nCompleted AdamW wide400 comparison: latest73% versus Adam latest53.5% on the repeated frozen-incumbent benchmark; new selected-best380 scores54%. Critic gains and stability are not established. See [stage71](#stage-71) for the combined-recipe limitations.\n",
                1,
            )
            history.write_text(current)
        (OUT / "analysis-report.md").write_text(
            section.replace("](../out/", "](" + str(ROOT / "out") + "/")
            .replace("](../analysis/", "](" + str(ROOT / "analysis") + "/")
            .replace("](../rl/", "](" + str(ROOT / "rl") + "/")
            .replace("](../docs/", "](" + str(ROOT / "docs") + "/")
        )

    main()
