"""Population accounting, common-opponent comparisons and PSRO diagnostics."""

import collections
import math

import numpy as np

from .io import ROOT


def pool_value(vs):
    n = sum((v["samples"] for v in vs))
    avg = lambda k: sum((v[k] * v["samples"] for v in vs)) / n
    (pm, tm) = (avg("prediction_mean"), avg("target_mean"))
    bias = pm - tm
    mse = avg("mse")
    tv = (
        sum((v["samples"] * (v["target_std"] ** 2 + v["target_mean"] ** 2) for v in vs))
        / n
        - tm**2
    )
    return dict(
        samples=n,
        rmse=math.sqrt(mse),
        mse=mse,
        mae=avg("mae"),
        prediction_mean=pm,
        target_mean=tm,
        bias=bias,
        target_std=math.sqrt(max(tv, 0)),
        pooled_explained_variance=1 - (mse - bias * bias) / tv if tv > 1e-12 else None,
        mean_per_update_EV=float(
            np.mean(
                [
                    v["explained_variance"]
                    for v in vs
                    if v["explained_variance"] is not None
                ]
            )
        ),
    )


def game_counts(gs):
    c = collections.Counter((g["outcome"] for g in gs))
    n = len(gs)
    return dict(
        games=n,
        wins=c["wins"],
        losses=c["losses"],
        draws=c["draws"],
        score=(c["wins"] + 0.5 * c["draws"]) / n,
        mean_reward=sum((g["reward"] for g in gs)) / n,
        mean_plies=float(np.mean([g["plies"] for g in gs])),
        short_plies_le10=sum((g["plies"] <= 10 for g in gs)),
        reasons=dict(collections.Counter((g["reason"] for g in gs))),
        by_color={
            color: dict(
                collections.Counter((g["outcome"] for g in gs if g["color"] == color))
            )
            for color in ["white", "black"]
        },
    )


def summary(us):
    gs = [g for u in us for g in u["rollout"]["games"]]
    nsteps = sum((u["ppo"]["optimizer_steps"] for u in us))
    avg = lambda k: float(np.mean([u["ppo"][k] for u in us]))
    grads = [u["ppo"]["pre_clip_gradient_l2"] for u in us]
    biases = [
        u["ppo"]["value_fit"]["monte_carlo_before"]["prediction_mean"]
        - u["ppo"]["value_fit"]["monte_carlo_before"]["target_mean"]
        for u in us
    ]
    return dict(
        mean_absolute_per_update_prediction_bias=float(np.mean(np.abs(biases))),
        max_absolute_per_update_prediction_bias=float(np.max(np.abs(biases))),
        start_update=us[0]["update"],
        end_update=us[-1]["update"],
        rollout=game_counts(gs),
        transitions=sum((u["ppo"]["transitions"] for u in us)),
        optimizer_steps=nsteps,
        mc_before=pool_value([u["ppo"]["value_fit"]["monte_carlo_before"] for u in us]),
        mc_after=pool_value([u["ppo"]["value_fit"]["monte_carlo_after"] for u in us]),
        losses={k: avg(k) for k in ["total_loss", "policy_loss", "value_loss"]},
        endpoint_KL=dict(
            mean=avg("endpoint_kl"),
            p95=float(np.quantile([u["ppo"]["endpoint_kl"] for u in us], 0.95)),
            maximum=max((u["ppo"]["endpoint_kl"] for u in us)),
            above_03=sum((u["ppo"]["endpoint_kl"] > 0.03 for u in us)),
        ),
        endpoint_entropy=avg("endpoint_entropy"),
        ratio_clip_fraction=avg("ratio_clip_fraction"),
        gradient_clip_fraction=sum(
            (
                u["ppo"]["gradient_clipped_fraction"] * u["ppo"]["optimizer_steps"]
                for u in us
            )
        )
        / nsteps,
        early_stop_updates=sum((u["ppo"]["early_stop_kl"] for u in us)),
        mean_preclip_norm=float(np.mean(grads)),
        median_update_mean_preclip_norm=float(np.median(grads)),
        max_minibatch_gradient=max((u["ppo"]["gradient_global_max"] for u in us)),
        relative_update_mean={
            layer: float(
                np.mean([u["ppo"]["layer_updates"][layer]["relative_l2"] for u in us])
            )
            for layer in ["encoder.0", "encoder.5", "policy", "value"]
        },
        rollout_seconds=sum((u["rollout_seconds"] for u in us)),
        optimization_seconds=sum((u["optimization_seconds"] for u in us)),
    )


def analyze_population():
    import collections
    import json
    from pathlib import Path

    import matplotlib
    import numpy as np
    import torch

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from rl.psro.meta import solve
    from rl.psro.population import Population, sha, weights_digest
    from rl.train import policy_weights

    R = ROOT / "out/cluster/psro-thirteen-5000"
    OUT = R / "completed-analysis"
    OUT.mkdir(exist_ok=True)
    P = Population(R / "population")
    P.verify()
    p = P.state
    m = json.loads((R / "learner/metrics.json").read_text())
    plan = json.loads((R / "population/plan.json").read_text())
    meta = json.loads((R / "population/meta_strategy.json").read_text())
    torch.set_num_threads(1)
    assert (
        len(p["members"]) == 23
        and len(p["rounds"]) == 10
        and (p["active_round"] is None)
    )
    assert (
        len(p["pairs"]) == 253
        and [x["update"] for x in m["updates"]] == list(range(1, 5001))
        and (m["status"] == "completed")
    )
    assert [x["update"] for x in m["evaluations"]] == list(range(0, 5001, 100))
    (ids, A) = P.matrix()
    S = (A + 1) / 2
    ix = {k: i for (i, k) in enumerate(ids)}
    names = {x["id"]: x.get("display_name", x["name"]) for x in p["members"]}
    initial = p["benchmark_ids"]
    responses = [r["response_id"] for r in p["rounds"]]
    source_id = next((i for i in initial if names[i] == "Wide outcome boosted pre-PPO"))
    oldbest = next((i for i in initial if names[i] == "Wide outcome boosted best320"))
    oldlatest = next(
        (i for i in initial if names[i] == "Wide outcome boosted latest5400")
    )
    latest = responses[-1]
    source = ROOT / plan["learner"]
    assert sha(source) == plan["initial_learner_sha256"] == m["source_sha256"]
    start = torch.load(source, map_location="cpu", weights_only=True)
    saved = torch.load(R / "learner/policy.pt", map_location="cpu", weights_only=True)
    assert (
        start["epoch"] == 47
        and start["value_pretrained"]
        and (saved["update"] == 5000)
        and (saved["best_policy"]["update"] == 3900)
    )
    assert (
        saved["psro"]["population_id"] == p["population_id"]
        and saved["training_log"]["updates"] == m["updates"]
    )
    assert "preserved outcome-supervised" in m["critic_initialization"]
    assert (
        saved["training_log"]["status"] == "completed"
        and saved["model_config"]["channels"] == 64
        and (saved["model_config"]["hidden_size"] == 256)
    )
    assert saved["best_score"] == max((e["mean_score"] for e in m["evaluations"]))
    assert weights_digest(policy_weights(saved)) == P.member(latest)["weights_digest"]
    source_weights = policy_weights(start)
    source_weights["inference_temperature"] = p["config"]["temperature"]
    assert weights_digest(source_weights) == P.member(source_id)["weights_digest"]
    finite = {}
    for label, s in [("latest5000", saved), ("best3900", saved["best_policy"])]:
        finite[label] = all(
            (torch.isfinite(t).all().item() for t in s["state_dict"].values())
        )
        assert finite[label]
    for member in p["members"]:
        w = torch.load(P.folder / member["path"], map_location="cpu", weights_only=True)
        assert weights_digest(w) == member["weights_digest"] and all(
            (torch.isfinite(t).all().item() for t in w["state_dict"].values())
        )
    bnkeys = [
        k for k in start["state_dict"] if "running_" in k or "num_batches_tracked" in k
    ]
    assert all(
        (
            torch.equal(start["state_dict"][k], saved["state_dict"][k])
            and torch.equal(
                start["state_dict"][k], saved["best_policy"]["state_dict"][k]
            )
            for k in bnkeys
        )
    )
    recipe_keys = [
        "learning_rate",
        "value_learning_rate",
        "epochs",
        "minibatch_size",
        "gamma",
        "gae_lambda",
        "clip_ratio",
        "value_coefficient",
        "entropy_coefficient",
        "max_grad_norm",
        "target_kl",
        "temperature",
        "max_plies",
        "base_time",
        "increment",
    ]
    assert all(
        (saved["settings"][k] == plan["learning_settings"][k] for k in recipe_keys)
    )
    for g in saved["optimizer_state_dict"]["param_groups"]:
        assert (
            g["betas"] == (0.9, 0.999)
            and g["eps"] == 1e-05
            and (g["weight_decay"] == 0)
        )
    assert [g["lr"] for g in saved["optimizer_state_dict"]["param_groups"]] == [
        1e-05,
        0.001,
    ]
    assert len(list((R / "learner").glob("*.pt"))) == 1
    payoff_reasons = collections.Counter()
    payoff_games = 0
    pairdata = {}
    paired_CIs = {}
    rng = np.random.default_rng(20261108)
    for key, q in p["pairs"].items():
        assert len(q["results"]) == q["games"] == 100
        counts = collections.Counter()
        colors = {c: collections.Counter() for c in ["white", "black"]}
        reasons = collections.Counter()
        blocks = collections.defaultdict(list)
        seen = set()
        for g in q["results"]:
            assert (
                {g["white"], g["black"]} == {q["left"], q["right"]}
                and g["result"] in ["1-0", "0-1", "1/2-1/2"]
                and (0 <= g["plies"] <= 256)
            )
            identity = (g["seed"], g.get("source_index"), g["white"])
            assert identity not in seen
            seen.add(identity)
            win = (g["result"] == "1-0") == (g["white"] == q["left"])
            outcome = (
                "draws" if g["result"] == "1/2-1/2" else "wins" if win else "losses"
            )
            counts[outcome] += 1
            colors["white" if g["white"] == q["left"] else "black"][outcome] += 1
            reasons[g["reason"]] += 1
            blocks[g["seed"]].append(
                1.0 if outcome == "wins" else 0.5 if outcome == "draws" else 0.0
            )
        for k in ["wins", "losses", "draws"]:
            assert q[k] == counts[k]
        assert (
            sum(q["by_color"]["white"].values())
            == sum(q["by_color"]["black"].values())
            == 50
        )
        for c in colors:
            for k in ["wins", "losses", "draws"]:
                assert q["by_color"][c][k] == colors[c][k]
        assert q["reasons"] == dict(reasons) and q["plies"] == sum(
            (g["plies"] for g in q["results"])
        )
        assert all(
            (
                sum((g["white"] == q["left"] for g in q["results"] if g["seed"] == s))
                == len(v) // 2
                for (s, v) in blocks.items()
            )
        )
        values = np.array([np.mean(v) for v in blocks.values()])
        boot = values[rng.integers(0, len(values), (5000, len(values)))].mean(1)
        pairdata[frozenset([q["left"], q["right"]])] = q
        paired_CIs[key] = [float(v) for v in np.quantile(boot, [0.025, 0.975])]
        payoff_games += 100
        payoff_reasons.update(reasons)
    for u in m["updates"]:
        gs = u["rollout"]["games"]
        assert len(gs) == 16 and len([g for g in gs if g["color"] == "white"]) == 8
        assert (
            game_counts(gs)["wins"] == u["rollout"]["wins"]
            and game_counts(gs)["score"] == u["rollout"]["score"]
        )
        assert all(
            (
                g["reward"] == {"wins": 1.0, "draws": 0.1, "losses": -1.0}[g["outcome"]]
                for g in gs
            )
        )
        assert (
            abs(
                u["ppo"]["value_fit"]["gae_before"]["mse"]
                - u["ppo"]["value_fit"]["monte_carlo_before"]["mse"]
            )
            < 1e-05
        )
        assert (
            u["ppo"]["transitions"]
            == u["ppo"]["value_fit"]["monte_carlo_before"]["samples"]
        )
        assert u["rollout"]["cumulative_games"] == u["update"] * 16
    for e in m["evaluations"]:
        assert len(e["opponents"]) == 13 and all(
            (q["games"] == 10 and q["failures"] == 0 for q in e["opponents"].values())
        )
        assert (
            abs(
                sum((q["score"] for q in e["opponents"].values())) / 13
                - e["mean_score"]
            )
            < 1e-10
        )
    windows = {
        f"{lo}-{hi}": summary(m["updates"][lo - 1 : hi])
        for (lo, hi) in [
            (1, 10),
            (1, 50),
            (451, 500),
            (3951, 4000),
            (4001, 4050),
            (4319, 4368),
            (4369, 4418),
            (4951, 5000),
            (1, 5000),
        ]
    }
    common12 = [i for i in initial if i != source_id]
    ranking = []
    for identity in ids:
        i = ix[identity]
        ranking.append(
            dict(
                id=identity,
                name=names[identity],
                score_all_other22=float((S[i].sum() - 0.5) / 22),
                score_fixed13_with_analytic_self=float(
                    S[i, [ix[k] for k in initial]].mean()
                ),
                score_common12=float(S[i, [ix[k] for k in common12]].mean())
                if identity not in common12
                else None,
                meta_probability=meta["probabilities"][i],
            )
        )
    ranking.sort(key=lambda x: -x["score_all_other22"])

    def headtohead(first, second):
        q = pairdata[frozenset([first, second])]
        reverse = first != q["left"]
        (l, r) = sorted([first, second])
        ci = paired_CIs[l + "|" + r]
        return dict(
            opponent=names[second],
            games=100,
            wins=q["losses"] if reverse else q["wins"],
            losses=q["wins"] if reverse else q["losses"],
            draws=q["draws"],
            score=float(S[ix[first], ix[second]]),
            seed_block_bootstrap_95ci=[1 - ci[1], 1 - ci[0]] if reverse else ci,
            seed_blocks=len({g["seed"] for g in q["results"]}),
        )

    comparisons = [
        headtohead(latest, i)
        for i in [
            source_id,
            oldbest,
            oldlatest,
            initial[7],
            initial[10],
            initial[11],
            initial[12],
            responses[5],
            responses[8],
        ]
    ]
    for r in p["rounds"]:
        rid = r["response_id"]
        weighted = float(
            S[ix[rid], [ix[k] for k in r["member_ids"]]]
            @ np.array(r["solution"]["probabilities"])
        )
        assert abs(weighted - r["response_score_against_training_mixture"]) < 1e-10
    rounds = []
    for r in p["rounds"]:
        (lo, hi) = (r["start_update"] + 1, r["target_update"])
        d = summary(m["updates"][lo - 1 : hi])
        rid = r["response_id"]
        draws = collections.Counter(
            (
                Path(g["opponent"]).stem
                for u in m["updates"][lo - 1 : hi]
                for g in u["rollout"]["games"]
            )
        )
        assert set(draws) <= set(r["member_ids"]) and all(
            (v % 2 == 0 for v in draws.values())
        )
        rounds.append(
            dict(
                round=r["round"] + 1,
                update=hi,
                response_id=rid,
                response_score_vs_own_training_mixture=r[
                    "response_score_against_training_mixture"
                ],
                fixed13_matrix_score=float(S[ix[rid], [ix[k] for k in initial]].mean()),
                meta_probability_final=meta["probabilities"][ix[rid]],
                training=d,
                actual_games_by_opponent=dict(draws),
                training_mixture={
                    names[k]: v
                    for (k, v) in zip(r["member_ids"], r["solution"]["probabilities"])
                },
                residual_after=r["post_solution"]["restricted_best_response_gain"],
            )
        )
    next((x for x in comparisons if x["opponent"] == names[oldbest]))
    matched21 = [i for i in ids if i not in [source_id, latest]]
    matched_old21 = [i for i in ids if i not in [oldbest, latest]]
    initial_local = Population(ROOT / "out/psro/boosted-thirteen-5000")
    assert p["population_id"] == initial_local.state["population_id"]
    for q in initial_local.state["pairs"]:
        assert p["pairs"][q] == initial_local.state["pairs"][q]
    oldppo = ROOT / "out/rl/boosted-outcome-cnn-c64-h256-68076ee2fe/policy.pt"
    oldppo_hash = plan["input_hashes"][str(oldppo)]
    assert sha(oldppo) == oldppo_hash
    recomputed = solve(A, **p["config"]["solver"])
    assert {k: v for (k, v) in meta.items() if k != "member_ids"} == p["rounds"][-1][
        "post_solution"
    ]
    assert (
        abs(
            float(np.max(A @ np.array(meta["probabilities"])))
            - meta["restricted_best_response_gain"]
        )
        < 1e-12
    )
    solver_replay = dict(
        max_probability_difference=float(
            np.max(
                np.abs(np.array(recomputed["probabilities"]) - meta["probabilities"])
            )
        ),
        local_residual=recomputed["restricted_best_response_gain"],
        saved_residual=meta["restricted_best_response_gain"],
        note="Cross-platform floating arithmetic can perturb regret-matching weights; report saved strategy and verify its actual matrix residual",
    )
    stale = json.loads((R / "population/payoff-matrix.json").read_text())
    export = dict(
        member_ids=ids,
        names=[names[k] for k in ids],
        matrix_centered_utility=A.tolist(),
        score_matrix=S.tolist(),
        complete_pairs=253,
        missing_pairs=0,
        source="population.json; raw payoff-matrix.json is the prepared partial matrix",
    )
    (OUT / "completed-payoff-matrix.json").write_text(json.dumps(export, indent=2))
    evals = []
    for e in m["evaluations"]:
        q = list(e["opponents"].values())
        evals.append(
            dict(
                update=e["update"],
                score=e["mean_score"],
                wins=sum((v["wins"] for v in q)),
                losses=sum((v["losses"] for v in q)),
                draws=sum((v["draws"] for v in q)),
                mc=pool_value([v["value_monte_carlo"] for v in q]),
            )
        )
    all_games = [g for u in m["updates"] for g in u["rollout"]["games"]]
    report = dict(
        status="completed; no new games or training started by analysis",
        analysis_date="2026-11-08 America/New_York",
        source_epoch=47,
        learner_latest=5000,
        learner_best=3900,
        parameter_count=m["parameter_count"],
        training_games=80000,
        decisions=windows["1-5000"]["transitions"],
        optimizer_steps=windows["1-5000"]["optimizer_steps"],
        population=23,
        pairs=253,
        payoff_games=payoff_games,
        reused_payoff_games=5500,
        new_payoff_games=19800,
        selector_games=6630,
        total_new_games=106430,
        source_sha256=sha(source),
        learner_sha256=sha(R / "learner/policy.pt"),
        finite=finite,
        BN_buffers_unchanged=len(bnkeys),
        source_and_original_PPO_unchanged=True,
        all_snapshot_hashes_and_weights_digests_verified=True,
        best3900_in_population=False,
        raw_prepared_matrix_complete_pairs=stale["complete_pairs"],
        raw_prepared_plan_status=plan["status"],
        windows=windows,
        evaluations=evals,
        rounds=rounds,
        ranking=ranking,
        latest_head_to_head=comparisons,
        meta_strategy={names[k]: v for (k, v) in zip(ids, meta["probabilities"])},
        new_responses_meta_mass=sum((meta["probabilities"][ix[k]] for k in responses)),
        initial_meta_strategy={
            names[k]: v
            for (k, v) in zip(
                p["rounds"][0]["member_ids"],
                p["rounds"][0]["solution"]["probabilities"],
            )
        },
        restricted_best_response_gain=meta["restricted_best_response_gain"],
        solver_replay=solver_replay,
        matched21=dict(
            source=float(S[ix[source_id], [ix[k] for k in matched21]].mean()),
            latest=float(S[ix[latest], [ix[k] for k in matched21]].mean()),
        ),
        matched_old21=dict(
            old_best320=float(S[ix[oldbest], [ix[k] for k in matched_old21]].mean()),
            latest=float(S[ix[latest], [ix[k] for k in matched_old21]].mean()),
        ),
        payoff_reasons=dict(payoff_reasons),
        training_reasons=dict(collections.Counter((g["reason"] for g in all_games))),
        features_first=m["activation_diagnostics"][0],
        features_last=m["activation_diagnostics"][-1],
        learner_active_wall_seconds=m["wall_seconds"],
        round_calendar_span_seconds=p["rounds"][-1]["finished_unix"]
        - p["rounds"][0]["started_unix"],
        recipe={k: m["settings"][k] for k in recipe_keys},
        limitations=[
            "One training seed, warm-started responses, no matched fixed-opponent control",
            "Repeated fixed-seed selector and adaptive population matrix are not untouched final tests",
            "100 games/pair; block bootstrap conditional on saved opponents; mixture is selected on same matrix",
            "Best3900 is not a population snapshot and has no full-matrix evaluation",
            "Original55pairs use5seed blocks; new198pairs use50color-paired seed blocks",
        ],
    )
    (OUT / "analysis.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    plt.rcParams.update({"font.size": 10})
    (fig, axes) = plt.subplots(2, 2, figsize=(13, 8))
    axes[0, 0].plot(
        [e["update"] for e in evals],
        [100 * e["score"] for e in evals],
        label="Fixed13 selector:130 games/event",
        color="#3579ae",
    )
    axes[0, 0].scatter(
        [3900],
        [100 * saved["best_score"]],
        color="red",
        label="Selected best3900",
        zorder=4,
    )
    axes[0, 0].plot(
        [r["update"] for r in rounds],
        [r["fixed13_matrix_score"] * 100 for r in rounds],
        marker="o",
        label="Matrix:100games/opponent",
        color="#20865a",
    )
    axes[0, 0].set(
        ylabel="Game score (%)", title="Same initial13 opponents; different samples"
    )
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].plot(
        [r["round"] for r in rounds],
        [r["response_score_vs_own_training_mixture"] * 100 for r in rounds],
        marker="o",
    )
    axes[0, 1].axhline(50, color="grey", ls="--")
    axes[0, 1].set(
        xlabel="PSRO round",
        ylabel="Score (%)",
        title="Response vs its changing training mixture",
    )
    for key, label in [
        ("monte_carlo_before", "Fresh rollout, before fitting"),
        ("monte_carlo_after", "Same rollout, after fitting"),
    ]:
        chunks = [m["updates"][i : i + 100] for i in range(0, 5000, 100)]
        vs = [
            pool_value([u["ppo"]["value_fit"][key] for u in chunk]) for chunk in chunks
        ]
        axes[1, 0].plot(
            [c[-1]["update"] for c in chunks], [v["rmse"] for v in vs], label=label
        )
    axes[1, 0].set(
        ylabel="Pooled RMSE",
        xlabel="PPO update",
        title="Critic vs discounted terminal returns",
    )
    axes[1, 0].legend(fontsize=8)
    support = [(names[k], v) for (k, v) in zip(ids, meta["probabilities"]) if v > 0.01]
    axes[1, 1].barh(
        [
            n.replace("Wide outcome boosted", "Old wide").replace("Response", "R")
            for (n, v) in support
        ],
        [100 * v for (n, v) in support],
        color="#775898",
    )
    axes[1, 1].set(
        xlabel="Final mixture weight (%)",
        title="Final solver support above1% (includes uniform floor)",
    )
    for ax in axes.flat:
        ax.grid(alpha=0.2)
    axes[0, 0].set_xlabel("PPO update")
    fig.tight_layout()
    fig.savefig(OUT / "psro-summary.png", dpi=160)
    plt.close(fig)
    labels = [
        names[k]
        .replace("Wide outcome boosted", "Wide")
        .replace("Outcome boosted", "Medium joint")
        .replace("Move-only boosted", "Medium move")
        .replace("Response", "R")
        .replace(" @update", " /")
        for k in ids
    ]
    (fig, ax) = plt.subplots(figsize=(15, 13))
    values = S.copy()
    np.fill_diagonal(values, np.nan)
    im = ax.imshow(values, vmin=0, vmax=1, cmap="RdYlGn")
    ax.set(
        xticks=range(23),
        yticks=range(23),
        xticklabels=labels,
        yticklabels=labels,
        title="Completed23-policy matrix:253pairs ×100games; row score (%)",
    )
    plt.setp(ax.get_xticklabels(), rotation=55, ha="right", fontsize=8)
    plt.setp(ax.get_yticklabels(), fontsize=8)
    for i in range(23):
        for j in range(23):
            ax.text(
                j,
                i,
                "—" if i == j else f"{100 * S[i, j]:.0f}",
                ha="center",
                va="center",
                fontsize=6,
            )
    fig.colorbar(im, ax=ax, label="Game score (win1,draw0.5)")
    fig.tight_layout()
    fig.savefig(OUT / "completed-matrix.png", dpi=150)
    plt.close(fig)
    (fig, axes) = plt.subplots(2, 2, figsize=(12, 8))
    xs = np.arange(1, 5001)

    def smooth(key):
        return np.convolve(
            [u["ppo"][key] for u in m["updates"]], np.ones(100) / 100, mode="valid"
        )

    axes[0, 0].plot(xs[99:], smooth("endpoint_kl"))
    axes[0, 0].axhline(0.03, c="grey", ls="--")
    axes[0, 0].set(title="Endpoint KL (100-update mean)", ylabel="Approximate KL")
    axes[0, 1].plot(xs[99:], smooth("endpoint_entropy"))
    axes[0, 1].set(title="Policy entropy (100-update mean)", ylabel="Nats")
    for layer in ["encoder.2.2.relu2", "encoder.6"]:
        ds = m["activation_diagnostics"]
        axes[1, 0].plot(
            [d["update"] for d in ds],
            [d["features"][layer]["top1_activity_share"] for d in ds],
            label=layer,
        )
    axes[1, 0].set(
        title="Dominant feature activity share (fixed512probe)", ylabel="Fraction"
    )
    axes[1, 0].legend()
    for layer in ["encoder.0", "encoder.5", "policy", "value"]:
        vals = [u["ppo"]["layer_updates"][layer]["relative_l2"] for u in m["updates"]]
        axes[1, 1].plot(
            xs[99:], np.convolve(vals, np.ones(100) / 100, mode="valid"), label=layer
        )
    axes[1, 1].set(yscale="log", title="Parameter update / weight L2 (100-update mean)")
    axes[1, 1].legend()
    for ax in axes.flat:
        ax.set_xlabel("PPO update")
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / "optimization-and-features.png", dpi=150)
    plt.close(fig)
    print(
        json.dumps(
            {
                k: report[k]
                for k in [
                    "status",
                    "learner_latest",
                    "learner_best",
                    "training_games",
                    "decisions",
                    "optimizer_steps",
                    "population",
                    "pairs",
                    "total_new_games",
                    "new_responses_meta_mass",
                    "matched21",
                    "matched_old21",
                ]
            },
            indent=2,
        )
    )


def analyze_common_opponents():
    import hashlib
    import json
    from collections import Counter

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    SOURCE = ROOT / "out/cluster/psro-thirteen-5000/population/population.json"
    OUT = ROOT / "out/experiments/recipe-audit-20261110"

    def main():
        population = json.loads(SOURCE.read_text())
        members = population["members"]
        ids = [m["id"] for m in members]
        index = {identity: i for (i, identity) in enumerate(ids)}
        names = {m["id"]: m.get("display_name", m["name"]) for m in members}
        scores = np.full((len(ids), len(ids)), np.nan)
        np.fill_diagonal(scores, 0.5)
        seen = set()
        games = 0
        for pair in population["pairs"].values():
            (left, right) = (pair["left"], pair["right"])
            key = frozenset((left, right))
            assert left != right and key not in seen
            seen.add(key)
            (counts, colors) = (Counter(), Counter())
            for game in pair["results"]:
                assert {game["white"], game["black"]} == {left, right}
                colors[game["white"] == left] += 1
                if game["result"] == "1/2-1/2":
                    outcome = "draws"
                else:
                    assert game["result"] in ("1-0", "0-1")
                    winner = game["white"] if game["result"] == "1-0" else game["black"]
                    outcome = "wins" if winner == left else "losses"
                counts[outcome] += 1
            assert all((counts[k] == pair[k] for k in ("wins", "losses", "draws")))
            assert sum(counts.values()) == pair["games"] == 100
            assert colors[True] == colors[False] == 50
            score = (counts["wins"] + 0.5 * counts["draws"]) / pair["games"]
            (i, j) = (index[left], index[right])
            (scores[i, j], scores[j, i]) = (score, 1 - score)
            games += pair["games"]
        assert len(seen) == len(ids) * (len(ids) - 1) // 2 == 253
        assert np.isfinite(scores).all() and np.allclose(scores + scores.T, 1)
        candidates = [
            next((m["id"] for m in members if m["name"] == name))
            for name in (
                "wide-outcome-boosted-pre-ppo",
                "wide-outcome-boosted-best320",
                "wide-outcome-boosted-latest5400",
            )
        ]
        candidates.append(population["rounds"][-1]["response_id"])
        common = [identity for identity in ids if identity not in candidates]
        assert len(common) == 19
        rows = []
        for identity in candidates:
            values = scores[index[identity], [index[k] for k in common]]
            rows.append(
                dict(
                    id=identity,
                    name=names[identity],
                    games=1900,
                    score=float(values.mean()),
                    opponent_scores={
                        names[k]: float(v) for (k, v) in zip(common, values)
                    },
                )
            )
        rounds = []
        for response in population["rounds"]:
            row = scores[
                index[response["response_id"]],
                [index[k] for k in response["member_ids"]],
            ]
            score = float(row @ np.asarray(response["solution"]["probabilities"]))
            assert (
                abs(score - response["response_score_against_training_mixture"]) < 1e-12
            )
            rounds.append(dict(round=response["round"] + 1, score=score))
        result = dict(
            source=str(SOURCE.relative_to(ROOT)),
            sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
            audited_pairs=len(seen),
            audited_unique_games=games,
            common_opponents=[names[k] for k in common],
            candidates=rows,
            responses=rounds,
            limitations="Adaptive population feedback, not held-out tests; one training seed. 100 games per pair; point estimates have sampling uncertainty. The four candidates use exactly the same 19 opponents.",
        )
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "common-opponents.json").write_text(json.dumps(result, indent=2) + "\n")
        plt.rcParams.update({"font.size": 11})
        (fig, axes) = plt.subplots(1, 2, figsize=(12, 4.6))
        labels = [
            "Supervised start",
            "Old wide best320",
            "Fixed-pair latest5400",
            "PSRO latest5000",
        ]
        values = [r["score"] * 100 for r in rows]
        axes[0].barh(labels, values, color=["#969eaa", "#2b7c9b", "#c98b3d", "#5d9271"])
        axes[0].invert_yaxis()
        axes[0].axvline(50, color="grey", linestyle="--", linewidth=1)
        for i, value in enumerate(values):
            axes[0].text(value + 0.5, i, f"{value:.2f}%", va="center")
        axes[0].set(
            xlim=(0, 70),
            xlabel="Game score (%)",
            title="Same 19 opponents; 1,900 games per candidate",
        )
        axes[1].plot(
            [r["round"] for r in rounds],
            [r["score"] * 100 for r in rounds],
            "o-",
            color="#5d9271",
        )
        axes[1].axhline(50, color="grey", linestyle="--", linewidth=1)
        axes[1].set(
            xticks=range(1, 11),
            ylim=(40, 65),
            xlabel="PSRO response round",
            ylabel="Game score (%)",
            title="Only 5 of 10 responses exceed 50%\nagainst their own training mixture",
        )
        for ax in axes:
            ax.grid(axis="x" if ax is axes[0] else "y", alpha=0.2)
            ax.set_axisbelow(True)
        fig.suptitle(
            "Existing games: specialization and an inconsistent response learner",
            fontsize=14,
        )
        fig.text(
            0.5,
            0.02,
            "Recounted 25,300 population games. Adaptive training feedback; descriptive point estimates, not a fresh test.",
            ha="center",
            fontsize=9,
        )
        fig.tight_layout(rect=(0, 0.06, 1, 0.92))
        fig.savefig(OUT / "common-opponents.png", dpi=170)
        plt.close(fig)
        print(
            json.dumps(
                {
                    "pairs": len(seen),
                    "games": games,
                    "scores": [{k: r[k] for k in ("name", "score")} for r in rows],
                },
                indent=2,
            )
        )

    main()
