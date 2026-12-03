"""Inventory existing evaluation evidence without loading or changing policies."""

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out/evaluation-catalog"


def read(p):
    return json.loads(p.read_text())


def main():
    OUT.mkdir(exist_ok=True)
    benchmarks = {}

    def add(group, family, data, source):
        update = data.get("selected_update")
        identity = (group, family, update)
        if identity in benchmarks:
            old = benchmarks[identity]
            assert all(old[k] == data[k] for k in ("wins", "losses", "draws", "score"))
            old["sources"].append(str(source.relative_to(ROOT)))
            return
        row = dict(
            data, group=group, family=family, sources=[str(source.relative_to(ROOT))]
        )
        n = data["games"]
        p = data["score"]
        assert abs((data["wins"] + 0.5 * data["draws"]) / n - p) < 1e-9
        row["score_standard_error"] = math.sqrt(
            (
                data["wins"] * (1 - p) ** 2
                + data["losses"] * p * p
                + data["draws"] * (0.5 - p) ** 2
            )
            / (n * (n - 1))
        )
        row["mean_reward"] = (data["wins"] - data["losses"] + 0.1 * data["draws"]) / n
        benchmarks[identity] = row

    for source in sorted((ROOT / "out/rl").glob("*evaluation.json")):
        for name, data in read(source)["policies"].items():
            add(
                "Original supervised opponents",
                "Full CNN" if name.startswith("full") else "Residual",
                data,
                source,
            )
    for source in sorted((ROOT / "out/experiments").glob("boosted*/*benchmark.json")):
        folder = source.parent.name
        family = (
            "Wide outcome boosted"
            if "wide" in folder
            else "Outcome boosted"
            if "outcome" in folder
            else "Move-only boosted"
        )
        add("Frozen PPO incumbents", family, read(source), source)

    selectors = []
    smoke = []
    for source in sorted((ROOT / "out").rglob("metrics.json")):
        data = read(source)
        for evaluation in data.get("evaluations", []):
            row = dict(
                evaluation,
                run=source.parent.name,
                source=str(source.relative_to(ROOT)),
                settings=data.get("settings"),
            )
            (selectors if source.parent.parent == ROOT / "out/rl" else smoke).append(
                row
            )

    tournaments = []
    for source in sorted((ROOT / "out/experiments").rglob("results.json")):
        data = read(source)
        if "standings" in data:
            tournaments.append(dict(source=str(source.relative_to(ROOT)), **data))
    arenas = []
    for source in sorted((ROOT / "out/experiments").rglob("summary.json")):
        data = read(source)
        if ("bot_a" in data or "model" in data) and "totals" in data:
            arenas.append(dict(source=str(source.relative_to(ROOT)), **data))

    rows = sorted(
        benchmarks.values(), key=lambda r: (r["group"], -r["score"], r["family"])
    )
    extra_sources = [
        ROOT
        / "out/experiments/boosted-outcome-best320-vs-latest800-100games/results.json",
        ROOT / "out/experiments/boosted-value-head-only-400-fresh-games/analysis.json",
    ]
    extras = [
        dict(source=str(p.relative_to(ROOT)), data=read(p))
        for p in extra_sources
        if p.exists()
    ]
    payload = dict(
        scope="Existing local evidence as of 2026-11-07; no new games",
        benchmarks=rows,
        production_selector_evaluations=selectors,
        infrastructure_smoke_evaluations=smoke,
        tournaments=tournaments,
        legacy_arenas=arenas,
        additional_diagnostics=extras,
    )
    (OUT / "catalog.json").write_text(json.dumps(payload, indent=2) + "\n")
    lines = [
        "# Evaluated policy catalog — 2026-11-07",
        "",
        "Existing local game evaluations only. Score = (wins + 0.5 draws) / games. "
        "Rank within opponent/protocol groups; scores across groups do not measure the same task. "
        "Repeated identical benchmark observations are deduplicated by family and selected update, "
        "with all sources retained. Historical results do not imply historical weights are still available.",
        "",
        f"{len(rows)} named benchmark policy snapshots; {len(selectors)} production checkpoint-selector observations "
        f"across {len(set(r['run'] for r in selectors))} training runs. "
        "These overlap: do not add their counts. In-loop observations identify run/update, not verified unique actor hashes.",
        "",
    ]
    for group in sorted(set(r["group"] for r in rows)):
        lines += [
            "## " + group,
            "",
            "100 games per actor, 50 per opponent; balanced colors, seed 572940, temperature 0.9, cap 256 plies.",
            "",
            "|Rank|Policy|PPO update|W/L/D|Score|Score SE|Mean reward|Opponent scores|Mean plies|",
            "|---:|---|---:|---|---:|---:|---:|---|---:|",
        ]
        for rank, row in enumerate([r for r in rows if r["group"] == group], 1):
            opponents = row["opponents"]
            scores = "; ".join(
                f"{Path(k).stem}: {v['score']:.1%}" for k, v in opponents.items()
            )
            plies = (
                sum(v["mean_plies"] * v["games"] for v in opponents.values())
                / row["games"]
            )
            lines.append(
                f"|{rank}|{row['family']}|{row['selected_update'] if row['selected_update'] is not None else 'supervised'}|"
                f"{row['wins']}/{row['losses']}/{row['draws']}|{row['score']:.1%}|"
                f"{row['score_standard_error']:.1%}|{row['mean_reward']:.3f}|{scores}|{plies:.2f}|"
            )
        lines += ["", "Sources:", ""]
        lines += sorted(
            set(
                f"- [{p}]({ROOT / p})"
                for r in rows
                if r["group"] == group
                for p in r["sources"]
            )
        )
        lines += [""]
    lines += [
        "## Direct tournaments",
        "",
        "Each tournament has its own opponent roster. Rankings across tournaments are separate.",
        "",
    ]
    for t in tournaments:
        lines += [
            f"### {Path(t['source']).parent.name}",
            "",
            "|Policy|W/L/D|Games|Score|",
            "|---|---|---:|---:|",
        ]
        for name, r in sorted(t["standings"].items(), key=lambda kv: -kv[1]["score"]):
            lines.append(
                f"|{name}|{r['wins']}/{r['losses']}/{r['draws']}|{r['games']}|{r['score']:.2%}|"
            )
        lines += ["", f"[Raw results]({ROOT / t['source']})", ""]
    lines += [
        "## All production checkpoint-selector observations",
        "",
        "The following enumerates every evaluated run/update in canonical production metrics. "
        "Scores use the saved selection protocol, usually 40 games and seed 9137. "
        "Per-opponent outcomes, critic RMSE/EV, color breakdowns, termination reasons and settings are retained in catalog.json.",
        "",
    ]
    for run in sorted(set(r["run"] for r in selectors)):
        lines += ["### " + run, "", "|Update|Score|Mean reward|", "|---:|---:|---:|"]
        for r in sorted(
            (r for r in selectors if r["run"] == run), key=lambda r: -r["mean_score"]
        ):
            lines.append(
                f"|{r['update']}|{r['mean_score']:.2%}|{r.get('mean_reward', float('nan')):.4f}|"
            )
        lines += [""]
    lines += [
        "## Additional evidence",
        "",
        f"The JSON catalog also retains {len(smoke)} smoke-test observations, {len(arenas)} arena summaries "
        "(including component batches; not independent extra games), direct outcome-best320/latest800 results, "
        "and the value-head-only diagnostic. Value-head-only fitting leaves the actor unchanged and is not a new playing policy.",
        "",
        "Critic metrics describe outcome prediction on the evaluated policy’s trajectories; changing "
        "the actor changes the prediction task. The reported score SE is a descriptive per-game estimate, "
        "not a training-seed uncertainty estimate. Small gaps in 100-game samples remain unresolved.",
        "",
    ]
    lines += [
        "### Legacy arena inventory",
        "",
        "|Result file|Policy A / model|Policy B|Games|Totals (recorded perspective)|",
        "|---|---|---|---:|---|",
    ]
    for a in arenas:
        lines.append(
            f"|[{a['source']}]({ROOT / a['source']})|{a.get('bot_a', a.get('model'))}|"
            f"{a.get('bot_b', 'scripted baseline')}|{a['games']}|{a['totals']}|"
        )
    lines += [
        "",
        "### Boosted fresh-rollout critic metrics",
        "",
        "Final 50 updates per phase. RMSE is pooled by decisions; EV is mean per-update explained variance. "
        "These phases have different policy/state distributions.",
        "",
        "|Experiment|MC RMSE|MC EV|",
        "|---|---:|---:|",
    ]
    for p in sorted((ROOT / "out/experiments").glob("boosted*balanced*/analysis.json")):
        v = read(p)["last50"]["value_fit"]["monte_carlo_before"]
        lines.append(
            f"|[{p.parent.name}]({p})|{v['rmse']:.4f}|{v['mean_update_explained_variance']:.4f}|"
        )
    (OUT / "rankings.md").write_text("\n".join(lines))
    print(
        json.dumps(
            dict(
                named_snapshots=len(rows),
                production_selector_observations=len(selectors),
                smoke_observations=len(smoke),
                arena_summaries=len(arenas),
                tournaments=len(tournaments),
            )
        )
    )
    for r in rows:
        print(
            r["group"],
            r["family"],
            r.get("selected_update"),
            f"{r['score']:.1%}",
            f"{r['wins']}/{r['losses']}/{r['draws']}",
        )


if __name__ == "__main__":
    main()
