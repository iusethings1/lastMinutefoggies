"""Replay provenance, split overlap and self-play target reliability audits."""

import argparse
import collections
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from .io import read_json as load
from .io import sha256 as sha


def fraction(numerator, denominator):
    return numerator / denominator if denominator else None


def ranked(counter, names, limit=10):
    return [
        dict(identity=key, name=names.get(key), count=count)
        for (key, count) in counter.most_common(limit)
    ]


def analyze_teachers(argv=None):
    parser = argparse.ArgumentParser(
        description="Read-only audit of replay teachers, versions, and game-split overlap.\n\nNo model inference, training, or matches. Run from the repository root:\n  .venv/bin/python -m analysis reproduce teacher-distribution"
    )
    parser.add_argument("--data-dir", type=Path, default=Path("game_data"))
    parser.add_argument(
        "--split",
        type=Path,
        default=Path(
            "out/experiments/boosted-outcome-wide-cnn-28107503/data_split.json"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("out/experiments/recipe-audit-20261110/teacher-distribution.json"),
    )
    args = parser.parse_args(argv)
    split_bytes = args.split.read_bytes()
    split = json.loads(split_bytes)
    train = {Path(p).name for p in split["train"]}
    validation = {Path(p).name for p in split["validation"]}
    if train & validation:
        raise ValueError("Split contains shared replay basenames")
    paths = sorted(args.data_dir.glob("*.json"))
    present = {p.name for p in paths}
    if not train | validation <= present:
        raise ValueError("Some split replay basenames are missing")
    (names, version_names) = ({}, {})
    (teams_all, teams_usable) = (collections.Counter(), collections.Counter())
    (versions_all, versions_usable, version_moves) = (
        collections.Counter() for _ in range(3)
    )
    (reasons, rules, dates, downloaded_dates, rating_dates) = (
        collections.Counter() for _ in range(5)
    )
    (minimum_elos, starts) = (collections.Counter(), collections.Counter())
    game_counts = collections.Counter()
    version_comparison = {
        "all_files": collections.Counter(),
        "usable_games": collections.Counter(),
    }
    trajectories = {"train": collections.Counter(), "validation": collections.Counter()}
    prefixes = {"train": collections.Counter(), "validation": collections.Counter()}
    fingerprint = hashlib.sha256()
    for index, path in enumerate(paths, 1):
        raw = path.read_bytes()
        fingerprint.update(path.name.encode() + b"\x00" + hashlib.sha256(raw).digest())
        replay = json.loads(raw)
        frames = replay.get("frames", [])
        usable = replay.get("result") in ("1-0", "0-1", "1/2-1/2") and len(frames) > 1
        game_counts["all_files"] += 1
        game_counts["usable_games"] += int(usable)
        reasons[replay.get("reason")] += 1
        rules[replay.get("rulesVersion")] += 1
        dates[str(replay.get("createdAt", ""))[:10]] += 1
        metadata = replay.get("downloadMetadata", {})
        downloaded_dates[str(metadata.get("downloadedAt", ""))[:10]] += 1
        rating_dates[str(metadata.get("leaderboardFetchedAt", ""))[:10]] += 1
        minimum_elos[str(metadata.get("minimumElo"))] += 1
        move_counts = (
            collections.Counter((f["ply"] % 2 for f in frames[:-1])) if usable else {}
        )
        for side_index, side in enumerate(("white", "black")):
            identity = replay.get(side + "PlayerId") or "name:" + str(replay.get(side))
            version = replay.get(side + "Version")
            current = replay.get(side + "CurrentVersion")
            version_identity = identity + ":v" + str(version)
            names[identity] = replay.get(side)
            version_names[version_identity] = (
                str(replay.get(side)) + ":v" + str(version)
            )
            comparison = (
                "missing"
                if version is None or current is None
                else "same"
                if version == current
                else "different"
            )
            teams_all[identity] += 1
            versions_all[version_identity] += 1
            version_comparison["all_files"][comparison] += 1
            if usable:
                teams_usable[identity] += 1
                versions_usable[version_identity] += 1
                version_moves[version_identity] += move_counts.get(side_index, 0)
                version_comparison["usable_games"][comparison] += 1
        if usable:
            partition = (
                "validation"
                if path.name in validation
                else "train"
                if path.name in train
                else None
            )
            if partition is None:
                game_counts["usable_outside_split"] += 1
                continue
            game_counts[partition + "_usable_games"] += 1
            initial = frames[0].get("board")
            starts[initial] += 1
            moves = [f.get("move") for f in frames[1:]]

            def digest(sequence):
                payload = [replay.get("rulesVersion"), initial, sequence]
                return hashlib.sha256(
                    json.dumps(payload, separators=(",", ":")).encode()
                ).hexdigest()

            trajectories[partition][digest(moves)] += 1
            prefixes[partition][digest(moves[:20])] += 1
        if index % 10000 == 0:
            print(f"Audited {index:,}/{len(paths):,} replay files", flush=True)
    overlap = sum(
        (
            n
            for (k, n) in trajectories["validation"].items()
            if k in trajectories["train"]
        )
    )
    prefix_overlap = sum(
        (n for (k, n) in prefixes["validation"].items() if k in prefixes["train"])
    )
    total_validation = sum(trajectories["validation"].values())
    report = dict(
        schema="teacher_distribution_v1",
        provenance=dict(
            data_directory=str(args.data_dir.resolve()),
            split_path=str(args.split.resolve()),
            split_sha256=hashlib.sha256(split_bytes).hexdigest(),
            replay_content_fingerprint_sha256=fingerprint.hexdigest(),
            fingerprint_definition="SHA256 of sorted replay basename + NUL + raw-content SHA256 digest",
            replay_counts=dict(game_counts),
            selected_split_files=dict(train=len(train), validation=len(validation)),
            rules_versions=dict(rules),
            date_range=[min(dates), max(dates)],
            download_date_counts=dict(sorted(downloaded_dates.items())),
            selection_leaderboard_date_counts=dict(sorted(rating_dates.items())),
            minimum_elo_counts=dict(minimum_elos),
        ),
        definitions=dict(
            usable="Same result/nonempty-frame eligibility as training.datasets.replay_examples; not an outcome-quality mask",
            side="One player-game appearance; two sides per file/game. Not a move count.",
            teacher_identity="Stable PlayerId, falling back to display name only if absent",
            version_comparison="Actual replay side Version versus replay side CurrentVersion recorded at selection; different is not proof of worse quality",
            rating_provenance="downloadMetadata whiteCurrentElo/blackCurrentElo are selection-time CURRENT team ratings, not historical side-version Elo",
            exact_trajectory="Same rulesVersion, initial full board, and complete UCI move sequence; clocks and outcomes excluded",
            overlap="Counts validation games whose key occurs in training; does not deduplicate individual repeated positions",
        ),
        teams=dict(
            unique_all=len(teams_all),
            unique_usable=len(teams_usable),
            all_side_count=sum(teams_all.values()),
            usable_side_count=sum(teams_usable.values()),
            top_all=ranked(teams_all, names),
            top_usable=ranked(teams_usable, names),
            top_two_all_side_share=fraction(
                sum((n for (_, n) in teams_all.most_common(2))), sum(teams_all.values())
            ),
            top_two_usable_side_share=fraction(
                sum((n for (_, n) in teams_usable.most_common(2))),
                sum(teams_usable.values()),
            ),
        ),
        versions=dict(
            unique_all=len(versions_all),
            unique_usable=len(versions_usable),
            top_all_sides=ranked(versions_all, version_names),
            top_usable_sides=ranked(versions_usable, version_names),
            total_usable_moves=sum(version_moves.values()),
            top_usable_moves=ranked(version_moves, version_names),
            comparison={
                scope: dict(
                    counts,
                    total=sum(counts.values()),
                    different_fraction=fraction(
                        counts["different"], sum(counts.values())
                    ),
                )
                for (scope, counts) in version_comparison.items()
            },
        ),
        reasons_all_files=dict(reasons),
        trajectory_overlap=dict(
            initial_board_count=len(starts),
            train_unique=len(trajectories["train"]),
            validation_unique=len(trajectories["validation"]),
            validation_games=total_validation,
            validation_games_complete_sequence_in_train=overlap,
            complete_sequence_fraction=fraction(overlap, total_validation),
            validation_games_first_20_plies_in_train=prefix_overlap,
            first_20_plies_fraction=fraction(prefix_overlap, total_validation),
        ),
        limitations=[
            "No teacher-version playing strength is inferred from current team Elo.",
            "No historical move labels are scored for optimality.",
            "A random game split can share teacher versions without sharing exact complete trajectories.",
            "Counts do not prove that resampling or new architectures improve gameplay.",
        ],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            dict(
                output=str(args.output),
                counts=dict(game_counts),
                teams=len(teams_usable),
                versions=len(versions_usable),
                overlap=report["trajectory_overlap"],
            ),
            indent=2,
        )
    )


def analyze_misty(argv=None):
    parser = argparse.ArgumentParser(
        description="Verify downloaded Misty campaign artifacts and summarize target reliability."
    )
    parser.add_argument("--input", type=Path, default=Path("out/cluster/misty-orcd-v1"))
    args = parser.parse_args(argv)
    base = args.input
    (source, branches) = (load(base / "index.json"), load(base / "branches/index.json"))
    assert branches["source_index_sha256"] == sha(base / "index.json")
    (checked, source_games, continuation_games) = (0, 0, 0)
    (outcomes, reasons, candidate_scores) = (
        defaultdict(Counter),
        Counter(),
        defaultdict(list),
    )
    runtime = None
    raw_scores = {}
    for stage in (base, base / "branches"):
        folders = sorted(stage.glob("shard-*"))
        assert len(folders) == 32
        for shard, folder in enumerate(folders):
            (plan, complete) = (
                load(folder / "manifest.json"),
                load(folder / "complete.json"),
            )
            assert plan["shard"] == shard
            assert complete["manifest_sha256"] == sha(folder / "manifest.json")
            if stage == base:
                config = dict(plan)
                config.pop("shard")
                if runtime is not None:
                    assert config == runtime
                runtime = config
                assert complete["games"] == 64
                source_games += complete["games"]
            else:
                continuation_games += complete["games"]
                assert plan["index_sha256"] == sha(base / "index.json")
                config = dict(plan["runtime"])
                config.pop("pairs")
                expected_config = dict(runtime)
                expected_config.pop("pairs")
                expected_config.pop("seed")
                config.pop("seed")
                assert config == expected_config
            for filename, expected in complete["records"].items():
                path = folder / filename
                assert sha(path) == expected, str(path)
                checked += 1
                game = load(path)
                if stage == base:
                    replay = game["replay"]
                    reasons[replay["reason"]] += 1
                    if game["opponent"] != "misty":
                        score = (
                            0.5
                            if game["result"] == "1/2-1/2"
                            else float(
                                game["result"]
                                == ("1-0" if game["misty_side"] == "white" else "0-1")
                            )
                        )
                        outcomes[game["opponent"]][str(score)] += 1
                else:
                    root = plan["roots"][game["root"]]
                    key = (
                        root["source"],
                        root["ply"],
                        game["opponent"],
                        game["branch"],
                        game["repeat"],
                    )
                    assert key not in raw_scores
                    raw_scores[key] = game["score"]
    source_records = {row["file"]: row for row in source["records"]}
    for row in source_records.values():
        assert sha(base / row["file"]) == row["sha256"]
    reliability = defaultdict(Counter)
    (splits, strata) = (Counter(), Counter())
    for root in branches["roots"]:
        record = source_records[root["source"]]
        assert root["source_sha256"] == record["sha256"]
        assert root["partition"] == record["partition"]
        assert root["partition"] in ("train", "validation")
        assert root["ply"] in record["roots"]
        splits[root["partition"]] += 1
        strata[root["stratum"]] += 1
        for arm, scores in root["scores"].items():
            assert len(scores) == len(root["candidates"])
            assert all((len(samples) == 4 for samples in scores))
            assert all((x in (0.0, 0.5, 1.0) for samples in scores for x in samples))
            for branch, samples in enumerate(scores):
                for repeat, score in enumerate(samples):
                    assert (
                        raw_scores[root["source"], root["ply"], arm, branch, repeat]
                        == score
                    )
            candidate_scores[arm].extend((x for samples in scores for x in samples))
            tally = reliability[arm]
            tally["roots"] += 1
            tally["identical_outcome_everywhere"] += int(
                len({x for samples in scores for x in samples}) == 1
            )
            tally["different_candidate_means"] += int(
                len({sum(samples) for samples in scores}) > 1
            )
            for left in range(len(scores)):
                for right in range(left + 1, len(scores)):
                    first = sum(
                        (a - b for (a, b) in zip(scores[left][:2], scores[right][:2]))
                    )
                    last = sum(
                        (a - b for (a, b) in zip(scores[left][2:], scores[right][2:]))
                    )
                    tally["pairs"] += 1
                    if first and last:
                        tally["comparable"] += 1
                        tally["agreed"] += int(first * last > 0)
    report = dict(
        verified_game_hashes=checked,
        source_games=source_games,
        unique_games=source["games"],
        unique_roots=source["roots"],
        duplicate_trajectories=source["duplicates"],
        continuation_games=continuation_games,
        continuation_roots=dict(splits),
        strata=dict(strata),
        source_terminal_reasons=dict(reasons),
        misty_vs_learned={
            name: dict(
                counts=counts,
                score=sum((float(k) * v for (k, v) in counts.items()))
                / sum(counts.values()),
            )
            for (name, counts) in outcomes.items()
        },
        split_half=branches["split_half"],
        arms={
            arm: dict(counts, mean_score=fmean(candidate_scores[arm]))
            for (arm, counts) in reliability.items()
        },
        historical_failure_files=[
            str(p.relative_to(base)) for p in base.rglob("failure-*.json")
        ],
        runtime={
            key: runtime[key]
            for key in (
                "misty",
                "profile",
                "budget",
                "clock",
                "max_plies",
                "pairs",
                "python",
                "torch",
            )
        },
    )
    dest = base / "analysis"
    dest.mkdir(exist_ok=True)
    (dest / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    (fig, axes) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    names = list(splits)
    values = [branches["split_half"][name] for name in names]
    axes[0].bar(
        names, [100 * x["agreed"] / x["comparable"] for x in values], color="#306b93"
    )
    axes[0].set(
        ylabel="Agreement (%)",
        ylim=(0, 100),
        title="Action-gap sign agreement across seed halves",
    )
    for i, value in enumerate(values):
        axes[0].text(
            i,
            68,
            f"{value['agreed']}/{value['comparable']} comparable pairs",
            ha="center",
            fontsize=8,
        )
    arms = list(reliability)
    axes[1].bar(
        arms,
        [
            100
            * reliability[arm]["identical_outcome_everywhere"]
            / len(branches["roots"])
            for arm in arms
        ],
        color="#b46b42",
    )
    axes[1].set(
        ylabel="Roots (%)",
        ylim=(0, 100),
        title="Same outcome for every action and seed",
    )
    axes[1].text(
        0.5,
        90,
        f"{len(branches['roots'])} roots, four seeds per action and arm",
        ha="center",
        fontsize=8,
    )
    fig.savefig(dest / "target-reliability.png", dpi=160)
    plt.close(fig)
    print(json.dumps(report, indent=2))
