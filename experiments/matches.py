"""Shared color-paired execution for frozen native-Misty challengers."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from experiments.common import load, save
from experiments.statistics import interval


def color_tasks(seeds):
    return [(seed, color) for seed in seeds for color in ("white", "black")]


def native_game(
    task,
    *,
    output,
    candidate,
    telemetry_tag,
    names,
    telemetry_env=None,
    telemetry_suffix=None,
    prefix_failure=False,
):
    from rl.game import Command, play_game
    from experiments.components.native_commands import BOT, command

    seed, color = task
    stem = f"{seed}-{color}"
    path = output / f"{stem}.json"
    if path.exists():
        return load(path)["summary"]
    argv = list(command(2 * seed, output / f"{stem}-{telemetry_tag}.jsonl").argv)
    argv[argv.index(str(BOT))] = str(candidate)
    if telemetry_env:
        argv.insert(1, f"{telemetry_env}={output / f'{stem}-{telemetry_suffix}.jsonl'}")
    player = Command(tuple(argv))
    control = command(2 * seed + 1, output / f"{stem}-control.jsonl")
    white, black = (player, control) if color == "white" else (control, player)
    white_name, black_name = names if color == "white" else names[::-1]
    replay = play_game(
        white,
        black,
        base=180.0,
        increment=2.0,
        max_plies=1000,
        white_name=white_name,
        black_name=black_name,
    )
    result = replay["result"]
    assert result in ("1-0", "0-1", "1/2-1/2")
    score = (
        0.5
        if result == "1/2-1/2"
        else float(result == ("1-0" if color == "white" else "0-1"))
    )
    row = dict(
        seed=seed,
        color=color,
        result=result,
        reason=replay["reason"],
        score=score,
        failure=replay.get("failedSide"),
        plies=len(replay["frames"]) - 1,
    )
    save(path, dict(summary=row, replay=replay))
    print(row, flush=True)
    if row["failure"] and not row["reason"].startswith("Time forfeit"):
        raise RuntimeError(
            f"{stem}: {row['reason']}" if prefix_failure else row["reason"]
        )
    return row


def paired_summary(rows):
    scores = np.array([row["score"] for row in rows]).reshape(-1, 2)
    return dict(
        wld=[int((scores == s).sum()) for s in (1, 0, 0.5)],
        score=float(scores.mean()),
        interval=interval(scores.mean(1)[None, :]),
        by_color=scores.mean(0).tolist(),
        termination=dict(Counter(row["reason"] for row in rows)),
    )


def run_color_pairs(worker, seeds, workers=2):
    tasks = color_tasks(seeds)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(worker, tasks))
    assert [(row["seed"], row["color"]) for row in rows] == tasks
    return rows, paired_summary(rows)
