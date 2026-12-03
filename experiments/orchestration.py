"""Balanced collection and the canonical PPO generator lifecycle."""

import dataclasses
import random
import time
import torch
from rl.rollout import collect, Batch


def collect_balanced(request, opponents, collector=collect):
    """Exactly eight games/opponent/update, four per color; shuffle color-pairs."""
    a = request["args"]
    if a.games_per_update % (2 * len(opponents)):
        raise ValueError(
            "Balanced collection needs an equal even game count per opponent"
        )
    schedule = list(range(len(opponents))) * (
        a.games_per_update // (2 * len(opponents))
    )
    random.shuffle(schedule)
    batches = []
    reports = []
    for index in schedule:
        (batch, games) = collector(
            request["model"],
            [opponents[index]],
            2,
            a.temperature,
            a.gamma,
            a.gae_lambda,
            a.max_plies,
            a.base_time,
            a.increment,
            request["replay"],
        )
        batches.append(batch)
        reports.extend(games)
    return (
        Batch(
            **{
                f.name: torch.cat([getattr(b, f.name) for b in batches])
                for f in dataclasses.fields(Batch)
            }
        ),
        reports,
    )


def drive_balanced(steps, opponents, expected_names, on_start=None):
    """Preserve generator cleanup and verify every opponent's color balance."""
    try:
        request = next(steps)
        if on_start is not None:
            on_start(request)
        while True:
            started = time.perf_counter()
            batch, reports = collect_balanced(request, opponents)
            for name in expected_names:
                games = [g for g in reports if g["opponent"] == name]
                assert (
                    len(games) == 8 and sum(g["color"] == "white" for g in games) == 4
                )
            request = steps.send((batch, reports, time.perf_counter() - started))
    except StopIteration:
        pass
    except BaseException as error:
        try:
            steps.throw(error)
        except (StopIteration, GeneratorExit):
            pass
        raise
    finally:
        steps.close()


def run_logged(
    arguments, name, *, python=None, mode="a", environment=None, announce=True
):
    """Execute one checked stage with separate stdout/stderr and its original log mode."""
    import os
    from pathlib import Path
    import subprocess
    from experiments.common import ROOT

    executable = Path(python) if python is not None else ROOT / ".venv/bin/python"
    with (
        (ROOT / "logs" / (name + ".out")).open(mode) as stdout,
        (ROOT / "logs" / (name + ".err")).open(mode) as stderr,
    ):
        if announce:
            print("Starting", name, flush=True)
        subprocess.run(
            [str(executable), "-u", *map(str, arguments)],
            cwd=ROOT,
            env=os.environ if environment is None else environment,
            stdout=stdout,
            stderr=stderr,
            check=True,
        )
