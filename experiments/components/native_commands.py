"""Observation-wire command construction for optional native leaf comparisons."""

from pathlib import Path


from rl.game import Command


from experiments.components.misty_config import (
    ACTOR,
    BELIEF_CAP,
    BOT,
    EXTERNAL,
    MISTY,
    PROFILE,
    SITE,
    STOCKFISH,
)


PYTHON = Path("/Users/jesuscaraball0/miniforge3/bin/python3")


WEIGHT, BUDGET = 0.25, 0.5


def command(seed, telemetry, model=None):
    paths = (MISTY / "src", SITE, EXTERNAL / "misty-hybrid-python")
    argv = (
        "env",
        "PYTHONDONTWRITEBYTECODE=1",
        "RAYON_NUM_THREADS=2",
        "PYTHONPATH=" + ":".join(map(str, paths)),
        f"FOW_STOCKFISH={STOCKFISH}",
        str(PYTHON),
        str(BOT),
        "--profile",
        PROFILE,
        "--budget",
        str(BUDGET),
        "--belief-cap",
        str(BELIEF_CAP),
        "--seed",
        str(seed),
        "--telemetry",
        str(telemetry),
        "--fallback-checkpoint",
        str(ACTOR),
    )
    if model:
        argv += ("--value-checkpoint", str(model), "--value-weight", str(WEIGHT))
    return Command(argv)
