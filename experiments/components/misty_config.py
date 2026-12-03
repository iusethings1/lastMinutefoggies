"""Pinned native engine settings and historical artifact locations."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


from experiments.components.risk_model import ACTOR, ACTOR_HASH


EXTERNAL = ROOT / "out/external"


MISTY_COMMIT = "5ba2c31e52868ba79e34e3eb2e042e14847ab4a9"


MISTY = EXTERNAL / "misty-5ba2c31"


SITE = EXTERNAL / "misty-python"


STOCKFISH = EXTERNAL / "stockfish14/src/stockfish"


OUT = ROOT / "out/experiments/misty-best320-20261112"


BOT = ROOT / "bots/misty/arena.py"


PROFILE, BELIEF_CAP = "v1.6", 500_000


PSRO_PANEL = ROOT / "out/experiments/psro-best3900-fresh-panel-20261111"
STOCKFISH_LEAF_RESULTS = ROOT / "out/experiments/stockfish-leaf-20261112"
LOCKED_ACTION_VALUES = ROOT / "out/experiments/action-value-expanded-20261111"
