"""Probe a high-confidence king rescue after Misty's normal move choice."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from referee import FowBoard

SCOUT_WORLDS, CONFIRM_WORLDS = 32, 256
TRIGGER_RISK, MAX_ESCAPE_RISK = 0.50, 0.10


@dataclass(frozen=True)
class Rescue:
    move: object
    status: str
    scout_risk: float | None = None
    original_risk: float | None = None
    rescued_risk: float | None = None


def danger(worlds, move):
    fatal, legal = 0, 0
    for board in worlds:
        if not board.is_pseudo_legal(move) and move not in board.pseudo_legal_moves:
            continue
        legal += 1
        board.push(move)
        try:
            king = board.king(not board.turn)
            if king is None or board.is_attacked_by(board.turn, king):
                fatal += 1
        finally:
            board.pop()
    return fatal / legal if legal == len(worlds) and legal else None


def choose_rescue(enumerator, original, values, legal_moves, seed):
    if original not in values or len(values) < 2 or not enumerator.size:
        return Rescue(original, "unsupported")
    rng = random.Random(seed)
    scout = [
        FowBoard(fen) for fen in enumerator.sample_root_fens(n=SCOUT_WORLDS, rng=rng)
    ]
    initial = danger(scout, original)
    if initial is None or initial < TRIGGER_RISK:
        return Rescue(original, "scout", initial)
    worlds = scout
    if len(scout) < enumerator.size:
        worlds = [
            FowBoard(fen)
            for fen in enumerator.sample_root_fens(n=CONFIRM_WORLDS, rng=rng)
        ]
    confirmed = danger(worlds, original)
    if confirmed is None or confirmed < TRIGGER_RISK:
        return Rescue(original, "confirmation", initial, confirmed)
    ranked = sorted(
        (move for move in legal_moves if move in values and move != original),
        key=lambda move: (-values[move], move.uci()),
    )
    for move in ranked:
        alternative = danger(worlds, move)
        if alternative is not None and alternative <= MAX_ESCAPE_RISK:
            return Rescue(move, "rescue", initial, confirmed, alternative)
    return Rescue(original, "no_escape", initial, confirmed)


def install_strategy(strategy, seed, telemetry=None):
    native = strategy.pick_move
    decisions = 0

    def choose(view):
        nonlocal decisions
        started = time.monotonic()
        original = native(view)
        decisions += 1
        engine = strategy._engine
        solution = engine.last_solution
        if solution is None or strategy.last_policy_action is not None:
            return original
        result = choose_rescue(
            engine.enumerator,
            original,
            solution.action_values_at_root,
            view.own_legal_moves,
            seed + 89113 * decisions,
        )
        if telemetry:
            with open(telemetry, "a") as output:
                print(
                    json.dumps(
                        dict(
                            kind="king_rescue",
                            original=original.uci(),
                            move=result.move.uci(),
                            status=result.status,
                            scout_risk=result.scout_risk,
                            original_risk=result.original_risk,
                            rescued_risk=result.rescued_risk,
                            total_ms=1000 * (time.monotonic() - started),
                        )
                    ),
                    file=output,
                )
        return result.move

    strategy.pick_move = choose


def main():
    from bots.misty import arena as wire

    class RescueProfile:
        def __init__(self, native):
            self.native = native

        def build_strategy(self, **options):
            strategy = self.native.build_strategy(**options)
            telemetry = None
            if "--telemetry" in sys.argv:
                telemetry = sys.argv[sys.argv.index("--telemetry") + 1]
            install_strategy(strategy, options["seed"], telemetry)
            return strategy

    wire.PROFILES = {
        name: RescueProfile(profile) for name, profile in wire.PROFILES.items()
    }
    wire.main()


if __name__ == "__main__":
    main()
