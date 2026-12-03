"""Use learned action values when native Misty values are close."""

import json
import os
from pathlib import Path
import sys

import chess
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.common import digest
from experiments.fit.misty_recurrent_actions import (
    ActionModel,
    OUT as FIT,
    SETTINGS,
    prepare,
)
from bots.misty.ranked_worlds import WorldWeights

MAX_GAP, LEARNED_WEIGHT, MIN_ADVANTAGE = 0.08, 0.30, 0.02


def load_models():
    torch.set_num_threads(1)
    path = FIT / "strong-results.json"
    fit = json.loads(path.read_text())
    assert fit["manifest_sha256"] == digest(FIT / "strong-manifest.json")
    result = []
    for record in fit["results"]:
        if record["arm"] != "regression":
            continue
        file = FIT / record["file"]
        assert digest(file) == record["sha256"]
        model = ActionModel().eval().requires_grad_(False)
        checkpoint = torch.load(file, weights_only=True, map_location="cpu")
        assert checkpoint["settings"] == SETTINGS and checkpoint["step"] == "strong"
        model.load_state_dict(checkpoint["state_dict"])
        result.append(model)
    assert len(result) == 2
    return result


def proposed_move(moves, native_values, learned, current):
    scores = {
        move: native_values[move] + LEARNED_WEIGHT * score
        for move, score in zip(moves, learned)
    }
    choice = max(moves, key=lambda move: scores[move])
    return choice if scores[choice] - scores[current] >= MIN_ADVANTAGE else current


class LearnedTiebreak(WorldWeights):
    def reset(self, side, game_id=None):
        super().reset(side, game_id)
        self.legal = ()
        self.native_guard = self.engine._catastrophe_prune
        self.engine._catastrophe_prune = self.guard

    def pick(self, view):
        self.legal = tuple(view.own_legal_moves)
        try:
            return super().pick(view)
        finally:
            self.legal = ()

    def sample(self, *, n, rng, weight_fn=None, pool_size=None):
        return self.base_sample(n=n, rng=rng, weight_fn=weight_fn, pool_size=pool_size)

    @torch.inference_mode()
    def guard(self, move, values, fraction, strategy):
        current = self.native_guard(move, values, fraction, strategy)
        if (
            current not in self.legal
            or current not in values
            or values[current] >= 0.95
        ):
            return current
        pool = [
            candidate
            for candidate in self.legal
            if candidate in values
            and candidate.promotion in (None, chess.QUEEN)
            and abs(values[candidate] - values[current]) <= MAX_GAP
        ]
        if current not in pool or len(pool) < 2:
            return current
        tokens = self.history.encoded_tokens(self.tracker.rights)
        ids = [candidate.from_square * 64 + candidate.to_square for candidate in pool]
        zeros = [0.0] * len(ids)
        obs, aux, oriented, *_ = prepare(
            dict(tokens=tokens, moves=ids, value=zeros, risk=zeros)
        )
        learned = torch.stack(
            [
                model(obs[None], aux[None], oriented[None])[0, :, 0]
                for model in self.models
            ]
        ).mean(0)
        choice = proposed_move(pool, values, learned.tolist(), current)
        accepted = False
        if choice != current:
            rng_state = self.engine.rng.getstate()
            try:
                checked = choice
                if os.environ.get("FOW_COMMIT_MATERIAL_GUARD") == "1":
                    checked = self.engine._commit_material_check(checked, values)
                accepted = (
                    checked == choice
                    and self.native_guard(checked, values, fraction, strategy) == choice
                )
            finally:
                self.engine.rng.setstate(rng_state)
        if self.telemetry:
            with open(self.telemetry, "a") as file:
                print(
                    json.dumps(
                        dict(
                            ply=self.ply,
                            candidates=len(pool),
                            native=current.uci(),
                            proposed=choice.uci(),
                            accepted=accepted,
                        )
                    ),
                    file=file,
                )
        return choice if accepted else current


def main():
    from bots.misty import arena as wire

    models = load_models()
    telemetry = os.environ.get("FOW_LEARNED_TIEBREAK_TELEMETRY")

    class LearnedProfile:
        def __init__(self, profile):
            self.profile = profile

        def build_strategy(self, **options):
            strategy = self.profile.build_strategy(**options)
            LearnedTiebreak(strategy, models, telemetry)
            return strategy

    wire.PROFILES = {
        name: LearnedProfile(profile) for name, profile in wire.PROFILES.items()
    }
    wire.main()


if __name__ == "__main__":
    main()
