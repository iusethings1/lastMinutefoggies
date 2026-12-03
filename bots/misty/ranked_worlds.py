"""Use frozen learned weights for Misty's search-root world sample."""

import json
import os
from pathlib import Path
import sys
import time

import chess
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from referee import FowBoard, observation
from starters.shared.boosted_features import BoostedHistory
from starters.shared.moves import ObservationTracker
from experiments.common import digest
from experiments.train.misty_world_ranker import (
    CONFIG,
    OUT as FIT,
    WorldRanker,
    encode_board,
    orient_tokens,
)

POOL_SIZE, FLOOR = 256, 0.25


def load_rankers():
    torch.set_num_threads(1)
    fit = json.loads((FIT / "results.json").read_text())
    assert fit["manifest_sha256"] == digest(FIT / "manifest.json")
    models = []
    for info in fit["results"]:
        if info["mode"] != "marginal":
            continue
        file = FIT / info["file"]
        assert digest(file) == info["sha256"]
        checkpoint = torch.load(file, map_location="cpu", weights_only=True)
        assert checkpoint["config"] == CONFIG and checkpoint["mode"] == "marginal"
        model = WorldRanker(joint=False).eval().requires_grad_(False)
        model.load_state_dict(checkpoint["state_dict"])
        models.append(model)
    assert len(models) == 2
    return models


def visible_string(observation):
    return "".join(
        observation.visible_pieces[sq].symbol()
        if sq in observation.visible_pieces
        else "-"
        if sq in observation.visibility_mask
        else "?"
        for sq in chess.SQUARES
    )


class WorldWeights:
    def __init__(self, strategy, models, telemetry):
        self.strategy, self.models, self.telemetry = strategy, models, telemetry
        self.base_reset = strategy.reset
        self.base_own = strategy.observe_own_move
        self.base_opp = strategy.observe_opp_move
        self.base_pick = strategy.pick_move
        strategy.reset = self.reset
        strategy.observe_own_move = self.observe_own
        strategy.observe_opp_move = self.observe_opp
        strategy.pick_move = self.pick

    def reset(self, side, game_id=None):
        self.base_reset(side, game_id)
        self.side, self.ply = side, 0
        self.history = BoostedHistory(side)
        self.tracker = ObservationTracker(side)
        initial = observation(FowBoard(), side)
        self.history.observe(initial, self.ply)
        self.tracker.observe(initial)
        self.engine = self.strategy._engine
        self.base_sample = self.engine.enumerator.sample_root_fens
        self.engine.enumerator.sample_root_fens = self.sample
        self.pending = False

    def record_view(self, observed):
        self.ply += 1
        view = visible_string(observed)
        self.history.observe(view, self.ply)
        self.tracker.observe(view)

    def observe_own(self, move, observed):
        self.base_own(move, observed)
        self.history.record_move(move)
        self.tracker.record_move(move)
        self.record_view(observed)

    def observe_opp(self, observed):
        self.base_opp(observed)
        self.record_view(observed)

    def pick(self, view):
        current = self.tracker.current
        assert all(
            (current[sq] != "?") == (sq in view.visible_squares) for sq in chess.SQUARES
        )
        assert all(
            current[sq] == piece.symbol()
            for sq, piece in view.visible_piece_map.items()
        )
        self.pending = True
        try:
            return self.base_pick(view)
        finally:
            self.pending = False

    def sample(self, *, n, rng, weight_fn=None, pool_size=None):
        if (
            self.pending
            and rng is self.engine.rng
            and n == self.strategy._i_sample_size
            and weight_fn is None
        ):
            self.pending = False
            if self.engine.enumerator.size > n:
                weight_fn, pool_size = self.weights, POOL_SIZE
        return self.base_sample(n=n, rng=rng, weight_fn=weight_fn, pool_size=pool_size)

    @torch.inference_mode()
    def weights(self, fens):
        started = time.monotonic()
        tokens = self.history.encoded_tokens(self.tracker.rights)
        records, aux = orient_tokens(tokens, self.side)
        obs, extra = torch.from_numpy(records)[None], torch.from_numpy(aux)[None]
        boards = torch.tensor(
            [encode_board(fen, self.side) for fen in fens], dtype=torch.long
        )[None]
        valid = torch.ones((1, len(fens)), dtype=torch.bool)
        estimates = [
            model(obs, extra, boards, valid)[0][0].double().softmax(0)
            for model in self.models
        ]
        weights = FLOOR / len(fens) + (1 - FLOOR) * torch.stack(estimates).mean(0)
        assert torch.isfinite(weights).all()
        if self.telemetry:
            row = dict(
                kind="weighted_worlds",
                root_ply=self.ply,
                pool=len(fens),
                effective=float(1.0 / weights.square().sum()),
                wall_ms=1000 * (time.monotonic() - started),
            )
            with open(self.telemetry, "a") as output:
                print(json.dumps(row), file=output)
        return weights.tolist()


def main():
    from bots.misty import arena as wire

    models = load_rankers()
    telemetry = os.environ.get("FOW_WORLD_RANKER_TELEMETRY")

    class RankedProfile:
        def __init__(self, profile):
            self.profile = profile

        def build_strategy(self, **options):
            strategy = self.profile.build_strategy(**options)
            WorldWeights(strategy, models, telemetry)
            return strategy

    wire.PROFILES = {
        name: RankedProfile(profile) for name, profile in wire.PROFILES.items()
    }
    wire.main()


if __name__ == "__main__":
    main()
