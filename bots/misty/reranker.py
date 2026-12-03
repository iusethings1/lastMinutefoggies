"""Run the fitted candidate correction inside the native Misty wire adapter."""

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import chess
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from referee import FowBoard, observation
from starters.shared.boosted_features import BoostedHistory
from starters.shared.moves import ObservationTracker
from experiments.collect.misty_selfplay import CHECKPOINTS
from experiments.common import digest
from experiments.provenance import source_matches
from rl.policy import load_policy
from bots.misty.features import FEATURES, Reranker, snapshot


def load_models(folder, arm):
    result = json.loads((folder / "results.json").read_text())
    if result["manifest_sha256"] != digest(folder / "manifest.json"):
        raise ValueError("Fit manifest changed")
    manifest = json.loads((folder / "manifest.json").read_text())
    for name, expected in manifest["code"].items():
        if not source_matches(name, expected):
            raise ValueError(f"Fit implementation changed: {name}")
    models = []
    for fit in result["fits"]:
        if fit["arm"] != arm:
            continue
        path = folder / fit["file"]
        if digest(path) != fit["sha256"]:
            raise ValueError("Reranker checkpoint changed")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["feature_names"] != list(FEATURES):
            raise ValueError("Reranker schema changed")
        model = Reranker(saved["context_size"], arm == "history")
        model.load_state_dict(saved["state_dict"])
        models.append(model.eval().requires_grad_(False))
    if len(models) != 2:
        raise ValueError("Expected the two-seed reranker ensemble")
    checkpoint = CHECKPOINTS["best320"]
    if digest(checkpoint[0]) != checkpoint[1]:
        raise ValueError("Frozen history encoder changed")
    policy, _ = load_policy(checkpoint[0])
    return models, policy.eval().requires_grad_(False)


def attach(strategy, models, policy, telemetry, seed):
    reset, own, opp, pick = (
        strategy.reset,
        strategy.observe_own_move,
        strategy.observe_opp_move,
        strategy.pick_move,
    )
    history = tracker = None
    ply = 0

    def reset_history(side, game_id=None):
        nonlocal history, tracker, ply
        reset(side, game_id)
        history, tracker, ply = BoostedHistory(side), ObservationTracker(side), 0
        initial = observation(FowBoard(), side)
        history.observe(initial, 0)
        tracker.observe(initial)

    def observe_view(observed):
        nonlocal ply
        ply += 1
        view = "".join(
            observed.visible_pieces[sq].symbol()
            if sq in observed.visible_pieces
            else "-"
            if sq in observed.visibility_mask
            else "?"
            for sq in chess.SQUARES
        )
        history.observe(view, ply)
        tracker.observe(view)

    def observe_own(move, observed):
        own(move, observed)
        history.record_move(move)
        tracker.record_move(move)
        observe_view(observed)

    def observe_opp(observed):
        opp(observed)
        observe_view(observed)

    @torch.inference_mode()
    def rerank(view):
        proxy = SimpleNamespace(pick_move=pick, _engine=strategy._engine)
        record = snapshot(
            proxy,
            view,
            history.encoded_tokens(tracker.rights),
            policy,
            seed + ply * 1000 + 71,
        )
        choice = record["native"]
        if record["status"] == "ok":
            native = torch.tensor(record["features"], dtype=torch.float32)
            context = torch.tensor(record["context"], dtype=torch.float32)
            scores = torch.stack([model(native, context) for model in models]).mean(0)
            choice = record["candidates"][int(scores.argmax())]
        if telemetry:
            with telemetry.open("a") as file:
                print(
                    json.dumps(
                        dict(
                            ply=ply,
                            status=record["status"],
                            native=record["native"],
                            choice=choice,
                            changed=choice != record["native"],
                        )
                    ),
                    file=file,
                )
        return chess.Move.from_uci(choice)

    (
        strategy.reset,
        strategy.observe_own_move,
        strategy.observe_opp_move,
        strategy.pick_move,
    ) = reset_history, observe_own, observe_opp, rerank


def main():
    from bots.misty import arena as wire

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--reranker-fit", type=Path, required=True)
    parser.add_argument(
        "--reranker-arm", choices=("history", "native_features"), default="history"
    )
    parser.add_argument("--reranker-telemetry", type=Path)
    args, rest = parser.parse_known_args()
    sys.argv[1:] = rest
    torch.set_num_threads(1)
    models, policy = load_models(args.reranker_fit, args.reranker_arm)

    class Profile:
        def __init__(self, base):
            self.base = base

        def build_strategy(self, **options):
            strategy = self.base.build_strategy(**options)
            attach(strategy, models, policy, args.reranker_telemetry, options["seed"])
            return strategy

    wire.PROFILES = {name: Profile(profile) for name, profile in wire.PROFILES.items()}
    wire.main()


if __name__ == "__main__":
    main()
