"""Sample and record on-policy interventions in native Misty's wire adapter."""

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
from rl.misty_model import candidate_tensor, load
from rl.policy import load_policy
from bots.misty.features import snapshot
from starters.shared.boosted_features import BoostedHistory
from starters.shared.moves import ObservationTracker


def attach(strategy, controller, proposer, record, seed, native_only):
    reset, own, opp, pick = strategy.reset, strategy.observe_own_move, strategy.observe_opp_move, strategy.pick_move
    history = tracker = None
    ply = 0
    generator = torch.Generator().manual_seed(seed ^ 0x47A1)

    def reset_history(side, game_id=None):
        nonlocal history, tracker, ply
        reset(side, game_id)
        history, tracker, ply = BoostedHistory(side), ObservationTracker(side), 0
        view = observation(FowBoard(), side)
        history.observe(view, 0)
        tracker.observe(view)

    def observe_view(obs):
        nonlocal ply
        ply += 1
        view = ''.join(obs.visible_pieces[sq].symbol() if sq in obs.visible_pieces else
                       '-' if sq in obs.visibility_mask else '?' for sq in chess.SQUARES)
        history.observe(view, ply)
        tracker.observe(view)

    def observe_own(move, obs):
        own(move, obs)
        history.record_move(move)
        tracker.record_move(move)
        observe_view(obs)

    def observe_opp(obs):
        opp(obs)
        observe_view(obs)

    @torch.inference_mode()
    def intervene(view):
        if native_only:
            return pick(view)
        tokens = history.encoded_tokens(tracker.rights)
        result = snapshot(SimpleNamespace(pick_move=pick, _engine=strategy._engine), view,
                          tokens, proposer, seed + ply * 1000 + 71)
        if result['status'] != 'ok':
            return chess.Move.from_uci(result['native'])
        native, mask = candidate_tensor(result['features'])
        distribution, value = controller(torch.tensor([tokens], dtype=torch.uint8), native[None], mask[None])
        action = torch.multinomial(distribution.probs[0], 1, generator=generator).squeeze(0)
        move = result['candidates'][int(action)]
        # Commit this decision before the wire response. Referee termination uses SIGTERM.
        row = dict(ply=ply, tokens=tokens, features=result['features'], candidates=result['candidates'],
                   action=int(action), log_probability=float(distribution.log_prob(action)),
                   value=float(value[0]), move=move, native=result['native'])
        with record.open('a') as file:
            file.write(json.dumps(row, separators=(',', ':')) + '\n')
        return chess.Move.from_uci(move)

    strategy.reset, strategy.observe_own_move, strategy.observe_opp_move, strategy.pick_move = reset_history, observe_own, observe_opp, intervene


def main():
    from bots.misty import arena as wire

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--controller', type=Path, required=True)
    parser.add_argument('--initial-policy', type=Path, required=True)
    parser.add_argument('--record', type=Path, required=True)
    parser.add_argument('--native-only', action='store_true')
    args, rest = parser.parse_known_args()
    sys.argv[1:] = rest
    torch.set_num_threads(1)
    controller, _ = load(args.controller, args.initial_policy)
    controller.requires_grad_(False)
    proposer, _ = load_policy(args.initial_policy)
    proposer.requires_grad_(False)

    class Profile:
        def __init__(self, base):
            self.base = base

        def build_strategy(self, **options):
            strategy = self.base.build_strategy(**options)
            attach(strategy, controller, proposer, args.record, options['seed'], args.native_only)
            return strategy

    wire.PROFILES = {name: Profile(base) for name, base in wire.PROFILES.items()}
    wire.main()


if __name__ == '__main__':
    main()
