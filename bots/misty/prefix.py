"""Replay a prescribed prefix while keeping the Misty wire history current."""

import argparse
import json
from pathlib import Path
import sys

import chess

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from bots.misty import arena as wire
from bots.misty import fallback as fallback


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--forced-prefix", type=Path, required=True)
    args, remainder = parser.parse_known_args()
    forced = tuple(
        chess.Move.from_uci(move) for move in json.loads(args.forced_prefix.read_text())
    )
    sys.argv[1:] = remainder

    class PrefixFallback(fallback.Best320Fallback):
        def observe(self, view, ply):
            super().observe(view, ply)
            self.ply = ply

        def act(self, remaining):
            if self.ply >= len(forced):
                return super().act(remaining)
            move = forced[self.ply]
            self.record_move(move)
            return move

    class PrefixProfile:
        def __init__(self, profile):
            self.profile = profile

        def build_strategy(self, **options):
            strategy = self.profile.build_strategy(**options)
            reset, pick = strategy.reset, strategy.pick_move
            ply = 0

            def reset_at_start(side, game_id=None):
                nonlocal ply
                ply = 0 if side else 1
                return reset(side, game_id)

            def pick_or_replay(view):
                nonlocal ply
                index = ply
                ply += 2
                return forced[index] if index < len(forced) else pick(view)

            strategy.reset, strategy.pick_move = reset_at_start, pick_or_replay
            return strategy

    fallback.Best320Fallback = PrefixFallback
    wire.PROFILES = {
        name: PrefixProfile(profile) for name, profile in wire.PROFILES.items()
    }
    wire.main()


if __name__ == "__main__":
    main()
