"""Equilibrium-pass cost on real search trees (Obscuro parity K2 gate).

For each (fixture game, ply) the engine searches deterministically (fixed
iterations, seeded) to build a tree, then runs ``--passes`` equilibrium passes
of one mode on that frozen tree. The tree is rebuilt for every mode, so all
modes start from the identical tree and solver state.

    python -m experiments.obscuro.bench_eq_pass --run-id k2-pruning
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

import chess

from experiments.obscuro.bench_replay import CORPUS, ROOT, load_moves

MODES = {
    "legacy_full": lambda eq, roots, w, persp: eq.equilibrium_pass_with(roots, persp, True),
    "cf": lambda eq, roots, w, persp: eq.equilibrium_pass_cf(roots, persp, w),
    "cf_pruned": lambda eq, roots, w, persp: eq.equilibrium_pass_cf(roots, persp, w, prune_zero_reach=True),
}
POSITIONS = [  # (game, perspective, ply) spanning opening, middlegame, endgame
    ("game-0007-L-tier1-black.jsonl", chess.WHITE, 11),
    ("game-0003-D-tier1-black.jsonl", chess.WHITE, 41),
    ("game-0000-W-tier1-white.jsonl", chess.WHITE, 91),
    ("game-0001-W-tier1-black.jsonl", chess.BLACK, 30),
]


def build_tree(game, perspective, ply, iterations, roots, seed):
    from fow_chess.engine_v2 import EngineV2
    from fow_chess.observation import observation_from_transition

    eng = EngineV2(perspective, rng=random.Random(seed), p_max_size=500_000)
    board = chess.Board()
    for move in load_moves(CORPUS / game)[: ply - 1]:
        prev = board.copy()
        board.push(move)
        obs = observation_from_transition(prev, board, perspective)
        if prev.turn == perspective:
            eng.observe_own_move(move, obs)
        else:
            eng.observe_opp_move(obs)
    assert board.turn == perspective, "ply must be a decision of the perspective side"
    eng.choose_move(iterations=iterations, i_sample_size=roots, time_budget_seconds=None)
    return eng


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--iterations", type=int, default=400)
    ap.add_argument("--roots", type=int, default=32)
    ap.add_argument("--passes", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    from bots.misty.arena import require_native
    require_native()
    out = ROOT / "out/obscuro/bench" / args.run_id
    if out.exists():
        print(f"ERROR: {out} exists; choose a new --run-id", file=sys.stderr)
        return 2
    out.mkdir(parents=True)
    rows = []
    for game, perspective, ply in POSITIONS:
        for mode, run in MODES.items():
            eng = build_tree(game, perspective, ply, args.iterations, args.roots, args.seed)
            eq, roots = eng._eq_engine, eng.last_solution.root_ids
            weights = [1.0 / len(roots)] * len(roots)
            before = eq.scope_stats()
            times = []
            for _ in range(args.passes):
                t0 = time.perf_counter()
                run(eq, roots, weights, perspective == chess.WHITE)
                times.append(time.perf_counter() - t0)
            after = eq.scope_stats()
            eng.close()
            row = {
                "game": game, "ply": ply, "mode": mode, "roots": len(roots),
                "nodes": after["nodes"], "internal_nodes": after["internal_nodes"],
                "visits_per_pass": (after["infoset_visits"] - before["infoset_visits"]) / args.passes,
                "median_pass_us": round(statistics.median(times) * 1e6, 1),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    (out / "passes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
