"""Fixed-corpus replay benchmark for Misty / Obscuro-parity work (K1, M0).

Replays the real move sequence of each corpus game from one perspective. At
each of that side's turns the engine searches (``pick_move``) but the game's
recorded move is played, so every build sees identical histories. Belief
update time (``observe_*``) is recorded separately from search time.

    python -m experiments.obscuro.bench_replay --run-id m0-baseline \
        --profile v1.6 --budget 0.5 --belief-cap 500000 --seed 1

Writes ``out/obscuro/bench/<run-id>/{decisions.jsonl,summary.json}``.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import chess

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "vendor/misty/tests/fixtures/games/fow-eval-seed1"
_PROMO = {"queen": "q", "rook": "r", "bishop": "b", "knight": "n"}


def load_moves(path: Path) -> list[chess.Move]:
    moves = []
    for line in path.read_text().splitlines():
        event = json.loads(line) if line.strip() else {}
        if event.get("type") == "move-played":
            mv = event["move"]
            promo = _PROMO[mv["promotion"].lower()] if mv.get("promotion") else ""
            moves.append(chess.Move.from_uci(mv["from"] + mv["to"] + promo))
    return moves


def phase(ply: int) -> str:
    return "opening" if ply <= 20 else "middlegame" if ply <= 60 else "endgame"


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def _stockfish_id() -> str:
    path = os.environ.get("FOW_STOCKFISH") or shutil.which("stockfish")
    out = subprocess.run([path], input="uci\nquit\n", capture_output=True, text=True, timeout=30).stdout
    return next((l[8:] for l in out.splitlines() if l.startswith("id name ")), "unknown")


def _peak_rss_mb() -> dict:
    to_mb = 1 / 1024  # ru_maxrss is KiB on Linux
    return {
        "self": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * to_mb, 1),
        "children": round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * to_mb, 1),
    }


def replay_game(path: Path, perspective: chess.Color, args, profile) -> list[dict]:
    from fow_chess.observation import observation_from_transition
    from fow_chess.selfplay import PerspectiveView
    from fow_chess.visibility import visible_piece_map, visible_squares

    strategy = profile.build_strategy(
        seed=args.seed, time_budget_seconds=args.budget,
        p_max_size=args.belief_cap, capture_telemetry=True,
    )
    strategy.reset(perspective, game_id=path.name)
    engine = strategy._engine
    rows: list[dict] = []
    board = chess.Board()
    belief_ms = 0.0
    try:
        for ply, move in enumerate(load_moves(path)[: args.max_plies], start=1):
            prev = board.copy()
            if prev.king(chess.WHITE) is None or prev.king(chess.BLACK) is None:
                break
            if prev.turn == perspective:
                view = PerspectiveView(
                    perspective=perspective,
                    own_legal_moves=list(prev.pseudo_legal_moves),
                    visible_squares=visible_squares(prev, perspective),
                    visible_piece_map=visible_piece_map(prev, perspective),
                )
                t0 = time.monotonic()
                strategy.pick_move(view)
                pick_ms = (time.monotonic() - t0) * 1000
                sol = engine.last_solution
                eq = engine._eq_engine
                mem = eq.memory_stats() if eq is not None else {}
                scope = eq.scope_stats() if eq is not None and hasattr(eq, "scope_stats") else {}
                rows.append({
                    "game": path.name,
                    "perspective": "white" if perspective else "black",
                    "ply": ply,
                    "phase": phase(ply),
                    "belief_size": engine.enumerator.size,
                    "belief_status": engine.enumerator.status,
                    "belief_update_ms": round(belief_ms, 2),
                    "pick_ms": round(pick_ms, 2),
                    "search_loop_ms": round(sol.elapsed_seconds * 1000, 2) if sol else None,
                    "iterations": sol.iterations if sol else None,
                    "n_roots": sol.n_roots if sol else None,
                    "tree_nodes": mem.get("n_nodes"),
                    "infosets": mem.get("n_infosets"),
                    "internal_nodes": scope.get("internal_nodes"),
                    "kluss_keep": scope.get("kluss_keep"),
                    "visits_per_iter": round(scope["infoset_visits"] / sol.iterations, 1)
                    if scope and sol and sol.iterations else None,
                    "component_ms": {k: round(v, 2) for k, v in sol.component_ms.items()} if sol else {},
                    "expansion_stats": dict(getattr(sol, "expansion_stats", {}) or {}) if sol else {},
                    "policy_action": strategy.last_policy_action,
                    "peak_rss_mb": _peak_rss_mb(),
                })
                belief_ms = 0.0
            board.push(move)
            obs = observation_from_transition(prev, board, perspective)
            t0 = time.monotonic()
            try:
                if prev.turn == perspective:
                    strategy.observe_own_move(move, obs)
                else:
                    strategy.observe_opp_move(obs)
            except RuntimeError as error:
                # A capped belief that dropped the truth can become empty
                # (live play switches to a fallback bot here). Record and stop.
                if not str(error).startswith("P became empty after "):
                    raise
                rows.append({"game": path.name, "perspective": "white" if perspective else "black",
                             "ply": ply, "event": "belief_empty", "error": str(error)})
                break
            belief_ms += (time.monotonic() - t0) * 1000
    finally:
        strategy.close()
    return rows


def _quantiles(values: list[float]) -> dict:
    if not values:
        return {}
    values = sorted(values)
    pick = lambda q: values[min(len(values) - 1, int(q * len(values)))]
    return {"n": len(values), "mean": round(statistics.fmean(values), 2),
            "median": pick(0.5), "p90": pick(0.9), "p99": pick(0.99), "max": values[-1]}


def summarize(rows: list[dict]) -> dict:
    metrics = ("belief_update_ms", "pick_ms", "search_loop_ms", "iterations",
               "tree_nodes", "infosets", "internal_nodes", "kluss_keep",
               "visits_per_iter", "belief_size")
    events = [r for r in rows if "event" in r]
    rows = [r for r in rows if "event" not in r]
    groups = {"all": rows}
    for name in ("opening", "middlegame", "endgame"):
        groups[name] = [r for r in rows if r["phase"] == name]
    return {"belief_empty_events": len(events)} | {
        group: {m: _quantiles([r[m] for r in sel if r.get(m) is not None]) for m in metrics}
        | {"downsampled_decisions": sum(r["belief_status"] == "downsampled" for r in sel)}
        for group, sel in groups.items()
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--profile", default="v1.6")
    ap.add_argument("--budget", type=float, required=True)
    ap.add_argument("--belief-cap", type=lambda s: None if s == "exact" else int(s), required=True,
                    help="integer cap, or 'exact' for no cap")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--games", nargs="*", type=Path, default=sorted(CORPUS.glob("*.jsonl")))
    ap.add_argument("--perspective", choices=("white", "black", "both"), default="both")
    ap.add_argument("--max-plies", type=int, default=200)
    args = ap.parse_args()

    from bots.misty.arena import require_native
    from fow_chess.engine_profile import PROFILES

    require_native()
    os.environ["FOW_V2_CLOCK_TIME"] = "0"  # fixed per-move budget, as in arena.py
    out = ROOT / "out/obscuro/bench" / args.run_id
    if out.exists():
        print(f"ERROR: {out} exists; choose a new --run-id", file=sys.stderr)
        return 2
    out.mkdir(parents=True)
    profile = PROFILES[args.profile]
    sides = {"white": [chess.WHITE], "black": [chess.BLACK], "both": [chess.WHITE, chess.BLACK]}
    header = {
        "run_id": args.run_id, "argv": sys.argv[1:], "commit": _git("rev-parse", "HEAD"),
        "dirty": bool(_git("status", "--porcelain")), "profile": args.profile,
        "budget_s": args.budget, "belief_cap": args.belief_cap, "seed": args.seed,
        "stockfish": _stockfish_id(), "python": platform.python_version(),
        "platform": platform.platform(), "cpus": os.cpu_count(),
        "fow_env": {k: v for k, v in sorted(os.environ.items()) if k.startswith("FOW_")},
        "budget_excludes_belief_update": True,
    }
    rows: list[dict] = []
    with (out / "decisions.jsonl").open("w") as fh:
        for game in args.games:
            for side in sides[args.perspective]:
                for row in replay_game(game, side, args, profile):
                    fh.write(json.dumps(row) + "\n")
                    rows.append(row)
                print(f"{game.name} {'white' if side else 'black'}: {len(rows)} decisions so far", flush=True)
    (out / "summary.json").write_text(json.dumps({"header": header, "summary": summarize(rows)}, indent=2))
    print(json.dumps(summarize(rows)["all"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
