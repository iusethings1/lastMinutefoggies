"""Freeze source identities and reproduce bounded Obscuro P0 audit observations.

Run in the documented CPython/native environment. This reports existing
behavior; it does not fix the engine or certify mathematical parity.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def source_files():
    files = []
    for folder in ("vendor/misty", "bots/misty", "starters/shared"):
        for p in (ROOT / folder).rglob("*"):
            if not p.is_file() or any(x in p.parts for x in ("target", "__pycache__")):
                continue
            if p.suffix in (".py", ".rs", ".toml", ".lock", ".json", ".jsonl") or p.name == "LICENSE":
                files.append(p)
    files.extend(ROOT / p for p in (
        "referee.py", "uniform_random.py", "analysis/obscuro_p0_audit.py",
        "docs/papers/obscuro_paper.pdf", "experiments/components/misty_config.py",
        "experiments/components/native_commands.py",
        "experiments/fixtures/misty_guard_reversals.json",
    ))
    return sorted(set(files))


def observations():
    import chess
    import fow_chess
    from fow_chess.cfr.gt_cfr import GTCFRTreeNode, _nonuniform_resolve_alpha
    from fow_chess.cfr.kluss import kluss_keep_mask
    from fow_chess.cfr.purification import purify_strategy, select_regime
    from fow_chess.engine_profile import PROFILES
    assert Path(fow_chess.__file__).resolve().parent == ROOT / "vendor/misty/src/fow_chess"

    final = {"a": .6, "b": .3, "c": .1}
    history = [final, final, {"a": .7, "b": .3}, final]
    actual = purify_strategy(final, history, 1, max_actions=3).strategy
    assert abs(actual["a"] - 2 / 3) < 1e-12
    assert abs(actual["b"] - 1 / 3) < 1e-12
    mass = dict(actual=actual, paper_expected={"a": .7, "b": .3})

    final = {"a": .4, "b": .3, "c": .2, "d": .1}
    history = [final, final, {"a": .6, "c": .3, "d": .1}, final]
    actual = purify_strategy(final, history, 1, max_actions=3).strategy
    assert set(actual) == {"a", "c"}
    eligible = dict(actual=actual, proposed_prose_interpretation={"a": .7, "c": .2, "d": .1})

    # A deep descendant of the current infoset is retained by downward closure,
    # but the existing helper's distance cutoff drops the last node of this chain.
    nodes = [GTCFRTreeNode(truth=chess.Board(), to_move=i % 2 == 0,
                         obs_history_white=("w", i), obs_history_black=("b", i), depth=i)
             for i in range(6)]
    for parent, child in zip(nodes, nodes[1:]):
        parent.children[chess.Move.from_uci("a2a3")] = child
    _, keep = kluss_keep_mask([nodes[0]], {nodes[0].info_set_id()}, k=2)
    assert sorted(keep) == [0, 1, 2, 3]

    class Reach:
        def reach(self, world):
            return [.9, .1][world]
    alpha = _nonuniform_resolve_alpha(Reach(), [0, 1])
    assert all(abs(x-y) < 1e-12 for x, y in zip(alpha, [.7, .3]))
    profile = asdict(PROFILES["v1.6"])
    assert not profile["carryover_subtree"] and not profile["structural_carry"]
    return dict(
        purification_mass_transfer=mass, stable_support_selection=eligible,
        descendant_scope=dict(actual_kept_depths=sorted(keep), expected_descendant_depths=list(range(6)),
                              limitation="Python scope helper probe; native scope also requires independent fixtures"),
        nonuniform_alpha=dict(actual=alpha, expected=[.7, .3], status="formula verified on singleton fixture"),
        auto_commit_regime=dict(max_actions=select_regime({"a": .2, "b": .1}),
                                inputs="action values only; no final gadget regime input"),
        v1_6_profile=profile,
    )


def replay(guard, iterations, plies):
    """Fixed-iteration, public-start history replay; no scored strength claim."""
    import chess
    from bots.misty.arena import misty_observation
    from bots.misty.king_safe_prune import install
    from fow_chess.engine_profile import PROFILES
    from fow_chess.observation import observation_from_transition
    from fow_chess.selfplay import PerspectiveView
    from referee import FowBoard, fow_moves, observation

    os.environ["FOW_V2_CLOCK_TIME"] = "0"
    strategy = PROFILES["v1.6"].build_strategy(
        seed=3120301, time_budget_seconds=None, p_max_size=500000, iterations=iterations)
    strategy.reset(chess.WHITE)
    if guard == "king-safe-prune-v1":
        install(strategy._engine)
    board = FowBoard()
    moves, details = [], []
    try:
        for ply in range(plies):
            before = board.copy()
            if board.turn == chess.WHITE:
                obs = misty_observation(observation(board, chess.WHITE), None, chess.WHITE, False, None)
                move = strategy.pick_move(PerspectiveView(
                    chess.WHITE, list(fow_moves(board)), obs.visibility_mask, obs.visible_pieces, 30000, 1000))
                sol = strategy._engine.last_solution
                details.append(dict(ply=ply, move=move.uci(), belief_size=strategy._engine.enumerator.size,
                                    iterations=sol.iterations if sol else None,
                                    roots=sol.n_roots if sol else None,
                                    nodes=sol.total_tree_nodes if sol else None))
            else:
                # Frozen executable-free opponent, for replay reproducibility only.
                move = sorted(fow_moves(board), key=lambda m: m.uci())[0]
            assert move in fow_moves(board)
            board.push(move)
            obs = observation_from_transition(before, board, chess.WHITE)
            if before.turn == chess.WHITE:
                strategy.observe_own_move(move, obs)
            else:
                strategy.observe_opp_move(obs)
            moves.append(move.uci())
            if board.king(chess.WHITE) is None or board.king(chess.BLACK) is None:
                break
        return dict(guard=guard, seed=3120301, iteration_cap=iterations, requested_plies=plies,
                    moves=moves, native_decisions=details, final_fen=board.fen(),
                    opponent="lexicographically first legal move; development replay only",
                    evidence="bounded fixed-work history replay, not a match or strength estimate")
    finally:
        strategy.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replay-guard", choices=["upstream", "king-safe-prune-v1"])
    args = parser.parse_args()
    # Preserve only the evaluator and strict native gate; profiles must not inherit
    # unrelated ambient FOW experiment toggles.
    for key in list(os.environ):
        if key.startswith("FOW_") and key not in ("FOW_STOCKFISH", "FOW_REQUIRE_RUST"):
            del os.environ[key]
    if args.replay_guard:
        first = replay(args.replay_guard, iterations=20, plies=8)
        second = replay(args.replay_guard, iterations=20, plies=8)
        assert first == second, "fixed-work replay changed across fresh engine instances"
        save(args.output, dict(repeat_identical=True, replay=first))
        print(f"{args.replay_guard}: two identical {len(first['moves'])}-ply replays")
        return

    import fow_rust
    from fow_chess.rust_health import require
    require(strict=True)
    report = observations()
    args.output.mkdir(parents=True, exist_ok=True)
    save(args.output / "observations.json", report)
    files = source_files()
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in files}
    snapshot = args.output / "source-snapshot"
    for p in files:
        dest = snapshot / p.relative_to(ROOT)
        if dest.exists():
            assert sha(dest) == sha(p), f"Frozen source changed: {p}"
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dest)
    native = Path(fow_rust.__file__).resolve()
    binaries = list(native.parent.glob("*.so")) if native.suffix != ".so" else [native]
    assert len(binaries) == 1
    stockfish = Path(os.environ["FOW_STOCKFISH"])
    network = stockfish.with_name("nn-3475407dc199.nnue")
    identity = dict(schema=1, status="P0 audit evidence; not a validated reproduction",
                    head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                    upstream_base="5ba2c31e52868ba79e34e3eb2e042e14847ab4a9",
                    python=sys.version, platform=platform.platform(), machine=platform.machine(),
                    source_hashes=hashes, native_sha256=sha(binaries[0]),
                    stockfish_sha256=sha(stockfish), stockfish_network_sha256=sha(network),
                    stockfish_uci=subprocess.check_output([str(stockfish)], input="uci\nquit\n", text=True),
                    profile=report["v1_6_profile"],
                    baseline_arms=[dict(profile="v1.6", guard_policy=g, belief_cap=500000)
                                   for g in ("upstream", "king-safe-prune-v1")],
                    reproduction_profile_status="proposed only; contract specifies intended behavior")
    save(args.output / "identity.json", identity)
    print(f"Frozen {len(hashes)} source/reference files; four gap probes and one alpha check recorded")


if __name__ == "__main__":
    main()
