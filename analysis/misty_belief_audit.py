"""Replay native belief updates on saved histories, without running search.

Requires the existing Python 3.13 native extension:
PYTHONPATH=out/external/misty-python:out/external/misty-5ba2c31/src \
  RAYON_NUM_THREADS=2 python3.13 -m analysis.misty_belief_audit

Inputs are exported by the failure audit. Actual boards are queried only AFTER
the observation-only update, to measure support; they never construct beliefs.
"""
import hashlib
import json
import logging
import math
import os
import random
import sys
import time
from pathlib import Path

os.environ['FOW_BOTTOMK_EXPANSION'] = '1'
import chess
import fow_rust
from fow_chess.observation import Observation
from fow_chess.p_enum.enumerator import PEnumerator
from fow_chess.p_enum.fen import belief_fen
from referee import FowBoard

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'out/experiments/misty-failure-audit-20261127'


def obs_from_view(view, previous, side, opponent_moved, last_move):
    pieces = {s: chess.Piece.from_symbol(c) for s, c in enumerate(view) if c not in '?-'}
    mask = chess.SquareSet(s for s, c in enumerate(view) if c != '?')
    captured = landing = None
    if opponent_moved:
        own = 'PNBRQK' if side else 'pnbrqk'
        lost = [s for s, c in enumerate(previous) if c in own and view[s] not in own]
        assert len(lost) <= 1
        if lost:
            captured = lost[0]
            double = (previous[captured].lower() == 'p' and last_move is not None
                      and last_move.to_square == captured
                      and abs(last_move.from_square - last_move.to_square) == 16)
            if not double or (captured in pieces and pieces[captured].color != side):
                landing = captured
    return Observation(mask, pieces, captured, landing)


def native_probe(enum, board, data):
    """Fresh root search, not historical replay and not a new game."""
    from fow_chess.engine_profile import PROFILES
    os.environ['FOW_V2_CLOCK_TIME'] = '0'
    os.environ['FOW_STOCKFISH'] = str(ROOT / 'out/external/stockfish14/src/stockfish')
    strategy = PROFILES['v1.6'].build_strategy(seed=271127, time_budget_seconds=.5,
                                             p_max_size=500000)
    strategy.reset(data['side'] == 'white')
    engine = strategy._engine
    engine.enumerator = enum
    engine._observed_plies = data['terminal_ply']
    stages = []
    for name in ['_commit_material_check', '_catastrophe_prune']:
        original = getattr(engine, name)
        def wrapped(move, values, *args, _name=name, _original=original):
            result = _original(move, values, *args)
            stages.append(dict(stage=_name, before=move.uci(), after=result.uci()))
            return result
        setattr(engine, name, wrapped)
    try:
        move = engine.choose_move(iterations=strategy._iterations, i_sample_size=strategy._i_sample_size,
                                  time_budget_seconds=.5, max_actions=strategy._max_actions,
                                  kluss_k=strategy._kluss_k, use_rust_eq=strategy._use_rust_eq,
                                  use_rust_tree=strategy._use_rust_tree,
                                  legal_moves=list(board.generate_pseudo_legal_moves()))
        solution = engine.last_solution
        return dict(seed=271127, budget=.5, observed_plies=engine._observed_plies,
                    move=move.uci(), stages=stages,
                    values={m.uci(): v for m, v in solution.action_values_at_root.items()},
                    strategy={m.uci(): p for m, p in solution.strategy_at_root.items()},
                    iterations=solution.iterations, roots=solution.n_roots)
    finally:
        strategy.close()


def audit(path, root_probe=False):
    data = json.loads(path.read_text())
    side = data['side'] == 'white'
    frames = data['frames']
    target = data['terminal_ply']
    records = {r['ply']: r for r in data['transitions']}
    enum = PEnumerator(side, max_size=500000, use_rust_state=True)
    assert enum.uses_rust_state and enum._bottomk
    rows, checks, previous, last_move = [], [], None, None
    board = FowBoard()
    exhausted = None
    start = time.monotonic()
    for ply, frame in enumerate(frames[:target + 1]):
        if ply:
            move = chess.Move.from_uci(frame['move'])
            board.push(move)
            opponent = ((ply - 1) % 2 == 0) != side
            obs = obs_from_view(frame[data['side']], previous, side, opponent, last_move)
            try:
                if opponent:
                    enum.update_opp_move(obs)
                else:
                    enum.update_own_move(last_move, obs)
            except RuntimeError as error:
                assert str(error).startswith('P became empty after ')
                exhausted = dict(ply=ply, error=str(error))
                break
        # Membership labels at downsampling events and the last four own turns.
        is_own = (ply % 2 == 0) == side
        probe = enum.last_was_downsampled or (is_own and ply >= target - 6)
        truth_in_pool = None
        truth_position_in_pool = None
        if probe:
            truth = belief_fen(board)
            truth_in_pool = truth in enum.iter_positions()
            position = ' '.join(truth.split()[:4])
            truth_position_in_pool = truth_in_pool or any(
                ' '.join(fen.split()[:4]) == position for fen in enum.iter_positions())
        row = dict(ply=ply, size=enum.size, downsampled=enum.last_was_downsampled,
                   truth_in_pool=truth_in_pool, truth_position_in_pool=truth_position_in_pool)
        if ply in records:
            r = records[ply]
            expected_size = round(math.expm1(r['features'][0][8] * 14))
            check = dict(ply=ply, expected_size=expected_size, reconstructed_size=enum.size,
                         size_match=expected_size == enum.size)
            # Snapshot's risk sample seed is independent of search RNG.
            sample = enum.sample_root_fens(n=min(32, enum.size),
                rng=random.Random(2 * data['seed'] + ply * 1000 + 71))
            risks = []
            for uci in r['candidates']:
                dangerous = 0
                for fen in sample:
                    hypothetical = FowBoard(fen)
                    hypothetical.push(chess.Move.from_uci(uci))
                    king = hypothetical.king(side)
                    dangerous += king is None or hypothetical.is_attacked_by(not side, king)
                risks.append(dangerous / len(sample))
            check['risk_match'] = all(abs(risk - f[5]) < 1e-10 for risk, f in zip(risks, r['features']))
            checks.append(check)
        if ply == target:
            # Enumerate EVERY retained world for each legal action at the losing
            # decision. This distinguishes sampled-risk noise from wrong support.
            fens = (list(enum.iter_positions()) if enum.size <= 20000 else
                    enum.sample_root_fens(n=4096, rng=random.Random(271127)))
            row['risk_probe_exhaustive'] = enum.size <= 20000
            row['risk_probe_worlds'] = len(fens)
            moves = list(board.generate_pseudo_legal_moves())
            risk = {m.uci(): 0 for m in moves}
            legal_count = {m.uci(): 0 for m in moves}
            for fen in fens:
                hypothetical = FowBoard(fen)
                for move in moves:
                    if not hypothetical.is_pseudo_legal(move):
                        continue
                    legal_count[move.uci()] += 1
                    hypothetical.push(move)
                    king = hypothetical.king(side)
                    risk[move.uci()] += king is None or hypothetical.is_attacked_by(not side, king)
                    hypothetical.pop()
            row['full_pool_risk'] = {m: dict(fatal=risk[m], legal=legal_count[m],
                                            fraction=risk[m] / legal_count[m] if legal_count[m] else None)
                                     for m in risk}
            if root_probe:
                row['native_probe'] = native_probe(enum, board, data)
        rows.append(row)
        if is_own and ply < target:
            last_move = chess.Move.from_uci(frames[ply + 1]['move'])
        previous = frame[data['side']]
    return dict(file=data['file'], side=data['side'], selection=data['selection'],
                seconds=time.monotonic() - start, exhausted=exhausted, rows=rows,
                recorded_checks=checks,
                all_recorded_sizes_match=all(c['size_match'] for c in checks),
                all_recorded_risks_match=all(c['risk_match'] for c in checks),
                source_python_sha256=hashlib.sha256(Path(__import__('fow_chess.p_enum.enumerator', fromlist=['__file__']).__file__).read_bytes()).hexdigest(),
                native_sha256=hashlib.sha256(Path(fow_rust.__file__).read_bytes()).hexdigest())


def main():
    logging.disable(logging.WARNING)
    directory = OUT / 'belief-inputs'
    root_probe = '--probe' in sys.argv
    output = OUT / ('root-probes' if root_probe else 'belief')
    output.mkdir(exist_ok=True)
    for i, path in enumerate(sorted(directory.glob('*.json')), 1):
        # All eleven visible, one-ply-escapable failures, including one in the
        # systematic sample. No cases are selected on fresh probe outcomes.
        if root_probe and path.stem not in ['021', *[f'{n:03d}' for n in range(50, 60)]]:
            continue
        dest = output / path.name
        if dest.exists() and '--refresh' not in sys.argv:
            continue
        result = audit(path, root_probe=root_probe)
        dest.write_text(json.dumps(result, indent=2) + '\n')
        print(f'{i}: {path.name}: {result["seconds"]:.1f}s exhausted={result["exhausted"]} sizes={result["all_recorded_sizes_match"]} risks={result["all_recorded_risks_match"]}', flush=True)


if __name__ == '__main__':
    main()
