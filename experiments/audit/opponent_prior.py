"""Compare uniform and student-prior tracking on one saved replay prefix."""
import argparse
import json
from pathlib import Path
import time

import torch

from experiments.common import digest, save
from referee import FowBoard, observation, position_key
from search.belief import TrackingStopped, state_key
from search.opponent_prior import MistyStudentPrior
from search.recovering_belief import RecoveringBelief


def audit(replay, side, prior, args):
    from collections import Counter

    tracker = RecoveringBelief(side, cap=args.cap, archive_cap=4 * args.cap,
                               max_expansions=args.max_expansions, seed=args.seed,
                               opponent_prior=prior)
    board = FowBoard()
    repetitions = Counter({position_key(board): 1})
    rows, failure = [], None
    frames = replay['frames']
    for ply, frame in enumerate(frames[:min(args.plies, len(frames) - 1)]):
        view = frame['white' if side else 'black']
        if view != observation(board, side):
            raise ValueError('Replay observation disagrees with reconstructed referee')
        started = time.monotonic()
        try:
            event = tracker.observe(view, ply)
        except TrackingStopped as error:
            failure = dict(ply=ply, reason=str(error))
            break
        elapsed = time.monotonic() - started
        # Retrospective truth diagnostics are computed only AFTER tracking.
        key = state_key(board, repetitions)
        truth_mass = sum(s.weight for s in tracker.states
                         if state_key(s.board, s.repetitions) == key)
        rows.append(dict(event, truth_mass=truth_mass, elapsed_seconds=elapsed))
        move = board.parse_uci(frames[ply + 1]['move'])
        if board.turn == side:
            tracker.record_move(move)
        board.push(move)
        repetitions[position_key(board)] += 1
    return dict(events=rows, failure=failure,
                mean_ms=1000 * sum(r['elapsed_seconds'] for r in rows) / max(1, len(rows)),
                max_ms=1000 * max((r['elapsed_seconds'] for r in rows), default=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--replay', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--plies', type=int, default=12)
    parser.add_argument('--cap', type=int, default=16)
    parser.add_argument('--max-expansions', type=int, default=20000)
    parser.add_argument('--seed', type=int, default=251119)
    args = parser.parse_args()
    if args.plies < 1 or args.cap < 1:
        parser.error('plies and cap must be positive')
    torch.set_num_threads(1)
    replay = json.loads(args.replay.read_text())
    prior = MistyStudentPrior(args.checkpoint)
    results = {name: {color: audit(replay, side, model, args)
                      for color, side in (('white', True), ('black', False))}
               for name, model in (('uniform', None), ('misty', prior))}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save(args.output, dict(replay_sha256=digest(args.replay),
                          checkpoint_sha256=digest(args.checkpoint),
                          settings=dict(plies=args.plies, cap=args.cap,
                                        max_expansions=args.max_expansions, seed=args.seed,
                                        prior_uniform=.05), results=results))
    print(json.dumps({name: {color: {k: v for k, v in row.items() if k != 'events'}
                            for color, row in result.items()}
                      for name, result in results.items()}, indent=2))


if __name__ == '__main__':
    main()
