"""Frozen color-paired prior ablation and native-Misty reference comparison."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

from experiments.common import ROOT, digest, save
from experiments.collect.misty_selfplay import CHECKPOINTS, DEFAULT_STOCKFISH, identity
from experiments.components import search_agent as two_ply
from rl.game import Command, play_game
from rl.policy import load_policy
from rl.storage import training_lock
from search.opponent_prior import MistyStudentPrior

ARMS = ('misty_prior_search', 'uniform_search', 'native_misty')


def initialize(args):
    global POLICY
    torch.set_num_threads(1)
    two_ply.DEADLINE = args.budget
    POLICY, metadata = load_policy(args.output / 'snapshots/best320.pt')
    if metadata['update'] != 320:
        raise ValueError('Expected best320')
    POLICY.eval().requires_grad_(False)


def entrant(args, arm, seed, agents):
    if arm == 'native_misty':
        return Command((
            'env', 'RAYON_NUM_THREADS=1', 'OMP_NUM_THREADS=1',
            f'FOW_STOCKFISH={DEFAULT_STOCKFISH}', sys.executable,
            str(ROOT / 'bots/misty/arena.py'), '--profile', 'v1.6',
            '--budget', str(args.budget), '--belief-cap', '500000',
            '--seed', str(seed), '--fallback-checkpoint',
            str(args.output / 'snapshots/best320.pt'),
        ))

    def factory():
        prior = (MistyStudentPrior(args.output / 'snapshots/prior.pt')
                 if arm == 'misty_prior_search' else None)
        agent = two_ply.SearchAgent(POLICY, seed, 'multinomial', opponent_prior=prior)
        agents[arm] = agent
        return agent

    return factory


def play(task):
    args, left, right, pair, color = task
    path = args.output / 'games' / f'{left}--{right}-{pair:03d}-{color}.json'
    if path.exists():
        return path.name, digest(path)
    seed = args.seed + pair
    agents = {}
    first = entrant(args, left, 2 * seed, agents)
    second = entrant(args, right, 2 * seed + 1, agents)
    white, black = (first, second) if color == 'white' else (second, first)
    start = time.monotonic()
    game = play_game(
        white, black, base=180., increment=2., max_plies=args.max_plies,
        white_name=left if color == 'white' else right,
        black_name=right if color == 'white' else left,
    )
    if game['result'] not in ('1-0', '0-1', '1/2-1/2'):
        save(path.with_name('failure-' + path.name), game)
        raise RuntimeError('Match has no terminal result')
    diagnostics = {}
    for arm, agent in agents.items():
        diagnostics[arm] = dict(
            decisions=len(agent.events), failure=agent.failure,
            statuses=dict(Counter(row['status'] for row in agent.events)),
            mean_ms=1000 * float(np.mean(agent.seconds)) if agent.seconds else None,
            changed_by_search=sum(row['kl'] > 1e-10 for row in agent.events),
            events=agent.events,
        )
    score = .5 if game['result'] == '1/2-1/2' else float(
        game['result'] == ('1-0' if color == 'white' else '0-1'))
    save(path, dict(
        left=left, right=right, pair=pair, seed=seed, left_color=color,
        result=game['result'], score=score, reason=game['reason'],
        failure=game.get('failedSide'), plies=len(game['frames'])-1,
        seconds=time.monotonic()-start, diagnostics=diagnostics, replay=game,
    ))
    print(left, right, pair, color, game['result'], flush=True)
    if game.get('failedSide') and game['reason'] != 'Time forfeit':
        raise RuntimeError(f'Investigate bot failure in {path}')
    return path.name, digest(path)


def summarize(args):
    done = json.loads((args.output / 'complete.json').read_text())
    manifest = args.output / 'manifest.json'
    if digest(manifest) != done['manifest_sha256']:
        raise ValueError('Manifest changed')
    rows, summary = [], {}
    for name, expected in done['records'].items():
        path = args.output / 'games' / name
        if digest(path) != expected:
            raise ValueError(f'Match changed: {path}')
        rows.append(json.loads(path.read_text()))
    for left, right in combinations(ARMS, 2):
        games = [r for r in rows if (r['left'], r['right']) == (left, right)]
        if len(games) != 2 * args.pairs:
            raise ValueError('Incomplete matchup')
        if len({(r['pair'], r['left_color']) for r in games}) != len(games):
            raise ValueError('Duplicate game')
        pairs = np.array([
            [next(r['score'] for r in games if r['pair'] == p and r['left_color'] == c)
             for c in ('white', 'black')] for p in range(args.pairs)
        ]).mean(1)
        rng = np.random.default_rng(61191)
        bootstrap = pairs[rng.integers(len(pairs), size=(4000, len(pairs)))].mean(1)
        diagnostic = {}
        for arm in (left, right):
            reports = [r['diagnostics'][arm] for r in games if arm in r['diagnostics']]
            if not reports:
                continue
            statuses = Counter()
            for row in reports:
                statuses.update(row['statuses'])
            diagnostic[arm] = dict(
                statuses=dict(statuses),
                tracker_stopped_games=sum(r['failure'] is not None for r in reports),
                decisions=sum(r['decisions'] for r in reports),
                changed_by_search=sum(r['changed_by_search'] for r in reports),
            )
        summary[f'{left}--{right}'] = dict(
            games=len(games), score=float(pairs.mean()),
            paired_interval=np.quantile(bootstrap, [.025, .975]).tolist(),
            wld=[sum(r['score'] == v for r in games) for v in (1., 0., .5)],
            mean_plies=float(np.mean([r['plies'] for r in games])),
            by_color={c: float(np.mean([r['score'] for r in games if r['left_color'] == c]))
                      for c in ('white', 'black')},
            failures=[{k: r[k] for k in ('pair', 'left_color', 'reason', 'failure')}
                      for r in games if r['failure']],
            terminations=dict(Counter(r['reason'] for r in games)), diagnostics=diagnostic,
        )
    save(args.output / 'results.json', dict(manifest_sha256=digest(manifest), matchups=summary))
    print(json.dumps(summary, indent=2), flush=True)


def run(args):
    args.stockfish = DEFAULT_STOCKFISH
    actor, expected, *_ = CHECKPOINTS['best320']
    if digest(actor) != expected:
        raise ValueError('Frozen actor changed')
    files = ('search/evaluate_prior.py', 'experiments/components/search_agent.py',
             'search/belief.py', 'search/recovering_belief.py', 'search/opponent_prior.py',
             'search/prior_network.py', 'search/two_ply.py', 'search/root_update.py',
             'bots/misty/arena.py', 'bots/misty/fallback.py', 'rl/game.py', 'referee.py')
    config = dict(
        native=identity(args), prior_sha256=digest(args.prior), actor_sha256=expected,
        arms=list(ARMS), pairs=args.pairs, budget=args.budget, base=180, increment=2,
        search=dict(cap=64, archive=256, expansions=4000, temperature=.9, prior_uniform=.05),
        code={name: digest(ROOT / name) for name in files},
    )
    with training_lock(args.output):
        manifest = args.output / 'manifest.json'
        if manifest.exists() and json.loads(manifest.read_text()) != config:
            raise ValueError('Evaluation identity changed')
        snapshots = args.output / 'snapshots'
        snapshots.mkdir(exist_ok=True)
        for origin, name in ((actor, 'best320.pt'), (args.prior, 'prior.pt')):
            destination = snapshots / name
            if not destination.exists():
                shutil.copyfile(origin, destination)
            if digest(destination) != digest(origin):
                raise ValueError('Snapshot changed')
        save(manifest, config)
        (args.output / 'games').mkdir(exist_ok=True)
        if not (args.output / 'complete.json').exists():
            tasks = [(args, a, b, p, c) for a, b in combinations(ARMS, 2)
                     for p in range(args.pairs) for c in ('white', 'black')]
            print(f'{len(tasks)} games across three frozen matchups', flush=True)
            with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize, initargs=(args,)) as pool:
                records = dict(pool.map(play, tasks))
            for name, expected_hash in config['code'].items():
                if digest(ROOT / name) != expected_hash:
                    raise ValueError(f'Code changed during evaluation: {name}')
            save(args.output / 'complete.json', dict(manifest_sha256=digest(manifest), records=records))
        summarize(args)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'out/experiments/misty-prior-comparison-20261119')
    parser.add_argument('--prior', type=Path, default=ROOT / 'out/experiments/misty-opponent-prior-20261119/prior.pt')
    parser.add_argument('--pairs', type=int, default=50)
    parser.add_argument('--seed', type=int, default=66119000)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--budget', type=float, default=.5)
    parser.add_argument('--max-plies', type=int, default=1000)
    args = parser.parse_args()
    if min(args.pairs, args.workers, args.max_plies) < 1 or not 0 < args.budget < float('inf'):
        parser.error('Positive pairs, workers, budget and move cap are required')
    args.output, args.prior = args.output.resolve(), args.prior.resolve()
    run(args)
