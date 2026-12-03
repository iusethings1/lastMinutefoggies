"""Resumable real-game PPO for a best320-encoder controller inside native Misty."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
import multiprocessing
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

import torch

from bots.misty.features import FEATURES
from experiments.common import ROOT, digest, save
from experiments.learning import atomic_checkpoint
from rl.game import Command, play_game
from rl.misty_model import build, payload
from rl.misty_ppo import optimizer_for, update as ppo_update
from rl.storage import training_lock

INITIAL = ROOT / 'out/experiments/top-eleven-policies-round-robin-5400-20261107/snapshots/06.pt'
INITIAL_SHA = 'c7177b79558e202e3a0663648b138f87679912a96b397482ac3a6824d629e601'
STOCKFISH = ROOT / 'out/external/stockfish14/src/stockfish'
NET = 'nn-3475407dc199.nnue'
NET_SHA = '3475407dc19973ea44467678634cce023d620e419770c111cc8937fe6689ec87'
GAME_MARGIN = 2700


def read(path):
    return json.loads(path.read_text())


def native_identity(stockfish):
    import fow_chess
    import fow_rust
    from fow_chess.rust_health import available

    if not available() or not hasattr(fow_rust, 'PEnumState'):
        raise RuntimeError('Native Misty belief tracking is unavailable')
    native = Path(fow_rust.__file__).resolve()
    if native.suffix != '.so':
        binaries = list(native.parent.glob('fow_rust*.so'))
        if len(binaries) != 1:
            raise RuntimeError('Cannot identify native Misty extension')
        native = binaries[0]
    if digest(stockfish.with_name(NET)) != NET_SHA:
        raise ValueError('Stockfish network changed')
    uci = subprocess.check_output([str(stockfish)], input='uci\nquit\n', text=True, timeout=15)
    if 'id name Stockfish 14\n' not in uci or 'uciok' not in uci:
        raise ValueError('Expected working Stockfish 14')
    package = Path(fow_chess.__file__).resolve().parent
    from bots.misty.king_safe_prune import PATCH_ID
    return dict(stockfish=digest(stockfish), nnue=NET_SHA, rust=digest(native),
                adapter_guard_policy=PATCH_ID,
                misty={str(p.relative_to(package)): digest(p) for p in sorted(package.rglob('*'))
                       if p.suffix in ('.py', '.json')})


def identity(args):
    # Hash the runtime's source closure, including code moved by repository reorganizations.
    files = [ROOT / 'referee.py']
    for folder in ('rl', 'bots/misty', 'starters/shared', 'training'):
        files.extend((ROOT / folder).glob('*.py'))
    files.extend(ROOT / p for p in ('experiments/common.py', 'experiments/learning.py'))
    return dict(schema=1, updates=args.updates, games_per_update=args.games, eval_every=args.eval_every,
                eval_games=args.eval_games, final_games=args.final_games, seed=args.seed,
                solver_seconds=args.budget, belief_cap=500000, clock=[180, 2], max_plies=args.max_plies,
                actor_encoder_lr=1e-5, head_lr=3e-4, initial_accept=.99,
                ppo_epochs=4, minibatch=args.minibatch, clip_ratio=.2, target_kl=.02,
                optimizer='adamw', optimizer_epsilon=1e-5, weight_decay=0., max_grad_norm=.5,
                entropy_coefficient=.001, value_coefficient=.5, gamma=1., draw_reward=0.,
                initial_sha256=INITIAL_SHA, features=list(FEATURES),
                native=native_identity(args.stockfish), python=sys.version.split()[0], torch=str(torch.__version__),
                environment={k: v for k, v in os.environ.items() if k.startswith('FOW_')},
                code={str(p.relative_to(ROOT)): digest(p) for p in sorted(set(files))})


def prepare_assets(args):
    assets = args.output / 'assets'
    assets.mkdir(exist_ok=True)
    for origin, name in ((args.initial, 'best320.pt'), (args.stockfish, 'stockfish'),
                         (args.stockfish.with_name(NET), NET)):
        destination = assets / name
        if not destination.exists():
            temporary = destination.with_suffix('.copying')
            shutil.copy2(origin, temporary)
            temporary.replace(destination)
    args.initial, args.stockfish = assets / 'best320.pt', assets / 'stockfish'
    if digest(args.initial) != INITIAL_SHA:
        raise ValueError('Frozen best320 initialization changed')


def command(args, seed, actor=None, record=None, native_only=False):
    argv = ['env', 'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1', 'RAYON_NUM_THREADS=1',
            f'FOW_STOCKFISH={args.stockfish}', sys.executable]
    if actor is None:
        argv.append(str(ROOT / 'bots/misty/arena.py'))
    else:
        argv.extend([str(ROOT / 'bots/misty/rl_controller.py'), '--controller', str(actor),
                     '--initial-policy', str(args.initial), '--record', str(record)])
        if native_only:
            argv.append('--native-only')
    argv.extend(['--profile', 'v1.6', '--budget', str(args.budget), '--belief-cap', '500000',
                 '--seed', str(seed), '--fallback-checkpoint', str(args.initial)])
    return Command(tuple(argv))


def play(task):
    args, phase, number, actor, actor_hash, index = task
    directory = args.output / 'rounds' / f'{phase}-{number:04d}'
    path = directory / f'{index:04d}.pt'
    pair, side = index // 2, 'white' if index % 2 == 0 else 'black'
    seed_base = {'train': 71000000000, 'eval': 81000000000, 'final': 91000000000, 'parity': 99000000000}[phase]
    seed = seed_base + args.seed + number * 10000 + pair
    expected = dict(phase=phase, number=number, index=index, seed=seed, side=side, actor_sha256=actor_hash)
    if path.exists():
        game = torch.load(path, map_location='cpu', weights_only=True)
        if game['identity'] != expected:
            raise ValueError(f'Cached game identity changed: {path}')
        return path.name, digest(path)
    if digest(actor) != actor_hash:
        raise ValueError('Collection policy changed while games were running')
    record = directory / f'{index:04d}.pending.jsonl'
    record.unlink(missing_ok=True)
    ours = command(args, 2 * seed, actor, record, native_only=phase == 'parity')
    other = command(args, 2 * seed + 1)
    white, black = (ours, other) if side == 'white' else (other, ours)
    started = time.monotonic()
    replay = play_game(white, black, base=180., increment=2., max_plies=args.max_plies,
                       white_name='controller' if side == 'white' else 'native',
                       black_name='native' if side == 'white' else 'controller')
    if replay['result'] not in ('1-0', '0-1', '1/2-1/2') or (replay.get('failedSide') and replay['reason'] != 'Time forfeit'):
        save(directory / f'failure-{index:04d}.json', replay)
        raise RuntimeError(f'{phase}/{number}/{index}: {replay["reason"]}')
    transitions = []
    lines = record.read_text().splitlines() if record.exists() else []
    for line_index, line in enumerate(lines):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if line_index == len(lines)-1 and replay.get('failedSide') == side and replay['reason'] == 'Time forfeit':
                break
            raise
        ply = row['ply']
        if ply + 1 < len(replay['frames']):
            if replay['frames'][ply + 1]['move'] != row['move']:
                raise ValueError('Recorded intervention differs from executed move')
        elif not (replay.get('failedSide') == side and replay['reason'] == 'Time forfeit' and ply == replay['frames'][-1]['ply']):
            raise ValueError('Unexecuted decision without a clock forfeit')
        if row['move'] != row['candidates'][row['action']] or row['native'] != row['candidates'][0]:
            raise ValueError('Recorded action identity changed')
        transitions.append(row)
    atomic_checkpoint(path, dict(identity=expected, side=side, transitions=transitions,
                                 replay=replay, seconds=time.monotonic()-started))
    record.unlink(missing_ok=True)
    return path.name, digest(path)


def progress(args, state, **extra):
    save(args.output / 'status.json', dict(update=state['update'], target=args.updates,
                                          complete=False, **extra))


def collect(args, state, phase, number, actor, count, deadline):
    directory = args.output / 'rounds' / f'{phase}-{number:04d}'
    directory.mkdir(parents=True, exist_ok=True)
    expected = dict(actor_sha256=digest(actor), games=count, phase=phase, number=number)
    manifest = directory / 'manifest.json'
    if manifest.exists() and read(manifest) != expected:
        raise ValueError('Rollout phase identity changed')
    if not manifest.exists():
        save(manifest, expected)
    cached, pending = {}, []
    for index in range(count):
        task = (args, phase, number, actor, expected['actor_sha256'], index)
        if (directory / f'{index:04d}.pt').exists():
            name, checksum = play(task)
            cached[name] = checksum
        else:
            pending.append(task)
    progress(args, state, phase=phase, phase_update=number, saved_games=len(cached), games=count)
    print(f'{phase} {number}: starting with {len(cached)}/{count} cached games', flush=True)
    if pending:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            active, cursor = {}, 0
            while cursor < len(pending) or active:
                while (cursor < len(pending) and len(active) < args.workers
                       and deadline - time.monotonic() > args.game_margin):
                    task = pending[cursor]
                    active[pool.submit(play, task)] = task[-1]
                    cursor += 1
                if not active:
                    break
                done, _ = wait(active, timeout=10, return_when=FIRST_COMPLETED)
                for future in done:
                    active.pop(future)
                    name, checksum = future.result()
                    cached[name] = checksum
                    print(f'{phase} {number}: {len(cached)}/{count} games saved', flush=True)
                    progress(args, state, phase=phase, phase_update=number, saved_games=len(cached), games=count)
    if len(cached) != count:
        progress(args, state, phase=phase, phase_update=number, saved_games=len(cached), games=count,
                 paused_for_allocation=True)
        return None
    ledger = directory / 'complete.json'
    if ledger.exists() and read(ledger)['records'] != cached:
        raise ValueError('Completed rollout artifacts changed')
    save(ledger, dict(manifest_sha256=digest(manifest), records=cached))
    return [torch.load(directory / f'{i:04d}.pt', map_location='cpu', weights_only=True) for i in range(count)]


def score(games):
    pairs, outcomes, changes, decisions = {}, [], 0, 0
    for game in games:
        replay, side = game['replay'], game['side']
        value = .5 if replay['result'] == '1/2-1/2' else float(replay['result'] == ('1-0' if side == 'white' else '0-1'))
        outcomes.append(value)
        pairs.setdefault(game['identity']['seed'], []).append(value)
        decisions += len(game['transitions'])
        changes += sum(row['action'] != 0 for row in game['transitions'])
    if any(len(v) != 2 for v in pairs.values()):
        raise ValueError('Unbalanced color pair')
    means = [sum(v)/2 for v in pairs.values()]
    rng = random.Random(27119)
    bootstrap = sorted(sum(rng.choices(means, k=len(means)))/len(means) for _ in range(4000))
    return dict(games=len(games), score=sum(outcomes)/len(outcomes), interval=[bootstrap[99], bootstrap[3899]],
                wld=[sum(value == s for value in outcomes) for s in (1., 0., .5)],
                interventions=changes, decisions=decisions,
                intervention_fraction=changes/decisions if decisions else 0.,
                failures=[dict(identity=g['identity'], reason=g['replay']['reason'], failed_side=g['replay']['failedSide'])
                          for g in games if g['replay'].get('failedSide')],
                capped_games=sum(g['replay']['reason'] == 'Move limit reached' for g in games))


def commit(args, model, optimizer, state):
    state['model'] = payload(model, state['update'])
    state['optimizer'] = optimizer.state_dict()
    state['torch_rng'] = torch.get_rng_state()
    state['python_rng'] = random.getstate()
    atomic_checkpoint(args.output / 'latest.pt', state)
    save(args.output / 'metrics.json', dict(update=state['update'], train=state['train'], evaluations=state['evaluations']))


def save_actor(path, model, number):
    if not path.exists():
        atomic_checkpoint(path, payload(model, number))
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if saved['update'] != number or any(not torch.equal(v.cpu(), saved['model'][k]) for k, v in model.state_dict().items()):
        raise ValueError('Cached rollout policy differs from latest learner')


def run(args):
    torch.set_num_threads(args.threads)
    if args.check_only:
        if digest(args.initial) != INITIAL_SHA:
            raise ValueError('Initial policy hash mismatch')
        native_identity(args.stockfish)
        model = build(args.initial)
        print(f'Preflight passed: encoder={sum(p.numel() for p in model.encoder.parameters())} trainable parameters; native Misty available', flush=True)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + args.seconds
    with training_lock(args.output):
        prepare_assets(args)
        config = identity(args)
        manifest = args.output / 'manifest.json'
        if manifest.exists() and read(manifest) != config:
            raise ValueError('Run configuration, code or runtime changed. Use a new campaign.')
        if not manifest.exists():
            save(manifest, config)
        torch.manual_seed(args.seed)
        random.seed(args.seed)
        model = build(args.initial)
        optimizer = optimizer_for(model)
        latest = args.output / 'latest.pt'
        if latest.exists():
            state = torch.load(latest, map_location='cpu', weights_only=True)
            if state['manifest_sha256'] != digest(manifest):
                raise ValueError('Resume checkpoint provenance mismatch')
            model.load_state_dict(state['model']['model'])
            optimizer.load_state_dict(state['optimizer'])
            torch.set_rng_state(state['torch_rng'])
            random.setstate(state['python_rng'])
        else:
            state = dict(manifest_sha256=digest(manifest), update=0, train=[], evaluations=[],
                         best=None, final=None, optimizer_steps=0)
            commit(args, model, optimizer, state)
        while True:
            number = state['update']
            needs_eval = number % args.eval_every == 0 and not any(e['update'] == number for e in state['evaluations'])
            if needs_eval:
                actor = args.output / f'eval-policy-{number:04d}.pt'
                save_actor(actor, model, number)
                games = collect(args, state, 'eval', number, actor, args.eval_games, deadline)
                if games is None:
                    return
                evaluation = dict(update=number, **score(games), actor=actor.name, sha256=digest(actor))
                state['evaluations'].append(evaluation)
                if state['best'] is None or evaluation['score'] > state['best']['score']:
                    state['best'] = evaluation
                commit(args, model, optimizer, state)
                print('EVALUATION', json.dumps(evaluation), flush=True)
            if number == args.updates:
                best = state['best']
                actor = args.output / best['actor']
                if digest(actor) != best['sha256']:
                    raise ValueError('Selected actor changed')
                if state['final'] is None:
                    games = collect(args, state, 'final', best['update'], actor, args.final_games, deadline)
                    if games is None:
                        return
                    state['final'] = dict(selected_update=best['update'], **score(games))
                    commit(args, model, optimizer, state)
                save(args.output / 'results.json', dict(selected=best, confirmation=state['final'],
                     evaluations=state['evaluations'], manifest_sha256=digest(manifest)))
                save(args.output / 'status.json', dict(update=number, target=args.updates, complete=True,
                                                     selected_update=best['update'], confirmation=state['final']))
                print('COMPLETE', json.dumps(state['final']), flush=True)
                return
            next_number = number + 1
            directory = args.output / 'rounds' / f'train-{next_number:04d}'
            directory.mkdir(parents=True, exist_ok=True)
            actor = directory / 'input-policy.pt'
            save_actor(actor, model, number)
            games = collect(args, state, 'train', next_number, actor, args.games, deadline)
            if games is None:
                return
            if deadline - time.monotonic() < 300:
                progress(args, state, phase='optimize', phase_update=next_number, paused_for_allocation=True)
                return
            report = ppo_update(model, optimizer, games, minibatch=args.minibatch)
            state['update'] = next_number
            state['optimizer_steps'] += report['optimizer_steps']
            state['train'].append(dict(update=next_number, **report, rollout=score(games)))
            commit(args, model, optimizer, state)
            progress(args, state, phase='updated', optimizer_steps=state['optimizer_steps'])
            print('UPDATE', next_number, json.dumps(state['train'][-1]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'out/experiments/misty-rl-20261119')
    parser.add_argument('--initial', type=Path, default=INITIAL)
    parser.add_argument('--stockfish', type=Path, default=STOCKFISH)
    parser.add_argument('--updates', type=int, default=1000)
    parser.add_argument('--games', type=int, default=64)
    parser.add_argument('--eval-every', type=int, default=100)
    parser.add_argument('--eval-games', type=int, default=200)
    parser.add_argument('--final-games', type=int, default=1000)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--minibatch', type=int, default=32)
    parser.add_argument('--budget', type=float, default=.5)
    parser.add_argument('--max-plies', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=19119)
    parser.add_argument('--seconds', type=float, default=18000.)
    parser.add_argument('--game-margin', type=float, default=GAME_MARGIN)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    for name in ('games', 'eval_games', 'final_games'):
        if getattr(args, name) < 2 or getattr(args, name) % 2:
            parser.error(f'{name} must be an even game count >= 2')
    if min(args.updates, args.eval_every, args.workers, args.threads, args.minibatch, args.max_plies) < 1:
        parser.error('Positive update, worker and move limits are required')
    if (args.updates % args.eval_every or not 0 <= args.game_margin < args.seconds < float('inf')
            or args.seed < 0 or max(args.games, args.eval_games, args.final_games) >= 20000
            or not 0 < args.budget < float('inf')):
        parser.error('Invalid allocation, solver budget or evaluation schedule')
    args.output, args.initial, args.stockfish = args.output.resolve(), args.initial.resolve(), args.stockfish.resolve()
    run(args)


if __name__ == '__main__':
    main()
