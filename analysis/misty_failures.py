"""Audit saved Misty games only; hidden boards supply retrospective labels.

Run: MPLCONFIGDIR=/tmp/fow-mpl .venv/bin/python -m analysis.misty_failures
No engines, new games, model fitting, or checkpoint changes are performed.
"""

import hashlib
import json
import math
import os
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import numpy as np
import torch

from referee import FowBoard, fow_moves, observation, outcome, position_key
from starters.shared.moves import candidates, visibly_attacked
from .io import ROOT, write_json

RUN = ROOT / "out/cluster/misty-rl-20261119"
SOURCE = ROOT / "out/cluster/misty-orcd-v1"
OUT = ROOT / "out/experiments/misty-failure-audit-20261127"
VALUES = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
          chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}


def read(path):
    return json.loads(Path(path).read_text())


def text_board(board):
    return ''.join(board.piece_at(s).symbol() if board.piece_at(s) else '-' for s in range(64))


def material(board, side):
    return sum(v * (len(board.pieces(p, side)) - len(board.pieces(p, not side)))
               for p, v in VALUES.items())


def fatal(board, move):
    side = board.turn
    board.push(move)
    king = board.king(side)
    result = king is None or board.is_attacked_by(not side, king)
    board.pop()
    return result


def terminal_audit(replay, transitions, validate=False):
    """Label the last losing decision; survival means one-ply survival only."""
    if replay['reason'] != 'King capturable':
        return None
    frames = replay['frames']
    board = FowBoard()
    repetitions = Counter({position_key(board): 1})
    # Reconstruct castling, EP, and promotion state from the complete move list.
    for i, frame in enumerate(frames[:-1]):
        if validate:
            assert frame['ply'] == i and frame['board'] == text_board(board)
            assert frame['white'] == observation(board, True)
            assert frame['black'] == observation(board, False)
            assert outcome(board, repetitions) is None
        if i == len(frames) - 2:
            break
        move = chess.Move.from_uci(frames[i + 1]['move'])
        if validate:
            assert move in fow_moves(board)
        board.push(move)
        repetitions[position_key(board)] += 1
    ply, side = len(frames) - 2, board.turn
    label = 'white' if side else 'black'
    assert frames[ply]['board'] == text_board(board)
    played = chess.Move.from_uci(frames[-1]['move'])
    legal = fow_moves(board)
    assert played in legal
    before = board.copy(stack=False)
    view = frames[ply][label]
    visible, observed_moves = candidates(view, side, board.castling_rights,
                                         frames[ply - 1][label] if ply else None,
                                         apply_king_safety=False)
    assert set(observed_moves) == set(legal), 'observation candidate mismatch'
    safe = [m for m in legal if not fatal(board, m)]
    visible_safe = []
    for move in legal:
        visible.push(move)
        king = visible.king(side)
        if king is not None and not visibly_attacked(visible, king, not side, view):
            visible_safe.append(move)
        visible.pop()
    board.push(played)
    repetitions[position_key(board)] += 1
    assert text_board(board) == frames[-1]['board']
    assert outcome(board, repetitions) == (replay['result'], replay['reason'])
    assert replay['result'] == ('0-1' if side else '1-0')
    king = board.king(side)
    checkers = []
    for square in board.attackers(not side, king):
        symbol = board.piece_at(square).symbol()
        sightings = [f['ply'] for f in frames[:ply + 1] if f[label][square] == symbol]
        checkers.append(dict(square=chess.square_name(square), piece=symbol,
                             visible=view[square] != '?',
                             last_sighting_ply=max(sightings) if sightings else None))
    observed_fatal = played not in visible_safe
    visibility = 'all_hidden' if not any(c['visible'] for c in checkers) else (
        'all_visible' if all(c['visible'] for c in checkers) else 'mixed')
    row = dict(ply=ply, loser=label, played=played.uci(),
               king_move=before.piece_at(played.from_square).piece_type == chess.KING,
               already_attacked=before.is_attacked_by(not side, before.king(side)),
               legal=len(legal), safe=len(safe), safe_moves=[m.uci() for m in safe],
               visible_safe=len(visible_safe), visibly_rejectable=observed_fatal,
               visibility=visibility, checkers=checkers,
               material_cp=material(before, side), fen=before.fen(), view=view,
               recent_moves=[f['move'] for f in frames[max(1, ply - 11):ply + 2]],
               controller_transition=None)
    record = next((r for r in transitions if r['ply'] == ply), None)
    if record:
        flags = [fatal(before, chess.Move.from_uci(m)) for m in record['candidates']]
        row['controller_transition'] = dict(
            native=record['native'], chosen=record['move'], changed=record['action'] != 0,
            native_fatal=flags[0], any_safe=not all(flags),
            candidates=[dict(move=m, fatal=f, sampled_fatal=features[5],
                             strategy=features[3], value=features[0], gap=features[2])
                        for m, f, features in zip(record['candidates'], flags, record['features'])])
    return row


def validate_saved_replay(task):
    path, expected, _, _ = task
    path = Path(path)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
    game = (torch.load(path, map_location='cpu', weights_only=True) if path.suffix == '.pt' else read(path))
    replay = game['replay']
    board = FowBoard()
    repetitions = Counter({position_key(board): 1})
    for i, frame in enumerate(replay['frames']):
        assert frame['ply'] == i and frame['board'] == text_board(board), str(path)
        assert frame['white'] == observation(board, True), str(path)
        assert frame['black'] == observation(board, False), str(path)
        terminal = outcome(board, repetitions)
        if i == len(replay['frames']) - 1:
            if replay['reason'] == 'Time forfeit':
                assert terminal is None
            else:
                assert terminal == (replay['result'], replay['reason']), str(path)
            break
        assert terminal is None, str(path)
        move = chess.Move.from_uci(replay['frames'][i + 1]['move'])
        assert move in fow_moves(board), str(path)
        board.push(move)
        repetitions[position_key(board)] += 1
    return dict(file=str(path.relative_to(ROOT)), sha256=expected, frames=len(replay['frames']))


def analyze_game(task):
    path, expected, cohort, validate = task
    path = Path(path)
    raw = path.read_bytes()
    checksum = hashlib.sha256(raw).hexdigest()
    assert checksum == expected, f'hash mismatch {path}'
    if path.suffix == '.pt':
        game = torch.load(path, map_location='cpu', weights_only=True)
        replay, transitions = game['replay'], game['transitions']
        identity, actor_side = game['identity'], game['side']
        source_info = None
    else:
        game = json.loads(raw)
        replay, transitions = game['replay'], []
        identity = dict(seed=game['seed'], number=0, index=0, phase='source')
        actor_side = game['misty_side']
        source_info = dict(opponent=game['opponent'], partition=game['partition'],
                           trajectory=game['trajectory'])
    frames, result = replay['frames'], replay['result']
    score = .5 if result == '1/2-1/2' else float(result == ('1-0' if actor_side == 'white' else '0-1'))
    decisions = len(transitions)
    for r in transitions:
        assert r['native'] == r['candidates'][0]
        assert r['move'] == r['candidates'][r['action']]
        assert all(math.isfinite(float(x)) for fs in r['features'] for x in fs)
        if r['ply'] + 1 < len(frames):
            assert frames[r['ply'] + 1]['move'] == r['move']
    details = terminal_audit(replay, transitions, validate)
    last_transition = transitions[-1]['ply'] if transitions else None
    private = replay.get('privateDiagnostics', {})
    downsample = {side: len(re.findall(r'belief downsample fired', private.get(side, '')))
                  for side in ('white', 'black')}
    # Recorded protocol timestamps include tracking, search, guards, and model overhead.
    times = defaultdict(list)
    prompt = {}
    for event in replay.get('protocol', {}).get('events', []):
        side, msg = event['side'], event['text']
        if event['direction'] == 'input':
            try:
                float(msg)
            except ValueError:
                continue
            prompt[side] = event['atMs']
        elif msg.startswith('move ') and side in prompt:
            times[side].append(event['atMs'] - prompt.pop(side))
    row = dict(file=str(path.relative_to(ROOT)), sha256=checksum, cohort=cohort,
               identity=identity, actor_side=actor_side, source=source_info,
               result=result, reason=replay['reason'], score=score,
               failed_side=replay.get('failedSide'), plies=len(frames) - 1,
               decisions=decisions, interventions=sum(r['action'] != 0 for r in transitions),
               last_transition_ply=last_transition, downsample=downsample,
               latency={side: dict(n=len(v), total_ms=sum(v), max_ms=max(v))
                        for side, v in times.items() if v},
               actor_remaining=frames[-1].get('clocks', [None, None])[actor_side != 'white'],
               terminal=details)
    # Native policy mass inferred only for actual native choices; alternatives' logp
    # does not reveal the total intervention probability.
    native_probs = [math.exp(r['log_probability']) for r in transitions if r['action'] == 0]
    row['native_accept_mean_on_native_choices'] = float(np.mean(native_probs)) if native_probs else None
    row['chosen_zero_sampled_risk'] = sum(r['features'][r['action']][5] == 0 for r in transitions)
    row['feature_belief_max'] = max((math.expm1(r['features'][0][8] * 14) for r in transitions), default=None)
    row['value_sq_error'] = sum((r['value'] - (2 * score - 1)) ** 2 for r in transitions)
    row['intervention_details'] = [dict(ply=r['ply'], native=r['native'], chosen=r['move'],
                                       native_value=r['features'][0][0],
                                       chosen_value=r['features'][r['action']][0],
                                       native_strategy=r['features'][0][3],
                                       sampled_fatal=r['features'][r['action']][5])
                                   for r in transitions if r['action'] != 0]
    return row


def summarize(rows):
    terminal = [r for r in rows if r['terminal']]
    t = [r['terminal'] for r in terminal]
    records = [r for r in t if r['controller_transition']]
    recoverable = [r for r in records if r['safe']]
    chosen_risks = [c['sampled_fatal'] for r in records
                    for c in r['controller_transition']['candidates']
                    if c['move'] == r['played']]
    return dict(games=len(rows), wld=[sum(r['score'] == x for r in rows) for x in (1, 0, .5)],
                score=float(np.mean([r['score'] for r in rows])),
                reasons=dict(Counter(r['reason'] for r in rows)),
                failures=dict(Counter((r['failed_side'] == r['actor_side']) and 'actor' or 'opponent'
                                      for r in rows if r['failed_side'])),
                plies_median=float(np.median([r['plies'] for r in rows])),
                decisions=sum(r['decisions'] for r in rows),
                interventions=sum(r['interventions'] for r in rows),
                games_with_intervention=sum(r['interventions'] > 0 for r in rows),
                terminal_games=len(t), terminal_actor_losses=sum(r['terminal']['loser'] == r['actor_side'] for r in terminal),
                one_ply_escape=sum(r['safe'] > 0 for r in t),
                no_one_ply_escape=sum(r['safe'] == 0 for r in t),
                visibility=dict(Counter(r['visibility'] for r in t)),
                already_attacked=sum(r['already_attacked'] for r in t),
                king_moves=sum(r['king_move'] for r in t),
                visibly_rejectable=sum(r['visibly_rejectable'] for r in t),
                visibly_rejectable_with_visible_safe=sum(r['visibly_rejectable'] and r['visible_safe'] > 0 for r in t),
                nonnegative_material_losses=sum(r['material_cp'] >= 0 for r in t),
                terminal_recorded_candidates=len(records),
                terminal_recorded_with_true_escape=len(recoverable),
                terminal_shortlist_has_escape=sum(r['controller_transition']['any_safe'] for r in recoverable),
                terminal_shortlist_no_escape=sum(not r['controller_transition']['any_safe'] for r in recoverable),
                terminal_override=sum(r['controller_transition']['changed'] for r in records),
                terminal_override_native_survives=sum(r['controller_transition']['changed'] and not r['controller_transition']['native_fatal'] for r in records),
                fatal_action_zero_sampled_risk=sum(x == 0 for x in chosen_risks),
                fatal_action_positive_sampled_risk=sum(x > 0 for x in chosen_risks),
                downsample_sides=sum(n > 0 for r in rows for n in r['downsample'].values()),
                downsample_events=sum(n for r in rows for n in r['downsample'].values()))


def pair_interval(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r['identity']['seed']].append(r['score'])
    values = np.array([np.mean(v) for v in groups.values()])
    rng = np.random.default_rng(271127)
    samples = np.mean(rng.choice(values, size=(10000, len(values))), axis=1)
    return np.quantile(samples, [.025, .975]).tolist()


def tasks():
    plans, integrity = [], []
    for folder in sorted((RUN / 'rounds').iterdir()):
        if not folder.is_dir():
            continue
        manifest = read(folder / 'manifest.json')
        complete_path = folder / 'complete.json'
        files = sorted(p for p in folder.glob('*.pt') if p.stem.isdigit())
        if not complete_path.exists():
            integrity.append(dict(folder=folder.name, status='partial', files=len(files), planned=manifest['games'],
                                  actor_present=(folder / 'actor.pt').exists()))
            continue
        complete = read(complete_path)
        assert hashlib.sha256((folder / 'manifest.json').read_bytes()).hexdigest() == complete['manifest_sha256']
        assert len(complete['records']) == manifest['games']
        indexed = set(complete['records'])
        missing = indexed - {p.name for p in files}
        integrity.append(dict(folder=folder.name, status='complete' if not missing else 'missing_downloads',
                              indexed=len(indexed), files=len(files), missing=sorted(missing)))
        for name, expected in sorted(complete['records'].items()):
            if (folder / name).exists():
                # Exhaustive frame/observation verification on every evaluation.
                plans.append((str(folder / name), expected, manifest['phase'], manifest['phase'] != 'train'))
    indexed = read(SOURCE / 'index.json')
    for r in indexed['records']:
        plans.append((str(SOURCE / r['file']), r['sha256'], 'source', True))
    return plans, integrity


def plot(report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.4), constrained_layout=True)
    evaluations = report['evaluations']
    x = [r['update'] for r in evaluations]
    y = np.array([r['summary']['score'] * 100 for r in evaluations])
    intervals = np.array([r['paired_interval'] for r in evaluations]) * 100
    axes[0, 0].errorbar(x, y, yerr=[y - intervals[:, 0], intervals[:, 1] - y], marker='o', capsize=5)
    axes[0, 0].axhline(50, color='gray', linestyle='--')
    axes[0, 0].set(title='Controller vs native: fresh evaluations', xlabel='PPO update', ylabel='Game score (%)', ylim=(30, 70))
    axes[0, 0].text(.03, .03, '200 games / 100 color pairs per point\n95% paired bootstrap; selection evaluations', transform=axes[0, 0].transAxes, fontsize=9)
    metrics = read(RUN / 'metrics.json')['train']
    axes[0, 1].plot([m['update'] for m in metrics], [100 * m['rollout']['intervention_fraction'] for m in metrics], alpha=.5, linewidth=.7)
    for lo, hi in [(1, 50), (51, 100), (101, 200), (201, 300), (301, report['metrics_update'])]:
        window = [m for m in metrics if lo <= m['update'] <= hi]
        frac = 100 * sum(m['rollout']['interventions'] for m in window) / sum(m['rollout']['decisions'] for m in window)
        axes[0, 1].plot([lo, hi], [frac, frac], color='black', linewidth=3)
    axes[0, 1].set(title='Intervention exploration shrinks during training', xlabel='PPO update', ylabel='Changed / eligible decisions (%)')
    for ax, key, title in [(axes[1, 0], 'eval_actor_loss', 'Controller king-loss endings (evaluations)'),
                            (axes[1, 1], 'source_native_loss', 'Native Misty king-loss endings (source corpus)')]:
        s = report['terminal_groups'][key]
        vals = [s['no_one_ply_escape'], s['one_ply_escape']]
        ax.bar(['No one-ply escape', 'One-ply escape exists'], vals, color=['#8998aa', '#d87843'])
        for i, n in enumerate(vals):
            ax.text(i, n, str(n), ha='center', va='bottom')
        ax.set(title=f'{title}\nn={s["games"]}; truth-only survival labels', ylabel='Games')
    fig.suptitle('Misty: saved-game failure audit, local snapshot 2026-11-27', fontsize=15)
    fig.savefig(OUT / 'failure-overview.png', dpi=170)
    plt.close(fig)


def export_cases(rows):
    losses = [r for r in rows if r['cohort'] == 'eval' and r['terminal']
              and r['terminal']['loser'] == r['actor_side']]
    selected = sorted(losses, key=lambda r: hashlib.sha256(r['file'].encode()).hexdigest())[:50]
    for r in losses:
        if r['terminal']['visibly_rejectable'] and r['terminal']['safe'] and r not in selected:
            selected.append(r)
    directory = OUT / 'belief-inputs'
    directory.mkdir(exist_ok=True)
    for i, r in enumerate(selected):
        game = torch.load(ROOT / r['file'], map_location='cpu', weights_only=True)
        data = dict(file=r['file'], selection='systematic_hash_sample' if i < 50 else 'additional_visible_escape',
                    seed=game['identity']['seed'], side=game['side'], frames=game['replay']['frames'],
                    terminal_ply=r['terminal']['ply'],
                    transitions=[{k: v for k, v in t.items() if k != 'tokens'} for t in game['transitions']])
        path = directory / f'{i:03d}.json'
        if path.exists():
            assert read(path) == data, 'Frozen case export changed'
        else:
            write_json(path, data)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plans, integrity = tasks()
    write_json(OUT / 'inventory.json', dict(rounds=integrity, files=len(plans),
                                           inputs=[dict(file=str(Path(p).relative_to(ROOT)), sha256=h, cohort=c, full_validation=v) for p, h, c, v in plans]))
    cache = OUT / 'games.jsonl'
    if cache.exists():
        rows = [json.loads(line) for line in cache.open()]
        assert {(r['file'], r['sha256']) for r in rows} == {(str(Path(p).relative_to(ROOT)), h) for p, h, _, _ in plans}, 'Snapshot changed: choose a new output or remove only derived cache'
        for path, expected, _, _ in plans:
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == expected, f'Cached input changed: {path}'
    else:
        rows = []
        with cache.open('w') as out, ProcessPoolExecutor(max_workers=4) as pool:
            for i, row in enumerate(pool.map(analyze_game, plans, chunksize=16), 1):
                rows.append(row)
                out.write(json.dumps(row, separators=(',', ':')) + '\n')
                if i % 500 == 0:
                    out.flush()
                    print(f'Audited {i}/{len(plans)} games', flush=True)
    metrics = read(RUN / 'metrics.json')
    validation_path = OUT / 'replay-validation.json'
    validation_plans = [task for task in plans if task[3]]
    if validation_path.exists():
        verified = read(validation_path)
        assert {(r['file'], r['sha256']) for r in verified} == {
            (str(Path(p).relative_to(ROOT)), h) for p, h, _, _ in validation_plans}
    else:
        with ProcessPoolExecutor(max_workers=4) as pool:
            verified = list(pool.map(validate_saved_replay, validation_plans, chunksize=16))
        write_json(validation_path, verified)
    for r in rows:
        if r['cohort'] == 'source':
            continue
        path = ROOT / r['file']
        plan = read(path.parent / 'manifest.json')
        assert r['identity']['phase'] == plan['phase'] == r['cohort']
        assert r['identity']['number'] == plan['number']
        assert r['identity']['index'] == int(path.stem)
        assert r['identity']['actor_sha256'] == plan['actor_sha256']
    report = dict(metrics_update=metrics['update'], status=read(RUN / 'status.json'),
                  inventory=integrity, total_games=len(rows),
                  cohorts={c: summarize([r for r in rows if r['cohort'] == c]) for c in sorted({r['cohort'] for r in rows})},
                  evaluations=[], terminal_groups={})
    for update in sorted({r['identity']['number'] for r in rows if r['cohort'] == 'eval'}):
        sample = [r for r in rows if r['cohort'] == 'eval' and r['identity']['number'] == update]
        s = summarize(sample)
        saved = next(m for m in metrics['evaluations'] if m['update'] == update)
        assert s['wld'] == saved['wld'] and abs(s['score'] - saved['score']) < 1e-12
        assert s['decisions'] == saved['decisions'] and s['interventions'] == saved['interventions']
        report['evaluations'].append(dict(update=update, summary=s, paired_interval=pair_interval(sample)))
    groups = dict(
        eval_actor_loss=[r for r in rows if r['cohort'] == 'eval' and r['terminal'] and r['terminal']['loser'] == r['actor_side']],
        eval_native_loss=[r for r in rows if r['cohort'] == 'eval' and r['terminal'] and r['terminal']['loser'] != r['actor_side']],
        train_actor_loss=[r for r in rows if r['cohort'] == 'train' and r['terminal'] and r['terminal']['loser'] == r['actor_side']],
        train_native_loss=[r for r in rows if r['cohort'] == 'train' and r['terminal'] and r['terminal']['loser'] != r['actor_side']],
        source_native_loss=[r for r in rows if r['cohort'] == 'source' and r['terminal'] and (r['source']['opponent'] == 'misty' or r['terminal']['loser'] == r['actor_side'])])
    for key, sample in groups.items():
        report['terminal_groups'][key] = summarize(sample)
    report['source_opponents'] = {op: summarize([r for r in rows if r['cohort'] == 'source' and r['source']['opponent'] == op])
                                  for op in sorted({r['source']['opponent'] for r in rows if r['source']})}
    write_json(OUT / 'summary.json', report)
    export_cases(rows)
    plot(report)
    print(json.dumps(dict(total_games=len(rows), cohorts=report['cohorts'], terminal_groups=report['terminal_groups']), indent=2), flush=True)


if __name__ == '__main__':
    main()
