"""Audit frozen prior-ablation games and native-Misty reference results."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

from analysis.io import read_json, sha256

ARMS = ('misty_prior_search', 'uniform_search', 'native_misty')
LABELS = {'misty_prior_search': 'Python search + Misty prior',
          'uniform_search': 'Python search + uniform prior',
          'native_misty': 'Previous native Misty v1.6'}


def native_move_likelihood(base, games):
    """Score executed native moves from each mover's own recorded information."""
    sys.path.insert(0, str((base / 'source-snapshot').resolve()))
    import torch
    from search.opponent_prior import MistyStudentPrior
    from search.prior_network import action_id
    from starters.shared.boosted_features import BoostedHistory
    from starters.shared.moves import ObservationTracker, candidates
    import chess

    torch.set_num_threads(1)
    prior = MistyStudentPrior(base / 'snapshots/prior.pt')
    assert all(torch.isfinite(p).all() for p in prior.model.parameters())
    records = []
    with torch.inference_mode():
        for game in games:
            if 'native_misty' not in (game['left'], game['right']):
                continue
            side = game['left_color'] == 'black'
            tracker, history = ObservationTracker(side), BoostedHistory(side)
            color = 'white' if side else 'black'
            for ply, frame in enumerate(game['replay']['frames'][:-1]):
                tracker.observe(frame[color])
                history.observe(frame[color], ply)
                if (ply % 2 == 0) != side:
                    continue
                move = chess.Move.from_uci(game['replay']['frames'][ply + 1]['move'])
                legal = candidates(tracker.current, side, tracker.rights, tracker.previous,
                                   apply_king_safety=False)[1]
                assert move in legal
                tokens = torch.tensor([history.encoded_tokens(tracker.rights)], dtype=torch.uint8)
                logits = prior.model(tokens)[0]
                indices = [action_id(candidate, side) for candidate in legal]
                probabilities = .95 * logits[indices].double().softmax(0) + .05 / len(legal)
                actual = legal.index(move)
                records.append(dict(seed=game['seed'], side=side, ply=ply,
                                    nll=float(-probabilities[actual].log()), uniform_nll=float(np.log(len(legal))),
                                    correct=int(probabilities.argmax()) == actual))
                tracker.record_move(move)
                history.record_move(move)
    return dict(decisions=len(records), nll=float(np.mean([r['nll'] for r in records])),
                uniform_nll=float(np.mean([r['uniform_nll'] for r in records])),
                agreement=float(np.mean([r['correct'] for r in records])),
                prior_epoch=prior.metadata['epoch'], parameters=sum(p.numel() for p in prior.model.parameters()),
                records=records)


def interval(values):
    values = np.asarray(values)
    rng = np.random.default_rng(61191)
    samples = values[rng.integers(len(values), size=(4000, len(values)))].mean(1)
    return np.quantile(samples, [.025, .975]).tolist()


def audit(base):
    manifest = read_json(base / 'manifest.json')
    complete = read_json(base / 'complete.json')
    saved = read_json(base / 'results.json')
    assert sha256(base / 'manifest.json') == complete['manifest_sha256'] == saved['manifest_sha256']
    assert sha256(base / 'snapshots/prior.pt') == manifest['prior_sha256']
    assert sha256(base / 'snapshots/best320.pt') == manifest['actor_sha256']
    root = base.resolve().parents[2]
    native_package = root / 'out/external/misty-5ba2c31/src/fow_chess'
    for name, expected in manifest['native']['misty_files'].items():
        assert sha256(native_package / name) == expected
    assert sha256(root / 'out/external/stockfish14/src/stockfish') == manifest['native']['stockfish_sha256']
    assert sha256(root / 'out/external/stockfish14/src/nn-3475407dc199.nnue') == manifest['native']['nnue_sha256']
    assert sha256(root / 'out/external/misty-python/fow_rust.so') == manifest['native']['rust_sha256']
    for name, expected in manifest['code'].items():
        assert sha256(base / 'source-snapshot' / name) == expected
    for name, expected in manifest['native']['code'].items():
        assert sha256(base / 'source-snapshot' / name) == expected
    games = []
    clock_times = defaultdict(list)
    for name, expected in complete['records'].items():
        path = base / 'games' / name
        assert sha256(path) == expected
        row = read_json(path)
        assert row['seed'] == manifest['native']['seed'] + row['pair']
        replay = row['replay']
        assert replay['white'] == (row['left'] if row['left_color'] == 'white' else row['right'])
        assert replay['black'] == (row['right'] if row['left_color'] == 'white' else row['left'])
        assert replay['result'] == row['result'] and replay['reason'] == row['reason']
        assert row['failure'] == replay.get('failedSide')
        assert row['plies'] == len(replay['frames']) - 1
        score = .5 if row['result'] == '1/2-1/2' else float(
            row['result'] == ('1-0' if row['left_color'] == 'white' else '0-1'))
        assert score == row['score']
        increment = replay['timeControl']['incrementSeconds']
        for ply, (before, after) in enumerate(zip(replay['frames'], replay['frames'][1:])):
            side_index = ply % 2
            color = 'white' if side_index == 0 else 'black'
            arm = row['left'] if row['left_color'] == color else row['right']
            elapsed = before['clocks'][side_index] + increment - after['clocks'][side_index]
            assert elapsed >= -1e-5
            clock_times[arm].append(max(0., elapsed))
        games.append(row)
    assert len(games) == 6 * manifest['pairs']
    matchups, diagnostics, pair_scores = {}, defaultdict(list), {}
    for a, b in combinations(ARMS, 2):
        rows = [r for r in games if (r['left'], r['right']) == (a, b)]
        expected_keys = {(i, c) for i in range(manifest['pairs']) for c in ('white', 'black')}
        assert {(r['pair'], r['left_color']) for r in rows} == expected_keys
        assert len(rows) == len(expected_keys)
        scores = [np.mean([r['score'] for r in rows if r['pair'] == i]) for i in range(manifest['pairs'])]
        pair_scores[a, b] = scores
        result = dict(score=float(np.mean(scores)), interval=interval(scores), games=len(rows),
                      wld=[sum(r['score'] == s for r in rows) for s in (1., 0., .5)],
                      mean_plies=float(np.mean([r['plies'] for r in rows])),
                      by_color={c: float(np.mean([r['score'] for r in rows if r['left_color'] == c]))
                                for c in ('white', 'black')},
                      by_seed={str(r['seed']): float(np.mean([g['score'] for g in rows if g['seed'] == r['seed']])) for r in rows},
                      terminations=dict(Counter(r['reason'] for r in rows)),
                      failures=[{k: r[k] for k in ('pair', 'left_color', 'reason', 'failure')} for r in rows if r['failure']])
        reported = saved['matchups'][f'{a}--{b}']
        assert result['score'] == reported['score'] and result['interval'] == reported['paired_interval']
        assert result['wld'] == reported['wld']
        matchups[f'{a}--{b}'] = result
        for row in rows:
            for arm, report in row['diagnostics'].items():
                assert sum(report['statuses'].values()) == report['decisions'] == len(report['events'])
                diagnostics[arm].append(report)
    tracking = {}
    for arm, reports in diagnostics.items():
        events = [event for report in reports for event in report['events']]
        statuses = dict(Counter(event['status'] for event in events))
        durations = [event['seconds'] for event in events]
        first_stops = [next((i + 1 for i, e in enumerate(r['events']) if e['status'] == 'tracker_stopped'), None)
                       for r in reports]
        stopped = [i for i in first_stops if i is not None]
        tracking[arm] = dict(
            games=len(reports), decisions=len(events), statuses=statuses,
            tracker_stopped_games=sum(r['failure'] is not None for r in reports),
            stop_reasons=dict(Counter(r['failure'] for r in reports if r['failure'])),
            median_decision_of_stop=float(np.median(stopped)) if stopped else None,
            search_adjustment_decisions=sum(r['changed_by_search'] for r in reports),
            adjusted_fraction=sum(r['changed_by_search'] for r in reports) / len(events),
            mean_ms=1000 * float(np.mean(durations)),
            p95_ms=1000 * float(np.quantile(durations, .95)), max_ms=1000 * max(durations),
        )
    delta = np.array(pair_scores[ARMS[0], ARMS[2]]) - np.array(pair_scores[ARMS[1], ARMS[2]])
    matrix = np.full((3, 3), .5)
    for (a, b), scores in pair_scores.items():
        i, j = ARMS.index(a), ARMS.index(b)
        matrix[i, j], matrix[j, i] = np.mean(scores), 1 - np.mean(scores)
    standings = []
    for i, arm in enumerate(ARMS):
        arm_scores = [r['score'] if r['left'] == arm else 1-r['score'] for r in games if arm in (r['left'], r['right'])]
        standings.append(dict(arm=arm, games=len(arm_scores), score=float(np.mean(arm_scores)),
                              wld=[sum(s == v for s in arm_scores) for v in (1., 0., .5)]))
    report = dict(games=len(games), manifest_sha256=sha256(base / 'manifest.json'), matchups=matchups,
                  analysis_source_sha256=sha256(Path(__file__)),
                  tracking=tracking, row_score_matrix=matrix.tolist(), standings=sorted(standings, key=lambda r: -r['score']),
                  prior_vs_uniform_against_native=dict(gain=float(delta.mean()), interval=interval(delta)),
                  artifact_elapsed_seconds=(base / 'complete.json').stat().st_mtime - (base / 'manifest.json').stat().st_mtime,
                  settings=manifest)
    report['canonical_decision_latency'] = {
        arm: dict(decisions=len(values), mean_ms=1000 * float(np.mean(values)),
                  p95_ms=1000 * float(np.quantile(values, .95)), max_ms=1000 * max(values))
        for arm, values in clock_times.items()
    }
    report['native_move_prediction'] = native_move_likelihood(base, games)
    return report


def chart(base, report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    names = ['Misty-prior\nPython search', 'Uniform-prior\nPython search', 'Native Misty\nv1.6']
    matrix = np.asarray(report['row_score_matrix']) * 100
    count = next(iter(report['matchups'].values()))['games']
    fig, ax = plt.subplots(figsize=(7, 6), layout='constrained')
    heat = ax.imshow(matrix, vmin=0, vmax=100, cmap='RdBu')
    ax.set(xticks=range(3), yticks=range(3), xticklabels=names, yticklabels=names,
           title=f'Row player game score (%)\n{count} games per matchup, balanced colors, 180+2')
    for i in range(3):
        for j in range(3):
            ax.text(j, i, '—' if i == j else f'{matrix[i,j]:.1f}%', ha='center', va='center',
                    color='white' if abs(matrix[i,j]-50) > 28 else 'black', fontsize=13)
    fig.colorbar(heat, ax=ax, label='Game score (%)', shrink=.8)
    fig.savefig(base / 'analysis/score-matrix.png', dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('out/experiments/misty-prior-comparison-20261119'))
    args = parser.parse_args()
    report = audit(args.input)
    dest = args.input / 'analysis'
    dest.mkdir(exist_ok=True)
    (dest / 'audit.json').write_text(json.dumps(report, indent=2) + '\n')
    chart(args.input, report)
    print(json.dumps({k: v for k, v in report.items() if k != 'settings'}, indent=2))


if __name__ == '__main__':
    main()
