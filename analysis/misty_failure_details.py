"""Assemble diagnostics from the saved-game census and native belief replays."""
import hashlib
import json
from collections import Counter

import chess
import numpy as np

from referee import FowBoard, fow_moves
from .io import ROOT, write_json
from .misty_failures import OUT, RUN, fatal, material


def read(path):
    return json.loads(path.read_text())


def main():
    rows = [json.loads(line) for line in (OUT / 'games.jsonl').open()]
    by_file = {r['file']: r for r in rows}
    beliefs = [read(p) for p in sorted((OUT / 'belief').glob('*.json'))]
    sample = [r for r in beliefs if r['selection'] == 'systematic_hash_sample']
    assert len(sample) == 50
    assert all(b['all_recorded_sizes_match'] and b['all_recorded_risks_match'] for b in beliefs)
    counts = Counter()
    cases = []
    for path in sorted((OUT / 'belief-inputs').glob('*.json')):
        data = read(path)
        belief = read(OUT / 'belief' / path.name)
        row = by_file[data['file']]
        terminal = row['terminal']
        final = belief['rows'][-1]
        board, trail = FowBoard(), []
        for ply, frame in enumerate(data['frames'][:data['terminal_ply'] + 1]):
            if ply:
                board.push(chess.Move.from_uci(frame['move']))
            if (board.turn == (data['side'] == 'white')) and ply >= data['terminal_ply'] - 10:
                played = chess.Move.from_uci(data['frames'][ply + 1]['move'])
                king = board.king(board.turn)
                trail.append(dict(ply=ply, played=played.uci(), material_cp=material(board, board.turn),
                                  already_attacked=board.is_attacked_by(not board.turn, king),
                                  played_is_immediately_fatal=fatal(board, played),
                                  legal_moves=len(fow_moves(board)),
                                  one_ply_surviving_moves=sum(not fatal(board, m) for m in fow_moves(board)),
                                  fen=board.fen(), view=frame[data['side']]))
        cases.append(dict(file=data['file'], selection=data['selection'], terminal=terminal,
                          first_observed_truth_absence=next((r['ply'] for r in belief['rows'] if r.get('truth_position_in_pool') is False), None),
                          final_belief_size=final['size'], truth_position_in_final_pool=final.get('truth_position_in_pool'),
                          exhausted=belief['exhausted'], recent_own_decisions=trail))
        if data['selection'] != 'systematic_hash_sample':
            continue
        counts['games'] += 1
        counts['truth_present'] += final.get('truth_position_in_pool') is True
        counts['truth_absent'] += final.get('truth_position_in_pool') is False
        counts['empty_belief'] += belief['exhausted'] is not None
        counts['one_ply_escape'] += terminal['safe'] > 0
        counts['no_one_ply_escape'] += terminal['safe'] == 0
        counts['exact_risk_enumeration'] += final['risk_probe_exhaustive']
        if final.get('truth_position_in_pool') and terminal['safe']:
            risk = final['full_pool_risk']
            best = min(v['fraction'] for v in risk.values() if v['fraction'] is not None)
            played = risk[terminal['played']]['fraction']
            counts['fatal_in_all_worlds_with_zero_risk_alternative'] += played == 1 and best == 0
    probes = []
    for path in sorted((OUT / 'root-probes').glob('*.json')):
        data = read(path)
        root = data['rows'][-1]
        probe = root['native_probe']
        stage = next(s for s in probe['stages'] if s['stage'] == '_catastrophe_prune')
        assert root['risk_probe_exhaustive']
        incoming = root['full_pool_risk'][stage['before']]['fraction']
        outgoing = root['full_pool_risk'][stage['after']]['fraction']
        assert incoming == 0 and outgoing == 1
        historical = by_file[data['file']]['terminal']['played']
        assert stage['after'] == historical
        probes.append(dict(file=data['file'], belief_worlds=root['size'],
                           before=stage['before'], after=stage['after'],
                           before_risk=incoming, after_risk=outgoing,
                           before_value=probe['values'][stage['before']],
                           after_value=probe['values'][stage['after']],
                           matches_historical_move=True,
                           artifact=str(path.relative_to(ROOT))))
    train = read(RUN / 'metrics.json')['train']
    windows = []
    for lo, hi in [(1, 50), (51, 100), (101, 200), (201, 300), (301, 354)]:
        sample_rows = [r for r in train if lo <= r['update'] <= hi]
        n = sum(r['decisions'] for r in sample_rows)
        changed = sum(r['rollout']['interventions'] for r in sample_rows)
        windows.append(dict(first=lo, last=hi, games=sum(r['games'] for r in sample_rows),
                            decisions=n, interventions=changed, intervention_fraction=changed / n,
                            fresh_rollout_rmse=(sum(r['value_before']['mse'] * r['decisions'] for r in sample_rows) / n) ** .5,
                            same_batch_after_fit_rmse=(sum(r['value_after']['mse'] * r['decisions'] for r in sample_rows) / n) ** .5,
                            mean_update_fresh_ev=float(np.mean([r['value_before']['explained_variance'] for r in sample_rows])),
                            entropy=float(np.mean([r['entropy'] for r in sample_rows]))))
    late = [r for r in rows if r['cohort'] == 'train' and r['identity']['number'] >= 201]
    report = dict(systematic_sample=dict(counts),
                  analysis_sha256={name: hashlib.sha256((ROOT / 'analysis' / name).read_bytes()).hexdigest()
                      for name in ['misty_failures.py', 'misty_belief_audit.py', 'misty_failure_details.py']},
                  local_stockfish_sha256=hashlib.sha256((ROOT / 'out/external/stockfish14/src/stockfish').read_bytes()).hexdigest(),
                  all_belief_replays=len(beliefs),
                  recorded_checks=sum(len(r['recorded_checks']) for r in beliefs),
                  systematic_recorded_checks=sum(len(r['recorded_checks']) for r in sample),
                  probes=probes, training_windows=windows,
                  late_training_games_with_intervention=sum(r['interventions'] > 0 for r in late),
                  late_training_games=len(late),
                  verified_evaluation_and_source_frames=sum(r['plies'] + 1 for r in rows if r['cohort'] in ('eval', 'source')),
                  cases=len(cases),
                  actor_loss_visible_escapes={c: sum(bool(r['cohort'] == c and r['terminal'] and r['terminal']['loser'] == r['actor_side']
                      and r['terminal']['visibly_rejectable'] and r['terminal']['safe'] > 0) for r in rows)
                      for c in ('eval', 'train')})
    write_json(OUT / 'deep-summary.json', report)
    write_json(OUT / 'case-dossiers.json', cases)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 5.5), constrained_layout=True)
    labels = [p['file'].split('rounds/')[1].replace('.pt', '') for p in probes]
    y = np.arange(len(probes))
    ax.hlines(y, 0, 100, color='#aab3be', linewidth=3)
    ax.scatter(np.zeros(len(probes)), y, c='#268875', s=65, label='Before final prune')
    ax.scatter(np.full(len(probes), 100), y, c='#ce4b42', s=65, label='After final prune')
    ax.set(yticks=y, yticklabels=labels, xlim=(-5, 105), xlabel='Immediate king-loss fraction across ALL retained worlds (%)',
           title='Final catastrophe prune redirects safe moves into certain king loss\n11 targeted saved roots; fresh diagnostic searches, no continuation games')
    ax.invert_yaxis()
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.13), ncol=2, frameon=False)
    fig.savefig(OUT / 'guard-redirections.png', dpi=170)
    plt.close(fig)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
