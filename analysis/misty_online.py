"""Audit saved online Misty RL artifacts; never launches games or changes weights.

Run: MPLCONFIGDIR=/tmp/fow-mpl .venv/bin/python -m analysis.misty_online
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import pickle
import types

import numpy as np
import torch


class ReplayUnpickler(pickle.Unpickler):
    """Fast primitive-only replay reader: saved games contain no tensors/globals."""
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f'Replay contains a forbidden global: {module}.{name}')


def load_game(path):
    module = types.SimpleNamespace(__name__='primitive_replay_pickle', Unpickler=ReplayUnpickler)
    return torch.load(path, map_location='cpu', weights_only=False, pickle_module=module)


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dump(p, x):
    p.write_text(json.dumps(x, indent=2, allow_nan=False) + '\n')


def summary(a):
    a = np.asarray(a, dtype=float)
    return dict(n=len(a), mean=float(a.mean()), median=float(np.median(a)),
                p95=float(np.quantile(a, .95)), minimum=float(a.min()), maximum=float(a.max())) if len(a) else None


def boot(a, seed=27119):
    a = np.asarray(a, dtype=float)
    rng = np.random.default_rng(seed)
    b = a[rng.integers(len(a), size=(12000, len(a)))].mean(1)
    return np.quantile(b, [.025, .975]).tolist()


def game_score(g):
    r = g['replay']['result']
    return .5 if r == '1/2-1/2' else float(r == ('1-0' if g['side'] == 'white' else '0-1'))


def phase_stats(rows):
    pairs = defaultdict(list)
    for r in rows:
        pairs[r['seed']].append(r['score'])
    assert all(len(v) == 2 for v in pairs.values())
    a = [sum(v)/2 for v in pairs.values()]
    groups = {}
    for name, subset in [('intervened', [r for r in rows if r['interventions']]),
                         ('accepted_only', [r for r in rows if not r['interventions']]),
                         ('white', [r for r in rows if r['side'] == 'white']),
                         ('black', [r for r in rows if r['side'] == 'black'])]:
        groups[name] = dict(games=len(subset), score=float(np.mean([r['score'] for r in subset])) if subset else None,
                            wld=[sum(r['score'] == s for r in subset) for s in (1, 0, .5)])
    return dict(games=len(rows), score=float(np.mean([r['score'] for r in rows])), interval=boot(a),
                wld=[sum(r['score'] == s for r in rows) for s in (1, 0, .5)],
                interventions=sum(r['interventions'] for r in rows), decisions=sum(r['decisions'] for r in rows),
                groups=groups, reasons=dict(Counter(r['reason'] for r in rows)),
                failures=[r for r in rows if r['failed_side']],
                seconds=summary([r['seconds'] for r in rows]), plies=summary([r['plies'] for r in rows]),
                color_pair_scores=a)


def pooled_quality(rows, key):
    n = sum(r[key]['samples'] for r in rows)
    mse = sum(r[key]['mse']*r[key]['samples'] for r in rows)/n
    mae = sum(r[key]['mae']*r[key]['samples'] for r in rows)/n
    target = sum(r[key]['target_mean']*r[key]['samples'] for r in rows)/n
    var = sum((r[key]['target_std']**2+r[key]['target_mean']**2)*r[key]['samples'] for r in rows)/n-target**2
    bias = sum((r[key]['prediction_mean']-r[key]['target_mean'])*r[key]['samples'] for r in rows)/n
    return dict(samples=n, rmse=math.sqrt(mse), mae=mae, pooled_explained_variance=1-(mse-bias**2)/var,
                mean_update_explained_variance=float(np.mean([r[key]['explained_variance'] for r in rows
                                                             if r[key]['explained_variance'] is not None])))


def windows(train):
    result = {}
    for name, lo, hi in [('all', 1, 354), ('first50', 1, 50), ('51to100', 51, 100),
                         ('101to200', 101, 200), ('201to300', 201, 300), ('last50', 305, 354)]:
        rows = [r for r in train if lo <= r['update'] <= hi]
        decisions = sum(r['decisions'] for r in rows)
        result[name] = dict(updates=len(rows), games=sum(r['games'] for r in rows), decisions=decisions,
                           interventions=sum(r['rollout']['interventions'] for r in rows),
                           score=sum(r['rollout']['score']*r['games'] for r in rows)/sum(r['games'] for r in rows),
                           zero_intervention_updates=sum(r['rollout']['interventions'] == 0 for r in rows),
                           critic_before=pooled_quality(rows, 'value_before'), critic_after=pooled_quality(rows, 'value_after'),
                           **{k: summary([r[k] for r in rows]) for k in ['endpoint_entropy', 'endpoint_kl', 'gradient_norm', 'policy_loss']})
        result[name]['intervention_fraction'] = result[name]['interventions']/decisions
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', nargs='?', type=Path, default=Path('out/cluster/misty-rl-20261119'))
    parser.add_argument('--reuse-raw', action='store_true')
    args = parser.parse_args()
    root = args.run.resolve()
    out = root/'analysis'
    out.mkdir(exist_ok=True)
    manifest, metrics, status = [read(root/p) for p in ['manifest.json', 'metrics.json', 'status.json']]
    latest = torch.load(root/'latest.pt', weights_only=True, map_location='cpu')
    assert latest['update'] == metrics['update'] == status['update']
    assert latest['train'] == metrics['train'] and latest['evaluations'] == metrics['evaluations']
    assert latest['manifest_sha256'] == sha(root/'manifest.json')
    assert [r['update'] for r in metrics['train']] == list(range(1, latest['update']+1))
    assert sum(r['optimizer_steps'] for r in metrics['train']) == latest['optimizer_steps']
    optimizer_tensors=[v for state in latest['optimizer']['state'].values() for v in state.values() if isinstance(v,torch.Tensor)]
    assert all(torch.isfinite(t).all() for t in optimizer_tensors)
    assert all(float(state['step'])==latest['optimizer_steps'] for state in latest['optimizer']['state'].values())
    code_checks = {p: (sha(root/'source-snapshot'/p) == h) for p,h in manifest['code'].items()}
    assert all(code_checks.values()), code_checks
    assets = {p: sha(root/'assets'/p) for p in ['best320.pt', 'stockfish', 'nn-3475407dc199.nnue']}
    assert assets['best320.pt'] == manifest['initial_sha256']
    assert assets['stockfish'] == manifest['native']['stockfish']
    assert assets['nn-3475407dc199.nnue'] == manifest['native']['nnue']
    native = {p: sha(root/'source-snapshot/misty-src/fow_chess'/p) == h for p,h in manifest['native']['misty'].items()}
    assert all(native.values())
    if args.reuse_raw:
        raw = read(out/'raw-audit.json')
        probes = torch.load(out/'probes.pt', weights_only=True)
    else:
        games, interventions, probes = [], [], {}
        errors, audited = [], 0
        for directory in sorted((root/'rounds').iterdir()):
            if not directory.is_dir():
                continue
            pm = read(directory/'manifest.json')
            ledger_path = directory/'complete.json'
            ledger = read(ledger_path) if ledger_path.exists() else None
            paths = sorted(directory.glob('[0-9][0-9][0-9][0-9].pt'))
            if ledger:
                assert ledger['manifest_sha256'] == sha(directory/'manifest.json')
                assert set(ledger['records']) == {p.name for p in paths}
            actor = root/f'eval-policy-{pm["number"]:04d}.pt' if pm['phase'] == 'eval' else directory/'input-policy.pt'
            assert sha(actor) == pm['actor_sha256']
            actor_meta = torch.load(actor, weights_only=True, map_location='cpu')
            assert actor_meta['update'] == pm['number']-(pm['phase'] == 'train')
            probe_rows = []
            for path in paths:
                if ledger:
                    assert sha(path) == ledger['records'][path.name], path
                g = load_game(path)
                ident, replay, rows = g['identity'], g['replay'], g['transitions']
                index = int(path.stem)
                assert ident == dict(phase=pm['phase'], number=pm['number'], index=index,
                                     seed={'train':71000000000, 'eval':81000000000}[pm['phase']]+manifest['seed']+pm['number']*10000+index//2,
                                     side='white' if index % 2 == 0 else 'black', actor_sha256=pm['actor_sha256'])
                assert g['side'] == ident['side']
                assert replay['timeControl'] == dict(baseSeconds=180., incrementSeconds=2.)
                score = game_score(g)
                changes = sum(r['action'] != 0 for r in rows)
                gr = dict(phase=pm['phase'], update=pm['number'], index=index, seed=ident['seed'], side=g['side'],
                          score=score, interventions=changes, decisions=len(rows), reason=replay['reason'],
                          failed_side=replay.get('failedSide'), plies=replay['frames'][-1]['ply'], seconds=g['seconds'])
                times = {'controller':[], 'native':[]}
                for prev, frame in zip(replay['frames'], replay['frames'][1:]):
                    assert frame['ply'] == prev['ply']+1
                    color = prev['ply'] % 2
                    cost = prev['clocks'][color]+2-frame['clocks'][color]
                    times['controller' if (color == 0) == (g['side']=='white') else 'native'].append(cost)
                gr['clock_seconds'] = {k:sum(v) for k,v in times.items()}
                gr['move_counts'] = {k:len(v) for k,v in times.items()}
                for r in rows:
                    assert r['native'] == r['candidates'][0] and r['move'] == r['candidates'][r['action']]
                    assert len(r['features']) == len(r['candidates']) and r['features'][0][7] == 1
                    assert r['ply'] % 2 == (0 if g['side']=='white' else 1)
                    if r['ply']+1 < len(replay['frames']):
                        assert r['move'] == replay['frames'][r['ply']+1]['move']
                    else:
                        assert replay['reason']=='Time forfeit' and replay.get('failedSide')==g['side']
                    assert math.isfinite(r['log_probability']) and r['log_probability'] <= 1e-5 and math.isfinite(r['value'])
                    if r['action']:
                        interventions.append(dict(**{k:gr[k] for k in ['phase','update','index','side','score','seed']},
                                                  **{k:r[k] for k in ['ply','action','move','native','log_probability','value','features']}))
                if pm['phase']=='eval' and index < 32 and rows:
                    probe_rows.extend(rows[::max(1,len(rows)//4)][:4])
                if pm['phase']=='train' and pm['number'] in [1,100,200,300,354] and index < 8:
                    probe_rows.extend([dict(r, reward=2*score-1) for r in rows[::max(1,len(rows)//8)][:8]])
                games.append(gr)
                audited += 1
            if probe_rows:
                probes[directory.name] = probe_rows
            if pm['phase']=='eval' or pm['number'] % 25 == 0:
                print('Audited', len(games), 'games', flush=True)
        raw = dict(games=games, interventions=interventions, audited_files=audited, errors=errors)
        dump(out/'raw-audit.json',raw)
        torch.save(probes, out/'probes.pt')
    games = raw['games']
    evaluations = {}
    for e in metrics['evaluations']:
        rows = [r for r in games if r['phase']=='eval' and r['update']==e['update']]
        stats = phase_stats(rows)
        for k in ['games','score','wld','interventions','decisions']:
            assert stats[k] == e[k], (e['update'],k)
        # A changed move can affect only games containing an intervention under an ideal coupled control.
        stats['maximum_direct_gain_bound'] = sum(r['score'] for r in rows if r['interventions'])/len(rows)
        stats['maximum_direct_loss_bound'] = sum(1-r['score'] for r in rows if r['interventions'])/len(rows)
        evaluations[str(e['update'])] = stats
    for r in metrics['train']:
        rows = [g for g in games if g['phase']=='train' and g['update']==r['update']]
        assert len(rows)==r['games']
        assert sum(g['decisions'] for g in rows)==r['decisions']
        assert sum(g['interventions'] for g in rows)==r['rollout']['interventions']
        assert sum(g['score'] for g in rows)/len(rows)==r['rollout']['score']
    checkpoints = {}
    initial = torch.load(root/'eval-policy-0000.pt', weights_only=True)['model']
    for path in [*sorted(root.glob('eval-policy-*.pt')), root/'latest.pt']:
        state = torch.load(path, weights_only=True, map_location='cpu')
        payload = state['model'] if path.name=='latest.pt' else state
        weights = payload['model']
        assert all(torch.isfinite(v).all() for v in weights.values())
        buffers = [k for k in initial if 'running_' in k or 'num_batches_tracked' in k]
        assert all(torch.equal(weights[k], initial[k]) for k in buffers)
        checkpoints[path.name] = dict(update=payload['update'], sha256=sha(path), finite=True,
            bn_buffers_identical=True, delta_l2={g:math.sqrt(sum(float((weights[k]-v).square().sum()) for k,v in initial.items()
                                                if k.startswith(g+'.'))) for g in ['encoder','policy','value']})
        next_input=root/'rounds'/f'train-{payload["update"]+1:04d}'/'input-policy.pt'
        if next_input.exists():
            next_weights=torch.load(next_input,weights_only=True)['model']
            assert all(torch.equal(v,next_weights[k]) for k,v in weights.items())
            checkpoints[path.name]['matches_next_collection_policy']=True
    report = dict(status=status, selected=latest['best'], final=latest['final'],
                  integrity=dict(source_files=len(code_checks), native_source_files=len(native), assets=assets,
                                 game_files=raw['audited_files'], all_checked=True,
                                 rust_binary_note='Installed ORCD Rust extension hash recorded; binary not in downloaded assets.'),
                  checkpoints=checkpoints, optimizer_steps=latest['optimizer_steps'],
                  training=windows(metrics['train']), evaluations=evaluations,
                  totals=dict(games=len(games), training_games=sum(g['phase']=='train' for g in games),
                              eval_games=sum(g['phase']=='eval' for g in games),
                              reasons=dict(Counter(g['reason'] for g in games)),
                              failures=sum(bool(g['failed_side']) for g in games),
                              learner_forfeits=sum(g['reason']=='Time forfeit' and g['failed_side']==g['side'] for g in games),
                              native_forfeits=sum(g['reason']=='Time forfeit' and g['failed_side']!=g['side'] for g in games),
                              game_seconds=sum(g['seconds'] for g in games)),
                  optimization=dict(early_stops=sum(r['early_stop_kl'] for r in metrics['train']),
                      optimizer_state_finite=True, optimizer_parameter_steps_match=True,
                      groups=[{k:g[k] for k in ['lr','eps','weight_decay']} for g in latest['optimizer']['param_groups']],
                      zero_endpoint_kl=sum(r['endpoint_kl']==0 for r in metrics['train']),
                      logp_reconstruction_max=max(r['logp_reconstruction_max_error'] for r in metrics['train']),
                      value_reconstruction_max=max(r['value_reconstruction_max_error'] for r in metrics['train'])))
    rng = np.random.default_rng(17)
    initial_pairs = np.array(evaluations['0']['color_pair_scores'])
    report['unpaired_eval_differences_vs_initial'] = {}
    for k,e in evaluations.items():
        if k=='0': continue
        a = np.array(e['color_pair_scores'])
        d = a[rng.integers(len(a),size=(12000,len(a)))].mean(1)-initial_pairs[rng.integers(len(initial_pairs),size=(12000,len(initial_pairs)))].mean(1)
        report['unpaired_eval_differences_vs_initial'][k] = dict(delta=e['score']-evaluations['0']['score'], interval=np.quantile(d,[.025,.975]).tolist())
    for phase in ['train','eval']:
        subset = [g for g in games if g['phase']==phase]
        report[phase+'_timing'] = {who:sum(g['clock_seconds'][who] for g in subset)/sum(g['move_counts'][who] for g in subset)
                                  for who in ['controller','native']}
    dump(out/'audit.json',report)
    plots(out,metrics,report)
    print(json.dumps({k:v for k,v in report.items() if k not in ['evaluations','checkpoints','training']},indent=2), flush=True)


def plots(out, metrics, report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10})
    t = metrics['train']; x = [r['update'] for r in t]
    fig, axes = plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    ax=axes[0,0]
    for k,e in report['evaluations'].items():
        lo,hi=e['interval']; ax.errorbar(int(k),100*e['score'], yerr=[[100*(e['score']-lo)],[100*(hi-e['score'])]],fmt='o',capsize=4,color='#1665ad')
    ax.axhline(50,color='gray',ls='--');ax.set(title='Fresh selection evaluations: 200 games each',ylabel='Score vs native Misty (%)',ylim=(30,75))
    ax=axes[0,1]
    ax.plot(x,[100*r['rollout']['intervention_fraction'] for r in t],alpha=.35,label='Training batch')
    for k,e in report['evaluations'].items():
        ax.scatter(int(k),100*e['interventions']/e['decisions'],color='black')
    ax.set(title='Intervention rate among eligible decisions',ylabel='Changed native move (%)');ax.legend()
    ax=axes[1,0]
    for key,label in [('value_before','Fresh rollout, before fitting'),('value_after','Same batch, after fitting')]:
        y=[r[key]['rmse'] for r in t]; ax.plot(x,y,alpha=.5,label=label)
    ax.set(title='Terminal-return critic error',ylabel='RMSE (return −1 / 0 / +1)');ax.legend()
    ax=axes[1,1]
    ax.plot(x,[r['endpoint_entropy'] for r in t],label='After-update entropy')
    ax.set(title='Conditional policy entropy',ylabel='Entropy (nats)');ax.legend()
    for ax in axes.flat: ax.set_xlabel('Policy update');ax.grid(alpha=.2)
    fig.savefig(out/'learning.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(14,4),constrained_layout=True)
    axes[0].semilogy(x,[max(1e-12,r['endpoint_kl']) for r in t]);axes[0].set(title='Sampled endpoint KL',ylabel='Approximate KL (floor 1e−12)')
    axes[1].plot(x,[r['gradient_norm'] for r in t]);axes[1].axhline(.5,color='black',ls='--');axes[1].set(title='Mean pre-clipping gradient norm',ylabel='Global L2 norm')
    for group in ['encoder','policy','value']:
        axes[2].plot(x,[r['parameter_update_l2'][group] for r in t],label=group)
    axes[2].set(title='Actual parameter changes per update',ylabel='L2 change');axes[2].legend()
    for ax in axes:ax.set_xlabel('Policy update');ax.grid(alpha=.2)
    fig.savefig(out/'optimization.png',dpi=160);plt.close(fig)


if __name__=='__main__':
    main()
