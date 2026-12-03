"""Audit a completed native-Misty reranker campaign without fitting or matches."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
from statistics import fmean

import numpy as np
import torch

from bots.misty.features import FEATURES, Reranker


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked(path, expected):
    assert digest(path) == expected, str(path)
    return read(path)


def summarize(records):
    clusters = defaultdict(list)
    for row in records:
        clusters[row['source_seed']].append(row['gain'])
    groups = list(clusters.values())
    rng = random.Random(19182)
    samples = []
    for _ in range(2000):
        values = [x for group in rng.choices(groups, k=len(groups)) for x in group]
        samples.append(fmean(values))
    samples.sort()
    changes = [r for r in records if r['changed']]
    return dict(gain=fmean(r['gain'] for r in records), interval=[samples[49], samples[1949]],
                roots=len(records), source_pairs=len(groups), changed=len(changes),
                helped=sum(r['gain'] > 0 for r in changes), harmed=sum(r['gain'] < 0 for r in changes),
                tied=sum(r['gain'] == 0 for r in changes),
                native_score=fmean(r['native_confirmation_score'] for r in records),
                chosen_score=fmean(r['chosen_confirmation_score'] for r in records))


def verify_collection(base, source):
    indexed = read(base / 'index.json')
    checked(source / 'index.json', indexed['campaign']['source_index_sha256'])
    source_records = {row['file']: row for row in read(source / 'index.json')['records']}
    rows, statuses, reasons, shards, candidate_counts = [], Counter(), Counter(), set(), Counter()
    raw_count, probe_count = 0, 0
    pair_splits = {}
    for folder in sorted(base.glob('shard-*')):
        complete = read(folder / 'complete.json')
        plan = checked(folder / 'manifest.json', complete['manifest_sha256'])
        shards.add(plan['shard'])
        assert {k: v for k, v in plan.items() if k not in ('shard', 'roots')} == indexed['campaign']
        assert len(plan['roots']) == len(complete['records'])
        for i, root in enumerate(plan['roots']):
            directory = folder / f'root-{i:04d}'
            done = checked(directory / 'complete.json', complete['records'][directory.name])
            probe = checked(directory / 'probe.json', done['records']['probe.json'])
            assert probe['root'] == root
            probe_count += 1
            part, seed = root['partition'], root['source_seed']
            if seed in pair_splits:
                assert pair_splits[seed] == part
            pair_splits[seed] = part
            source_game = checked(source / root['source'], root['source_sha256'])
            assert source_records[root['source']]['sha256'] == root['source_sha256']
            assert source_records[root['source']]['partition'] == part
            assert source_game['seed'] == seed
            data = probe['probe']
            statuses[f'{part}/{data["status"]}'] += 1
            assert done['status'] == data['status']
            if data['status'] != 'ok':
                assert set(done['records']) == {'probe.json'}
                continue
            original = next(r for r in source_game['roots'] if r['ply'] == root['ply'])
            assert original['tokens'] == data['tokens']
            assert data['native'] == data['candidates'][0]
            assert all(move in original['legal'] for move in data['candidates'])
            candidate_counts[len(data['candidates'])] += 1
            scores = []
            for branch, action in enumerate(data['candidates']):
                prefix = [f['move'] for f in source_game['replay']['frames'][1:root['ply'] + 1]] + [action]
                assert read(directory / f'prefix-{i:04d}-{branch}.json') == prefix
                samples = []
                for repeat in range(plan['repeats']):
                    name = f'{i:04d}-{branch}-misty-{repeat:03d}.json'
                    result = checked(directory / name, done['records'][name])
                    expected_seed = plan['runtime']['seed'] + plan['shard'] * 1_000_000 + i * 1000 + repeat
                    assert (result['root'], result['branch'], result['action'], result['opponent'],
                            result['repeat'], result['seed']) == (i, branch, action, 'misty', repeat, expected_seed)
                    assert result['reason'] in ('King capturable', 'Threefold repetition', '50-move rule')
                    score = .5 if result['result'] == '1/2-1/2' else float(
                        result['result'] == ('1-0' if root['side'] == 'white' else '0-1'))
                    assert score == result['score']
                    samples.append(score)
                    reasons[result['reason']] += 1
                    raw_count += 1
                scores.append(samples)
            assert len(done['records']) == 1 + len(data['candidates']) * plan['repeats']
            row = dict(root=root, **data, scores=scores)
            rows.append(row)
    assert shards == set(range(32))
    assert rows == indexed['rows']
    assert dict(statuses) == indexed['statuses']
    return indexed, dict(shards=len(shards), probes=probe_count, continuation_games=raw_count,
                         statuses=dict(statuses), candidate_counts=dict(candidate_counts),
                         terminal_reasons=dict(reasons),
                         historical_failure_files=[str(p.relative_to(base)) for p in base.rglob('failure-*.json')])


@torch.inference_mode()
def analyze(base, source):
    document, integrity = verify_collection(base, source)
    folder = base / 'fit'
    results = read(folder / 'results.json')
    manifest = checked(folder / 'manifest.json', results['manifest_sha256'])
    assert digest(base / 'index.json') == manifest['index_sha256']
    saved_decisions = checked(folder / 'decisions.json', results['decisions_sha256'])
    models, checkpoints = defaultdict(list), []
    for fit in results['fits']:
        path = folder / fit['file']
        assert digest(path) == fit['sha256']
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        assert checkpoint['index_sha256'] == manifest['index_sha256']
        assert checkpoint['selected'] == fit['selected']
        assert checkpoint['arm'] == fit['arm'] and checkpoint['seed'] == fit['seed']
        assert checkpoint['feature_names'] == document['feature_names'] == list(FEATURES)
        assert all(torch.isfinite(x).all() for x in checkpoint['state_dict'].values())
        trace = fit['trace']
        assert [r['epoch'] for r in trace] == list(range(manifest['epochs'] + 1))
        assert trace[-1]['optimizer_steps'] == 420
        best = max(trace, key=lambda r: r['validation_selection_gain'])
        assert best == fit['selected']
        model = Reranker(checkpoint['context_size'], fit['arm'] == 'history').eval()
        model.load_state_dict(checkpoint['state_dict'])
        models[fit['arm']].append(model)
        checkpoints.append(dict(arm=fit['arm'], seed=fit['seed'], selected=fit['selected'],
                                total_steps=trace[-1]['optimizer_steps'],
                                parameters=sum(p.numel() for p in model.parameters())))
    decisions, diagnostics = [], defaultdict(list)
    pair_repeatability = defaultdict(Counter)
    saturation, split_counts = defaultdict(Counter), Counter()
    for row in document['rows']:
        root, scores = row['root'], np.asarray(row['scores'])
        part = root['partition']
        split_counts[part] += 1
        features = torch.tensor(row['features'], dtype=torch.float32)
        context = torch.tensor(row['context'], dtype=torch.float32)
        assert np.isfinite(scores).all() and torch.isfinite(features).all() and torch.isfinite(context).all()
        assert features.shape == (len(row['candidates']), len(FEATURES))
        first, last = scores[:, :8].mean(1), scores[:, 8:].mean(1)
        saturation[part]['identical_all_outcomes'] += int(len(set(scores.flat)) == 1)
        saturation[part]['different_means'] += int(len(set(scores.mean(1))) > 1)
        for left in range(len(scores)):
            for right in range(left + 1, len(scores)):
                a, b = first[left] - first[right], last[left] - last[right]
                pair_repeatability[part]['pairs'] += 1
                if a and b:
                    pair_repeatability[part]['comparable'] += 1
                    pair_repeatability[part]['agreed'] += int(a*b > 0)
        choices = dict(native=0, native_value=int(features[:, 0].argmax()),
                       independent_seed_alternative=0 if first[0] == first.max() else int(first.argmax()))
        predicted = {}
        for arm, ensemble in models.items():
            predicted[arm] = torch.stack([m(features, context) for m in ensemble]).mean(0).numpy()
            choices[arm] = int(predicted[arm].argmax())
        source_game = read(source / root['source'])
        original = next(r for r in source_game['roots'] if r['ply'] == root['ply'])
        for arm, choice in choices.items():
            record = dict(partition=part, arm=arm, source=root['source'], source_seed=root['source_seed'],
                          ply=root['ply'], choice=row['candidates'][choice], native=row['native'],
                          gain=float(last[choice]-last[0]), changed=choice != 0,
                          native_confirmation_score=float(last[0]), chosen_confirmation_score=float(last[choice]))
            if part != 'train':
                decisions.append(record)
            detail = dict(record, stratum=root['stratum'], selection_gain=float(first[choice]-first[0]),
                          fatal=original['legal'][row['candidates'][choice]]['fatal'],
                          native_fatal=original['legal'][row['native']]['fatal'])
            if arm in predicted:
                p, target = predicted[arm], scores.mean(1)
                pairs = [(i,j) for i in range(len(p)) for j in range(i+1,len(p))]
                detail['pair_mse'] = fmean(float(((p[i]-p[j])-(target[i]-target[j]))**2) for i,j in pairs)
                detail['predicted_advantage'] = float(p[choice] - p[0])
                detail['native_strategy_probability'] = float(features[0, 3])
                detail['chosen_strategy_probability'] = float(features[choice, 3])
            diagnostics[f'{part}/{arm}'].append(detail)
    assert dict(split_counts) == manifest['split_counts']
    key = lambda row: (row['partition'], row['source'], row['ply'], row['arm'])
    ordered, saved_ordered = sorted(decisions, key=key), sorted(saved_decisions, key=key)
    if ordered != saved_ordered:
        differences = [(new, old) for new, old in zip(ordered, saved_ordered) if new != old]
        raise ValueError(f'Prediction recount differs in {len(differences)} decisions: {differences[:2]}')
    confirmation = {}
    for part in ('validation', 'test'):
        confirmation[part] = {}
        for arm in choices:
            records = [r for r in decisions if r['partition'] == part and r['arm'] == arm]
            summary = summarize(records)
            expected = results['confirmation'][part][arm]
            assert {k: summary[k] for k in expected} == expected
            confirmation[part][arm] = summary
    metrics = {}
    for key, rows in diagnostics.items():
        metrics[key] = dict(roots=len(rows), selection_gain=fmean(r['selection_gain'] for r in rows),
                            confirmation_gain=fmean(r['gain'] for r in rows),
                            fatal_choices=sum(r['fatal'] for r in rows), native_fatal_choices=sum(r['native_fatal'] for r in rows))
        if 'pair_mse' in rows[0]:
            metrics[key]['pair_mse'] = fmean(r['pair_mse'] for r in rows)
    return dict(integrity=integrity, fit_manifest=manifest, checkpoints=checkpoints,
                analysis_code_sha256=digest(Path(__file__)),
                inference_code_sha256=digest(Path(__file__).resolve().parents[1] / 'bots/misty/features.py'),
                confirmation=confirmation, diagnostics=metrics, repeatability=dict(pair_repeatability),
                largest_test_history_harms=sorted(diagnostics['test/history'], key=lambda r: r['gain'])[:3],
                saturation=dict(saturation), runtime=document['campaign']['runtime'],
                live_results_present=(base / 'live/results.json').exists()), diagnostics, results


def plots(base, report, results):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    arms = ['native_value', 'independent_seed_alternative', 'native_features', 'history']
    labels = ['Highest native value', 'Alternative selected\non separate seeds', 'Native-features model', 'History model']
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout='constrained', sharey=True)
    for ax, part in zip(axes, ('validation', 'test')):
        rows = [report['confirmation'][part][arm] for arm in arms]
        means = np.array([r['gain'] for r in rows])*100
        lo = means-np.array([r['interval'][0] for r in rows])*100
        hi = np.array([r['interval'][1] for r in rows])*100-means
        ax.errorbar(means, np.arange(4), xerr=[lo,hi], fmt='o', capsize=4, color='#246c90')
        ax.axvline(0, color='#666666', linewidth=1)
        ax.set(yticks=np.arange(4), yticklabels=labels, xlabel='Score change vs native choice (percentage points)',
               title=f'{part.capitalize()}, {rows[0]["roots"]} positions, {rows[0]["source_pairs"]} source pairs', xlim=(-8,11))
        ax.grid(axis='x', alpha=.2)
    axes[0].invert_yaxis()
    fig.suptitle('Independent continuation seeds: validation advantage fails to carry over to test')
    fig.savefig(base/'analysis/confirmation.png', dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9,4.5), layout='constrained')
    for fit in results['fits']:
        ax.plot([r['epoch'] for r in fit['trace']], [100*r['validation_selection_gain'] for r in fit['trace']],
                label=f'{fit["arm"]}, seed {fit["seed"]}')
        best = fit['selected']
        ax.scatter(best['epoch'], 100 * best['validation_selection_gain'], s=45)
    ax.set(
        xlabel='Training epoch',
        ylabel='Validation selection score change (percentage points)',
        title='Checkpoint selection uses the first eight validation seeds',
    )
    ax.axhline(0, color='#666666', linewidth=1)
    ax.legend(fontsize=8)
    fig.savefig(base / 'analysis/selection.png', dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('out/cluster/misty-reranker-v1'))
    parser.add_argument('--source', type=Path, default=Path('out/cluster/misty-orcd-v1'))
    args = parser.parse_args()
    torch.set_num_threads(1)
    report, decisions, results = analyze(args.input, args.source)
    dest = args.input / 'analysis'
    dest.mkdir(exist_ok=True)
    (dest / 'audit.json').write_text(json.dumps(report, indent=2) + '\n')
    (dest / 'decision-diagnostics.json').write_text(json.dumps(decisions, indent=2) + '\n')
    plots(args.input, report, results)
    print(json.dumps({k: v for k, v in report.items() if k != 'runtime'}, indent=2))


if __name__ == '__main__':
    main()
