"""Paired strength/cost audit of the 998-game native-Misty tuning download.

No games are launched. Historical raw artifacts and previous analyses are preserved.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import gzip
import json
from pathlib import Path

import numpy as np

from experiments.common import digest, save
from analysis.misty_tuning import describe


def bootstrap(strata):
    rng=np.random.default_rng(21202)
    samples=np.zeros(8000)
    for values in strata:
        values=np.array(values,dtype=float)
        samples += values[rng.integers(len(values),size=(8000,len(values)))].mean(1)/len(strata)
    return np.quantile(samples,[.025,.975]).tolist()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',nargs='?',type=Path,default=Path('out/cluster/misty-tuning-20261127'))
    args=parser.parse_args();root=args.run.resolve();out=root/'analysis-998-20261202';out.mkdir(exist_ok=True)
    manifest=json.loads((root/'manifest.json').read_text());mh=digest(root/'manifest.json')
    catalog=json.loads((root/'catalog.json').read_text());plan=json.loads((root/'stages/search-screen/plan.json').read_text())
    opponents=plan['opponents']
    for relative,checksum in manifest['code'].items():assert digest(root/'source-snapshot'/relative)==checksum
    for relative,checksum in manifest['native']['misty'].items():assert digest(root/'source-snapshot/misty-src/fow_chess'/relative)==checksum
    for filename,checksum in [('best320.pt',manifest['initial_sha256']),('stockfish',manifest['native']['stockfish']),
                              ('nn-3475407dc199.nnue',manifest['native']['nnue'])]:assert digest(root/'assets'/filename)==checksum
    rows=[];pairs=defaultdict(lambda:defaultdict(dict));cost=defaultdict(float);iterations=defaultdict(list)
    picker=defaultdict(list);observations=0.;memory=[];fallback=Counter();seen=set()
    for path in sorted(root.glob('stages/*/*.json.gz')):
        assert digest(path)==path.with_suffix('.gz.sha256').read_text().strip()
        g=json.load(gzip.open(path,'rt'));ident=g['identity'];s=g['summary'];replay=g['replay']
        assert ident['manifest_sha256']==mh and ident['stage']=='search-screen'
        assert ident['candidate'] in plan['candidates'] and ident['opponent'] in opponents
        assert ident['seed']==manifest['seed']+opponents.index(ident['opponent'])*1000000+ident['pair']
        assert ident['clock']==plan['clock']==[replay['timeControl']['baseSeconds'],replay['timeControl']['incrementSeconds']]
        identity=(ident['candidate'],ident['opponent'],ident['pair'],ident['side']);assert identity not in seen;seen.add(identity)
        score=.5 if replay['result']=='1/2-1/2' else float(replay['result']==('1-0' if ident['side']=='white' else '0-1'))
        assert score==s['score'];assert replay['result'] in ['1-0','0-1','1/2-1/2']
        assert all(s[k]==ident[k] for k in ['candidate','opponent','pair','seed','side'])
        pairs[(ident['candidate'],ident['opponent'])][ident['seed']][ident['side']]=score
        row=dict(s,path=path.name,sha256=digest(path))
        for who in ['candidate','opponent']:
            arm=ident[who];config=catalog[arm];events=g['telemetry'][who]
            headers=[e for e in events if e['kind']=='tuning_config'];assert len(headers)==1
            h=headers[0];assert h['config']==config and h['leaf_depth_actual']==config['depth'] and h['samples_actual']==config['samples']
            assert h['clock_enabled_actual'] is False
            assert next(e for e in events if e['kind']=='guard_policy')['policy']==config['guard_policy']
            picks=[e for e in events if e['kind']=='pick_move']
            cost[config['budget']]+=sum(e['wall_ms']/1000 for e in picks)
            if who=='candidate':
                picker[arm].extend(e['wall_ms']/1000 for e in picks)
                iterations[arm].extend(e['iters'] for e in picks if 'iters' in e)
            observations+=sum(e['wall_ms']/1000 for e in events if e['kind'].startswith('observe'))
            memory.extend(e['rss_peak_bytes']/1024**3 for e in events if 'rss_peak_bytes' in e)
            fallback['fallback_move_events']+=sum(e['kind']=='fallback_move' for e in events)
            fallback['stockfish_material_fallback_events']+=sum(e.get('sf_fb',0)>0 for e in events)
            row[who+'_pick_seconds']=sum(e['wall_ms']/1000 for e in picks)
        rows.append(row)
    complete={k:{seed:sum(sides.values())/2 for seed,sides in seeds.items() if set(sides)=={'white','black'}} for k,seeds in pairs.items()}
    arms={}
    for arm,c in catalog.items():
        games=[r for r in rows if r['candidate']==arm]
        strata=[list(complete[(arm,o)].values()) for o in opponents]
        arms[arm]=dict(config=c,games=len(games),raw_score=float(np.mean([r['score'] for r in games])),
            wld=[sum(r['score']==v for r in games) for v in [1.,0.,.5]],
            paired_score=float(np.mean([np.mean(v) for v in strata])),interval=bootstrap(strata),
            paired_games=2*sum(map(len,strata)),by_opponent={o:dict(games=sum(r['opponent']==o for r in games),
                paired_games=2*len(complete[(arm,o)]),paired_score=float(np.mean(list(complete[(arm,o)].values()))),
                interval=bootstrap([list(complete[(arm,o)].values())])) for o in opponents},
            game_minutes=describe([r['seconds']/60 for r in games]),
            own_pick_seconds=describe(picker[arm]),iterations_per_searched_decision=describe(iterations[arm]))
    def arm_for(budget,depth=1,samples=32,guard='king-safe-prune-v1'):
        return next(k for k,c in catalog.items() if c['budget']==budget and c['depth']==depth and c['samples']==samples and c['guard_policy']==guard)
    contrasts={}
    def contrast(label,a,b):
        strata=[];per_op={}
        for op in opponents:
            seeds=sorted(set(complete[(a,op)])&set(complete[(b,op)]))
            diffs=[complete[(a,op)][s]-complete[(b,op)][s] for s in seeds]
            strata.append(diffs);per_op[op]=dict(pairs=len(seeds),delta=float(np.mean(diffs)),interval=bootstrap([diffs]))
        contrasts[label]=dict(candidate=a,baseline=b,delta=float(np.mean([np.mean(v) for v in strata])),
            interval=bootstrap(strata),matched_pairs=sum(map(len,strata)),by_opponent=per_op)
    for b in [2,5,10,20,30]:contrast(f'time_{b}_vs_0.5',arm_for(b),arm_for(.5))
    for b in [5,30]:
        for d in [2,3,4]:contrast(f'leaf{d}_vs_1_at_{b}s',arm_for(b,d),arm_for(b))
        for d in [1,3]:
            for n in [16,64,128]:contrast(f'roots{n}_vs_32_at_{b}s_depth{d}',arm_for(b,d,n),arm_for(b,d))
    for b in [.5,30]:contrast(f'fixed_guard_vs_upstream_{b}',arm_for(b),arm_for(b,guard='upstream'))
    contrast('5s_depth1_roots64_vs_30s_depth1_roots32',arm_for(5,1,64),arm_for(30))
    contrast('10s_vs_2s',arm_for(10),arm_for(2))
    contrast('5s_roots64_vs_2s_roots32',arm_for(5,1,64),arm_for(2))
    contrast('5s_roots64_vs_5s_roots128',arm_for(5,1,64),arm_for(5,1,128))
    def subset(name,predicate):
        subset=[r for r in rows if predicate(catalog[r['candidate']],catalog[r['opponent']])]
        return dict(name=name,games=len(subset),game_hours=sum(r['seconds'] for r in subset)/3600,
                    game_minutes=describe([r['seconds']/60 for r in subset]))
    scenarios=[subset('all',lambda a,b:True),subset('any_30s',lambda a,b:a['budget']==30 or b['budget']==30),
        subset('neither_30s',lambda a,b:a['budget']<30 and b['budget']<30),
        subset('both_at_most_10s',lambda a,b:max(a['budget'],b['budget'])<=10),
        subset('both_at_most_5s',lambda a,b:max(a['budget'],b['budget'])<=5)]
    scheduler=[]
    events=[json.loads(s) for s in (root/'scheduler-events.jsonl').read_text().splitlines()]
    runner_hashes={digest(p) for p in root.glob('runners/*/runner.py')}
    assert all(e['runner_sha256'] in runner_hashes for e in events)
    indexed={p.name:r for p,r in [(root/'stages/search-screen'/r['path'],r) for r in rows]}
    for job in sorted({e['job'] for e in events}):
        group=[e for e in events if e['job']==job]
        start=next(e for e in group if e['event']=='allocation_start');end=next(e for e in group if e['event']=='allocation_end')
        stamp=lambda e:datetime.fromisoformat(e['at_utc']).timestamp()
        duration=stamp(end)-stamp(start)
        starts={e['file']:stamp(e) for e in group if e['event']=='start_game'}
        saved=[e for e in group if e['event']=='saved_game'];interrupted=[e for e in group if e['event']=='interrupted_game']
        for e in saved:assert indexed[e['file']]['sha256']==e['sha256']
        successful=sum(indexed[e['file']]['seconds'] for e in saved)
        lost=sum(stamp(e)-starts[e['file']] for e in interrupted)
        scheduler.append(dict(job=job,seconds=duration,games=len(saved),interrupted=len(interrupted),
            saved_game_hours=successful/3600,interrupted_game_hours=lost/3600,
            accounted_slot_utilization=(successful+lost)/(duration*start['workers']),
            useful_slot_utilization=successful/(duration*start['workers']),
            games_per_allocation_hour=len(saved)/(duration/3600)))
    report=dict(status=json.loads((root/'status.json').read_text()),manifest_sha256=mh,games=len(rows),
        integrity=dict(game_hashes=len(rows),source_files=len(manifest['code']),native_source_files=len(manifest['native']['misty']),
                       assets_and_applied_configs_verified=True,runner_events_verified=True),
        complete_color_pairs=sum(len(v) for v in complete.values()),unpaired_games=len(rows)-2*sum(len(v) for v in complete.values()),
        terminations=dict(Counter(r['reason'] for r in rows)),failures=sum(bool(r['failed_side']) for r in rows),
        native_pick_hours_by_allowance={str(k):v/3600 for k,v in sorted(cost.items())},
        native_pick_fraction=sum(cost.values())/sum(r['seconds'] for r in rows),observation_hours=observations/3600,
        memory_peak_gib=describe(memory),fallback=dict(fallback),scenarios=scenarios,arms=arms,contrasts=contrasts,
        scheduler=scheduler,scheduler_event_counts=dict(Counter(e['event'] for e in events)),
        statistical_note='Exploratory development data: color-pair bootstrap within opponents; paired contrasts use common seeds. No multiple-comparison correction; no independent winner confirmation.')
    save(out/'audit.json',report);save(out/'games.json',rows)
    tables(out,report,catalog,opponents);plot(out,report,catalog,opponents)
    print(json.dumps({k:v for k,v in report.items() if k not in ['arms','contrasts']},indent=2))
    print('CONTRASTS')
    for label,c in contrasts.items():print(label,round(100*c['delta'],2),[round(100*v,2) for v in c['interval']])


def tables(out,report,catalog,opponents):
    import csv
    with (out/'configurations.csv').open('w') as f:
        writer=csv.writer(f);writer.writerow(['id','seconds','depth','roots','guard','games','paired_games','paired_score','ci_low','ci_high',
                                            *[f'score_vs_{catalog[o]["budget"]}s' for o in opponents],'mean_game_minutes'])
        for k,a in sorted(report['arms'].items(),key=lambda kv:(kv[1]['config']['budget'],kv[1]['config']['depth'],kv[1]['config']['samples'])):
            c=a['config'];writer.writerow([k,c['budget'],c['depth'],c['samples'],c['guard_policy'],a['games'],a['paired_games'],a['paired_score'],
                                          *a['interval'],*[a['by_opponent'][o]['paired_score'] for o in opponents],a['game_minutes']['mean']])


def plot(out,r,catalog,opponents):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(15,4.8),constrained_layout=True)
    bars=[r['scenarios'][i] for i in [1,2]]
    axes[0].bar(['At least one\n30s engine','Neither engine\nat 30s'],[v['game_hours'] for v in bars],color=['#bb5146','#297b9c'])
    axes[0].set(ylabel='Summed complete-game wall-hours',title='30-second matchups dominate total cost')
    for i,b in enumerate(bars):axes[0].text(i,b['game_hours']+4,f'{b["games"]} games',ha='center')
    for j,op in enumerate(opponents):
        cells=sorted([(c['budget'],r['arms'][k]['by_opponent'][op]) for k,c in catalog.items()
                      if c['depth']==1 and c['samples']==32 and c['guard_policy']=='king-safe-prune-v1'])
        axes[1].plot([c[0] for c in cells],[100*c[1]['paired_score'] for c in cells],'-o',label=f'vs {catalog[op]["budget"]:g}s reference')
    axes[1].axhline(50,color='gray',ls='--');axes[1].set(xlabel='Solver allowance (s)',ylabel='Score on complete color pairs (%)',
        title='Noisy time effect: 16–18 games/reference',ylim=(0,100));axes[1].legend(fontsize=8)
    for b,color in [(5,'#297b9c'),(30,'#bb5146')]:
        cells=sorted([(c['depth'],r['arms'][k]) for k,c in catalog.items() if c['budget']==b and c['samples']==32 and c['guard_policy']=='king-safe-prune-v1'])
        for d,a in cells:
            offset=-.035 if b==5 else .035
            axes[2].errorbar(d+offset,100*a['paired_score'],yerr=[[100*(a['paired_score']-a['interval'][0])],[100*(a['interval'][1]-a['paired_score'])]],fmt='o',color=color,capsize=3,label=f'{b}s' if d==1 else None)
    axes[2].set(xticks=[1,2,3,4],xlabel='Stockfish leaf depth',ylabel='Equal-opponent score (%)',title='Deeper leaves do not earn further broad sweeps',ylim=(0,100));axes[2].legend()
    for ax in axes:ax.grid(alpha=.2)
    fig.savefig(out/'strength-cost.png',dpi=160);plt.close(fig)


if __name__=='__main__':main()
