"""Audit a partial native tuning run, with measured timing and coverage plots."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import re

import numpy as np

from experiments.common import digest, save


def describe(a):
    a=np.asarray(a,dtype=float)
    return dict(n=len(a),mean=float(a.mean()),median=float(np.median(a)),p95=float(np.quantile(a,.95)),maximum=float(a.max())) if len(a) else None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',nargs='?',type=Path,default=Path('out/cluster/misty-tuning-20261127'))
    args=parser.parse_args();root=args.run.resolve();out=root/'analysis';out.mkdir(exist_ok=True)
    manifest=json.loads((root/'manifest.json').read_text());mh=digest(root/'manifest.json')
    catalog=json.loads((root/'catalog.json').read_text())
    source_checks={p:digest(root/'source-snapshot'/p)==h for p,h in manifest['code'].items()}
    assert all(source_checks.values()),source_checks
    native_checks={p:digest(root/'source-snapshot/misty-src/fow_chess'/p)==h for p,h in manifest['native']['misty'].items()}
    assert all(native_checks.values())
    for name,expected in [('best320.pt',manifest['initial_sha256']),('stockfish',manifest['native']['stockfish']),
                          ('nn-3475407dc199.nnue',manifest['native']['nnue'])]:assert digest(root/'assets'/name)==expected
    starts=[(j,datetime.fromisoformat(t).timestamp()) for j,t in re.findall(r'Allocation (\d+) starting at (\S+)',(root/'run.log').read_text())]
    rows=[];timing=defaultdict(float);moves=defaultdict(list);belief=Counter();pairs=defaultdict(list);rss=[]
    for path in sorted(root.glob('stages/*/*.json.gz')):
        assert digest(path)==path.with_suffix('.gz.sha256').read_text().strip()
        g=json.load(gzip.open(path,'rt'));ident=g['identity'];s=g['summary'];replay=g['replay']
        assert ident['manifest_sha256']==mh
        plan=json.loads((path.parent/'plan.json').read_text())
        assert ident['candidate'] in plan['candidates'] and ident['opponent'] in plan['opponents']
        assert ident['seed']==manifest['seed']+plan['index']*10000000+plan['opponents'].index(ident['opponent'])*1000000+ident['pair']
        assert ident['clock']==plan['clock']==[replay['timeControl']['baseSeconds'],replay['timeControl']['incrementSeconds']]
        score=.5 if replay['result']=='1/2-1/2' else float(replay['result']==('1-0' if ident['side']=='white' else '0-1'))
        assert score==s['score']
        pairs[(ident['candidate'],ident['opponent'],ident['seed'])].append(score)
        allocation=next((j for j,t in reversed(starts) if t<=path.stat().st_mtime),None)
        row=dict(s,allocation=allocation,completed_utc=datetime.fromtimestamp(path.stat().st_mtime,timezone.utc).isoformat(),
                 path=str(path.relative_to(root)),sha256=digest(path))
        for who in ['candidate','opponent']:
            config=catalog[ident[who]];events=g['telemetry'][who]
            header=[e for e in events if e['kind']=='tuning_config'];assert len(header)==1
            assert header[0]['config']==config and header[0]['leaf_depth_actual']==config['depth'] and header[0]['samples_actual']==config['samples']
            assert header[0]['clock_enabled_actual']==(config['clock']=='native')
            assert next(e for e in events if e['kind']=='guard_policy')['policy']==config['guard_policy']
            picks=[e for e in events if e['kind']=='pick_move']
            obs=[e for e in events if e['kind'].startswith('observe')]
            timing['pick_seconds']+=sum(e['wall_ms']/1000 for e in picks)
            timing['observe_seconds']+=sum(e['wall_ms']/1000 for e in obs)
            belief['cap_downsamples']+=sum(bool(e.get('downsampled')) for e in obs)
            belief['fallback_moves']+=sum(e['kind']=='fallback_move' for e in events)
            memory=[e['rss_peak_bytes']/1024**3 for e in events if 'rss_peak_bytes' in e]
            if memory:rss.append(max(memory))
            assert all(e.get('sf_fb',0)==0 for e in events)
            moves[who].extend(e['wall_ms']/1000 for e in picks)
            row[who+'_pick_seconds']=sum(e['wall_ms']/1000 for e in picks)
            row[who+'_iterations']=sum(e.get('iters',0) for e in picks)
        rows.append(row)
    allocations=[]
    for job,start in starts:
        subset=[r for r in rows if r['allocation']==job]
        ends=[(root/r['path']).stat().st_mtime for r in subset]
        end=max(ends) if ends else start
        wall=end-start;work=sum(r['seconds'] for r in subset)
        first_start=min([(root/r['path']).stat().st_mtime-r['seconds'] for r in subset],default=start)
        allocations.append(dict(job=job,games=len(subset),wall_seconds_approx=wall,
            game_seconds=work,eight_lane_utilization=work/(wall*8) if wall else None,
            launch_window_seconds_approx=max(((root/r['path']).stat().st_mtime-r['seconds']-start for r in subset),default=0),
            start_epoch=start,end_epoch_approx=end,first_game_start_epoch_approx=first_start))
    configs={}
    for k,c in catalog.items():
        games=[r for r in rows if r['candidate']==k]
        completed=[v for (candidate,opponent,seed),v in pairs.items() if candidate==k and len(v)==2]
        configs[k]=dict(config=c,games=len(games),score=sum(r['score'] for r in games)/len(games) if games else None,
            wld=[sum(r['score']==v for r in games) for v in [1,0,.5]],complete_pairs=len(completed),
            complete_pair_score=float(np.mean([sum(v)/2 for v in completed])) if completed else None,
            by_opponent={o:dict(games=sum(r['opponent']==o for r in games),
                score=float(np.mean([r['score'] for r in games if r['opponent']==o])) if any(r['opponent']==o for r in games) else None)
                for o in plan['opponents']},game_minutes=describe([r['seconds']/60 for r in games]))
    work=sum(r['seconds'] for r in rows);wall=sum(a['wall_seconds_approx'] for a in allocations)
    elapsed=allocations[-1]['end_epoch_approx']-allocations[0]['start_epoch']
    report=dict(status=json.loads((root/'status.json').read_text()),manifest_sha256=mh,
        integrity=dict(game_hashes=len(rows),source_files=len(source_checks),native_source_files=len(native_checks),
                       assets_verified=True,applied_configs_verified=True,
                       note='Installed Linux Rust hash is recorded; binary not included in download.'),
        games=len(rows),remaining_screen=3712-len(rows),complete_color_pairs=sum(len(v)==2 for v in pairs.values()),
        unpaired_games=sum(len(v)==1 for v in pairs.values()),game_minutes=describe([r['seconds']/60 for r in rows]),
        total_game_hours=work/3600,allocated_hours_approx=wall/3600,elapsed_hours_approx=elapsed/3600,
        queue_gap_hours_approx=(elapsed-wall)/3600,eight_lane_utilization=work/(8*wall),
        timing=dict(timing),pick_fraction=timing['pick_seconds']/work,
        move_seconds={k:describe(v) for k,v in moves.items()},belief=dict(belief),native_process_peak_rss_gib=describe(rss),
        terminations=dict(Counter(r['reason'] for r in rows)),failures=sum(bool(r['failed_side']) for r in rows),
        allocations=allocations,configs=configs,
        timing_note='Allocation end inferred from last game file mtime; small shutdown gaps omitted. Game starts inferred as mtime minus recorded duration. Queue gaps are unallocated intervals, not a causal resource-request diagnosis.')
    save(out/'audit.json',report);save(out/'games.json',rows)
    plot(out,report)
    print(json.dumps({k:v for k,v in report.items() if k not in ['configs','allocations']},indent=2))


def plot(out,r):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,3,figsize=(15,4.5),constrained_layout=True)
    a=r['allocations'];x=np.arange(len(a))
    ax[0].bar(x,[v['wall_seconds_approx']/3600 for v in a],label='Allocated, through last saved game')
    ax[0].axhline(1,color='black',ls='--',label='Old new-game launch window')
    ax[0].set(xticks=x,xticklabels=[v['job'] for v in a],ylabel='Hours',title='Short allocations repeatedly return to queue');ax[0].tick_params(axis='x',rotation=75);ax[0].legend(fontsize=7)
    ax[1].bar(['Native pick\n(search + guards)','Belief updates','Other / startup'],
        [r['timing']['pick_seconds']/3600,r['timing']['observe_seconds']/3600,
         max(0,r['total_game_hours']-(r['timing']['pick_seconds']+r['timing']['observe_seconds'])/3600)])
    ax[1].set(ylabel='Summed game hours across workers',title='Actual game cost is native computation')
    configs=sorted(r['configs'].items(),key=lambda kv:(kv[1]['config']['budget'],kv[1]['config']['depth'],kv[1]['config']['samples'],kv[0]))
    ax[2].barh(np.arange(len(configs)),[v['games'] for k,v in configs]);ax[2].set_yticks(np.arange(len(configs)),[f'{v["config"]["budget"]:g}s / d{v["config"]["depth"]} / {v["config"]["samples"]} roots'+(' / old guard' if v['config']['guard_policy']=='upstream' else '') for k,v in configs],fontsize=7)
    ax[2].set(xlabel='Saved games (128 planned per config)',title='Coverage is still too thin for ranking')
    for a in ax:a.grid(alpha=.15)
    fig.savefig(out/'throughput.png',dpi=160);plt.close(fig)


if __name__=='__main__':main()
