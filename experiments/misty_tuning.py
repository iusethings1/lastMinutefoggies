"""Resumable staged native-Misty tuning; no neural training or automatic deployment."""
import argparse
from concurrent.futures import ProcessPoolExecutor, FIRST_COMPLETED, wait
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from bots.misty.tuning import validate
from experiments.common import ROOT, digest, save
from rl.game import Command, play_game
from rl.misty_train import INITIAL, INITIAL_SHA, STOCKFISH, NET, native_identity, prepare_assets
from rl.storage import training_lock

OUTPUT=ROOT/'out/experiments/misty-tuning-20261127'
STRENGTH=(3600.,60.)
PRACTICAL=(180.,2.)
BASE=dict(budget=.5,depth=1,samples=32,belief_cap=500000,profile={},selector='native',clock='fixed',guard_policy='king-safe-prune-v1')
HARD=dict(BASE,budget=30.)


def read(path):return json.loads(Path(path).read_text())


def key(config):
    validate(config)
    return hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()[:16]


def variant(base,**kwargs):
    return dict(base,**kwargs)


def search_configs():
    values=[variant(BASE,budget=float(b)) for b in [.5,2,5,10,20,30]]
    values += [variant(BASE,budget=float(b),depth=d) for b in [5,15,30] for d in [2,3,4]]
    values += [variant(BASE,budget=float(b),depth=d,samples=s)
               for b in [5,30] for d in [1,3] for s in [16,64,128]]
    values += [variant(BASE,budget=b,guard_policy='upstream') for b in [.5,30.]]
    return list({key(c):c for c in values}.values())


def summarize(rows):
    if not rows:return None
    pairs=defaultdict(list)
    for r in rows:pairs[(r['opponent'],r['seed'])].append(r['score'])
    if any(len(v)!=2 for v in pairs.values()):raise ValueError('Incomplete color pair in summary')
    # Stratify bootstrap by opponent so panel weights remain fixed.
    strata=defaultdict(list)
    for (opponent,seed),v in pairs.items():strata[opponent].append(sum(v)/2)
    rng=np.random.default_rng(271127)
    samples=np.zeros(4000)
    total=len(pairs)
    for means in strata.values():
        means=np.array(means)
        # Chunk to avoid allocating a 4000 x 2000 matrix repeatedly.
        for start in range(0,4000,200):
            samples[start:start+200] += means[rng.integers(len(means),size=(200,len(means)))].mean(1)*len(means)/total
    return dict(games=len(rows),score=sum(r['score'] for r in rows)/len(rows),
                interval=np.quantile(samples,[.025,.975]).tolist(),
                wld=[sum(r['score']==s for r in rows) for s in [1.,0.,.5]],
                by_opponent={op:dict(games=len(v)*2,score=float(np.mean(v))) for op,v in strata.items()},
                reasons=dict(Counter(r['reason'] for r in rows)),
                forfeits=sum(r['reason']=='Time forfeit' for r in rows),
                candidate_forfeits=sum(r['reason']=='Time forfeit' and r['failed_side']==r['side'] for r in rows),
                mean_plies=float(np.mean([r['plies'] for r in rows])),
                mean_game_seconds=float(np.mean([r['seconds'] for r in rows])))


def rank(stage_reports, configs=None):
    groups=defaultdict(list)
    for report in stage_reports:
        for row in report['rows']:groups[row['candidate']].append(row)
    return sorted(groups,key=lambda k:(-sum(r['score'] for r in groups[k])/len(groups[k]),k))


def report_for(output,name):return read(output/'stages'/name/'complete.json')


def stage_plan(index,reports,catalog):
    """Adaptive choices depend only on completed development stages, never final tests."""
    original,hard=key(BASE),key(HARD)
    panel=[original,hard]
    def register(c):catalog[key(c)]=c;return key(c)
    def stage(name,candidates,pairs=32,opponents=None,clock=STRENGTH):
        return dict(index=index,name=name,candidates=list(dict.fromkeys(candidates)),
                    opponents=panel if opponents is None else opponents,pairs=pairs,clock=list(clock))
    if index==0:
        return stage('search-screen',[register(c) for c in search_configs()])
    if index==1:
        ordered=[k for k in rank([reports[0]]) if catalog[k]['guard_policy']=='king-safe-prune-v1']
        chosen=ordered[:2]
        for field in ['depth','samples']:
            candidate=next((k for k in ordered if k not in chosen and
                            all(catalog[k][field]!=catalog[a][field] for a in chosen)),None)
            if candidate:chosen.append(candidate)
        chosen += [k for k in ordered if k not in chosen][:4-len(chosen)]
        return stage('search-refine',chosen,pairs=96)
    refined=rank([reports[0],reports[1]])
    finalists=set(reports[1]['plan']['candidates'])
    leaders=[k for k in refined if k in finalists]
    winner=catalog[leaders[0]]
    anchors=list({key(BASE):BASE,key(winner):winner}.values())
    if index==2:
        changes=[{'hv_prune_tau':6.},{'hv_prune_tau':24.},
                 {'hv_prune_king_floor':.01},{'hv_prune_king_floor':.04},
                 {'hv_prune_net_floor':150.},{'hv_prune_net_floor':600.},
                 {'hv_prune_adaptive':False},{'material_commit_guard':False}]
        configs=[variant(a,profile=p) for a in anchors for p in [{}]+changes]
        configs += [variant(a,profile={},guard_policy=g) for a in anchors for g in ['upstream','king-safe-prune-v1']]
        return stage('guards',[register(c) for c in configs])
    if index==3:
        return stage('selectors',[register(variant(a,selector=s)) for a in anchors
                                  for s in ['native','raw_probability','native_value','narrow_mix']])
    if index==4:
        return stage('belief-cap',[register(variant(a,belief_cap=n)) for a in anchors for n in [125000,500000,2000000]])
    if index==5:
        configs=[variant(winner,clock='fixed',budget=b) for b in sorted(set([2.,5.,winner['budget']]))]
        configs += [variant(winner,clock='native',budget=30.,time_cap=cap,time_horizon=h)
                    for cap in [10.,30.] for h in [40.,80.]]
        return stage('clock-allocation',[register(c) for c in configs],pairs=64,opponents=[original],clock=PRACTICAL)
    def best_delta(report,field):
        values=defaultdict(list)
        for row in report['rows']:
            config=catalog[row['candidate']]
            if field=='guard_recipe' and config['guard_policy']!='king-safe-prune-v1':
                continue  # Historical broken-guard ablations cannot undo the correction.
            value=dict(profile=config['profile'],guard_policy=config['guard_policy']) if field=='guard_recipe' else config[field]
            v=json.dumps(value,sort_keys=True)
            values[v].append(row['score'])
        return json.loads(min(values,key=lambda k:(-np.mean(values[k]),k)))
    guard=best_delta(reports[2],'guard_recipe')
    selector=best_delta(reports[3],'selector')
    cap=best_delta(reports[4],'belief_cap')
    if index==6:
        # Search x guard x selector x retained-belief-cap interactions.
        configs=[variant(catalog[k],**g,selector=s,belief_cap=n) for k in leaders[:2]
                 for g in [dict(profile={},guard_policy=catalog[k]['guard_policy']),guard]
                 for s in ['native',selector] for n in [500000,cap]]
        return stage('joint-screen',[register(c) for c in configs])
    if index==7:
        return stage('joint-refine',rank([reports[6]])[:2],pairs=128)
    eligible=set(reports[7]['plan']['candidates'])
    selected=next(k for k in rank([reports[6],reports[7]]) if k in eligible)
    if index==8:
        return stage('confirmation-primary',[selected],pairs=2000,opponents=[hard])
    if index==9:
        other=next((k for k in leaders if k not in [selected,original,hard]),None)
        if other is None:other=register(variant(BASE,budget=30.,depth=3,samples=64))
        return stage('confirmation-panel',[selected],pairs=300,opponents=[original,other])
    if index==10:
        clock_best=catalog[rank([reports[5]])[0]]
        clock_fields={k:clock_best[k] for k in ['clock','budget','time_cap','time_horizon'] if k in clock_best}
        practical=register(variant(catalog[selected],**clock_fields))
        return stage('confirmation-practical',[practical],pairs=300,opponents=[original],clock=PRACTICAL)
    return None


def telemetry(path):
    if not path.exists():return []
    rows=[]
    lines=path.read_text().splitlines()
    for i,line in enumerate(lines):
        try:rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i!=len(lines)-1:raise
    return rows


def load_game(path,identity):
    checksum=path.with_suffix(path.suffix+'.sha256')
    if checksum.exists() and checksum.read_text().strip()!=digest(path):
        raise ValueError(f'Cached game checksum mismatch: {path}')
    with gzip.open(path,'rt') as f:game=json.load(f)
    if game['identity']!=identity:raise ValueError(f'Cached game identity mismatch: {path}')
    validate_game(game,path)
    # A crash between atomic game commit and sidecar creation is recoverable.
    if not checksum.exists():checksum.write_text(digest(path)+'\n')
    return game


def validate_game(game,path):
    replay=game['replay']
    if replay['result'] not in ['1-0','0-1','1/2-1/2'] or (replay.get('failedSide') and replay['reason']!='Time forfeit'):
        raise RuntimeError(f'Protocol failure saved in {path}')
    if any(e.get('sf_fb',0)>0 for entries in game['telemetry'].values() for e in entries):
        raise RuntimeError(f'Stockfish material fallback detected in {path}')
    expected=.5 if replay['result']=='1/2-1/2' else float(replay['result']==('1-0' if game['identity']['side']=='white' else '0-1'))
    if expected!=game['summary']['score']:raise ValueError('Cached score does not match replay')


def play(task):
    args,plan,candidate,opponent,pair,side,manifest_hash=task
    stage=args.output/'stages'/plan['name'];stage.mkdir(parents=True,exist_ok=True)
    seed=args.seed+plan['index']*10000000+plan['opponents'].index(opponent)*1000000+pair
    name=f'{candidate}-{opponent}-{pair:04d}-{side}'
    path=stage/(name+'.json.gz')
    ident=dict(manifest_sha256=manifest_hash,stage=plan['name'],candidate=candidate,opponent=opponent,
               pair=pair,seed=seed,side=side,clock=plan['clock'],max_plies=args.max_plies)
    if path.exists():return load_game(path,ident)['summary'],digest(path),path.name
    traces=[stage/(name+f'.{who}.pending.jsonl') for who in ['candidate','opponent']]
    for p in traces:p.unlink(missing_ok=True)
    def command(arm,bot_seed,trace):
        return Command(('env','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','RAYON_NUM_THREADS=1',
            f'FOW_STOCKFISH={args.stockfish}',sys.executable,str(ROOT/'bots/misty/arena.py'),
            '--profile','v1.6','--budget','0.5','--belief-cap','500000','--seed',str(bot_seed),
            '--fallback-checkpoint',str(args.initial),'--tuning-config',str(args.output/'configs'/(arm+'.json')),
            '--telemetry',str(trace)))
    ours=command(candidate,2*seed,traces[0]);other=command(opponent,2*seed+1,traces[1])
    white,black=(ours,other) if side=='white' else (other,ours)
    started=time.monotonic()
    replay=play_game(white,black,base=plan['clock'][0],increment=plan['clock'][1],max_plies=args.max_plies,
                     white_name=candidate if side=='white' else opponent,
                     black_name=opponent if side=='white' else candidate)
    score=.5 if replay['result']=='1/2-1/2' else float(replay['result']==('1-0' if side=='white' else '0-1'))
    row=dict(candidate=candidate,opponent=opponent,pair=pair,seed=seed,side=side,score=score,
             reason=replay['reason'],failed_side=replay.get('failedSide'),plies=len(replay['frames'])-1,
             seconds=time.monotonic()-started)
    trace_data={who:telemetry(p) for who,p in zip(['candidate','opponent'],traces)}
    for who,entries in trace_data.items():
        headers=[e for e in entries if e['kind']=='tuning_config']
        expected=read(args.output/'configs'/((candidate if who=='candidate' else opponent)+'.json'))
        if len(headers)!=1 or headers[0]['config']!=expected:
            save(stage/(name+'.failure.json'),dict(replay=replay,telemetry=trace_data))
            raise RuntimeError('Missing or incorrect resolved native config; inspect failure artifact')
    data=dict(identity=ident,summary=row,replay=replay,telemetry=trace_data)
    temporary=path.with_suffix('.tmp')
    with gzip.open(temporary,'wt') as f:json.dump(data,f,separators=(',',':'))
    temporary.replace(path);path.with_suffix(path.suffix+'.sha256').write_text(digest(path)+'\n')
    for p in traces:p.unlink(missing_ok=True)
    validate_game(data,path)
    return row,digest(path),path.name


def identity(args):
    files=[ROOT/'referee.py',ROOT/'experiments/common.py',Path(__file__).resolve()]
    for folder in ['rl','bots/misty','starters/shared','training']:
        files.extend((ROOT/folder).glob('*.py'))
    return dict(schema=1,seed=args.seed,max_plies=args.max_plies,smoke=args.smoke,
                strength_clock=list(STRENGTH),practical_clock=list(PRACTICAL),
                initial_sha256=INITIAL_SHA,native=native_identity(args.stockfish),
                python=sys.version.split()[0],torch=str(torch.__version__),
                code={str(p.relative_to(ROOT)):digest(p) for p in sorted(set(files))})


def verify_complete(args,plan,path,manifest_hash):
    report=read(path)
    if report['plan']!=plan or report['manifest_sha256']!=manifest_hash:raise ValueError('Stage provenance changed')
    for name,checksum in report['records'].items():
        if digest(path.parent/name)!=checksum:raise ValueError('Completed game changed')
    return report


def collect(args,plan,manifest_hash,deadline):
    directory=args.output/'stages'/plan['name'];directory.mkdir(parents=True,exist_ok=True)
    saved_plan=directory/'plan.json'
    if saved_plan.exists() and read(saved_plan)!=plan:raise ValueError('Stage plan changed')
    if not saved_plan.exists():save(saved_plan,plan)
    complete=directory/'complete.json'
    if complete.exists():return verify_complete(args,plan,complete,manifest_hash)
    tasks=[(args,plan,c,o,p,s,manifest_hash) for c in plan['candidates'] for o in plan['opponents']
           for p in range(plan['pairs']) for s in ['white','black']]
    cached=[];pending=[];records={};rows=[]
    for task in tasks:
        _,_,c,o,p,s,_=task;path=directory/f'{c}-{o}-{p:04d}-{s}.json.gz'
        (cached if path.exists() else pending).append(task)
    for task in cached:
        row,checksum,name=play(task);rows.append(row);records[name]=checksum
    def progress():
        save(args.output/'status.json',dict(complete=False,stage=plan['name'],stage_index=plan['index'],
             saved_games=len(rows),stage_games=len(tasks),remaining=len(tasks)-len(rows)))
    progress();print(f'{plan["name"]}: {len(rows)}/{len(tasks)} cached games',flush=True)
    if pending:
        # Round-robin candidate dispatch avoids a long run appearing to cover only early cells.
        pending.sort(key=lambda t:(t[4],t[5],t[2],t[3]))
        with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
            active={};cursor=0
            while cursor<len(pending) or active:
                while cursor<len(pending) and len(active)<args.workers and time.monotonic()<deadline-args.game_margin:
                    future=pool.submit(play,pending[cursor]);active[future]=pending[cursor];cursor+=1
                if not active:break
                done,_=wait(active,timeout=10,return_when=FIRST_COMPLETED)
                for future in done:
                    active.pop(future);row,checksum,name=future.result();rows.append(row);records[name]=checksum
                    progress();print(f'{plan["name"]}: {len(rows)}/{len(tasks)} saved',flush=True)
    if len(rows)!=len(tasks):
        status=read(args.output/'status.json');status['paused_for_allocation']=True;save(args.output/'status.json',status)
        return None
    if identity(args)!=read(args.output/'manifest.json'):
        raise ValueError('Source, native assets or runtime changed during this stage')
    summaries={c:summarize([r for r in rows if r['candidate']==c]) for c in plan['candidates']}
    report=dict(plan=plan,manifest_sha256=manifest_hash,records=records,rows=rows,summaries=summaries)
    save(complete,report)
    save(directory/'scores.json',summaries)
    print('STAGE COMPLETE',plan['name'],json.dumps(summaries),flush=True)
    return report


def run(args):
    args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    if args.check_only:
        if digest(args.initial)!=INITIAL_SHA:raise ValueError('Initial checkpoint identity changed')
        native_identity(args.stockfish)
        from bots.misty.tuning import configure
        from fow_chess.engine_profile import PROFILES
        for c in search_configs():
            profile=configure(PROFILES['v1.6'],c)
            if profile.i_sample_size!=c['samples']:raise ValueError('Profile sample override failed')
        print('Preflight passed: native identities and 29 selected configurations, up to 30s/depth4, pinned guard policies')
        return
    deadline=time.monotonic()+args.seconds
    with training_lock(args.output):
        prepare_assets(args)
        manifest=args.output/'manifest.json';expected=identity(args)
        if manifest.exists() and read(manifest)!=expected:raise ValueError('Campaign identity changed; use its frozen source or a new output')
        if not manifest.exists():save(manifest,expected)
        manifest_hash=digest(manifest)
        catalog={key(BASE):BASE,key(HARD):HARD};reports=[]
        (args.output/'configs').mkdir(exist_ok=True)
        for index in range(11):
            plan=stage_plan(index,reports,catalog)
            if args.smoke:
                # Isolated bounded full-pipeline check; never comparable to production results.
                plan['pairs']=1;plan['candidates']=plan['candidates'][:1];plan['opponents']=plan['opponents'][:1]
                plan['clock']=[180.,2.]
                for k,c in list(catalog.items()):catalog[k]=dict(c,budget=.01,depth=1,samples=4)
            for k,c in catalog.items():
                p=args.output/'configs'/(k+'.json')
                if p.exists() and read(p)!=c:raise ValueError('Arm config changed')
                if not p.exists():save(p,c)
            save(args.output/'catalog.json',catalog)
            report=collect(args,plan,manifest_hash,deadline)
            if report is None:return
            reports.append(report)
            save(args.output/'progress.json',dict(completed_stages=[dict(name=r['plan']['name'],summaries=r['summaries']) for r in reports],
                 completed_games=sum(len(r['rows']) for r in reports),stage_count=11))
        primary=reports[8]['summaries'];selected=reports[8]['plan']['candidates'][0]
        final=dict(complete=True,selected=selected,configuration=catalog[selected],
                   primary=primary,panel=reports[9]['summaries'],practical=reports[10]['summaries'],
                   meets_primary_rule=primary[selected]['score']>=.52 and primary[selected]['interval'][0]>.5,
                   manifest_sha256=manifest_hash,smoke=args.smoke,
                   note='Primary opponent is frozen corrected-guard 30s native, generous clock. No automatic promotion.')
        save(args.output/'results.json',final);save(args.output/'status.json',dict(complete=True,stage='complete',selected=selected))
        print('CAMPAIGN COMPLETE',json.dumps(final),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--initial',type=Path,default=INITIAL)
    parser.add_argument('--stockfish',type=Path,default=STOCKFISH)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--seed',type=int,default=271127)
    parser.add_argument('--max-plies',type=int,default=1000)
    parser.add_argument('--seconds',type=float,default=39600)
    parser.add_argument('--game-margin',type=float,default=36000)
    parser.add_argument('--check-only',action='store_true')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--list-configs',action='store_true')
    args=parser.parse_args()
    if args.list_configs:
        print(json.dumps({key(c):c for c in search_configs()},indent=2))
        return
    if args.workers<1 or args.max_plies<1 or not math.isfinite(args.seconds) or not math.isfinite(args.game_margin) or not 0<=args.game_margin<args.seconds:
        parser.error('Require workers/max-plies positive and 0 <= game-margin < seconds, finite')
    if args.smoke and args.output==OUTPUT:parser.error('Smoke requires an isolated --output')
    run(args)


if __name__=='__main__':main()
