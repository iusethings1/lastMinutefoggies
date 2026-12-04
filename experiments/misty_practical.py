"""616-game practical Misty study: seven short-budget arms, three stages."""
import argparse
import math
from pathlib import Path
import signal
import sys
from types import SimpleNamespace

import torch

from experiments import misty_tuning as native
from experiments.common import ROOT, digest, save, load as read
from experiments.misty_tuning_runner import Controller, collect
from rl.game import bot_factory
from rl.misty_train import INITIAL, INITIAL_SHA, STOCKFISH, prepare_assets
from rl.storage import training_lock
import referee

OUTPUT=ROOT/'out/experiments/misty-practical-20261203'
CLOCK=[180.,2.]
SEED=3120327


def configurations(smoke=False):
    if smoke:
        candidates=[dict(native.BASE,budget=.01,samples=4)]
        references=[dict(native.BASE,budget=.02,samples=4)]
    else:
        candidates=[dict(native.BASE,budget=b,depth=1,samples=32) for b in [1.,1.5,2.,3.5,5.]]
        candidates += [dict(native.BASE,budget=b,depth=1,samples=64) for b in [2.,5.]]
        references=[dict(native.BASE,budget=.5,depth=1,samples=32),
                    dict(native.BASE,budget=5.,depth=1,samples=64)]
    for c in candidates+references:
        native.key(c)  # Validate the native schema too.
        if not (0<c['budget']<=5 and c['depth']==1 and c['guard_policy']=='king-safe-prune-v1'
                and c['selector']=='native' and c['clock']=='fixed' and c['profile']=={}
                and c['belief_cap']==500000 and c['samples'] in ([4] if smoke else [32,64])):
            raise ValueError('Practical study must retain corrected native defaults and <=5s/depth1')
    catalog={native.key(c):c for c in candidates+references}
    return catalog,[native.key(c) for c in candidates],[native.key(c) for c in references]


def ranking(reports,catalog,eligible):
    rows={k:[] for k in eligible}
    for report in reports:
        for row in report['rows']:
            if row['candidate'] in rows:rows[row['candidate']].append(row['score'])
    return sorted(eligible,key=lambda k:(-sum(rows[k])/len(rows[k]),catalog[k]['budget'],catalog[k]['samples'],k))


def design(smoke=False):
    return dict(screen_pairs_per_opponent=1 if smoke else 8,
                refine_pairs_per_opponent=1 if smoke else 24,
                confirmation_pairs=1 if smoke else 100,
                target_games=6 if smoke else 616,
                clock=CLOCK,selection='Equal reference score; ties: lower solver budget, fewer roots, ID',
                confirmation='Selected vs fixed 5s/64 reference; if identical, vs distinct runner-up')


def stage_plan(index,reports,catalog,candidates,references,smoke=False):
    d=design(smoke)
    def stage(name,arms,opponents,pairs):
        return dict(index=index,name=name,candidates=arms,opponents=opponents,pairs=pairs,clock=CLOCK)
    if index==0:return stage('screen',candidates,references,d['screen_pairs_per_opponent'])
    finalists=ranking([reports[0]],catalog,candidates)[:2]
    if index==1:return stage('refine',finalists,references,d['refine_pairs_per_opponent'])
    if index==2:
        ordered=ranking(reports[:2],catalog,finalists)
        selected=ordered[0];opponent=references[-1]
        if selected==opponent:
            opponent=next(k for k in ordered if k!=selected)
        return stage('confirm',[selected],[opponent],d['confirmation_pairs'])
    raise ValueError('Only screen, refine and confirm are scheduled')


def identity(args):
    # Reuse the native runtime closure, adding this design and loop implementation.
    inherited=native.identity(args)
    for k in ['schema','strength_clock','practical_clock']:inherited.pop(k)
    inherited['code']['experiments/misty_practical.py']=digest(Path(__file__))
    inherited['code']['experiments/misty_tuning_runner.py']=digest(ROOT/'experiments/misty_tuning_runner.py')
    catalog,candidates,references=configurations(args.smoke)
    return dict(schema=2,campaign='misty-practical-v1',**inherited,design=design(args.smoke),
                catalog=catalog,candidates=candidates,references=references)


def run(args):
    torch.set_num_threads(1)
    # On resume use campaign assets, not any rebuilt source binary/checkpoint.
    for field,name in [('initial','best320.pt'),('stockfish','stockfish')]:
        path=args.output/'assets'/name
        if path.exists():setattr(args,field,path)
    if args.check_only:
        if digest(args.initial)!=INITIAL_SHA:raise ValueError('Frozen best320 fallback identity changed')
        expected=identity(args)
        manifest=args.output/'manifest.json'
        if manifest.exists() and read(manifest)!=expected:raise ValueError('Campaign identity changed')
        _,candidates,_=configurations(args.smoke)
        print(f'Preflight passed: corrected guard, depth1, {len(candidates)} short-budget arms, '
              f'180+2, {design(args.smoke)["target_games"]} games; no new >=10s games')
        return
    args.output.mkdir(parents=True,exist_ok=True)
    with training_lock(args.output):
        prepare_assets(args)
        expected=identity(args);manifest=args.output/'manifest.json'
        if manifest.exists() and read(manifest)!=expected:raise ValueError('Source/config/runtime changed; resume frozen source or use a new output')
        if not manifest.exists():save(manifest,expected)
        mh=digest(manifest);catalog,candidates,references=configurations(args.smoke)
        directory=args.output/'configs';directory.mkdir(exist_ok=True)
        for k,c in catalog.items():
            path=directory/(k+'.json')
            if path.exists() and read(path)!=c:raise ValueError('Native arm changed')
            if not path.exists():save(path,c)
        save(args.output/'catalog.json',catalog)
        controller=Controller(args.seconds,0,args.output)
        original_game=native.play_game
        native.play_game=controller.game_wrapper(referee,bot_factory)
        original_handlers={s:signal.getsignal(s) for s in [signal.SIGTERM,signal.SIGINT]}
        def stop(signum,frame):controller.manual=True;controller.stop(reason='manual_signal')
        for s in original_handlers:signal.signal(s,stop)
        controller.event('allocation_start',workers=args.workers,seconds=args.seconds,drain_seconds=0,
                         manifest_sha256=mh,campaign='misty-practical-v1')
        reports=[];target=design(args.smoke)['target_games'];controller.start()
        try:
            for index in range(3):
                plan=stage_plan(index,reports,catalog,candidates,references,args.smoke)
                prior=sum(len(r['rows']) for r in reports)
                def progress_save(path,value):
                    if path.name=='status.json':
                        completed=prior+value.get('saved_games',0)
                        value=dict(value,completed_games=completed,target_games=target,remaining_games=target-completed)
                    save(path,value)
                campaign=SimpleNamespace(read=read,save=progress_save,play=native.play,identity=identity,
                    verify_complete=native.verify_complete,summarize=native.summarize)
                report=collect(campaign,controller,args,plan,mh,controller.deadline)
                if report is None:return
                reports.append(report)
                save(args.output/'progress.json',dict(completed_stages=[r['plan']['name'] for r in reports],
                    completed_games=sum(len(r['rows']) for r in reports),target_games=target,
                    summaries={r['plan']['name']:r['summaries'] for r in reports}))
            plan=reports[-1]['plan'];selected=plan['candidates'][0];opponent=plan['opponents'][0]
            confirmation=reports[-1]['summaries'][selected]
            assert sum(len(r['rows']) for r in reports)==target
            result=dict(complete=True,selected=selected,configuration=catalog[selected],
                confirmation_opponent=opponent,opponent_configuration=catalog[opponent],
                selected_is_reference=selected==references[-1],confirmation=confirmation,
                development={r['plan']['name']:r['summaries'] for r in reports[:2]},
                meets_confirmation_rule=confirmation['score']>=.52 and confirmation['interval'][0]>.5,
                manifest_sha256=mh,games=target,smoke=args.smoke,
                note='Fresh practical-clock confirmation; no automatic engine promotion or extra games.')
            save(args.output/'results.json',result)
            save(args.output/'status.json',dict(complete=True,stage='complete',completed_games=target,
                 target_games=target,remaining_games=0,selected=selected))
            print('PRACTICAL CAMPAIGN COMPLETE',result,flush=True)
        except BaseException:
            controller.stop(reason='error')
            raise
        finally:
            controller.finish();native.play_game=original_game
            for s,h in original_handlers.items():signal.signal(s,h)
            controller.event('allocation_end',manual=controller.manual)
            if controller.manual:raise SystemExit(130)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--initial',type=Path,default=INITIAL)
    parser.add_argument('--stockfish',type=Path,default=STOCKFISH)
    parser.add_argument('--seed',type=int,default=SEED)
    parser.add_argument('--max-plies',type=int,default=1000)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--seconds',type=float,default=21300)
    parser.add_argument('--check-only',action='store_true')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--list-configs',action='store_true')
    args=parser.parse_args()
    if args.workers<1 or args.max_plies<1 or args.seed<0 or not math.isfinite(args.seconds) or not 0<args.seconds<=21300:
        parser.error('Require positive workers/max-plies, nonnegative seed and 0 < seconds <=21300 (5h55)')
    if args.smoke and args.output.resolve()==OUTPUT.resolve():parser.error('Smoke requires a separate temporary output')
    if args.list_configs:
        catalog,candidates,references=configurations(args.smoke)
        import json
        print(json.dumps(dict(design=design(args.smoke),catalog=catalog,candidates=candidates,references=references),indent=2))
        return
    run(args)


if __name__=='__main__':main()
