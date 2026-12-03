"""Simple six-hour game loops around a campaign's unchanged frozen science code.

Execute this FILE directly, not with -m, so imports come from source-snapshot.
Completed games retain their original identities and hashes across runner upgrades.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import signal
import sys
import threading
import time
from types import SimpleNamespace


class AllocationStop(Exception):
    """An unfinished game is retried, never converted into a chess result."""


class Controller:
    def __init__(self,seconds,drain_seconds,output=None):
        self.deadline=time.monotonic()+seconds
        self.launch_until=self.deadline-drain_seconds
        self.stopped=threading.Event()
        self.lock=threading.RLock()
        self.contexts=[]
        self.output=output
        self.timer=None
        self.manual=False
        self.runner_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    def event(self,event,**fields):
        if self.output is None:return
        row=dict(at_utc=datetime.now(timezone.utc).isoformat(),event=event,
                 job=os.environ.get('SLURM_JOB_ID'),runner_sha256=self.runner_sha,**fields)
        with self.lock:
            with (self.output/'scheduler-events.jsonl').open('a') as f:
                f.write(json.dumps(row,separators=(',',':'))+'\n')

    def start(self):
        self.timer=threading.Timer(max(0,self.deadline-time.monotonic()),self.stop)
        self.timer.daemon=True
        self.timer.start()

    def stop(self,reason='allocation'):
        with self.lock:
            if self.stopped.is_set():return
            self.stopped.set()
            for context in self.contexts:
                context.interrupted=True
                for bot in context.bots:
                    if bot.proc.poll() is None:
                        try:os.killpg(bot.proc.pid,signal.SIGTERM)
                        except ProcessLookupError:pass
            self.event('stop',reason=reason)

    def finish(self):
        if self.timer:self.timer.cancel()

    def game_wrapper(self,referee,bot_factory):
        def play_game(white,black,**kwargs):
            context=SimpleNamespace(bots=[],interrupted=False)
            with self.lock:
                if self.stopped.is_set():raise AllocationStop()
                self.contexts.append(context)
            def factory(spec,*args):
                if self.stopped.is_set():raise AllocationStop()
                bot=bot_factory(spec,*args)
                with self.lock:
                    context.bots.append(bot)
                    if self.stopped.is_set():
                        context.interrupted=True
                        bot.close()
                        raise AllocationStop()
                return bot
            try:
                replay=referee.run_match(white,black,bot_factory=factory,**kwargs)
                if context.interrupted:raise AllocationStop()
                return replay
            finally:
                with self.lock:self.contexts.remove(context)
        return play_game


def path_for(args,plan,task):
    _,_,candidate,opponent,pair,side,_=task
    return args.output/'stages'/plan['name']/f'{candidate}-{opponent}-{pair:04d}-{side}.json.gz'


def collect(campaign,controller,args,plan,manifest_hash,unused_deadline):
    """Each worker takes the next missing game, plays it, saves it, and repeats."""
    directory=args.output/'stages'/plan['name'];directory.mkdir(parents=True,exist_ok=True)
    plan_file=directory/'plan.json'
    if plan_file.exists() and campaign.read(plan_file)!=plan:raise ValueError('Stage plan changed')
    if not plan_file.exists():campaign.save(plan_file,plan)
    complete=directory/'complete.json'
    if complete.exists():return campaign.verify_complete(args,plan,complete,manifest_hash)
    tasks=[(args,plan,c,o,p,s,manifest_hash) for p in range(plan['pairs']) for s in ['black','white']
           for c in sorted(plan['candidates']) for o in plan['opponents']]
    rows=[];records={};pending=[]
    for task in tasks:
        if path_for(args,plan,task).exists():
            row,checksum,name=campaign.play(task);rows.append(row);records[name]=checksum
        else:pending.append(task)
    work=iter(pending);mutex=threading.RLock();errors=[];interrupted=[]
    def progress():
        campaign.save(args.output/'status.json',dict(complete=False,stage=plan['name'],stage_index=plan['index'],
            saved_games=len(rows),stage_games=len(tasks),remaining=len(tasks)-len(rows),
            runner='six-hour-loop-v2',workers=args.workers))
    progress();print(f'{plan["name"]}: {len(rows)}/{len(tasks)} cached; {args.workers} game loops',flush=True)
    def worker(number):
        while not controller.stopped.is_set() and time.monotonic()<controller.launch_until:
            with mutex:
                task=next(work,None)
            if task is None:return
            controller.event('start_game',worker=number,stage=plan['name'],file=path_for(args,plan,task).name)
            try:
                row,checksum,name=campaign.play(task)
                with mutex:
                    rows.append(row);records[name]=checksum;progress()
                    controller.event('saved_game',worker=number,stage=plan['name'],file=name,sha256=checksum)
                    print(f'{plan["name"]}: {len(rows)}/{len(tasks)} saved',flush=True)
            except AllocationStop:
                with mutex:interrupted.append(path_for(args,plan,task).name)
                controller.event('interrupted_game',worker=number,stage=plan['name'],file=path_for(args,plan,task).name)
                return
            except BaseException as error:
                with mutex:errors.append(error)
                controller.stop(reason='error')
                return
    threads=[threading.Thread(target=worker,args=(n,),name=f'game-loop-{n}') for n in range(args.workers)]
    for thread in threads:thread.start()
    for thread in threads:thread.join()
    if errors:raise errors[0]
    if len(rows)!=len(tasks):
        status=campaign.read(args.output/'status.json')
        status.update(paused_for_allocation=True,interrupted_games=len(interrupted))
        campaign.save(args.output/'status.json',status)
        return None
    if campaign.identity(args)!=campaign.read(args.output/'manifest.json'):
        raise ValueError('Frozen science source, native assets or runtime changed')
    summaries={c:campaign.summarize([r for r in rows if r['candidate']==c]) for c in plan['candidates']}
    report=dict(plan=plan,manifest_sha256=manifest_hash,records=records,rows=rows,summaries=summaries)
    campaign.save(complete,report);campaign.save(directory/'scores.json',summaries)
    print('STAGE COMPLETE',plan['name'],json.dumps(summaries),flush=True)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--seconds',type=float,default=21300)  # 5h55, below the 6h Slurm limit.
    parser.add_argument('--drain-seconds',type=float,default=0)  # Keep every loop working until the cutoff.
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args();args.output=args.output.resolve()
    if args.workers<1 or not all(math.isfinite(v) for v in [args.seconds,args.drain_seconds]) or not 0<=args.drain_seconds<args.seconds<=21300:
        parser.error('Require workers >0 and 0 <= drain-seconds < seconds <=21300 (5h55)')
    frozen=args.output/'source-snapshot'
    if not (frozen/'experiments/misty_tuning.py').exists():
        parser.error('Missing frozen campaign; submit jobs/misty_tuning.sbatch to initialize it')
    sys.path[:0]=[str(frozen),str(frozen/'misty-src')]
    campaign=importlib.import_module('experiments.misty_tuning')
    if Path(campaign.__file__).resolve()!=frozen/'experiments/misty_tuning.py':
        raise RuntimeError('Run this file directly, without -m: frozen campaign import was shadowed')
    manifest_file=args.output/'manifest.json'
    manifest=campaign.read(manifest_file) if manifest_file.exists() else {}
    legacy=SimpleNamespace(output=args.output,initial=args.output/'assets/best320.pt',
        stockfish=args.output/'assets/stockfish',workers=args.workers,
        seed=manifest.get('seed',271127),max_plies=manifest.get('max_plies',1000),
        smoke=manifest.get('smoke',False),seconds=args.seconds,game_margin=0.,check_only=False)
    if not manifest:
        legacy.initial=campaign.INITIAL;legacy.stockfish=campaign.STOCKFISH
    if args.check_only:
        if not manifest:raise ValueError('No existing manifest to check; first job initializes the campaign')
        if campaign.identity(legacy)!=manifest:raise ValueError('Frozen science/runtime mismatch')
        if campaign.digest(legacy.initial)!=manifest['initial_sha256']:raise ValueError('Fallback weights changed')
        print('Preflight passed: frozen science identity preserved; six-hour loop runner; cached games retained')
        return
    controller=Controller(args.seconds,args.drain_seconds,args.output)
    referee=importlib.import_module('referee');game_module=importlib.import_module('rl.game')
    campaign.play_game=controller.game_wrapper(referee,game_module.bot_factory)
    campaign.collect=lambda *values:collect(campaign,controller,*values)
    def manual_stop(signum,frame):
        controller.manual=True;controller.stop(reason='manual_signal')
    signal.signal(signal.SIGTERM,manual_stop);signal.signal(signal.SIGINT,manual_stop)
    controller.event('allocation_start',workers=args.workers,seconds=args.seconds,drain_seconds=args.drain_seconds,
                     frozen_source=str(frozen),manifest_sha256=campaign.digest(manifest_file) if manifest else None)
    controller.start()
    try:
        campaign.run(legacy)
    except BaseException:
        controller.stop(reason='error')
        raise
    finally:controller.finish()
    controller.event('allocation_end',manual=controller.manual)
    if controller.manual:raise SystemExit(130)


if __name__=='__main__':main()
