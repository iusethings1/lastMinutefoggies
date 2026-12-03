"""Wide outcome-pretrained PPO: AdamW, one 1e-5 LR, 400 total updates.

Uses a separate experiment directory and the existing balanced collector,
canonical trainer, fixed opponents and CPU benchmark protocol.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from rl.train import parse_args,training_steps
from rl.train_wide_balanced import balanced,EXPECTED,FROZEN,SOURCE
from rl.storage import training_lock
from rl.opponents import OpponentPool
from rl.policy import load_policy
from rl.evaluation import evaluate
from training.diagnostics import write_json

OUT=ROOT/'out/experiments/boosted-outcome-wide-ppo-adamw-lr1e-5-400'
RUN=OUT/'run'
SOURCE_SHA='fb4f3848c7b314ed2c14480c9a0aa620949bed9756ad6f339e6daa63ea1c1040'
RECIPE=dict(optimizer='adamw',weight_decay=.01,learning_rate=1e-5,value_learning_rate=1e-5,
    updates=400,games_per_update=16,gamma=.99,gae_lambda=1.,epochs=4,minibatch_size=128,
    clip_ratio=.2,value_coefficient=.5,entropy_coefficient=.01,max_grad_norm=.5,
    target_kl=.02,temperature=.9,seed=7980,eval_every=20,eval_games=20,eval_seed=9137,
    checkpoint_every=20,max_plies=256,base_time=180.,increment=2.)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(opts):
    assert sha(SOURCE)==SOURCE_SHA,'Wrong pretrained source; require selected wide epoch47'
    source=torch.load(SOURCE,map_location='cpu',weights_only=True)
    cfg=source['model_config']
    assert source['epoch']==47 and source['value_pretrained']
    assert cfg['channels']==64 and cfg['hidden_size']==256 and cfg['outcome_supervision']
    for name,digest in EXPECTED.items():
        assert sha(FROZEN/name)==digest,'Frozen opponent changed: '+name
    checkpoint=RUN/'policy.pt'
    saved=None
    if checkpoint.exists():
        saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
        assert 0<=saved['update']<=400 and saved['algorithm']=='ppo'
        assert saved['training_log']['source_sha256']==SOURCE_SHA
        for key,value in RECIPE.items():
            assert saved['settings'][key]==value,('Saved recipe differs',key)
        assert all(g['lr']==1e-5 and g['weight_decay']==.01 for g in saved['optimizer_state_dict']['param_groups'])
    if saved and saved['update']==400:
        return saved,None
    if saved:
        args=parse_args(['--resume',str(checkpoint),'--updates','400','--device',opts.device,'--threads',str(opts.threads)])
    else:
        argv=['--init-checkpoint',str(SOURCE),'--run-dir',str(RUN),'--device',opts.device,'--threads',str(opts.threads)]
        for key,value in RECIPE.items():
            argv.extend(['--'+key.replace('_','-'),str(value)])
        for path in [FROZEN/name for name in EXPECTED]:
            argv.extend(['--opponent',str(path),'--eval-opponent',str(path)])
        args=parse_args(argv)
    # Relocate metadata when a resumable run is transferred between machines.
    args.init_checkpoint=SOURCE
    args.opponent=[FROZEN/name for name in EXPECTED]
    args.eval_opponent=list(args.opponent)
    return saved,args


def benchmark(path,best=False):
    previous=torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model,saved=load_policy(path,device='cpu',best=best)
        opponents=OpponentPool([FROZEN/name for name in EXPECTED],device='cpu')
        scores=evaluate(model,opponents.static,games_per_opponent=50,temperature=.9,
            max_plies=256,base=180.,increment=2.,seed=572940,gamma=.99)
        w=sum(r['wins'] for r in scores.values());l=sum(r['losses'] for r in scores.values());d=100-w-l
        return dict(selected_update=saved.get('update',0),source_epoch=saved.get('epoch'),seed=572940,
            games=100,wins=w,losses=l,draws=d,score=(w+.5*d)/100,
            mean_reward=(w-l+.1*d)/100,opponents=scores,device='cpu',threads=1)
    finally:
        torch.set_num_threads(previous)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--time-budget-seconds',type=float,default=20700)
    parser.add_argument('--check-only',action='store_true')
    opts=parser.parse_args(argv)
    if opts.threads<1 or opts.time_budget_seconds<=0:
        parser.error('threads and time budget must be positive')
    torch.set_num_threads(opts.threads)
    saved,args=prepare(opts)
    if opts.check_only:
        print('Validated wide epoch47, immutable opponents and separate AdamW run:',RUN,
              'start',saved['update'] if saved else 0,'target400; all LRs1e-5; weight decay.01',flush=True)
        return
    if opts.device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    started=time.perf_counter()
    with training_lock(OUT),training_lock(RUN):
        saved,args=prepare(opts)
        manifest=OUT/'pipeline.json'
        if manifest.exists():
            meta=json.loads(manifest.read_text())
            assert meta['recipe']==RECIPE and meta['source_sha256']==SOURCE_SHA
        else:
            assert saved is None,'Checkpoint without experiment manifest'
            meta=dict(status='prepared',recipe=RECIPE,source=str(SOURCE),source_sha256=SOURCE_SHA,
                frozen_hashes=EXPECTED,run_dir=str(RUN),sessions=[],
                comparison='Historical Adam wide400 used head LR1e-3; this changes optimizer, decay and head LR together. '
                    'CUDA versus the historical CPU training is an additional execution difference; not a pure optimizer ablation.')
        meta['sessions'].append(dict(start_update=saved['update'] if saved else 0,
            device=opts.device,threads=opts.threads,started_unix=time.time()))
        write_json(manifest,meta)
        before=OUT/'before-ppo-benchmark.json'
        if not before.exists():
            write_json(before,benchmark(SOURCE))
        if args is not None:
            meta['status']='training';write_json(manifest,meta)
            pool=OpponentPool(args.opponent,device=opts.device)
            steps=training_steps(args)
            try:
                request=next(steps)
                while True:
                    if time.perf_counter()-started>=opts.time_budget_seconds:
                        meta.update(status='awaiting next allocation',last_completed_update=request['iteration']-1)
                        write_json(manifest,meta)
                        print('Saved at update boundary; resubmit the same job to finish400 total updates.',flush=True)
                        return
                    t=time.perf_counter();batch,reports=balanced(request,pool.static)
                    request=steps.send((batch,reports,time.perf_counter()-t))
            except StopIteration:
                pass
            except BaseException as error:
                try:steps.throw(error)
                except (StopIteration,GeneratorExit):pass
                raise
            finally:
                steps.close()
        final=torch.load(RUN/'policy.pt',map_location='cpu',weights_only=True)
        assert final['update']==400
        for state in [final['state_dict'],final['best_policy']['state_dict']]:
            assert all(torch.isfinite(v).all().item() for v in state.values() if v.is_floating_point())
        for best,label in [(False,'latest400'),(True,'selected-best')]:
            dest=OUT/(label+'-benchmark.json')
            if not dest.exists():
                write_json(dest,benchmark(RUN/'policy.pt',best=best))
        assert sha(SOURCE)==SOURCE_SHA
        assert all(sha(FROZEN/name)==digest for name,digest in EXPECTED.items())
        meta.update(status='completed',last_completed_update=400,finished_unix=time.time())
        write_json(manifest,meta)
        print('Completed400 updates /6400 training games; latest/best and100-game benchmarks:',OUT,flush=True)


if __name__=='__main__':
    main()
