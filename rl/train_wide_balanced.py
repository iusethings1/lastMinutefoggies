"""Portable balanced PPO continuation using the canonical engine and PPO lifecycle."""
import argparse,json,time,hashlib,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from rl.train import parse_args as trainer_args,training_steps
from rl.storage import training_lock,require_completed_pair,variant_name
from rl.opponents import OpponentPool
from rl.policy import load_policy
from rl.rollout import collect,Batch
from rl.evaluation import evaluate
from training.diagnostics import write_json
import random,dataclasses
RUN=ROOT/'out/rl/boosted-outcome-cnn-c64-h256-68076ee2fe'
SOURCE=ROOT/'out/experiments/boosted-outcome-wide-cnn-28107503/best_policy.pt'
FROZEN=ROOT/'out/experiments/boosted-outcome-wide-cnn-ppo-400-balanced-frozen-opponents/frozen-opponents'
EXPECTED={'full-latest2200.pt':'c7617035d89d4e46daa9c36e8bc549a498d2cbe93de814580892bd79b90be99c','residual-best1200.pt':'ee76322cd31133b613a3633813c069e7dbce74ae85de28b15180b8bbf771f98e'}
OUT=ROOT/'out/experiments/boosted-outcome-wide-ppo-updates401-5400-cluster'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def arguments(argv=None):
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--updates',type=int,default=5400,help='Total updates, including the existing400')
 p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
 p.add_argument('--threads',type=int,default=4)
 p.add_argument('--time-budget-seconds',type=float,default=20700,help='Stop cleanly between updates before the six-hour allocation expires')
 p.add_argument('--check-only',action='store_true',help='Validate files/settings without training or writing')
 return p.parse_args(argv)
def prepare(opts):
 path=RUN/'policy.pt';saved=torch.load(path,map_location='cpu',weights_only=True)
 assert variant_name(saved)==RUN.name and saved['algorithm']=='ppo'
 assert saved['update']>=400 and saved['update']<=opts.updates
 assert sha(SOURCE)==saved['training_log']['source_sha256'],'Supervised source differs from original PPO initialization'
 for name,h in EXPECTED.items():
  p=FROZEN/name;assert sha(p)==h,'Frozen opponent hash mismatch: '+str(p)
  q=torch.load(p,map_location='cpu',weights_only=True)
  assert q['update']==(2200 if name.startswith('full') else 1200)
 assert all(torch.isfinite(v).all().item() for v in saved['state_dict'].values() if v.is_floating_point())
 assert saved['settings']['games_per_update']==16 and saved['settings']['gae_lambda']==1
 # parse_args restores every saved hyperparameter/optimizer setting. Only total,
 # device and threads change; relocate file references after parsing, not weights.
 if saved['update']<opts.updates:
  a=trainer_args(['--resume',str(path),'--updates',str(opts.updates),'--device',opts.device,'--threads',str(opts.threads)])
  for k,v in saved['settings'].items():
   if k not in ['updates','device','threads']:
    new=getattr(a,k);new=str(new) if isinstance(new,Path) else [str(x) for x in new] if isinstance(new,list) else new
    assert new==v,(k,new,v)
  old_names=[Path(x).name for x in saved['settings']['opponent']]
  assert old_names==list(EXPECTED) and [Path(x).name for x in saved['settings']['eval_opponent']]==old_names
  a.init_checkpoint=SOURCE;a.opponent=[FROZEN/x for x in old_names];a.eval_opponent=list(a.opponent)
 else:a=None
 return saved,a

def balanced(request,opponents):
 a=request['args'];assert a.games_per_update==16 and len(opponents)==2
 schedule=[0,1]*4;random.shuffle(schedule);batches=[];reports=[]
 for i in schedule:
  b,g=collect(request['model'],[opponents[i]],2,a.temperature,a.gamma,a.gae_lambda,a.max_plies,a.base_time,a.increment,request['replay'])
  batches.append(b);reports.extend(g)
 for name,_ in opponents:
  gs=[g for g in reports if g['opponent']==name]
  assert len(gs)==8 and sum(g['color']=='white' for g in gs)==4
 return Batch(**{f.name:torch.cat([getattr(b,f.name) for b in batches]) for f in dataclasses.fields(Batch)}),reports

def main(argv=None):
 opts=arguments(argv);torch.set_num_threads(opts.threads)
 if opts.device=='cuda' and not opts.check_only and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
 if opts.check_only:
  s,a=prepare(opts);print('Validated:',RUN,'update',s['update'],'->',opts.updates,'best',s['best_policy']['update'],'device',opts.device,flush=True);return
 started=time.perf_counter()
 with training_lock(RUN):
  require_completed_pair(RUN)
  with training_lock(OUT):
   saved,a=prepare(opts);manifest=OUT/'pipeline.json'
   if manifest.exists():meta=json.loads(manifest.read_text());assert meta['target_updates']==opts.updates
   else:
    assert saved['update']==400,'First continuation must start at400'
    meta=dict(status='prepared',start_update=400,target_updates=opts.updates,starting_checkpoint_sha256=sha(RUN/'policy.pt'),source_sha256=sha(SOURCE),frozen_hashes=EXPECTED,starting_best_update=saved['best_policy']['update'],sessions=[])
    write_json(OUT/'update400-metrics.json',saved['training_log'])
   meta.update(status='training',canonical_checkpoint=str(RUN/'policy.pt'))
   meta['sessions'].append(dict(start_update=saved['update'],device=opts.device,threads=opts.threads,started_unix=time.time()))
   write_json(manifest,meta)
   if a is not None:
    # Learner and frozen actors use CUDA; game/referee logic remains on CPU.
    pool=OpponentPool(a.opponent,device=opts.device);steps=training_steps(a)
    try:
     request=next(steps)
     while True:
      if time.perf_counter()-started>=opts.time_budget_seconds:
       meta.update(status='awaiting next allocation',last_completed_update=request['iteration']-1)
       write_json(manifest,meta);print('Time budget reached; latest update saved. Resubmit the same sbatch command.',flush=True);return
      t=time.perf_counter();batch,reports=balanced(request,pool.static)
      request=steps.send((batch,reports,time.perf_counter()-t))
    except StopIteration:pass
    except BaseException as error:
     try:steps.throw(error)
     except (StopIteration,GeneratorExit):pass
     raise
    finally:steps.close()
   final=torch.load(RUN/'policy.pt',map_location='cpu',weights_only=True);assert final['update']==opts.updates
   for weights in [final['state_dict'],final['best_policy']['state_dict']]:
    assert all(torch.isfinite(v).all().item() for v in weights.values() if v.is_floating_point())
   # Match prior CPU benchmark arithmetic/protocol, preserving CUDA training RNG.
   meta['status']='final benchmarks';write_json(manifest,meta)
   pool=OpponentPool([FROZEN/x for x in EXPECTED],device='cpu')
   for best,label in [(False,'latest5400'),(True,'selected-best')]:
    dest=OUT/(label+'-benchmark.json')
    if dest.exists():continue
    model,s=load_policy(RUN/'policy.pt',device='cpu',best=best)
    scores=evaluate(model,pool.static,games_per_opponent=50,temperature=.9,max_plies=256,seed=572940,gamma=.99)
    w=sum(g['wins'] for g in scores.values());l=sum(g['losses'] for g in scores.values());d=100-w-l
    write_json(dest,dict(selected_update=s['update'],games=100,wins=w,losses=l,draws=d,score=(w+.5*d)/100,mean_reward=(w-l+.1*d)/100,opponents=scores,seed=572940))
   assert sha(SOURCE)==meta['source_sha256']
   for name,h in EXPECTED.items():assert sha(FROZEN/name)==h
   meta.update(status='completed',last_completed_update=opts.updates,finished_unix=time.time());write_json(manifest,meta)
   print('Completed',opts.updates,'total PPO updates and final benchmarks:',OUT,flush=True)
if __name__=='__main__':main()
