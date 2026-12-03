"""Execute the prepared13-policy plan only when explicitly launched; --check-only is read-only."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from rl.psro.population import Population,sha
from rl.psro.__main__ import parser,main as psro_main


def validate(plan,pop,saved,checkpoint):
 pop.verify()
 assert pop.state['config']['games_per_pair']==100 and pop.state['config']['solver']==plan['solver']
 assert len(pop.state['benchmark_ids'])==13
 allowed=set(pop.state['benchmark_ids'])|{r['response_id'] for r in pop.state['rounds']}
 active_round=pop.state['active_round']
 if active_round and active_round.get('response_id'):allowed.add(active_round['response_id'])
 pending_name=f"response-{active_round['round']+1:04d}-{active_round['variant']}" if active_round else None
 # Registration and round-state promotion are separate atomic commits. Permit
 # only the expected response orphan so a restart can finish that transaction.
 assert all(m['id'] in allowed or m['name']==pending_name for m in pop.state['members']),'Unexpected population membership change'
 assert saved['model_config']['channels']==64 and saved['model_config']['hidden_size']==256 and saved['model_config']['outcome_supervision']
 assert len(pop.state['rounds'])<=10
 active=pop.state['active_round'];expected=500*len(pop.state['rounds'])
 if saved.get('algorithm')!='ppo':
  assert not pop.state['rounds'] and (active is None or active['start_update']==0)
  assert saved['epoch']==47 and saved['value_pretrained']
  assert sha(checkpoint)==plan['initial_learner_sha256'],'Supervised source changed'
  update=0
 else:
  update=saved['update']
  assert saved.get('psro',{}).get('population_id')==pop.state['population_id'],'Wrong PSRO campaign'
  if active is not None:
   assert active['start_update']==expected and active['target_update']==expected+500
   assert expected<=update<=expected+500
  else:assert update==expected
  for k,v in plan['learning_settings'].items():assert saved['settings'][k]==v,('Learning recipe changed',k)
  assert len(saved['optimizer_state_dict']['param_groups'])==len(plan['optimizer_parameter_groups'])==2
  for g,want in zip(saved['optimizer_state_dict']['param_groups'],plan['optimizer_parameter_groups']):
   for k,v in want.items():assert (list(g[k]) if isinstance(g[k],tuple) else g[k])==v,('Optimizer changed',k)
 parsed=parser().parse_args(plan['argv']);assert parsed.rounds*parsed.updates_per_round==5000
 return dict(learner_update=update,target_update=5000,completed_rounds=len(pop.state['rounds']),population=len(pop.state['members']),measured_pairs=len(pop.state['pairs']),initial_imported_pairs=55)


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--check-only',action='store_true');p.add_argument('--device',choices=['cpu','cuda'],default=None);p.add_argument('--threads',type=int,default=None);opts=p.parse_args()
 folder=ROOT/'out/psro/boosted-thirteen-5000';plan=json.loads((folder/'plan.json').read_text());pop=Population(folder)
 source=ROOT/plan['learner'];canonical=ROOT/plan['learner_checkpoint']
 assert sha(source)==plan['initial_learner_sha256'],'Supervised source changed'
 assert canonical.parent.resolve()!=(ROOT/'out/rl/boosted-outcome-cnn-c64-h256-68076ee2fe').resolve()
 checkpoint=canonical if canonical.exists() else source
 saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
 print(json.dumps(validate(plan,pop,saved,checkpoint),indent=2),flush=True)
 if opts.check_only:
  print('Read-only preflight complete; no games or optimizer updates.',flush=True);return
 args=plan['argv'].copy();args[args.index('--population')+1]=str(folder);args[args.index('--learner')+1]=str(source);args[args.index('--learner-dir')+1]=str(canonical.parent)
 if opts.device is not None:args[args.index('--device')+1]=opts.device
 if opts.threads is not None:args[args.index('--threads')+1]=str(opts.threads)
 psro_main(args)
if __name__=='__main__':main()
