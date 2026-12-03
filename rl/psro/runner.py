"""Resumable PSRO stages: evaluate, solve, train response, freeze, expand."""
import hashlib,json,random,shlex,time
from pathlib import Path
import torch
from rl.rollout import collect,Batch
from rl.storage import RL_ROOT,variant_name,training_lock,require_completed_pair
from rl.train import parse_args as ppo_args,training_steps
from training.train import save_checkpoint
from .meta import solve
from .payoffs import fill
from .population import atomic_json,sha


def ordered(pop, identities):
    return sorted(identities,key=lambda k:pop.member(k)['type']=='command')


def assign_pool(args, pop, identities, prefix):
    members = [pop.member(i) for i in ordered(pop,identities)]
    setattr(args,prefix,[pop.folder/m['path'] for m in members if m['type']=='checkpoint'])
    setattr(args,prefix+'_command',[shlex.join(m['argv']) for m in members if m['type']=='command'])


def weighted_collect(request, probabilities, collector=collect):
    """One opponent draw per two complete games, balanced across colors.

    Weights are per-game probabilities in expectation, not rounded fixed quotas.
    Every update uses a frozen learner and fixed population snapshots.
    """
    a=request['args'];opponents=request['opponents']
    if a.games_per_update<2 or a.games_per_update%2 or len(probabilities)!=len(opponents):
        raise ValueError('Weighted collection needs even games and aligned probabilities')
    if any(not 0<=p<=1 for p in probabilities) or abs(sum(probabilities)-1)>1e-8:
        raise ValueError('Invalid population mixture')
    schedule=random.choices(range(len(opponents)),weights=probabilities,k=a.games_per_update//2)
    batches=[];reports=[]
    for index in schedule:
        b,g=collector(request['model'],[opponents[index]],2,a.temperature,a.gamma,a.gae_lambda,a.max_plies,a.base_time,a.increment,request['replay'])
        batches.append(b);reports.extend(g)
    import dataclasses
    batch=Batch(**{f.name:torch.cat([getattr(b,f.name) for b in batches]) for f in dataclasses.fields(Batch)})
    return batch,reports


def write_summary(pop, solution=None):
    """Small population diagnostics; canonical PPO metrics stay in out/rl."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ids,a=pop.matrix();names=[pop.member(i).get('display_name',pop.member(i)['name']) for i in ids]
    if solution is None:
        solution=solve(a,**pop.state['config']['solver'])
    atomic_json(pop.folder/'meta_strategy.json',dict(member_ids=ids,**solution))
    fig,axes=plt.subplots(1,2,figsize=(max(14,len(ids)*.65),max(6,len(ids)*.35)))
    pic=axes[0].imshow(a,vmin=-1,vmax=1,cmap='RdBu');fig.colorbar(pic,ax=axes[0])
    axes[0].set(xticks=range(len(ids)),yticks=range(len(ids)),xticklabels=names,yticklabels=names,title='Color-averaged centered score')
    axes[0].tick_params(axis='x',rotation=70)
    axes[1].bar(range(len(ids)),solution['probabilities']);axes[1].set(xticks=range(len(ids)),xticklabels=names,title='Opponent mixture',ylabel='Probability')
    axes[1].tick_params(axis='x',rotation=70);fig.tight_layout();fig.savefig(pop.folder/'population.png',dpi=130);plt.close(fig)
    rounds=pop.state['rounds']
    if rounds:
        fig,axes=plt.subplots(1,2,figsize=(11,4));xs=[r['round']+1 for r in rounds]
        axes[0].plot(xs,[r['response_score_against_training_mixture'] for r in rounds],marker='o');axes[0].set(title='Response score against its frozen training mixture',xlabel='PSRO round',ylabel='Score')
        axes[1].plot(xs,[r['solution']['restricted_best_response_gain'] for r in rounds],marker='o');axes[1].set(title='Restricted empirical meta-game residual',xlabel='PSRO round')
        fig.tight_layout();fig.savefig(pop.folder/'rounds.png',dpi=130);plt.close(fig)
    return solution


def local_path(path):
    """Relocate old repository paths when importing a checkpoint from another host."""
    path=Path(path)
    if path.exists():return path
    text=str(path)
    if '/out/' in text:
        candidate=RL_ROOT.parent.parent/'out'/text.split('/out/',1)[1]
        if candidate.exists():return candidate
    return path


def run(pop, opts, expired=lambda:False):
    if not pop.state['members']:raise ValueError('Add at least one population policy or command')
    if pop.state['active_round'] and opts.rounds<=pop.state['active_round']['round']:
        raise ValueError('Requested total rounds precedes the active response; resume with the original total')
    evaluation_device=getattr(opts,'evaluation_device',None) or opts.device
    evaluation_threads=getattr(opts,'evaluation_threads',None) or opts.threads
    def evaluate_missing():
        previous=torch.get_num_threads()
        try:
            torch.set_num_threads(evaluation_threads)
            return fill(pop,device=evaluation_device,expired=expired)
        finally:
            torch.set_num_threads(previous)
    supplied=local_path(opts.learner)
    initial=torch.load(supplied,map_location='cpu',weights_only=True)
    if initial['kind']!='feedforward':raise ValueError('PPO responses must be feedforward; recurrent opponents are allowed')
    variant=variant_name(initial)
    learner_dir=getattr(opts,'learner_dir',None) or RL_ROOT/variant
    canonical=Path(learner_dir)/'policy.pt'
    with training_lock(canonical.parent):
        require_completed_pair(canonical.parent)
        while len(pop.state['rounds'])<opts.rounds or pop.state['active_round']:
            if expired():return False
            active=pop.state['active_round']
            if active is None:
                if not evaluate_missing():return False
                identities,a=pop.matrix();solution=solve(a,**pop.state['config']['solver'])
                start=torch.load(canonical,map_location='cpu',weights_only=True)['update'] if canonical.exists() else 0
                if 'benchmark_ids' not in pop.state:
                    pop.state['benchmark_ids']=identities.copy()
                active=dict(round=len(pop.state['rounds']),variant=variant,
                            start_update=start,target_update=start+opts.updates_per_round,
                            games_per_update=opts.games_per_update,starting_checkpoint_sha256=sha(canonical) if canonical.exists() else None,member_ids=identities,
                            solution=solution,phase='training',started_unix=time.time())
                pop.state['active_round']=active;pop.save()
                write_summary(pop,solution)
            if active['variant']!=variant:
                raise ValueError('Resume the active response with its original learner variant')
            if active['target_update']-active['start_update']!=opts.updates_per_round or active['games_per_update']!=opts.games_per_update:
                raise ValueError('Active response budget is immutable; repeat original run settings')
            # Training may have committed its last update just before interruption.
            completed=torch.load(canonical,map_location='cpu',weights_only=True)['update'] if canonical.exists() else 0
            if canonical.exists():
                current=torch.load(canonical,map_location='cpu',weights_only=True)
                if completed==active['start_update'] and active['starting_checkpoint_sha256'] is not None:
                    if sha(canonical)!=active['starting_checkpoint_sha256']:
                        raise RuntimeError('Canonical learner changed since PSRO round preparation')
                elif current.get('psro',{}).get('population_id')!=pop.state['population_id'] or current.get('psro',{}).get('round')!=active['round']:
                    raise RuntimeError('Another training run changed this learner during the PSRO response')
            if completed<active['start_update'] or completed>active['target_update']:
                raise RuntimeError('Canonical learner advanced outside the active PSRO round')
            if active['phase']=='training' and completed<active['target_update']:
                command=['--updates',str(active['target_update']),'--games-per-update',str(opts.games_per_update),'--device',opts.device,'--threads',str(opts.threads)]
                command+=['--resume',str(canonical)] if canonical.exists() else ['--init-checkpoint',str(supplied),'--run-dir',str(canonical.parent),'--eval-every','20','--checkpoint-every','20','--gae-lambda','1']
                if opts.ppo_args:
                    forbidden={'--init-checkpoint','--resume','--updates','--run-dir','--opponent','--opponent-command','--eval-opponent','--eval-command','--self-play','--self-play-history','--games-per-update','--device','--threads'}
                    if any(word.split('=')[0] in forbidden for word in opts.ppo_args):
                        raise ValueError('PSRO owns learner, opponent, budget and device arguments')
                    command+=opts.ppo_args
                args=ppo_args(command)
                for option,dest in [('selection_every','eval_every'),('selection_games','eval_games'),('selection_seed','eval_seed'),('diagnostics_every','checkpoint_every')]:
                    value=getattr(opts,option,None)
                    if value is not None:setattr(args,dest,value)
                selection=dict(every=args.eval_every,games_per_opponent=args.eval_games,seed=args.eval_seed,diagnostics_every=args.checkpoint_every,evaluation_device=evaluation_device,evaluation_threads=evaluation_threads)
                if active.get('selection') is not None and active['selection']!=selection:
                    raise ValueError('Keep selection/diagnostic protocol fixed while resuming an active response')
                active['selection']=selection;pop.save()
                args.init_checkpoint=local_path(args.init_checkpoint)
                args.self_play=False;args.self_play_history=0
                # The population game definition and training inference must agree.
                cfg=pop.state['config'];args.temperature=args.temperature if args.temperature is not None else float(initial.get('inference_temperature',.9))
                if args.max_plies!=cfg['max_plies'] or args.temperature!=cfg['temperature'] or args.base_time!=cfg['base_time'] or args.increment!=cfg['increment']:
                    raise ValueError('PPO and population game/temperature settings must match')
                assign_pool(args,pop,active['member_ids'],'opponent')
                assign_pool(args,pop,pop.state['benchmark_ids'],'eval_opponent')
                # eval_command is the trainer's historical name for eval commands.
                args.eval_command=args.eval_opponent_command
                del args.eval_opponent_command
                eval_context='psro-'+hashlib.sha256(json.dumps(dict(population=pop.state['population_id'],ids=pop.state['benchmark_ids'],config=cfg,eval_seed=args.eval_seed,eval_games=args.eval_games,evaluation_device=evaluation_device),sort_keys=True).encode()).hexdigest()[:20]
                ids=ordered(pop,active['member_ids']);prob=dict(zip(active['member_ids'],active['solution']['probabilities']))
                weights=[prob[i] for i in ids]
                def save(saved,path):
                    saved['psro']=dict(population_id=pop.state['population_id'],round=active['round'],member_ids=active['member_ids'],probabilities=active['solution']['probabilities'],target_update=active['target_update'])
                    saved['training_log'].setdefault('psro_rounds',{})[str(active['round'])]=dict(member_ids=active['member_ids'],probabilities=active['solution']['probabilities'],start_update=active['start_update'],target_update=active['target_update'])
                    save_checkpoint(saved,path)
                steps=training_steps(args,save=save,evaluation_context=eval_context,evaluation_device=evaluation_device,evaluation_threads=evaluation_threads)
                try:
                    request=next(steps)
                    while True:
                        if expired():return False
                        t=time.perf_counter();batch,games=weighted_collect(request,weights)
                        request=steps.send((batch,games,time.perf_counter()-t))
                except StopIteration:pass
                except BaseException as error:
                    try:steps.throw(error)
                    except (StopIteration,GeneratorExit):pass
                    raise
                finally:steps.close()
            if active['phase']=='training':
                # A process can stop after the target update was atomically saved
                # but before the trainer's final status-only save. Do not retrain.
                finished=torch.load(canonical,map_location='cpu',weights_only=True)
                if finished['update']!=active['target_update']:
                    raise RuntimeError('Response did not reach its committed update target')
                if finished['training_log']['status']!='completed':
                    finished['training_log']['status']='completed'
                    save_checkpoint(finished,canonical)
                # Always register the final response to the current meta-mixture.
                # Fixed benchmark best is a separate selection objective.
                response,added=pop.add_policy(f"response-{active['round']+1:04d}-{variant}",canonical,best=False)
                response.setdefault('display_name',f"Response{active['round']+1} @update{active['target_update']}")
                active.update(phase='evaluating response',response_id=response['id'],response_added=added)
                pop.save()
            if not evaluate_missing():return False
            _,matrix=pop.matrix();response=active['response_id'];all_ids=[m['id'] for m in pop.state['members']]
            index=all_ids.index(response);opp_indices=[all_ids.index(i) for i in active['member_ids']]
            score=float((matrix[index,opp_indices]@active['solution']['probabilities']+1)/2)
            # Contextual score only: training mixture changes every round.
            record=dict(active,response_score_against_training_mixture=score,finished_unix=time.time())
            record['post_solution']=solve(matrix,**pop.state['config']['solver'])
            pop.state['rounds'].append(record);pop.state['active_round']=None;pop.save()
            write_summary(pop,record['post_solution'])
            print(f"PSRO round {record['round']+1} complete; response score {score:.1%}; population {len(all_ids)}",flush=True)
        return True
