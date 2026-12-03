"""CLI for immutable populations and resumable PPO response rounds."""
import argparse,json,time,math
from pathlib import Path
import torch
from rl.storage import training_lock
from .population import Population
from .payoffs import fill
from .runner import run,write_summary


def parser():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    for name in ['init','add','import-round-robin','evaluate','solve','run','status']:
        s=sub.add_parser(name);s.add_argument('--population',type=Path,required=True)
        if name in ['init','add']:
            s.add_argument('--policy',action='append',default=[],metavar='NAME=PATH')
            s.add_argument('--command',action='append',default=[],metavar='NAME=COMMAND')
            s.add_argument('--latest',action='store_true',help='Snapshot latest; default selects embedded best')
        if name=='import-round-robin':
            s.add_argument('--results',type=Path,required=True)
        if name=='init':
            s.add_argument('--games-per-pair',type=int,default=40)
            s.add_argument('--seed',type=int,default=7980)
            s.add_argument('--temperature',type=float,default=.9)
            s.add_argument('--max-plies',type=int,default=256)
            s.add_argument('--base-time',type=float,default=180.)
            s.add_argument('--increment',type=float,default=2.)
            s.add_argument('--solver-iterations',type=int,default=20000)
            s.add_argument('--exploration',type=float,default=0.,help='Uniform mixture floor; default0 preserves solver mixture')
        if name in ['evaluate','run']:
            s.add_argument('--device',choices=['cpu','cuda'],default='cpu')
            s.add_argument('--threads',type=int,default=1)
            s.add_argument('--time-budget-seconds',type=float,default=20700)
        if name=='run':
            s.add_argument('--learner',type=Path,required=True)
            s.add_argument('--learner-dir',type=Path,default=None,help='Isolated response checkpoint directory; defaults to architecture canonical directory')
            s.add_argument('--rounds',type=int,required=True,help='Total completed PSRO rounds; increase to continue')
            s.add_argument('--updates-per-round',type=int,default=400)
            s.add_argument('--games-per-update',type=int,default=16)
            s.add_argument('--selection-every',type=int,default=None,help='Override fixed-benchmark selection cadence for this PSRO campaign')
            s.add_argument('--selection-games',type=int,default=None,help='Even games per initial-population benchmark opponent')
            s.add_argument('--selection-seed',type=int,default=None)
            s.add_argument('--diagnostics-every',type=int,default=None)
            s.add_argument('--evaluation-device',choices=['cpu','cuda'],default=None,help='Payoff/selection inference device; defaults to training device')
            s.add_argument('--evaluation-threads',type=int,default=None)
            s.add_argument('--ppo-args',nargs=argparse.REMAINDER,default=[],help='Optional PPO recipe arguments; must come last')
    return p


def main(argv=None):
    opts=parser().parse_args(argv)
    if opts.action=='status':
        pop=Population(opts.population);pop.verify()
        print(json.dumps(dict(members=pop.state['members'],completed_rounds=len(pop.state['rounds']),active_round=pop.state['active_round'],config=pop.state['config']),indent=2));return
    if opts.action in ['evaluate','run']:
        if opts.threads<1 or opts.time_budget_seconds<=0:raise ValueError('Positive threads and time budget required')
        torch.set_num_threads(opts.threads)
        if opts.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    if opts.action=='run' and (opts.rounds<1 or opts.updates_per_round<1 or opts.games_per_update<2 or opts.games_per_update%2):
        raise ValueError('Positive rounds/updates and even games >=2 required')
    if opts.action=='run':
        if opts.selection_every is not None and opts.selection_every<1:raise ValueError('Selection interval must be positive')
        if opts.selection_games is not None and (opts.selection_games<2 or opts.selection_games%2):raise ValueError('Selection games must be even and >=2')
        if opts.diagnostics_every is not None and opts.diagnostics_every<1:raise ValueError('Diagnostics interval must be positive')
        if opts.evaluation_threads is not None and opts.evaluation_threads<1:raise ValueError('Evaluation threads must be positive')
    with training_lock(opts.population):
        if opts.action=='init':
            if not all(math.isfinite(x) for x in [opts.temperature,opts.base_time,opts.increment,opts.exploration]) or opts.games_per_pair<2 or opts.games_per_pair%2 or opts.max_plies<1 or not 0<opts.temperature<float('inf') or opts.base_time<=0 or opts.increment<0 or opts.solver_iterations<1 or not 0<=opts.exploration<1:
                raise ValueError('Invalid population protocol/solver settings')
            cfg=dict(games_per_pair=opts.games_per_pair,seed=opts.seed,temperature=opts.temperature,max_plies=opts.max_plies,base_time=opts.base_time,increment=opts.increment,solver=dict(iterations=opts.solver_iterations,exploration=opts.exploration),utility='centered game score:win+1/draw0/loss-1; color averaged',diagonal='analytic0 for identical-policy color-averaged matchup')
            pop=Population.create(opts.population,cfg)
        else:pop=Population(opts.population)
        if opts.action in ['init','add']:
            if pop.state['active_round']:raise ValueError('Cannot change membership during an active response')
            for spec in opts.policy:
                name,source=spec.split('=',1);member,added=pop.add_policy(name,source,best=not opts.latest);print(member['id'],'added' if added else 'already present')
            for spec in opts.command:
                name,command=spec.split('=',1);member,added=pop.add_command(name,command);print(member['id'],'added' if added else 'already present')
        elif opts.action=='import-round-robin':
            from .importer import import_round_robin,write_partial_matrix
            print(json.dumps(import_round_robin(pop,opts.results),indent=2))
            matrix=write_partial_matrix(pop);print('Pending payoff pairs:',len(matrix['pending_pairs']))
        elif opts.action=='solve':
            pop.verify();print(json.dumps(write_summary(pop),indent=2))
        else:
            started=time.perf_counter();expired=lambda:time.perf_counter()-started>=opts.time_budget_seconds
            if opts.action=='evaluate':
                if not fill(pop,opts.device,expired):print('Paused at time budget; repeat the same command');return
                write_summary(pop)
            elif not run(pop,opts,expired):print('Paused at time budget; repeat the same run command')

if __name__=='__main__':main()
