"""Isolated native-Misty parameter overrides and read-only instrumentation."""
from dataclasses import asdict, replace
import json
import math
import os
import resource
import sys

PROFILE_FIELDS = {'i_sample_size', 'hv_prune_tau', 'hv_prune_king_floor',
                  'hv_prune_net_floor', 'hv_prune_adaptive', 'material_commit_guard'}
SELECTORS = {'native', 'raw_probability', 'native_value', 'narrow_mix'}


def validate(config):
    allowed = {'budget', 'depth', 'samples', 'belief_cap', 'profile', 'selector', 'clock', 'time_horizon', 'time_cap','guard_policy'}
    if set(config)-allowed:
        raise ValueError(f'Unknown tuning fields: {set(config)-allowed}')
    for key in ['budget', 'depth', 'samples', 'belief_cap']:
        if key not in config or not math.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f'Invalid {key}')
    for key in ['depth','samples','belief_cap']:
        if not isinstance(config[key],int) or isinstance(config[key],bool):
            raise ValueError(f'{key} must be an integer')
    if config['depth'] > 4 or config['budget'] > 30:
        raise ValueError('Campaign supports leaf depth <=4 and solver allowance <=30s')
    profile=config.get('profile',{})
    if set(profile)-PROFILE_FIELDS:
        raise ValueError('Unsupported profile override')
    for key,value in profile.items():
        if key in ['hv_prune_adaptive','material_commit_guard']:
            if not isinstance(value,bool):raise ValueError('Expected Boolean guard switch')
        elif not math.isfinite(value) or value < 0:
            raise ValueError('Invalid guard threshold')
    if 'i_sample_size' in profile:
        raise ValueError('Use samples rather than profile.i_sample_size')
    if config.get('selector','native') not in SELECTORS or config.get('clock','fixed') not in ['fixed','native']:
        raise ValueError('Unknown selector/clock mode')
    if config.get('guard_policy','upstream') not in ['upstream','king-safe-prune-v1']:
        raise ValueError('Unknown guard policy')
    for key in ['time_cap','time_horizon']:
        if key in config and (not math.isfinite(config[key]) or config[key]<=0):
            raise ValueError(f'Invalid {key}')
    return config


def configure(base, config):
    """Called before strategy construction, inside this bot's private process."""
    validate(config)
    # Ambient campaign/job flags must not override a declared engine arm.
    for key in list(os.environ):
        if key.startswith('FOW_') and key != 'FOW_STOCKFISH':
            del os.environ[key]
    os.environ['FOW_LEAN_UCI']='1'
    os.environ['FOW_SF_LEAF_DEPTH']=str(config['depth'])
    os.environ['FOW_V2_CLOCK_TIME']='1' if config.get('clock')=='native' else '0'
    os.environ['FOW_V2_TIME_MOVES_TO_GO']=str(config.get('time_horizon',40))
    os.environ['FOW_V2_TIME_HARD_CAP_S']=str(config.get('time_cap',config['budget']))
    os.environ['FOW_V2_TIME_RESERVE_S']='10'
    os.environ['FOW_V2_TIME_INC_FRACTION']='0.5'
    os.environ['FOW_V2_TIME_FLOOR_S']='0.1'
    return replace(base,i_sample_size=config['samples'],**config.get('profile',{}))


def select(last, stable, values, mode):
    """Return a pre-guard distribution; guards and native legal checks still run."""
    if mode=='raw_probability':
        action=min(last,key=lambda a:(-last[a],a.uci()))
        return {action:1.}
    if mode=='native_value' and values:
        action=min(values,key=lambda a:(-values[a],a.uci()))
        return {action:1.}
    if mode=='narrow_mix' and values:
        best=max(values.values())
        eligible=[a for a in stable if a in values and values[a]>=best-.02]
        eligible=sorted(eligible,key=lambda a:(-stable[a],a.uci()))[:2]
        if eligible:
            weights={a:stable[a]**2 for a in eligible}  # temperature .5
            total=sum(weights.values())
            if total:return {a:p/total for a,p in weights.items()}
    if mode=='narrow_mix' and stable:
        action=min(stable,key=lambda a:(-stable[a],a.uci()))
        return {action:1.}
    return stable


def attach(strategy, config, telemetry):
    """Install after reset; each adapter serves exactly one native engine."""
    from fow_chess import engine_v2
    from fow_chess.cfr.purification import PurifiedStrategy
    engine=strategy._engine
    actual=getattr(getattr(engine._stockfish,'_engine',None),'_leaf_depth',None)
    if actual!=config['depth']:
        raise RuntimeError(f'Stockfish leaf override did not take effect: {actual}')
    if strategy._i_sample_size!=config['samples'] or strategy._clock_time_enabled!=(config.get('clock')=='native'):
        raise RuntimeError('Native sample/clock override did not take effect')
    if getattr(engine,'guard_policy','upstream')!=config.get('guard_policy','upstream'):
        raise RuntimeError('Native guard-policy override did not take effect')
    mode=config.get('selector','native')
    if mode!='native':
        original_purify=engine_v2.purify_strategy
        def purify(last,history,t_half,*,max_actions=1):
            stable=original_purify(last,history,t_half,max_actions=3 if mode=='narrow_mix' else 1)
            values=engine.last_solution.action_values_at_root
            distribution=select(last,stable.strategy,values,mode)
            return PurifiedStrategy(distribution,len(distribution),stable.excluded_unstable)
        engine_v2.purify_strategy=purify
        strategy._max_actions=2 if mode=='narrow_mix' else 1
    counters={}
    for name in ['_commit_material_check','_catastrophe_prune']:
        original=getattr(engine,name)
        def wrapped(move,*args,_name=name,_original=original,**kwargs):
            result=_original(move,*args,**kwargs)
            counters[_name+'_calls']=counters.get(_name+'_calls',0)+1
            counters[_name+'_changes']=counters.get(_name+'_changes',0)+int(result!=move)
            return result
        setattr(engine,name,wrapped)
    if telemetry:
        emit(strategy,telemetry,dict(kind='tuning_config',config=config,
                profile=asdict(configure_profile(strategy,config)),
                leaf_depth_actual=actual,samples_actual=strategy._i_sample_size,
                clock_enabled_actual=strategy._clock_time_enabled,
                environment={k:v for k,v in os.environ.items() if k.startswith('FOW_')}))
    return counters


def configure_profile(strategy,config):
    # Return the resolved dataclass without mutating environment after construction.
    from fow_chess.engine_profile import PROFILES
    return replace(PROFILES['v1.6'],i_sample_size=config['samples'],**config.get('profile',{}))


def record(telemetry,strategy,counters,ply,chosen,seconds):
    if not telemetry:return
    engine=strategy._engine; solution=engine.last_solution
    row=dict(kind='tuning_decision',ply=ply,move=chosen.uci(),turn_seconds=seconds,
             belief_size=engine.enumerator.size,guards=dict(counters),
             rss_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024))
    if solution is not None:
        row.update(iterations=solution.iterations,roots=solution.n_roots,
                   raw_top=max(solution.strategy_at_root,key=solution.strategy_at_root.get).uci() if solution.strategy_at_root else None,
                   value_top=max(solution.action_values_at_root,key=solution.action_values_at_root.get).uci() if solution.action_values_at_root else None,
                   purified=[(m.uci(),p) for m,p in engine.last_purified.strategy.items()])
    emit(strategy,telemetry,row)


def emit(strategy,path,row):
    # Share the native sink's file position. A second append handle would let
    # its still-open 'w' handle overwrite our header on the next native event.
    stream=getattr(strategy,'_telemetry_fh',None)
    if stream is None:raise RuntimeError('Native telemetry sink is not open')
    stream.write(json.dumps(row,separators=(',',':'))+'\n')
    stream.flush()
