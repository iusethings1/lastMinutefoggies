"""Import verified frozen round-robin evidence; never starts a game or optimizer."""
import copy
import itertools
import json
from collections import Counter
from pathlib import Path
import torch
from rl.rollout import outcome
from rl.train import policy_weights
from .population import sha,weights_digest,atomic_json


def import_round_robin(population, results_path):
    if population.state['active_round'] or population.state['rounds']:
        raise ValueError('Import initial evidence before PSRO training begins')
    population.verify()
    path=Path(results_path).resolve();before=sha(path)
    data=json.loads(path.read_text());manifest=data['manifest'];cfg=population.state['config']
    if data['status']!='completed' or not data.get('source_checkpoints_unchanged') or not all(data['source_checkpoints_unchanged'].values()):
        raise ValueError('Expected completed frozen evaluation with verified sources')
    for field in ['temperature','max_plies','base_time','increment']:
        if manifest[field]!=cfg[field]:raise ValueError('Population/evaluation protocol differs: '+field)
    if manifest['games_per_pair']!=cfg['games_per_pair']:
        raise ValueError('Use the same per-pair game budget; no outcome-dependent truncation')
    roster=manifest['roster'];mapping={};hashes={}
    if len({r['label'] for r in roster})!=len(roster):raise ValueError('Repeated evaluation label')
    for entry in roster:
        snapshot=path.parent/entry['snapshot']
        if sha(snapshot)!=entry['snapshot_sha256']:raise ValueError('Evaluation snapshot changed')
        saved=torch.load(snapshot,map_location='cpu',weights_only=True)
        weights=policy_weights(saved);weights['inference_temperature']=cfg['temperature']
        digest=weights_digest(weights)
        members=[m for m in population.state['members'] if m.get('weights_digest')==digest]
        if len(members)!=1:raise ValueError('Missing or ambiguous population snapshot: '+entry['label'])
        mapping[entry['label']]=members[0]['id'];hashes[entry['label']]=entry['snapshot_sha256']
    if len(set(mapping.values()))!=len(mapping):raise ValueError('Duplicate playing entries in imported roster')
    expected={frozenset(x) for x in itertools.combinations(mapping,2)}
    matches=data['matches']
    if len(matches)!=len(expected) or {frozenset([m['a'],m['b']]) for m in matches}!=expected:
        raise ValueError('Incomplete or repeated round-robin pairs')
    prepared={}
    for match in matches:
        a,b=match['a'],match['b'];records=match['game_results'];budget=cfg['games_per_pair']
        if match['games']!=budget or len(records)!=budget or match['failures']!=0:
            raise ValueError('Incomplete/failed matchup')
        if len({(g['seed'],g['index']) for g in records})!=budget:
            raise ValueError('Duplicate game records')
        if set(g['seed'] for g in records)!=set(manifest['seeds']):raise ValueError('Wrong evaluation seeds')
        for seed in manifest['seeds']:
            gs=[g for g in records if g['seed']==seed]
            if len(gs)!=budget//len(manifest['seeds']) or sum(g['white']==a for g in gs)!=len(gs)//2:
                raise ValueError('Unbalanced evaluation seed/color block')
        left,right=sorted([mapping[a],mapping[b]]);key=left+'|'+right
        pair=dict(left=left,right=right,games=budget,wins=0,losses=0,draws=0,
                  by_color={c:dict(wins=0,losses=0,draws=0) for c in ['white','black']},
                  reasons={},plies=0,results=[],imported_from=dict(results_sha256=before,pair_labels=[a,b],snapshot_sha256={a:hashes[a],b:hashes[b]},seeds=manifest['seeds']))
        recounted={label:Counter(wins=0,losses=0,draws=0) for label in [a,b]}
        for game in records:
            if {game['white'],game['black']}!={a,b} or game['result'] not in ['1-0','0-1','1/2-1/2']:
                raise ValueError('Malformed game identity/outcome')
            if not isinstance(game['plies'],int) or not 0<=game['plies']<=cfg['max_plies']:
                raise ValueError('Invalid game length')
            if not isinstance(game['reason'],str):raise ValueError('Missing termination reason')
            for label in [a,b]:recounted[label][outcome(game['result'],game['white']==label)]+=1
            white,black=mapping[game['white']],mapping[game['black']]
            result=outcome(game['result'],white==left);pair[result]+=1
            pair['by_color']['white' if white==left else 'black'][result]+=1
            pair['reasons'][game['reason']]=pair['reasons'].get(game['reason'],0)+1
            pair['plies']+=game['plies']
            pair['results'].append(dict(white=white,black=black,result=game['result'],reason=game['reason'],plies=game['plies'],seed=game['seed'],source_index=game['index']))
        for label,counts in recounted.items():
            original=match['policies'][label]
            if any(counts[k]!=original[k] for k in counts) or abs((counts['wins']+.5*counts['draws'])/budget-original['score'])>1e-12:
                raise ValueError('Saved summary disagrees with individual games')
        if any(sum(v.values())!=budget//2 for v in pair['by_color'].values()):raise ValueError('Unbalanced pair')
        prepared[key]=pair
    if sha(path)!=before:raise ValueError('Results changed during import')
    for key,pair in prepared.items():
        existing=population.state['pairs'].get(key)
        if existing is not None and existing!=pair:
            raise ValueError('Existing payoff evidence conflicts; refusing to replace or merge it')
    added=sum(key not in population.state['pairs'] for key in prepared)
    # Commit only after every input pair and snapshot validates.
    state=copy.deepcopy(population.state);state['pairs'].update(prepared)
    imports=state.setdefault('imports',[])
    if not any(v['results_sha256']==before for v in imports):
        imports.append(dict(results_source=str(path),results_sha256=before,pairs=len(prepared),games=sum(p['games'] for p in prepared.values()),label_to_member=mapping,protocol=manifest))
    population.state=state;population.save()
    return dict(imported_pairs=added,verified_pairs=len(prepared),verified_games=sum(p['games'] for p in prepared.values()),results_sha256=before)


def write_partial_matrix(population):
    """Explicit nulls for unmeasured matchups; never fabricate zero-payoff ties."""
    members=population.state['members'];n=len(members);matrix=[[None]*n for _ in members];pending=[];complete=0
    for i,m in enumerate(members):
        matrix[i][i]=0.
        for j in range(i+1,n):
            other=members[j];key='|'.join(sorted([m['id'],other['id']]))
            pair=population.state['pairs'].get(key)
            if pair is None or pair['games']<population.state['config']['games_per_pair']:
                pending.append(dict(left=m['id'],right=other['id'],left_name=m['name'],right_name=other['name'],games_needed=population.state['config']['games_per_pair']-(pair['games'] if pair else 0)))
                continue
            value=2*(pair['wins']+.5*pair['draws'])/pair['games']-1
            matrix[i][j]=value if pair['left']==m['id'] else -value;matrix[j][i]=-matrix[i][j];complete+=1
    result=dict(member_ids=[m['id'] for m in members],names=[m.get('display_name',m['name']) for m in members],utility=population.state['config']['utility'],matrix=matrix,complete_pairs=complete,total_pairs=n*(n-1)//2,pending_pairs=pending,additional_games_required=sum(p['games_needed'] for p in pending),status='complete' if not pending else 'incomplete; nulls mean unmeasured')
    atomic_json(population.folder/'payoff-matrix.json',result)
    return result
