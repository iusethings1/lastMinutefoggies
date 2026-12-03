"""Paired-color empirical games through the existing referee; resumable per pair."""
import hashlib
import random
import torch
from rl.game import Command, play_game
from rl.policy import load_policy, PolicyAgent
from rl.rollout import outcome


def factories(population, identities, device='cpu'):
    result = []
    for identity in identities:
        member = population.member(identity)
        if member['type'] == 'command':
            result.append((identity, Command(tuple(member['argv']))))
        else:
            model, _ = load_policy(population.folder/member['path'], device=device)
            temperature = population.state['config']['temperature']
            result.append((identity, lambda model=model,t=temperature:PolicyAgent(model,t)))
    return result


def fill(population, device='cpu', expired=lambda:False):
    """Evaluate missing unordered pairs, recording both colors before committing.

    Opponents and inference settings never change while a matrix is estimated.
    A failed game aborts the pair, not a synthetic win. Seeds depend on immutable
    identities and pair number, so interruption does not change later samples.
    """
    population.verify(); cfg = population.state['config']
    ids = [m['id'] for m in population.state['members']]
    for i, first in enumerate(ids):
        for second in ids[i+1:]:
            left, right = sorted([first, second]); key = left+'|'+right
            pair = population.state['pairs'].get(key, dict(left=left,right=right,
                   games=0,wins=0,losses=0,draws=0,by_color={c:dict(wins=0,losses=0,draws=0) for c in ['white','black']},
                   reasons={},plies=0,results=[],device=device,torch_threads=torch.get_num_threads(),torch_version=str(torch.__version__)))
            if pair['games'] >= cfg['games_per_pair']:
                continue
            if expired(): return False
            fs = dict(factories(population, [left,right], device))
            while pair['games'] < cfg['games_per_pair']:
                if expired(): return False
                index = pair['games']//2
                seed = int.from_bytes(hashlib.sha256(f"{cfg['seed']}:{key}:{index}".encode()).digest()[:8], 'big') % (2**31)
                py = random.getstate()
                cuda = list(range(torch.cuda.device_count())) if device == 'cuda' else []
                try:
                    with torch.random.fork_rng(devices=cuda):
                        torch.manual_seed(seed); random.seed(seed)
                        games = []
                        for white in [left,right]:
                            black = right if white == left else left
                            replay = play_game(fs[white],fs[black],max_plies=cfg['max_plies'],base=cfg['base_time'],increment=cfg['increment'],white_name=white,black_name=black)
                            if replay.get('failedSide') or replay['result'] == '*':
                                raise RuntimeError('PSRO bot failure: '+replay['reason'])
                            games.append(dict(white=white,black=black,result=replay['result'],
                                 reason=replay['reason'],plies=len(replay['frames'])-1,seed=seed))
                finally:
                    random.setstate(py)
                # Commit only complete color pairs. On interruption this pair's
                # uncommitted games are replayed using the same seed.
                for game in games:
                    result = outcome(game['result'],game['white']==left)
                    pair[result] += 1;pair['games'] += 1;pair['plies'] += game['plies']
                    pair['by_color']['white' if game['white']==left else 'black'][result] += 1
                    pair['reasons'][game['reason']] = pair['reasons'].get(game['reason'],0)+1
                    pair['results'].append(game)
                population.state['pairs'][key] = pair; population.save()
                print(f"Payoff {population.member(left)['name']} vs {population.member(right)['name']}: {pair['games']}/{cfg['games_per_pair']}",flush=True)
    return True
