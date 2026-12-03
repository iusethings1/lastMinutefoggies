"""Two-ply belief rollouts with separate observation-only policy histories."""
from copy import deepcopy
import time

import chess
import numpy as np
import torch

from referee import FowBoard, observation, outcome, position_key
from rl.rollout import terminal_reward
from starters.shared.boosted_features import BoostedHistory, boosted_planes
from starters.shared.moves import ObservationTracker


def check_time(deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError('Lookahead deadline')


def update_context(context, view, ply):
    tracker, history = context
    tracker.observe(view)
    history.observe(view,ply)


def record(context, move):
    tracker, history = context
    tracker.record_move(move)
    history.record_move(move)


def tokens(context):
    tracker,history=context
    return history.encoded_tokens(tracker.rights)


def reconstruct(history,deadline):
    """Construct each side's private history from a hypothetical legal path."""
    board=FowBoard()
    contexts={side:(ObservationTracker(side),BoostedHistory(side)) for side in (True,False)}
    for ply,uci in enumerate(history):
        check_time(deadline)
        for side,context in contexts.items():
            update_context(context,observation(board,side),ply)
        move=board.parse_uci(uci)
        record(contexts[board.turn],move)
        board.push(move)
    for side,context in contexts.items():
        update_context(context,observation(board,side),len(history))
    return contexts


def terminal_value(board,repetitions,side,ply,draw_value=.1):
    terminal=outcome(board,repetitions)
    if terminal:
        return draw_value if terminal[0]=='1/2-1/2' else terminal_reward(terminal[0],side)
    return draw_value if ply>=1000 else None


@torch.inference_mode()
def estimate(model,states,moves,root_tokens,rng,deadline,worlds=4,temperature=.9,*,leaf_evaluator=None):
    """Sample shared worlds and one observation-conditioned reply per world.

    The sampled board drives the referee only. Policy/value inference receives
    the encoded history of the corresponding side. An optional leaf evaluator
    receives sampled simulation boards and returns centered undiscounted score.
    The inherited critic retains its gamma=.99 and draw=.1 training convention.
    """
    check_time(deadline)
    weights=np.array([s.weight for s in states],dtype=float)
    weights/=weights.sum()
    cumulative=np.cumsum(weights)
    # Shared worlds and reply uniforms reduce Monte Carlo comparison noise.
    indices=np.minimum(np.searchsorted(cumulative,(rng.random()+np.arange(worlds))/worlds),len(states)-1)
    replies=rng.random(worlds)
    draw_value=.1 if leaf_evaluator is None else 0.
    values=np.zeros((worlds,len(moves)))
    branches=[]
    for w,index in enumerate(indices):
        check_time(deadline)
        particle=states[index]
        side=particle.board.turn
        ply=len(particle.history)
        contexts=reconstruct(particle.history,deadline)
        assert tokens(contexts[side])==root_tokens
        for a,move in enumerate(moves):
            check_time(deadline)
            board=particle.board.copy(stack=False)
            counts=particle.repetitions.copy()
            board.push(move)
            counts[position_key(board)]+=1
            value=terminal_value(board,counts,side,ply+1,draw_value)
            if value is not None:
                values[w,a]=value
                continue
            ours,other=deepcopy(contexts[side]),deepcopy(contexts[not side])
            record(ours,move)
            update_context(ours,observation(board,side),ply+1)
            update_context(other,observation(board,not side),ply+1)
            branches.append((w,a,board,counts,side,ply,ours,other))
    leaves=[]
    if branches:
        check_time(deadline)
        reply_logits=model(boosted_planes(torch.tensor([tokens(b[-1]) for b in branches],dtype=torch.uint8)))[0]
        check_time(deadline)
        for logits,(w,a,board,counts,side,ply,ours,other) in zip(reply_logits,branches):
            check_time(deadline)
            candidates=[m for m in other[0].legal_moves() if m.promotion in (None,chess.QUEEN)]
            if not candidates:
                raise ValueError('Nonterminal hypothetical reply has no available moves')
            ids=[m.from_square*64+m.to_square for m in candidates]
            p=(logits[ids].double()/temperature).softmax(0).numpy()
            index=min(int(np.searchsorted(p.cumsum(),replies[w])),len(candidates)-1)
            board.push(candidates[index])
            counts[position_key(board)]+=1
            value=terminal_value(board,counts,side,ply+2,draw_value)
            if value is not None:
                values[w,a]=value
            else:
                update_context(ours,observation(board,side),ply+2)
                leaves.append((w,a,tokens(ours),board))
    if leaves:
        check_time(deadline)
        encoded=torch.tensor([x[2] for x in leaves],dtype=torch.uint8)
        if leaf_evaluator is None:
            leaf=.99*model(boosted_planes(encoded))[1].flatten()
        else:
            leaf=leaf_evaluator(encoded,[x[3] for x in leaves])
        check_time(deadline)
        for value,(w,a,_,_) in zip(leaf,leaves):
            values[w,a]=float(value)
    check_time(deadline)
    return values.mean(0)
