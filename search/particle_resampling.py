"""Systematic sampling with an optional importance-corrected king proposal."""
from bisect import bisect_right
from collections import Counter
from itertools import accumulate
import math

from search.belief import BeliefState


def systematic_particles(states, cap, rng, enemy, king_prior=None):
    if len(states) <= cap:
        return states
    if king_prior is not None and (len(king_prior) != 64 or
                                   any(not math.isfinite(x) or x < 0 for x in king_prior)):
        raise ValueError('Expected 64 finite, nonnegative king weights')
    kings = [state.board.king(enemy) for state in states]
    if any(square is None for square in kings):
        raise ValueError('Nonterminal particles must retain the opponent king')
    indices = sorted(range(len(states)),key=kings.__getitem__)
    total = math.fsum(state.weight for state in states)
    target = [states[i].weight / total for i in indices]
    proposal = target.copy()
    if king_prior is not None:
        mass = Counter()
        for i,p in zip(indices,target):
            mass[kings[i]] += p
        learned_mass = math.fsum(king_prior[square] for square in mass)
        if learned_mass > 0:
            proposal = [p*(.5+.5*king_prior[kings[i]]/(learned_mass*mass[kings[i]]))
                        for i,p in zip(indices,target)]
    cumulative = list(accumulate(proposal))
    step = cumulative[-1] / cap
    offset = rng.random()*step
    draws = Counter(min(bisect_right(cumulative,offset+j*step),len(indices)-1) for j in range(cap))
    corrected = {j:count*target[j]/proposal[j] for j,count in draws.items()}
    normalization = math.fsum(corrected.values())
    return [BeliefState(states[indices[j]].board,states[indices[j]].repetitions,
                        weight/normalization,states[indices[j]].history) for j,weight in corrected.items()]
