"""Bounded replay recovery using archived compatible histories."""
from collections import Counter, deque
from copy import copy
import math
import random
import time

from search.belief import BeliefState, CompatibleBelief, TrackingStopped
from search.particle_resampling import systematic_particles


class RecoveringBelief:
    """Keep a small active posterior and retry from larger recent archives.

    Each attempt uses only archived histories, new observations, and previously
    recorded own moves. Recovery supplies a conditional approximation, not an
    unbiased posterior. The total expansion budget includes failed attempts.
    """
    def __init__(self, side, *, cap=64, archive_cap=512, archive_depth=4,
                 max_expansions=20000, seed=0, resampling='multinomial',
                 opponent_prior=None, prior_uniform=0.05):
        if not 0 < cap <= archive_cap or archive_depth < 0:
            raise ValueError('Invalid active or archive cap')
        if resampling not in ('multinomial','systematic','guided'):
            raise ValueError('Unknown resampling method')
        self.core = CompatibleBelief(side,max_states=None,keep_histories=True,
                                    opponent_prior=opponent_prior,prior_uniform=prior_uniform)
        self.cap, self.archive_cap = cap, archive_cap
        self.archive = deque(maxlen=archive_depth)
        self.max_expansions = max_expansions
        self.rng = random.Random(seed)
        self.archive_rng = random.Random(seed ^ 0x5A17)
        self.observations, self.own_moves = [], {}
        self.recoveries = 0
        self.stopped = False
        self.resampling = resampling

    @property
    def states(self):
        return self.core.states

    @property
    def tracker(self):
        return self.core.tracker

    def _sample(self,states,cap,rng):
        if len(states)<=cap:
            return states
        counts = Counter(rng.choices(range(len(states)),weights=[s.weight for s in states],k=cap))
        return [BeliefState(states[i].board,states[i].repetitions,n/cap,states[i].history)
                for i,n in counts.items()]

    def record_move(self,move):
        self.core.record_move(move)
        self.own_moves[self.core.ply]=self.core.pending_move

    def _advance(self,core,view,ply,remaining,deadline):
        if remaining<1:
            raise TrackingStopped('expansion_budget')
        core.max_expansions=remaining
        return core.observe(view,ply,deadline=deadline)

    def observe(self,view,ply,*,deadline=None,king_prior=None):
        if self.stopped:
            raise TrackingStopped('recovery_exhausted')
        if ply!=len(self.observations):
            raise ValueError('Every consecutive observation is required')
        self.observations.append(view)
        started=time.monotonic()
        used=attempts=0
        recovered=False
        try:
            event=self._advance(self.core,view,ply,self.max_expansions,deadline)
            used=self.core.last_expansions
        except TrackingStopped as initial:
            used=self.core.last_expansions
            if str(initial) not in ('particle_depletion','inconsistent_observation'):
                self.stopped=True
                raise
            event=None
            for old_ply,states,tracker in reversed(self.archive):
                if used>=self.max_expansions:
                    break
                attempts+=1
                retry=CompatibleBelief(self.core.side,max_states=None,keep_histories=True,
                                      opponent_prior=self.core.opponent_prior,
                                      prior_uniform=self.core.prior_uniform)
                retry.ply, retry.states, retry.tracker=old_ply,states,copy(tracker)
                retry.approximate=True
                try:
                    for step in range(old_ply+1,ply+1):
                        if step-1 in self.own_moves:
                            retry.record_move(self.own_moves[step-1])
                        if used>=self.max_expansions:
                            raise TrackingStopped('expansion_budget')
                        try:
                            result=self._advance(retry,self.observations[step],step,
                                                 self.max_expansions-used,deadline)
                        finally:
                            used+=retry.last_expansions
                        if step<ply:
                            retry.states=self._sample(retry.states,self.archive_cap,self.archive_rng)
                    event=result
                    self.core=retry
                    recovered=True
                    self.recoveries+=1
                    break
                except TrackingStopped:
                    continue
            if event is None:
                self.stopped=True
                raise TrackingStopped('recovery_exhausted') from initial
        complete=self.core.states
        if self.archive.maxlen and len(complete)>self.cap:
            archived=self._sample(complete,self.archive_cap,self.archive_rng)
            self.archive.append((ply,archived,copy(self.core.tracker)))
        if self.resampling=='multinomial':
            self.core.states=self._sample(complete,self.cap,self.rng)
        else:
            self.core.states=systematic_particles(complete,self.cap,self.rng,not self.core.side,
                                                  king_prior if self.resampling=='guided' else None)
        self.core.approximate |= len(complete)>self.cap
        event.update(states=len(self.states),expansions=used,
                     approximate=self.core.approximate,recovery_attempts=attempts,
                     recovered=recovered,seconds=time.monotonic()-started,
                     effective_sample_size=1/math.fsum(s.weight*s.weight for s in self.states))
        return event
