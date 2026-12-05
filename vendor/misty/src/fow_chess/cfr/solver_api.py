"""Solver-facing result types shared by the reference and production solvers.

Akshat-owned objects from the Obscuro-parity contract (akshat_improvements.md,
"Shared interface"). Conventions:

* Utilities are zero-sum and expressed from ``players[0]``'s point of view.
* An infoset key is whatever ``node.info_set_id()`` returns (history-based in
  every game here, never a bare board hash).
* ``reach[I]`` is the acting player's own reach probability of infoset I under
  the iterate that produced the result; ``cf_reach[I]`` is the opponent-and-
  chance reach summed over the nodes of I. Zero ``cf_reach`` means the
  iteration produced no regret at I (its regret update is exactly zero).
* ``cfv[I][a]`` is the counterfactual value of action a at I for the acting
  player, weighted by ``cf_reach`` (unnormalised, as in CFR).
* Gadget diagnostics are left for the SubgameSpec owner to define.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Hashable

Action = Hashable
InfosetKey = Hashable
Strategy = dict[InfosetKey, dict[Action, float]]


@dataclass
class SolverState:
    """Per-infoset optimizer state. Separate from any blueprint strategy."""

    regret: dict[InfosetKey, dict[Action, float]] = field(default_factory=dict)
    last_instant_regret: dict[InfosetKey, dict[Action, float]] = field(default_factory=dict)
    strategy_sum: dict[InfosetKey, dict[Action, float]] = field(default_factory=dict)
    iteration: int = 0


@dataclass
class IterationResult:
    last_iterate: Strategy
    average: Strategy
    value: float
    cfv: dict[InfosetKey, dict[Action, float]]
    reach: dict[InfosetKey, float]
    cf_reach: dict[InfosetKey, float]
    iteration: int
    elapsed_s: float
    gadget: dict = field(default_factory=dict)


def eq_iteration_result(eng, elapsed_s: float = 0.0) -> IterationResult:
    """``IterationResult`` of the Rust ``EqEngine``'s last ``equilibrium_pass_cf``.

    Infoset keys are EqEngine infoset ids and actions are its action keys.
    ``last_iterate``, ``cfv``, ``reach`` and ``cf_reach`` cover the infosets a
    player acted at in that pass; ``average`` is the t^2-weighted PCFR+
    average over cf passes. ``value`` is not tracked by the Rust pass (NaN).
    """
    last_iterate, cfv, reach, cf_reach, average = {}, {}, {}, {}, {}
    for iset, (cf_r, own_r, acts) in eng.cf_pass_result().items():
        keys = sorted(acts)
        last_iterate[iset] = {k: acts[k][1] for k in keys}
        cfv[iset] = {k: acts[k][0] for k in keys}
        reach[iset] = own_r
        cf_reach[iset] = cf_r
        average[iset] = dict(zip(keys, eng.average_strategy(iset, keys)))
    return IterationResult(
        last_iterate=last_iterate, average=average, value=float("nan"), cfv=cfv,
        reach=reach, cf_reach=cf_reach, iteration=eng.cf_iteration(), elapsed_s=elapsed_s,
    )
