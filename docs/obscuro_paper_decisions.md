# Paper-to-code decisions — December 4, 2026

These resolve specific printed inconsistencies; they are not new algorithms.
The checked-in Obscuro v2 PDF and its cited ZS21 D.1 are the sources.

| Paper point | Reproduction behavior |
| --- | --- |
| C.5 leaves | SF14 parent-position MultiPV, depth1; tanh(cp/600), from ZS21's six-pawn scale. Referee-terminal children use exact win/loss/draw utility before any missing-score handling. |
| Surviving FoW-only castling | Castling out of/through attack can be FoW legal and nonterminal while absent from orthodox SF MultiPV. Evaluate the resulting valid position with the same SF14/depth1/normalization. This is an explicitly counted extra query, not material evaluation. The paper does not specify this orthodox/FoW interface case; this child-query adaptation is not claimed identical to a single parent depth1 search. |
| C.1 / Figure10 root regime | pmax is the maximum Resolve enter probability. pmax=0 is the Maxmargin endpoint; pmax=1 is Resolve; intermediate values use the continuous unnormalized root blend. Figure8's accompanying Resolve comment is reversed. |
| C.8 / Figure8 final sampling | Transfer excluded mass to the highest-probability action and sample pi_play. Figure8's final line naming the unpurified pi contradicts that construction and C.8. |
| Stability and iterate | Use the current last behavioral policy, track every completed solver iteration after half the nominal wall budget, keep top action plus at most two stable actions. No action-value-gap regime heuristic or later veto. |
| C.4 exploration | C=1; half uniform current support, half PUCT argmax of current conditional action value. Expansion visits/selections, not CFR visits, determine the counters. Variance has -1/+1 prior samples; samples accrue when that action is selected, so an unselected action cannot lose exploration variance without a visit. |
| First search | Initialize the approximate blueprint as the known public starting position evaluated as one unexpanded leaf. First-turn new states use min(leaf estimate, evaluated start estimate); the first move uses the same gadgets and purification. The paper gives no numeric initial v*. |
| C.1 previous-search estimate | Raw previous continuation expectation conditional on entry under its actual root weights, never a shifted Maxmargin objective or an invented zero for an undefined current-infoset conditional. This is the documented interpretation of the paper's expected previous-search value. |
| Figure10/11 zero-reach work | Reproduction uses visited-infoset updates and skips zero opponent/chance reach. Akshat's separately exposed cf/cf_pruned diagnostic API retains its zero-update prediction convention; it is not silently substituted for this path. |

No broad test campaign is required for documenting these decisions: existing
root-blend/purification regressions cover the implemented behavior. The evaluator
change has a focused castling case and an actual SF14 query. The five full-game
reliability runs are stored under `out/experiments/obscuro-five-games-20261204`.
