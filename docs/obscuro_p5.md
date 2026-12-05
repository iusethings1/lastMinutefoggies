# P5 reference Maxmargin and continuous transition

December 4, 2026. **Standalone reference gate passed after recursive child semantic
review.** Native solver parity, live commit wiring and
playing strength remain unverified. No production Misty behavior was changed.

Implementation: [`analysis/obscuro_maxmargin.py`](../analysis/obscuro_maxmargin.py).
Regressions: [`analysis/test_obscuro_maxmargin.py`](../analysis/test_obscuro_maxmargin.py).
Primary references: [local paper](papers/obscuro_paper.pdf), B.2/C.1 and Figure
10; [P4 root groups and continuation](obscuro_p4.md).

## Implemented semantics

`MaxmarginGadget(shared).oracle_game()` constructs an explicit opponent root
choice of infoset `J`, followed by its conditional chance distribution and the
original continuation, with **our** terminal/leaf payoff shifted by
`-alternate_us(J)`. The exact normal-form value is therefore the minimum-margin
objective. This is not a pure-action ranking or one-hot greedy worst-world
substitution. P1's independent exact minimax oracle solves the tiny games.

`ResolveGadget` and `MaxmarginGadget` hold the **same** `SharedContinuation`
object. Continuation infoset keys depend on their original player/infoset, not
on the root/history chosen by the gadget. Opponent root choice is a separate
infoset. Hidden root selection is not revealed to our continuation; a later
opponent policy retains its original information partition and perfect recall.

`blend_root_policies(shared, resolve_enter, maxmargin_policy)` records Figure
10's exact rational blend:

```text
pmax = max_J resolve_enter[J]
w[J] = pmax * alpha[J] * resolve_enter[J]
       + (1-pmax) * maxmargin_policy[J]
```

The weights are **not normalized**. `RootTransition.mass` exposes their actual
sum. Exact `pmax=0` is the Maxmargin endpoint, exact `pmax=1` is the Resolve
endpoint, and intermediate values are explicitly `blend`. No epsilon threshold,
action-value-gap heuristic, or silent rounding substitutes for this status.

Direct receipt construction canonicalizes/copies numeric and list inputs and
checks the formula, coverage, probability ranges and endpoint/mode consistency.
Invalid distributions are rejected, not clamped or renormalized into validity.

## Shared search policy versus saved blueprint

`GadgetSearch(shared)` owns both gadget views and a separate immutable
`ContinuationPolicy` representing the **current behavioral continuation
policy**. Its initial value is copied from active infosets of the old snapshot.
Calling `step` with validated solver-supplied root probabilities produces a
`SearchStep(iteration, transition, policy)` and preserves current policy across
Resolve/Maxmargin/blend changes. An explicit current-policy update is captured
immutably and shared by subsequent steps; it does not rewrite the old blueprint.
Mode changes during the same turn do not recreate the continuation or reset its
policy. No optimizer or cumulative regrets are transferred by this controller.

The controller is bound to a game fingerprint including the old blueprint,
topology/information, root groups, conditional weights, alternate values and
historical sequence reaches. Its public context/policy/history properties are
read-only. A supplied `expected_game_id` mismatch fails; changed game semantics
need a new controller/context rather than silently inheriting prior search
history. Creating a new context preserves the old controller's recorded steps.

This is a **reference transition controller**, not a PCFR+ implementation.
It accepts explicit current root probabilities/behavioral policies. It does not
learn those probabilities, run native iterations, or prove the caller actually
obtained them from a correct native solver. That integration gate remains open.
The two exact gadget solves validate their separate root games; they do not
claim an implemented concurrent/shared regret-optimizer schedule.

## Exact root-policy extraction and provenance

`maxmargin_root_policy(solution, shared)` extracts the adversary's root mix
from its exact mixed pure-plan equilibrium. It verifies the solution's stored
game fingerprint and expected bounded normal form. A solution from another
alternate/objective cannot be accepted merely because the `J` labels match.

`resolve_enter_policy(solution, shared)` extracts each play probability. P4's
solution record has no context-ID field; this helper compares the **complete
expected bounded normal form**, rejecting a stale game with changed payoffs or
information constraints. Structurally identical Resolve games can still share
a valid extracted policy even if unrelated metadata differ; this is objective
equivalence checking, not a provenance claim absent from the P4 record.

These are **root-only marginals**: Maxmargin's root choice and Resolve's
per-`J` play/exit decisions occur before an opponent action prefix in the
constructed game. No arbitrary continuation mixed-plan-to-behavioral conversion
is implemented. Such a conversion would require conditioning on the player's
own earlier sequence; naive unconditional action marginals would be wrong.

## Current verification evidence

26 new P5 regressions pass with P1–P4's 98 tests: **124 cumulative tests**.
Both CPython 3.9 and CPython 3.13 use `-S`, with no third-party dependencies.
The child reviewer independently reran both runtimes with zero skips, expected
failures or errors and found no remaining semantic blocker in the documented
domain after the fixes below. The test runner itself does not assess review.

Review added direct `SearchStep` validation: iteration must be a positive
non-boolean integer and transition/current policy must be typed immutable
records. A regression rejects malformed last-iterate receipts before P6 uses
them. Root's review also identified stale same-label root solutions; the
provenance/equivalence checks above and dedicated regressions now reject changed
alternate/objective games. Receipt validation proves structure/formula, not
origin from a correct native solver. P6 should consume a controller-produced
last step together with that controller's shared context, rather than trusting
an arbitrary standalone receipt as solver evidence.

| Check | Expected result |
| --- | --- |
| Genuine mixed Maxmargin | Opposite-root continuation payoffs require our 1/2–1/2 mix and opponent 1/2–1/2 root mix; neither pure row achieves value 0 |
| Asymmetric root equilibrium | Payoffs `[[3,-1],[-2,2]]` give our 1/2 mix, opponent root probabilities 3/8 and 5/8, value 1/2 |
| Alternate sign | Equal alternate −1/4 shifts the matching-pennies minimum margin to +1/4; alternate +1/4 shifts it to −1/4 |
| No Maxmargin prior | Changing historical root reaches leaves Maxmargin's objective unchanged; the adversary selects `J` |
| Root information leak | Correct shared continuation has value 0; deliberately revealing `J` to our policy wrongly raises it to 1 |
| Conditional chance and recall | A multi-history `J` with 2/5–3/5 chance and one shared later opponent policy has value −1/5 |
| F12 blend | Enter probabilities .2/.6, alpha .7/.3 and Maxmargin .25/.75 give weights **.184/.408**, total **.592** |
| Endpoints and near endpoints | All exit gives exact Maxmargin; maximum entry 1 gives Resolve; an entry of `10^-12` remains a blend |
| Switch reversibility | Resolve→Maxmargin→Resolve keeps the same continuation identity, current policy and old blueprint fingerprint |
| Context/receipt validation | Changed objective/alternates, invalid probabilities, forged modes, normalized blend receipts, invalid policies and caller mutation are detected or isolated |

As in previous stages, exact Nash gaps certify only the supplied tiny games.
P1 normal-form limits remain in force: at most 256 pure plans per player during
conversion, 12 normal-form actions per player during solving and 100,000
candidate vertices per primal/dual solve. The reference rejects unsupported
size rather than pretending to solve a realistic chess game.

## P6 handoff

```python
search = GadgetSearch(shared_continuation)
step = search.step(
    resolve_enter,           # {J: probability of entering at this iteration}
    maxmargin_root_policy,   # {J: adversary root probability}, sums to one
    current_policy=policy,   # optional {(player, original_infoset): {a: p}}
    expected_game_id=search.game_id,
)
```

`step.transition` exposes `game_id`, `alpha`, both root policies, exact `pmax`,
`mode`, unnormalized `weights`, and `mass`. `step.policy.policy_map()` returns
defensive behavioral-policy copies keyed by original `(player, infoset)`;
`.fingerprint()` identifies this current policy separately from the old saved
blueprint. `search.resolve.continuation is search.maxmargin.continuation`.

P6 can use `pmax==0`/`mode=='maxmargin'` as the explicitly chosen safe endpoint
for mixing; intermediate blends are visibly distinct. It must document its
conservative C.8/Figure-8 interpretation, use timestamped stable support and
transfer excluded mass to the top action. Reference proposal-to-commit tracing
must not imply that native post-search guard overrides are disabled.

Run the cumulative reference gate:

```bash
python -S analysis/obscuro_reference_checks.py --through P5
```

Logs/source identities are saved under
`out/experiments/obscuro-p5-reference-20261204/` after final review. Native
integration, regret updates, live clocks and actual playing benefit remain
separate stages, not consequences of these exact reference checks.
