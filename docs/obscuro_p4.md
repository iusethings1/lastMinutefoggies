# P4 reference gifts and Resolve

Updated December 4, 2026. **P4 standalone reference gate passed after independent
child semantic review.** Native solver parity and playing strength remain
unverified. No production Misty behavior was changed.

Implementation: [`analysis/obscuro_resolve.py`](../analysis/obscuro_resolve.py).
Regressions: [`analysis/test_obscuro_resolve.py`](../analysis/test_obscuro_resolve.py).
The primary reference is [the local paper](papers/obscuro_paper.pdf), C.1–C.3
and Figure 9, with [P3's saved-profile evaluation](obscuro_p3.md).

## Implemented semantics

- `estimated_reach_gift(old_snapshot, histories)` reconstructs ancestor
  opponent infoset/action pairs from the old forest's actual parent paths.
  It sums each positive `action_cfv_us - infoset_cfv_us` separately, without
  substituting conditional values or a best response. Inconsistent remembered
  opponent action sequences across supplied histories fail explicitly.
- `retained_root_groups(old_snapshot, frontier)` preserves complete opponent
  root infosets, derives their within-infoset chance probabilities from chance
  times our reach, and computes `alternate_us = conditional_us - gift_us`.
  Opponent exit utility is its negative. Partial infosets, overlapping roots,
  and zero counterfactual normalizers are rejected rather than silently repaired.
- `new_root_alternate_us(leaf_us, previous_expected_us)` implements the C.1
  minimum in our utility convention. `previous_expected_us=None` explicitly
  requires a separate first-turn construction; it is not a constant blueprint.
- `resolve_distribution(groups)` uses the **common opponent sequence reach**
  of each root infoset, not member count or arbitrary root chance weight:
  `alpha(J)=.5*(y(J)/sum(y)+1/m)`. When every sequence reach is zero, uniform
  alpha is returned with an explicit fallback reason.
- `SharedContinuation` holds one immutable old snapshot and root grouping;
  `ResolveGadget` is an explicit chance → opponent play/exit → conditional
  continuation game. It is solved with P1's independent exact normal-form
  oracle, not by ranking original chess moves or action means.
- Continuation information keys use only the original player/infoset identity,
  not the selected root/history. Our strategy therefore does not learn hidden
  root selection. Opponent gadget choices are separate per root infoset, and
  the retained opponent continuation partitions preserve its recall.

## Verification evidence

The 24 P4 tests pass with the prior 74 P1–P3 tests: **98 total**, under
CPython 3.9 and CPython 3.13 with `-S`. No test is skipped or expected-failing
in the cumulative reference runner. The child reviewer independently reran
both runtimes and found no remaining actionable correctness issue within the
documented domain after the fixes below. Semantic review is separate from
the cumulative test runner's result.

Review found a direct-constructor aliasing defect in gift metadata: a caller's
mutable term list could change the gift trace after capture. `ReachGift` now
copies immutable terms and `GiftTerm` canonicalizes/validates its exact numeric
fields. A mutation regression covers both the list and mutable numeric-like
input. Review also strengthened the within-infoset weighting fixture to vary
our realization reach, not just chance, so the `.2/.3 → .4/.6` evidence below
checks the actual counterfactual factor. The reviewed reference gate passes;
none of this certifies native behavior.

| Check | Result |
| --- | --- |
| F08 CFV/gift signs | Old opponent CF normalizer .5, base CFV .1 and chosen-action CFV .4 give gift .3; later conditional .6 gives alternate .3 to us and −.3 opponent exit |
| Positive parts | A positive .5 ancestor advantage followed by a negative advantage yields gift .5, rather than clipping only the final sum |
| F09 historical root reach | Old modeled opponent choice .9/.1 produces root alpha .7/.3 |
| F09 multi-history conditioning | One opponent root infoset with chance/other-player weights .2/.3 normalizes within that infoset to .4/.6; it is not split into two root decisions |
| F10 new singleton | Leaf .7 and previous .2 gives .2; leaf −.4 gives −.4; missing previous value is explicitly unsupported |
| Explicit Resolve equilibrium | A two-root example requires a shared 1/2–1/2 continuation mix to obtain zero truncated-margin loss; either pure row is exploitable |
| Information leak counterexample | Correct shared continuation has toy value 0; deliberately cloning our infoset by hidden root incorrectly raises it to 1 |
| Opponent recall | A multi-history root retains one shared later opponent continuation policy, not one policy per sampled hidden history |
| Immutable source | Solving both views leaves the saved profile/fingerprint unchanged; the same `SharedContinuation` can be reused by identity |

The Resolve full-game payoff includes the alpha-weighted alternate-value
constant. `ResolveSolution.margin_objective_us` subtracts that constant, so
its objective can be compared with the paper's negative-truncated margin
formulation. Zero normal-form Nash gap certifies each tiny gadget solve; it
does not give a full-game KLUSS safety guarantee.

## P5 API handoff

Use `build_retained_resolve(old_snapshot, frontier)` for automatic retained
value/gift grouping. For independently specified root arithmetic fixtures,
construct explicit `RootGroup` records with a descriptive `provenance`, then
`SharedContinuation(snapshot, groups)` and `ResolveGadget(continuation)`.

Each `RootGroup` exposes `infoset`, `histories`, conditional `chance`,
`alternate_us`, `opponent_sequence_reach`, provenance and optional gift details.
`SharedContinuation.group_game(group, shift_us=...)` creates a reference payoff
view of that group's continuation. P5 can use `shift_us=-group.alternate_us`
for Maxmargin, preserving the `continuation_infoset(player, infoset)` keys.
Both root gadgets should hold the same immutable continuation object rather
than independent policies/trees. Do not reinterpret a greedy worst-world
action ranking as the Maxmargin root regret minimizer.

`ResolveGadget.oracle_game()` produces the explicit extensive-form game;
`.solve()` returns normal form, exact equilibrium and normalized margin
objective. The solved opponent normal-form plans contain `('resolve-enter', J)`
and original continuation keys. P5 can read policies from these exact tiny-game
solutions when testing root mixtures, but this is not a native PCFR+ iterate.

## Supported domain and remaining work

- Root infosets are antichain frontiers with P3-valid stage-distinguished private
  histories. Historical `y(J)` and ancestor gifts come from the **old** snapshot
  containing the relevant paths/root layers. Private-history tokens alone do
  not reconstruct omitted pre-root strategy probabilities.
- Zero CF reach has an undefined conditional value: retained automatic
  construction raises `UndefinedBlueprintValue`. A separately justified live
  fallback is not implemented. All-zero opponent sequence reach only affects
  alpha and has a named uniform fallback; the two zero-reach cases differ.
- New-root alternate arithmetic exists, but live sampling, evaluator-backed
  node insertion, first-turn initialization and a complete retained-plus-new
  production tree remain integration work. Explicit fixture groups do not
  certify their provenance as historical blueprint values.
- P1's normal-form bounds still apply: at most 256 pure plans per player for
  conversion, 12 normal-form actions per player for solving, and 100,000
  candidate vertices per primal/dual solve. Realistic trees and Kuhn poker are
  not claimed solved by this module.
- Maxmargin, continuous switching and commit selection belong to P5/P6.
  Regret minimizers, partial pruning, concurrent mutation, native integration,
  and actual chess benefit remain outside this exact reference.

Run:

```bash
python -S analysis/obscuro_reference_checks.py --through P4
```

Logs and source identities for the reviewed code are saved locally under
`out/experiments/obscuro-p4-reference-20261204/` (ignored by Git).
