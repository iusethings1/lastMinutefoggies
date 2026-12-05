# P6 reference last-iterate purification and commit

December 4, 2026. Reference implementation delivered; recursive independent
semantic review and final cumulative gate evidence are recorded below. This
does not certify native Misty, actual live proposal/commit wiring or strength.

Implementation: [`analysis/obscuro_commit.py`](../analysis/obscuro_commit.py).
Regressions: [`analysis/test_obscuro_commit.py`](../analysis/test_obscuro_commit.py).
Primary evidence: [checked-in paper](papers/obscuro_paper.pdf), C.7/C.8 and
Figure 8, alongside [P5's receipt and shared-policy contract](obscuro_p5.md).

## Semantics and explicit interpretations

The only raw action policy used is the current behavioral root policy from
the **last controller-owned `SearchStep.policy`**. The saved blueprint and
average iterate are not substitutes. The shared frontier must be our one
current infoset with consistent action identities. Future continuation
infosets cannot be passed as the current root.

C.8 allows mixing only in Maxmargin and otherwise chooses the top action.
Figure 8's line 13 has the Maxmargin/Resolve comment reversed relative to the
root endpoints in Figure 10; its sampling line names the original policy
after constructing the purified policy. This implementation follows C.8 and
Figure 10: **exact `pmax == 0` permits mixing**, while Resolve (`pmax == 1`)
and all intermediate blends deterministically choose the top action. Sampling
uses the purified distribution. This conservative treatment of intermediate
blends is explicit; no epsilon or action-value-gap heuristic is applied.

Every iteration in the controller's history must have an elapsed wall-clock
timestamp in **seconds**, supplied as an integer or exact `Fraction`. Tests
inject these values rather than sleeping. Completion timestamps strictly
greater than `budget_seconds / 2` form the checked window; timestamps equal
to the cutoff are excluded. This is the explicit reference boundary convention
for the paper's `t > T_half`; an actual solver must record clocks at the same
policy-publication boundary. Equal timestamps are allowed when clock
resolution cannot distinguish ordered iterations. Timestamps must be
nondecreasing, nonnegative and within the declared budget. The caller is
responsible for actually measuring elapsed wall time; numbers cannot prove
their own clock provenance. Changing the declared budget changes the cutoff.

A non-top action is stable only when strictly positive at **every** sample
in that window. Reappearance after zero fails stability. A late positive
action with an earlier post-half zero fails stability. With no post-half
samples, no non-top action is certified stable, so commit is deterministic.
Support is exact: a zero probability is absent; a tiny positive probability
is present. The top action is always retained even if unstable.

Rank by decreasing final probability, then lexicographic action identity for
exact ties. Filter for stability first, retain the top and at most two other
stable actions, and transfer all excluded probability mass to the top. No
renormalization redistributes it among the survivors. Explicit zero entries
remain in the traced probability vector. Current action coverage is fixed by
the game; a newly introduced action identity requires a new search context.

## API and receipts

```python
from fractions import Fraction
from analysis.obscuro_commit import TimedStep, commit_last

# Record a timestamp for EVERY controller step as it is published.
timed.append(TimedStep(step, Fraction(elapsed_nanoseconds, 1_000_000_000)))
trace = commit_last(
    search, search.continuation, current_infoset, timed,
    budget_seconds=Fraction(5), legal_actions=observed_legal_actions, seed=42,
)
move = trace.committed
```

The shared object must be the controller's actual object and its game
fingerprint must still match. `TimedStep` receipts must reference each
controller-owned step **by identity**, in exact recorded order and with the
last step included. Standalone equal copies, old prefixes, another controller's
receipts (even from an identical game), and another shared context are rejected.
Policies are immutable copied records; the old saved blueprint remains intact.

`CommitTrace` includes the game and current-policy IDs, last iteration, root
infoset, endpoint/mode and exact pmax, budget/cutoff seconds, post-half
iterations, raw policy, stable/top/excluded actions, purified policy, legal
actions, seed, proposal and committed move. Both move fields are identical.
There is no override callback, handcrafted veto, fallback or resampling.
Positive purified support must be legal **before** sampling; otherwise the
reference fails visibly. Illegal actions with zero purified mass cannot be
sampled. Exact rational integer tickets and a local seeded RNG avoid float
cutoff rounding and global random-state dependence.

The controller and trace are reference data structures, not tamper-resistant
security receipts or proof of correct native solver learning. The private
Python object internals are not a security boundary. The trace exposes no
selected hidden root or full referee board.

## Verification and end-to-end scope

26 new tests cover F13–F15 reference semantics: stable-first selection,
mass transfer, ties, top retention, zero/late/reappearing support, missing
post-half samples, wall time versus iteration count, cutoff boundaries,
last-policy versus old blueprint, all exact endpoints, seeded frequencies,
illegal support, invalid probabilities/action sets, clock input validation,
standalone/stale/cross-controller/cross-game receipts and old-policy copies.

The end-to-end tiny game actually invokes P3 private-history retention and
profile evaluation, P4 historical gift/group derivation and exact Resolve,
P5 exact Maxmargin/shared continuation and root transition, then P6 commit.
The two possible opponent histories remain one own infoset; the same 1/2–1/2
behavioral policy is used for both. A root-only equilibrium marginal is valid
because this fixture has no earlier own action prefix. No general mixed-plan
to behavioral-continuation conversion is claimed. All-exit is a valid Resolve
tie response at this zero-margin endpoint; the controller's explicit inputs
are not alleged to be a native PCFR+ trajectory.

Run the strict cumulative gate:

```bash
python -S analysis/obscuro_reference_checks.py --through P6
```

P1–P5 provide 124 previous tests; P6 adds 26, for **150 cumulative tests**.
The final strict gate passes on both CPython 3.9 and 3.13 with `-S`, with
zero failures, errors, skips, expected failures or unexpected successes.
The recursive independent semantic reviewer reran the initial 149 tests on
CPython 3.9 and 3.13 using `-S`, with zero failures, skips or expected failures,
and found no semantic blocker in the supported domain. Review strengthened
the old-blueprint substitution test to use genuinely differing policies and
added the explicit unsupported-frontier regression described below. Final
cumulative results for both runtimes are recorded in
`out/experiments/obscuro-p6-reference-20261204/python39-gate.json` and
`python313-gate.json`, including source hashes. The runner does not itself
assess semantic review.

**Supported-domain limit:** this commit helper requires the entire shared
frontier to be one own infoset. A general P2 KLUSS frontier can also contain
neighboring own infosets outside the actual current infoset; P6 deliberately
rejects that context rather than claiming general KLUSS-to-live-commit
integration. A regression exercises that rejection. An integration contract
must identify the actual current private infoset within the larger frontier
and preserve the distinction between its policy and neighboring policies.

P7 remains open. There is no native CFR/expansion clock capture, no faithful
native regret-update schedule, no enforced native scoped traversal, no live
adapter proposal-to-commit trace and no demonstrated chess benefit. Passing
these reference checks establishes the described tiny-game behavior only.

## Subsequent native integration contract — December 4

The original 150-test receipt above remains historical. The current core has
153 tests: explicit `current_histories` identifies the entire actual private
infoset inside a broader active frontier; partial hidden-world selection fails.
By default a single frontier infoset is still required. An explicit
`allow_final_overrun=True` allows only the last completed pass to cross the
nominal budget, preserving its half-budget cutoff; trace records actual search
elapsed and overrun seconds. Neither option admits receipts from another
controller/game. The [native integration](obscuro_p7_integration.md) exercises
these interfaces in actual finite chess games; its full-paper/strength limits
still apply.
