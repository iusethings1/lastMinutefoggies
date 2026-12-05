# P7 native explicit-game integration

December 4, 2026. This bounded adapter compiles real extensive-form games and
the paper's shared continuation into the Rust solver. It does not claim that
passing tiny games demonstrates full live-chess reproduction or stronger play.

## Interfaces

[`NativeGame`](../analysis/obscuro_native_adapter.py) accepts an explicit
`Terminal`/`Decision`/`Chance` tree. `NativeGame(game, seed=0)` creates a fresh
`EqEngine`, interns canonical `(player, infoset)` identities, compiles chance
with `add_chance_node`, and maps action labels consistently across members of
the same infoset. Hidden root identity is never added to the infoset key.
`games=(...)` compiles multiple roots into the same optimizer. `pass_player`
accepts explicit per-root counterfactual weights; `step` alternates players;
`run(n)`, `value()` and `behavioral_policy()` expose actual native results.
An optional `initial_policy` seeds explicitly declared initial behavior once per
canonical infoset, with a zero predictor and zero visits. Initialization after
any pass is rejected; it never restores historical optimizer accumulators.
`metrics()` uses the independent tiny normal-form oracle to calculate best
responses and the Nash gap of that behavioral profile.

`NativeGadgetSearch(shared, seed=0)` consumes P4's immutable `SharedContinuation`.
It compiles **one** continuation optimizer, with one native chance root per
opponent root group. Only descendants of these roots are loaded. Old historical
ancestors and unrelated components are absent, and optimizer regrets start
fresh. The old snapshot remains immutable and separate from current policies.

`.step()` returns a P5 `SearchStep`; `.controller` is the actual `GadgetSearch`
that owns those receipts. `.current_policy()` exports current native policies
using the original `(player, infoset)` keys. The caller supplies every step's
wall-clock completion timestamp to P6's `TimedStep`/`commit_last`, with the
actual current infoset/history subset when the shared frontier is broader.

## Solver iteration and root minimizers

Figure 10 first runs alternating CFR iterations on the common tree, then updates
Resolve's separate binary root minimizers and computes the continuous root
policy. The adapter implements the same split:

1. Read Resolve's binary enter policies and Maxmargin's root-choice policy.
   Apply the exact P5 blend, retaining its absolute, possibly subunit mass.
2. Native `equilibrium_pass_frozen(..., traverser_white=True, ...)` uses those
   blended root weights for our player. Native within-group chance is included.
3. Native `equilibrium_pass_frozen(..., traverser_white=False, ...)` uses unit
   group weights: the opponent's own root choice is excluded from its own CF
   reach. Within-group chance and our continuation reach remain included.
4. The returned pre-update opponent values, plus the group's alternate value,
   form opponent margin utilities. Maxmargin's root minimizer uses that vector;
   each Resolve binary minimizer uses `(exit=0, play=margin)`.
5. Export the new root policies and the post-update native continuation behavior
   into one context-validated P5 receipt.

The small Python root minimizers use predictive regret matching plus, the same
`[cumulative_regret + last_regret]+` predictor as native PCFR+. They are learned
optimizers, not oracle-optimal root probabilities, greedy worst-world weights,
threshold switches or fixed policies. Both gadgets use one continuation state.

Native floating simplex outputs are captured as exact decimal fractions and
normalized only to repair floating representation of a probability distribution.
Malformed, negative, nonfinite or materially nonunit outputs fail. This never
normalizes continuous gadget weights, introduces a near-endpoint threshold or
converts the saved blueprint into current output.

## Verification and limits

Run the actual native suite with the newly built runtime, never the frozen P0
binary:

```sh
PYTHONPATH="$PWD/vendor/misty/src:$PWD" out/experiments/obscuro-native-integration-20261204/runtime/bin/python -m unittest analysis.test_obscuro_native_adapter -v
```

The checks cover a shared-information zero-sum game, asymmetric equilibrium and
independent best responses, hidden interior chance, reordered action labels,
fresh optimizer isolation, canonical root sharing and scoped construction,
learned nonuniform Maxmargin root policies, value-driven Resolve activation,
opponent continuation policy under conditional chance, and an actual native
iteration → P5 receipt → P6 proposal/commit chain. Missing chance/frozen-pass APIs
raise an error rather than silently skipping tests.

Initial actual-native gate: **14 tests passed**, zero skips/failures/errors, on
the freshly built CPython 3.13 runtime. The asymmetric 4,000-iteration native
profile and native-plus-root-minimizer Maxmargin profile each have independent
oracle Nash gap below `.04`; the latter has margin value within `.02` of `1.5`.
The unchanged matching-pennies symmetric fixture has exact zero gap. These are
bounded convergence checks with explicit tolerances, not universal convergence
or strength proofs. Evidence and source/native SHA-256 receipts are in
`out/experiments/obscuro-native-integration-20261204/adapter-tests.log` and
`adapter-receipt.json`. Independent semantic review is tracked by the parent
stage ledger, separately from this executable test gate.

This adapter uses full-width bounded trees and Python-owned explicit identities.
It does not implement concurrent GT-CFR growth, efficient native carryover,
an unbounded exact belief store, Stockfish normalization validation, or scored
chess experiments. Those require their own live integrations and evidence.
