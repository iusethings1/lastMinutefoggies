# Independent native prerequisite review

**Historical baseline audit:** the observations below concern the frozen P0
binary. Subsequent native fixes, new-build gates and experimental chess wiring
are recorded in [the December 4 integration report](obscuro_p7_integration.md).
The original two demonstrated native failures now pass in that corrected build;
this audit is preserved rather than rewriting its measured outputs.

Reviewed December 4, 2026. This is a prerequisite audit for P7, not a P7 launch
or a claim that the reference stages have passed their later gates. The existing
production backend is not yet demonstrated to implement the reference game and
iteration semantics. Several representation gaps can, however, be bridged by a
Python adapter using APIs that already exist; they do not require waiting for
particular method names from another contributor.

## Evidence and limits

I read the project instructions, onboarding/Misty development skills,
[native readiness inventory](obscuro_native_readiness.md),
[P0 audit](obscuro_parity.md), manifest and relevant native/Python source. All
182 `source_hashes` entries still match the frozen P0 manifest. The loaded
extension also matches its `native_sha256`. No baseline suite was rerun, frozen
evidence changed, native code compiled, engine settings changed, scored game
played, or training launched.

The checks below used the existing P0 Python runtime, vendored `PYTHONPATH`,
and tiny in-memory `EqEngine` instances with `random.Random(1204)` state. The
counterexamples are now executable opt-in regression gates as documented below;
they are not strength measurements. Paths below are relative to the
checkout; native line references are in `vendor/misty/fow_rust/src/lib.rs`.

## Capability assessment

| Capability | Current production path | Adapter feasibility and remaining requirement |
| --- | --- | --- |
| Canonical private history and both players' infosets | **Partial.** Internal observation hashes exist, but `node_infoset` exposes only the active player's dense index. Fresh FEN roots use history zero. | A Python-owned expansion ledger can retain observation/action histories, canonical IDs and remaps. `expand_node` returns both players' observation-key components; `add_node` accepts caller-owned infoset IDs. Demonstrate F03 across turns and retained histories. Export naming alone is not a blocker. |
| KLUSS scope changes the solved game | **Fail for the existing mask.** It constrains selection, not regret traversal. | Construct the reference active tree externally and load only that game through `add_node`/`link_children`; boundary leaves need the reference values. This can bridge scope correctness, with copying/runtime costs. Reusing the existing full tree with only `set_kluss_keep_from` cannot. |
| Frozen-profile values and CFVs | **Partial.** Read-only current-profile evaluation already exists. Visit averages at the Python solution readout are different quantities. | Export policy with `current_strategy`, freeze it, and compute reference reaches/CFVs from owned topology and root weights. `root_node_values`/`root_child_values` are useful value queries, not complete weighted CFV exports. Test signs, reach conventions and invariance explicitly. |
| Paper iteration/update aggregation | **Fail on the bounded shared-infoset example below.** Updates occur during each root traversal. Full-width opponent traversal does not freeze all contributions before the shared infoset update. | An adapter cannot repair the result of calling this unchanged iteration. Replace/repair the iteration, or implement the reference update outside it. Carrying the same values under new API names is insufficient. |
| Reuse resets optimizer state separately from blueprint/structure | **Partial.** Fresh reset is available; existing carryover preserves optimizer state. | Rebuild a fresh scoped engine and retain the blueprint separately. This gives a correctness route now. An efficient keep-structure/reset-optimizer operation remains absent; prove reference reuse semantics before optimizing. |
| Full Resolve/Maxmargin games and continuous mixture | **Partial helpers; unverified end-to-end.** Per-world gadget weights and an optional hard switch exist. | Explicit root partitions, gift/objective construction, correct root optimizers, shared continuation policies, and unnormalized mixture weights must be integrated and tested against reference outputs. A Python-constructed root game is possible in principle, but it inherits the solver defect until that is fixed. |
| Root output reaches final action selection | **Fail as an existing reproduction path.** Current auto regime uses value gaps and subsequent guards can change the selected move. | Wire actual root-game output to the P6 selector and protocol legality handling, with an explicit reproduction path and corresponding tests. This is integration work, not necessarily a new native primitive. |
| Exact belief/resource status | **Partial.** Native uncapped enumeration is possible, but the course adapter requires an integer cap and does not establish exactness/completeness status. | Add explicit exact/approximate/error status and retained-root sampling interfaces; verify production use. A cap of a very large integer is not an exactness proof. |
| Evaluator fidelity | **Partial/unknown beyond the checked source behavior.** Parent MultiPV depth-one evaluation is present and is consistent with paper C.5 in principle. | Pin SF14 and normalization, check the cited ZS21 mapping and FoW-only fallback behavior. Do not classify UCI depth one itself as a paper discrepancy. |

Relevant implementation points: native history fields/hash rolling at
`:2150–2186`, interning/custom nodes at `:2836–2844`, fresh roots at `:2880–2930`,
node identity at `:2944`, scope at `:3045–3111`, child topology at `:3139`, value
queries at `:3151` and `:3581`, observation-bearing expansion at `:3273`, linking
at `:3407`, policy export at `:3627`, reset methods at `:2635–2710`, and uncapped
belief control at `:4303`. The canonical-history ledger would be new adapter
work; it is not already delivered by those APIs. Whether own action identity is
recoverable from the current observation transition must be tested rather than
assumed from the hash's name.

## Executable native gate results

The separately invoked module
[`analysis/test_obscuro_native_parity.py`](../analysis/test_obscuro_native_parity.py)
imports and health-checks the native extension in `setUpClass`. A missing or
incompatible runtime raises an error. There are no skips or `expectedFailure`
annotations, and this module is intentionally outside the strict P1–P6
standalone reference runner. From the checkout root, the exact command was:

```sh
PYTHONPATH="$PWD/vendor/misty/src:$PWD" out/experiments/obscuro-p0-20261203/runtime/bin/python -m unittest analysis.test_obscuro_native_parity -v > out/experiments/obscuro-native-gate-20261204/native-parity.log 2>&1
```

Result: **4 tests run, 2 passed, 2 failed, 0 errors**, exit status 1. Shared-infoset
aggregate/root-order invariance failed with policies `[[0.2, 0.8], [0.8, 0.2]]`
instead of two uniform policies. KLUSS exclusion failed with visits `[2, 2]`
instead of `[0, 0]`. Read-only current-profile values/no regret mutation and clean
tree/optimizer reset passed. These are real current-native gate failures, not
regressions in the standalone reference implementation.

The fresh output identity contains the
[full log](../out/experiments/obscuro-native-gate-20261204/native-parity.log) and
[hash receipt](../out/experiments/obscuro-native-gate-20261204/receipt.json), recording
the exact command, runtime, test/native/source/log SHA-256 values and P0 manifest
identity checks. All 182 frozen source entries and the native binary still match
P0. No original P0 evidence was overwritten. The scope test exercises the existing
production mask-plus-pass API; a fresh adapter-built scoped tree can bypass that
mask defect. The test is not a theorem that every adapter must fail.

## Bounded checks and mathematical implications

**Shared-infoset aggregation.** I constructed two White decision roots sharing
infoset 0 and actions 10/11. Their leaf payoffs were respectively `[1, -1]` and
`[-1, 1]`. Both roots initially use uniform policy. With equal root weights,
the independently computed action advantages sum to `[0, 0]`; one update of
the shared minimizer under that frozen profile should retain the uniform policy.

One `equilibrium_pass_with(roots, True, True)` instead produced:

| Root order | Cumulative regrets | Predicted current policy | Read-only values of the original two roots |
| --- | --- | --- | --- |
| First, second | `[1, 2]` | `[0.2, 0.8]` | `[-0.6, 0.6]` |
| Second, first | `[2, 1]` | `[0.8, 0.2]` | `[0.6, -0.6]` |

`eq_traverse` (`:2365–2470`) updates shared regrets and `last_regret` after each
node, and `equilibrium_pass_with` (`:3434`) visits roots sequentially. It also
passes a constant world weight down the subtree rather than explicitly
accumulating opponent/chance reach for a frozen-profile infoset contribution.
The counterexample establishes a mismatch with aggregate reference updates; it
does not by itself establish nonconvergence or a playing-strength regression.
Alternating player updates are a separate scheduling choice from updating a
single shared infoset once per contributing history.

**Scope.** Starting from the normal chess initial FEN, I expanded the first
native child six times without an evaluator. The chain was
`[0, 1, 21, 41, 61, 80, 105]`. With `set_kluss_keep_from([0], 2)`, expanded nodes
61 and 80 were excluded from the keep set. Nevertheless, a full-CFV equilibrium
pass increased both corresponding infoset visit counts from 0 to 2. This
confirms the source distinction: a selection mask does not remove solver
contributions. A correctly constructed smaller active tree can do so.

**Values.** The values in the aggregation table equal the expected values under
the final exported policies. Querying them left regrets unchanged. Thus the
claim that only PUCT means are available would be incorrect. However,
`eq_eval` (`:2561`) returns a stored nonterminal leaf value without converting
its perspective. Query in the perspective used to seed those leaves and apply
an explicit zero-sum sign conversion when appropriate; arbitrary opponent-POV
calls do not automatically convert the stored leaves. Mixed terminal/leaf sign
tests are needed. The Python production readout around
`cfr/gt_cfr.py:2100` uses `value_sum/visit_count`, which must not be relabeled as
coherent current-profile CFVs.

**Reset.** After the first-order aggregation example, `reset_for_carryover`
retained six nodes and regrets `[1, 2]`; `reset_tree_keep_infosets` removed all
nodes but retained `[1, 2]`; `reset_tree` removed nodes and reset regrets to
`[0, 0]`. Fresh-engine/fresh-tree integration is feasible now. None of the first
two operations implements a clean optimizer reset while retaining structure.

## Evaluator correction

The checked-in paper's Appendix C.5 explicitly says to run **Stockfish 14 in
MultiPV mode at depth one on the expanded parent**, evaluating its children in
one call, then clamp as in ZS21. Requiring a distinct static-neural API instead
would misstate the paper. The present `cfr/leaf_eval_stockfish.py:334–396` does
the parent MultiPV call on standard-chess legal moves and normalizes scores via
`tanh(cp / scale)` (`:108–123`), with default scale 500 in `cfr/leaf_eval.py:27`.
The lean client has a depth override, so reproducible settings must pin it.

`_rust_expand_and_seed` (`cfr/gt_cfr.py:1271–1305`) uses terminal values first,
parent MultiPV values where available, and material fallback for other FoW
children or invalid search positions. These adaptations and the exact cited
normalization still need explicit verification; this audit did not obtain the
ZS21 source or run a Stockfish subprocess. The initial best-child seeding is
also consistent with C.5 in principle, but later expansion/reinitialization
behavior needs reference tests before a full parity claim.

## Minimum integration work

1. Build a thin reference adapter owning canonical histories, both-player
   partitions, scoped topology, blueprint data and immutable policies. Start
   with fresh engines so reset semantics are unambiguous. Compare it against
   F03/F04/F05 and excluded-component invariance.
2. Correct the solver's infoset aggregation and counterfactual weighting under
   a documented iteration schedule. Promote the root-order example above and
   nontrivial chance/opponent-reach cases to persistent native regressions;
   compare F16 and reference intermediate updates, not just final action names.
3. Integrate the reference root games and actual continuous output, then wire
   the P6 commit path. Verify shared continuation policies, signs, unnormalized
   weights, legality and policy overrides end to end. Fresh rebuilds can precede
   efficient native reuse/export APIs.
4. Add exactness/resource status at the live adapter and verify evaluator
   identity/normalization/fallback behavior. Preserve and diagnose the two P0
   upstream failures rather than regenerate their expected outputs.

After those gates pass, measure runtime/memory separately and run the authorized
balanced strength comparison under a new experiment identity. Reference
correctness, exercised native integration, useful runtime and stronger play are
four different conclusions. This review establishes neither a need for partner
approval nor a need to postpone independent reference work.
