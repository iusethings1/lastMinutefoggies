# Native integration gates after the reference stages

**Historical baseline audit:** the observations below concern the frozen P0
binary. Subsequent native fixes, new-build gates and experimental chess wiring
are recorded in [the December 4 integration report](obscuro_p7_integration.md).
The original two demonstrated native failures now pass in that corrected build;
this audit is preserved rather than rewriting its measured outputs.

This is an implementation-capability inventory, not a partner-approval gate.
Standalone reference work proceeds independently. Before claiming a faithful
native engine or running a strength confirmation, the actual backend must pass
the corresponding reference checks. An adapter can translate representations;
it cannot make absent capabilities correct merely by exposing a new name.

**December 4 qualification:** the [independent native review](obscuro_native_readiness_review.md)
ran bounded in-memory probes and distinguishes missing production wiring from
missing primitives. Generic node/link APIs permit a Python-owned history ledger
and a fresh scoped rebuild; read-only current-profile values already exist.
Optimizer-only reset preserving the tree is an efficiency gap, not an absolute
blocker if rebuilding is acceptable. The existing mask's traversal leak and
root-order update behavior were demonstrated; do not infer all native gaps
merely from missing export names or claim an adapter alone fixes solver math.

Source inspection on December 3, 2026 used the unchanged vendored source
identified by [the P0 manifest](obscuro_p0_manifest.json). These are inspection
findings and existing audit evidence, not newly executed native regressions.

| Integration requirement | Observed backend | Gate still to satisfy |
| --- | --- | --- |
| Stable private history identity and both players' infosets | `fow_rust/src/lib.rs:2836` interns `(player, history_hash)`; fresh roots at `:2915` use history 0; exported `node_infoset` returns only active-player indexing | Export/reconstruct the required private history partitions without conflating boards; demonstrate F03 and multi-turn remaps against the reference |
| Scope affects the solved objective and updates | `set_kluss_keep_from` (`lib.rs:3045`) builds a leaf-selection mask; `equilibrium_pass_with` (`:3434`) traverses supplied roots without that scope parameter | Make every solver/expander contribution obey the constructed reference game; pass F04/F05 and excluded-component invariance |
| Correct frozen-profile CFVs and update aggregation | `eq_traverse` (`lib.rs:2365`) changes regrets while traversing individual roots; profile/PUCT statistics are distinct quantities | Export immutable policies and compute coherent reaches/CFVs; independently check the chosen per-infoset iteration schedule and F16 |
| Reuse separates blueprint from optimizer | `reset_for_carryover` (`lib.rs:2689`) keeps nodes/infoset regrets; `reset_tree_keep_infosets` (`:2664`) also retains optimizer statistics | Apply the reference objective/reset policy and validate compatible-history retention, not unqualified warm regret reuse |
| Full root gadgets and continuous transition | `cfr/gadget.py` and `cfr/gt_cfr.py` use per-world helpers/optional hard switching | Match reference root partitions, gifts, root optimizers, shared continuation policies and unnormalized blend weights |
| Actual gadget state reaches the commit layer | `engine_v2.py:1330` auto-selects support from action-value gaps; guards at `:1365–1407` may redirect the sampled move | Wire reference regime/support semantics and provide an explicit reproduction commit path with visible legality handling and no handcrafted policy override |
| Exact belief/resource status at the course adapter | `bots/misty/arena.py` requires an integer cap; exact native enumeration support is not the same as explicit live completeness/error plumbing | Provide the exact/approximate capability/status and retained-root sampling interface before claiming exact live belief |
| Supported-runtime baseline and evaluator identity | P0: 642 passed, 2 failed, 1 xfailed under Stockfish 14; golden environment identity is incomplete | Diagnose the two existing failures and record supported evaluator/clock semantics. Do not regenerate fixtures to conceal mismatches |

Native file paths in the table are under `vendor/misty/`; `cfr/` paths are under
`vendor/misty/src/fow_chess/`. No listed native gap is fixed by the standalone
reference modules. Akshat owns solver/storage/belief/evaluator work in his
worklist; Jesus supplies subgame/blueprint/gadget/commit reference expectations
and implements the relevant policy-side integration when the capabilities exist.

## Consequence for P7

An end-to-end synthetic reference driver can test that reference components
compose correctly. It cannot establish native integration, practical time/memory
performance, or stronger chess play. P7's native/full-game gate remains open
until the backend capabilities above are demonstrated against the reference.
Keep algorithm correctness, exercised integration, runtime, and playing-strength
benefit as separate statuses. Do not bypass a failed native gate by benchmarking
the unchanged baseline under a new reproduction label.
