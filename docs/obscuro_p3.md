# P3 reference persistent histories and blueprints

December 3, 2026. **P3 standalone reference gate passed after independent child review.
Native storage/solver parity and playing strength remain unverified.**

Implementation: [`analysis/obscuro_reuse.py`](../analysis/obscuro_reuse.py).
Regressions: [`analysis/test_obscuro_reuse.py`](../analysis/test_obscuro_reuse.py).
It uses P2's explicit history forest and P1's exact toy-game oracle, not Misty's
mutable tree, board-keyed carryover maps or regret updates.

## Implemented semantics

- `PrivateHistory` contains typed ordered observation and own-action events.
  `select_current_histories` compares the full private sequence at an acting
  node, without receiving a privileged actual hidden state. Equal physical
  states with distinct joint private histories keep distinct logical IDs.
- `BlueprintSnapshot` freezes policies, root probabilities and both players'
  evidence. It validates one distribution per acting infoset, canonical private
  identity, observation-prefix preservation and explicit own-action evidence.
  Its defensive mapping exports cannot mutate the stored profile.
- `evaluate_profile` computes exact continuation/root values from one frozen
  profile, plus separate chance/our/opponent realization reaches. Both players'
  infoset records use **our** utility sign and expose unnormalized action CFVs,
  infoset CFV, counterfactual normalizer and conditional value separately.
- `InfosetEvaluation.sequence_reach` is the common own-player realization reach
  under perfect recall, not the sum over member histories. Opponent roots with
  several members therefore do not gain artificial cardinality weight.
- Zero counterfactual reach produces `conditional_us=None`, not a fabricated
  zero value. A player's own zero reach is excluded from its CF weighting and
  therefore does not automatically zero its own counterfactual value.
- `retain_observed` reconstructs the P2 continuation scope, preserves the old
  coherent blueprint and returns old/new storage-version remapping separately
  from logical history identity. No matching retained history is an explicit
  supplementation requirement, not a successful empty solve.
- `rebase_retained` requires explicit new root weights and preserves compatible
  policy/evidence while defining a new game. It does not rewrite the old
  blueprint's original reaches or silently condition them into new probabilities.
- `optimizer_reset` compares game/objective/root/action/information/utility
  fingerprints, excluding storage enumeration/version and policy changes alone.
  Changed game semantics require reset by default. No optimizer or old regrets
  are actually transferred by this reference; a compatibility result is not
  proof that a novel warm-start algorithm is valid.

## Current verification evidence

Twenty-two P3 tests pass with the earlier 52 P1/P2 tests (**74 total**),
including two-turn observation/action conditioning, equal-board history
preservation, explicit remapping/drop sets, immutable policy copies, zero reach,
both-player CF values, cardinality-invariant sequence reach and objective reset
cases. The reused final-turn game and an independently rebuilt cold game have
the same exact minimax value, without requiring unique equilibrium policies.
The independent child review found that summing one passive infoset at both an
ancestor and its descendant double-counted its CFV/normalizer. That counterexample
is now rejected explicitly at snapshot freeze time and has a dedicated regression.
The reference supports stage-distinguished **antichain frontier** infosets, rather
than silently inventing first-hit semantics for overlapping passive information
states. A second review counterexample found mutable numeric-like leaf utilities/chance
probabilities surviving capture; changing their original object changed a saved
value/fingerprint. Blueprint capture now copies/canonicalizes all forest numeric
values to immutable `Fraction`, with a dedicated mutation regression. The independent reviewer reran both supported runtimes after the fixes and
reported no remaining actionable correctness findings in the supported domain;
the P3 standalone gate passes.

Run from the repository root:

```bash
python -S -m unittest analysis.test_obscuro_oracle analysis.test_obscuro_kluss analysis.test_obscuro_reuse -v
```

Exact-count logs and code hashes are saved locally under
`out/experiments/obscuro-p3-reference-20261203/` (ignored by Git).
No Rust, Stockfish, Torch, historical checkpoints or third-party test runner is
needed. The existing P0 source/runtime snapshots and two upstream baseline
failures are unchanged; this stage does not certify or repair native reuse.

## P4 handoff

Use `freeze_blueprint(forest, root_weights, policies, evidence, version=...,
objective=...)`; policies are keyed by `(player, infoset)`, and evidence by
logical history ID with one `PrivateHistory` per player. The saved result is
immutable. `evaluate_profile(snapshot)` returns `root_value_us`, `nodes` and
`infosets`, with `node_map()` / `infoset_map()` defensive lookups.

For an opponent infoset `J`, its action CFVs exclude opponent realization reach
and include chance times our reach. The opposite exclusion applies to our
infosets. `conditional_us=cfv_us/normalizer` where positive. A passive opponent
root infoset has no own decision action CFVs, but exposes its continuation CFV,
normalizer/conditional value and common opponent sequence reach. P4's gifts
must read predecessor opponent acting infosets from the **old** snapshot;
re-rooted profile reaches are not substitutes for the original blueprint.
Realization reach starts at one for each player at the supplied modeled roots;
root weights are explicit chance probabilities. Root private-history tokens do
not reconstruct omitted pre-root strategy probabilities. For a historical
opponent sequence reach, the old modeled game must actually contain the relevant
preceding path/root layers; do not reinterpret arbitrary chance weights as that
opponent reach.

The fixtures supply private observation histories explicitly. This is not a
chess observation reconstruction or completeness proof for native beliefs.
Every evaluated infoset must be an antichain (no ancestor/descendant membership),
with explicit private stage evidence; malformed overlap fails before evaluation.
The history forest has no merged-history transpositions; board/evaluator caches
may still be shared separately. Infoset IDs must respect the explicit private
sequences; evaluator/stage-boundary representation and root weights remain
visible fixture inputs. Root gadgets, gift estimates, new-root alternate values
and Resolve/Maxmargin optimization belong to P4/P5, not this module.
