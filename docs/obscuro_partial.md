# Exact values for partially expanded private frontiers

Implemented after the December 4 native/integration gate. The bounded builder
previously expanded every boundary sharing an acting private infoset. That was
conservative but made a newly expanded active branch force large archived and
neighboring subtrees to grow. This module makes the constant boundary accounting
explicit; it does not change the older P3 evaluator's supported domain.

## Representation and source interpretation

[The local Obscuro paper](papers/obscuro_paper.pdf), C.5, assigns an infoset minimizer when a node is first expanded. Figure 11
stops at an unexpanded boundary and contributes its estimated utility at the
player's preceding sequence. Thus a search boundary is not a newly available
player decision, and it does not assert that the real chess game is over.

`analysis/obscuro_partial.py` keeps two concepts separate:

- `snapshot.forest` records full private observation/action frontiers, including
  unexpanded boundaries. These logical identities are needed for old conditional
  values and reach gifts even when a boundary has no native decision node.
- A minimizer exists only where at least one history is actually expanded for
  that player. Unexpanded members retain constant utility in the current finite
  game. They receive neither a fabricated action nor their own hidden-world
  strategy.

`PartialBlueprint(snapshot, boundary_actors)` wraps an immutable P3 snapshot.
`boundary_actors` must explicitly name player 0 or 1 at **every** `role='leaf'`.
No board, history ID or arbitrary observation token is interpreted to guess the
actor. Terminal histories are separate: public game-over knowledge must separate
terminal and continuing histories' private identities. This is checked, as is
whether a private frontier determines that the player has the move.

## Exact accounting

Let `H(I)` be the captured histories with one private identity. Let `E(I)` be its
expanded acting members and `B(I)` its same-player unexpanded boundaries. With
our-utility values `V(h)` and counterfactual reach
`w_i(h) = chance(h) * realization_-i(h)`, the complete frontier value is

```
CFV_us(I) = sum[h in H(I)] w_i(h) * V(h)
normalizer(I) = sum[h in H(I)] w_i(h)
```

For an existing action `a` of this expanded minimizer, the module returns

```
ActionCFV_us(I,a) = sum[h in E(I)] w_i(h) * V(ha)
                 + sum[h in B(I)] w_i(h) * V(h)
```

The second term is the same for every action. It is a constant offset used to
express complete-private-frontier values; it is not an action taken at a leaf.
It cancels from every `ActionCFV_us - CFV_us` advantage. The module verifies that
the behavioral simplex reconstructs the current CFV exactly.

Equivalently, materialize the finite extensive-form game by terminating at every
unexpanded boundary. Only `E(I)` reaches a decision at `I`; the `B(I)` branch's
payoff is constant. The oracle game produced by `PartialBlueprint.oracle_game()`
uses precisely that representation. Current profile values and unilateral best
responses agree with the independent rational oracle.

All returned CFVs stay in **player 0's utility perspective**, including opponent
information sets. Opponent maximization regrets therefore reverse the sign at
their consumer. Own sequence reach is the common realization reach of members,
not a cardinality sum. Normalized conditionals divide by the counterfactual
normalizer only; zero normalizer produces `conditional_us=None`.

A direct identity checked in tests is, for a behavioral change only at `I`,

```
new_root_value - old_root_value
  = common_own_sequence_reach(I)
      * (sum[a] new_policy(a) * ActionCFV_us(I,a) - CFV_us(I))
```

This holds for both players, with player-0 values; the opponent's gain is its
negative. It also explains why zero own reach does not zero an infoset's
counterfactual advantages.

## API

```python
partial = PartialBlueprint(old_snapshot, boundary_actors={history: actor, ...})
evaluation = evaluate_partial(partial)
values = evaluation.node_map()
infosets = evaluation.infoset_map()
gift = partial_reach_gift(partial, histories)
groups = partial_retained_root_groups(partial, frontier)
```

The returned node/reach/infoset records use existing immutable P3 types. An
`InfosetEvaluation.acting` flag means some member has an expanded minimizer.
A wholly unexpanded frontier has a conditional value and no action-CFV vector.
The wrapper's `profile_id` hashes both the old snapshot and explicit boundary
actors, so these receipts cannot silently substitute another actor convention.

`partial_reach_gift` derives actual old opponent ancestor decision/action paths
and sums positive **unnormalized** action-CFV advantages. The complete frontier
constant cancels from each advantage. `partial_retained_root_groups` requires an
antichain and complete opponent private groups **relative to the captured old
model**, uses chance-times-our-reach for within-group conditioning, and copies
old opponent realization reach. It rejects a zero-CF conditional rather than
inventing a fallback, previous expected value, or missing historical reach.

A scoped/rebased model's new chance weights do not reconstruct omitted old
player reaches. Evaluate the old captured model before re-rooting. The word
"complete" does not claim that an explicit finite model enumerates the entire
real-game belief or that sampled roots are an exact posterior.

## Verification and limits

Run from the checkout root with only standard library dependencies:

```sh
python -S -m unittest analysis.test_obscuro_partial -v
```

The 25 regressions cover hand CFVs, boundary cancellation, both players'
exact finite-game best responses and a mixed hidden-action equilibrium, policy-change derivatives, chance/player reach,
zero-own/zero-counterfactual reach, explicit actor and public-terminal errors,
immutable capture, retained groups, gifts and alternate values. Existing P3
continues to reject acting/nonacting mixtures; no old gate has been weakened.

This establishes the stated partial-game value semantics. It does not implement
native promotion, expansion selection, growing controller provenance, sampling,
wall-clock scheduling, arbitrary new roots or full chess strength. Those require
the separate growing-native integration and their own gates.

Independent recursive semantic review passed on the same 25 tests on Python3.9
and3.13, plus 64 additional exact-oracle/profile and policy-derivative cases
sweeping prefix player, target player, zero/nonzero/unit own reach and policy
deviations. No mathematical correction was required. Evidence is recorded under
`out/experiments/obscuro-growing-20261204/partial/`; this review does not replace
native-growth and playing-strength gates.

## Captured virtual-root prefix reaches — subsequent extension

A native shared continuation can start below its opponent-controlled gadget
root. Its learned root selection/follow weights `q(J)` are opponent realization
reach, **not chance**, and the within-`J` distribution is a different factor.
The previous snapshot's normalized storage root weights cannot recreate that
missing opponent choice. Capture it explicitly:

```python
prefix = PrefixReach(
    root_reaches={h: Reach(chance_within_J, our_prefix_reach, q_J) for h in roots},
    provenance="actual learned root weights captured after last native iterate",
    outside_value_us=0,
)
partial = PartialBlueprint(snapshot, boundary_actors, prefix_reach=prefix)
```

The prefix owns immutable `Fraction` copies, covers exactly every forest root,
and records capture provenance. Every opponent root group must have common
`q(J)` and within-group chance mass one; the total over **distinct groups**, not
histories, must lie in `(0,1]`, matching the unnormalized continuous gadget blend.
Chance factors are nonnegative and both player realization factors lie in
`[0,1]`. An all-zero opponent root policy is rejected. Zero own prefix reach or
one zero-probability opponent group is allowed and tested. Common own sequence
reach is still verified at every private frontier during evaluation.

`evaluate_partial` starts its forward pass with the supplied `Reach` factors.
The returned `root_value_us` is then

```
sum[root h] chance(h) * our_prefix(h) * opponent_prefix(h) * V(h)
    + outside_value_us
```

This is a **continuation contribution**, not automatically a complete gadget
payoff or previous-search value. If a caller wants the complete captured
objective, it must explicitly supply the expected outside/exit/alternate-shift
constant with its actual provenance. That constant changes only the root
objective; it does not enter node values, conditional CFVs, gifts or realization
reaches. A current own-infoset value such as the previous-search `v*` uses that
infoset's `conditional_us` when that is the stated estimator; it must not be
silently replaced by the raw gadget contribution or margin objective.

For example, roots in one `J` with within chance `.25/.75` both receive the
same opponent prefix `.2`. Its `sequence_reach` is **`.2` once**, not `.4` or a
chance-weighted sum. A later physical opponent action with probability `.25`
has opponent realization reach `.2*.25=.05`; opponent CFVs still exclude both
of those own factors. Our CFVs include the opponent factor once. Roots in
different `J` may sum to more than one in their *conditional chance factors*;
that does not authorize normalizing or moving `q(J)` into chance.

With a prefix, `PartialBlueprint.oracle_game()` rejects the call. Replacing a
strategic root choice with fixed chance would give the wrong best-response
problem. The tests independently author a finite game with explicit own
enter/out and opponent `J`/exit decisions, then compare the captured **current
profile value** and changes only below the captured prefix. Whole-game best
responses may also change the virtual root policy and are deliberately not
certified by a collapsed prefix.

`partial_reach_gift` still sums only **physical modeled ancestor decisions**.
A prefix scales realization factors but supplies neither missing virtual-root
gifts nor omitted earlier real-game private history/reach. Capture provenance
states the source of metadata; it is not a reconstruction of those absent paths.
With `prefix_reach=None`, all original 25-test semantics remain unchanged.

The extension adds 13 regressions (38 total): explicit strategic-prefix profile
comparison, conditional-versus-root values, nonuniform/zero reaches, own-sequence
multiplication below a prefix, physical ancestor gifts, outside constants,
immutability, group normalization and rejection of invalid captures. Original
25-test receipts and 64-case semantic review remain under `partial/`; their
source/test bodies are preserved in `partial/sources-v1` with matching hashes.
New prefix evidence uses a separate revision directory rather than overwriting
those receipts.

If all captured opponent root mass goes to neighboring own infosets, the actual
current infoset can have zero CF normalizer even though total root mass is
positive. Its conditional value remains `None`; the nonzero global continuation
contribution is not a fallback for that undefined current-infoset estimate.

Independent recursive review of the prefix extension passed all 38 tests on
Python3.9/3.13, plus 27 explicit strategic-root current-profile comparisons and
an additional nonuniform within-group conditioning case. The reviewer also
confirmed that the incremental driver rejects an undefined current-infoset
conditional before publishing state. No code correction was required. Prefix
review evidence is separate under `partial/prefix-v2/semantic-review.json`.
