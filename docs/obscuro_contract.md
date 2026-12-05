# Obscuro subgame contract — P0 draft

Date: December 3, 2026. Status: **reference semantics and native-integration notes**. This is not a
new engine API or an approval prerequisite. The paper governs algorithms;
representation compatibility is checked against the actual backend at integration.
See [the audit](obscuro_parity.md), [fixture specification](obscuro_fixtures.md)
and [local paper](papers/obscuro_paper.pdf), especially B.1–B.2, C.1–C.3/C.6–C.8
and Figures 8–12. Names and edge-case choices below are proposed engineering
decisions. They must not be confused with already implemented behavior.

[Native integration notes](obscuro_akshat_handoff.md) identify the boundaries
where adapters or backend capabilities may be needed. No shared-schema approval
or separate interface PR blocks independent reference implementation. Record
paper ambiguities and concrete reference choices, then reconcile the affected
boundary when integrating it.

## Utility and reach conventions

Use relative players `us` (paper ▲) and `opponent` (paper ▼), separate from
white/black. Store continuation utilities in **our perspective**; terminal
win/loss/draw is +1/−1/0. Derive opponent utility by negation. Do not mix
centipawns with normalized utility. The evaluator normalization and terminal
conventions are explicit configuration, reviewed with Akshat.

For each history `h`, track chance reach `r_c(h)`, our realization reach `x(h)`
and opponent realization reach `y(h)` separately. They are products of the
relevant player's action probabilities, not visits or PUCT counts. Do not use
one total reach scalar as a substitute for all three.

At an opponent infoset `J`, use the opponent-counterfactual weighting
`w(h) = r_c(h) * x(h)`. In our utility units:

```text
C_us(J,a) = sum_{h in J} w(h) * V_us(h followed by a, then blueprint)
C_us(J)   = sum_a y(a|J) * C_us(J,a)
Z(J)      = sum_{h in J} w(h)
v_us(J)   = C_us(J) / Z(J), if Z(J) > 0
C_opp     = -C_us
```

Counterfactual values are unnormalized; conditional values are normalized.
Do not normalize every CFV to a conditional value before computing gifts.
The stored profile and its provenance must be fixed while these are evaluated.

Figure 9 uses a maximizing-player alternate value. To make its sign explicit,
use `gift_us(J) = sum_{J'a' precedes J} max(0, C_us(J',a') - C_us(J'))`,
then `alt_us(J) = v_us(J) - gift_us(J)`. Resolve exit pays `alt_us(J)` to us
and `-alt_us(J)` to the opponent. Maxmargin's objective uses
`margin_us(J) = continuation_us(J) - alt_us(J)`.
This sign convention reconciles the opponent-utility implementation boundary;
it is **not** a claim that Misty's current `opp_cfv` field already means this.

For a new sampled singleton root, C.1/Figure 9 gives
`alt_us(h) = min(leaf_us(h), previous_expected_us)`. On the first move no
previous blueprint exists (B.2); specify an explicit initial-root construction
rather than silently substituting the historical constant −0.1 blueprint.

**Zero reach proposal:** if `Z(J) == 0`, report the conditional value as
undefined, not zero or NaN silently used in optimization. Apply a separately
identified fallback construction if such a root must be included. If all
opponent blueprint reaches are zero, use uniform Resolve root probabilities
and label the fallback. These choices need review; the paper does not supply
a complete production policy for every zero-reach case. Reject nonfinite or
negative probabilities; do not silently clamp a malformed profile into validity.
Do not clamp gifts/alternate values to [−1,1] merely because leaf utility uses
that range; justify any bound from the chosen game construction.

## Histories, identities and KLUSS scope

A history ID distinguishes paths even when physical board states match.
For each player, an infoset ID represents its own ordered observations **and
own actions**, with perfect recall. Include player identity and game scope.
Board hashes are valid position/evaluation cache keys only where justified;
they are not sufficient infoset or persistent-history identities.

Hashes used for indexing require an explicit collision policy or exact
canonical equality check in reference tests. Dense Rust indices are handles,
not the mathematical definition of an infoset. Newly sampled roots deliberately
use the C.1 opponent-perfect-information assumption; retained roots preserve
the opponent information partitions they previously had.

Appendix B.2 defines `I^k = {h : distance_infoset_graph(h,I) < k}` and
`I^1 = I`. The graph's edges connect nodes sharing an infoset of either player;
ordinary parent/child edges are **not** additional one-step knowledge edges.
Descendant closure is a separate operation: `desc(S) = {h : some s in S is a
prefix of h}`. C.6's 2-KLUSS retains the order-2 subgame/continuations and
unfreezes our neighboring strategies. Figure 9 constructs opponent root
infosets in `I^2` and deletes unreachable nodes after reconnecting the gadget.

Reference fixtures must specify all of: the current infoset, both players'
partitions, explicit knowledge-set membership, root/gadget frontier and
descendant reachability. Do not implement scope by interpreting `k=2` as
`distance <= 3` in a graph containing tree edges. Final boundary handling must
follow the reference subgame and be reviewed before native integration.

Nodes outside the constructed game contribute neither values nor regret
updates nor expansions. Retained off-current-infoset policies can change.
Retained compatible histories are not capped at 256. Supplement uniformly
without replacement to `min(number_of_feasible_states,256)` only if needed;
exclusions must not discard distinct retained histories sharing a state.
Resolve root weights are per opponent infoset, not automatically per board.

## Gadget construction and commit

For `m` opponent root infosets, Resolve uses
`alpha(J) = .5 * (y(J)/sum_J y(J) + 1/m)` when the denominator is positive.
Within `J`, chance weights histories in proportion to `r_c(h)*x(h)`.
Retained multi-history infosets cannot simply be treated as singleton worlds.

Build two root gadgets over **one shared continuation tree/policy store**.
Resolve gives the opponent play/exit; Maxmargin gives the opponent the root
infoset choice and applies the alternate-value adjustment. Do not replace
the root decision's regret minimizer with a per-iteration worst-world argmax
and call it verified Maxmargin without an oracle equivalence check.

Figure 10 specifies a continuous transition: with `pmax = max_J p_enter(J)`,
the continuation root weight is
`pmax * alpha(J) * p_enter(J) + (1-pmax) * pi_maxmargin(J)`.
The weights need not sum to one. Preserve that scale in solver updates;
normalization for sampling an expansion path is a separate operation. Log
`pmax`, both root policies, weights and the final commit interpretation.
A thresholded hard switch is an approximation and must be labeled as such.

Use the last iterate. Appendix C.8 governs commit: Resolve is deterministic
top action; in Maxmargin mix at most three stable actions, always including
the top action; transfer excluded mass to the top. Stability starts after
half the **wall-clock** search budget, not automatically half the iterations.
The proposed selection interpretation is to form stable support first, then
keep its top three; document tie-breaking and empty/post-cutoff edge cases.
Resolve Figure 8's inconsistent condition/comment and sampling variable in
favor of the prose, with an explicit interpretation test. Intermediate
`0<pmax<1` commit handling needs a documented choice: proposed rule is mixing
only at the genuine safe/Maxmargin endpoint, subject to numerical tolerance
review; no action-value-gap shortcut.

The reproduction profile must expose the raw commit distribution and avoid
later handcrafted policy overrides. Baseline guards stay available as explicit
controls. A legality check is still required; any replacement of an otherwise
selected move must be visible and investigated rather than treated as faithful
sampling. No full-game safety guarantee is asserted for approximate KLUSS.

## Data/API boundary

| Object / call | Required fields and semantics | Lead |
| --- | --- | --- |
| `ExactBelief` | Feasible state handle; `complete` / `resource_exhausted` status; observation history scope; no hidden true board | Akshat |
| `sample_without_replacement` | Seed, count, retained-state exclusions and exact/approximate provenance; report inability to fill | Akshat; Jesus supplies retention policy |
| `TreeView` | Game/version, stable history/node IDs, both players' infosets, explicit action IDs, active roots and legal edges | Akshat storage, Jesus semantics |
| `SearchSnapshot` | Immutable policies for both players; root expected value; separate reaches; CFVs and normalization; leaf/evaluator provenance; observation history and tree version | Joint |
| `retain_and_remap(selection)` | Surviving old→new handles, dropped IDs, compatible policies, explicit optimizer reset decision; no FEN merge of distinct histories | Akshat storage, Jesus selection |
| `SubgameSpec` | Active retained frontier/descendants, new singleton roots, infoset partitions, chance weights, alternate values/gifts, Resolve/Maxmargin roots and utility convention | Jesus |
| `SolverState` | Regrets, predictive terms and iteration metadata, separate from immutable blueprint; objective/root-distribution fingerprint | Akshat |
| `solve_iteration` | Operates on one coherent tree version; aggregates required infoset CFVs before the defined regret update; declares any alternate schedule | Akshat |
| `IterationResult` | Last and diagnostic average policies, true recomputed profile values/CFVs/reaches, gadget policies/`pmax`, iteration/version/timing, scope/coverage diagnostics | Akshat |
| `MoveSelector` | Actual final gadget status, timestamped root support, last policy, deterministic tie rule, RNG seed; proposal/distribution/final-move trace | Jesus |
| `publish_expansion` | Fully initialized node/infoset publication, duplicate protection and immutable strategy read version | Akshat; concurrent enabling after sequential gate |

### Reset and provenance policy

Default safe proposal: retain compatible structure and blueprint policies but
reset cumulative/predictive regret state when the root distribution, active
game/objective, action set, or infoset meaning changes. Warm starts require a
separate demonstrated validity argument and cold-start reference comparison.
Do not interpret reuse of a policy as authorization to reuse its optimizer.
Both gadgets share continuation strategies; their root-specific optimizers are
separate and preserved/reset according to the explicitly identified gadget.

The snapshot stores the last iteration as the blueprint, not a later guarded
move distribution. Observed own moves are then conditioning evidence for the
next history; record when a baseline guard selected a move off that policy.
Expected values used in new-root fallback must be coherent profile values,
not the average of historical PUCT action statistics without justification.

## Decisions to resolve at the affected native integration

- [ ] Akshat reviews utility, CFV and gift sign/normalization conventions.
- [ ] Agree exact knowledge closure/gadget-frontier fixtures and IDs.
- [ ] Agree observation-plus-own-action identity and new-root special handling.
- [ ] Agree zero-reach and first-turn fallback behavior.
- [ ] Agree regret reset policy and shared policy versus gadget optimizer state.
- [ ] Agree continuous transition, numeric endpoint tolerance and commit regime.
- [ ] Agree native per-infoset aggregation/update schedule and oracle checks.
- [ ] Agree reproduction profile/evaluator deviations and exact-belief plumbing.
- [ ] Compare the actual backend with the reference and implement the smallest
  adapter/capability changes needed. These are integration tasks, not P0 gates.
