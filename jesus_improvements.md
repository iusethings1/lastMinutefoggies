# Jesus's Obscuro parity improvements

**Owner:** Jesus (original plan role A).
**Partner:** [Akshat's worklist](akshat_improvements.md).
**Status (updated December 4, 2026):** Akshat main `9790a19` is integrated.
The paper search path is connected end to end as
`bots/misty/arena.py --profile obscuro-repro`: exact feasible states, private
history KLUSS/reuse, partial-tree CFVs/gifts, shared root gadgets, incremental
native expansion, purification and 1+2 concurrent workers. The combined gate
passes **316 checks**; upstream **705 pass, 2 original failures, 1 xfail**;
Rust **8 pass**. Full paper parity/strength remain **not certified**; explicit
remaining assumptions and validation work are in the
[current runbook](docs/OBSCURO_RUNBOOK.md).
See the [P0 audit](docs/obscuro_parity.md),
[draft contract](docs/obscuro_contract.md), and
[fixture specification](docs/obscuro_fixtures.md).

**Goal:** Extend [Misty](https://github.com/brianhliou/misty) into a faithful, reproducible implementation of Obscuro (Zhang and Sandholm), preserving the original engine as a comparison baseline. Achieve algorithmic parity first, then optimize toward the published computational and playing-strength results.

**Scope:** All components in the paper, including Appendix C and the search pseudocode, not just the headline algorithms. No new RL training or novel search techniques until the reproduction is validated.

**Primary sources:** [Obscuro paper, v2 — local PDF](docs/papers/obscuro_paper.pdf) ([version and provenance](docs/papers/README.md)); [Misty README](https://github.com/brianhliou/misty); [parity issue #11](https://github.com/brianhliou/misty/issues/11); [solver efficiency issue #6](https://github.com/brianhliou/misty/issues/6). The assignments, interfaces, milestones and acceptance tests below are proposed engineering decisions, not claims that these interfaces already exist in Misty.

## Your half of the work

### P0 progress — December 3, 2026

- [x] Mapped the paper requirements to active Python/Rust code, separating
  observed discrepancies, partial implementations and unresolved semantics.
- [x] Recorded source/profile/native/evaluator identities and froze local
  source/runtime assets for both upstream and corrected v1.6 guard baselines.
- [x] Built the release Rust extension in an isolated CPython 3.13 runtime;
  required-symbol/import/freshness checks and all six Rust tests passed.
- [x] Ran all 645 upstream Python tests: **642 passed, 2 failed, 1 xfailed**.
  Both failures reproduce independently and are preserved in the audit; the
  baseline is not fully green. All eight local guard tests passed.
- [x] Executed four helper gap observations plus a passing singleton alpha
  calculation, and repeated each guard baseline's eight-ply fixed-work history
  twice with identical records. These are integration checks, not strength games.
- [x] Drafted utility/CFV signs, KLUSS closure, persistent identity/reset,
  gadget/commit and API semantics; specified sixteen independent fixture cases.
**Carried forward, not P0 blockers:** the two baseline failures remain tracked
for supported-runtime/native integration. Compare actual backend interfaces and
coordinate the minimal adapter when wiring native code; no shared contract
approval or separate interface PR is required for independent work. This
supersedes the earlier oversized P0 gate. The
[handoff notes](docs/obscuro_akshat_handoff.md) now describe integration boundaries,
not new prerequisite tasks for Akshat. No agreement is assumed on his behalf.

**Main findings:** knowledge-distance/descendant closure and solver scope need
structural work; reuse must distinguish blueprint policy from optimizer state;
v1.6 disables carryover; gifts, continuous gadget blending and commit-regime
wiring lack full paper parity; purification demonstrably renormalizes instead
of transferring excluded mass. Existing alpha math passes a small fixture,
but per-infoset reach/CFV aggregation still needs independent verification.

**Current execution:** integration and the major paper mechanisms are implemented.
Both colours complete 12-ply sequential/concurrent wire smokes. Next is longer
exact-state reliability and controlled paper-style runtime/strength/ablation
validation, with evaluator deviations and paper ambiguities reported explicitly.
The earlier full-layer development path is retained for diagnostics, not used
as the default profile. No new partner approval gate is introduced.

### P0 findings incorporated into the remaining work

These are explicit obligations, not optional tuning suggestions. The
[audit matrix](docs/obscuro_parity.md#paper-to-code-audit-matrix) contains the
supporting source locations and distinguishes observed gaps from unverified
semantics. Fixes require the indicated independent fixtures before integration.

| Finding / required change | Owner and stage | Acceptance evidence |
| --- | --- | --- |
| Current history keys do not yet establish persistent perfect recall or own-action identity; fresh native roots start with history 0 | Jesus P2/P3 semantics, Akshat indexing | F03, distinct retained histories and explicit new-root singleton treatment; collision policy reviewed |
| Knowledge BFS mixes tree edges with infoset edges and uses `d<=k+1` | Jesus P2, Akshat native parity | F04: strict `d<k` knowledge membership, separate descendant closure, retained deep continuations |
| Existing KLUSS keep-mask mainly limits expansion, not all solver contributions | Jesus P2 game, Akshat scoped solve | F05: excluded components cannot change active values/regret updates or be expanded |
| v1.6 disables carryover; optional carry roots are budget-capped and EPD-deduplicated | Jesus P2/P3, Akshat store | F03/F06/F07: retain compatible histories without imposing the 256 supplementation target as a cap |
| Warm reset paths preserve regrets and predictive terms from another subgame | Jesus P3 reset semantics, Akshat optimizer | F07: separate blueprint policies from state, fingerprint objective/root changes, justify any warm start |
| Blueprint values/reach use board-placement keys; v1.6 instead relies on evaluator/previous-value fallback when carry is off | Jesus P3/P4, Akshat result fields | F03/F08/F09: per-opponent-infoset aggregation, coherent snapshot, explicit fallback coverage |
| Per-infoset ancestor reach gifts are absent from the audited active path | Jesus P4 | F08: unnormalized CFVs, positive ancestor advantages, utility sign and alternate-value arithmetic |
| Singleton nonuniform-alpha formula passes, but infoset grouping/chance conditioning remain unverified | Jesus P4, Akshat reaches | F09: `.9/.1→.7/.3`, multi-history conditioning and explicit zero-reach fallback |
| Resolve is a per-world RM+ helper, not yet a verified general root gadget | Jesus P4, Akshat root update | F10/F11: new-root alternate values and independent full gadget equilibrium checks |
| Maxmargin uses a greedy worst-world weight; optional switch is hard, not Figure 10's continuous blend | Jesus P5, Akshat root optimizer | F11/F12: explicit Maxmargin root policy, shared continuation, correct unnormalized blend weights |
| Action values are historical visit statistics; native traversal updates a shared infoset during successive root visits | Akshat K1, Jesus P1/P4 oracle handoff | F16: aggregate frozen-profile CFVs before the defined update; root-order reference check and recomputed values |
| Purification renormalizes removed mass and tests only the original top-ranked candidates | Jesus J4/P6 | F13: transfer mass to top action and review stable-first top-three interpretation |
| Wall-clock cutoff machinery exists, but timing/empty-support edge semantics are unverified | Jesus P6, Akshat diagnostics | F14 with a fake clock, ties and explicit early-stop behavior |
| Commit auto-mode uses an action-value gap; later guards can redirect the sampled move | Jesus P6 | F15: actual final gadget status, traced distribution/proposal/commit; no handcrafted reproduction veto |
| Native belief has uncapped mode but course adapter requires an integer cap; retained exclusions/resource status are missing | Akshat K1, Jesus P2 interface | Exact/approximate status and explicit resource failure; F06 excludes already retained states without merging histories |
| Paper pseudocode has condition/variable inconsistencies; first-turn, zero-reach and intermediate-blend commit choices need decisions | Reference interpretation now; reconcile at affected native integration | Recorded interpretations in `docs/obscuro_contract.md`; no silent guessing or blanket safety claim |
| Two upstream baseline tests fail; golden fixture environment/evaluator identity is incomplete | Tracked native-integration/runtime limitation | Diagnose the starvation characterization and golden trace; retain evidence; do not regenerate expected values just to pass |
| Historical command builder uses personal paths; full benchmark evaluator fidelity is unresolved | Akshat runtime/evaluator, Jesus P7 controls | Portable explicit runtime/import checks, evaluator/network hashes, pinned controls and declared deviations |

### P1 regression deliverable — December 3, 2026

- [x] Added [the independent oracle](analysis/obscuro_oracle.py), using exact
  rational LP vertex enumeration over normal-form pure plans, separate from
  Misty/CFR/Rust and neural evaluation.
- [x] Added [25 regressions](analysis/test_obscuro_oracle.py): F01/F02 known
  values/mixes; exact unilateral best responses/Nash gaps; rectangular,
  degenerate, pure and three-action games; scale/order invariants; chance
  probabilities; shared-infoset information constraints; own-action perfect
  recall; malformed inputs and explicit resource limits.
- [x] Verified all 25 on CPython 3.13 and CPython 3.9; the latter also passes
  with `-S` (site packages disabled), so a fresh checkout needs no Rust,
  Stockfish, Torch, saved checkpoints or third-party test runner for these tests.
- [x] Extend the reference with P2 knowledge-set/descendant fixtures and F05's
  active-scope effect checks (27 additional tests; see P2 progress below).
- [ ] At native integration, compare production solver/game construction to
  the reference through the actual backend/adapters. Passing reference tests
  does not certify native CFR or KLUSS.

Run from the checkout root:

```bash
python -m unittest analysis.test_obscuro_oracle -v
```

The oracle is deliberately limited to tiny finite perfect-recall games: at
most 256 pure plans per player during conversion, at most 12 normal-form actions
per player during solving and 100,000 candidate vertices per primal/dual solve.
Limits fail explicitly. Kuhn poker, realistic chess trees, sequence-form scaling,
native regret-update parity, gadgets and playing-strength claims are not yet
verified by this suite. User-supplied infoset partitions are not inferred from
boards or certified by merely converting the tree.

### P2 reference deliverable — December 3, 2026

- [x] Implemented [reference KLUSS continuation construction](analysis/obscuro_kluss.py)
  over explicit histories and both players' information partitions. Knowledge
  hops use strict `d<k` infoset links; descendant closure is separate.
- [x] Preserved current/neighbor decisions and opponent root partitions, deriving
  a retained frontier without merging history IDs by physical state.
- [x] Implemented seeded current-infoset supplementation descriptors: retain
  compatible histories without a 256 cap, sample only the missing count without
  replacement, and assume opponent singleton information only for new roots.
- [x] Added [27 P2 regressions](analysis/test_obscuro_kluss.py); all **52 P1/P2
  tests pass** on CPython 3.13 and CPython 3.9 with site packages disabled.
- [x] Verified unfreezing and exclusion using the independent exact oracle:
  fixture neighbor optimization improves −1/4 to 3/4; arbitrary discarded
  payoff changes do not alter the active game, while wrongly including that
  history can reverse its shared policy.
- [ ] Native adapter/scoped updates, live observation/belief integration and
  full gadget roots remain future work; no playing-strength improvement is claimed.

See [P2 implementation/results](docs/obscuro_p2.md) for assumptions, complete
coverage and reproduction. The fixture inputs declare private information and
root weights; the reference does not infer them from live chess or implement
Resolve/Maxmargin root layers. Subsequent reference stages are recorded below.

### P3/P4 gated reference progress — updated December 4, 2026

- [x] P3: [persistent histories/blueprints](docs/obscuro_p3.md), 22 new tests;
  74 combined. Private observation/own-action conditioning, immutable profiles,
  coherent values/reaches/CFVs, remaps and reset decisions are verified on tiny
  multi-turn games. Reused/reset and independently cold-built games agree.
- [x] P3 recursive review: fixed passive-infoset double-counting by rejecting
  overlapping non-antichain frontiers, and fixed mutable numeric snapshot inputs.
- [x] P4: [gifts/Resolve](docs/obscuro_p4.md), 24 new tests; 98 combined.
  Old-path CFV gifts, alternate-value signs, grouped nonuniform root weights,
  conditional chance and an explicit hidden-root-preserving play/exit game pass
  independent exact-oracle checks on Python 3.9/3.13 with `-S`.
- [x] P4 recursive review: fixed mutable gift-trace constructor aliasing and
  strengthened chance-times-our-reach conditioning coverage.
- [x] P5 [Maxmargin/continuous transition](docs/obscuro_p5.md): 26 new tests,
  124 cumulative after recursive review. Explicit root-choice game, exact
  unnormalized blending, shared continuation/current-policy preservation and
  stale-context/receipt validation pass.

These are reference gates. First-turn/live sampled-node construction, general
zero-CF fallback, native solver/CFV/reuse integration and practical benefit are
not implicitly certified. The [stage ledger](docs/obscuro_stage_progress.md)
and [native capability inventory](docs/obscuro_native_readiness.md) keep those
boundaries explicit. No earlier stage's baseline evidence was rewritten.

Game theory and subgame construction. You own what game is constructed and which strategy is committed.
This is the original four-package split, not an estimate that both halves take
identical time. Cross-review is joint; implementation ownership stays explicit.
Task IDs J1–J4 map to original A1–A4.

| Area | Primary implementation owner | Review / handoff |
| --- | --- | --- |
| Subgame semantics, KLUSS, blueprint values, gadgets, move selection | Jesus | Akshat reviews solver-facing interfaces |
| Native tree storage/remapping, belief, solver, expansion, evaluator, concurrency | Akshat | Jesus reviews strategic semantics |
| `engine_v2.py`, `engine_profile.py`, cross-language boundary and shared fixtures | Coordinate per PR | Both review shared data/API changes |

Python starting points for Jesus are `vendor/misty/src/fow_chess/cfr/kluss.py`,
`blueprint.py`, `gadget.py`, and `purification.py`. Akshat starts with
`cfr/gt_cfr.py`, `tabular.py`, `walker.py`, `leaf_eval_stockfish.py`,
`p_enum/enumerator.py` (all under that package), and
`vendor/misty/fow_rust/src/lib.rs`. These are audit entry points, not guarantees
that each feature is implemented completely or can live in only one file.
Jesus requests native structural changes through the shared contract; Akshat
implements storage changes rather than both partners rewriting the Rust tree.


## Repository setup and joint foundation

Paths below are relative to the checkout root. The editable engine is in
`vendor/misty/`; the adapter is `bots/misty/arena.py` and course rules are in
`referee.py`. There is no upstream `bench/` directory in this snapshot.
Read [the development skill](.AGENTS/skills/fow-misty-development/SKILL.md)
for Rust compilation, import verification, Stockfish, tests and local games.
A clone does not include Stockfish, compiled extensions, trained checkpoints,
or historical datasets. Toy-game and interface work can proceed without them;
full game benchmarks need the appropriate runtime assets.

Keep both upstream v1.6 and the local `king-safe-prune-v1` baseline reproducible.
The names `misty-baseline` and `obscuro-repro` below are proposed profiles, not
claims that those new profiles already exist. No existing frozen run is changed.

**Foundation evidence and later native-integration checks:**

- [ ] Use the vendored Misty base commit `5ba2c31e52868ba79e34e3eb2e042e14847ab4a9` and record local changes; preserve its production profile as `misty-baseline` (proposed name). Create a separate `obscuro-repro` profile. Keep feature toggles for ablations.
- [ ] Read the entire paper, especially Appendix B (definitions), Appendix C (implementation), Appendix D (benchmarks), and Figures 8–12 (pseudocode). Use the original cited algorithms where the paper delegates details.
- [ ] Run the existing Python/Rust tests and build the release-mode Rust extension. Set `FOW_REQUIRE_RUST=1` so performance tests cannot silently use Python fallback. Record software versions, hardware, commit, seeds and configuration.
- [ ] Audit each parity item against the pinned source before changing it. Record source file locations, paper references, existing behavior, missing pieces and known ambiguities in `docs/obscuro_parity.md`.
- [ ] At native integration, compare the reference semantics with the actual backend APIs and add the smallest adapter/capabilities needed. No partner approval or shared-interface PR is required to start independent tasks.

## Shared interface and invariants

The paper determines algorithmic semantics. The following is optional integration pseudocode, not an existing API or a prerequisite for independent reference work. Reconcile it with the actual backend at native integration.

```text
BeliefProvider.update(observation_history) -> ExactBelief
BeliefProvider.sample_without_replacement(belief, excluded, count, seed) -> Positions

TreeStore.snapshot() -> SearchSnapshot
TreeStore.retain_and_remap(selection) -> TreeView, IdRemap
TreeStore.publish_expansion(parent, children) -> PublishedVersion

SubgameBuilder.build(belief, previous_snapshot, observations) -> SubgameSpec
Solver.solve_iteration(subgame_spec, tree_view, solver_state) -> IterationResult
Expander.expand(tree_view, strategy_snapshot, exploration_side) -> ExpansionResult

MoveSelector.select(iteration_result, stable_support, regime, seed) -> Action
```

| Object | Required semantics | Owner |
|---|---|---|
| `ExactBelief` | All feasible positions, completeness status, no hidden truth input | Akshat |
| `TreeView` | Active retained nodes, roots, legal actions, stable IDs and history-based infoset IDs | Akshat implements; Jesus specifies retention |
| `SearchSnapshot` | Tree version, both players' strategies, reach data / value summaries, provenance and observation history | Akshat implements; Jesus specifies needed data |
| `SubgameSpec` | Retained root nodes, information sets, chance weights, alternate values, gifts and both gadget root definitions | Jesus |
| `SolverState` | Local regrets, predictive state, policies and initialization/reset/remapping rules | Akshat implements; Jesus reviews cross-turn semantics |
| `IterationResult` | Last-iterate strategies, values, action counterfactual values, reach weights, gadget exit/margin diagnostics and iteration/time metadata | Akshat |
| `MoveSelector` | Regime-aware purification and seeded final action | Jesus |

**Invariants:**

- Information-set identity depends on observation/action histories, not merely a board hash. Identical boards can represent different histories and strategic knowledge.
- A node excluded by KLUSS must not affect the new game's objective or solver updates. A retained off-current-infoset strategy is not automatically frozen.
- Keep blueprint strategy separate from current optimizer state. A valid old policy does not imply that old cumulative regrets are valid for a new root distribution or objective.
- Define player perspective, sign convention, chance probabilities, counterfactual reach, utility units, terminal values and normalization in a shared mathematical spec. Specify behavior for zero reach.
- During a turn, both gadget games share the continuation tree and its strategies. Define which root-specific solver state remains separate and how switching works.
- A solver iteration sees a coherent published tree version. Expansion must never expose partially initialized nodes or infosets. Never mutate a strategy snapshot being consumed by another worker.
- Neither live API receives the actual hidden board. Full-information truth is available only to test fixtures and post-game grading.

To work in parallel, Jesus uses a reference single-threaded/mock solver and a small tree-store adapter; Akshat uses fixed synthetic subgames and mock `SubgameSpec` fixtures. Neither waits for the other's complete implementation.

## Your implementation checklist

### J1. Independent mathematical oracle and full KLUSS

**References:** Sections 3.1, Appendix B.2, Appendix C.6, subgame construction pseudocode.

- [x] Implement a small independent exact oracle for toy games: P1 normal-form
  rational LP vertex enumeration and pure-plan information constraints are
  implemented/tested. Sequence-form scaling and native parity remain separate.
- [x] Construct reference infoset connectivity with strict knowledge hops and
  separate descendant closure; P2 F04 regressions pass.
- [x] Build the reference order-2 continuation scope from an explicit current
  infoset and history forest; exclude irrelevant components and keep retained
  neighbor decisions free (P2 F04/F05).
- [ ] Connect observed multi-turn histories/native storage to that construction
  and verify optimizer/reuse semantics in P3 and native integration.
- [x] Implement reference retention/supplementation policy: preserve distinct
  compatible current-I histories and sample only the target shortfall, uniformly
  without replacement. F06 keeps 300 retained histories and tests the 244/8
  supplementation cases. Native belief/observation validation remains later.
- [x] Give newly sampled reference root descriptors unique singleton opponent
  infosets; preserve retained opponent partitions. Live tree expansion/gadget
  wiring still belongs to integration/P4.

**Acceptance:** Hand-built knowledge graphs, including links through descendants, retain exactly the intended nodes. Reoptimization can change retained neighboring strategies. Compare constructed subgames against a slow reference implementation.

### J2. Persistent tree and blueprint semantics

**References:** Appendix C.1 and Figures 8–12; Misty issue #11.

- [x] Audit the existing warm-reset/carry paths and implement conservative
  reference reset decisions; do not treat prior regrets as a valid blueprint.
- [x] Select reference survivors from complete private observation/own-action
  evidence, preserve logical histories and return explicit old/new mappings.
- [x] Freeze compatible reference policies and recomputed profile values as
  immutable blueprints, separately from optimizer state; zero reach is explicit.
- [x] Verify deterministic multi-turn reference fixtures and cold/reused exact
  solves of the same constructed game (P3).
- [ ] Adapt native storage/coverage diagnostics and replay native historical
  reuse regressions with real iteration/expansion budgets at integration.
  This reference completion does not assert a native reuse fix.

**Acceptance:** Multi-turn fixtures verify retention, invalidation and identity remaps. Compare recomputed counterfactual values and newly solved strategies with independent cold-start solves of the *same constructed game*. Reproduce prior reuse regression cases; report coverage and memory growth. Tree reuse need not improve every individual move.

### J3. Reach gifts and gadget games

**References:** Appendix B.2, C.1–C.3 and corresponding pseudocode.

- [x] Implement reference per-opponent-infoset old-profile alternate values and
  ancestor positive CFV gifts, with explicit provenance and signs (P4).
- [x] Verify reference new-root `min(leaf_us, previous_expected_us)` arithmetic.
- [ ] Wire live sampled-node insertion, first-turn construction and explicit
  zero-CF fallback before claiming a full live reproduction.
- [x] Implement the reference Resolve play/exit game with complete opponent
  root groups, conditional chance and nonuniform alpha (P4). Missing/zero-CF
  blueprint values fail explicitly; all-zero sequence reach has a labeled uniform
  alpha fallback. Native full-turn wiring remains an integration task.
- [x] Implement reference Maxmargin as an explicit opponent-root-choice game
  with the alternate-value payoff adjustment; exact mixed-game checks pass (P5).
- [x] Implement reference adaptive continuous root-policy blending from actual
  solver-supplied play/exit/Maxmargin policies; preserve its absolute weight
  scale and distinguish both endpoints from an intermediate blend (P5).
- [x] Keep one reference continuation shared across root gadgets and preserve
  current behavioral policies across mode changes, separate from old blueprint.
- [ ] Wire root optimizers, exact scope/CFVs and mode results into native search
  and validate against reference; these passing helpers do not implement PCFR+.

**Acceptance:** On small games, independently compute gifts and root probabilities; compare each gadget's solved objective with the LP oracle. Verify expected sign and normalization, and test switches in both directions without losing continuation strategies. Safety tests apply to exactly solved full common-knowledge reference gadgets where the theorem holds, not a blanket guarantee for approximate KLUSS.

### J4. Strategy purification and commit policy

**Reference:** Appendix C.7–C.8 and Figure 8.

- [x] Use the controller-owned last-iterate action probabilities in the reference path (P6).
- [x] Reference complete timestamp history tracks support after half the wall-clock budget; missing, unordered or stale receipts fail (P6).
- [x] Reference Resolve/intermediate modes select the top action. Exact Maxmargin endpoint retains the top plus up to two stable actions, transfers excluded mass to the top and samples exactly (P6).
- [x] Document C.8/Figure 8 interpretation, exact endpoint mixing, cutoff and tie rules in the [P6 report](docs/obscuro_p6.md).
- [ ] Disable custom move vetoes and other policy overrides in the reproduction profile; retain them in the baseline if originally enabled.

**Acceptance:** Unit tests for regime changes, unstable actions, ties, top-three selection, probability normalization and fixed-seed sampling. Cross-check empirical sampling frequencies against expected probabilities.

### P6 completion and next integration gate — December 4, 2026

P6 adds 26 tests, bringing the strict cumulative total to **150**, all passing
on CPython 3.9/3.13 with site packages disabled and no skips or expected failures.
Implementation and recursive semantic review completed before the parent rerun.
The P3→P6 fixture exercises retained histories, blueprint values, root grouping,
gadgets, transition and commit. [Detailed stage ledger](docs/obscuro_stage_progress.md).

This is bounded reference correctness. Commit currently requires the whole
shared frontier to be one own infoset; live KLUSS integration must identify the
actual current private infoset among neighboring infosets. First-turn/new-root
construction and general zero-CF handling also remain integration requirements.

The opt-in native prerequisite suite independently reproduced **2 passes and
2 failures**: root-order-dependent shared-infoset updates and updates outside
the existing KLUSS selection mask. Next: correct aggregated solver updates,
construct a genuinely scoped adapter game, integrate actual root policies and
P6 commit, then validate live belief/evaluator behavior and fixed-history replay.
A fresh scoped rebuild can bypass the mask issue; interface names or partner
approval do not block this route. Only after native correctness passes do we
measure runtime and balanced playing strength. No strength gain is established.

## Difficulty and execution plan

**Assessment:** this is a difficult, multi-week research-engineering project.
The hardest work is defining and preserving the right imperfect-information
subgame across turns, not writing the individual formulas. Existing Misty code
provides scaffolding, not verified parity. A rough planning allowance is
**20–40 focused developer-days** for this half, including verification and
integration, assuming Akshat's interfaces become available; this is an estimate,
not a delivery commitment. Match runtime, partner coordination and unresolved
paper details can extend calendar time. Re-estimate after the initial audit.

| Package | Difficulty | Main risk |
| --- | --- | --- |
| J1: oracle and KLUSS | High | A plausible connectivity graph can still construct the wrong game |
| J2: reuse and blueprints | Very high | Histories, reach, values and optimizer state become inconsistent across turns |
| J3: gifts and gadget games | Very high | Sign/normalization errors or an approximate gadget can silently change the objective |
| J4: purification | Moderate in isolation; high at integration | Correct probabilities still need the actual gadget regime and an unmodified commit path |

### Recommended implementation order

Treat each row as a small reviewable change or closely related PR series.
Acceptance is evidence-driven. P0 audit and P1–P6 reference work are delivered.
P7 and native solver equivalence remain open. Interface coordination happens
at native integration and does not block standalone reference tasks.

| Step | Work and deliverable | Verification before the next integration step |
| --- | --- | --- |
| P0 | Audit current behavior and record paper semantics/baseline evidence; document proposed reproduction behavior | Delivered: paper/code matrix, source/config/native identities, reproducible replay, documented baseline failures. No partner-approval or interface-PR gate |
| P1 | J1: independent tiny-game oracle and fixture format | Known game values and independently calculated best responses agree; oracle does not call the production CFR implementation |
| P2 | J1: reference KLUSS subgame construction using explicit histories | Exact retained membership, descendant connectivity, unfrozen neighbors and root supplementation match hand-built fixtures; excluded nodes cannot influence the objective |
| P3 | J2: persistent histories, blueprint snapshots and remap/reset rules | Multi-turn replay retains exactly compatible histories; independently recomputed CFVs agree; cold-start and reused solves of the same constructed game satisfy the same value/Nash-gap tolerances |
| P4 | J3: alternate values/reach gifts, then Resolve with its root distribution | Hand-calculated CFVs, gifts, signs and zero-reach cases agree; the constructed gadget's value and constraints match the independent oracle |
| P5 | J3: Maxmargin, then adaptive switching on a shared continuation tree | Each gadget separately matches its oracle objective; forced switches work in both directions without duplicating roots, changing identities or losing continuation policies |
| P6 | J4: connect audited purification to the actual final regime; isolate reproduction commit policy | Exact distribution and fake-clock support tests pass; end-to-end traces show the intended distribution reaches the final sampled move without a later policy override |
| P7 | Sequential integration, fixed-history replay and controlled game experiments | Correctness, runtime and playing-strength evidence are reported separately using the protocol below |

A small **J4 pure-function audit/test change can happen after P1**, while
Akshat works on the solver. It is a useful early, bounded task, but enable mixed
commit behavior only at P6, once real gadget safety/regime information exists.
Likewise, P4/P5 can be developed against synthetic snapshots while native reuse
is in progress. Concurrency is Akshat's later gate, not a prerequisite for this
sequential path.

### Confirmed audit observations and unresolved semantics

P0 executed the purification/scope helper observations below; their fixes are
still open. Position-key and runtime wiring limitations were inspected in
source, not reproduced as failures in every full-game path:

- `cfr/purification.py:purify_strategy` renormalizes selected probabilities.
  [Paper Appendix C.8](https://arxiv.org/html/2506.01242v2#A3.SS8) transfers excluded
  mass to the highest-probability action. For final probabilities
  `{a: .6, b: .3, c: .1}` with `c` excluded, a fixture should distinguish
  `{a: .7, b: .3}` from renormalization's `{a: 2/3, b: 1/3}`.
- `engine_v2.py` uses `select_regime(action_values)` when `max_actions == 0`;
  that helper uses an action-value gap. Audit how the actual gadget regime is
  exposed and consumed before changing commit behavior.
- `CarryoverBlueprint` stores values and reach in FEN-keyed maps. Construct two
  histories with the same board but different private information to establish
  where position keys are sufficient and where history-based infosets must be
  preserved. Do not replace all position caches indiscriminately.
- `kluss.py` traverses infoset links and parent/child edges. Derive expected
  scope independently from the paper's history/descendant definitions; tests
  that reproduce this BFS alone would not establish correctness.

Existing tests under `vendor/misty/tests/` cover these areas, including
`test_purification.py`, `test_kluss_connectivity.py`, `test_gadget.py`, and
`test_carryover_cfv_parity.py`. Retain their useful regressions, but separate
baseline-compatibility checks from paper-correctness checks. If a historical
expectation conflicts with the paper, document the evidence and keep the old
behavior available as a baseline instead of silently rewriting the expectation.

## Verifying correctness and actual benefit

A feature has three independent statuses: **mathematical correctness**, **live
integration**, and **measured benefit**. Passing one does not imply the others.
Do not mark a package fully verified just because tests pass or a few games win.

### Gate 1: independent mathematical checks

- Use hand-enumerated games and a small LP/exhaustive strategy oracle, independent
  of the production solver. Include asymmetric payoffs and nonuniform reach to
  reveal sign and weighting errors; symmetric examples alone can hide them.
- Compare values, best-response exploitability/Nash gap, feasible strategies and
  exact subgame membership. Different equilibrium policies can both be valid:
  do not demand identical action probabilities when equilibria are nonunique.
- Write fixture-specific tolerances and solver budgets before interpreting
  outputs. Distinguish finite-iteration approximation from an incorrect game.
- Add counterexamples for each defect: same board/different histories,
  descendants connecting retained knowledge sets, reset after a changed root
  objective, zero reach, newly sampled roots, and switches in both directions.
  A regression should fail for the demonstrated wrong behavior.
- Test gadget safety only in reference games satisfying its assumptions.
  Approximate KLUSS, estimated gifts, finite iterations and purification do not
  inherit a blanket full-game safety guarantee.

### Gate 2: prove the implementation is used during real play

Use fixed-work sequential replay first, with source and native binary identities
verified. Then run bounded protocol games for integration, not strength claims.
Record enough per-turn diagnostics to trace:

- active/retained/new roots, history-based infosets and completeness status;
- snapshot provenance, remap/reset events, blueprint coverage, CFVs and gifts;
- gadget root weights, exit/margin diagnostics and regime transitions;
- last-iterate probabilities, support cutoff time, purified distribution,
  sampled proposal and final committed move, including any overriding guard;
- belief time, search time, total decision time, nodes/iterations and peak memory.

A flag being enabled is not evidence that its branch ran. Fixtures must exercise
retention, supplementation, both gadget regimes and actual policy changes.
Required checks cannot silently skip because Rust or the evaluator is missing.
Have Akshat cross-review reach/CFV and remapping checks before native integration.

### Gate 3: determine whether the change helps

**Freeze the comparison before running confirmation.** Use a new output
identity and archive the source/configuration, native binary, evaluator/network,
hardware/thread limits, seeds, opponent identities and actual clock protocol.

Use these comparisons for different questions:

| Comparison | Question it answers |
| --- | --- |
| Candidate versus the same source/config with only the feature disabled | What is this change's incremental effect? |
| Complete candidate versus complete candidate minus one component | Does the component help once interacting pieces are present? |
| Complete candidate versus corrected native Misty | Is the resulting engine practically better than our current reference? |
| Corrected baseline versus historical upstream baseline | How much is explained by the pre-existing local guard correction? |

Hold Akshat's solver/evaluator version fixed within each comparison. Keep roots,
belief settings, evaluator and commit guards equal where they are controls;
when a feature intentionally changes retained roots or commit policy, declare
that difference. Do not credit gadget work for a simultaneous solver speedup
or a guard change. Evaluate full interacting bundles when an individual piece
cannot function meaningfully on its own; label that effect as a bundle.

Run **two budget views**: fixed iterations/expansions for algorithm diagnostics,
and equal actual game clocks for practical strength. Record the actual work
performed; equal iteration counts do not imply identical trees or compute.
Paper-style search-only budgets may be a separate experiment, clearly labeled:
[Appendix D](https://arxiv.org/html/2506.01242v2#A4) excludes belief enumeration
from the quoted main-loop budget. Our practical comparison charges total move
cost to the clock.

Use color-paired games with prespecified seeds and at least one frozen strong
reference. A broader frozen opponent panel tests whether gains depend on one
opponent. If openings or source histories are used, keep them causal and split
by game/history; reserve fresh confirmation seeds/opponents from development.
Smoke wins and retrospectively chosen favorable positions are not confirmation.

A reasonable **development screen is 32 color pairs (64 games)** per candidate
comparison, subject to measured cost. Use it to identify breakage, estimate
variance and choose the one recipe to confirm; it does not establish a small
strength gain. Estimate the confirmation budget from the paired variance and a
predeclared useful effect size (for example, 3 percentage points of score).
Small gains may need thousands of games. Choose the confirmation game count
before running it; do not repeatedly peek and stop after a favorable result.
If many candidates are tried, use fresh final confirmation rather than treating
the best development result's interval as selection-free evidence.

Report W/D/L and score `(W + .5*D)/N`, per-color/opponent results, failures and
forfeits, with 95% intervals accounting for color pairs and any shared seed or
opening clusters. For panel comparisons, report paired changes against the
same opponent mix. Use the agreed hypothesis and interval for the claim:

- **Stronger:** confirmation supports a positive score effect against the stated
  reference; separately assess whether the interval establishes a useful gain.
- **Faster without a material strength loss:** latency/throughput improves and
  the strength result meets a predeclared noninferiority margin. A nonsignificant
  score difference alone does not establish equal strength.
- **More faithful, benefit unproven:** mathematical checks pass, but gameplay
  evidence is inconclusive or practically unchanged. Keep this status explicit.
- **Regressed:** valid implementation loses strength or exceeds the practical
  resource budget. Retain the result and ablation; do not promote by default.

Promotion into a stronger-playing profile requires its stated practical gate.
A faithful reproduction feature may remain in the reproduction profile despite
unproven benefit, with measured results and limitations attached.

### What counts as landed

For each PR, record the paper requirement, code locations, a failing-before /
passing-after fixture, oracle/regression results, exercised runtime telemetry,
source/config hashes and remaining ambiguities. Record benchmark results only
when actually run; otherwise label them pending. Cross-review and merge the
change with its baseline/ablation switch. Track mathematical, integration and
benefit statuses separately in `docs/obscuro_parity.md` when that audit document
is created. At final integration, run the affected Rust/Python and protocol
suites and publish the frozen confirmation report in the appropriate history.
No individual feature is required to win every position or improve every game;
its claim must match the aggregate evidence and tested conditions.

## Order of work and partner handoffs

1. **M0:** Audit the code against the paper and record semantics, identities
   and toy-fixture expectations. Done locally. Reconcile representations with
   Akshat when integrating native code; do not wait for approval to build references.
2. **M1:** Build J1's independent oracle and KLUSS reference, then J2's
   retention/blueprint rules against a small mock tree store. Send Akshat
   concrete retained-node sets and remap/reset expectations.
3. **M2:** Integrate those fixtures with Akshat's stable IDs and scoped solver.
   Require multi-turn sequential replay and cold-start comparisons on the same
   constructed subgame before treating reuse as correct.
4. **M3:** Develop J3 on synthetic blueprint fixtures in parallel with storage
   work. Wire gifts, both gadgets and adaptive switching into the sequential
   engine, then J4 purification and the reproduction profile's commit policy.
5. **M4:** Review publication/snapshot semantics while Akshat enables workers;
   rerun strategic oracle/regression checks against both execution modes.
6. **M5:** Lead KLUSS/gadget/purification/reuse ablations and the strategic
   fidelity report. Use Akshat's fixed corpus and match harness; distinguish
   correctness from measured strength.

**Independent starting work:** the LP/exhaustive oracle, tiny knowledge graphs,
retention examples and gadget calculations need only synthetic games. Akshat's
production solver is not a prerequisite for those tasks. J3 may start with
mock blueprints before J2's engine integration; J4 can be unit-tested from
synthetic last-iterate strategies and timed support traces.

**Send to Akshat:** reference `SubgameSpec` fixtures; history-based infoset
identity rules; expected retained IDs and remaps; alternate values, reach gifts
and root probabilities; expected regime/move-selection behavior.

**Receive from Akshat:** complete-belief status and seeded sampling excluding
retained roots; stable tree IDs/snapshots; scoped solver results including
last-iterate policies, CFVs, reach and gadget diagnostics. Test against mocks
until each real interface is ready.


## Joint integration gates

Milestones are dependency-driven, not calendar commitments. Jesus and Akshat can progress independently until the integration gates shown below.

| Milestone | Jesus | Akshat | Gate |
|---|---|---|---|
| M0 — Foundation | Audit math; define toy games | Pin baseline; replay and profile | Audited starting point and independent fixtures; no partner-approval prerequisite |
| M1 — Independent work | J1 KLUSS + J2 reuse semantics | K1 solver/belief audit + K2 pruning | Reference subgames and solver pass independent correctness tests |
| M2 — First integration | Construct persistent subgames | Tree storage/remap + scoped solver | Multi-turn single-threaded search works; no silent state loss |
| M3 — Strategic parity | J3 gifts/gadgets + J4 purification | K3 expansion + evaluator | Complete sequential reproduction passes oracle tests |
| M4 — Systems parity | Review concurrent semantics; regressions | K4 parallel search + throughput tuning | Race-free integration, 256-root target, benchmark report |
| M5 — Experimental parity | Strategic ablations and analysis | Performance scaling and match runner | Joint reproducibility report; classify remaining gaps |

**Critical dependencies:**

```text
Paper semantics / audited baseline
    ├─ Jesus: KLUSS → persistent blueprint → gifts / gadgets → purification
    └─ Akshat: reference PCFR+ → pruning / expansion / evaluator → concurrency
                │                         │
                └─ stable tree IDs + scoped solve ─┘
                             ↓
                 sequential full engine
                             ↓
                 parallel full engine
                             ↓
                   matches and ablations
```

Akshat can develop concurrency infrastructure before M3 but should not enable it in the integrated reproduction until sequential semantics pass. Jesus can implement gifts and gadgets on synthetic blueprint fixtures before persistent tree integration. If Akshat changes storage or solver internals, Jesus's mathematical fixtures should still pass unchanged.

## Branches and review

- Use one fork, a tagged baseline commit, a shared `integration/obscuro` branch, and separate short-lived feature branches under `codex/jesus/` and `codex/akshat/`. Separate Git worktrees avoid overlapping local changes when both use Codex.
- Put the mathematical and interface contracts in `docs/`; put shared development instructions in `AGENTS.md`. Track task status in these two worklists; put joint interface decisions in the agreed `docs/` contract so they have one implementation source of truth.
- Jesus owns subgame policy, gadget, and move-selection modules. Akshat owns tree storage, evaluator, belief, CFR and expansion modules. Changes to shared data structures require both reviews before merging.
- Each PR must include the paper section being implemented, tests, benchmark comparison if relevant, remaining deviations and any configuration change. No giant all-features PRs.
- Use Codex on one task at a time with the supplied paper and cited prior work. Require code, tests and evidence, not only a summary claiming completion.
- Keep original behavior reproducible through profile flags. Do not force experimental features into the baseline to make a benchmark pass. Preserve the repository's GPL-3.0-or-later licensing obligations when distributing modifications.

## Shared evaluation and definition of done

### Correctness

- All parity checklist items have code references, independent tests and an explicit fidelity status: verified, approximate, missing or underspecified.
- No hidden information reaches live play; exact belief mode reports failure rather than silently losing valid states.
- Small-game LP/reference checks validate equilibria, gifts, gadget objectives, retained subgame membership and purification. Run Rust/Python parity, replay, concurrency and regression tests.

### Computational performance

Use a fixed corpus of opening, middlegame and endgame histories, plus self-play. Record hardware, CPU threads, commit, evaluator, seeds, profile, wall-clock budgets, and whether time includes belief enumeration. Report median/tail latency and variance as well as averages.

| Metric | Paper reference (Appendix D / pseudocode) |
|---|---:|
| Main search-loop budget | 5 s/move (belief enumeration excluded) |
| Root supplementation target | 256 |
| Mean search depth | 10.7 plies |
| Mean search tree nodes | 1,070,552 |
| Mean search infosets | 14,404 |
| Mean carried-over nodes | 181,421 |
| Mean carried-over infosets | 3,162 |
| Workers | 1 solver + 2 expanders |

Also track peak RSS, belief size/completeness, time spent enumerating beliefs, expansions/sec, CFR iterations/sec, nodes traversed/iteration, scoped-node count, sampled-root coverage (post-game only), blueprint coverage, last-iterate Nash gap and evaluator time. Paper statistics are reference measurements from its hardware and game distribution, not guaranteed thresholds on different hardware.

### Playing strength

- Compare original Misty vs each major milestone vs the complete reproduction at equal clock budgets; balance colors and pair seeds/openings where practical. Also test fixed iteration/expansion budgets to separate algorithmic gains from throughput.
- Report win/draw/loss counts, score = (wins + 0.5 × draws) / games, and confidence intervals. Use a pilot to estimate the required sample size; do not infer improvements from a handful of games.
- Reproduce paper-style ablations for KLUSS, purification, one-sided GT-CFR, nonuniform Resolve and evaluator strength. Add reuse, pruning, concurrency and belief-size ablations where useful.
- Test search-time scaling and compare against Obscuro or the prior ZS21 engine if an executable becomes available. Without that comparison or a strong controlled human benchmark, do not claim equivalent or superhuman strength.

**Deliverables:** Tested `obscuro-repro` engine/profile, reproducible benchmark scripts and results, per-feature ablation configuration, paper-to-code parity matrix, and a concise reproduction report describing known discrepancies. Algorithmic parity, computational parity and playing-strength parity must be assessed separately.

## Risks to track together

| Risk | Mitigation |
|---|---|
| Old regret state contaminates new subgame | Separate blueprint from optimizer state; explicit remapping/reset rules; oracle-backed replay tests. |
| Both partners rewrite the same tree code | Shared contract first; Akshat owns storage, Jesus owns retention policy; small reviewed interface PRs. |
| Increasing roots reduces search quality at fixed clock | Sweep sample size and solver throughput; tune only after correctness. |
| Parallelism increases overhead or introduces races | Keep reference sequential mode and profile before enabling concurrency. |
| Stockfish 14 details or implementation constants unavailable | Ask original authors for source/binary/configuration; document best-effort choices. |
| Full parity does not yield comparable strength | Obtain a comparable benchmark; report uncertainty instead of claiming success. |

The work is substantially separable, but not fully independent. The first tree/solver contract and the M2 integration gate are essential. The final strength target remains an experimental question, not a promise of reproducing the paper by implementing a checklist.

## References

- Zhang and Sandholm, [General search techniques without common knowledge for imperfect-information games, and application to superhuman Fog of War chess](https://arxiv.org/abs/2506.01242v2), especially Sections 3–4, Appendices A–D and Figures 8–12.
- [Misty repository](https://github.com/brianhliou/misty), [Issue #11: Obscuro parity](https://github.com/brianhliou/misty/issues/11), [Issue #6: Solver traversal and pruning](https://github.com/brianhliou/misty/issues/6), [technical write-up](https://brianhliou.com/posts/misty-fog-of-war-engine/).
- Brown and Sandholm (2015), *Regret-Based Pruning in Extensive-Form Games*; Farina, Kroer and Sandholm (2021), *Faster game solving via predictive Blackwell approachability*; Schmid et al. (2023), *Student of games*; Zhang and Sandholm (2021), *Subgame solving without common knowledge*. Consult the paper's bibliography for the original Resolve, Maxmargin and reach-solving references.

## Native fixes and integration follow-up — December 4, 2026

- [x] Fix both demonstrated native failures: aggregate shared-infoset updates
  under a frozen profile and enforce solver scope boundaries.
- [x] Add chance/opponent-reach tests, root-order invariance, zero-reach predictor
  preservation, scope-selection guards and chance-topology validation.
- [x] Initialize a fresh full-CFV/gadget infoset once at expansion; preserve its
  state when other hidden worlds expand. Legacy carryover flags retain their
  explicitly noncanonical compatibility behavior; the new path uses fresh
  optimizers and immutable blueprints.
- [x] Integrate one canonical native continuation with actual learned Resolve
  and Maxmargin policies, then send the last iterate to P6 without a veto.
- [x] Construct real course-chess games from exact private histories, preserve
  hidden information and explicit resource status, and handle public terminal
  evidence separately from identical board observations.
- [x] Extend the saved historical archive coherently outside the current scope;
  the three-own-turn regression catches the previous acting/leaf inconsistency.
- [x] Pin experimental SF14/network and parent MultiPV with the verified
  `tanh(cp/600)` mapping; error or explicitly count FoW-only material fallbacks.
- [x] Add the separate executable `bots/obscuro_native/arena.py`; preserve the
  existing Misty and JavaScript Obscuro wrappers.
- [x] Wire incremental native GT-CFR, partial-infoset values, retained roots,
  C.1 unseen-state supplementation and explicit old prefix reach provenance.
  Undefined values remain errors rather than invented fallback constants.
- [ ] Meet practical runtime/resource gates, then run balanced frozen-baseline
  strength comparisons and ablations. Four-ply smokes are protocol evidence.

Detailed commands, gate evidence and limitations:
[Native integration report](docs/obscuro_p7_integration.md).

### Final merged implementation checkpoint

- [x] Integrate Akshat's merged main, preserving both reports and all local work.
- [x] Reconcile chance/scope/promotion and cf-result/storage APIs in one native
  build; preserve the documented zero-reach scheduling distinction.
- [x] Replace full-layer reconstruction with one-history native publication;
  add exact Markov-state projection with repetition/castling/EP correctness.
- [x] Connect Akshat's FIFO publication approach to the gadget path, with two
  persistent independent evaluators and final fixed-tree solver refinement.
- [x] Expose the existing Misty CLI profile and run both colours through real
  course-wire games. The original JS Obscuro wrapper remains intact.
- [ ] Certify complete paper parity: resolve/report the evaluator domain and
  initialization/PUCT interpretation assumptions, finish long-game reliability,
  run 5-second scaling, and gather balanced strength/ablation evidence.

Commands, evidence and exact outstanding qualifications:
[Integrated runbook](docs/OBSCURO_RUNBOOK.md). Changes remain local/uncommitted.

### Focused paper-parity fix: first turn

The first move now goes through the actual Resolve/Maxmargin root games and
C.8 purification rather than a separate deterministic initialization bypass.
The initial approximate blueprint is the known public starting position as one
evaluated leaf; C.1's initial alternate values use that evaluation, never an
invented zero. Two targeted regressions cover both colours and the nonzero
public-start estimate. No broad suite was repeated for this change.

Remaining certification is limited to the explicit evaluator domain/printed
algorithm ambiguities and full-game computational/strength evidence listed in
`docs/OBSCURO_RUNBOOK.md`; new infrastructure is not a prerequisite.

## Completion plan narrowed by Jesus — December 4, 2026

This supersedes older requirements for full ablation campaigns or reproducing
published win rates before marking the implementation plan complete.

1. Match C.5 directly: SF14 parent depth-one MultiPV, the ZS21 six-pawn
   normalization, and correct terminals. Resolve the concrete surviving FoW-only
   children omitted by orthodox Stockfish; do not call material fallback parity.
2. Close only actual paper-to-code discrepancies. Follow prose/formulas where
   Figure8's mode condition and sampling line conflict with its purification
   description. Record genuinely unspecified initialization/counter conventions
   once; do not open another framework or design project.
3. Run a small set of complete games for both colours. Fix belief, history/reuse,
   publication, legality or clock failures that the games reveal. Short ply-capped
   smokes alone do not close this item.
4. Attempt the paper's computational setup: SF14,256root target,5-second main
   search budget,1solver+2expanders; measure belief enumeration separately.
   Record hardware,depth,nodes,carried nodes/infosets,memory and elapsed time;
   fix concrete bottlenecks rather than chasing identical hardware-dependent
   counts by changing the algorithm.
5. Use a short balanced comparison as a regression sanity check. Full ablations,
   large statistical strength campaigns and reproducing the published win rate
   are follow-up research, not implementation-completion gates.
6. Triage the two historical baseline tests: replace the hard-KLUSS test's obsolete
   starvation expectation with intended-behavior coverage after diagnosis; verify
   the golden trace's original machine/build/evaluator contract and preserve its
   original artifact. Never regenerate expected outputs merely to obtain green.

Done means the paper-defined mechanisms and evaluator path are implemented,
genuinely unspecified choices are documented, complete-game reliability is
established on the selected cases, and the paper-configured performance report
is delivered. This is distinct from claiming the published playing strength.
