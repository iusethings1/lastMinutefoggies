# Jesus's Obscuro parity improvements

**Owner:** Jesus (original plan role A).
**Partner:** [Akshat's worklist](akshat_improvements.md).
**Status:** Planning only. All implementation and acceptance tasks remain open;
this document split does not start an experiment or authorize a plan milestone.

**Goal:** Extend [Misty](https://github.com/brianhliou/misty) into a faithful, reproducible implementation of Obscuro (Zhang and Sandholm), preserving the original engine as a comparison baseline. Achieve algorithmic parity first, then optimize toward the published computational and playing-strength results.

**Scope:** All components in the paper, including Appendix C and the search pseudocode, not just the headline algorithms. No new RL training or novel search techniques until the reproduction is validated.

**Primary sources:** [Obscuro paper, v2](https://arxiv.org/abs/2506.01242v2) (the supplied PDF); [Misty README](https://github.com/brianhliou/misty); [parity issue #11](https://github.com/brianhliou/misty/issues/11); [solver efficiency issue #6](https://github.com/brianhliou/misty/issues/6). The assignments, interfaces, milestones and acceptance tests below are proposed engineering decisions, not claims that these interfaces already exist in Misty.

## Your half of the work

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

**Do this together once before coupled feature work:**

- [ ] Use the vendored Misty base commit `5ba2c31e52868ba79e34e3eb2e042e14847ab4a9` and record local changes; preserve its production profile as `misty-baseline` (proposed name). Create a separate `obscuro-repro` profile. Keep feature toggles for ablations.
- [ ] Read the entire paper, especially Appendix B (definitions), Appendix C (implementation), Appendix D (benchmarks), and Figures 8–12 (pseudocode). Use the original cited algorithms where the paper delegates details.
- [ ] Run the existing Python/Rust tests and build the release-mode Rust extension. Set `FOW_REQUIRE_RUST=1` so performance tests cannot silently use Python fallback. Record software versions, hardware, commit, seeds and configuration.
- [ ] Audit each parity item against the pinned source before changing it. Record source file locations, paper references, existing behavior, missing pieces and known ambiguities in `docs/obscuro_parity.md`.
- [ ] Agree on the contracts below. Merge a minimal interface/fixture PR to the integration branch before splitting into feature branches.

## Shared interface and invariants

Jesus and Akshat should agree on a narrow interface first. The following is conceptual pseudocode, not a prescribed implementation language or existing API.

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

- [ ] Implement a small independent sequence-form LP or exhaustive strategy oracle for toy games.
- [ ] Construct information-set connectivity using the paper's history/descendant semantics.
- [ ] Build the order-2 retained subgame from the previous tree and new observations; discard irrelevant components and allow all retained strategies to be reoptimized.
- [ ] Preserve compatible old root histories. Request uniform new positions only to fill the paper's minimum infoset target of 256 when needed; do not treat 256 as a hard cap on retained nodes.
- [ ] Apply the paper's assumption of opponent perfect information at newly added roots.

**Acceptance:** Hand-built knowledge graphs, including links through descendants, retain exactly the intended nodes. Reoptimization can change retained neighboring strategies. Compare constructed subgames against a slow reference implementation.

### J2. Persistent tree and blueprint semantics

**References:** Appendix C.1 and Figures 8–12; Misty issue #11.

- [ ] Investigate the previous reuse implementation and its cross-subgame regret failure.
- [ ] Determine which prior histories/subtrees survive each observation; request storage remapping from Akshat.
- [ ] Carry forward compatible strategies and prior values as the blueprint, separately from optimizer state. Define valid warm starts and explicit reset conditions; document details not specified in the paper.
- [ ] Track previous expected value, opponent root infoset coverage and old-to-new identity mapping.
- [ ] Support deterministic replay with fixed seeds and iteration/expansion budgets.

**Acceptance:** Multi-turn fixtures verify retention, invalidation and identity remaps. Compare recomputed counterfactual values and newly solved strategies with independent cold-start solves of the *same constructed game*. Reproduce prior reuse regression cases; report coverage and memory growth. Tree reuse need not improve every individual move.

### J3. Reach gifts and gadget games

**References:** Appendix B.2, C.1–C.3 and corresponding pseudocode.

- [ ] Implement per-opponent-infoset alternate values from the old strategy profile and the paper's estimated reach gifts (profile CFVs, not substituted best-response CFVs).
- [ ] For newly sampled roots, apply the alternate-value rule using the leaf estimate and previous expected value.
- [ ] Implement Resolve with play/exit choice and the paper's nonuniform root distribution: half uniform over opponent root infosets, half proportional to blueprint opponent reach, with documented edge-case handling.
- [ ] Implement Maxmargin, with the opponent selecting the root infoset and the proper alternate-value adjustment.
- [ ] Implement adaptive switching between Resolve and Maxmargin during search; use the exit/safety condition described in the paper rather than an unrelated CVaR objective or opening-only switch.
- [ ] Keep the continuation tree and continuation policies shared across regimes.

**Acceptance:** On small games, independently compute gifts and root probabilities; compare each gadget's solved objective with the LP oracle. Verify expected sign and normalization, and test switches in both directions without losing continuation strategies. Safety tests apply to exactly solved full common-knowledge reference gadgets where the theorem holds, not a blanket guarantee for approximate KLUSS.

### J4. Strategy purification and commit policy

**Reference:** Appendix C.7–C.8 and Figure 8.

- [ ] Use last-iterate action probabilities.
- [ ] Track actions continuously in support after half the wall-clock search budget.
- [ ] Resolve: deterministically choose the highest-probability action. Maxmargin: allow up to three supported actions, including the top action; transfer removed probability mass to the top action and sample the result.
- [ ] Resolve any pseudocode/prose inconsistencies explicitly; do not blindly copy ambiguous lines.
- [ ] Disable custom move vetoes and other policy overrides in the reproduction profile; retain them in the baseline if originally enabled.

**Acceptance:** Unit tests for regime changes, unstable actions, ties, top-three selection, probability normalization and fixed-seed sampling. Cross-check empirical sampling frequencies against expected probabilities.

## Order of work and partner handoffs

1. **M0:** Agree with Akshat on histories/infoset identity, utility signs,
   reach definitions, snapshot fields and fixed toy fixtures. Record the math
   contract and expected oracle outputs before touching integrated behavior.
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
| M0 — Foundation | Audit math; define toy games | Pin baseline; replay and profile | Agree interfaces, fixtures and baseline |
| M1 — Independent work | J1 KLUSS + J2 reuse semantics | K1 solver/belief audit + K2 pruning | Reference subgames and solver pass independent correctness tests |
| M2 — First integration | Construct persistent subgames | Tree storage/remap + scoped solver | Multi-turn single-threaded search works; no silent state loss |
| M3 — Strategic parity | J3 gifts/gadgets + J4 purification | K3 expansion + evaluator | Complete sequential reproduction passes oracle tests |
| M4 — Systems parity | Review concurrent semantics; regressions | K4 parallel search + throughput tuning | Race-free integration, 256-root target, benchmark report |
| M5 — Experimental parity | Strategic ablations and analysis | Performance scaling and match runner | Joint reproducibility report; classify remaining gaps |

**Critical dependencies:**

```text
Shared interfaces / baseline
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
