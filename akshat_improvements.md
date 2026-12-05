# Akshat's Obscuro parity improvements

**Owner:** Akshat (original plan role B).
**Partner:** [Jesus's worklist](jesus_improvements.md).
**Status (December 4, 2026):** implementation from PR#1 is merged as main
`9790a19` and integrated with Jesus's search path. Original measurements are
preserved in [Akshat's report](docs/obscuro_akshat_results.md). The current
combined command, test counts and remaining parity qualifications are in the
[integrated runbook](docs/OBSCURO_RUNBOOK.md). The unchecked historical list below
is the original scope, not evidence that no code landed.

**Goal:** Extend [Misty](https://github.com/brianhliou/misty) into a faithful, reproducible implementation of Obscuro (Zhang and Sandholm), preserving the original engine as a comparison baseline. Achieve algorithmic parity first, then optimize toward the published computational and playing-strength results.

**Scope:** All components in the paper, including Appendix C and the search pseudocode, not just the headline algorithms. No new RL training or novel search techniques until the reproduction is validated.

**Primary sources:** [Obscuro paper, v2 — local PDF](docs/papers/obscuro_paper.pdf) ([version and provenance](docs/papers/README.md)); [Misty README](https://github.com/brianhliou/misty); [parity issue #11](https://github.com/brianhliou/misty/issues/11); [solver efficiency issue #6](https://github.com/brianhliou/misty/issues/6). The assignments, interfaces, milestones and acceptance tests below are proposed engineering decisions, not claims that these interfaces already exist in Misty.

## Your half of the work

Solver and systems engineering. You own how the constructed game is represented, solved and expanded.
This is the original four-package split, not an estimate that both halves take
identical time. Cross-review is joint; implementation ownership stays explicit.
Task IDs K1–K4 map to original B1–B4.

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

### K1. Baseline, game mechanics and solver verification

**References:** Appendix A, Section 3.2, Appendix C.7; PCFR+ reference paper.

- [ ] Build reproducible replay and self-play benchmarks; collect the metrics in the shared evaluation checklist below.
- [ ] Audit legal moves, visibility, observation updates and exact belief filtering, including Python/Rust parity. Fix the cap so exact mode never silently truncates the belief; surface resource exhaustion if necessary.
- [ ] Implement seeded uniform sampling without replacement, excluding already retained positions as requested by Jesus.
- [ ] Audit PCFR+ updates, counterfactual weighting, initialization, last-iterate and average-strategy diagnostics, and infoset aggregation.
- [ ] Implement the shared solver result interface and a stable reference single-threaded mode.

**Acceptance:** Ground truth always belongs to exact belief on test replays; exhaustive shallow histories match the independent oracle. Validate Kuhn poker value (-1/18 for the first player under standard payoff convention) and exploitability on small games using Jesus's oracle or independently known solutions. Measure both average and last-iterate Nash gap; do not assume last-iterate convergence is proven.

### K2. Scoped solving, partial pruning and throughput

**References:** Appendix C.6; Brown and Sandholm (2015), *Regret-Based Pruning in Extensive-Form Games*; Misty issue #6.

- [ ] Measure nodes in active scope versus nodes visited per pass. Ensure solver and expander operate on Jesus's same constructed subgame.
- [ ] Implement partial pruning according to the referenced algorithm; distinguish pruning based on zero counterfactual reach from additional negative-regret pruning variants. Verify compatibility with PCFR+ before enabling any additional pruning rule.
- [ ] Profile allocations, traversal, reach propagation, infoset indexing, evaluator costs and Rust/Python boundary overhead.
- [ ] Optimize data layout and traversal using measured bottlenecks; preserve a reference unpruned implementation for differential tests.
- [ ] Remove or relax the arbitrary expansion cap in reproduction mode once resource/time limits and progress checks are reliable.

**Acceptance:** Pruned and unpruned iterations agree on required updates where applicable, and converge toward the same reference equilibrium on fixed games. Show nodes visited per iteration and wall-clock improvement on representative retained subgames. Avoid treating KLUSS scope restriction alone as the paper's partial-pruning technique.

### K3. One-sided GT-CFR and Stockfish evaluation

**References:** Section 3.3, Appendix C.4–C.5 and expansion pseudocode.

- [ ] Verify alternating exploring player, opponent equilibrium policy, PUCT-style exploration, leaf sampling and local regret-minimizer initialization.
- [ ] Diagnose expansion starvation and ensure eligible unexpanded branches can be reached as required by the paper's exploration policy.
- [ ] Audit pinned Stockfish 14 against Appendix C.5: one parent-position
  depth-1 MultiPV call evaluates all new children, followed by the stated ZS21
  utility normalization. Depth-1 UCI is explicitly part of the paper, not itself
  a deviation. Verify missing chess-legal/FoW-legal move handling, terminal
  semantics, normalization and initialization; record remaining discrepancies.
- [ ] Use a persistent evaluator or direct integration if profiling supports it; retain original Stockfish configuration for ablations.

**Acceptance:** Small-game expansion tests cover each exploration side, action support and terminal states. Verify evaluation sign, determinism and king-capture semantics with test positions. Show the search expands beyond the old fixed cap without starving CFR.

### K4. Parallel solving and expansion

**References:** Section 3.4 and search pseudocode.

- [ ] Implement one solver worker and two expansion workers sharing the tree; preserve a single-threaded mode.
- [ ] Provide stable IDs/remapping and snapshots needed by Jesus's persistent tree. Define safe concurrent publication, duplicate-expansion protection, and immutable strategy reads.
- [ ] Avoid holding a global tree lock through an entire solve or evaluator invocation; release the Python GIL where appropriate.
- [ ] Stop expanders first, then allow the solver the final fixed-tree refinement window. Implement clock-aware budgets as documented; log unspecified scheduling constants as assumptions.
- [ ] Profile search scaling and memory use at 32, 128 and 256 sampled roots, including retained roots above the target. Keep exact belief enumeration time separate from main search-loop time.

**Acceptance:** No races, deadlocks, duplicate children or invalid IDs under stress. Fixed-work deterministic mode remains available. Concurrent results remain consistent with valid strategy/value checks; measure speedup and strength at the same time budget, not simply CPU utilization.

## Order of work and partner handoffs

1. **M0:** Reproduce the pinned baseline, establish the release-mode native
   build and replay/latency measurements, and agree on Jesus's toy fixtures and
   tree/subgame contract. Provide a minimal storage/result adapter first.
2. **M1:** Complete K1's rules/belief/PCFR+ audit in single-threaded reference
   mode. Use fixed synthetic `SubgameSpec` fixtures while Jesus builds KLUSS.
   Introduce K2 pruning only after the reference solver passes correctness checks.
3. **M2:** Deliver stable IDs, snapshot/remapping and scope enforcement. Integrate
   Jesus's retained-node fixtures with one solver, ensuring excluded nodes have
   no effect on updates. Require multi-turn replay with explicit belief status.
4. **M3:** Complete K3 expansion and evaluator work while Jesus adds gadgets.
   Make CFVs, reach, gadget exit/margin diagnostics and timing available through
   the agreed result interface; keep the sequential engine as the reference.
5. **M4:** Implement K4 workers and safe publication, then enable concurrency
   only after the full sequential engine passes the M3 gate. Measure traversal,
   throughput, evaluator cost and memory rather than CPU utilization alone.
6. **M5:** Lead fixed-corpus performance scaling and the balanced match harness.
   Supply reproducible metrics and ablation controls for Jesus's strategic report;
   write the systems/fidelity limitations and joint reproduction report.

**Independent starting work:** baseline replay, belief/rule fixtures, seeded
sampling, the reference PCFR+ solver and synthetic scoped subgames do not need
Jesus's full KLUSS implementation. Storage/publication prototypes can proceed
early, but concurrent integrated search remains behind the sequential gate.
K3 evaluator work can proceed alongside K2 profiling once utility semantics agree.

**Send to Jesus:** stable tree IDs and remap rules; coherent snapshots; complete
belief status and sampling; last-iterate/CFV/reach/gadget result fields; a
single-threaded solver adapter for his fixtures; reproducible timing reports.

**Receive from Jesus:** history/infoset semantics, retained-subgame and gadget
fixtures, reset/warm-start rules, oracle targets and purification requirements.
Do not infer these from board hashes or implement a separate subgame objective.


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

## Integration evidence from Jesus's continuation — December 4, 2026

[Native corrections/integration](docs/obscuro_p7_integration.md) now include
frozen per-infoset aggregation, chance/opponent reach, actual scope enforcement,
explicit native chance/frozen-pass APIs, and first-expansion-only initialization.
The reference adapter uses canonical private histories and fresh optimizer
rebuilds; missing particular export names did not require an upfront interface PR.

This does not mark this worklist complete. Legacy carryover's history-zero aliases
remain a compatibility limitation; variable-action information sets are rejected
on the corrected path. Production-scale GT-CFR/partial-infoset values, efficient
reuse, exact status, instrumentation and concurrency gates still need their own
verification. C.5's cited ZS21 normalization has now been verified as six pawns
(`tanh(cp/600)`), distinct from historical scale500. Coordinate these concrete
implementation boundaries during integration; no partner-approval gate is added.
