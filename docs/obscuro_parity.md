# Obscuro parity matrix

Paper: Zhang and Sandholm, arXiv [2506.01242v2](https://arxiv.org/abs/2506.01242v2).
Work split: [akshat_improvements.md](../akshat_improvements.md) (K1–K4) and
[jesus_improvements.md](../jesus_improvements.md) (J1–J4).

**Status values:**
- **verified:** an independent test exists.
- **approximate:** behaviour is close, but it deviates or is untested.
- **missing**
- **underspecified:** the paper leaves the detail open, and this doc records the choice made.

Code paths are relative to `vendor/misty/` unless they start with `bots/`, `experiments/` or `docs/`.
Line numbers refer to tag `misty-baseline-5ba2c31-local`.

## Baseline and environment (M0)

**Engine source**
- `vendor/misty` is upstream `5ba2c31e52868ba79e34e3eb2e042e14847ab4a9` with no local edits. It was imported in commit 45f20e7.
- The local behaviour change is `king-safe-prune-v1` (`bots/misty/king_safe_prune.py`). It is installed at runtime by `bots/misty/arena.py`.
- Tag `misty-baseline-5ba2c31-local` marks this state. Branch `integration/obscuro` starts from it.

**Development environment (Akshat's machine)**
- conda env `obscuro` with Python 3.12.16; rustc 1.100.1; maturin 1.16.0. The release `fow_rust` extension is built with `maturin develop --release --locked`.
- Hardware: 28 CPU threads and 31 GB RAM.
- Stockfish: the binary in use is **Stockfish 19**. It is a development stand-in: the pinned-baseline numbers and K3 parity need Stockfish 14 with `nn-3475407dc199`, and the paper uses SF14 (see K3).

**Test results**
- `pytest vendor/misty/tests`
  - Without Stockfish on PATH: 561 passed, 83 skipped (all because Stockfish was missing), 1 xfailed.
  - With SF19 on PATH: 641 passed, 3 failed, 1 xfailed.
  - All 3 failures are Stockfish-version dependent. The belief sizes |P| still match the recorded goldens; only search values differ.
    - `test_pick_move_golden_trace` was recorded with a different machine and Stockfish build. Its docstring says it is a same-machine gate.
    - `test_merged_eq_equiv::test_merged_eq_converges_like_two_pass` picks d2d4 vs e2e4 on a near-tie.
    - `test_kluss_soft::test_hard_kluss_starves_singleton_belief` gives 196 expansions, where the test expects fewer than 50.
- `cargo test`: 6 passed. `bots.misty.test_king_safe_prune`: 8 passed.

**Gates**
- **Baseline-preservation gate on this machine:** `python -m experiments.obscuro.local_golden check`. It replays the same harness as the vendored golden test against a machine-local SF19 trace (`out/obscuro/golden/`). Two consecutive runs matched exactly, so search is deterministic here.
- **Native enforcement:** `FOW_REQUIRE_RUST=1` is now enforced by `bots/misty/arena.py` and the bench harness (`require_native`), which also requires the `PEnumState` and `EqEngine` classes.
  - Proposed joint PR: also enforce it in `EngineV2.__init__`. Today `engine_v2.py:235` only warns.

**Benchmark**
- `python -m experiments.obscuro.bench_replay` replays the 10 games in `tests/fixtures/games/fow-eval-seed1` from both sides.
- It records belief update time separately from search-loop time, plus iterations, nodes, infosets, belief size and status, and peak RSS.

## Akshat (K1–K4)

| Item | Paper | Code | Current behaviour | Gap | Status |
|---|---|---|---|---|---|
| Exact belief, no silent truncation | §5 "stores at all times the entire set of possible states"; mean 17,264 | `p_enum/enumerator.py:83-86, 375-386`; `bots/misty/arena.py --belief-cap` | Exact only when `max_size=None`. The arena always passes an integer cap. Above the cap the belief is downsampled uniformly (bottom-K in Rust), and the only signal is a log warning plus counters. | Exact mode must report resource exhaustion rather than truncate. Belief status must be explicit. The arena needs an exact option. | missing (K1.1) |
| Belief correctness (rules, visibility, filtering; Python/Rust parity) | App. A | `tests/test_p_enum_*`, `test_rust_diff_*`, `test_rules_chess_parity.py` | Golden traces and differential Rust/Python tests exist. | No oracle independent of Misty's own rules code (e.g. the course `referee.py`) for exhaustive shallow histories. | approximate (K1.2) |
| Root sampling without replacement, excluding retained roots | §C.1 "sampling at random without replacement"; MinInfosetSize 256 | `enumerator.py:192-222` `sample_root_fens`; `gt_cfr.py:936` | Seeded `rng.sample` over indices, without replacement; i=32 in v1.x. | No exclusion set for roots that are already retained. | approximate (K1.3) |
| PCFR+ update | §3.2, §C.4 | `fow_rust/src/lib.rs` `eq_traverse` (regret update ~:2422), `eq_traverse_merged`; new `eq_traverse_cf` / `equilibrium_pass_cf` | **Legacy passes are not a valid CFR update:** regret `r = av - v` is not weighted by counterfactual (opponent) reach below the root, and `max(R + r, 0)` is applied per node visit, so later nodes of an infoset see a different iterate. Evidence (`tests/test_eq_pass_cf.py`): loading Kuhn into `EqEngine` as 6 roots, the two-pass full-CFV and merged passes plateau at Nash gap ≈ 0.33 (sampled: ≈ 0.66) after 2000 passes; the reference reaches 6e-9. The new opt-in `equilibrium_pass_cf` (cf-reach weighted, deferred per-infoset update, explicit root weights) matches `cfr/reference_pcfr.py` iterates to 1e-12 and converges (gap < 1e-6). | Wire `equilibrium_pass_cf` into the GT-CFR driver behind a toggle (default off) and benchmark it; gadget-weighted and merged variants still use the legacy update. | verified for the new pass (K1.4); legacy: deviation |
| Full-width traversal | §C.4: the solver works on the game tree; summarised Fig. 11 skips only opponent-zero-reach nodes | `lib.rs:2359-2462` | The opponent node uses **external sampling** (one child per visit) unless `full_cfv_backprop` is set, which only happens with the Resolve gadget (`engine_v2.py:401`). | Deviation: the paper is full-width. | approximate (K1.4) |
| Read-out strategy | §C.7: last iterate of PCFR+ | `gt_cfr.py:2103` `current_strategy` | Reads the *predicted* strategy `[R + last_r]^+` (the next iterate), not the last played iterate (`last_strategy`). No average strategy is kept. `last_strategy` of the perspective player is overwritten during the opponent's pass with the *next* iterate, so it is not the strategy played in the final pass. | Decide: last iterate = `last_strategy`. Average and last-iterate Nash-gap diagnostics are missing. | approximate (K1.4/K1.5) |
| Local initialisation at a new infoset | §C.5: "placing all weight on the best child of z as evaluated by Stockfish" | `lib.rs:3200-3240` `seed_expansion` | Sets regret 1 on the best child and 0 elsewhere. It does this on **every** expansion, overwriting accumulated regrets at an infoset that other nodes already share. | Seed only on the first creation of an infoset. Confirm the semantics with Jesus. | approximate (K1.4) |
| Solver result interface (last iterate, values, CFVs, reach, diagnostics) | §C.7–C.8 | `gt_cfr.py:751-790` `MultiRootGTCFRSolution` | Root strategy, action values, iteration count, `t_half`, component timings. | Per-infoset CFVs, reach weights, average strategy and Nash gap are missing. | missing (K1.5) |
| Kuhn / small-game validation | §C.7 | `cfr/reference_pcfr.py`, `cfr/exploitability.py`, `tests/test_reference_pcfr.py`, `tests/test_eq_pass_cf.py` | Reference full-width PCFR+: Kuhn value −1/18, P1's unique equilibrium actions, average gap 5.9e-9 at 2000 iterations, last-iterate gap reported separately; exact matching-pennies gaps; a nonuniform multi-root chance game; zero-reach rule. `EqEngine` is exercised on Kuhn via `add_node`/`link_children`. | Leduc-sized fixture and Jesus's LP oracle when available. | verified (K1.4) |
| Partial pruning | §C.6 remark 2 (cites Brown & Sandholm 2015; not defined further) | — | None in `EqEngine`. KLUSS keep-sets only restrict leaf selection. (`FOW_NO_PRUNE` refers to belief-update pruning, which is unrelated.) | Implement zero-reach pruning first and keep it separate from negative-regret pruning. | missing; underspecified (K2) |
| Scope counters (nodes in scope vs visited) | §C.6 | `lib.rs` `tree_kluss_sizes`, `memory_stats` (`:3692`) | Total nodes and the keep-set size are available. | No per-pass visited count. | missing (K2.1) |
| Expansion cap | — | `engine_profile.py:406` `expansion_budget=2000`; `gt_cfr.py:1959` | The fixed budget stops expansion after 2000 leaves; the paper averages 1.07M nodes per search. | Lift in `obscuro-repro` (joint profile) once time guards are in place. | approximate (K2.5/K3) |
| Exploring player alternation | §3.3 (odd/even iterations); §C.4 fn. 15 (after every expansion); the two disagree | `gt_cfr.py:2007, 2025` `t % 2 == 0` | Alternates per iteration. | Record which reading is used. | underspecified (K3) |
| Expansion policy ½ x̃_Max + ½ x̃_PUCT | §C.4 (C = 1; check the printed constant in the PDF) | `lib.rs:2962-3030`; `gt_cfr.py:214-215`, `lib.rs:2300-2301` (`PUCT_C = 1.0`) | ½ uniform over the support + ½ PUCT argmax for the explorer; the opponent samples its current strategy. | Check against Fig. 12. Check starvation. | approximate (K3) |
| Leaf evaluator | §C.5: Stockfish 14, MultiPV, **depth 11**, clamped to [−1, 1] as in ZS21 | `cfr/leaf_eval_stockfish.py:470-473` (depth `FOW_SF_LEAF_DEPTH`, default 1), `:67` `tanh(cp/500)` | SF14 in the pinned campaign (SF19 in development), depth 1, MultiPV, tanh scaling, mate = ±10000 cp, terminal king capture = ±1. | Depth 1 vs 11. The utility formula is underspecified (ZS21 clamp). | approximate (K3) |
| Stable tree IDs, snapshot, remap | §C.1 (previous tree and strategy carried over) | `gt_cfr.py:1678-1689` `reset_tree`; `lib.rs:2635` | The tree is reset every move. Carryover modes exist but are off from v1.2. | Stable IDs, `retain_and_remap` and immutable snapshots are missing. | missing (M2) |
| Opponent information at roots | §C.1: "At newly-added nodes h, the opponent is assumed to have perfect information" | `lib.rs:2913-2915` (roots get history hash 0 for both sides) | Opponent infosets after the roots depend only on the opponent's observations, so different root worlds can share an opponent infoset. | Probable deviation. Infoset semantics are Jesus's (J1); storage support is Akshat's. | approximate (raise with Jesus) |
| Concurrency: 1 solver + 2 expanders, expanders stopped first | §3.4 | — | Single-threaded; the GIL is never released (no `allow_threads`); Rayon is used only for the belief. | All of it. | missing (K4) |
| Time budget | App. D: 5 s main loop, excludes belief enumeration | `bots/misty/arena.py` (`--budget`); `cfr/time_manager.py` | v1.6 campaign: 0.5 s; the budget excludes the belief update. | Parity runs use 5 s. | approximate (M5) |

## Jesus (J1–J4)

To be filled by Jesus: KLUSS, persistent blueprint, gifts and gadgets, purification.

## Open questions for joint review

1. Opponent perfect information at new roots (row above). This needs a history definition from J1 before storage changes.
2. Regret-seed overwrite at shared infosets. Is "first strategy" per infoset or per node?
3. The read-out iterate: `last_strategy` or the predicted strategy. §C.7 says "last iterate".
