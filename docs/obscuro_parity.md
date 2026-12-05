# Obscuro parity audit — Jesus P0

Date: **December 3, 2026** (America/New_York).
Status: **P0 audit delivered; baseline limitations remain tracked for native integration**.
The earlier partner-approval/interface-PR gate was removed at Jesus's explicit
request. Independent reference work does not wait for Akshat's implementation.

**Current reference progress (December 4):** P1–P6 are delivered with
153 passing standard-library tests on Python 3.9/3.13 and recursive semantic
reviews. See the [stage ledger](obscuro_stage_progress.md). This is not native
parity or a strength claim. The frozen baseline native failures are historical;
[subsequent native corrections and bounded chess wiring](obscuro_p7_integration.md)
now pass those gates. P7 runtime/full reproduction and strength remain open.
No engine behavior, production profile, optimizer or training checkpoint was
changed. No playing-strength experiment or server job was launched.

**Subsequent P1 update, same date:** the independent tiny-game reference and
25 regression tests are now implemented in
[`analysis/obscuro_oracle.py`](../analysis/obscuro_oracle.py) and
[`analysis/test_obscuro_oracle.py`](../analysis/test_obscuro_oracle.py).
They pass on CPython 3.13 and CPython 3.9 (also with site packages disabled).
They cover known minimax values, unilateral best responses and toy
information constraints, not native solver/KLUSS equivalence. The following
P0 measurements and frozen manifest remain historical evidence; they have not
been rewritten to claim P1 coverage. Current tasks and all P0 finding followups
are in [Jesus's updated plan](../jesus_improvements.md).

## Outcome and evidence

We now have an audited starting point, a newly compiled release extension,
frozen upstream/corrected baseline identities, reproducible bounded histories,
and explicit proposed mathematical/API semantics. We do **not** yet have a
verified reproduction, an accepted partner contract, a new reproduction profile,
or evidence of playing-strength improvement.

- [Primary PDF](papers/obscuro_paper.pdf), arXiv v2, 29 pages;
  [version/provenance](papers/README.md).
- [Draft math/API contract](obscuro_contract.md): utility/CFV conventions,
  histories, KLUSS scope, gadgets, optimizer reset and interface handoffs.
- [Sixteen proposed reference fixtures](obscuro_fixtures.md), with numeric
  targets and counterexamples. These are specifications, not a finished oracle.
- [Versioned baseline manifest](obscuro_p0_manifest.json): source/reference
  hashes, resolved v1.6 settings, binary/evaluator identities, observed probes,
  bounded replay records and validation summary.
- [Reproducible audit driver](../analysis/obscuro_p0_audit.py).
- Local raw logs, frozen source and runtime assets:
  `out/experiments/obscuro-p0-20261203/`. This ignored directory is not supplied
  by Git; the small versioned manifest makes the identities/results portable.

Checkout HEAD when measured: `45f20e786bd2947556e0932b0ba45197cfca647e`.
The source hash map, rather than HEAD alone, identifies the measured working
tree. Misty upstream base: `5ba2c31e52868ba79e34e3eb2e042e14847ab4a9`.

## Runtime and baseline characterization

Built the vendored Rust source in release mode with the locked dependencies,
using a new isolated CPython 3.13 environment under the audit output directory.
The existing project `.venv` uses Python 3.9 and cannot load the historical
CPython 3.13 native artifact. Existing environments/binaries were left intact.

| Item | Observed value |
| --- | --- |
| Platform | Apple Silicon macOS; complete platform/Python strings in manifest |
| Rust tests | **6 passed**, 0 failed; doc tests 0 |
| Full upstream Python suite | **642 passed, 2 failed, 1 xfailed**, 645 collected; 27.59 seconds |
| Focused eight-file baseline suite | **99 passed, 1 failed**; 10.79 seconds; included in full suite, not additional unique coverage |
| Local corrected-guard tests | **8 passed**, 2.500 seconds |
| Native health | Import, required symbols and source/build freshness passed; confirmed the newly built extension was loaded |
| Upstream-guard history replay | Two fresh instances produced identical eight-ply records, 20 iterations per native decision |
| Corrected-guard history replay | Two fresh instances produced identical eight-ply records, 20 iterations per native decision |

The replay opponent always chooses the lexicographically first legal move.
Both arms used seed 3120301, root sample target 32 and belief cap 500,000.
Each replay contains four native decisions. These **four eight-ply replay runs**
are deterministic integration checks, not four complete evaluation games.
The two guard arms happened to have the same moves in this short prefix;
that does not establish equivalence of the policies or usefulness of a fix.
The existing guard regression fixtures separately exercise their distinction.

### Existing failures, preserved and independently rerun

1. `test_kluss_soft.py::test_hard_kluss_starves_singleton_belief` expects fewer
   than 50 expansions with a 200-expansion allowance. This build/evaluator
   produces **131**. The test's own description says its assertion deliberately
   characterizes an old starvation defect. It fails again in isolation; the
   other two soft-KLUSS tests pass. Do not infer that KLUSS semantics are now
   correct from spending more expansion budget.
2. `test_pick_move_golden_trace.py::test_pick_move_matches_golden_trace` fails
   again in isolation: at recorded ply 1, expected `e2e4`, observed `c2c4`,
   with later move/value/strategy differences. Its documented contract requires
   a matching machine/build, and the golden fixture lacks a complete evaluator
   identity. We ran Stockfish **14**, as used by our native campaigns; upstream
   CI provisions Stockfish **18**. This is a plausible configuration-sensitive
   mismatch, **not a proven root cause or a failure to dismiss**. Do not
   regenerate the golden fixture just to make it pass.

The full suite is therefore **not green**. No expected values or source were
changed to conceal these baseline failures. Their causes/expected environments
must be settled before claiming a clean integration gate.

Initial environment failures were resolved without engine changes: missing
Rust crates and Python audit tools were downloaded into the selected build/
runtime environment; the Rust test executable needed the Conda Python library
directory supplied only to its runner (setting it globally broke Homebrew
Cargo's own dependency resolution); Maturin required clearing `CONDA_PREFIX`
when an explicit virtual environment was selected.

### What the actual native v1.6 profile does

Resolved fields include `i_sample_size=32`, `kluss_k=2`,
`carryover_subtree=False`, `structural_carry=False`,
`resolve_blueprint='carryover'`, `gadget_iterative=True`, `gadget_alpha=True`,
`c1_fallback=True`, `gadget_opening_plies=14`, `severity_boost=8`,
`material_commit_guard=True`, adaptive catastrophe pruning and `win_fast=True`,
`expansion_budget=2000`, `early_stop=False`. All fields are saved in the manifest.

The audit driver clears unrelated ambient `FOW_` flags. History replay disables
clock allocation and uses an iteration limit rather than a wall-clock search
stop; these are explicitly **fixed-work characterization settings**, not the
production 180+2 benchmark. The baseline arms differ only in guard policy:
historical upstream versus local `king-safe-prune-v1`. Their source package is
the same; this does not recreate an old server binary/run exactly.

The proposed sequential reproduction configuration is specified in the contract
but **is not implemented**: exact belief/resource failure, retained-history
supplementation target 256, full scoped solving, immutable blueprint with
separate optimizer state, both root gadgets and continuous transition,
last-iterate purification, and no handcrafted commit overrides. Evaluator
ambiguities must be explicit. Merely toggling existing v1.6 fields would not
implement this configuration.

## Paper-to-code audit matrix

Paths below are relative to the repository root. Findings distinguish directly
observed helper behavior, statically inspected wiring and unverified semantics.
Passing an existing test is not proof that its expected behavior matches the
paper. Source locations are for the recorded hashes.

| Requirement and paper reference | Existing code / evidence | Fidelity status and required work |
| --- | --- | --- |
| Histories and own-action perfect recall, B.1 (pp.13–14) | `cfr/gt_cfr.py:112` uses player observation histories; native `lib.rs:2836` interns `(to_move, history_hash)`, `:2915` creates fresh roots with history 0, `:3368` rolls observation keys | **Partial / unverified across turns.** The tree has history machinery; this is not a complete persistent history/own-action contract. Verify any inference of own actions, new opponent singleton roots and collision handling with F03 before changing native indexing |
| Knowledge sets and downward closure, B.2/C.6 (pp.14–15,19–20) | `cfr/kluss.py:55,147` includes tree edges and `d<=k+1`; native `lib.rs:3045` uses cutoff `k+1` with analogous graph links | **Mismatch.** Paper `I^k` uses strict `d<k` over infoset links and treats descendant closure separately. Python six-node chain probe keeps depths 0–3 and drops 4–5; descendant closure retains all six. This is an abstract helper counterexample, not yet a native legal-chess regression |
| Retained subgame constrains solving and expansion, C.6/Fig.9/11 | `gt_cfr.py:2002` applies keep-set before leaf selection; `lib.rs:3426,3460` equilibrium traversal receives roots/weights without using the KLUSS keep-set | **Mismatch in scope enforcement.** Existing scope primarily filters expansion; excluding a node must also remove its influence on objective/updates. Akshat owns native enforcement after Jesus supplies F04/F05 |
| Retain compatible old computation and unfreeze neighbors, C.1/C.6 | `engine_v2.py:622` structural carry, `lib.rs:2749` capped EPD-deduped roots; v1.6 has both carry flags off | **Partial machinery, disabled in baseline.** Enabling flags is not the same as reconstructing the paper subgame. Keep retained-history identity and neighboring infosets; use explicit old→new mappings |
| Supplement to minimum 256, not cap carried roots, C.1/Fig.9 | `engine_v2.py:1039` samples target 32 in v1.6; `_structural_carry_roots(budget)` and native `build_carryover_roots` cap retained roots at budget | **Mismatch.** Carry compatible histories first, then supplement; do not discard 300 retained roots because the minimum target is 256. F06 defines expected counts |
| Blueprint profile separate from optimizer, B.2/C.1 | `gt_cfr.py:1684` selects resets; native `lib.rs:2664,2689` preserves infoset regrets/predictive state in warm paths | **Mismatch / reset validity unverified.** Retaining a valid policy does not establish valid cumulative regrets for a changed game. Use objective fingerprint and explicit reset rules; F07 |
| Previous profile values and reaches per opponent infoset, C.1–C.3 | `engine_v2.py:481,562` extracts position-keyed values/reach; `cfr/blueprint.py:194` accepts boards; same placement can overwrite a different history's value | **Approximate.** Need per-infoset aggregation, normalized versus CF quantities and provenance. With v1.6 carry disabled, saved-tree values are not populated; `c1_fallback=True` uses evaluator/previous-value fallback, not a genuine carried profile |
| Estimated per-infoset reach gifts, C.2/Fig.9 | `cfr/gadget.py:30` explicitly defers reach-gift term; constructor subtracts a global margin; no complete history-based estimator found in audited active path | **Missing in audited path.** Implement and independently check ancestor CFV advantages, positive parts and sign conversion (F08); scalar margin is not a substitute |
| Nonuniform Resolve root probabilities, C.3 | `gt_cfr.py:1432` implements half blueprint reach/half uniform; executed fixture reaches .9/.1 gives **.7/.3** | **Formula verified on a singleton-root fixture only.** Multiple histories per opponent infoset, reach provenance and chance conditioning remain unverified. Zero reach currently returns `None` meaning uniform fallback |
| Resolve root game, C.1/Fig.9–10 | `cfr/gadget.py:51` is a per-world follow/exit RM+ helper; `gt_cfr.py:1795` creates it from one blueprint value per sampled world | **Approximate.** Opponent infosets are not generally interchangeable with sampled worlds; use full toy-game objectives and the declared regret-minimizer update with Akshat. Root probabilities alone do not validate the gadget |
| Maxmargin and smooth transition, C.1/Fig.10 | `gadget.py:124` chooses a worst-world one-hot weight; `gt_cfr.py:1851,1902,1929` uses optional thresholded hard switch. `FOW_GADGET_MM_SWITCH` is not seeded by the frozen profile | **Mismatch.** Paper has a learned Maxmargin root policy and continuous `pmax` blend, sharing continuation strategies. A greedy worst-world update needs an equivalence argument; otherwise implement the root game |
| Last iterate, CFVs and coherent profile values, C.7/Fig.10–11 | `gt_cfr.py:2104` reads current strategy; action values are visit-averaged statistics. Native `eq_traverse` updates per-node/shared-infoset regrets during each root traversal (`lib.rs:2365,2422`), while paper accumulates infoset CFVs then updates | **Last-strategy readout present; profile-value and update-schedule parity unverified.** Do not use PUCT historical averages as profile CFVs without justification. F16 is a concrete Akshat/Jesus oracle handoff |
| Half-budget stable support and mass transfer, C.8/Fig.8 | `purification.py:51` renormalizes; checks `ranked[1:max_actions]` before stability filtering; `gt_cfr.py:1882,2064` records wall-clock half-budget iteration with an iteration-half fallback | **Observed distribution mismatch.** `.6/.3/.1` with last action unstable returns `2/3,1/3`, versus paper `.7,.3`. Second probe shows the fourth stable action is never considered when the second-ranked action is unstable. Cutoff behavior has machinery but still needs F14 edge cases |
| Commit regime is the actual gadget status, C.1/C.8 | `engine_v2.py:1330`, `purification.py:117`: auto sentinel uses action-value gap; default max support is 1. Subsequent guards at `engine_v2.py:1365–1407` can change the move | **Mismatch / disconnected semantics.** Maxmargin/Resolve status must reach selection. Existing no-mixing default can hide mixing defects. Reproduction needs a traced no-veto commit path; F15 |
| Exact belief and uniform supplementation, C.1/Fig.9 | `p_enum/enumerator.py:74` documents loss of truth guarantee when capped; native path supports uncapped mode, adapter `bots/misty/arena.py:61` requires integer cap. Default sampler `:192` is uniform without replacement | **Partial.** Uniform sampling exists; exactness/status/resource failure and retained exclusions need Akshat's interface. Baseline cap 500,000 is approximate when reached, not silently called exact |

All `cfr/` and `p_enum/` paths in the table are under
`vendor/misty/src/fow_chess/`; `lib.rs` is `vendor/misty/fow_rust/src/lib.rs`.
The code-path observations are not claims that failures were all reproduced in
full games. Rules, evaluator adaptations, pruning and concurrency are Akshat's
audit scope; this P0 inspected their interface implications, not full fidelity.

## Paper ambiguities and explicit implementation decisions

1. **Figure 8 conflicts with its prose:** `pmax=0` is labeled Resolve in its
   comment, while Figure 10 makes `pmax=0` the Maxmargin endpoint; the final
   sample names the original policy after constructing `pi_play`. C.8 clearly
   distinguishes deterministic Resolve and mass-transferred stable Maxmargin.
   The contract proposes prose-consistent selection; review endpoint tolerance
   and intermediate-blend handling before implementation.
2. **Figure 12 line 21** refers to `ha` after descending to `h`; expansion player
   identity must be derived explicitly from the node being expanded. This is
   an Akshat interface note, not permission to copy the line uncritically.
3. **First move, zero reach, ties and empty timed support** need explicit
   engineering behavior. B.2 says no blueprint is needed on the first move;
   do not silently treat a constant fallback as an exact paper instruction.
4. **Old regrets under a changed subgame** have no blanket reuse justification.
   Default proposal is reset while preserving coherent blueprint policies and
   compatible structure; warm-start exceptions need evidence.
5. **Evaluator fidelity remains unresolved:** our UCI depth-1 Stockfish path,
   normalization and guards are recorded, not assumed identical to all paper
   evaluator adaptations. Investigating cited algorithms and evaluator details
   is later targeted work, not a reason to defer the independent toy oracle.

## Joint handoff and next step

**Done locally:** paper/source audit, source and binary identities, actual v1.6
configuration characterization, release build, test baseline with failures
preserved, repeated fixed-work histories, executed helper observations, draft
contract and sixteen reference fixture designs. No J1–J4 implementation task
has been checked off.

**Native integration followups, not P0 blockers:** reconcile the actual backend
representations with our reference semantics and add adapters/missing capabilities;
diagnose the recorded test failures in the supported environment. The earlier
proposal to require partner contract approval and a separate shared-interface PR
before independent work is superseded. No partner agreement is presumed. The
reproduction profile's missing behavior still belongs to later implementation.

**Next task at the original P0 handoff (historical): P1, the tiny-game oracle.** Implement F01/F02 first
using independent exact enumeration/LP support, then add extensive-form
information-set fixtures and best-response/Nash-gap checks. Use those outputs
to lock F04/F05 and the root-gadget examples before native integration.
Akshat can review the draft and work on native index/scope/update-schedule
fixtures concurrently. Jesus can proceed with the independent oracle without
waiting for a complete native solver, and representation/capability coordination happens when native code is wired. Pure J4 audit fixtures are a small follow-up after P1; do not enable
mixed live play before gadget integration.

No change has yet earned a **playing-strength benefit** claim. Later feature
ablations and fresh confirmation games remain required by Jesus's worklist.

## Reproduce the local audit

See [the Misty skill](../.AGENTS/skills/fow-misty-development/SKILL.md) to build
a matching runtime. For this run, from the repository root:

```bash
audit_python="$PWD/out/experiments/obscuro-p0-20261203/runtime/bin/python"
export PYTHONPATH="$PWD/vendor/misty/src:$PWD"
export FOW_REQUIRE_RUST=1
export FOW_STOCKFISH="$PWD/out/external/stockfish14/src/stockfish"
export PATH="$(dirname "$FOW_STOCKFISH"):$PATH"
"$audit_python" -m fow_chess.rust_health
"$audit_python" analysis/obscuro_p0_audit.py --output out/experiments/obscuro-p0-20261203
"$audit_python" analysis/obscuro_p0_audit.py --replay-guard upstream --output out/experiments/obscuro-p0-20261203/replay-upstream.json
"$audit_python" analysis/obscuro_p0_audit.py --replay-guard king-safe-prune-v1 --output out/experiments/obscuro-p0-20261203/replay-corrected.json
"$audit_python" -m pytest -q vendor/misty/tests
"$audit_python" -m unittest bots.misty.test_king_safe_prune -v
```

The audit refuses to overwrite an existing source snapshot with changed bytes;
use a new output directory after implementation changes. On this macOS/Conda
host, Rust tests were run using a Cargo target runner with the Python library
path applied to the test executable only:

```bash
CARGO_TARGET_AARCH64_APPLE_DARWIN_RUNNER='env DYLD_LIBRARY_PATH=/Users/jesuscaraball0/miniforge3/lib' \
PYO3_PYTHON=/Users/jesuscaraball0/miniforge3/bin/python3 \
CARGO_TARGET_DIR="$PWD/out/experiments/obscuro-p0-20261203/cargo-target" \
cargo test --locked --offline --manifest-path vendor/misty/fow_rust/Cargo.toml
```

That last path is recorded historical runtime provenance, not a portable
contributor default; use your own Python installation's library path if needed.

## Merged partner work and current profile

Akshat main `9790a19` is integrated. His original measured report is preserved
in [obscuro_akshat_results.md](obscuro_akshat_results.md); the current runnable
profile, final gates and outstanding certification items are in
[OBSCURO_RUNBOOK.md](OBSCURO_RUNBOOK.md). This P0 audit remains historical.
