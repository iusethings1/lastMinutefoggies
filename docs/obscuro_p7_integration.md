# Native corrections and experimental chess integration — December 4, 2026

**Historical finite-game stage:** the current merged incremental/three-worker
profile is documented in [OBSCURO_RUNBOOK.md](OBSCURO_RUNBOOK.md). The measurements
and earlier limitations below are preserved as stage evidence.

This follow-up implements Jesus's request to fix the two demonstrated native
failures and continue integration. It is a real native chess path, with explicit
finite development games; it is not yet the full incremental GT-CFR benchmark
reproduction or evidence of stronger play. P0 source snapshots, original binary,
manifest and raw results remain historical evidence, not regenerated expectations.

## Implemented behavior

- Full-CFV passes freeze each traverser's profile, accumulate counterfactual
  action advantages over all histories of a shared infoset, and clamp/update
  the minimizer once. Opponent and chance reach multiply contributions; own
  reach does not. Sampled baseline traversal remains separate.
- Full solver traversal respects scope boundaries; excluded nodes cannot receive
  optimizer updates. Native chance nodes and explicit scope/frozen-pass APIs
  support a fresh adapter-built game rather than relying on a selection mask.
- [Native adapter](obscuro_p7_adapter.md) compiles canonical information sets,
  shares one continuation optimizer between Resolve and Maxmargin, learns their
  root policies, and passes actual last behavioral policies to commit selection.
- [Chess builder](obscuro_p7_chess.md) uses the canonical referee, explicit private
  observation/own-action sequences and stable history IDs. Exact belief support
  never silently truncates; resource exhaustion is an error, not a posterior.
- [Live session](../analysis/obscuro_live.py) captures the solved immutable
  blueprint separately from native optimizer state. Subsequent moves derive
  gifts/groups from the old modeled paths, extend retained scope, preserve old
  ancestors and policies, and load only active continuations into a fresh engine.
- The commit API can identify the complete current private infoset inside a
  broader KLUSS frontier; it rejects selecting only one hidden history. Actual
  final-pass overruns retain the nominal half-budget cutoff and are traced.
- [Experimental wire bot](../bots/obscuro_native/arena.py) accepts only private course
  observations and our own actions. Its proposal reaches the wire without a
  king/material veto, opening book or fallback bot. The baseline Misty profile
  remains available separately.

## Evaluator correction

Obscuro C.5 specifies Stockfish14 parent-position depth-one MultiPV, with the
ZS21 normalization. [ZS21 Appendix D.1](https://arxiv.org/html/2106.06068v2#A4.SS1)
sets the scale to six pawns: **tanh(cp/600)**. The experimental evaluator pins
SF14 and the known `nn-3475407dc199.nnue` SHA-256, uses one thread, and logs binary,
network and normalization identity. This corrects the prior unresolved scale;
it does not change the baseline's historical scale500 evidence.

For each newly expanded infoset, one stable first history initializes its
behavioral policy at the best evaluated child; other hidden worlds cannot
repeatedly overwrite a shared minimizer. Existing blueprint behavior is an
explicit seed in a fresh optimizer, never reused cumulative regrets.

Stockfish does not score all FoW-legal/orthodox-illegal children. The default
experimental evaluator errors on missing scores. `--evaluator-fallback material`
opts into a counted material fallback with the same scale600; it is a declared
fidelity deviation. Terminal utilities always come from the course referee.

## Run the experimental path

Use a fresh CPython3.11+ environment with `chess`, `maturin`, and the native wheel
built from the current vendored source; follow the Misty development skill.
Do not run the frozen P0 extension and expect the new APIs to exist. The local
validation build is under `out/experiments/obscuro-native-integration-20261204`.
From the checkout root, an explicit bounded smoke command is:

```sh
PYTHONPATH="$PWD/vendor/misty/src:$PWD" python referee.py --trusted-local \
  --white 'python -u bots/obscuro_native/arena.py --stockfish out/external/stockfish14/src/stockfish --evaluator-fallback material --seed 1 --iterations 5 --max-nodes 250000 --telemetry out/smoke/obscuro-white.jsonl' \
  --black 'python -u uniform_random.py --seed 2' \
  --base-time 600 --increment 1 --max-plies 4 --output out/smoke/obscuro-game.json
```

The large clock is for development overhead, not a paper-style time control.
`--search-seconds` limits iterative solving only; construction, belief updates
and commit still count against the referee clock. `--iterations` also bounds
work. No search budget can silently turn an incomplete belief into an exact one.

Focused integration checks, with this same runtime/native module:

```sh
python analysis/obscuro_integration_checks.py --output out/checks/obscuro.json
# Reference-only gate, also usable without native/chess dependencies:
python -S analysis/obscuro_reference_checks.py --through P6
```

## Gate and remaining work

The two original native failures now pass. Additional native, independent-oracle,
private-history and two-turn chess tests were added; final source-hashed evidence
is recorded beside the build. Independent review found scope-selection crossing,
chance-relink corruption and zero-opponent-reach predictor issues; fixes require
regressions before the native gate is accepted.

Full upstream compatibility is also checked. Some old smoke fixtures merged
startpos and different own-pawn positions into one information set with different
legal actions. Those are invalid imperfect-information games. Full-CFV fixtures
are corrected to indistinguishable private worlds with explicit observation and
action-set assertions; strict native validation is retained. Expectations are
not weakened to admit variable-action infosets.

Remaining full-reproduction work is concrete:

1. Replace the finite construction schedule with two-sided incremental GT-CFR
   expansion, preserving private identities, original utilities and correct
   sequence-form CFVs when only some members of an infoset are expanded.
   This development builder keeps boundaries closed over acting infosets;
   neighboring roots are initially shallower but may expand for that closure.
2. Implement arbitrary unseen-history supplementation with explicit C.1
   singleton-opponent semantics and previous-search value provenance; general
   zero-CF fallback handling must remain explicit. The current session fails
   visibly if an observed path was not previously modeled.
3. Reduce allocation/copying and repeated model hashing, and measure belief,
   construction, solver, evaluator, commit and memory separately. Broad early
   knowledge sets can exceed even large development bounds; failed smokes are
   preserved, not scored as strategic losses.
4. Reconcile remaining historical baseline failures and run fixed-history
   parity/regression gates on the production-scale path. Then perform balanced
   frozen-baseline comparisons and KLUSS/gadget/purification/reuse ablations.

No passing helper, four-ply smoke or tiny-game Nash gap establishes a playing-
strength improvement. Correctness, runtime/resource usefulness and strength
remain separately reported conclusions.

## Final verification and observed resource limits

- **231 focused Python checks**: 153 core reference checks plus 78 actual-native,
  chess-builder, live-session and evaluator checks. The strict runner rejects
  missing dependencies, skips and expected failures; it records source/native
  and log SHA-256 values. Final receipt: `combined-final.json` under the run ID.
- **8 Rust tests** pass. Full upstream suite: **643 passed, 2 failed, 1 xfailed**;
  the two failures are the original P0 KLUSS-starvation characterization and
  evaluator-dependent golden trace, not newly hidden expected failures.
- A real SF14 four-ply wire smoke completes with both proposal and commit
  unchanged; this includes the second-turn learned gadget path. A three-own-turn
  native regression also validates the archived blueprint after every turn.
- Earlier broad white smoke: about 118k nodes and 90 seconds for the second
  decision. A narrower white smoke completes below 30k nodes. The black-side
  four-ply attempt exceeded **300k nodes** before its second commit; it is
  recorded as a resource/engine failure, not a strategic loss or clean match.
  These are development observations on different intermediate source versions,
  not a controlled throughput benchmark. The final protocol smoke preserves
  its own source snapshots under `protocol-final/sources`.
- The global-archive fix matters: checking only two moves missed an acting/leaf
  inconsistency outside the active frontier. The new three-turn test reproduces
  and prevents that failure; public terminal evidence has separate regressions.
- Original P0 binary/PDF/manifest/raw logs remain unchanged. Four live source
  paths differ from P0: native Rust, `gt_cfr.py`, and the two corrected invalid
  fixture files. Current Python reference/adaptor files carry separate hashes.

The runtime/resource gate is **not passed**, so full reproduction and balanced
playing-strength claims remain open. Efficient incremental GT-CFR with a correct
partial-infoset sequence representation is the next critical task; increasing a
node cap or interpreting a resource forfeit as a chess loss would not solve it.
