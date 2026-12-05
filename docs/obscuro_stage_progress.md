# Gated continuation of Jesus's Obscuro work

Started December 3, 2026 at Jesus's explicit request to continue P3 and then
dependent tasks with recursive subagent implementation/review. No upfront
partner approval or interface PR blocks reference work. Native capabilities
and practical strength remain separate, real gates.

## Gate ledger

| Stage | Current result | Evidence / limits |
| --- | --- | --- |
| P0 audit | Delivered | Frozen evidence; two upstream native baseline failures remain tracked, not hidden |
| P1 exact oracle | Reference pass | 25 tests, independent minimax/BR values and information constraints |
| P2 KLUSS continuations | Reference pass | 27 tests; 52 combined; synthetic scope/retention/supplementation |
| P3 reuse/blueprints | Reference pass | 22 new tests; 74 combined on Python 3.9/3.13 with `-S`; recursive semantic review completed |
| P4 gifts/Resolve | Reference pass | 24 new tests; 98 combined on Python 3.9/3.13 `-S`; recursive semantic review passed |
| P5 Maxmargin/transition | Reference pass | 26 new tests; 124 combined on Python 3.9/3.13 `-S`; recursive review passed |
| P6 purification/commit | Reference pass | 26 new tests; 150 cumulative on Python 3.9/3.13 `-S`; recursive semantic review and parent reruns passed |
| P7 integration/benefit | Native corrections and bounded chess integration delivered; runtime/full reproduction open | [Integration report](obscuro_p7_integration.md); corrected build passes original native failures, real wire smoke and three-turn blueprint regression; no strength claim |

Each implementation stage owns distinct files. Its child reviewer checks
mathematical semantics and counterexamples after the initial test pass.
Findings must be fixed and suites rerun before advancing. Parent/root also
reruns the combined suites and records limitations rather than treating a
passing helper as production certification.

## P3 findings and completion

Implemented private observation/own-action evidence, observation-conditioned
survivor selection, immutable blueprint policies, exact frozen-profile
node/root values and separate realization reaches, player-specific CFVs and
normalizers, old/new handle remapping, explicit rebase weights and conservative
objective-dependent optimizer reset decisions. Tiny reused/reset games agree
with independently rebuilt cold games in value/Nash-gap checks.

The child reviewer found two substantive defects, both fixed with regressions:

1. A passive infoset spanning an ancestor and descendant double-counted CF
   reach. The supported reference representation now explicitly requires
   stage-distinguished antichain information frontiers and rejects overlap.
2. Accepted mutable numeric-like utilities/probabilities could change a captured
   snapshot. Capture now copies/canonicalizes them to immutable `Fraction`.

Historical reach/gifts must come from the old modeled snapshot containing the
relevant paths/root layers, not a rebased game's roots. The reference does not
reconstruct omitted pre-root player reach from private tokens or arbitrary
chance weights. [P3 report/API handoff](obscuro_p3.md).

No native source, production profile, checkpoint, scored chess game or server
job has been changed/launched by the reference stages recorded above.

## P4 findings and completion — December 4

Implemented old-path positive CFV gift estimates, conditional retained alternate
values, new-root minimum arithmetic, nonuniform per-infoset Resolve alpha and
within-infoset chance conditioning, and an actual play/exit extensive-form
gadget solved with the independent oracle. Complete opponent root groups and
the original continuation information constraints are preserved.

The recursive reviewer found/fixed gift-trace aliasing through direct mutable
constructor inputs. A stronger fixture now tests actual chance-times-our-reach
weights `.2/.3` normalizing to `.4/.6`, not only unequal chance probabilities.
Both runtimes and the root strict cumulative gate pass 98 tests with no skips
or expected failures. [P4 report/API](obscuro_p4.md).

First-turn initialization, live sampled-node insertion and general zero-CF
fallback construction remain explicit unsupported boundaries, not fabricated
blueprint values. Manual fixture root groups do not certify historical
provenance. The full production/native and benefit gates remain open.

## P5 findings and completion — December 4

Implemented an explicit opponent-root-choice Maxmargin game with alternate-value
payoff adjustment; tiny mixed-game objectives agree with the exact oracle.
Resolve and Maxmargin share one continuation object and preserve information
constraints. Continuous transition uses the exact unnormalized `pmax` blend;
mode changes preserve the separately captured current behavioral policy and
do not rewrite the old blueprint.

The root review found stale same-label root solutions could be extracted under
changed alternates/objectives. Context fingerprints and exact bounded normal-
form comparison now reject them. Direct transition/step receipts are immutable,
formula/mode consistent and validate iteration/types. The recursive reviewer
completed semantic checks; 124 cumulative tests pass on both supported runtimes.
[P5 report/API handoff](obscuro_p5.md).

## Independent native prerequisite review

[The fresh native audit](obscuro_native_readiness_review.md) qualifies earlier
gap descriptions: existing generic node/link/value-query APIs can support
adapter-owned histories, coherent value evaluation and fresh scoped rebuilds.
Method naming/export differences alone are not blockers. However, bounded
native probes demonstrate root-order-dependent shared-infoset updates and CFR
visits to nodes excluded by the existing KLUSS selection mask. These do not
match the paper-derived reference update/scope semantics; adapters must actually
construct/enforce the correct game, and solver schedule work remains real.
Read-only native current-profile value queries do exist and were verified.

Paper C.5 explicitly uses parent-position Stockfish 14 depth-1 MultiPV. Earlier
wording implying that UCI depth one itself was a discrepancy was corrected in
the development skill and Akshat's evaluator task. Normalization/FoW fallback
details remain to verify. This audit does not launch P7 or assert stronger play.

## P6 findings and completion — December 4

Implemented controller-owned last-iterate selection, complete wall-clock receipt
validation, exact Maxmargin-endpoint mixing, stable-first top-three support,
excluded-mass transfer, exact seeded sampling and a proposal-equals-commit trace.
The P3→P6 tiny-game fixture exercises the stages together. The recursive review
passed; root independently reran all 150 tests on Python 3.9 and 3.13 with `-S`,
with no skips, expected failures or errors. Source-hashed receipts are under
`out/experiments/obscuro-stage-gates-20261204/p6-python{39,313}.json`.
[P6 report and limitations](obscuro_p6.md).

The supported reference commit domain requires one own infoset across the
shared frontier. General live KLUSS integration must identify the actual current
private infoset within a broader frontier; unsupported cases fail visibly.
There is no native clock/policy wiring or disabled production veto claim.

Root separately reran the opt-in native prerequisite suite: **4 tests, 2 passes,
2 failures**, matching the independent audit. Shared-infoset root-order invariance
and exclusion under the existing KLUSS mask fail. Native parity and benefit are
therefore still unverified. P7 cannot be called complete or proceed to strength
claims on the reference tests alone. The [native review](obscuro_native_readiness_review.md)
gives concrete adapter/solver work and commands; no partner approval is required.

## P7 native corrections and bounded integration — subsequent December 4 work

The earlier native-failure entries above are historical observations of the
frozen P0 binary. Jesus explicitly authorized corrections and further integration.
Both original failures now pass in a new release build; the original binary and
receipts remain intact. The final native gate includes 23 tests, and 8 Rust tests
pass. Full upstream suite: 643 pass, the same 2 original failures, 1 xfail.
See `out/experiments/obscuro-native-integration-20261204/native-receipt-v2.json`.

Independent recursive review found scope-selection crossing, mutable chance
relinking and zero-reach predictor defects; each has a regression. Source
validation stays strict: incompatible synthetic own-world fixtures were repaired,
not admitted as variable-action infosets. Fresh full-CFV/gadget expansion seeds
an infoset once; explicit old carryover flags remain noncanonical compatibility.

The new native adapter, exact private-history chess builder and separate
`bots/obscuro_native/arena.py` integrate actual games through native root policies
and final commit. Further review fixed public terminal evidence and global
archived-infoset closure; a three-own-turn regression evaluates every saved
blueprint. P6 now explicitly identifies current I inside a broader frontier and
records final-pass overruns. Core reference suite now has 153 passing tests on
Python 3.9/3.13, with immutable fingerprint/index caching for integration cost.

This finite development path still needs efficient incremental GT-CFR and correct
partial-infoset CFVs, arbitrary new-root/zero-CF handling and complete initial
reach provenance before a full-paper claim. Broad scopes have substantial model
construction/archival costs. Resource-failed smokes are preserved as failures;
completed four-ply smokes are protocol evidence, not playing-strength results.

## Merged-main implementation checkpoint

Main `9790a19` is now the working HEAD; prepared three-way Rust/Python merges
preserved both contributors' changes. The integrated native library passes the
shared cf/storage/chance/promotion checks. Two former strict expected failures
are now passing real regressions; K4 fixtures now represent one legal private
infoset instead of unrelated own-piece positions. Full upstream:705 pass,
2 original P0 failures,1 xfail; Rust8 pass.

The new incremental/default profile replaces full-layer construction. Partial
values/prefixes, C.1 sampling, exact state projection and concurrent publication
are wired through `bots/misty/arena.py --profile obscuro-repro`. Both colours
complete12-ply wire checks with1+2workers and separate pinned evaluator processes.
The combined correctness command passes316checks with no skips/xfail. Runtime,
full-paper and strength certification remain separate; the current authoritative
commands and remaining assumptions are in [OBSCURO_RUNBOOK.md](OBSCURO_RUNBOOK.md).

Evidence identity: `out/experiments/obscuro-main-integration-20261204/`, including
source backups, build, integration/upstream/Rust logs and raw game telemetry.
