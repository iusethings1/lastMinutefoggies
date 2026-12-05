# Obscuro mathematical fixture specification — P0

Status updated December 4, 2026: **P1–P6 reference implementations delivered**,
153 standard-library tests pass on Python 3.9/3.13 with site packages disabled.
See the [stage ledger](obscuro_stage_progress.md) for counts, reviews and limits,
and reports [P2](obscuro_p2.md), [P3](obscuro_p3.md), [P4](obscuro_p4.md),
[P5](obscuro_p5.md), [P6](obscuro_p6.md) for coverage of these fixture designs.

Run `python -S analysis/obscuro_reference_checks.py --through P6` from the repo
root. Missing modules, skips and expected failures do not count as a passing gate.
The oracle has explicit small-game limits. Native indexing, live belief and
new-root insertion, production solver equivalence and live commit remain open;
F16's production optimizer is not certified by the reference oracle. The
[historical native prerequisite suite](obscuro_native_readiness_review.md)
exposed two failures, now fixed in [the new integration build](obscuro_p7_integration.md). P0's frozen evidence has not been overwritten.
The paper remains the source of truth; [reference semantics](obscuro_contract.md)
record interpretation, not a partner-approval prerequisite.

| ID | Independent construction and expected result | Guards against | Owner / stage |
| --- | --- | --- | --- |
| F01 | Matching pennies payoff matrix for us `[[1,-1],[-1,1]]`: minimax value 0, both players mix 1/2, exact best-response Nash gap 0 | Circular validation by the production solver | Jesus P1; Akshat consumes fixture |
| F02 | Asymmetric matrix `[[3,-1],[-2,2]]`: our first-row probability 1/2, opponent first-column probability 3/8, value 1/2 | Signs, uniform-only examples and expected-value arithmetic | Jesus P1 |
| F03 | Two histories with identical physical board but distinct private observation/own-action sequences have different infoset identities when their player histories differ; indistinguishable histories share one strategy | Board-keyed information loss; perfect recall | Jesus reference, Akshat indexing |
| F04 | Explicit root graph: our infosets `{a,b}`, `{c,d}`, `{e}`; opponent infosets `{a,c}`, `{b}`, `{d,e}`. From `I={a,b}`, `I^1={a,b}`, `I^2={a,b,c}`, `I^3={a,b,c,d}`. Add a six-edge descendant chain under `c`: all its descendants are in `desc(I^2)` irrespective of their new observation labels. `d,e` are not kept merely because another graph hop reaches them | Knowledge-hop off-by-one, parent/child shortcuts and loss of deep continuations | Jesus P2; review final gadget frontier with Akshat |
| F05 | A retained neighbor has a deliberately bad blueprint action; solving the constructed toy game changes its policy. Changing payoffs only in an excluded disconnected component cannot change the active solve/update | Frozen neighbor policies; scope applied only to expansion | Jesus P2, Akshat solver |
| F06 | 300 compatible retained root histories remain 300. With 12 retained distinct feasible states and a belief containing at least 256, request 244 additional distinct states. With only 20 feasible states, request 8. Retained history identity and sampling state exclusions are separate | Treating 256 as a cap; duplicate worlds or erased histories | Jesus P2; Akshat sampling |
| F07 | Observe two moves in a tiny history tree; enumerate compatible survivors by hand. Every retained old ID maps once, incompatible histories disappear, and replay of the same constructed game from reset regrets reaches the same value/constraints as the reused structure | Stale nodes, ID collisions and optimizer contamination; compare values/gaps rather than requiring one unique policy | Jesus P3, Akshat remap |
| F08 | Opponent infoset has counterfactual weight sum 0.5; blueprint conditional value to us 0.2 and executed action conditional value 0.8. CFVs are 0.1 and 0.4, so this ancestor adds 0.3 to the gift. Another ancestor with nonpositive advantage adds zero. If current `v_us=0.6`, `alt_us=0.3`, opponent exit value −0.3 | Conditional/CFV confusion, clipping before/after summation, sign inversion | Jesus P4 |
| F09 | Opponent root reaches 0.9 and 0.1 yield Resolve weights 0.7 and 0.3. For a multi-history `J` with other-player reaches 0.2 and 0.3, chance within `J` is 0.4/0.6. Zero total reach triggers an explicit status/fallback | Correct singleton alpha masking wrong infoset aggregation | Jesus P4; Akshat reach values |
| F10 | New-root estimate 0.7, previous expected value 0.2 gives alternate value 0.2 to us, −0.2 opponent exit. Estimate −0.4 instead gives −0.4 to us, +0.4 opponent exit. First turn is a separate explicit construction | Wrong perspective, wrong min/max, constant fallback hidden as blueprint | Jesus P4 |
| F11 | At a frozen strategy snapshot, construct the two gadget games explicitly and solve with F01/F02's independent machinery. As a simple pure-strategy objective check, margins A=`[-0.2,0.4]`, B=`[0.1,0.05]` with alpha=`[0.7,0.3]` have Resolve scores −0.14 and 0, Maxmargin minima −0.2 and 0.05. Then test mixed strategies with the full game oracle | A root action ranking incorrectly treated as equilibrium solving | Jesus P4/P5 |
| F12 | `p_enter=[0.2,0.6]`, alpha=`[0.7,0.3]`, Maxmargin policy=`[0.25,0.75]`: `pmax=0.6`, continuation weights are `[0.184,0.408]`, sum 0.592. Do not renormalize them before regret weighting. Force endpoint/intermediate transitions while preserving continuation IDs/policies | Hard-switch replacement for continuous blend; loss of weight scale; independent trees | Jesus P5, Akshat update schedule |
| F13 | Final `{a:.6,b:.3,c:.1}`, `c` unstable: Maxmargin commit `{a:.7,b:.3}`. Resolve commit `{a:1}`. For `{a:.4,b:.3,c:.2,d:.1}` with `b` unstable, stable-first top-three interpretation gives `{a:.7,c:.2,d:.1}` | Renormalization and selecting top three before stability filtering | Jesus J4 isolated audit / P6 integration |
| F14 | Fake monotonic clock with expensive late iterations marks support cutoff at half elapsed budget, even if this is not half the iteration count; a post-cutoff disappearance disqualifies a non-top action. Test ties, immediate stop, no post-cutoff samples and zero-probability entries | Timing-dependent tests and iteration-count substitutions | Jesus P6; cutoff edge rules need agreement |
| F15 | Trace the raw last policy → actual gadget state → purified distribution → seeded proposal → committed move. In reproduction mode no baseline veto silently redirects a legal sampled move. Baseline modes record any override | A correct helper unused in live play | Jesus P6, Akshat diagnostics |
| F16 | A two-root synthetic game shares one infoset, with utilities chosen so the roots favor opposite actions. Independently aggregate CFVs from the frozen iteration policy and update the infoset once; root enumeration order cannot change that reference update. Compare native updates, not just final argmax | Immediate per-world regret updates labeled as paper-style infoset aggregation | Akshat K1; Jesus oracle expected values |

The six-edge chain is an abstract scope fixture, not a claimed legal chess
trajectory. F01/F02 test the oracle first; extensive-form games must then test
information constraints rather than merely solving a full-information matrix.
For F11, pure-strategy rankings are arithmetic sanity checks, not enough to
certify mixed-strategy gadget correctness.

Use exact rational arithmetic for tiny expected values where practical, explicit
tolerances for numerical solves, and independently computed best responses.
Do not reuse Misty's regret updates or knowledge BFS inside the oracle. Record
which deliberately wrong implementation each fixture detects. No fixture here
establishes full-game safety or playing strength.
