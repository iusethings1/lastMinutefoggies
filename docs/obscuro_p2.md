# P2 reference KLUSS — implementation and verification

December 3, 2026. **Standalone P2 reference delivered. Native integration and
playing-strength benefit remain unverified.** Interface coordination now happens
at native integration; partner approval/a separate interface PR is not a P0 or
independent-work prerequisite. The paper remains the algorithmic source of truth.

## Implemented

- [`analysis/obscuro_kluss.py`](../analysis/obscuro_kluss.py): immutable explicit
  history forest, infoset-only strict knowledge expansion, separate forward
  descendant closure, active continuation frontier, retained opponent partitions,
  a scoped game converter for the independent oracle, and seeded root
  supplementation descriptors.
- [`analysis/test_obscuro_kluss.py`](../analysis/test_obscuro_kluss.py): **27 new
  regressions**. Together with P1's 25 tests, **52 pass** on CPython 3.13 and
  CPython 3.9 with site packages disabled.

## What the checks establish

| Area | Evidence |
| --- | --- |
| F04 knowledge membership | Hand-built graph gives `I^1={a,b}`, `I^2={a,b,c}`, `I^3={a,b,c,d}`; infoset labels from different players are separate namespaces |
| Independent graph check | Relational expansion agrees with a separate Floyd–Warshall all-pairs implementation across 12 seeded eight-node partition graphs and six knowledge orders |
| Descendant closure | All ten chain descendants survive without becoming one-step knowledge neighbors; ancestors and disconnected roots are not pulled into scope |
| Both players' information | Nonacting opponent partitions connect roots `a,c`; distinct histories sharing a physical state are not merged; current input must be a complete acting infoset, not a privileged actual state |
| F05 unfreezing | Explicit fixture root weights `.25,.25,.5` yield blueprint value **−1/4** with neighbor's bad action and optimized value **3/4** with its good action; exact Nash gap is zero |
| F05 exclusion | Changing a discarded node's payoff to `10^9` leaves the active normal form identical. Deliberately broadening the scope to include that neighboring history reverses the shared policy, demonstrating why an expansion-only mask is insufficient |
| Chance/scope distinction | Zero-probability descendants remain in structural scope, while their probabilities correctly give zero contribution to the evaluated game |
| F06 supplementation | 300 compatible retained histories stay 300; 12 retained states request 244 additions when belief is large, or eight when only 20 states exist; no duplicate sampled states |
| New-root assumptions | Every sampled root descriptor gets a distinct opponent singleton infoset; retained opponent partitions/IDs are preserved; generated IDs avoid collisions |
| Reproducibility/validation | Same seed is invariant to feasible-state input order; malformed/missing/cyclic/merged history edges, invalid weights and incomplete current infosets fail explicitly |

The F05 improvements are **values of explicit tiny reference games**, not
measured chess strength. They demonstrate that retained neighboring policies
remain optimizable and excluded payoffs do not enter the constructed game.
No native regret-update or native expansion behavior is certified by these tests.

## Scope and assumptions

Knowledge expansion follows Appendix B.2: distance strictly less than `k` over
either player's infoset-equivalence graph. Tree edges are used only in the
separate descendant-closure operation, following C.6. The default retained
continuation is `desc(I^2)` with a minimal root frontier. Opponent root
partitions are preserved, but **Resolve/Maxmargin gadget root layers are not
implemented here**; those remain P4/P5.

The fixture adapter takes explicit root probabilities and materializes only
active histories into P1's oracle. Those probabilities are test inputs, not a
replacement for paper gadget probabilities. Retained decisions stay decisions;
they are not converted into fixed blueprint chance nodes. Chance/terminal/leaf
values are explicit; no missing boundary value is silently treated as zero.
The oracle continues to enforce one policy per infoset and own-action perfect
recall when it evaluates a supplied game.

The current infoset, private information partitions and feasible states are
supplied explicitly by fixtures. This does not infer correct private histories
from real chess observations or prove a native belief is complete. Observation-
conditioned retention belongs to P3/live integration. Supplementation receives
**retained current-I histories**, not all neighboring KLUSS roots; it counts
history nodes for the minimum target while excluding retained physical states
from new sampling. Distinct retained histories sharing a state survive.
Sampled roots are descriptors; evaluator-backed live node creation and later
tree expansion are not fabricated by the reference helper.

## Run and reproduce

From the repository root, with only Python's standard library:

```bash
python -m unittest analysis.test_obscuro_oracle analysis.test_obscuro_kluss -v
```

To demonstrate that no installed packages/native binaries are needed:

```bash
python -S -m unittest analysis.test_obscuro_oracle analysis.test_obscuro_kluss -v
```

Local logs and code identities are under
`out/experiments/obscuro-p2-reference-20261203/` (ignored by Git). The P0
manifest, source/runtime snapshots and its two recorded upstream test failures
are preserved. No production engine code/configuration, training checkpoint,
scored match or server job changed in this task.

## Next

P3: define and test reference observation-conditioned survivor selection,
old→new history mappings, immutable blueprint snapshots and optimizer reset
conditions over multiple turns. Use the P2 continuation scope as the input.
Actual native IDs, correct CFVs and scoped updates will be compared/adapted at
integration. An adapter can translate representations, not create missing
solver capabilities. P4/P5 supply gifts/root gadgets; P6 supplies commit policy;
P7 later establishes practical benefit under controlled clocks.
