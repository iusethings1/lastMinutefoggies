# Obscuro native integration notes

Updated December 3, 2026 at Jesus's request. **This supersedes the earlier
partner-approval and P0 interface-PR proposal.** P0 audit and the initial P1
reference are delivered. Independent work does not wait for Akshat's approval,
new APIs or a separate contracts PR. The paper is the algorithmic source of truth.

Supporting references: [audit](obscuro_parity.md),
[reference semantics](obscuro_contract.md), [fixtures](obscuro_fixtures.md),
[Jesus's plan](../jesus_improvements.md) and
[Akshat's plan](../akshat_improvements.md).

## Optional message Jesus can send

Akshat — I am implementing my paper-derived reference tasks independently with
small synthetic trees. You can continue your solver/storage tasks from your
worklist. We don't need to agree on a new shared schema or land a separate
interface PR first. When we integrate, let's compare your actual backend with
the reference at the four boundaries below and implement the smallest adapter
needed. I'll supply expected scopes, partitions and numerical fixture results.
If the backend lacks a necessary capability, we'll track that integration task
explicitly rather than expecting an adapter to create it.

## Four boundaries to coordinate at native integration

| Boundary | What Jesus needs | What to inspect/adapt in Akshat's backend |
| --- | --- | --- |
| Tree/history/infoset identities | Select retained histories, both players' partitions and explicit active edges | Native handles versus logical identities; remapping/versioning; preserve distinct private histories even for equal boards |
| Saved policy, reaches and CFVs | Read one coherent previous profile with explicit utility perspective/normalization | Convert representations; compute missing frozen-profile CFVs correctly rather than relabeling PUCT averages |
| Constructed subgame | Supply active nodes/frontier, chance/root weights and later gadget parameters | Solver and expander enforce the same scope; an expansion-only mask is insufficient |
| Reuse/reset | Keep compatible structure and blueprint policies while resetting incompatible optimizer state | Separate saved strategy from cumulative/predictive regrets; invalidate state when objective/root semantics change |

The draft operation names `snapshot`, `evaluate_profile`, `select_subgame`,
`new_solver_state`, and `solve_iteration` are conceptual. Reuse actual APIs
where they meet the reference semantics; no particular Python record layout,
module name or Rust storage scheme is mandated by this document.

An adapter can translate IDs, data structures, argument ordering and utility
signs. It cannot supply correct CFVs, enforce scope, preserve missing histories
or reset incorrectly retained regrets unless those capabilities are actually
implemented. That is a native integration dependency, not a blocker for the
reference implementations.

## Reference-side expectations available independently

- P1: `analysis/obscuro_oracle.py` and 25 exact tiny-game regressions.
- P2: `analysis/obscuro_kluss.py` and 27 knowledge/descendant/scope/supplementation
  regressions; explicit current infosets and fixture root weights.
- P3 onward: multi-turn survivor/remap/reset rules, then blueprint/gift/gadget
  expected values. These remain in Jesus's worklist until implemented.

Run the current standalone checks without native dependencies:

```bash
python -m unittest analysis.test_obscuro_oracle analysis.test_obscuro_kluss -v
```

## What remains a real integration/validation gate

When wiring native code, compare explicit fixture topology/partitions, fixed-
profile values, CFV signs and normalization, scoped updates and remapping/reset
behavior against the references. Add the smallest adapters or backend features
needed. Compare values/Nash gaps rather than a unique policy in degenerate games.
Then run protocol and native regressions before claiming an integrated feature.

The two P0 upstream test failures remain tracked with their runtime/evaluator
identities. They do not block synthetic work and are not silently declared
fixed. Diagnose them before a claim of a fully green supported-runtime gate.
Strength claims still require later controlled game experiments. No partner
agreement is assumed, no messages are sent by this note, and no new prerequisite
work is assigned beyond the existing partner worklists.
