# Obscuro parity plan — partner worklists

The full reproduction plan is now split into two implementation worklists at
this repository's root:

- [Jesus: game theory and subgame construction](../jesus_improvements.md) —
  J1–J4: mathematical oracle/KLUSS, persistent blueprints, reach gifts and
  Resolve/Maxmargin, purification and commit policy.
- [Akshat: solver and systems engineering](../akshat_improvements.md) —
  K1–K4: rules/beliefs/PCFR+, scoped solving and pruning, GT-CFR/Stockfish,
  parallel solving and expansion.

Each worklist includes the shared setup, interface invariants, integration
gates, evaluation criteria and its owner's ordered handoffs. Joint foundation
work is done once, not implemented independently twice. Agree on the shared
contract before coupled changes; use synthetic fixtures/mocks for independent
work in the meantime.

This file remains as a navigation link for existing onboarding references.
The two worklists are the task plans. No implementation or experiment was
started by splitting the documentation.
