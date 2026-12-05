# Incremental native tree growth

`analysis/obscuro_growing.py` grows one modeled history at a time in a native
engine. It addresses the large-layer construction cost seen in the earlier
finite-horizon development path. It does not require expanding every history
of an infoset to make mixed boundaries look like decisions.

## API

- `GrowthChild(action, node, evidence, boundary_actor)` describes one immutable
  terminal or unexpanded child. Utilities are copied to exact `Fraction` values.
- `Expansion(children, records=())` is a complete expansion of one history.
- `ChessExpander(records, evaluator, perspective)` enumerates all children using
  the course referee, records both players' observations and the actor's action,
  and uses a single parent-batched evaluator call when available. New records
  are published only after the search accepts the complete expansion.
- `NativeGrowingSearch(shared, boundary_actors, expander, seed=..., max_nodes=...)`
  creates one continuation optimizer with fixed Resolve/Maxmargin groups and
  alternate values. No old regret accumulator is restored.
- For explicit first-game initialization, pass `PartialBlueprint` and
  `plain=True`. This solves the stated initial chance prior without constructing
  a gadget or fabricating a previous-search value.
- `expand_history(h, initial=True)` permits explicit root initialization before
  the first solver iteration. Subsequent growth requires a solver-visited leaf.
- `step()` performs the actual two native traverser passes and root minimizer
  updates, returning `NativeGrowthStep` with immutable current behavioral/root
  policies, the growth revision and actual frozen-pass values.
- `expand_one(player, rng=None)` chooses at most one leaf for expansion.
  `expand_next()` alternates the expanding player after each attempt.
- `snapshot()` captures a `PartialBlueprint`; it retains explicit actors at
  unexpanded boundaries. Use `evaluate_partial`, not the older conservative
  whole-frontier evaluator, to compute its exact values and CFVs.

The growing controller/commit adapter owns accepted append-only snapshot
revisions separately. `NativeGrowthStep` is solver output; it is not itself a
P6 commit receipt or authorization to mix policies from unrelated games.

## Solver and growth semantics

Native IDs and parent links survive promotion. The new native
`promote_node` operation checks the candidate topology before changing a leaf.
One canonical `(player, private infoset)` owns the minimizer across hidden
worlds. The first expansion of a new infoset seeds its best evaluated child;
later expansions preserve its regrets, predictor and value/visit history.

The root game has learned Resolve entry and Maxmargin selection policies. Our
pass uses their exact unnormalized continuous blend; the opponent's pass excludes
its own root choice from counterfactual reach. Within-group chance is native
chance. The opponent root exploration utility is its margin,
`-u_us(J) + alternate_us(J)`, including nonuniform alternate values.

New-node eligibility is tracked by the same positive-opponent/chance-reach
walks as the frozen native solver: own zero-probability actions are still
visited, opponent zero-probability branches are not. Growth never invents a
visit merely because another hidden history shares that infoset.

Expansion has separate statistics from the solver's PUCT bookkeeping. At an
exploring player's decision it mixes one half uniform over current positive
support with one half deterministic current-Q-plus-exploration argmax. Current
Q is recomputed from coherent current-profile conditional CFVs, including
constant unexpanded histories at the same private frontier. Historical sample
means are not substituted for current Q. Exact ties use stable action IDs.

Two paper interpretations are explicit:

1. C.4 describes sigma as empirical **variance**; this implementation follows
   that literal wording with the two prior samples -1,+1. It does not silently
   use the legacy native square-root variance statistic. Whether the intended
   formula instead uses standard deviation is unresolved; this implementation
   does not establish the paper's general eventual-expansion theorem.
2. Counts and variance samples belong to the actor's own exploration profile.
   The other player's walk samples current sigma without updating that actor's
   exploration statistics. This avoids fabricating Q=0 when the actor has zero
   counterfactual reach. An exploring decision must have a defined positive-CF
   conditional value; undefined rows are absent and never sampled as zero.

A caller can stop growth on `ResourceLimit` and continue solving the existing
finite tree. `resource_status == 'tree-node-limit'` explicitly records the bound.
Neither tree growth nor its bound truncates the exact belief support. Provider,
private-history, action-set or value errors fail visibly.

## Verification

Use the isolated compiled runtime at
`out/experiments/obscuro-growing-20261204/runtime/bin/python`, or build the current
native source in another compatible environment. The prior P0 and native
integration binaries remain unchanged.

```sh
PYTHONPATH="$PWD/vendor/misty/src:$PWD" python -m unittest analysis.test_obscuro_promotion analysis.test_obscuro_growing -v
```

The initial gate has **21 growing tests**, **8 promotion tests**, and **8 Rust
checks** passing. Existing native/parity plus adapter compatibility has **37
passing tests** in the new runtime. Independent semantic review reran all
21 growing tests and checked unequal chance plus partial constants and distinct
own/opponent reach by hand against exact values.

The tests exercise a learned hidden-root equilibrium, native ID/optimizer
preservation, incomplete infoset boundaries, first-turn plain mode, node-limit
atomicity and record publication, mutable input capture, zero-CF expansion
statistics, nonuniform alternate margins, unnormalized root mass, action-set and
private-history rejection, support-uniform selection, and real chess expansion.

This gate validates the supported incremental mechanism. Full live integration,
initial-prior/historical-reach provenance, useful-clock performance, unresolved
paper conventions and balanced playing-strength measurements have their own
separate gates.

## Integrated follow-up

The integrated profile now uses selected-action samples for empirical variance:
an unselected action keeps its -1/+1 prior instead of shrinking its variance
without a visit. A starvation regression covers this case. The main profile also
uses Akshat's FIFO lock with two persistent evaluator peers; all worker mutations
are atomic and evaluator queries are outside the lock. See
[OBSCURO_RUNBOOK.md](OBSCURO_RUNBOOK.md) for the current command and qualifications.
