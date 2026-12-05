# Bounded course-chess integration game

Implemented December 4, 2026 in
[`analysis/obscuro_chess_game.py`](../analysis/obscuro_chess_game.py), with
[`33 focused regressions`](../analysis/test_obscuro_chess_game.py). This module
constructs actual FoW chess continuations for the native integration path. It
uses `referee.FowBoard`, `fow_moves`, `observation`, `outcome` and `position_key`
directly. It does not substitute orthodox check legality or Misty's different
upstream observation format for this repository's course wire rules.

## Private belief ledger

`ExactBelief.initial(side, max_histories=10000)` starts from the publicly known
standard initial position. Its single initial observation is already recorded;
the runner should compare the initial wire view to `current_observation`, not
advance a move for it. Call `advance(view, own_action=uci)` on each post-own-move
view and `advance(view)` on each post-opponent-move view. Returns a new immutable
ledger. Both colors are supported. No distinguished actual board or true
opponent action enters this API.

Each `ChessHistory` contains its stable full action-path ID, hypothetical FEN,
both players' full private observation/own-action sequences, and repetition
position keys. Opponent moves are enumerated from every prior hypothetical
history and filtered against our supplied private observation. Own actions are
recorded only in our evidence; modeled opponent actions are recorded only in
their evidence. Equal boards reached along different histories are not merged.
The resulting feasible support is not an opponent-strategy posterior.

The course referee sends observations only after checking that play continues.
`advance` therefore also conditions on the public nonterminal fact by default.
`ongoing=False` is available for explicitly modeled post-terminal observations;
it is not appropriate for the live course wire. Repetition, the 50-move rule,
king-capturable adjudication and no-legal-move loss use the canonical referee.
Modeled terminal histories append the same public game-over observation token
for both players. This distinguishes a hidden-clock draw from an otherwise
identical continuing private view without revealing its hidden board cause.

`max_histories` is a fail-fast resource bound, not a sampling cap. Overflow
raises `ResourceLimit` and leaves the old ledger unchanged; contradictory views
raise `InconsistentObservation`. No partial support, truncated history set or
learned fallback is returned. `exactness` distinguishes enumeration from the
known start from explicitly supplied modeled roots. Constructing a ledger from
arbitrary root records does not establish complete live belief support.

## Full-width finite game

```python
belief = ExactBelief.initial(True)
game = build_chess_game(
    belief, horizon=2, leaf_evaluator=evaluator,
    max_nodes=10000, version="move-0",
)
snapshot = game.snapshot
current_infoset = game.current_infoset
scope = game.scope(k=2)
```

`build_chess_game` expands every referee-legal move through the explicit ply
horizon. Terminal adjudication takes precedence over leaf evaluation. Every
expanded node has both players' private histories and canonical infosets based
only on the corresponding player's entire private evidence. World IDs, FENs,
opponent actions and the opponent's private observations never enter our
infoset key. Canonical hashes are checked by the blueprint's forward/reverse
private-evidence validation rather than assumed collision-free.

`leaf_evaluator(board_copy, perspective)` supplies finite-game utility in
`[-1,1]`. An optional callable `leaf_evaluator.children(parent_copy, perspective)`
is called once per expanded parent and must return every FoW move's utility.
Those parent-batch values seed final leaves, while exact referee terminals
override evaluator scores. `game.child_value_map()` exports the same per-parent
action values for explicit initial-regret seeding. This supports parent depth-1
MultiPV evaluation without launching one UCI search per child. The evaluator
itself remains responsible for its pinned engine, score normalization and
documented FoW fallback behavior.

The snapshot contains explicit uniform initial policies and uniform root
weights. These are finite-game initialization choices, not recovered historical
opponent reach, safe alternate values or an implicit Resolve gadget. Root
gadgets and historical reaches must be constructed separately by the integration
controller from the old coherent blueprint.

Stable IDs such as `start/g1f3/g8f6` are shared between old depth-two leaves and
the next current game roots. `game.history_map()` retains the underlying
`ChessHistory` records. For KLUSS rebuilding, use
`build_modeled_chess_game(histories, perspective=side, current_private=...,
horizon=..., leaf_evaluator=...)`: supplied neighboring roots can disagree with
our current private evidence. `current_histories` identifies only the actual
current infoset, while `snapshot` retains all modeled neighbors and
`scope(k=2)` computes reference knowledge/descendant closure. Neighbors are not
relabeled as members of our actual current belief.

`neighbor_horizon=1` optionally starts neighbors shallower than current-infoset
roots (which retain the requested full horizon). Neighbor decisions remain free.
Before evaluation, an infoset closure propagates expansion to any boundary
sharing actor-private evidence with an expanded decision. Thus one actor cannot
learn hidden root identity from whether a shared decision was cut off. The
closure can expand some neighbors beyond their initial horizon and can still
reach the explicit resource limit. This asymmetric finite development tree is
not the paper's incremental GT-CFR expansion algorithm.

After merging a scoped rebuild into the historical model,
`close_archived_infosets(game, old_records, perspective=side,
leaf_evaluator=evaluator, max_nodes=...)` closes matching acting/leaf boundaries
across the entire archive. An archived leaf sharing an already acting private
infoset gets the same free decision and existing behavioral policy; its newly
created boundary children are checked recursively. This preserves old root
chance weights and historical player reach conventions. It adds no archive roots
to the current native solve's supplied frontier. Without this global closure,
a later turn's frozen-profile CFV query can encounter mixed acting/nonacting
members even when the local rebuild alone was consistent. Historical records
for every archived node are required, and global node limits remain fail-fast.

## Verification and limits

Run from the checkout root using a runtime with `python-chess`:

```sh
python -m unittest analysis.test_obscuro_chess_game -v
```

The 33 tests cover exact opponent-branch conditioning for both colors, immutable
resource failure, impossible observations, public continuation, private-history
separation across hidden worlds, all 421 nodes of the initial two-ply game,
stable old/new path IDs, 400 modeled neighbor roots with the actual current
infoset kept separate, evaluator isolation and complete parent batches. Additional
neighbor-horizon tests enforce free neighboring actions, deeper actual-current
continuations, and infoset-consistent boundary expansion. Archive-graft fixtures
reproduce a mixed-role failure, close two successive actor stages, preserve
existing policies/root weights, and verify immutable resource failure. Concrete
positions verify castling through attacked squares, en passant, all four
promotions, king-exposure loss and repetition draws under the referee rules.

This is a bounded full-width development game. It is not the complete paper's
incremental tree expansion, continuation reuse policy, first-turn root-game
initialization, root supplementation, or a strength-validated Obscuro engine.
Depth and memory limits are explicit and can make the runner stop. No playing-
strength conclusion follows from these finite-game or protocol checks.
