---
name: fow-rules-protocol
description: Develop and debug FoW game rules, private observations, executable bot protocol and Misty adapter behavior using the canonical referee.
---

# Work at the game and observation boundary

`referee.py` is the course rule authority. Read `FowBoard`, `fow_moves`,
`observation`, `outcome` and `run_match` for the behavior being changed.
`rl/game.py` adapts in-process agents to that referee; it does not define another
game. Read the root README's protocol section and `starters/shared/README.md`.

Bots receive `fow`, color/base/increment, observations, and own clock prompts;
they respond with `ready` then `move <uci>`. Use stdout for protocol only and
stderr for diagnostics. Observations arrive around both players' moves: history
updates must process each once. Never give live actors full replay boards.
Unknown squares (`?`) differ from visible empty squares (`-`). Castling,
en passant, underpromotion and king-capture rules need the actual FoW semantics,
not ordinary chess check legality.

Use `uniform_random.py` as a weight-free executable example. With the minimal
dependencies installed, this is a bounded protocol smoke from the repo root:

```bash
python referee.py --trusted-local \
  --white 'python -u uniform_random.py --seed 1' \
  --black 'python -u uniform_random.py --seed 2' \
  --base-time 30 --increment 1 --max-plies 12 \
  --output out/smoke/random-vs-random.json
```

`--trusted-local` acknowledges local executable execution; it is not an OS
sandbox. The ply cap is an explicit draw rule for this smoke, not evidence of
strength. `evaluate.py` compares bot directories containing `run.sh`, alternates
colors, and snapshots inputs; use `python evaluate.py --help` for its interface.

For Misty observations inspect `bots/misty/arena.py:misty_observation`,
`starters/shared/moves.py:ObservationTracker`, and vendored `observation.py`,
`visibility.py`, `rules.py`. Keep the external game protocol distinct from
upstream Misty's TypeScript/PvE protocol. Add regressions for a concrete failing
position or observation history, including both colors when asymmetric rules
matter. Use saved hidden boards only for retrospective validation.

Retain replays and terminal/failure reasons. Separate time/protocol forfeits
from normal strategic outcomes; never count a malformed run as a clean win.
