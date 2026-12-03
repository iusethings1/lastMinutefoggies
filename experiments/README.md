# Maintained experiment workflows

`python -m experiments list` lists the maintained commands without importing
models or starting games. The package keeps Misty/Stockfish data and model work,
current teacher/contract checks, and the Misty-conditioned opponent-prior pilot.
The latest findings are in [the engine log](../docs/OBSCURO_MISTY_EXPERIMENT_LOG.md)
and [supervised stage 142](../docs/EXPERIMENT_HISTORY.md#stage-142).

Native Misty remains the reference. The current reranker has not earned a live
screen; the next revision addresses harmful overrides of confident native
choices. The opponent-prior student is opt-in and has no demonstrated strength
benefit. This cleanup launches no experiments and changes no training checkpoint
selection or promotion rules.

## Data, models and checks

- `collect/`: Misty source games, native candidate labels, tactical/world targets,
  outcome continuations, Stockfish/full-board labels and the arena replay pool.
- `fit/` and `train/`: retained Misty students, recurrent action models, world
  rankers, risk/value corrections, rerankers and the opponent-prior student.
- `audit/`: native adapter contract, current teacher/student checks and the
  opponent-prior replay comparison. Reranker result analysis remains in
  `analysis/misty_reranker.py`; dataset analysis remains in `analysis/corpora.py`.
- `components/`: reusable agents, model definitions, continuation workers and
  label calculations extracted from retired drivers. These modules have no
  campaign launchers and no command-registry entries.

The existing top-level helpers remain pending a separate cleanup decision.
Transfer the whole package and `bots/` with a retained workflow. Runbook commands
remain in [the self-play guide](../docs/MISTY_SELFPLAY.md) and
[the reranker guide](../docs/MISTY_RERANKER.md).

## One comparison runner

All comparisons use `experiments/evaluate.py` through one of these commands:

```bash
.venv/bin/python -m experiments evaluate compare --roster roster.json \
  --output out/experiments/my-comparison --pairs 20 --seed 9137 --workers 2
.venv/bin/python -m experiments evaluate compare --help
```

The JSON roster is an explicit list of players (or an object with `players`):

```json
[
  {"label": "best320 cool", "type": "policy", "path": "path/to/policy.pt",
   "best": true, "expected_update": 320, "temperature": 0.6},
  {"label": "native Misty", "type": "misty", "budget": 0.5}
]
```

Paths are relative to the repository root. The old `[label, path, best]` roster
format is also accepted. No historical roster is selected automatically.
Policy inputs are snapshotted once; resuming uses those snapshots even if the
original training file advances. Expected updates are checked when supplied.
Declared artifacts and frozen snapshots are checksum verified. Use a new output
directory for changed settings or implementation.

Player types:

| Type | Input |
| --- | --- |
| `policy` | `path`, optional `best`, `expected_update`, `temperature` |
| `misty` | Optional `bot`, `budget`, `stockfish`, `python`, `profile`, `belief_cap`, `extra`; a reranker additionally uses `fit` and `arm` |
| `command` | An `argv` list implementing the observation wire; `{seed}`, `{telemetry}` and `{root}` placeholders are supported |
| `factory` | A `module:callable` accepting `seed` and `kwargs`; optional policy `checkpoint` supplies `model`, optional `prior_checkpoint` supplies `opponent_prior` |

A factory can declare `setup` and `setup_kwargs` for a shared initializer. Each
initializer must use one consistent configuration per worker. `setup_seed`
(default 0) fixes its initialization without consuming game randomness. Additional source,
model or executable dependencies can be declared with an `artifacts` path list.
Command arguments are passed directly rather than interpreted by a shell.

Every matchup plays `--pairs` games per color under the canonical referee, using
explicit clocks and move caps. In-process policy inference uses one Torch thread
per worker. Results include W/D/L, scores, per-color counts, opponent scores,
paired bootstrap intervals and failures. Forfeits count in the score and remain
visible. Full replays and available search diagnostics are retained per game.
Small samples can produce uninformative or degenerate bootstrap intervals;
confirmation needs a separately chosen adequate game budget.

`--prepare-only` freezes and checks identities without playing games. `--shard`
separates array outputs; `--index --expected-shards N` verifies and combines all
completed shards, including their frozen roster identities.

Two workflow presets use this same runner:

```bash
.venv/bin/python -m experiments evaluate misty-reranker \
  --fit out/cluster/misty-reranker-v1/fit --output out/experiments/new-live-screen \
  --shard 0 --pairs 4
.venv/bin/python -m experiments evaluate opponent-prior \
  --output out/experiments/new-prior-comparison --pairs 50
```

The first command is an available protocol, not a recommendation to screen the
failed current reranker. The second compares the opt-in Misty-prior search,
uniform search and native Misty. Defaults preserve their former budgets and
color-pair counts; the generic runner records its own seeds and schema. Results
from an older runner remain paired with that runner's archived source.

## Retirement and recovery

Completed confirmation, report and run drivers, obsolete pilot branches and
historical match protocols are archived under
`out/refactor-backups/retired-experiments-20261119/`. Their results and checkpoints
were retained. Restore their matching source snapshot in a separate checkout
for exact historical reproduction or resume. Old commands are not silently
redirected to a different protocol. See the
[recovery index](../docs/CODE_CLEANUP.md).

The macOS handoff builder is now `python jobs/package_misty_macos.py`.
