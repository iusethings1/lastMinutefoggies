# Experiment analysis

Run from the repository root with `.venv/bin/python -m analysis`. Analysis code
is organized by its inputs and statistics, rather than by a run's update count.
Importing a module does not run a report, load checkpoints, or write artifacts.

| Module | Boundary |
| --- | --- |
| `io.py` | Artifact locations, JSON I/O, and file hashes |
| `ppo.py` | Pure update-window, game, optimizer, and critic summaries |
| `supervised.py` | Epoch summaries, matched pretraining comparisons, and inference probes |
| `calibration.py` | Critic calibration lag and causal constant baselines |
| `replays.py` | Observation-only actor inputs and terminal tactical labels |
| `corpora.py` | Teacher provenance, split overlap, and self-play target reliability |
| `population.py` | Population accounting, payoff comparisons, and PSRO diagnostics |
| `continuations.py` | Historical continuation checks, charts, and report assembly |

## Analyze a new run

```bash
.venv/bin/python -m analysis ppo \
  out/rl/cnn-c64-h256-8ebd1cf653 \
  out/rl/residual-c32-h128-518d814dce \
  --window opening:1:50 --window continuation:1201:2200 \
  --output /tmp/ppo-comparison.json

.venv/bin/python -m analysis supervised RUN_DIRECTORY \
  --baseline BASELINE_DIRECTORY --kind width --output OUTPUT_DIRECTORY

.venv/bin/python -m analysis replay tactics --help
.venv/bin/python -m analysis replay policy-risk --help
.venv/bin/python -m analysis corpus teachers --help
.venv/bin/python -m analysis corpus misty --help
```

PPO window bounds are inclusive update numbers; either bound can be omitted.
The full run and first/last 50 updates are included automatically. Add
`--include-pretraining` to retain the value-warmup record. New windows and input
paths are arguments, not reasons to copy an analysis script.

The supervised command compares joint outcome supervision against move-only
training (`--kind joint`), or joint models with different widths (`--kind width`).
It checks ordered replay splits, matched recipe fields, checkpoint epochs and
finite weights before writing `comparison.json` and its chart. It does not
establish playing strength.

## Reproduce historical reports

Use `.venv/bin/python -m analysis reproduce RECIPE`. These recipes retain the old
inputs, checks, JSON schemas, output filenames, charts and report updates.
They expect the historical checkpoint versions and supporting artifacts; a
canonical checkpoint that has since advanced may fail the original checks.
The AdamW recipe also updates its existing section in
[the RL history](../docs/RL_EXPERIMENT_HISTORY.md).

| Former `work/analyze_*.py` name | Recipe |
| --- | --- |
| `pair_400`, `pair_800`, `pair_1200`, `pair_2200` | `pair-400`, `pair-800`, `pair-1200`, `pair-2200` |
| `boosted_outcome_pretrain` | `boosted-outcome-pretrain` |
| `boosted_outcome_wide_pretrain` | `boosted-outcome-wide-pretrain` |
| `boosted_snapshot` | `boosted-snapshot` |
| `wide_ppo_5400`, `wide_adamw_400` | `wide-ppo-5400`, `wide-adamw-400` |
| `critic_calibration_lag` | `critic-calibration-lag` |
| `psro_thirteen_5000`, `recipe_matrix` | `psro-thirteen-5000`, `recipe-matrix` |
| `terminal_tactics`, `terminal_policy_risk` | `terminal-tactics`, `terminal-policy-risk` |
| `teacher_distribution`, `misty_selfplay_corpus` | `teacher-distribution`, `misty-selfplay-corpus` |

Replay and corpus recipes accept the same flags as their family commands.
For example, `reproduce terminal-tactics --workers 2`.

## Statistical conventions

Decision-weighted MSE/MAE and pooled moment-based explained variance are distinct
from averages over PPO updates. `value_errors` preserves the historical
update-average explained variance; `pooled` computes explained variance from
combined target moments. Neither is substituted for the other.

`legacy_window` retains the early report schema, while `window` includes later
GAE, optimizer and timing fields. They share the error aggregation. Report and
collector imports use these functions and `replays.actor_inputs` directly.

When transferring a caller to the cluster, include the `analysis/` package.
Existing source-hash checks still reject changes to a resumed experiment's code.

## Evaluation evidence inventory

`python -m analysis.misty_failures` audits the downloaded native-Misty source and
online-controller games, without starting games or training. It verifies saved
hashes and terminal decisions and exports a fixed case subset.
`analysis.misty_belief_audit` reconstructs the native belief updates on those
histories using the existing Python3.13 extension; its `--probe` option performs
explicitly fresh root searches to trace guard decisions. Finish with
`python -m analysis.misty_failure_details` for case dossiers and charts. Exact
commands, population boundaries and conclusions are in
[RL stage145](../docs/RL_EXPERIMENT_HISTORY.md#stage-145).

`python -m analysis catalog` rebuilds the inventory of existing local evaluation
artifacts under `out/evaluation-catalog/`, without running games or training.

