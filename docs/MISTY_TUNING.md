# Native Misty tuning through 30 seconds and leaf depth 4

**Superseded for future runs (2026-12-03):** use [Practical Misty tuning](MISTY_PRACTICAL.md), `jobs/misty_practical.sbatch`, and the new `misty-practical-20261203` output. That implemented study has seven candidates, no new allowance above 5 seconds, and 616 games. The commands below document the archived broad campaign and would resume its retired long-budget grid.

Status: **partial: 998 initial-screen games in the 2026-12-02 download** (America/New_York). Six-hour execution is measured and working. The [new cost/strength audit](../out/cluster/misty-tuning-20261127/analysis-998-20261202/report.md) recommends replacing the broad long-budget grid with a focused practical-budget study; that scientific replacement is not implemented by these existing launch commands. No neural training is part of this campaign. It uses the existing native Misty and Stockfish 14 build and the frozen best320 fallback.

The goal is the strongest measured native configuration. A generous **3600+60** clock is used for the strength stages, so 30-second solver allowances can be exercised without the original blitz clock deciding the result. The native move budget excludes belief-update and commit costs; full turn costs still count. A separate **180+2** track tests clock allocation and practical performance. Scores from these tracks are never pooled.

Parameter tuning uses **corrected Misty (`king-safe-prune-v1`) as its foundation**, including both fixed development references. The old **upstream** guard appears only in labeled historical ablations and cannot be selected as the final configuration. The correction discovered in [the failure audit](RL_EXPERIMENT_HISTORY.md#stage-145) is explicit in every arm identity, rather than inherited silently from the adapter default. Its regression tests use the eleven retained real-belief cases. Historical sources and the previous RL campaign are preserved.

## Stages

All development strength candidates face two frozen references: corrected v1.6 at 0.5 seconds and corrected v1.6 at 30 seconds, both with depth-1 leaves, 32 sampled roots, 500,000 retained-world cap and corrected guards. The equal-weight panel avoids selecting solely for beating a much lower-compute opponent. Each development screen has 32 seed/color pairs per opponent: **128 games per candidate**. These are screens, not proof of small gains.

| Stage | Configurations / selection | Games |
|---|---|---:|
| Search screen | 27 selected search settings, plus historical upstream guards at 0.5/30 seconds | 3,712 |
| Search refinement | Best two plus two additional depth/sample-diverse candidates | 384 additional per candidate, four candidates |
| Guards | Reference search and search winner; native control, tau 6/24, king floor 0.01/0.04, net floor 150/600, adaptive prune off, material guard off, and upstream/corrected comparison | 128 per unique candidate |
| Move selection | Same search anchors; native, raw CFR-probability argmax without stability filtering, native-value argmax, and narrow two-action mixture | 128 per unique candidate |
| Retained belief cap | Same anchors; 125,000 / 500,000 / 2,000,000 worlds | 128 per unique candidate |
| Clock allocation | Winning search; fixed 2s/5s/its winning allowance, and native manager with cap 10s/30s crossed with horizon 40/80 | 128 each, **180+2**, vs corrected reference |
| Joint screen | Top two refined search settings crossed with current/best guard recipe, current/best selector, and 500k/best belief cap | Up to 16 unique candidates, 128 each |
| Joint refinement | Top two joint candidates | 512 additional each |
| Primary confirmation | One frozen development winner vs **30s corrected native** | **4,000** |
| Opponent panel confirmation | Same winner vs corrected 0.5s native and a distinct refined-search opponent | **600 per opponent** |
| Practical confirmation | Final strength configuration with the previously selected clock schedule, vs corrected reference | **600**, **180+2** |

Repeated configurations collapse to one arm. Anchors can also collapse if the original wins. Depending on selected guard/selector/cap settings, expect roughly 15,000–20,000 full games; the exact generated stages and counts are persisted before execution. This is a sustained CPU campaign, not a short sweep. Runtime is not estimated from the old 0.5-second RL run: 30-second search and deeper leaves have different costs.

The selected search settings are:

- Time ladder: **0.5, 2, 5, 10, 20, 30 seconds**, depth 1, 32 roots.
- Leaf ladder: depths **2, 3, 4** at **5, 15, 30 seconds**, 32 roots.
- Coverage ladder: **16, 64, 128 roots** at **5/30 seconds** and depth **1/3**.
- Two separate historical upstream-guard controls at 0.5 and 30 seconds, depth 1, 32 roots.

The move-selection changes happen at the native pre-guard purification stage. Native commit guards, opening policies, queen-promotion normalization and final legality checks still run. The narrow mixture uses at most two stable actions within 0.02 of the best native action value, with temperature 0.5; this is an experimental heuristic, not a theoretical safety guarantee.

The clock track enables the native time-manager path that the old adapter disabled. It supplies remaining time after observation updates and uses a 10-second reserve, 0.1-second minimum, and half the increment as the sustainable component. The primary generous-clock track stays fixed-budget. The leaf override is checked on the actual persistent Stockfish UCI client; the upstream per-leaf 500ms safety limit remains, so requested depth is not a guarantee that every individual leaf finishes that depth.

Scores are `(wins + 0.5 draws)/games`. Intervals resample color pairs within opponent strata. Historical upstream-guard arms are diagnostics and are excluded from refinement/final selection. All selection uses development data; primary and secondary confirmations have disjoint seed namespaces and do not alter the selected strength configuration. `meets_primary_rule` means score >=52% and the primary 95% lower bound >50%; it does not deploy or overwrite any engine. Secondary regressions and failures still require review. Screening does not exhaust the parameter space or certify global optimality.

## Six-hour execution update (2026-11-29)

The [partial-run timing audit](../out/cluster/misty-tuning-20261127/analysis/report.md) finds a 22.63-minute mean game, a 77.50-minute maximum, and about 19.90 unallocated hours between nine short allocations. The old one-hour launch window is superseded. Search settings and the scientific experiment are unchanged.

The new allocation requests **16 CPU cores, 64 GiB and at most six hours**. Eight simple worker loops take the next missing game, play it, save it, and repeat until **5h55**. There is no early drain phase. At that cutoff, the runner stops remaining native bot process groups and waits for canonical cleanup. Interrupted games are not scored; they restart from the same seed in the next allocation. Completed games are saved atomically and skipped on resume. Full in-flight game state is not checkpointed.

A successful pause submits another **six-hour** `afterok` allocation. Submission retries ten times at ten-second intervals. Manual cancellation and real application errors do not schedule a successor. A lock rejects duplicate active allocations. Five minutes remain for cleanup and submission; no allocation requests more than six hours.

The original `source-snapshot/` and `manifest.json` are retained unchanged. The new direct-file [runner](../experiments/misty_tuning_runner.py) imports that frozen campaign's game logic, configuration identities, native code, stages and statistics, replacing only collection and deadline handling. This scheduler-only upgrade reuses all existing completed games without a migration or reset. Versioned runner/job copies live in `runners/`; `scheduler-events.jsonl` records runner hashes and saved/interrupted game events. Future changes to scientific settings still require a separate campaign.

### 1. Cancel the old allocations on the server

Cancel only these two campaign names, including both running and pending allocations. The second line stops the old RL campaign because the current focus is tuning.

```bash
scancel -u "$USER" --name=misty-tuning
scancel -u "$USER" --name=misty-rl
squeue --me
```

Wait for those campaign allocations to disappear before submitting the replacement. Cancellation preserves completed game files. An in-flight old game may need to restart.

### 2. Sync the scheduler update from the Mac

Only the new scheduler, its tests, job script and runbook need updating. The existing native build, data and frozen science snapshot are reused.

```bash
cd /Users/jesuscaraball0/code/school_code/67980/fow
remote=jesusca@orcd-login.mit.edu
rsync -avR \
  experiments/misty_tuning_runner.py experiments/test_misty_tuning_runner.py \
  jobs/misty_tuning.sbatch docs/MISTY_TUNING.md \
  "$remote:~/fow/"
ssh "$remote"
```

The earlier full-code replacement command with `jobs/code-sync.rules` also preserves `out/`, including the original science snapshot, but is unnecessary for this update.

### 3. Check and launch on the server

```bash
cd ~/fow
mkdir -p logs
module load miniforge
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$PWD/.conda-misty"

python -m unittest experiments.test_misty_tuning_runner -v
python experiments/misty_tuning_runner.py \
  --output "$PWD/out/experiments/misty-tuning-20261127" --check-only
```

Run the new wrapper as a **file**, without `-m`, so the working-tree package cannot shadow the frozen campaign. Preflight checks the original frozen source, native assets and runtime. Once those checks pass:

```bash
tuning_job=$(sbatch --parsable --time=06:00:00 jobs/misty_tuning.sbatch)
tuning_job=${tuning_job%%;*}
printf 'Six-hour tuning job: %s\n' "$tuning_job"
```

Use this current `jobs/misty_tuning.sbatch` entrypoint for launch/resume. The legacy job under `source-snapshot/jobs/` is historical twelve-hour code, preserved for provenance; the replacement uses separate versioned six-hour scheduling scripts. A fresh campaign is initialized by the job if no science snapshot exists, but this update continues the existing output directory.

### 4. Monitor and resume

Stable combined log across allocations:

```bash
tail -F ~/fow/out/experiments/misty-tuning-20261127/run.log
```

```bash
cd ~/fow
cat out/experiments/misty-tuning-20261127/status.json
squeue --me
sacct -S 2026-11-29 -X --name=misty-tuning \
  -o JobID,State%24,Elapsed,ExitCode
```

Per-allocation stdout and stderr:

```bash
tail -F "logs/misty-tuning-${tuning_job}.out" "logs/misty-tuning-${tuning_job}.err"
```

For a diagnosed failed continuation with no active/pending tuning allocation:

```bash
cd ~/fow
sbatch --time=06:00:00 jobs/misty_tuning.sbatch
```

Six new application windows completed 728 games with 99.97% slot occupancy and 95.03% completed-game utilization. The remaining cost is dominated by long native allowances. These commands still resume the original broad grid, including its 30-second reference; consult the linked analysis before resuming it. The legacy resource/time limits are not reused by new successors.

## Artifacts

- `manifest.json`: original immutable scientific runtime/source/native identities and seed contract.
- `runners/`, `scheduler-events.jsonl`: versioned scheduler source and per-allocation/game operational provenance.
- `catalog.json`, `configs/*.json`: exact arm configurations and stable identifiers.
- `stages/*/plan.json`: immutable generated candidate/opponent lists, clock and pair counts.
- `stages/*/*.json.gz`: compressed canonical replay, game identity, score and both bots' telemetry.
- `*.sha256`: per-game integrity sidecars, also checked against completed-stage ledgers.
- `stages/*/scores.json`, `complete.json`: paired intervals and committed game ledgers.
- `status.json`: current phase and saved/remaining game counts.
- `progress.json`: completed-stage scoreboards and cumulative completed-game count.
- `results.json`: selected configuration and all final confirmations; appears only at campaign completion.

Telemetry includes requested/applied leaf depth and sampling, explicit guard policy and full profile, actual clock mode, native search iterations and root counts, belief cap/downsampling traces, cumulative Stockfish cache/fallback counters, raw/value/purified choices, guard calls/redirects, turn costs and peak process RSS. RSS excludes the separate Stockfish child. These data support later failure analysis without retaining thousands of loose per-move files. Full hidden boards are in referee replays only; bot input remains private observations and own clock.

## Download results to the Mac

Safe for partial or complete campaigns:

```bash
cd /Users/jesuscaraball0/code/school_code/67980/fow
mkdir -p out/cluster/misty-tuning-20261127
rsync -av --partial --progress \
  --exclude='.allocation.lock' --exclude='.training.lock' \
  --exclude='*.tmp' --exclude='*.pending.jsonl' \
  jesusca@orcd-login.mit.edu:~/fow/out/experiments/misty-tuning-20261127/ \
  out/cluster/misty-tuning-20261127/
```

## Verification

The five retained upstream material/capture controls are shipped in `bots/misty/_upstream_prune_controls.py`, with source attribution. Preflight needs the installed native package, not the upstream repository's `tests/` directory; the normal code sync and frozen source snapshot include this helper.

The six-hour runner adds four checks for cached-game reuse, interrupted-phase resume, actual native-process-group cleanup at deadline, and propagation of real protocol failures. An isolated frozen-science native campaign was interrupted and resumed through all eleven stages; a later runner version reused all 22 compressed game files and the original manifest without byte changes. Mocked shell tests verify six-hour successor arguments, transient retries, persistent outage, completion without another job and error exits. These are bounded pipeline checks, not new strength evaluations.

Targeted checks cover the selected grid, deterministic stage selection, color-pair score units, selector support, isolated environment overrides, shared native/tuning telemetry writes, cached corruption and cached protocol-failure rejection. Existing online-RL checks and the real-belief king-safe-prune regressions are retained. Bounded native games verify depth 4, all four selectors and the actual clock-aware path. An isolated reduced-budget/capped campaign exercises every stage; capped draws are pipeline checks, not strength measurements. Completed and interrupted resume are checked without changing cached game bytes. Shell continuation tests use mocked Slurm commands, including transient retry success, persistent outage, completion and training failure. The original nine ORCD allocations are analyzed in the linked timing report. Six-hour throughput is now measured in the 998-game audit; a practical-budget winner remains unconfirmed.

Useful local entrypoints:

```bash
python -m experiments.misty_tuning --list-configs
python -m experiments.misty_tuning --help
# Native development environment only; use a fresh temporary output.
python -m experiments.misty_tuning --smoke --output /tmp/misty-tuning-smoke \
  --max-plies 8 --workers 2 --seconds 600 --game-margin 0
```
