# Practical Misty tuning

Status: **prepared and locally verified, not submitted** (2026-12-03, America/New_York). This replaces the broad tuning campaign for future work. Preserve its 998 archived games; do not resume its long-budget grid.

## Design

Use corrected native Misty (`king-safe-prune-v1`), Stockfish 14, depth-1 leaves, 500,000 retained worlds, unchanged native selector/material controls, and fixed solver allowances. No neural training. The frozen best320 checkpoint remains the existing belief-failure fallback, with its moves retained in telemetry. Stockfish material fallback and protocol failures reject a game; clock forfeits count in its score.

| Solver seconds | Sampled roots |
|---|---|
| 1, 1.5, 2, 3.5, 5 | 32 |
| 2, 5 | 64 |

Both development references are frozen: corrected 0.5s/32 roots and corrected 5s/64 roots. **No new 10/15/20/30-second games**, including opponents. Existing 10-second results remain archival diagnostics. All seven candidates use **180+2**, max 1,000 plies; solver allowances exclude other turn work, so full-turn times and forfeits still matter. Old 3600+60 scores are not pooled with this study.

1. Screen: seven candidates, two references, eight color pairs per reference: **224 games**.
2. Refine: best two candidates, two references, 24 fresh color pairs per reference: **192 games**.
3. Confirm: selected candidate against frozen 5s/64 roots, **200 fresh games**. If that reference itself wins development, compare it against the distinct runner-up instead of playing 200 self-games.

Total: **616 games**. Development selection pools screen/refinement scores with equal reference coverage. Exact ties prefer lower allowance, fewer roots, then stable configuration ID. Confirmation seeds are separate; confirmation does not reselect the actor. The recorded confirmation criterion is score >=52% and paired-bootstrap lower 95% bound >50%. Report the actual matchup, uncertainty, timing and forfeits even if this criterion fails. No automatic extension, production promotion or claim that 200 games reliably detects small gains.

Output: `out/experiments/misty-practical-20261203`. The first allocation freezes Python/job/native Python sources and initial assets. Exact manifests and per-game hashes protect resume. Eight simple game loops save each completed game and run until 5h55. Interrupted games are retried without being scored. Every allocation requests **six hours**, 16 CPUs, 64G; a clean pause queues one successor, completion queues none, and application errors/manual cancellation stop the chain. This is a maximum per allocation, not a promise of completing the study in one allocation.

## Stop the old campaign, then sync from the Mac

On the server, cancel only the old tuning campaign (including pending successors):

```bash
scancel -u "$USER" --name=misty-tuning
squeue --me
```

On the Mac, the code-replacement sync below follows the previously requested cleanup behavior. Its filter protects data, outputs, environments, logs and native builds from deletion. Do not add `--delete-excluded`.

```bash
cd /Users/jesuscaraball0/code/school_code/67980/fow
rsync -av --delete --filter='merge jobs/code-sync.rules' ./ \
  jesusca@orcd-login.mit.edu:~/fow/
```

The existing server `.conda-misty`, Stockfish/NNUE/native installation, and selected best320 checkpoint are reused. No rebuild is needed. Preflight verifies their identities before submission. If that checkpoint is missing, transfer the exact input from the Mac:

```bash
rsync -avR --ignore-existing \
  out/experiments/top-eleven-policies-round-robin-5400-20261107/snapshots/06.pt \
  jesusca@orcd-login.mit.edu:~/fow/
```

## Preflight and submit on the server

```bash
cd ~/fow
mkdir -p logs
module load miniforge
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$PWD/.conda-misty"
export PYTHONPATH="$PWD/vendor/misty/src${PYTHONPATH:+:$PYTHONPATH}"
sinfo -p mit_normal -h -o '%P %l'
bash -n jobs/misty_practical.sbatch
python -m unittest experiments.test_misty_practical experiments.test_misty_tuning_runner -v
python -m experiments.misty_practical --check-only
```

After these pass:

```bash
practical_job=$(sbatch --parsable --time=06:00:00 jobs/misty_practical.sbatch)
practical_job=${practical_job%%;*}
printf 'Practical tuning job: %s\n' "$practical_job"
squeue --me
```

The live `sinfo` command checks the partition's current limit; no remote resource availability was checked during local preparation. No GPU is requested. Do not submit another copy while a current practical allocation or successor is active.

## Monitor, resume, download

```bash
cd ~/fow
tail -F out/experiments/misty-practical-20261203/run.log
# Or per-allocation logs:
tail -F "logs/misty-practical-${practical_job}.out" "logs/misty-practical-${practical_job}.err"
```

After leaving the log viewer with Ctrl-C:

```bash
cat out/experiments/misty-practical-20261203/status.json
squeue --me
sacct -S 2026-12-03 -X --name=misty-practical \
  -o JobID,State%24,Elapsed,ExitCode
```

Status includes `completed_games`, `target_games: 616`, and `remaining_games`. Completion requires `complete: true` and `results.json`. If manually cancelled or successor submission failed, first check there is no active/pending practical job; then resume using the same `sbatch` command. The job uses its frozen source and validates cached games. Do not reset the output or edit its manifest.

From the Mac, download partial or complete results into a distinct directory:

```bash
cd /Users/jesuscaraball0/code/school_code/67980/fow
mkdir -p out/cluster/misty-practical-20261203
rsync -av --partial --progress \
  --exclude='.allocation.lock' --exclude='.training.lock' \
  --exclude='*.tmp' --exclude='*.pending.jsonl' \
  jesusca@orcd-login.mit.edu:~/fow/out/experiments/misty-practical-20261203/ \
  out/cluster/misty-practical-20261203/
```

## Verification

Passed 29 targeted native/configuration/runner/guard/RL regression tests, production native preflight and shell syntax. A bounded native smoke completed all three stages (six capped games), completed resume retained every game hash, and deadline-pause resume completed all three stages. Mocked shell checks cover six-hour successors, transient submission retry, persistent outage, completion without a successor and application failure without a successor. Capped smoke draws test the pipeline, not playing strength. No server jobs were submitted or cancelled during preparation.

Implementation: [runner](../experiments/misty_practical.py), [configuration/selection checks](../experiments/test_misty_practical.py), [job](../jobs/misty_practical.sbatch). Evidence motivating the cuts remains in [stage146](RL_EXPERIMENT_HISTORY.md#stage-146); preparation is recorded in [stage147](RL_EXPERIMENT_HISTORY.md#stage-147).
