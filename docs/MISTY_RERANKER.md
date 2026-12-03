# Native Misty reranker experiment

This experiment tests whether Misty has repeatable move-selection errors and whether a compact learned correction can recover them. The existing `misty-orcd-v1` source games supply observation histories and game-level train, validation, and test partitions. The PSRO opponent holdout is reserved for a later opponent-generalization test.

The collection array selects up to four train, two validation and two test games per source shard, with one root per game. It reconstructs the acting player's belief using only that player's observations and completed own moves, runs the native v1.6 solver for 0.5 seconds, and records its actual guarded choice. The candidate set is the union of that choice, the top two native-value actions and best320's leading legal action. Alternatives must pass the native material and catastrophe guards. Book decisions, empty beliefs and positions with fewer than two surviving candidates are recorded as exclusions. Coverage is reported in the index.

Each candidate receives 16 continuations against native Misty, sharing seeds across candidates. The source prefix is forced through the canonical referee, followed by the candidate, then native play on both sides. The 180+2 clock runs during each continuation, with a 1,000-ply safety cap. The index rejects capped outcomes as training targets. The forced prefix reconstructs information and repetitions but does not reproduce the source game's elapsed thinking time. A fresh native probe can choose a different move from the original game because its search seed and reconstructed clock differ.

The root snapshot records native action value and value gap, raw and purified strategy probabilities, immediate king danger and win frequency over 32 hypothetical belief boards, search iteration and root counts, and candidate coordinates. A frozen verified best320 encoder supplies a 256-dimensional history representation and legal policy probabilities. Neither the recorded hidden board nor continuation outcomes enter the feature vectors. The original source root tokens are checked against the reconstructed tokens.

## Comparisons and fitting

The independent-seed comparison chooses the candidate with highest mean score on the first eight seeds and evaluates its advantage over the native choice on the last eight. Ties prefer the native choice. This is a diagnostic for a repeatable opportunity and is conditional on the tested continuation policy and candidate set.

Two small residual models use the same candidates. The native-features control excludes the history embedding and the history-derived policy probability. The history model includes both. Candidate generation is shared and includes a best320 proposal. Each model uses a 64-unit SiLU head, two training seeds, AdamW at 1e-3, weight decay 1e-3, batch 16, gradient clip 1, and 60 epochs. The history representation is frozen and normalized. The head starts at zero. Its fixed prior prefers the actual native choice, charges alternatives a 0.02 score margin, and penalizes half of any native-value deficit. Thus the zero correction reproduces the guarded native choice even when Misty mixes actions.

Training minimizes Smooth L1 error on within-root paired score differences using all 16 train seeds, plus a 0.01 residual penalty. Each source root contributes equal weight. Validation selection uses only the first eight validation seeds. Selected models are ensembled within each arm, then evaluated on the last eight validation and test seeds. Test positions and scores do not select models. Reports include the actual native choice, highest native-value action, independent-seed alternative, native-features correction, and history correction. Intervals resample source color pairs and describe this fixed training campaign. They do not cover training-replication uncertainty or establish playing strength.

Collection resumes from checksum-verified completed roots and atomic per-game artifacts. A time-forfeit continuation gets one retry with the same seed. Persistent errors stop the shard and preserve diagnostics. Fitting deterministically restarts if interrupted before completion. A completed fit is checked and reused. Changed code, inputs or settings require a new output directory.

## Sync from the Mac

The ORCD `.conda-misty` environment, native build, source dataset, and frozen checkpoints from the previous campaign are reused.

```bash
cd /Users/jesuscaraball0/code/school_code/67980/fow
rsync -avR experiments/ bots/ \
  jobs/misty_reranker.sbatch docs/MISTY_RERANKER.md \
  docs/OBSCURO_MISTY_EXPERIMENT_LOG.md \
  jesusca@orcd-login.mit.edu:~/fow/
ssh jesusca@orcd-login.mit.edu
```

## Preflight and submit on ORCD

The CPU tasks request four cores, 24 GiB and six hours, with two collection workers. Verify live partition limits with `sinfo` before submitting. Each shard processes at most eight positions, four candidates and 16 seeds, totaling at most 512 continuations. Overall collection is at most 16,384 continuations before exclusions and duplicate candidates. Runtime depends on belief and guard costs. Unfinished shards can resume with the same command and `--array` restricted to their indices.

```bash
cd ~/fow
mkdir -p logs
module load miniforge
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$PWD/.conda-misty"
export PYTHONPATH="$PWD/out/external/misty-5ba2c31/src"
sinfo -p mit_normal -h -o '%P %l'
python -m experiments collect misty-reranker --check-only

(
  set -e
  collect_job=$(sbatch --parsable jobs/misty_reranker.sbatch collect)
  collect_job=${collect_job%%;*}
  printf 'Collection %s\n' "$collect_job"
  index_job=$(sbatch --parsable --array=0 --cpus-per-task=1 --mem=8G \
    --time=00:30:00 --kill-on-invalid-dep=yes --dependency="afterok:$collect_job" \
    jobs/misty_reranker.sbatch index)
  index_job=${index_job%%;*}
  printf 'Index %s\n' "$index_job"
  fit_job=$(sbatch --parsable --array=0 --cpus-per-task=2 --mem=8G \
    --time=01:00:00 --kill-on-invalid-dep=yes --dependency="afterok:$index_job" \
    jobs/misty_reranker.sbatch fit)
  printf 'Fit %s\n' "${fit_job%%;*}"
)
```

Monitor with the printed IDs. Replace `COLLECTION_JOB_ID` and `FIT_JOB_ID` below.

```bash
squeue --me
sacct -S 2026-11-18 -X --name=misty-rerank \
  -o JobID,State%24,Elapsed,ExitCode
tail -F logs/misty-rerank-COLLECTION_JOB_ID_0.out logs/misty-rerank-COLLECTION_JOB_ID_0.err
# After leaving tail
tail -n 80 logs/misty-rerank-FIT_JOB_ID_0.out
python - <<'PY'
import json
from pathlib import Path
p = Path('out/experiments/misty-reranker-v1')
print(json.loads((p/'index.json').read_text())['statuses'])
print(json.dumps(json.loads((p/'fit/results.json').read_text())['confirmation'], indent=2))
PY
```

## Full-game screen after reviewing the pilot

If the history reranker shows an advantage on confirmation seeds and coverage is adequate, run a frozen 64-game screen against native Misty. The adapter uses the same candidate construction and features, preserves native guards, and charges all model and feature overhead to the actual game clock. All forfeits count toward the result and are reported. This is a new test of repeatedly changing decisions and of runtime overhead. A positive screen should receive fresh-seed confirmation before promotion. The history arm is fixed in advance for this screen, avoiding selection between arms on test results.

```bash
cd ~/fow
(
  set -e
  live_job=$(sbatch --parsable --array=0-7%8 jobs/misty_reranker.sbatch live)
  live_job=${live_job%%;*}
  printf 'Live games %s\n' "$live_job"
  live_index=$(sbatch --parsable --array=0 --cpus-per-task=1 --mem=4G \
    --time=00:20:00 --kill-on-invalid-dep=yes --dependency="afterok:$live_job" \
    jobs/misty_reranker.sbatch live-index)
  printf 'Live index %s\n' "${live_index%%;*}"
)
```

The full-game result is `out/experiments/misty-reranker-v1/live/results.json`. Reranker choice telemetry is saved beside each game replay.

## Download to the Mac

```bash
cd /Users/jesuscaraball0/code/school_code/67980/fow
mkdir -p out/cluster/misty-reranker-v1
rsync -av --partial --progress --exclude='.training.lock' --exclude='*.tmp' \
  jesusca@orcd-login.mit.edu:~/fow/out/experiments/misty-reranker-v1/ \
  out/cluster/misty-reranker-v1/
```

The files to inspect first are `index.json`, `fit/results.json`, `fit/decisions.json`, and, after the optional screen, `live/results.json`.

## Unified comparison runner

The `evaluate misty-reranker` route now uses `experiments/evaluate.py`. Its
`--fit`, `--output`, `--shard`, `--pairs`, `--workers`, `--index` and
`--expected-shards` interface remains available. New live output uses the generic
comparison manifest and `results.json` standings/matchups. Use a fresh output
directory when changing from an older runner; original live schemas and exact
resume code are retained in the source archive. Native Misty remains the
reference; the completed current reranker has not earned this optional screen.
