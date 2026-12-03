# Misty self-play on ORCD

The default CPU array generates up to **2,048 complete source games** under the canonical 180+2 referee. Each shard plays 32 color pairs. Half are Misty self-play, a quarter face best320 at temperature 0.6, and the remaining pairs are divided between medium320 and PSRO best3900. Misty uses v1.6, frozen Stockfish 14, a 500,000-position belief cap, a 0.5-second solver allowance, and the existing best320 fallback.

Every accepted game stores a canonical replay and up to four decision positions. The collector samples early, middle, late, and hidden-attack positions when available. Each root contains causal actor tokens, the observation-derived legal set, the played move, and up to three best320 candidates. Next-turn king danger on the recorded board is a separate label. The index keeps both colors of a seed in the same split, reserves the entire PSRO opponent family, and deduplicates identical move sequences in favor of the stricter split.

The optional second array plays branches from up to four train and four validation games per shard. Each candidate gets four paired seeds against each of two continuation arms. The acting side is Misty in both arms and the opponent is Misty or medium320. The referee plays the recorded prefix and forced candidate, then each bot continues from the resulting observations. The prefix uses the continuation run's clock and does not reproduce the source game's elapsed thinking time. The outcome index reports raw scores by arm, paired action differences, standard errors, and agreement across seed halves.

## Sync from the Mac

```bash
cd /Users/jesuscaraball0/code/school_code/67980/fow
remote=jesusca@orcd-login.mit.edu

rsync -avR experiments/ bots/ referee.py rl/{__init__,game,policy,storage}.py \
  starters/shared/{model,moves,boosted_features,observation_history}.py \
  training/{artifacts,datasets}.py jobs/setup_misty_orcd.sh \
  jobs/misty_selfplay.sbatch docs/MISTY_SELFPLAY.md \
  docs/OBSCURO_MISTY_EXPERIMENT_LOG.md "$remote:~/fow/"

rsync -avR --exclude='__pycache__/' --exclude='*.pyc' \
  --exclude='stockfish' --exclude='*.o' --exclude='*.d' --exclude='*.gc*' \
  --exclude='*.prof*' --exclude='.DS_Store' \
  out/external/misty-5ba2c31/{LICENSE,src/,fow_rust/Cargo.toml,fow_rust/Cargo.lock,fow_rust/pyproject.toml,fow_rust/src/} \
  out/external/stockfish14/{Copying.txt,src/} "$remote:~/fow/"

rsync -avR --ignore-existing \
  out/experiments/top-eleven-policies-round-robin-5400-20261107/snapshots/06.pt \
  out/experiments/psro-best3900-fresh-panel-20261111/snapshots/{medium320,psro3900}.pt \
  "$remote:~/fow/"

ssh "$remote"
```

## Build and submit on ORCD

Run the one-time dependency setup on the login node and build the Linux binaries on a compute node. The build runs a checkpoint and engine preflight. The sbatch file uses the CPU `mit_normal` partition, with four cores and 24 GiB per array task and up to eight tasks active. Check your live partition limits before submission. [ORCD scheduler documentation](https://orcd-docs.mit.edu/running-jobs/overview/)

```bash
cd ~/fow
mkdir -p logs
module load miniforge
sinfo -p mit_normal -h -o '%P %l'
bash jobs/setup_misty_orcd.sh deps
srun -p mit_normal -c 4 --mem=12G -t 00:45:00 bash jobs/setup_misty_orcd.sh build
```

Submit the source array and its index. The index starts once every source task succeeds.

```bash
source_job=$(sbatch --parsable jobs/misty_selfplay.sbatch source)
source_job=${source_job%%;*}
source_index_job=$(sbatch --parsable --array=0 --cpus-per-task=1 --mem=4G \
  --time=00:20:00 --dependency="afterok:$source_job" jobs/misty_selfplay.sbatch source-index)
source_index_job=${source_index_job%%;*}
printf 'source=%s index=%s\n' "$source_job" "$source_index_job"
```

For paired outcome labels, submit the branch array and its index. The source index must be available first.

```bash
branch_job=$(sbatch --parsable --dependency="afterok:$source_index_job" jobs/misty_selfplay.sbatch branches)
branch_job=${branch_job%%;*}
branch_index_job=$(sbatch --parsable --array=0 --cpus-per-task=1 --mem=4G \
  --time=00:20:00 --dependency="afterok:$branch_job" jobs/misty_selfplay.sbatch branch-index)
branch_index_job=${branch_index_job%%;*}
printf 'branches=%s index=%s\n' "$branch_job" "$branch_index_job"
```

If the source index job has already left the scheduler, verify `out/experiments/misty-orcd-v1/index.json` exists and submit `branches` without the dependency on that completed job.

## Monitor and resume

```bash
squeue --me
tail -F "logs/misty-data-${source_job}_0.out" "logs/misty-data-${source_job}_0.err"
# After leaving tail
sacct -j "$source_job,$source_index_job" --format=JobID,JobName,State,Elapsed,ExitCode
# For the optional branch stage
tail -F "logs/misty-data-${branch_job}_0.out" "logs/misty-data-${branch_job}_0.err"
sacct -j "$branch_job,$branch_index_job" --format=JobID,JobName,State,Elapsed,ExitCode
```

Successful games are written atomically. To resume, resubmit the unfinished array indices with the same code, settings, and output directory. For example, use `sbatch --array=4,9%8 jobs/misty_selfplay.sbatch source` for shards 4 and 9. Review any `failure-*.json` diagnostics before retrying. If the original index job has an unsatisfied dependency, submit a new index after the replacement array succeeds. Use a new `FOW_SELFPLAY_OUTPUT` directory for settings changes. `FOW_PAIRS_PER_SHARD`, `FOW_BRANCH_ROOTS_PER_SPLIT` and `FOW_BRANCH_REPEATS` control data volume.

## Download to the Mac

```bash
cd /Users/jesuscaraball0/code/school_code/67980/fow
mkdir -p out/cluster/misty-orcd-v1
rsync -av --exclude='.training.lock' --exclude='*.tmp' \
  jesusca@orcd-login.mit.edu:~/fow/out/experiments/misty-orcd-v1/ \
  out/cluster/misty-orcd-v1/
```

The source dataset starts at `index.json`. The paired training targets start at `branches/index.json` and refer back to the source games and their root tokens.
