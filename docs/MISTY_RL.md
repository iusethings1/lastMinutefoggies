# Native Misty with a trainable best320 encoder

The campaign performs 1,000 policy updates, each using 64 completed games against frozen native Misty. It evaluates the current controller at update 0 and every 100 updates using 200 fresh color-balanced games. The selected checkpoint then receives 1,000 additional fresh confirmation games. The full run has 64,000 training games and 3,200 evaluation/confirmation games.

The initial encoder is the verified best320 snapshot at PPO update 320, SHA-256 `c7177b79558e202e3a0663648b138f87679912a96b397482ac3a6824d629e601`. Its 2,319,104 encoder parameters are trainable at LR 1e-5. New 128-unit policy and value heads train at LR 3e-4. Batch-normalization running buffers stay fixed and dropout stays disabled during collection, optimization and evaluation. Evaluation uses the same categorical sampling rule as collection, with gradients disabled.

Native Misty v1.6 supplies the actual guarded move and a shortlist from the existing native candidate extractor. A separate frozen best320 copy supplies its candidate proposal and native feature fields. Candidate generation therefore stays independent of the trainable encoder. The controller reads private boosted-history tokens and the recorded candidate features. It starts with 99% probability on accepting the actual native move, sharing the remaining 1% among available alternatives. Every later controller decision in a training game uses that game's frozen learner version. Book moves, single-candidate decisions and native belief-exhaustion fallback remain fixed behavior and produce no intervention-policy action.

Each sampled intervention has its own logged conditional probability. PPO uses that probability, the recorded shortlist, native features and raw private history tokens. It recomputes encoder features with gradients enabled during optimization. It does not substitute the native CFR probability for the learned intervention probability. Native engine RNG state is preserved around the additional guard checks by the reused candidate extractor.

The complete-game reward is win +1, loss −1, draw 0, with gamma 1. The fresh value head predicts this return. Advantages use Monte Carlo returns minus rollout-time value predictions. PPO uses up to four epochs, 32-decision optimizer minibatches, clipping 0.2, target KL 0.02, entropy coefficient 0.001, value coefficient 0.5, global gradient clip 0.5 and AdamW with zero weight decay and epsilon 1e-5. The batch of 64 refers to games per policy update. Optimizer minibatch steps are logged separately from the 1,000 policy updates.

Both sides use the canonical 180+2 clock and 1,000-ply game cap. Misty has its frozen Stockfish 14 leaf, 500,000-position belief cap and 0.5-second solver allowance. All feature extraction, encoder inference and decision logging costs are charged to the learner's clock. Time forfeits count toward game score and are reported. Other protocol failures stop the campaign with a saved diagnostic.

## Transfer from the Mac

This mirrors source files and removes stale server code after the repository cleanup. The filter protects `out/`, `game_data/`, logs, builds, environments, hidden directories and non-code files. It also transfers experiment roster JSON files. Do not add `--delete-excluded`: excluded files must remain protected. Review the dry run, then execute the same sync without `--dry-run`. Existing campaigns continue using their frozen source snapshot.

```bash
cd /Users/jesuscaraball0/code/school_code/67980/fow
remote=jesusca@orcd-login.mit.edu

rsync -av --delete --dry-run --itemize-changes \
  --filter='merge jobs/code-sync.rules' ./ "$remote:~/fow/"

rsync -av --delete --itemize-changes \
  --filter='merge jobs/code-sync.rules' ./ "$remote:~/fow/"

rsync -avR --ignore-existing \
  out/experiments/top-eleven-policies-round-robin-5400-20261107/snapshots/06.pt \
  "$remote:~/fow/"
ssh "$remote"
```

## Preflight and launch on ORCD

The existing `.conda-misty` CPU environment and native build are reused. The default allocation requests 16 CPU cores, 64 GiB and six hours, with eight parallel games and eight training threads. Live resource availability still needs the `sinfo` check below. The standard CPU partition and checkpointing guidance are described in [ORCD's scheduler documentation](https://orcd-docs.mit.edu/running-jobs/overview/) and [FAQ](https://orcd-docs.mit.edu/faqs/).

```bash
cd ~/fow
mkdir -p logs
module load miniforge
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$PWD/.conda-misty"
export PYTHONPATH="$PWD/out/external/misty-5ba2c31/src"
sinfo -p mit_normal -h -o '%P %l'
python -m rl.misty_train --check-only --threads 1
python -m unittest rl.test_misty_rl -v
rl_job=$(sbatch --parsable jobs/misty_rl.sbatch)
printf 'Initial job %s\n' "${rl_job%%;*}"
```

The job freezes the Python source, native Misty Python source, initial encoder, Stockfish binary and NNUE under `out/experiments/misty-rl-20261119`. The installed Rust extension is fingerprinted and checked on resume. Changes to the original working tree do not change a running campaign's frozen Python source.

Each allocation runs for a bounded interval and starts no new game in the final 45 minutes of that interval, leaving room for its active full games to finish. It saves model, optimizer, CPU Torch RNG, Python RNG, update counters and metrics atomically after each policy update and evaluation. Games are saved individually before the phase ledger is committed. An interrupted collection resumes the same policy version and verifies cached game identities and checksums. It cannot update the learner until all 64 games are present.

A clean pause submits one successor with an `afterok` dependency on the current job. It resumes from `latest.pt`. The campaign automatically continues across allocations through update 1,000 and final confirmation. Failed training or protocol checks exit nonzero and stop automatic submission. Actual Slurm scheduling and remote runtime have yet to be exercised for this campaign.

## Tail logs and check progress

The combined log stays at one path across allocations.

```bash
cd ~/fow
tail -F out/experiments/misty-rl-20261119/run.log
```

After leaving `tail`, inspect progress and the scheduler.

```bash
cat out/experiments/misty-rl-20261119/status.json
cat out/experiments/misty-rl-20261119/job-chain.txt
squeue --me
sacct -S 2026-11-19 -X --name=misty-rl \
  -o JobID,State%24,Elapsed,ExitCode
```

Per-allocation stdout and stderr are `logs/misty-rl-JOB_ID.out` and `logs/misty-rl-JOB_ID.err`.

```bash
# Substitute a job ID printed at submission or listed in the chain.
tail -F logs/misty-rl-JOB_ID.out logs/misty-rl-JOB_ID.err
```

`status.json` reports committed update, current phase and saved game count. `metrics.json` contains rollout scores, override rates, fresh evaluation scores, PPO KL, probability reconstruction errors, encoder/head parameter changes and critic diagnostics. `latest.pt` is the resumable state. `eval-policy-*.pt` are frozen evaluation checkpoints. `results.json` appears after all updates and the independent confirmation. A high selection score is subject to the fresh confirmation result.

For a diagnosed failed allocation, resubmit the same entry script from `~/fow`. Its frozen campaign and cached games are reused. Stop a campaign by cancelling its active and already queued continuation jobs shown by `squeue`; both belong to the `misty-rl` name. Use a new `FOW_MISTY_RL_OUTPUT` directory for changed experiment settings.

## Retrieve from the Mac

```bash
cd /Users/jesuscaraball0/code/school_code/67980/fow
mkdir -p out/cluster/misty-rl-20261119
rsync -av --partial --progress \
  --exclude='.allocation.lock' --exclude='.training.lock' \
  --exclude='*.tmp' --exclude='*.pending.jsonl' \
  jesusca@orcd-login.mit.edu:~/fow/out/experiments/misty-rl-20261119/ \
  out/cluster/misty-rl-20261119/
```

## Local verification

Five regression checks cover zero-head native preference, masked actions, an independent frozen proposer, gradient updates reaching the encoder with fixed inference buffers, and partial-phase resume with corruption detection. A bounded native smoke exercised real game collection, optimization, evaluation and confirmation at a reduced solver allowance and game cap. Its capped outcomes are pipeline checks. Production playing strength is pending the ORCD run. Shell continuation branches are checked with mocked scheduler commands, and the job file passes `bash -n`.
