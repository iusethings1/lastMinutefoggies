# Prepared 13-policy PSRO campaign: 5,000 additional PPO updates

Status: **prepared only**. No new games,PPO updates,server commands or jobs have
been started. The completed preparation driver copied frozen weights and imported
existing evidence without calling a game engine or optimizer. Its original source
is archived at `out/refactor-backups/retired-work-20261119/prepare_psro_thirteen.py`;
see the [cleanup recovery index](CODE_CLEANUP.md) before reproducing it.

## Matrix readiness

Population: `out/psro/boosted-thirteen-5000/`.

- 13immutable actors: the exact11snapshots from the expanded tournament,plus full
 CNN latest2200 and residual best1200 from their existing frozen opponent files.
- 78unordered pairs in the13×13matrix;55pairs/5500games are imported and verified.
- 23pairs/2300games remain unplayed,all involving full/residual. Missing cells are
 JSON null and `?` in `prepared-matrix.png`,not fabricated ties.
- The exact13-policy mixture cannot be solved until those remaining games exist.
 The earlier three-policy-support calculation applied only to the11-policy game.
- Importer validates snapshot digests,protocol,per-game outcomes,counts,colors and
 seed blocks before an atomic commit. It rejects conflicting evidence and is
 idempotent. Original results and all resumable models remain unchanged.

The eventual launch first completes only those23missing pairs. New payoff games
use deterministic pair/replicate seeds from base973411; imported games retain
seeds948310–948314. Both use the same clocks,cap,temperature and balanced colors.
Payoff/selection inference usesCPU/one Torch thread. CPU library/hardware versions
can still change floating arithmetic; provenance is retained rather than claiming
bitwise equivalence across machines.

## Proposed experiment parameters

|Parameter|Setting|
|---|---|
|Learner|Wide outcome boosted64channels/256dense,3residual blocks,3,372,033parameters|
|Inputs|1819boosted planes:20own-turn observation/action histories plus last-seen/age/context|
|Initial training state|Supervised wide best epoch47; trained outcome value head preserved; fresh Adam and seed7980|
|Budget meaning|5000additional PPO updates inside PSRO,NOT5000PSRO rounds|
|Rounds|10total PSRO rounds|
|PPO response budget|500updates per round,8000fresh training games per response|
|Final training target|5000 PPO updates, starting at0|
|Isolated learner checkpoint|out/rl/psro-thirteen-wide-outcome-from-supervised/policy.pt|
|Training games/update|16;one opponent draw per color-balanced pair,8draws/update|
|Initial population|13frozen actors;only the learner updates|
|Population growth|Add latest response after each500-update round;at most23members|
|Admission/pruning|Admit each completed latest response unless duplicate;no pruning|
|Response initialization|Warm-start previous response;preserve optimizer/RNG across rounds|
|Meta-solver|Symmetric two-player regret matching,20000iterations per solve|
|Mixture exploration|95%solver mixture+5%uniform over current population;floor=0.05/N|
|Mixture refresh|After every response is added and its missing matchups are evaluated|
|Mixture during response|Fixed throughout its500updates|
|Payoff budget|100games/unordered pair,50per color;old measurements cached|
|Meta-game utility|Centered score:win+1,draw0,loss−1|
|PPO terminal reward|Win+1,draw+0.1,loss−1;distinct from solver utility|
|Fixed selection benchmark|The original13actors,uniformly weighted;does not grow|
|Selection cadence|Every100updates plus initial evaluation;10games/opponent,130total|
|Selection seed|9137;fixed repeated selector,not an untouched test set|
|Payoff seed|973411,hashed with immutable pair IDs and replicate index|
|Training base seed|7980 initially; saved RNG resumes across later rounds/allocations|
|Regular checkpoint|Same canonical policy.pt after every completed update,atomic|
|New-best checkpoint|Immediately after a better fixed-benchmark selection score|
|Historical best preservation|Existing fixed-opponent PPO checkpoint remains separate and unchanged|
|Diagnostics/plot cadence|Every100updates and each response end;raw metrics every update|
|Training hardware|One CUDA GPU,four CPU threads|
|Payoff/selection hardware|CPU,one Torch thread|
|Allocation|mit_normal_gpu,one GPU,four CPUs,32GiB,six hours|
|Clean-stop budget|5h45m,between completed work units;resubmit same script to continue|
|Automatic resubmission|Not installed;no queued jobs exist from preparation|

The5%uniform component is total exploration mass,not5%for every policy. Initially
its per-policy minimum is0.3846%; it decreases as population grows. Solver
residuals are reported after smoothing and describe only the empirical restricted
game,not full-game exploitability or a convergence guarantee. Finite-budget PPO
with the existing draw bonus is an approximate response oracle.

|PPO parameter|Setting|
|---|---|
|Optimizer|Adam|
|Encoder/policy LR|1e-5,constant|
|Value-head LR|1e-3,constant|
|Betas|0.9,0.999|
|Epsilon|1e-5|
|Weight decay|0|
|PPO passes|4maximum per rollout;KL can stop earlier|
|Minibatch size|128learner decisions|
|Policy ratio clip|0.2|
|Global gradient clip|0.5|
|Target KL / early-stop threshold|0.02 /0.03|
|Entropy coefficient|0.01|
|Value coefficient|0.5onhalf-MSE,equivalent to0.25×raw MSE|
|Advantage normalization|Whole rollout|
|Gamma / GAE lambda|0.99per learner decision /1.0|
|Sampling temperature|0.9|
|Maximum game length|256plies;canonical draw cap|
|Clocks|180seconds+2seconds/move|
|Dropout / BN|Dropout off,BN running buffers fixed;weights trainable|
|Extra value pretraining|None;trained critic preserved|
|LR scheduler / AMP|None /off|
|Unrequested opponents|None;no implicit self-play pool|

The new fixed benchmark starts a fresh selection context. Existing latest5400
and its embedded best4800 remain in their original PPO file; neither initializes
the new learner. The source actor, encoder and trained outcome value head are
loaded from supervised epoch47; supervised optimizer state is not loaded. Population admission uses each response's latest endpoint,
which is a different objective from best on the fixed benchmark. No checkpoint
has been promoted by setup. Old best320 is still a frozen population member.

## Work and time budget

Training:80000new games. Initial missing matrix:2300games. If all10responses are
new,their13+14+…+22matchups require17500games. Fixed selection requires
51×130=6630games including initial evaluation. Thus up to**106430new games**
plus the5500already imported. There is no separate final held-out tournament in
this budget;matrix and selector results are training feedback.

This is heavier than the earlier5000-update fixed-opponent run. Different
opponents,lengths and logging cost prevent an honest fixed completion-time claim.
It may take multiple allocations. The six-hour request follows the prior working
job and [ORCD scheduler overview](https://orcd-docs.mit.edu/running-jobs/overview/),
not a live account-limit check. The fee-based services page advertises other
limits;run `sinfo` before submission to verify your actual partition/account.

## Commands for later use—none executed during preparation

On your Mac,from the repository root,sync code and the prepared population:

```bash
cd /Users/jesuscaraball0/code/school_code/67980/fow

rsync -av \
  --exclude='.venv*/' --exclude='.git/' --exclude='__pycache__/' \
  --exclude='out/' --exclude='game_data/' --exclude='logs/' --exclude='build/' \
  --include='*/' --include='*.py' --include='*.sbatch' \
  --include='requirements*.txt' --exclude='*' \
  ./ jesusca@orcd-login.mit.edu:~/fow/

rsync -avR \
  out/psro/boosted-thirteen-5000/ \
  out/experiments/boosted-outcome-wide-cnn-28107503/best_policy.pt \
  jesusca@orcd-login.mit.edu:~/fow/
```

Run the transfer once before starting. On later resumptions do not overwrite the
cluster's newer population/checkpoint with the old local prepared files.
This initial transfer updates the prepared plan as well as its frozen snapshots.
Do not repeat it after training starts. The preflight rejects a mismatching
initial checkpoint instead of silently resetting it. Existing environments,
datasets,other model files,and historical result directories are excluded.

On the cluster:

```bash
cd ~/fow
module load miniforge
mkdir -p logs
sinfo -p mit_normal_gpu -h -o "%P %l"
.venv-cnn/bin/python rl/run_psro_thirteen.py --check-only --device cpu

psro_job_id=$(sbatch --parsable jobs/psro_thirteen.sbatch)
echo "$psro_job_id"
squeue --me
tail -F "logs/psro13-${psro_job_id}.out" "logs/psro13-${psro_job_id}.err"
```

After leaving the log viewer:

```bash
sacct -j "$psro_job_id" --format=JobID,JobName,State,Elapsed,ExitCode
```

If the time budget ends early,resubmit the same sbatch file. Ten means ten rounds
total,not ten additional rounds per submission. Matrix pairs and active mixtures
resume;no completed work is intentionally replayed. Existing locks reject a
concurrent writer of this same canonical learner. Initial supervised source hash and later
PSRO ownership/counters are checked by the plan wrapper.

A Slurm COMPLETED state can mean the clean time-budget stop. The campaign is
finished only when all 10 rounds are complete, no round is active, and the
isolated learner has reached update5000.

Download into a distinct evidence directory on your Mac:

```bash
cd /Users/jesuscaraball0/code/school_code/67980/fow
mkdir -p out/cluster/psro-thirteen-5000/population \
         out/cluster/psro-thirteen-5000/learner
rsync -av jesusca@orcd-login.mit.edu:~/fow/out/psro/boosted-thirteen-5000/ \
  out/cluster/psro-thirteen-5000/population/
rsync -av jesusca@orcd-login.mit.edu:~/fow/out/rl/psro-thirteen-wide-outcome-from-supervised/ \
  out/cluster/psro-thirteen-5000/learner/
scp 'jesusca@orcd-login.mit.edu:~/fow/logs/psro13-*.out' \
    'jesusca@orcd-login.mit.edu:~/fow/logs/psro13-*.err' \
    out/cluster/psro-thirteen-5000/
```

The population's meta_strategy.json,rounds,per-pair evidence and canonical PPO
metrics/plots remain the result sources. Operating instructions are not empirical
findings;the root RL report records this setup as prepared only.
