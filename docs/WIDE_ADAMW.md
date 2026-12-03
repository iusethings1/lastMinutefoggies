# Wide outcome PPO with a single learning rate

Start from the selected wide outcome-pretrained epoch47 checkpoint, with its
trained critic preserved. Run400 PPO updates (6400 new games), using AdamW
with **1e-5 for every parameter**, betas(0.9,0.999), epsilon1e-5 and decoupled
weight decay0.01. No learning-rate schedule. All other PPO settings match the
existing wide400 recipe: gamma0.99, lambda1, four passes, minibatch128,
ratio clip0.2, value coefficient0.5 (half-MSE implementation), entropy0.01,
global gradient clip0.5, target KL0.02, temperature0.9, seed7980,256-ply cap.
Dropout stays off and BN running buffers stay fixed; encoder and BN affine
parameters remain trainable. Each update has eight games against each frozen
incumbent, four per color per opponent: Full latest2200 and Residual best1200.

Outputs are isolated under
`out/experiments/boosted-outcome-wide-ppo-adamw-lr1e-5-400/`:

- `run/policy.pt`: latest state, optimizer/RNG, and independently selected best.
- `run/metrics.json`, plots and activation diagnostics: ordinary PPO metrics.
- `pipeline.json`: recipe, hashes, session devices and progress.
- `before-ppo-benchmark.json`, `latest400-benchmark.json`,
  `selected-best-benchmark.json`:100-game CPU benchmarks,50/opponent,
  seed572940,temperature0.9,one Torch thread, matching the historical protocol.

The checkpoint selector uses40 games every20updates, seed9137. Final benchmark
results do not replace the selector's best. The historical Adam wide400 run scored
46.5% before PPO,53.5% latest400 and60.5% selected-best320 on this benchmark.

This compares **combined recipes**: the historical run used Adam, no decay and
head LR1e-3; this run uses AdamW, decay0.01 and head LR1e-5. Its encoder/policy
LR remains1e-5. CUDA training versus the historical CPU training is an additional
execution difference. A gain cannot be attributed solely to optimizer choice.

## Transfer from the local repository

The server already needs the existing repository and `.venv-cnn` environment.
From the local repository root:

```bash
rsync -avR rl/ppo.py rl/train.py rl/train_wide_balanced.py \
  rl/train_wide_adamw.py jobs/wide_adamw.sbatch \
  jesusca@orcd-login.mit.edu:~/fow/

rsync -av --ignore-existing --relative \
  out/experiments/boosted-outcome-wide-cnn-28107503/best_policy.pt \
  out/experiments/boosted-outcome-wide-cnn-ppo-400-balanced-frozen-opponents/frozen-opponents/ \
  jesusca@orcd-login.mit.edu:~/fow/
```

No existing Adam PPO checkpoint is needed or copied. Source and frozen-opponent
SHA256 checks reject a mismatched file instead of silently changing the recipe.
Historical replay data is not needed for on-policy training.

## Validate and submit on the server

```bash
cd ~/fow
module load miniforge
source .venv-cnn/bin/activate
mkdir -p logs
python rl/train_wide_adamw.py --check-only --device cpu --threads 1
sbatch --parsable jobs/wide_adamw.sbatch
```

The job requests one GPU, four CPUs,32GiB and six hours in `mit_normal_gpu`.
Logs are `logs/wide-adamw-JOBID.out` and `.err`. Monitor with
`squeue -u "$USER"` and `tail -f logs/wide-adamw-JOBID.out` (substitute the
returned job ID). If the allocation ends before completion, submit the **same**
sbatch command again: it resumes towards400 total updates, never400 additional.
The driver stops at update boundaries after5h45m to leave shutdown time.

To inspect final aggregate outcomes:

```bash
python - <<'PY'
import json
from pathlib import Path
out = Path('out/experiments/boosted-outcome-wide-ppo-adamw-lr1e-5-400')
for name in ['before-ppo', 'latest400', 'selected-best']:
    p = out / (name + '-benchmark.json')
    if p.exists():
        d = json.loads(p.read_text())
        print(name, 'update', d['selected_update'],
              'W/L/D', d['wins'], d['losses'], d['draws'],
              'score', f"{d['score']:.1%}")
PY
```
