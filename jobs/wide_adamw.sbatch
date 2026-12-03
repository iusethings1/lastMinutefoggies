#!/bin/bash
#SBATCH --job-name=fow-wide-adamw
#SBATCH --partition=mit_normal_gpu
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/wide-adamw-%j.out
#SBATCH --error=logs/wide-adamw-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from ~/fow}"
module load miniforge
source .venv-cnn/bin/activate
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/fow-adamw-${SLURM_JOB_ID}"
export PYTHONPYCACHEPREFIX="${SLURM_TMPDIR:-/tmp}/fow-pycache-${SLURM_JOB_ID}"
mkdir -p "$MPLCONFIGDIR" logs
nvidia-smi
python -c 'import torch; assert torch.cuda.is_available(); print("PyTorch:",torch.__version__,"GPU:",torch.cuda.get_device_name(0))'
srun python -u rl/train_wide_adamw.py --device cuda --threads "$SLURM_CPUS_PER_TASK" --time-budget-seconds 20700
