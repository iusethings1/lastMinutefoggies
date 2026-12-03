#!/bin/bash
#SBATCH --job-name=fow-psro13
#SBATCH --partition=mit_normal_gpu
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/psro13-%j.out
#SBATCH --error=logs/psro13-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from ~/fow}"
module load miniforge
source .venv-cnn/bin/activate
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/fow-psro13-${SLURM_JOB_ID}"
export PYTHONPYCACHEPREFIX="${SLURM_TMPDIR:-/tmp}/fow-psro13-cache-${SLURM_JOB_ID}"
mkdir -p "$MPLCONFIGDIR"
nvidia-smi
python -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__,torch.cuda.get_device_name(0))'
srun python -u rl/run_psro_thirteen.py --device cuda --threads "$SLURM_CPUS_PER_TASK"
