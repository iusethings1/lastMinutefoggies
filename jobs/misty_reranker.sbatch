#!/usr/bin/env bash
#SBATCH --job-name=misty-rerank
#SBATCH --partition=mit_normal
#SBATCH --array=0-31%8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=logs/misty-rerank-%A_%a.out
#SBATCH --error=logs/misty-rerank-%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
if ! command -v conda >/dev/null; then
    module load miniforge
fi
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$PWD/.conda-misty"
export PYTHONPATH="$PWD/out/external/misty-5ba2c31/src"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1
output="${FOW_RERANK_OUTPUT:-$PWD/out/experiments/misty-reranker-v1}"
dataset="${FOW_RERANK_SOURCE:-$PWD/out/experiments/misty-orcd-v1}"
shard="${SLURM_ARRAY_TASK_ID:-0}"

case "${1:-collect}" in
    collect)
        exec python -u -m experiments collect misty-reranker --source "$dataset" --output "$output" \
            --shard "$shard" --workers 2
        ;;
    index)
        exec python -u -m experiments collect misty-reranker --output "$output" --index
        ;;
    fit)
        exec python -u -m experiments fit misty-reranker --input "$output" --threads "${SLURM_CPUS_PER_TASK:-2}"
        ;;
    live)
        exec python -u -m experiments evaluate misty-reranker --fit "$output/fit" --output "$output/live" \
            --shard "$shard" --workers 2
        ;;
    live-index)
        exec python -u -m experiments evaluate misty-reranker --output "$output/live" --index
        ;;
    *)
        printf 'Expected collect, index, fit, live or live-index\n' >&2
        exit 2
        ;;
esac
