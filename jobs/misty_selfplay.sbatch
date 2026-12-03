#!/usr/bin/env bash
#SBATCH --job-name=fow-misty-data
#SBATCH --partition=mit_normal
#SBATCH --array=0-31%8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=logs/misty-data-%A_%a.out
#SBATCH --error=logs/misty-data-%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the FoW repository root}"

if ! command -v conda >/dev/null; then
    module load miniforge
fi
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$PWD/.conda-misty"
export PYTHONPATH="$PWD/out/external/misty-5ba2c31/src"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1
output="${FOW_SELFPLAY_OUTPUT:-$PWD/out/experiments/misty-orcd-v1}"
workers="${SLURM_CPUS_PER_TASK:-4}"
shard="${SLURM_ARRAY_TASK_ID:-0}"

case "${1:-source}" in
    source)
        exec python -u -m experiments collect misty-selfplay --output "$output" --shard "$shard" \
            --workers "$workers" --pairs "${FOW_PAIRS_PER_SHARD:-32}"
        ;;
    branches)
        exec python -u -m experiments collect misty-selfplay-outcomes --output "$output" --shard "$shard" \
            --workers "$workers" --roots-per-split "${FOW_BRANCH_ROOTS_PER_SPLIT:-4}" \
            --repeats "${FOW_BRANCH_REPEATS:-4}"
        ;;
    source-index)
        exec python -u -m experiments collect misty-selfplay --output "$output" --index \
            --expected-shards "${FOW_EXPECTED_SHARDS:-32}"
        ;;
    branch-index)
        exec python -u -m experiments collect misty-selfplay-outcomes --output "$output" --index \
            --expected-shards "${FOW_EXPECTED_SHARDS:-32}"
        ;;
    *)
        printf 'Expected source, source-index, branches or branch-index\n' >&2
        exit 2
        ;;
esac
