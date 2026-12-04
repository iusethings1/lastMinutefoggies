#!/usr/bin/env bash
#SBATCH --job-name=misty-practical
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/misty-practical-%j.out
#SBATCH --error=logs/misty-practical-%j.err

set -euo pipefail
project="${FOW_MISTY_PRACTICAL_ROOT:-${SLURM_SUBMIT_DIR:?Submit from the FoW repository root}}"
output="${FOW_MISTY_PRACTICAL_OUTPUT:-$project/out/experiments/misty-practical-20261203}"
export FOW_MISTY_PRACTICAL_ROOT="$project" FOW_MISTY_PRACTICAL_OUTPUT="$output"
mkdir -p "$output"
exec 9>"$output/.allocation.lock"
flock -n 9 || { printf 'Another allocation owns this practical campaign\n' >&2; exit 1; }
if ! command -v conda >/dev/null; then module load miniforge; fi
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$project/.conda-misty"
code="$output/source-snapshot"
if [[ ! -f "$code/.ready" ]]; then
    mkdir -p "$code"
    rsync -a --exclude='.git/' --exclude='out/' --exclude='.venv*/' --exclude='.conda*/' \
        --exclude='__pycache__/' --exclude='game_data/' --exclude='logs/' --exclude='build/' \
        --include='*/' --include='*.py' --include='*.sbatch' --include='*.json' --exclude='*' "$project/" "$code/"
    mkdir -p "$code/misty-src"
    rsync -a --exclude='__pycache__/' "$project/vendor/misty/src/" "$code/misty-src/"
    if [[ ! -e "$code/out" && ! -L "$code/out" ]]; then ln -s "$project/out" "$code/out"; fi
    touch "$code/.ready"
fi
export PYTHONPATH="$code:$code/misty-src"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1
cd "$code"
printf 'Allocation %s starting at %s\n' "$SLURM_JOB_ID" "$(date -Iseconds)" | tee -a "$output/run.log"
python -u -m experiments.misty_practical --output "$output" --workers 8 \
    --seconds 21300 2>&1 | tee -a "$output/run.log"
complete=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["complete"])' "$output/status.json")
if [[ "$complete" == True ]]; then
    printf 'Practical campaign complete; no successor needed\n' | tee -a "$output/run.log"
    exit 0
fi
submitted=0
for attempt in 1 2 3 4 5 6 7 8 9 10; do
    if next_job=$(sbatch --parsable --time=06:00:00 --chdir="$project" \
        --dependency="afterok:$SLURM_JOB_ID" --export=ALL "$code/jobs/misty_practical.sbatch"); then
        submitted=1; break
    fi
    printf 'Continuation attempt %s failed; retrying in 10s\n' "$attempt" | tee -a "$output/run.log"
    sleep 10
done
if [[ "$submitted" != 1 || -z "$next_job" ]]; then
    printf 'Continuation submission failed; completed games are saved\n' | tee -a "$output/run.log"
    exit 1
fi
printf 'Scheduled continuation %s\n' "$next_job" | tee -a "$output/run.log"
printf '%s %s\n' "$SLURM_JOB_ID" "$next_job" >> "$output/job-chain.txt"
