#!/usr/bin/env bash
#SBATCH --job-name=misty-tuning
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/misty-tuning-%j.out
#SBATCH --error=logs/misty-tuning-%j.err

set -euo pipefail
project="${FOW_MISTY_TUNING_ROOT:-${SLURM_SUBMIT_DIR:?Submit from the FoW repository root}}"
output="${FOW_MISTY_TUNING_OUTPUT:-$project/out/experiments/misty-tuning-20261127}"
export FOW_MISTY_TUNING_ROOT="$project" FOW_MISTY_TUNING_OUTPUT="$output"
mkdir -p "$output"
exec 9>"$output/.allocation.lock"
flock -n 9 || { printf 'Another allocation owns this campaign\n' >&2; exit 1; }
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
    rsync -a --exclude='__pycache__/' "$project/out/external/misty-5ba2c31/src/" "$code/misty-src/"
    if [[ ! -e "$code/out" && ! -L "$code/out" ]]; then ln -s "$project/out" "$code/out"; fi
    touch "$code/.ready"
fi
export PYTHONPATH="$code:$code/misty-src"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1
version=$(python -c 'import hashlib,sys; h=hashlib.sha256(); [h.update(open(p,"rb").read()) for p in sys.argv[1:]]; print(h.hexdigest()[:16])' \
    "$project/experiments/misty_tuning_runner.py" "$project/jobs/misty_tuning.sbatch")
runner_dir="$output/runners/$version"
if [[ ! -f "$runner_dir/.ready" ]]; then
    mkdir -p "$runner_dir"
    cp "$project/experiments/misty_tuning_runner.py" "$runner_dir/runner.py"
    cp "$project/jobs/misty_tuning.sbatch" "$runner_dir/job.sbatch"
    touch "$runner_dir/.ready"
fi
cd "$code"
printf 'Allocation %s starting at %s\n' "$SLURM_JOB_ID" "$(date -Iseconds)" | tee -a "$output/run.log"
# Eight simple game loops work until 5h55, then stop unfinished games without
# scoring them. Five minutes remain for cleanup and successor submission.
python -u "$runner_dir/runner.py" --output "$output" --workers 8 \
    --seconds 21300 --drain-seconds 0 2>&1 | tee -a "$output/run.log"
complete=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["complete"])' "$output/status.json")
if [[ "$complete" == True ]]; then
    printf 'Campaign complete\n' | tee -a "$output/run.log"
    exit 0
fi
next_job=''
submitted=0
for attempt in 1 2 3 4 5 6 7 8 9 10; do
    if next_job=$(sbatch --parsable --time=06:00:00 --chdir="$project" --dependency="afterok:$SLURM_JOB_ID" \
        --export=ALL "$runner_dir/job.sbatch"); then submitted=1; break; fi
    printf 'Continuation submission attempt %s failed; retrying in 10s\n' "$attempt" | tee -a "$output/run.log"
    sleep 10
done
if [[ "$submitted" != 1 || -z "$next_job" ]]; then
    printf 'Continuation submission failed after retries; resume with frozen script\n' | tee -a "$output/run.log"
    exit 1
fi
printf 'Scheduled continuation %s\n' "$next_job" | tee -a "$output/run.log"
printf '%s %s\n' "$SLURM_JOB_ID" "$next_job" >> "$output/job-chain.txt"
