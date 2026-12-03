#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
repo=$PWD
env_path="$repo/.conda-misty"
misty="$repo/out/external/misty-5ba2c31"
stockfish="$repo/out/external/stockfish14/src"

if ! command -v conda >/dev/null; then
    module load miniforge
fi
source "$(conda info --base)/etc/profile.d/conda.sh"

case "${1:-}" in
    deps)
        if [[ ! -x "$env_path/bin/python" ]]; then
            conda create --yes --override-channels -c conda-forge --prefix "$env_path" \
                python=3.12 pip rust cxx-compiler make
        fi
        conda activate "$env_path"
        python -m pip install 'python-chess==1.999' 'numpy>=1.26,<3' 'tqdm>=4.66,<5' 'maturin>=1.13,<2'
        python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.8.0'
        cargo fetch --locked --manifest-path "$misty/fow_rust/Cargo.toml"
        ;;
    build)
        conda activate "$env_path"
        printf '%s  %s\n' 3475407dc19973ea44467678634cce023d620e419770c111cc8937fe6689ec87 \
            "$stockfish/nn-3475407dc199.nnue" | sha256sum -c -
        wheels=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/fow-misty-wheels.XXXXXX")
        export CARGO_BUILD_JOBS="${SLURM_CPUS_PER_TASK:-4}"
        (
            cd "$misty/fow_rust"
            maturin build --locked --offline --release --compatibility linux \
                --interpreter "$env_path/bin/python" --out "$wheels"
        )
        python -m pip install --no-index --no-deps "$wheels"/*.whl
        make -C "$stockfish" -j"$CARGO_BUILD_JOBS" build ARCH=x86-64 COMPCXX="${CXX:-g++}"
        export PYTHONPATH="$misty/src"
        python -u -m experiments collect misty-selfplay --output "$repo/out/experiments/misty-orcd-v1" --check-only
        ;;
    *)
        printf 'Usage: %s {deps|build}\n' "$0" >&2
        exit 2
        ;;
esac
