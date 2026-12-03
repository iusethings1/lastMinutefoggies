"""Build a source-and-native-binary handoff for Apple Silicon macOS."""

from pathlib import Path
import platform
import shutil
import stat
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.common import digest
from experiments.components.misty_config import (
    ACTOR,
    ACTOR_HASH,
    MISTY,
    MISTY_COMMIT,
    SITE,
    STOCKFISH,
)

OUTPUT = ROOT / "out/submissions/misty-best320-macos-arm64-20261112.zip"
SOURCE_FILES = (
    "referee.py",
    "bots/__init__.py",
    "bots/misty/__init__.py",
    "bots/misty/arena.py",
    "bots/misty/fallback.py",
    "bots/misty/king_safe_prune.py",
    "rl/policy.py",
    "training/datasets.py",
    "starters/shared/boosted_features.py",
    "starters/shared/model.py",
    "starters/shared/moves.py",
    "starters/shared/observation_history.py",
    "starters/shared/policy_bot.py",
)
REQUIREMENTS = """torch==2.10.0
numpy==2.4.3
chess==1.11.2
tqdm==4.67.3
filelock==4.2.10
fsspec==2026.9.0
jinja2==3.1.6
markupsafe==3.0.4
mpmath==1.3.0
networkx==3.7
setuptools==84.2.1
sympy==1.14.0
typing-extensions==4.16.0
"""
SETUP = """#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python_bin="${PYTHON_BIN:-python3.13}"
"$python_bin" -c 'import platform, sys; assert (sys.platform, platform.machine(), sys.version_info[:2]) == ("darwin", "arm64", (3, 13)), "Use native Apple Silicon Python 3.13"'
"$python_bin" -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
PYTHONPATH="$PWD/native:$PWD/vendor/misty/src" FOW_STOCKFISH="$PWD/native/stockfish" \
  .venv/bin/python -c 'import fow_rust, torch; assert hasattr(fow_rust, "visible_squares_bb"); print("Misty native tracker and PyTorch ready")'
native/stockfish compiler
"""
RUN = """#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/native:$PWD/vendor/misty/src"
export RAYON_NUM_THREADS=2
export FOW_STOCKFISH="$PWD/native/stockfish"
exec .venv/bin/python bots/misty/arena.py --budget .5 --belief-cap 500000 --seed "${MISTY_SEED:-2410911}" --fallback-checkpoint policy.pt "$@"
"""
REBUILD = """#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
make -C vendor/stockfish/src -j4 build ARCH=apple-silicon COMP=clang
export PYO3_PYTHON="$PWD/.venv/bin/python"
export RUSTFLAGS="-C link-arg=-undefined -C link-arg=dynamic_lookup"
export CARGO_TARGET_DIR="$PWD/.native-build"
cargo build --release --locked --features pyo3/extension-module --manifest-path vendor/misty/fow_rust/Cargo.toml
cp .native-build/release/libfow_rust.dylib native/fow_rust.so
cp vendor/stockfish/src/stockfish native/stockfish
"""
REFERENCE = """#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/starter-path"
export PYTHONDONTWRITEBYTECODE=1
exec .venv/bin/python -c 'import sys; from pathlib import Path; sys.path.insert(0, str(Path("starters/shared").resolve())); from policy_bot import main; main(Path("policy.pt"))'
"""
DEMO = """#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
.venv/bin/python referee.py --trusted-local --white 'bash run.sh' --black 'bash run-best320.sh' \
  --white-name Misty --black-name best320 --base-time 180 --increment 2 --max-plies 1000 \
  --output "${1:-misty-vs-best320.json}"
"""
README = f"""# Misty and best320 for Apple Silicon

This package runs the Misty v1.6 search engine with our local king-safe-prune-v1
guard correction, Stockfish 14 leaves and a frozen best320 fallback. It contains
native Apple Silicon binaries and their source.
Use macOS with Apple Silicon and native Python 3.13. The first setup downloads
Python packages. Gameplay runs locally without network access.

```bash
bash setup.sh
bash demo.sh
```

If Python 3.13 is installed under a different name, run
`PYTHON_BIN=/path/to/python3.13 bash setup.sh`. The demo starts one full-clock game
as White against best320 and writes a replay JSON file. To switch colors, swap
the two bot commands and display names in `demo.sh`. Use `bash run.sh` for the
course's standard input/output protocol. Set `MISTY_SEED` to reproduce a seed, or
pass `--telemetry /path/to/decisions.jsonl` to record search activity.

The adapter derives its input from the player's own views and chosen moves.
If Misty's compatible-state set becomes empty, best320 continues from the
same observation history. The search is configured for 0.5 seconds and caps
the belief at 500,000 positions. The full turn can take longer than the search
setting and is charged to the referee's 180+2 clock.

The local guard prevents material filtering from increasing immediate king-loss
risk on its checked belief worlds. Its source is `bots/misty/king_safe_prune.py`.
Use `--guard-policy upstream` only to reproduce the original Misty guard behavior.

`bash rebuild-native.sh` rebuilds the binaries with Cargo and Xcode command line
tools. It uses the bundled Cargo lockfile and Stockfish evaluation network.
Intel Macs and the Linux course submission environment require different native builds.

Misty is revision `{MISTY_COMMIT}`, licensed GPL-3.0-or-later. Stockfish 14 is
licensed GPLv3. Their license files and corresponding source are in `vendor/`.
The Stockfish Makefile omits an obsolete Apple Clang option. The frozen best320
checkpoint SHA-256 is `{ACTOR_HASH}`.

- [Misty source](https://github.com/brianhliou/misty/tree/{MISTY_COMMIT})
- [Stockfish 14 source](https://github.com/official-stockfish/Stockfish/tree/sf_14)
"""


def copy(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def build():
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("Build the handoff on native Apple Silicon macOS")
    assert digest(ACTOR) == ACTOR_HASH
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="misty-macos-") as stage:
        package = Path(stage) / "misty-macos-arm64"
        package.mkdir()
        for name, content in {
            "README.md": README,
            "requirements.txt": REQUIREMENTS,
            "setup.sh": SETUP,
            "run.sh": RUN,
            "run-best320.sh": REFERENCE,
            "demo.sh": DEMO,
            "rebuild-native.sh": REBUILD,
        }.items():
            path = package / name
            path.write_text(content)
            if path.suffix == ".sh":
                path.chmod(path.stat().st_mode | stat.S_IXUSR)
        for name in SOURCE_FILES:
            copy(ROOT / name, package / name)
        copy(ACTOR, package / "policy.pt")
        copy(STOCKFISH, package / "native/stockfish")
        copy(SITE / "fow_rust.so", package / "native/fow_rust.so")
        for source in (MISTY / "src").rglob("*"):
            if source.suffix in (".py", ".json") and source.is_file():
                copy(source, package / "vendor/misty" / source.relative_to(MISTY))
        for source in (MISTY / "fow_rust/src").rglob("*.rs"):
            copy(source, package / "vendor/misty" / source.relative_to(MISTY))
        for name in (
            "LICENSE",
            "README.md",
            "fow_rust/Cargo.toml",
            "fow_rust/Cargo.lock",
        ):
            copy(MISTY / name, package / "vendor/misty" / name)
        for source in STOCKFISH.parent.rglob("*"):
            if source.is_file() and (
                source.suffix in (".cpp", ".h", ".nnue") or source.name == "Makefile"
            ):
                copy(
                    source,
                    package
                    / "vendor/stockfish/src"
                    / source.relative_to(STOCKFISH.parent),
                )
        for name in ("Copying.txt", "AUTHORS", "README.md"):
            copy(STOCKFISH.parent.parent / name, package / "vendor/stockfish" / name)
        temporary = OUTPUT.with_suffix(".tmp")
        with zipfile.ZipFile(
            temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
        ) as archive:
            for path in sorted(package.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(stage))
        temporary.replace(OUTPUT)
    print(OUTPUT, OUTPUT.stat().st_size, digest(OUTPUT))


if __name__ == "__main__":
    build()
