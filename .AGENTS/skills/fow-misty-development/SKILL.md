---
name: fow-misty-development
description: Edit the vendored Misty Python or Rust engine, compile and verify its native extension, configure Stockfish, and run local protocol tests or games.
---

# Develop the editable Misty engine

Use `vendor/misty/`, not the ignored original `out/external/misty-5ba2c31`.
The upstream base revision is `5ba2c31e52868ba79e34e3eb2e042e14847ab4a9`;
local changes require source/binary hashes in addition to that revision.
Do only the assigned task. The Obscuro plan does not authorize implementation.

## Build in the Python environment that will run the bot

From the checkout root, activate a CPython 3.11+ virtual environment. Rust/Cargo
and the platform linker/toolchain must be installed. Then:

```bash
python -m pip install -e './vendor/misty[dev]'
python -m pip install 'maturin>=1.13,<2'
(cd vendor/misty/fow_rust && maturin develop --release --locked)
```

Keep `vendor/misty/fow_rust/Cargo.lock` versioned. Python edits take effect in a
new process; Rust edits require rerunning Maturin. For performance use release
builds. For servers/build handoff, `maturin build --release --locked` produces a
wheel that must be installed into the target Python environment. Do not copy a
macOS binary to Linux or mix Python ABIs.

Remove any old `out/external/misty-python` path from `PYTHONPATH`. The existing
binary there was built for a different Python than some local environments and
can fail with missing `_Py...` symbols. Point to source explicitly and verify:

```bash
export PYTHONPATH="$PWD/vendor/misty/src:$PWD"
export FOW_REQUIRE_RUST=1
python -c 'import sys, fow_chess, fow_rust; print(sys.executable); print(fow_chess.__file__); print(fow_rust.__file__)'
python -m fow_chess.rust_health
```

`fow_chess` must resolve inside this checkout's `vendor/misty/src/`. The native
module must resolve to the extension just built/installed, not an old artifact.
In `experiments/components/native_commands.py`, historical defaults still use a
personal interpreter and the `SITE` path from `misty_config.py`; use the direct
adapter command below or an explicit `command` roster for portable experiments.
Do not rely on that historical builder for a fresh-clone runtime.

## Provision the leaf evaluator

Set `FOW_STOCKFISH` to an absolute executable path. Any compatible executable is
useful for development smoke tests; it is not interchangeable evidence for a
version-pinned benchmark. Existing native campaigns use Stockfish 14 with
`nn-3475407dc199.nnue`, SHA-256
`3475407dc19973ea44467678634cce023d620e419770c111cc8937fe6689ec87`.
Neither binary nor network ships in Git. For a source build, an example is:

```bash
mkdir -p out/external
git clone --depth 1 --branch sf_14 https://github.com/official-stockfish/Stockfish.git out/external/stockfish14
make -C out/external/stockfish14/src help
```

Select an `ARCH` and compiler supported by that Makefile and the target CPU,
then run its `build` target, supplying its required NNUE network if automatic
retrieval is unavailable. Do not assume an x86 build command works on ARM.
For an existing build:

```bash
export FOW_STOCKFISH="$PWD/out/external/stockfish14/src/stockfish"
printf 'uci\nquit\n' | "$FOW_STOCKFISH"
```

Verify the UCI version and network identity for pinned experiments. The current
leaf uses UCI depth-limited search (`FOW_SF_LEAF_DEPTH`, default 1). Paper C.5
explicitly uses parent-position depth-1 MultiPV to evaluate all children in one
call, so UCI/depth 1 alone is not a discrepancy. Verify MultiPV batching,
utility normalization, FoW/legal-move handling and initialization. Some upstream
golden tests expect Stockfish 18 instead; read those tests before interpreting
a version-sensitive failure.

## Test at the affected boundary

```bash
python -m pytest vendor/misty/tests/test_kluss_connectivity.py vendor/misty/tests/test_purification.py
python -m unittest bots.misty.test_king_safe_prune -v
cargo test --locked --manifest-path vendor/misty/fow_rust/Cargo.toml
```

Choose focused tests for the change, then required Rust/Python parity checks.
Run the full upstream suite (`python -m pytest vendor/misty/tests`) when needed,
with its evaluator requirements. The checkout's Rust/Python tests are useful
baselines; passing them does not establish paper fidelity.

## Run a bounded local game

The course wire adapter works without learned checkpoints. This example uses a
small search budget and a ply cap solely to exercise integration:

```bash
python referee.py --trusted-local \
  --white 'python -u bots/misty/arena.py --profile v1.6 --budget 0.05 --belief-cap 10000 --seed 1' \
  --black 'python -u uniform_random.py --seed 2' \
  --base-time 30 --increment 1 --max-plies 12 \
  --output out/smoke/misty-vs-random.json
```

Use the activated environment on `PATH`; both subprocesses inherit `PYTHONPATH`
and `FOW_STOCKFISH`. Small belief caps discard possible worlds and may exhaust
beliefs: this is not exact mode. The adapter currently requires an integer cap;
paper-faithful exact-mode plumbing is future assigned work, not a setup fix.
Default adapter guards include `king-safe-prune-v1`; `--guard-policy upstream`
selects the historical guard. A no-veto reproduction profile is not implemented
by choosing either guard. Do not enable learned fallback without its weights.

For actual strength comparisons, use the head-to-head skill, paired colors and
declared clocks. `python -m experiments evaluate compare --help` supports
explicit command rosters; install Torch for that runner. Keep new run outputs
separate from frozen campaigns. Existing source snapshots are intentionally
not updated by editing the vendored tree.

## Code map

- `engine_profile.py`, `engine_v2.py`: resolved settings, move search and guards.
- `cfr/`: GT-CFR, tabular solver, KLUSS, gadgets, blueprints, purification.
- `p_enum/enumerator.py`: belief transitions, caps and root sampling.
- `fow_rust/src/lib.rs`: native belief and search implementation.
- `bots/misty/arena.py`: observations, game clock and wire protocol bridge.
- `jobs/setup_misty_orcd.sh`: server environment and native wheel build.

Retain upstream licensing. Audit the actual selected profile and environment:
names like `faithful` or `kluss` do not certify mathematical correctness.
