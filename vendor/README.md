# Editable Misty source

`misty/` is the full locally available source snapshot of
[brianhliou/misty](https://github.com/brianhliou/misty), based on upstream commit
`5ba2c31e52868ba79e34e3eb2e042e14847ab4a9`. It includes Python, Rust, tests,
documentation, scripts, manifests, fixtures, and the existing Cargo lock.
Compiled artifacts and caches are excluded. Misty's GPL-3.0-or-later license
is preserved at `misty/LICENSE`.

Edit the engine directly here. The active native command builder and Misty
job scripts use this copy. `experiments/components/misty_config.py` records
the upstream base revision; that revision alone does not identify local edits.
Current campaign manifests hash the imported Python source and native binary.
Historical audit scripts and old runbooks may still refer to the untouched
`out/external/misty-5ba2c31` snapshot. Existing campaign source snapshots stay
frozen; use a new output directory when changing engine behavior.

From the project root, select the Python source for development:

```bash
export PYTHONPATH="$PWD/vendor/misty/src:$PWD/out/external/misty-python${PYTHONPATH:+:$PYTHONPATH}"
export FOW_STOCKFISH="$PWD/out/external/stockfish14/src/stockfish"
```

The second path supplies the existing compiled Rust extension. Python edits
take effect on the next process start. Rust edits require a rebuild in the
Python environment used to run the bot:

```bash
python -m pip install -e './vendor/misty[dev]'
(cd vendor/misty/fow_rust && maturin develop --release --locked)
export FOW_REQUIRE_RUST=1
python -m pytest vendor/misty/tests
cargo test --locked --manifest-path vendor/misty/fow_rust/Cargo.toml
```

After rebuilding, remove the `out/external/misty-python` path above so its old
extension cannot shadow the newly installed one. Native command construction
uses the `SITE` constant in `misty_config.py`; update it to the new extension's
directory when running that entry point against a locally rebuilt binary.
On ORCD, `jobs/setup_misty_orcd.sh build` builds and installs from this source.

The Obscuro plan is `experiments/OBSCURO_REPRODUCTION_PLAN.md`. Its upstream
paths (`src/fow_chess`, `fow_rust`, `tests`) now live under `vendor/misty/`.
The course protocol adapter remains in `bots/misty/` and the referee remains
at the project root; rule and observation parity must cover both layers.
