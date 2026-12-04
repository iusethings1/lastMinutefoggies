---
name: fow-onboarding
description: Set up a fresh FoW checkout, identify dependencies and missing assets, and route contributors to the current code, tests and operational guides.
---

# Start from a fresh checkout

Work from the repository root (`git rev-parse --show-toplevel`). Read root
`AGENTS.md` and inspect `git status --short` before editing. Do not begin the
Obscuro plan merely because it exists.

## Install only the tier needed

Use CPython 3.11+ and a virtual environment. These commands describe setup;
execute dependency installation only as part of requested setup work.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m experiments list
python referee.py --help
```

This tier supports the referee and `uniform_random.py` without weights or
Stockfish. `requirements.txt` is deliberately minimal, not the full ML stack.

For ML, training, analysis and the mixed experiment runner:

```bash
python -m pip install torch numpy matplotlib
```

Select a Torch build appropriate to the machine and the experiment. For native
Misty, install Rust/Cargo and a C/C++ toolchain, then follow
[fow-misty-development](../fow-misty-development/SKILL.md). That skill covers
Maturin, pytest, Stockfish and avoiding old native binaries. Rust/Python versions
and platform architecture must match the actual runtime.

## Locate the work

| Area | Maintained entry points |
| --- | --- |
| Rules and executable matches | `referee.py`, `uniform_random.py`, `evaluate.py` |
| Misty engine | `vendor/misty/src/fow_chess/`, `vendor/misty/fow_rust/src/lib.rs` |
| Course adapter and guard correction | `bots/misty/arena.py`, `bots/misty/king_safe_prune.py` |
| Shared neural observation/model code | `starters/shared/README.md` |
| Training and data | `training/train.py`, `docs/TRAINING.md` |
| PPO and population training | `rl/README.md`, `rl/psro/README.md` |
| Python belief/search baseline | `search/README.md`, `experiments/components/search_agent.py` |
| Current experiment registry | `python -m experiments list`, `experiments/README.md` |
| Cluster and result navigation | `jobs/README.md`, `docs/README.md` |

`out/`, `game_data/`, model `.pt` files and build artifacts are ignored. A path
in a runbook does not mean the artifact ships with Git. Resolve requested
checkpoint hashes, dataset manifests and opponent weights before reproducing
historical work. Do not substitute another model under an old label. Some old
drivers are archived outside Git; consult `docs/CODE_CLEANUP.md`.

## First checks

Use the rules skill for a short random-vs-random protocol smoke. For Misty,
verify import locations, `FOW_REQUIRE_RUST=1`, and targeted tests using its
development skill. For ML, inspect `python training/train.py --help`,
`python rl/train.py --help`, and `python -m rl.psro --help` before selecting a
recipe. Help and command listing do not start training. Keep setup verification
separate from playing-strength claims.
