---
name: fow-training
description: Set up or modify this repository's supervised, PPO or PSRO training workflows, including data splits, observation schemas, checkpoints and resume behavior.
---

# Use the maintained training workflow

Read `docs/TRAINING.md` for imitation, `rl/README.md` for PPO, or
`rl/psro/README.md` for population training. Inspect the selected entrypoint's
`--help`; do not launch a default campaign to discover its options.

```bash
python training/train.py --help
python rl/train.py --help
python -m rl.psro --help
python -m experiments list
```

Install the ML dependency tier from the onboarding skill. Training data under
`game_data/` and checkpoints under `out/` do not ship with a clone. Verify their
availability, provenance and expected schema before preparing a recipe. Use
existing `training/datasets.py`, shared models and observation/token builders;
hold out games/trajectories rather than mixing positions from one game across
splits. Reuse the exact saved split manifest for controlled comparisons.

Actors observe fog/history only. Explicitly privileged critics and offline
labels do not authorize full-board actor inputs. Match feature version,
history ordering, legal masks, castling context and promotion encoding across
training, rollout, evaluation and export. Existing recurrent checkpoints may
serve as frozen opponents, but current feedforward PPO rejects recurrent
learners; do not silently flatten sequence state.

Checkpoints distinguish latest resumable state from embedded selected-best
actors. Preserve optimizer, RNG, counters, normalization buffers, selector and
saved recipe on resume. Inspect whether the requested update count is a total
target. Never overwrite latest with selected-best merely to evaluate it.
Outputs need an isolated identity for changed data, source or recipe.

Use `rl/game.py` and the canonical referee for games. Preserve stored action
masks, behavior probabilities and inference mode when reconstructing PPO
ratios. Default PPO terminal rewards (+1/-1/+0.1 draw) differ from standard
game score `(W + .5*D)/N`; individual workflows may explicitly use other rewards.
Report each according to its actual configuration.

Run checks appropriate to the changed model/data/optimizer path and a bounded
temporary smoke when authorized by the development task. Setup does not start
production training. Use the server skill to prepare cluster work, the
head-to-head skill for frozen evaluation, and the analysis skill to record
findings. Canonical histories are `docs/EXPERIMENT_HISTORY.md` (supervised) and
`docs/RL_EXPERIMENT_HISTORY.md` (RL/search). Preserve test/holdout sets for the
stated confirmation step.
