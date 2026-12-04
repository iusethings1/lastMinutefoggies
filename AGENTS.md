# Contributor and agent entry point

Project skills are versioned under [`.AGENTS/skills/`](.AGENTS/README.md).
Start with `fow-onboarding`, then read the skill matching the requested work.
Paths in those skills are relative to the checkout root; no personal Codex
installation, server account, dataset or historical checkpoint is assumed.

- `vendor/misty/` is the editable Python/Rust engine, based on upstream `5ba2c31`.
- `bots/misty/` adapts it to this project's protocol and adds local corrections.
- `referee.py` defines course game rules, observations and wire execution.
- `training/`, `rl/`, `search/`, `experiments/`, `analysis/`, and `jobs/` hold
  the other project workflows. Operational guides and result histories are in `docs/`.

The Obscuro reproduction plan is design context, **not authorization to start
implementation**. Work on it only when the user assigns a task. Adding onboarding
does not start training, matches, server jobs, or plan milestones.

Preserve unrelated work, frozen campaign snapshots, datasets, checkpoints and raw
results. New experiment behavior needs a new output identity. Keep full hidden
boards out of live actors; use the existing referee rather than inventing rules.
Misty's GPL-3.0-or-later license remains in `vendor/misty/LICENSE`.
