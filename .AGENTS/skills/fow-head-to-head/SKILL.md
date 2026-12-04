---
name: fow-head-to-head
description: Run a frozen head-to-head comparison or round robin of two or more Fog of War chess models, with verified checkpoint identities, balanced matches, scores, diagnostic metrics, a comparison chart, and findings in the appropriate Markdown history.
---

# Evaluate frozen policies

Run the requested models against each other without learning, then produce an auditable comparison like the recent top-policy round robin in `docs/RL_EXPERIMENT_HISTORY.md`. This workflow authorizes evaluation games, not training, checkpoint promotion, or replacement of resumable states.

## Resolve entrants and protocol

- Find the FoW workspace and applicable AGENTS.md. Resolve the root from the current checkout. Inspect current modifications and relevant evaluation/history sections.
- Resolve every requested entrant to actual weights: source path, architecture/input configuration, pretraining objective, selected best versus latest, selected update/epoch, and any critic-only fitting. Use the repository checkpoint loader. A checkpoint's embedded best must be explicitly extracted/selected; its top-level state usually represents latest.
- Verify availability and identity before scheduling games. Snapshot the chosen weights into a new evaluation directory, record full-file and actor hashes where supported, and verify source files remain unchanged afterward. Same actor/different critic is one playing policy; it can still be a distinct critic comparison if explicitly labeled. Do not silently replace a missing snapshot with a nearby update, or count a duplicated replacement twice in standings.
- For two models use a direct match; for three or more use a round robin unless the user requests another design. Reuse the current referee/agent/evaluation infrastructure. Use `python -m experiments evaluate compare --help` and `experiments/README.md` for the maintained roster runner. Old `work/` drivers may only exist in ignored historical archives. `rl/evaluation.py`, `rl/game.py`, and `rl/policy.py` contain the shared game/critic contract. Executable deliverables can use `evaluate.py` when its current interface fits.
- Respect the requested budget. For a substantive comparison without specified settings, a starting default is 100 games per pair over five fresh evaluation seeds, with balanced colors within each seed. A smoke request warrants fewer games and limited conclusions. State the resulting total `n*(n-1)/2*games_per_pair` before running a large roster; do not silently expand the budget or repeatedly rerun until the desired winner appears.
- Recover temperature, legal/safety-mask behavior, time control, ply cap, reward convention, and discount from the intended benchmark. Recent RL comparisons used temperature0.9, cap256, and180+2; these are historical conventions, not universal rules. Make all entrants use the declared protocol and preserve their inference behavior. Keep evaluation seeds separate from training/checkpoint-selector seeds where possible.

## Execute with integrity

- Load frozen actors in eval mode with gradients disabled. Recurrent/history agents reset per game and process observations exactly once. No participant receives hidden boards; full replay boards are analysis-only unless the critic's explicitly defined evaluation uses privileged inputs.
- Use bounded CPU workers and per-worker thread limits appropriate to available resources. Reuse in-process agents for speed where supported; use the executable deliverable when testing submission behavior. Do not create another game engine to speed up the matches.
- Persist a manifest and progress incrementally. Resume only pairs whose roster identities and protocol match the saved manifest; do not combine incompatible partial runs. Retain per-game identities, seed, color, result, length, terminal reason, and failures, plus enough critic statistics to verify reported diagnostics. Full replays are useful when requested or needed to diagnose anomalies.
- Stop and investigate crashes, illegal moves, or malformed results rather than quietly counting them as evidence of strategic strength. Report any failures separately from normal game outcomes. Retry an infrastructure failure only after identifying a remedy; do not discard unfavorable completed games.

## Calculate and audit

- Report W/L/D, game count, score `(W+0.5D)/N`, win/draw rates, per-color and per-seed scores, mean plies, termination reasons, failure counts, and wall time. If reporting RL reward, compute it separately using the actual reward rule.
- For a round robin, include equally weighted opponent scores and a pairwise matrix where each cell is the row actor's score. Check complementary pair scores, W/L/D sums, color/seed balance, unique pairs, and expected game counts. Standings appearances sum to twice unique games; do not double-count the tournament total.
- Include descriptive score uncertainty when the sample supports it, honoring pairing/seed structure or labeling a per-game approximation. Flag unresolved close comparisons and roster dependence. Do not infer universal Elo or a transitive strength order from one small tournament.
- If critic recordings are available, report pooled Monte Carlo RMSE/MAE/EV against the declared own-decision discounted terminal returns. These are policy-dependent trajectory distributions, not a shared fixed critic test. Unsupervised historical value heads and later critic-only modifications need explicit labels.

## Report and record

- Generate a readable score-with-uncertainty chart for a pair or a labeled pairwise score heatmap for a roster, using standard plotting tools. Save and inspect the figure. Keep a machine-readable results JSON and a reproducible reporting script when the analysis is nontrivial.
- Follow the depth of the recent RL round-robin report: protocol and source identities; standings; pairwise/matched-family comparisons; chart; key measured takeaways; limitations; artifacts/reproduction. Include an identity table when labels need explanation: architecture and inputs, parameter count, pretraining loss, selected epoch/update, actual optimizer steps if relevant, and optimizer settings verified from artifacts. Do not invent metadata for unavailable histories.
- Record RL/mixed-RL results in `docs/RL_EXPERIMENT_HISTORY.md` and purely supervised comparisons in `docs/EXPERIMENT_HISTORY.md`, following current routing. Extend the matching section for the same run or add the next available stage. Link raw results, manifest/snapshots, figure, and the reproduction command. Keep operational documentation and results histories distinct.
- Finish with the scores and strongest takeaways, embed the useful chart when possible, and link the durable Markdown and raw artifacts. State that no policy was promoted or trained. Distinguish measured direct wins from aggregate rank and unresolved comparisons.

## Fresh-clone setup

Read `.AGENTS/skills/fow-onboarding/SKILL.md` for dependencies and missing artifact handling. Historical checkpoints, datasets, native binaries and results under ignored directories are not supplied by a clone. For native engine changes use `.AGENTS/skills/fow-misty-development/SKILL.md`; editable source lives in `vendor/misty/`. Resolve historical references against `docs/` and `docs/CODE_CLEANUP.md` rather than assuming retired drivers exist.
