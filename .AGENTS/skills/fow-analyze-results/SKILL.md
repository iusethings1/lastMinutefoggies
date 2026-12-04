---
name: fow-analyze-results
description: Analyze an existing Fog of War chess experiment using metrics, checkpoint metadata, charts, JSON reports, logs, and raw game data; produce key findings, supporting plots, and an update to the appropriate experiment-history Markdown. Does not launch new training or matches unless requested.
---

# Analyze an experiment

Answer what the evidence establishes, what remains unresolved, and what experiment or deployment decision follows. Persist the findings in the repository's canonical history, with traceable source artifacts.

## Establish scope and provenance

- Find the FoW repo from the current workspace; resolve the root from the current checkout. Read applicable AGENTS.md and inspect existing modifications before editing reports.
- Read the relevant history section and the actual artifacts. Supervised/imitation findings belong in `docs/EXPERIMENT_HISTORY.md`; PPO, critic-fitting, PSRO, and RL-policy evaluations belong in `docs/RL_EXPERIMENT_HISTORY.md`. Follow the routing in those files if it changes. Keep operating instructions in operational docs; cross-link mixed findings instead of maintaining duplicate narratives.
- Identify requested runs, initial checkpoints, architecture/input schema, objectives, optimizer and parameter groups, rates/schedules, data splits, training budget, evaluation opponents/protocol, and selection criteria from saved configurations and code. Distinguish a latest resumable checkpoint from embedded best weights and verify their update/epoch numbers.
- Reconcile metrics, logs, checkpoint counters, and artifacts to label each run completed, partial, failed, or pending. Report missing or corrupt artifacts explicitly. Current code/defaults and filenames cannot establish how a historical run was trained. Historical scores do not prove the weights are still available.

## Audit measurements before interpretation

- Treat primary saved data as evidence; use prior Markdown as context. Inspect raw JSON structure rather than guessing schema or trusting a chart title. For unfamiliar fields, inspect the code that computed them.
- Recompute key summaries from per-update, per-game, or per-decision data when available. Validate counts, ranges, terminal reasons, failure rates, and metric denominators. Check cumulative versus per-phase counts and latest versus selected-best metrics. Shared paired-training games count once, not once per learner; resumed logs and component reports may overlap.
- Separate training fit, fresh pre-update rollout measurements, after-update fit on the same batch, checkpoint-selection evaluations, and independently held-out evaluations. Repeated fixed-seed selection is not an untouched test set. Compare scores only under compatible opponent pools, action sampling, seeds, caps, and time controls.
- Verify reward definitions and effective loss coefficients in code. Game score is normally `(wins + 0.5*draws)/games`; terminal reward may use draw +0.1 and is a different metric. PPO updates are not optimizer minibatch steps; game plies are not learner decisions. Explain relevant units.
- For critics, report MAE/RMSE and explained variance against the stated target/discount. Pool squared errors by decision counts before taking square roots. Do not average RMSEs as if they were MSEs. Keep undefined EV for constant targets null. Compare critics on different policy trajectories as different prediction distributions, not a common fixed test set.
- For supervised runs, distinguish raw CE/top-k, legal-masked accuracy, outcome prediction, calibration, and gameplay strength. Inspect overfitting and learning/gradient/representation diagnostics when relevant to the question.

## Inspect and present evidence

- Open existing plots and inspect the numerical trends they depict. Use suitable subsets or streaming for large raw datasets. Drill into anomalous games/updates or failure traces when needed; do not substitute a few examples for aggregate evidence.
- Save reproducible analysis code when calculations or reporting warrant a script. Reuse/adapt relevant scripts under `analysis/`, checking their hardcoded run roots, windows, and snapshot selections. Put new derived JSON/tables/plots under the analyzed experiment or a clearly named analysis directory; preserve raw results and weights.
- Use standard plotting tools such as Matplotlib for exportable experiment figures. Include legible units, sample counts, selection markers, and consistent axes where useful. Inspect generated images before delivery. Prefer a few question-driven plots to a gallery of unexamined metrics.
- Describe uncertainty appropriate to the data. Per-game score intervals are descriptive and do not capture training-seed variation; honor seed/color pairing when estimating uncertainty. Do not turn a small point-estimate gap into a confident ranking or causal claim.

## Write the durable result

Update the existing matching section when it describes the same run; otherwise append using the current document's organization and next available anchor. Preserve other in-progress edits and historical evidence; correct superseded interpretations explicitly rather than silently erasing them.

Include the experiment question and actual status, verified identities/configuration, a compact key-metrics or before/after table, links to raw data and charts, measured takeaways, limitations, and practical next steps. For an RL result, the recipe/identity, independent benchmark, learning/critic diagnostics, and interpretation pattern in recent `docs/RL_EXPERIMENT_HISTORY.md` sections is a useful reference, not a mandatory template for every analysis. Use America/New_York for user-facing dates; retain UTC artifact timestamps as labeled evidence.

Finish in chat with the main findings, the canonical Markdown link, the most useful chart when available, and material uncertainties. Do not launch new training, evaluation games, checkpoint promotion, or server jobs as an unrequested part of analysis.

## Fresh-clone setup

Read `.AGENTS/skills/fow-onboarding/SKILL.md` for dependencies and missing artifact handling. Historical checkpoints, datasets, native binaries and results under ignored directories are not supplied by a clone. For native engine changes use `.AGENTS/skills/fow-misty-development/SKILL.md`; editable source lives in `vendor/misty/`. Resolve historical references against `docs/` and `docs/CODE_CLEANUP.md` rather than assuming retired drivers exist.
