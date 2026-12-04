---
name: fow-server-experiment
description: Prepare a Fog of War chess experiment for the MIT ORCD server, including code changes, targeted verification, an sbatch script, and exact transfer, launch, monitoring, and result-download commands. Use for preparing experiments; submission is separate unless requested.
---

# Prepare a server experiment

Deliver a concrete experiment ready for the user to submit. Implement the required code and diagnostics, save the sbatch file, and finish with copyable commands. A setup request does not itself ask to launch training locally or submit a server job. Continue through authorized implementation and reversible verification without adding a separate approval ceremony.

## Find the current contract

- Locate the FoW repo from the working directory, using `git rev-parse --show-toplevel` when appropriate. Read applicable AGENTS.md and inspect the working tree; preserve existing changes.
- Read relevant parts of `docs/CLUSTER.md`, `rl/README.md`, and nearby experiment entrypoints/sbatch files. For findings, consult `docs/EXPERIMENT_HISTORY.md` for supervised work and `docs/RL_EXPERIMENT_HISTORY.md` for RL. Those records are context, not evidence that a named checkpoint still exists.
- Establish the experiment question, exact initial actor/critic, control, changed settings, opponent pool, budget, checkpoint selector, and success metrics. Infer routine choices from current conventions; ask only about consequential gaps. Avoid silently bundling unrelated algorithm changes into an ablation.
- Verify source files, checkpoint configuration, latest versus embedded best, selected update, input schema, and resume semantics. Never substitute a missing historical checkpoint with current weights under the old label.

## Implement and verify

- Extend existing training/model/data/game interfaces. Use the canonical referee and existing agent protocol; preserve fog-only actor information, history/reset behavior, and legal masks. The critic may consume privileged information only if the selected algorithm explicitly supports it.
- Give a new experiment an isolated output directory and configuration identity. For a continuation, resume the exact intended checkpoint with the saved optimizer, RNG, counters, and schedule as supported. Inspect whether an update/epoch argument is a total target or additional work. Never promote best weights over resumable latest state as an incidental setup step.
- Record resolved configuration, source identities, seeds, split/manifest, artifact locations, and actual optimizer steps. Add metrics needed to answer the question, rather than only increasing the training budget. Reuse cache and reporting infrastructure where compatible.
- Run proportional targeted checks and a bounded CPU smoke test using temporary outputs when useful. Verify the architecture loads, masks/protocol work, metrics serialize, and resume/selection behavior relevant to the change. Do not start a production run or a multi-experiment pilot to validate setup.
- Run `bash -n` on the new sbatch script and validate its Python arguments against the actual entrypoint. Check that all required source files and initial checkpoints will be present remotely.

## Prepare the ORCD job

- Resolve the contributor's own remote account and checkout before giving transfer commands. Existing runbooks use Jesus's ORCD account as historical context, not a shared login. Reuse verified Miniforge/Slurm conventions; `.venv-cnn` is the historical ML environment and `.conda-misty` is used by `jobs/setup_misty_orcd.sh` for native Misty. Neither environment ships with the repository.
- Request resources appropriate to the implementation. Existing PPO collection can be CPU-bound; requesting more GPUs does not add distributed support. Use one process unless the code supports more.
- Read live Slurm partition limits when remote access is available and authorized. Otherwise consult official ORCD docs and disclose uncertainty. Their docs have shown conflicting 6-hour and 12-hour GPU limits; never claim one is universal. Include `sinfo -p mit_normal_gpu -h -o "%P %l"` when a live check is needed.
- Activate the environment inside the job, use `set -euo pipefail`, launch from the repository root, bound CPU threads to allocated cores, use unbuffered logs, and check CUDA for GPU-required jobs. Create the Slurm output directory before submission; creating it only inside the script is too late.
- If wall-time exit/resume is supported, stop at a clean checkpoint with a margin before the allocation ends. Do not claim resume support without verifying saved state and code. Avoid a preemptable queue for a job that cannot recover unless the user chooses that tradeoff.

## Document and hand off

- Put operating instructions next to the workflow, for example `docs/CLUSTER.md` or an experiment-specific RL document. Record experiment status in the appropriate findings history only as prepared, submitted, partial, or completed according to evidence. Setup is not a measured result. Use the next available section identifier, not a fixed historical stage number.
- End with exact commands separated by location: local code transfer, cluster preflight/submission, monitoring, and local result retrieval. Sync every required edited/new dependency, including a `work/` launcher if used. Exclude environments, datasets already present, caches, logs, and existing results as appropriate; do not use destructive sync deletion. Explicitly transfer any required checkpoint the code-only sync excludes.
- Show `mkdir -p logs`, `sbatch --parsable`, both output/error log paths, `squeue --me`, and a completion/status check such as `sacct`. Make the download destination distinct from existing evidence. Mention unresolved resource assumptions and tests actually run.
- If submission was explicitly requested and access permits it, submit once, record the returned job ID and actual status, and report monitoring commands. Investigate a failure before retrying; do not repeatedly submit duplicates.

## Fresh-clone setup

Read `.AGENTS/skills/fow-onboarding/SKILL.md` for dependencies and missing artifact handling. Historical checkpoints, datasets, native binaries and results under ignored directories are not supplied by a clone. For native engine changes use `.AGENTS/skills/fow-misty-development/SKILL.md`; editable source lives in `vendor/misty/`. Resolve historical references against `docs/` and `docs/CODE_CLEANUP.md` rather than assuming retired drivers exist.
