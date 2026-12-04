# Project skills

These skills ship with the repository. Read a skill's `SKILL.md` directly or
ask your agent to use its path. The root `AGENTS.md` routes agents here;
`.AGENTS` is the requested directory, not an assumption that every agent
automatically discovers uppercase hidden skill directories. If your tool
requires skills in another location, copy the selected skill folders into its
documented skill directory. These folders have no personal-path dependencies.

| Skill | Use it for |
| --- | --- |
| [fow-onboarding](skills/fow-onboarding/SKILL.md) | Fresh clone, dependency tiers, repository map, first checks, missing assets |
| [fow-misty-development](skills/fow-misty-development/SKILL.md) | Edit Python/Rust, rebuild and load native extension, Stockfish, tests, local Misty games |
| [fow-rules-protocol](skills/fow-rules-protocol/SKILL.md) | Rules, fog observations, wire bots, referee and adapter debugging |
| [fow-training](skills/fow-training/SKILL.md) | Supervised training, PPO, PSRO, data and checkpoint conventions |
| [fow-head-to-head](skills/fow-head-to-head/SKILL.md) | Frozen evaluations, balanced colors, manifests and uncertainty |
| [fow-analyze-results](skills/fow-analyze-results/SKILL.md) | Existing results, provenance, charts and canonical findings |
| [fow-server-experiment](skills/fow-server-experiment/SKILL.md) | Prepare cluster experiments, sync/build, Slurm and retrieval |

The last three are portable adaptations of the project's existing personal
skills, with historical examples removed and current paths restored. The other
four cover contributor setup and development.

## Can contributors take Obscuro tasks?

Yes. `vendor/misty/` contains the locally available upstream Python/Rust source,
tests and manifests. Contributors can develop isolated solver/oracle tests,
belief checks, interface fixtures and engine changes. The plan's A/B interfaces
are proposals: agree on the shared tree/subgame contract before independent
coupled changes. Existing components still need semantic audits; a module named
KLUSS or Resolve is not proof of paper parity.

A clone does **not** contain `out/`, `game_data/`, trained weights, compiled
extensions or the Stockfish binary/network. Build the native extension and
provision Stockfish for games; obtain explicitly identified artifacts for
historical runs. Paper-specific evaluator modifications and comparative playing
strength remain unresolved reproduction questions. Onboarding does not begin
any task from `experiments/OBSCURO_REPRODUCTION_PLAN.md`.
