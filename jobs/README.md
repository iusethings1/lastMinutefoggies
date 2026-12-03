# Cluster jobs

All Slurm launchers live here. Submit them from the repository root so the
Python entrypoints, environments, inputs and log paths resolve correctly:

```bash
mkdir -p logs
sbatch jobs/boosted_cnn.sbatch
```

| Launcher | Workflow |
| --- | --- |
| `full_cnn.sbatch` | Full CNN supervised training |
| `residual_cnn.sbatch` | Medium residual supervised training |
| `boosted_cnn.sbatch` | Boosted observation-history supervised training |
| `boosted_outcome_cnn.sbatch` | Medium boosted policy with outcome supervision |
| `boosted_outcome_wide_cnn.sbatch` | Wide boosted policy with outcome supervision |
| `ppo.sbatch` | Single or paired PPO training |
| `wide_balanced.sbatch` | Fixed wide PPO continuation to update 5400 |
| `wide_adamw.sbatch` | Wide AdamW PPO comparison |
| `psro.sbatch` | Configurable PSRO training |
| `psro_thirteen.sbatch` | Prepared thirteen-policy PSRO campaign |
| `misty_selfplay.sbatch` | Source games, branches and indexing |
| `misty_reranker.sbatch` | Reranker collection, fitting and live evaluation |

`setup_misty_orcd.sh` prepares the Misty environment and native dependencies.
The [operating guides](../docs/README.md) document transfers, environments,
submission arguments, dependencies, monitoring, resuming and result downloads.

The scripts were moved without changing their Slurm resource requests, Python
commands, hyperparameters, seeds or output paths. They run from
`SLURM_SUBMIT_DIR`, independently of this directory's location.

`python jobs/package_misty_macos.py` builds the macOS engine handoff. It is a
local packaging tool, rather than a Slurm submission.
