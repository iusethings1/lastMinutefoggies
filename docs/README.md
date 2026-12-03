# Documentation

| Guide | Purpose |
| --- | --- |
| [Training code](TRAINING.md) | Datasets, diagnostics, optimization and checkpoint selection |
| [Cluster training](CLUSTER.md) | ORCD environments, supervised training and PPO operations |
| [Misty self-play](MISTY_SELFPLAY.md) | Native setup, sharded source games and continuation labels |
| [Misty reranker](MISTY_RERANKER.md) | Collection, fitting, evaluation and result downloads |
| [Wide AdamW](WIDE_ADAMW.md) | Isolated wide PPO optimizer comparison |
| [Thirteen-policy PSRO](PSRO_THIRTEEN_5000.md) | Prepared population, submission and recovery |

Slurm launchers and cluster setup scripts live in [`jobs/`](../jobs/README.md).
Experiment records live alongside these guides:

| Record | Contents |
| --- | --- |
| [Experiment history](EXPERIMENT_HISTORY.md) | Supervised experiments and accumulated findings |
| [RL experiment history](RL_EXPERIMENT_HISTORY.md) | PPO, population, search and challenger results |
| [Obscuro/Misty log](OBSCURO_MISTY_EXPERIMENT_LOG.md) | External-engine experiments and server campaign notes |
| [Cleanup recovery index](CODE_CLEANUP.md) | Source snapshots, retired code and recovery instructions |

The [experiment package guide](../experiments/README.md) identifies the current
Misty workflow within the larger historical recipe catalog.
Package README files stay beside the code they explain.
