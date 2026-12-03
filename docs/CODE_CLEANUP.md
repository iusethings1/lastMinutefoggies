# Code cleanup recovery index

The November 2026 cleanup removed the temporary `work/` directory. Runtime
adapters now live in [`bots/`](../bots/README.md), experiment commands and shared
helpers in [`experiments/`](../experiments/README.md), and saved-result analysis
in [`analysis/`](../analysis/README.md). Results, checkpoints, game data and logs
were retained. No training or matches were launched for this cleanup.

## Remaining utility commands

| Previous file | Current command or module |
| --- | --- |
| `build_king_risk_data.py` | `python -m experiments collect king-risk-data` |
| `generate_action_value_pilot.py` | `python -m experiments collect action-value-pilot` |
| `checkpoint_round_robin.py` | `python -m experiments evaluate checkpoint-round-robin ROSTER OUTPUT` |
| `calibrate_misty_action_temperature.py` | `python -m experiments evaluate misty-action-temperature` |
| `verify_misty_contract.py` | `python -m experiments audit misty-contract` |
| `package_misty_macos.py` | `python -m experiments package misty-macos` |
| `catalog_policy_evaluations.py` | `python -m analysis catalog` |
| `validate_king_risk_pilot.py` shared class | `experiments.risk.RiskEnsemble` and `VALIDATION` |
| `repeat_leaf_rank_labels.py` output location | `experiments.artifacts.LEAF_RANK_REPEATS` |
| `probe_misty_king_band.py` output location | `experiments.artifacts.MISTY_KING_BAND` |

The five frozen tournament rosters are in `experiments/rosters/` with their
original JSON contents. Live bot entrypoints are documented in `bots/README.md`.

## Retired drivers and retained evidence

These completed one-off drivers are archived as original source, outside the
active code tree. Their reusable dependencies were extracted before retirement.
They are not part of the current rerun interface; restore their matching source
snapshot into a separate checkout if another historical reproduction is needed.
Some drivers assert specific old canonical checkpoint updates, so current
checkpoints cannot be substituted for their original inputs.

| Archived driver | Retained evidence under `out/` |
| --- | --- |
| `compare_king_risk_caps.py` | `experiments/king-risk-{direct,capped-matched,capped-fresh}-20261111/` |
| `fresh_critic_diagnostic.py` | `experiments/fresh-update800-critic-head-vs-independent/` |
| `prepare_psro_thirteen.py` | `psro/boosted-thirteen-5000/` |
| `probe_misty_king_band.py` | `experiments/misty-king-band-20261112/probe-results.json` |
| `probe_misty_leaf_cost.py` | `experiments/fow-board-value-20261112/fixed-round-probe.json` |
| `refine_boosted_stem.py` | `experiments/boosted-stem-distillation-20261111/refined/` |
| `repeat_leaf_rank_labels.py` | `experiments/leaf-rank-repeats-20261111/` |
| `validate_king_risk_pilot.py` | `experiments/king-risk-head-20261111/fresh-replays/` |

The two `wait_for_pair_*` pollers were obsolete after the paired campaigns
completed. Their original source is archived too.

The historical sampled-policy manifest pins older revisions of
`collect_misty_tactical_roots.py` and `fit_misty_tactical_risk.py` whose exact
hashes are absent from the available source snapshots. The saved results remain
intact, and their source verification continues to reject those unavailable
revisions. The Obscuro match's complete recorded file manifest was verified
against current files and archived original source bytes.

## Source recovery

The experiment catalog was subsequently reduced from 141 implementation modules
(including the newly added prior work) to 51, with 32 maintained CLI recipes.
All Misty/Stockfish collection and training paths, the latest harmful-override
research path, and the opt-in opponent-prior workflow were retained. Twelve
collectors, seven fitters, four trainers and six essential/current audits remain.
Reusable model/agent/data definitions needed from retired drivers were extracted
into ten driver-free `experiments/components/` modules.

`experiments/evaluate.py` is the single comparison implementation. It accepts
explicit rosters and has reranker and opponent-prior presets. Comparison does
not select or promote training checkpoints. New comparisons use their own
manifest/schema/seeds; existing historical outputs retain their recorded
protocol. In-progress output created by an old comparison runner requires its
archived matching source, rather than being silently resumed under a new one.
The macOS handoff builder moved to `jobs/package_misty_macos.py`.

The 100 retired implementation modules (including the superseded prior
comparison driver), the five confirmation-result identities, and extraction
mappings are indexed in
`out/refactor-backups/retired-experiments-20261119/manifest.json`.
All five confirmation protocols have nonempty recorded summaries and game/row
results. Their individual driver sources, and the retired audit/report/run
sources, are retained in that archive directory. The complete source snapshot is
`out/refactor-backups/experiments-before-retirement-20261119.tar.gz`.
Results, checkpoints and the source history were preserved. Existing top-level
helpers remain pending their own review; only necessary imports and CLI routing
were adjusted.


The separate `history/` directory was subsequently merged directly into `docs/`.
The experiment histories, Obscuro/Misty log and this recovery index now live
beside the operating guides. Report writers and transfer instructions use
`docs/`. The prior source snapshot is
`out/refactor-backups/docs-unification-before-20261119.tar.gz`.

The supervised training core was subsequently reduced to `train.py`,
`datasets.py`, `diagnostics.py` and `artifacts.py`, plus `requirements.txt`.
The former boosted and outcome dataset implementations now live in `datasets.py`;
outcome metrics and the former policy probes now live in `diagnostics.py`.
The optimizer uses one weight-decay value for all parameters receiving updates.
Checkpoint-selection rules were retained pending a separate match-validation
protocol decision. See [the training guide](TRAINING.md).

Original sources for `training/experiment.py`, `size_experiment.py`,
`stability_experiment.py`, `residual_decay_experiment.py` and `optim.py` are in
`out/refactor-backups/retired-training-20261119/` with a SHA-256 manifest.
Their completed results, and the record of the incomplete early pilot, remain
under their original `out/experiments/` paths. The complete source snapshot,
including the original README operating instructions, is
`out/refactor-backups/training-core-before-20261119.tar.gz`.
Restore the matching source snapshot in a separate checkout to reproduce those
historical campaigns. The retired drivers were the only callers of the removed
findings-appending helper in `artifacts.py`.

Cluster launchers were subsequently grouped in [`jobs/`](../jobs/README.md),
and the five operating guides formerly in `training/` and `rl/` moved to
[`docs/`](README.md). The twelve `.sbatch` files and Misty setup script
are byte-identical to their prior versions. Submission and transfer instructions
use the new paths. The source snapshot before this move is
`out/refactor-backups/training-layout-before-20261119.tar.gz`.

[`out/refactor-backups/work-before-20261119.tar.gz`](../out/refactor-backups/work-before-20261119.tar.gz)
contains the source snapshot immediately before the final relocation, including
all 27 remaining Python files, the Node worker and the five JSON rosters.
The individual retired originals and their SHA-256 index are in
[`out/refactor-backups/retired-work-20261119/`](../out/refactor-backups/retired-work-20261119/).
These archives are local artifacts excluded from Git; copy them with the results
when transferring the experiment archive.

Earlier cleanup snapshots in the same backup directory preserve the original
analyzers, protocol scripts, training/fitting scripts, and report/run scripts:
`analyzers-before-20261118.tar.gz`, `protocols-before-20261118.tar.gz`,
`learning-before-20261118.tar.gz`, and `reports-runs-before-20261118.tar.gz`.
The removed tests, including their uncommitted edits, were backed up separately
in `out/refactor-backups/tests-before-20261118.tar.gz`.
