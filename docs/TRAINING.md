# Training code

The supervised training package has four Python modules:

| Module | Responsibility |
| --- | --- |
| `training/train.py` | Training, validation, optimization, resume and checkpoint selection |
| `training/datasets.py` | Replay validation, game splits, input encodings, datasets and outcome labels |
| `training/diagnostics.py` | Outcome metrics, policy probes, parameter/gradient measurements and plots |
| `training/artifacts.py` | Output locations and unused run names |

## Data and labels

`ReplayDataset` stores individual replay positions or stacked views in memory.
`SequenceDataset` preserves each player's ordered trajectory, masks opponent
turns and pads batches for recurrent training.

`BoostedReplayDataset` stores compact causal turn records in a locked,
disk-backed cache. It reconstructs the 20-turn input per sample.
`BoostedOutcomeDataset` extends the same cache with outcome targets and an
eligibility mask. Terminal outcomes are labels, not inputs. The recorded target
move enters history only after that move's input has been emitted.

The cache keys, file formats, target alignment and split semantics were preserved
when the former dataset modules were consolidated. Cache locking is imported
only when constructing a cached dataset, rather than during policy inference.

## Optimization and measurements

AdamW receives one parameter group with one weight-decay value. Biases and
normalization parameters have no special exclusions. Use `--weight-decay 0` to
disable decay. Parameters without gradients follow PyTorch's usual optimizer
behavior.

Policy probes evaluate fixed held-out histories using observation-derived legal
masks. Their legal-move accuracy, entropy, safety-intervention measurements and
recurrent memory diagnostics live with the other measurements in
`training/diagnostics.py`. `UpdateRatios` measures actual parameter changes.

## Checkpoint selection

The existing `--selection-metric` choices remain `loss`, `accuracy` and
`legal_accuracy`. Existing launchers retain their historical metric, and resume
preserves the saved selection settings. No game-based selection was added in
this cleanup.

Legal accuracy measures agreement with recorded moves after legal filtering;
it does not establish playing strength. A future match-based selector needs a
frozen validation opponent roster, color-balanced games, an explicit score and
game budget, fixed validation seeds, and evaluation RNG isolation. Final tests
should use separately reserved opponents and seeds. Those choices are deferred
until the match protocol is agreed.

The older comparison drivers and parameter-grouping helper are archived outside
the active source tree; see the [recovery index](CODE_CLEANUP.md).
Cluster operating instructions are in [CLUSTER.md](CLUSTER.md), with launchers
under [`jobs/`](../jobs/README.md).
