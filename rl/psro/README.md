# PSRO around PPO

This is a shared-population, two-player PSRO loop. Every policy can play either
color. It uses the existing referee, agent contract, observation/history encoding,
and canonical PPO trainer; no game rules are reimplemented.

One iteration does the following:

1. Evaluate missing pairs of immutable population members, alternating colors.
2. Solve an approximate meta-strategy in that empirical game.
3. Freeze that mixture and use PPO to train a response against it.
4. Snapshot the **latest completed response**, evaluate its missing matchups,
   add the resulting payoffs, and repeat.

PPO supplies an approximate response, not a certified best response. The measured
meta-game residual is restricted to registered policies; it is **not** an estimate
of full-game exploitability.

## Create a population

Run from the repository root. This command only imports snapshots; it plays no
games and performs no training. Use checkpoint paths actually available locally.
The following can wait until the current fixed-opponent scale experiment finishes.

```bash
.venv/bin/python -m rl.psro init \
  --population out/psro/main --games-per-pair 100 \
  --policy full=out/rl/cnn-c64-h256-8ebd1cf653/policy.pt \
  --policy residual=out/rl/residual-c32-h128-518d814dce/policy.pt \
  --policy boosted=out/rl/boosted-outcome-cnn-c32-h128-4abf38ebb1/policy.pt \
  --policy wide=out/rl/boosted-outcome-cnn-c64-h256-68076ee2fe/policy.pt
```

By default each import selects its embedded best; `--latest` selects latest for
all imports in that command. To mix selections, use separate `add` commands:

```bash
.venv/bin/python -m rl.psro add --population out/psro/main --latest \
  --policy full-latest=out/rl/cnn-c64-h256-8ebd1cf653/policy.pt

.venv/bin/python -m rl.psro add --population out/psro/main \
  --command scripted='bash starters/python/run.sh'
```

Checkpoint snapshots are weights-only, content-deduplicated, hashed, and never
replaced. Temperature is set to the population protocol's temperature (default0.9)
so payoff evaluation and training opponents use the same policy distribution.
Snapshot identity includes weights/configuration/temperature. Recurrent frozen
opponents are supported, but PPO response learners remain feedforward.

Executable bots use the existing trusted wire protocol. Their command descriptor
is recorded, but their executable and transitive dependencies cannot be made
immutable by this registry: pin their code and data yourself, and keep the command
available on the machine running the population. Hash guarantees apply to neural
snapshots, not arbitrary external program behavior.

## Evaluate and inspect without training

```bash
.venv/bin/python -m rl.psro evaluate --population out/psro/main
.venv/bin/python -m rl.psro status --population out/psro/main
.venv/bin/python -m rl.psro solve --population out/psro/main
```

Games per pair are **total games across both colors**, not games per color.
The matrix stores one unordered pair and derives the reciprocal entry. Payoff is
`2 * score - 1`: win+1, draw0, loss−1. The diagonal is analytically0 for identical
policies averaged over color assignment. PPO still uses the existing terminal
reward win+1/loss−1/draw+0.1. Consequently the PPO response objective has the draw
bonus and is not exactly the zero-sum meta-game objective. Both definitions are
explicit; the solver never treats the two players' draw bonuses as zero-sum.

Default solver: two-player regret matching, averaged and symmetrized, with20,000
iterations and reported restricted-game residuals. No SciPy/new dependency is
required. `init --exploration 0.05` mixes5% uniform exploration into the solver
output; default0 adds none. The residual is reported **after** smoothing too.
Finite solver iterations and finite noisy match samples do not certify Nash or
true exploitability. Increase games per pair at population creation for stronger
comparisons; changing the protocol mid-population is not supported.

## Train responses

```bash
.venv/bin/python -m rl.psro run \
  --population out/psro/main \
  --learner out/rl/boosted-outcome-cnn-c64-h256-68076ee2fe/policy.pt \
  --rounds 5 --updates-per-round 400 --games-per-update 16 \
  --device cpu --threads 1
```

`--rounds 5` means five completed PSRO rounds **total** for this population.
`--updates-per-round 400` adds400 PPO updates to the learner in each new round.
The learner uses its existing single `out/rl/<variant>/policy.pt`, restoring
optimizer and RNG. Starting from imitation initializes that variant only if no
canonical RL file already exists. Frozen population snapshots are separate from
that resumable learner. Do not run the fixed-opponent trainer and PSRO against the
same canonical learner concurrently.

Opponents are sampled by the frozen meta-strategy, one draw per color-balanced
pair of games. Realized per-update frequencies are logged and may differ from
expected probabilities, particularly with16games. No current-policy self-play or
extra implicit opponent is inserted. The mixture is solved again only after the
response completes. Existing learning rates, PPO passes, discount, clipping,
optimizer moments, and other recipe settings are preserved on resume. Fresh
learners use current PPO defaults, with lambda1 for these complete-game responses.

Optional recipe arguments follow `--ppo-args` **at the end** of the command,
for example `--ppo-args --learning-rate 1e-5 --value-learning-rate 1e-3`.
Existing PPO resume restrictions still apply to recipe changes. PSRO owns learner,
round budgets, population opponents, and devices; these cannot be overridden
through `--ppo-args`. Population and PPO temperature, game cap, and clocks must
match. There is no automatic hyperparameter tuning or optimizer reset per round.

The fixed **initial population** is the checkpoint-selection benchmark for the
whole campaign. This stays fixed while the training mixture evolves. Switching
from a previous benchmark creates a named selection context; the old incumbent
and score remain embedded in `selection_bests` inside the same canonical file.
The top-level best now means best on this fixed PSRO benchmark. That best is
separate from the final-response snapshot admitted to the population, because
fixed-benchmark score is not the current meta-mixture objective. If evaluation is
disabled in the inherited recipe, no new benchmark best is selected.

## Resume and cluster

```bash
mkdir -p logs
sbatch jobs/psro.sbatch \
  --population out/psro/main \
  --learner out/rl/boosted-outcome-cnn-c64-h256-68076ee2fe/policy.pt \
  --rounds 5 --updates-per-round 400 --games-per-update 16
```

The script requests one GPU/four CPU cores/32GiB/six hours, uses `.venv-cnn`, and
stops between work units after5h45m. Submit the **same** command again to continue;
there is no automatic resubmission. Population creation/import should be done
before submission, using paths on that machine. Sync the population directory,
learner checkpoint, and code when moving machines; registered neural snapshot
paths are relative to the population root. Original source paths in snapshot
provenance need not remain available. Executable commands still need their code.

Payoffs checkpoint each completed color pair. PPO checkpoints every completed
update. The active round records its members, mixture, starting update and target
before training. A restart neither resolves the mixture mid-response nor retrains
a response that already reached its target. Population and learner locks prevent
concurrent writers; a changed learner from another run is rejected on resume.
A GPU move preserves saved optimizer state but does not promise bitwise CPU/GPU
sampling equivalence. Population size and pair count increase runtime/memory;
rollouts are sequential and neural opponents are currently loaded in memory.

To change learners between completed rounds, point a subsequent higher-total
`run` command at another feedforward variant. An interrupted active round must
finish with its original variant and budget. Do not add population members while
a response is active.

## Saved metrics and plots

Under `out/psro/<name>/`:

- `population.json`: protocol, immutable registry and hashes, per-game outcomes,
  by-color counts, complete-pair progress, round histories and active-round state.
- `meta_strategy.json`: population IDs, probabilities, solver iterations,
  exploration floor and restricted empirical-game residuals.
- `population.png`: payoff heatmap and opponent mixture.
- `rounds.png`: response scores versus each round's training mixture and solver
  residuals. Changing mixtures make these scores context-dependent.
- `policies/`: immutable population snapshots, not resumable PPO files.

The existing canonical learner metrics/plots still track reward, loss, critic
quality, KL, entropy, clipping, gradients, features and throughput. Checkpoints
record `psro` provenance and `training_log.psro_rounds` with mixture probabilities
and update boundaries. Experimental conclusions belong in the root RL report;
installing this infrastructure does not run a production PSRO experiment.

Validate with `python -m unittest test_psro test_rl`. The tests include solver
sanity games, immutable/deduplicated snapshots, weighted color-balanced sampling,
referee-backed payoffs, failure handling, RNG isolation, small PPO response rounds,
mid-response resume, promotion-boundary recovery, and prior-incumbent preservation.

Reference: [Lanctot et al., A Unified Game-Theoretic Approach to Multiagent
Reinforcement Learning](https://arxiv.org/abs/1711.00832). This implementation uses
its approximate-response-to-mixture structure; it does not claim certified best
responses or reproduce every variant from the paper.


## Import an existing verified tournament

`python -m rl.psro import-round-robin --population PATH --results TOURNAMENT/results.json`
reuses completed per-game evidence after verifying frozen weights,protocol,counts,
colors,seeds and summaries. Register matching snapshots first. Imports are atomic
and idempotent;conflicting existing pairs are rejected. Missing matchups remain
null in payoff-matrix.json and cannot be passed to the solver as artificial ties.

The prepared13-policy campaign is documented in
[PSRO_THIRTEEN_5000.md](../PSRO_THIRTEEN_5000.md). It has55imported pairs and23pending
pairs;preparation does not play those games. New PSRO-only selection controls
`--selection-every`, `--selection-games`, `--selection-seed` and `--diagnostics-every`
override output/evaluation cadence without changing PPO learning hyperparameters.
`--evaluation-device cpu --evaluation-threads 1` keeps payoff and selection games
on CPU while PPO runs on CUDA. The selector uses an isolated copy rather than
moving/mutating the learning model. Selection protocol is frozen within an active
response;its parameters and device are part of the selection context.

The prepared 13-policy campaign now starts from supervised wide epoch47 with a fresh optimizer. Its `--learner-dir out/rl/psro-thirteen-wide-outcome-from-supervised` isolates PSRO state from the architecture’s existing fixed-opponent PPO checkpoint. Subsequent rounds and allocations resume that isolated file.
