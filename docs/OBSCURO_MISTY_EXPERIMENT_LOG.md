# Obscuro and Misty experiment log

## Objective

Build the strongest dark-chess player we can by combining search over observation-compatible boards with learned models. Measure progress through complete games against frozen opponents. This log starts with the experiments available on 2026-11-12 and tracks the next server campaign. The [RL experiment history](RL_EXPERIMENT_HISTORY.md#stage-117) contains the original protocols and results.

## Starting evidence

| Experiment | Result | Implication |
|---|---|---|
| Misty v1.6 with frozen Stockfish 14 and a 0.5-second solver | 97.92% against best320 and 95.83% against PSRO best3900. Misty beat the tested public JavaScript Obscuro implementation 15–1. | Keep Misty as the reference engine. The JavaScript result covers a configuration that searched a median of four worlds per move. [Misty benchmark](RL_EXPERIMENT_HISTORY.md#stage-117) · [Obscuro comparison](RL_EXPERIMENT_HISTORY.md#stage-125) |
| More search time | The 3-second arm scored 62.5% in 16 discovery games and 45.8% in 24 fresh confirmation games. | Keep the 0.5-second solver for the next controlled comparison. [Discovery](RL_EXPERIMENT_HISTORY.md#stage-128) · [Confirmation](../out/experiments/misty-clock-confirmation-20261112/results.json) |
| Learned evaluation and move selection inside Misty | The learned leaf blend scored 28.13%. The learned root tiebreak scored 37.5% in 24 games. | Keep frozen Stockfish 14 as the leaf evaluator and require direct live evidence for any learned root change. [Leaf blend](RL_EXPERIMENT_HISTORY.md#stage-121) · [Root tiebreak](../out/experiments/misty-learned-tiebreak-20261112/results.json) |
| Standalone learned policy | Reducing best320's sampling temperature from 0.9 to 0.6 gained 8.07 points in fresh games across best320 and PSRO. Against Misty, the cooler policy drew five and lost 11. Greedy recurrent drew three and lost 13. | Use best320 at 0.6 as the leading standalone control. Retain 0.9 for comparisons with earlier runs. [Temperature confirmation](../out/experiments/misty-action-teacher-20261112/recurrent-actions/temperature-confirmation/audit.json) · [Misty challenger results](../out/experiments/misty-learned-challengers-20261112/results.json) |
| World weighting and king danger | Learned weights improved king localization and danger calibration, but the world ranker scored 50% against Misty. Uniform and learned weights each ranked a real escape as safer in two of nine escapable losses. An oracle recovered six on the same pools with a small shift in probability. | Train on the differences that change action selection and check for gains on actual hidden-tactic decisions. [World-ranker match](RL_EXPERIMENT_HISTORY.md#stage-133) · [Tactical audit](RL_EXPERIMENT_HISTORY.md#stage-135) |
| Deeper search and outcome supervision | Deeper search improved top-move repeatability from 56% to 72%. Its continuation advantage remained uncertain. The outcome run produced 7,936 games from 92 training positions and 32 validation positions. Its learned corrections left held-out top-choice score unchanged. | Increase the number of distinct source games and improve the continuation opponent mix. [Teacher audit](RL_EXPERIMENT_HISTORY.md#stage-136) · [Outcome training](RL_EXPERIMENT_HISTORY.md#stage-139) |

Earlier server training demonstrated both the value and the limits of scale. The wide PPO run added 80,000 games and gained 25 points against its two fixed benchmark opponents. It later scored 49.8% across the broader population. The new campaign should hold out opponent families and track live score throughout training. [Wide PPO run](RL_EXPERIMENT_HISTORY.md#stage-75) · [Population results](RL_EXPERIMENT_HISTORY.md#stage-79)

## Server campaign

### 1. Generate stronger training targets

- Use CPU workers for diverse Misty self-play and matches against distinct opponent families. Record decision positions from thousands of distinct roots across games, colors, phases, and difficulty levels. Keep ordinary positions alongside hidden-tactic positions and cases where a strong action takes a calculated risk.
- At each root, branch several legal candidates from search and learned policies. Share continuation seeds and opponent choices across candidate moves so their score differences are paired. Add repeats where action gaps are close or uncertain.
- Include a strong-search continuation arm, then measure agreement between independent seed halves. Keep the continuation policy and opponent identity with each target. A position's value can change with the policies that play after it.
- Split by source game before generating branches. Reserve fresh games and entire opponent families for evaluation. Give models only the acting player's observations and completed own moves. Use the recorded hidden board for supervision and audits.

### 2. Compare model size with matched training

| Setting | Control | Larger candidate |
|---|---|---|
| Observation encoder | Per-square GRU and four square-attention blocks, width 96 | Same recurrent design, six to eight attention blocks, width 192–256 |
| Inputs | Eight own-turn observations, observed pieces, stale sightings and ages, own move events and castling context | Same |
| Main target | Paired action-score differences from game continuations | Same |
| Auxiliary targets | Hidden-piece prediction and immediate king danger | Same |
| Starting optimizer settings | AdamW, learning rate 2e-4, weight decay 1e-3, gradient clip 1 | Same |
| Replication | At least two independent training seeds | Same |

The larger widths and optimizer settings are starting points. First verify the data and training pipeline on a small shard, then give both sizes the same examples and optimizer steps for the first comparison. Track loss by position type, agreement on action gaps, and the actual choices the model changes. Use longer training once the game-score trend justifies it. The existing [ORCD workflow](CLUSTER.md) is the starting point for job configuration and checkpointing.

### 3. Evaluate full games

- Freeze checkpoint selection and the decision rule before confirmation. Compare standalone candidates with best320 at 0.6 and the strongest available learned opponents.
- Compare any learned component inside Misty with frozen Misty v1.6, using the same solver and actual game clock. Test on fresh paired colors and seeds. Record wins, losses, draws, score differences with intervals, and forfeits.
- Evaluate the leading candidate against held-out opponent families and independently implemented search engines. Use replay metrics to explain gains and regressions. Use fresh game score to decide which recipe advances.

## Run log

### 2026-11-12 · Server campaign proposed

The starting evidence favors scaling the supply and diversity of training positions, then testing capacity on the same data. The first run will check whether paired continuations from stronger opponents produce reliable action gaps. The first model comparison will change encoder capacity while holding the data and objectives fixed.

### 2026-11-12 · Server data collection prepared

The CPU array generates Misty self-play and color-paired games against frozen learned opponents. It extracts causal roots and holds out PSRO best3900 as a separate opponent family. A second array generates paired continuations with a strong-search arm. The [ORCD runbook](MISTY_SELFPLAY.md) records the sync, build, launch, and retrieval commands. Status is prepared for submission.

The local smoke run completed 16 short source games across the opponent mix, extracted 48 decision roots, and ran 12 continuations from one root. Both stages resumed with identical completion manifests. The production search budget and full-length games still need to be verified on ORCD.

### 2026-11-18 · ORCD dataset downloaded and audited

Status is complete. All 32 source and 32 continuation shard completion manifests are present. The audit verified 8,520 game-file hashes, manifest hashes, source-index provenance, identical source campaign settings, and raw continuation scores against the outcome index. The shard-14 retry supplied the missing source game. Its historical time-forfeit diagnostic remains alongside the successful replacement and is excluded from the indexed dataset.

| Measurement | Result |
|---|---:|
| Completed source games | 2,048 |
| Unique indexed trajectories after deduplication | 2,038 |
| Decision roots | 7,610 |
| Train / validation / test / opponent-holdout roots | 5,321 / 594 / 842 / 853 |
| Completed continuation games | 6,472 |
| Distinct continuation roots, train / validation | 128 / 106 |
| Train seed-half action-gap sign agreement | 155/253, 61.3% |
| Validation seed-half action-gap sign agreement | 137/220, 62.3% |

Misty v1.6 used a 0.5-second solver, a 500,000-position belief cap, Stockfish 14 and a 180+2 clock. All accepted source games ended through king capturability or repetition. In the source collection Misty scored 89.45% against best320 at 0.6, 96.68% against medium320 and 96.68% against PSRO3900. These source-distribution measurements include training games and do not evaluate a new learned model.

The continuation dataset contains 234 distinct positions with four seeds per candidate per opponent arm. The medium320 arm produces identical outcomes across all candidates and seeds at 81/234 positions, compared with 43/234 for the Misty arm. Validation sign agreement pools both arms and excludes action pairs tied in either seed half. Action pairs share positions and seeds, so these denominators are dependent observations. The single split measures target repeatability and does not establish the true best move.

The campaign expands the source pool substantially, while the continuation subset remains small and noisy for comparing large encoders. Next, use a small fitting pilot to check whether action differences generalize beyond training positions. Expand continuations to more distinct source games and spend additional repeats on uncertain candidate gaps, retaining a strong Misty opponent arm. Keep the test and PSRO holdout pools for subsequent confirmation. Full-game evaluation is required to establish any playing-strength gain.

The reproducible [audit script](../analysis/corpora.py) writes [numerical findings](../out/cluster/misty-orcd-v1/analysis/audit.json) and a [target-reliability chart](../out/cluster/misty-orcd-v1/analysis/target-reliability.png). Raw provenance is recorded in the [source index](../out/cluster/misty-orcd-v1/index.json) and [continuation index](../out/cluster/misty-orcd-v1/branches/index.json).

### 2026-11-18 · Native candidate reranker pilot prepared

The next experiment measures whether alternatives selected on eight continuation seeds outperform the actual native choice on eight independent seeds, then tests whether a learned model can recover that advantage on held-out games. It records fresh native v1.6 candidate assessments on the existing source-game partitions. The collection includes the guarded native choice, two leading native-value proposals and a best320 proposal, with duplicate and guard-rejected alternatives removed. Up to 128 training, 64 validation and 64 test roots receive 16 paired native-Misty continuations per candidate. Actual counts depend on available games and eligible search roots. The PSRO opponent holdout remains reserved.

The pilot fits a native-features control and a history-conditioned correction with two training seeds each. The latter uses the frozen best320 encoder, leaving only a 64-unit residual head trainable. Training uses paired terminal-score differences. Epoch selection uses the first validation seed half, while the remaining validation half and held-out test positions supply confirmation. A zero correction preserves the actual native choice, including stochastic choices and guards. A separate optional 64-game live screen tests the history ensemble against frozen native Misty, charging feature and model costs to the game clock. These are prepared experiments and have no production results yet.

Local verification completed four native-root probes across train, validation and test, 16 full terminal continuations at a reduced solver budget, source-token reconstruction checks, indexed hash and provenance checks, and completed-root resume without rewriting artifacts. A synthetic training fixture verified that both correction arms learn a known preference, save and reuse selected checkpoints, and run through independent-seed reporting. Two bounded 16-ply live smoke games completed without protocol failures, exercised 15 native snapshots and one changed move, and passed indexed result and completed-game resume checks. Synthetic fitting scores and capped smoke outcomes are development checks. The production 0.5-second experiment still needs to run on ORCD.

The [reranker runbook](MISTY_RERANKER.md) contains exact transfer, preflight, CPU-array, fitting, optional live-screen, monitoring and download commands. Implementation starts at [the collection driver](../experiments/collect/misty_reranker.py), [the fit driver](../experiments/fit/misty_reranker.py), and [the live adapter](../bots/misty/reranker.py).

### 2026-11-19 · Native reranker completed, test gain absent

All 32 collection shards and four correction fits completed. The audit verified 248 probes and 7,776 continuations, with 203 usable positions split into 104 train, 49 validation and 50 test roots. It reproduced checkpoint predictions, saved decisions and reported intervals. The history ensemble's continuation-score change is +4.59 points on the independent validation seeds and −2.00 points on held-out test positions, with test interval [−6.94, +2.26]. The native-features control changes test score by −1.00 point. An alternative selected on separate seeds improves test score by +1.38 points with interval [−1.38, +4.50], leaving the opportunity uncertain.

The history model changes 23 test decisions. One replacement of a move that wins all 16 native continuations with a move that wins one explains most of the negative point estimate. Immediate king-danger checks accept both moves. The next revision should address longer-term harmful overrides and use training/validation evidence to decide when to preserve native confidence. Keep native Misty as the reference. The current checkpoint has not earned the optional live screen. A larger model or longer fit is unsupported by these results.

The canonical supervised findings, complete recipe, measured limitations and next experiment are recorded in [stage142](EXPERIMENT_HISTORY.md#stage-142). The [audit](../out/cluster/misty-reranker-v1/analysis/audit.json) and [confirmation chart](../out/cluster/misty-reranker-v1/analysis/confirmation.png) retain the numerical evidence.

### 2026-11-19 · Misty-student prior comparison completed

The new transition prior is connected to the Python history-based tracker. Native Misty retains its own belief path. A frozen three-way, 300-game comparison therefore tests the Python prior ablation and compares both Python players with previous native Misty. The Misty-prior player scores 53.5% directly against uniform-prior search, with paired interval [44.0%, 62.5%]. Against native Misty it scores 6.5%, versus 2.5% for the uniform control. The matched gain is +4.0 points [−1.0, +9.0]. Native Misty scores 95.5% across the two opponents, with zero bot failures in the full roster.

The prior slightly improves executed native-move likelihood, but both Python trackers stop around decision 13 and fall back in about 95% of games. Keep native Misty as the reference. A native-Misty-with-prior ablation needs integration into its native enumerator. The small 317-root student and Python particle depletion remain concrete limits. The [canonical comparison](RL_EXPERIMENT_HISTORY.md#stage-143), [audit](../out/experiments/misty-prior-comparison-20261119/analysis/audit.json) and [score matrix](../out/experiments/misty-prior-comparison-20261119/analysis/score-matrix.png) record the results. A frozen source snapshot protected the run during concurrent repository reorganization.

### 2026-11-19 · Online native-Misty RL controller (partial results 2026-11-27)

The next run retains native Misty's proposal and search strength and fine-tunes best320's encoder beneath a small intervention policy and fresh value head. The agreed schedule is 1,000 policy updates, 64 completed games per update, and 200 fresh evaluation games at update 0 and every 100 updates. The selected model gets 1,000 additional confirmation games. Encoder/head learning rates are 1e-5/3e-4. BN statistics remain fixed and dropout stays disabled while encoder weights learn. Real-game outcome rewards train the controller throughout each game.

The implementation records the intervention's conditional action probability, private history tokens and fixed native shortlist. It verifies probability reconstruction before PPO. A separate frozen best320 copy keeps candidate proposals independent of encoder updates. Latest state, optimizer and RNG resume at update boundaries, with cached individual games for unfinished batches. Clean allocation pauses automatically schedule the next job. Local regression, bounded native smoke, resume and mocked scheduler checks passed. Production status is prepared for submission.

The [runbook](MISTY_RL.md) contains sync, preflight, launch, stable log, status and download commands. The complete recipe and verification are recorded in [RL stage144](RL_EXPERIMENT_HISTORY.md#stage-144).

**2026-11-27 update:** the downloaded campaign reached354/1,000 updates before a clean allocation pause and a reported Slurm-controller submission failure. A thorough raw-game and checkpoint audit is now recorded in [RL stage144](RL_EXPERIMENT_HISTORY.md#stage-144), with a [detailed partial-run report](../out/cluster/misty-rl-20261119/analysis/report.md). The56.25% selected score at200 is unconfirmed; intervention frequency collapses and the unchanged recipe has not established a stronger player. No new matches or training were launched for this analysis.


### 2026-11-27 · Saved-game failure audit found a native guard reversal

The audit checks 25,494 indexed local game files: 22,656 online training games, 800 online evaluations and 2,038 deduplicated source trajectories. It verifies hashes, reconstructs terminal actions, fully checks 217,199 evaluation/source frames, and replays native beliefs for a systematic 50 controller losses plus 10 additional visible/escapable cases. In the systematic subset, the true position remains supported in 42/50 final beliefs; eight positions are absent after cap events. These loss-conditioned observations do not establish an all-game support-loss rate.

The most actionable finding is a native catastrophe-prune ordering defect. In eleven visible, escapable evaluation losses, all retained worlds agree that the historical move loses the king. Eleven fresh instrumented root searches reproduce the sequence: search/material guard chooses a zero-king-risk move, then the final catastrophe prune changes it to the exact historical move with 100% king-loss risk. King-loss branches accrue no material severity, making them look material-safe; the subsequent king step can exclude the actual safe choices. Correct that priority and verify real-root regressions before increasing compute or model size. Full games are still needed to establish a strength gain.

Candidate coverage is another bottleneck:38/56 recorded, escapable evaluation endings omit every actual escape from the shortlist, and the controller chooses none of the 18 offered escapes. Later online training rarely changes native play. The [canonical failure audit](RL_EXPERIMENT_HISTORY.md#stage-145) records the detailed evidence, eleven examples, limitations, proposed experiments, reproducible code and case dossiers. [Guard redirection chart](../out/experiments/misty-failure-audit-20261127/guard-redirections.png). No bot settings, raw games, checkpoints or server jobs were changed.

### 2026-11-27 · Local king-safe prune correction verified

The defective catastrophe prune is upstream Misty code at imported revision
`5ba2c31`, verified against its published source. Our adapter now defaults to
the tracked `king-safe-prune-v1` correction. Material filtering cannot increase
the incoming move's sampled king-loss risk, and the king-safety step can retain
a material sacrifice. `--guard-policy upstream` preserves an explicit original
comparison; upstream source and frozen server snapshots remain unchanged.

All eleven fixed-belief comparisons across 1,222 worlds now retain zero-risk
moves where the upstream adaptive prune selected certain king loss. Eight guard
tests, all five upstream material/capture controls, five controller/PPO tests,
and a twelve-ply adapter smoke passed. The [canonical finding and fix record](RL_EXPERIMENT_HISTORY.md#stage-145)
contains provenance, mechanism, artifacts, exact reproduction commands and
limitations. [Before/after verification](../out/experiments/misty-guard-fix-20261127/results.json).
Full-game strength remains unmeasured; no server jobs were changed or launched.

### 2026-11-27 · Native parameter campaign prepared

The performance-first campaign now tests selected solver allowances through 30 seconds, Stockfish depths through 4, search-world sampling, native guards including the local king-safety correction, purification, retained belief caps and separate clock allocation. Generous-clock strength comparisons are separated from 180+2 results. Corrected Misty is the tuning foundation; historical upstream-guard ablations are explicitly pinned and excluded from final selection. The staged adaptive design, source/config identities, verification and limitations are recorded in [RL stage146](RL_EXPERIMENT_HISTORY.md#stage-146); the [runbook](MISTY_TUNING.md) supplies exact replacement-sync, preflight, submission, stable log, recovery and download commands. Status is **prepared, not submitted**; reduced-budget/capped native smokes are pipeline checks, not strength evidence.

### 2026-11-29 · Partial tuning audit and six-hour loop runner

The 245 downloaded tuning games cover only 8–10 games per configuration. The [canonical stage146 update](RL_EXPERIMENT_HISTORY.md#stage-146) and [timing report](../out/cluster/misty-tuning-20261127/analysis/report.md) verify provenance and quantify why progress was slow: 22.63-minute mean games, 99.31% of measured time in native pick/search/guards, and repeated queue transitions caused by the old first-hour launch cutoff. The new entrypoint requests six hours, uses eight simple game loops until 5h55, preserves the existing frozen science/manifest and completed games, and retries uncompleted games without scoring them. [Runbook](MISTY_TUNING.md) includes cancellation, scheduler-only sync, preflight, launch, log and download commands. New six-hour server throughput remains unmeasured; no remote jobs were changed during this update.

### 2026-12-02 · 998-game cost/strength audit and proposed pruning

All 998 game hashes and applied settings verify. Matchups with either engine at 30 seconds consumed 91.48% of completed-game time; removing the 30-second opponent is as important as removing 30-second candidates. The six-hour runner now has measured 99.97% slot occupancy and 95.03% completed-game utilization. A 5s/depth 1/64-root setting is promising but unconfirmed; deeper leaves have no clear practical-budget gain. The recommended replacement uses 1/1.5/2/3.5/5s, depth 1, 32 roots with two 64-root checks, and roughly 616 targeted games instead of the full 15k–20k design. Existing 10-second results supply the small upper-budget reference. The [canonical stage146 update](RL_EXPERIMENT_HISTORY.md#stage-146) and [full 998-game report](../out/cluster/misty-tuning-20261127/analysis-998-20261202/report.md) contain paired comparisons, uncertainty, cost estimates and limitations. This is an analysis/recommendation; no frozen plan, jobs or native settings were changed.

### New run template

Before starting another run, the currently prepared campaign is [Practical Misty tuning](MISTY_PRACTICAL.md), recorded in [stage147](RL_EXPERIMENT_HISTORY.md#stage-147) on 2026-12-03. It implements the accepted seven-arm 1–5s design with corrected guards, depth1, two frozen practical references and 616 games under 180+2. No new 10/15/20/30s games are scheduled. Native smoke/resume and 29 targeted tests passed; no production games or server jobs were launched. The old 998-game archive remains separate evidence under its original clock.

- **Date, run ID, status**
- **Question and comparison**
- **Data sources, opponent roster, split, and artifact hashes**
- **Model, initialization, training settings, and seeds**
- **Decision rule, search settings, and clock**
- **Held-out game results, uncertainty, and failure cases**
- **Decision and next experiment**
- **Links to manifest, checkpoints, replays, and audit**
