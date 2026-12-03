# History-conditioned opponent priors

`CompatibleBelief` and `RecoveringBelief` accept `opponent_prior(history, moves)`.
The callable receives a tuple of hypothetical UCI moves from the public initial
position and the complete tuple of opponent pseudo-legal moves. Return finite,
nonnegative scores in that move order, with positive total mass. Scores are
normalized and mixed with `prior_uniform` (default `0.05`) before filtering on
the next observation:

```text
P(move | history) = 0.95 * model_probability + 0.05 / number_of_moves
```

Own executed moves retain probability one. A custom prior automatically enables
complete history retention, so equal boards with different private histories
remain distinct. Recovery reuses the same prior and mixing coefficient.
Without a custom prior, tracking uses its original uniform transition model.
Deadline checks include time spent in the callable; an overrun discards the
update. A synchronous callable cannot be preempted during its execution.

```python
from search.opponent_prior import MistyStudentPrior
from search.recovering_belief import RecoveringBelief

prior = MistyStudentPrior("out/experiments/misty-opponent-prior-20261119/prior.pt")
belief = RecoveringBelief(side=False, opponent_prior=prior, prior_uniform=0.05)
```

`SearchAgent` in `experiments/components/search_agent.py` accepts the same optional
`opponent_prior` and `prior_uniform` arguments.

The student reconstructs the hypothetical opponent's own observations and own
actions, then feeds its existing 20-turn boosted history tokens to a 680,768
parameter network. It scores all 73 move classes per origin square, preserving
queen promotions and each underpromotion. Its cache uses private observations
and own actions, so hidden paths giving the same information get the same
prediction. The hypothetical board generates observations but is never a
network input. Distinct full paths still remain distinct tracker particles;
the student's finite representation can map some histories to equal scores.

`MistyTeacherPrior` is an expensive reference implementation. It rebuilds Misty
from the private history for each configured seed and counts the final
`pick_move` results, including commit guards and opening-book choices. Earlier
own moves are forced evidence; earlier searches and their solver carryover are
not recreated. It requires the pinned native Misty/Stockfish environment used
by `experiments collect misty-teacher`. Set `FOW_V2_CLOCK_TIME=0` for fixed
iteration queries. Native belief exhaustion propagates; it is never relabeled
as a successful uniform teacher target. Use the student for bounded search.

Train from saved causal teacher collections:

```bash
.venv/bin/python -m experiments train opponent-prior \
  --train out/experiments/misty-action-teacher-20261112/train \
  --validation out/experiments/misty-action-teacher-20261112/validation \
  --output out/experiments/misty-opponent-prior-20261119
```

Targets are frequencies of `chosen`, not root strategy probabilities or
softmaxed values. Failed runs and older opening-book records without tokens
are excluded and counted. Train/validation trajectories must be disjoint.
The checkpoint records source hashes, teacher identities, data hashes, network
configuration and the best held-out epoch. The pilot checkpoint is opt-in:
317 training roots and 80 validation roots provide limited coverage, and
held-out loss worsened after the first epoch. There is no strength claim.

Run the contract tests and a replay smoke comparison:

```bash
.venv/bin/python -m unittest search.test_opponent_prior -v
.venv/bin/python -m experiments audit opponent-prior \
  --checkpoint out/experiments/misty-opponent-prior-20261119/prior.pt \
  --replay game_data/m6bdrw1l.json --plies 16 --cap 16 \
  --output out/experiments/misty-opponent-prior-20261119/replay-audit.json
```

The replay audit reports likelihood, effective sample size, truth mass, recovery
events and elapsed time for both colors. Truth mass is a retrospective diagnostic
computed after tracking. A short prefix is an integration check, not a tracking
quality, calibration or playing-strength benchmark.
