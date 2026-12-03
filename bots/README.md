# External engine adapters

`misty/arena.py` and `obscuro/arena.py` translate the course referee's
observation-only wire protocol. They are executable bot processes used by the
retained collection and evaluation recipes. `obscuro/worker.mjs` is the persistent
Node worker used by the Obscuro adapter.

Misty's fallback, forced-prefix adapter, learned value leaf, candidate features,
and search extensions live together in `misty/`. The reranker fitter imports
`bots.misty.features`; its evaluator starts `bots/misty/reranker.py`.

Use the pinned external engines, native modules, Stockfish and checkpoints
specified by the recipe. Transfer the whole `bots/` package alongside
`experiments/`; see the [self-play instructions](../docs/MISTY_SELFPLAY.md)
and [reranker instructions](../docs/MISTY_RERANKER.md).

The macOS handoff builder is `python jobs/package_misty_macos.py`.
The adapter contract check is `python -m experiments audit misty-contract`.
The contract check replays existing evidence and should be rerun when changing
the adapter or the pinned engine.

The Misty wire adapter defaults to our `king-safe-prune-v1` correction of an
upstream catastrophe-prune ordering bug. Use `--guard-policy upstream` for an
explicit original-engine comparison. The correction is installed per engine;
the imported upstream source and frozen experiment snapshots stay unchanged.
New runs must record this policy separately from the upstream v1.6 profile.
See [the evidence and verification](../docs/RL_EXPERIMENT_HISTORY.md#stage-145)
and `bots/misty/test_king_safe_prune.py` for the saved-belief regressions.
