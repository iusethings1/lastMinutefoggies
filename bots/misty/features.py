"""Causal replay reconstruction and compact native-Misty candidate features."""

import math
import os
import random

import chess
import torch
from torch import nn

from referee import FowBoard
from starters.shared.boosted_features import BoostedHistory, boosted_planes
from starters.shared.moves import ObservationTracker, candidates

FEATURES = (
    "value",
    "value_missing",
    "value_gap",
    "strategy",
    "purified_strategy",
    "sampled_fatal",
    "sampled_win",
    "baseline_choice",
    "belief_log",
    "iterations_log",
    "roots_log",
    "from_file",
    "from_rank",
    "to_file",
    "to_rank",
    "promotion",
    "policy_log_probability",
)


def root_inputs(replay, ply, strategy):
    from bots.misty.arena import PerspectiveView, misty_observation

    side = ply % 2 == 0
    color = "white" if side else "black"
    tracker, history = ObservationTracker(side), BoostedHistory(side)
    previous = last_move = None
    for index, frame in enumerate(replay["frames"][: ply + 1]):
        if frame["ply"] != index:
            raise ValueError("Replay frame order changed")
        view = frame[color]
        tracker.observe(view)
        history.observe(view, index)
        if index:
            opponent_moved = ((index - 1) % 2 == 0) != side
            obs = misty_observation(view, previous, side, opponent_moved, last_move)
            if opponent_moved:
                strategy.observe_opp_move(obs)
            else:
                strategy.observe_own_move(last_move, obs)
        if index < ply and (index % 2 == 0) == side:
            last_move = chess.Move.from_uci(replay["frames"][index + 1]["move"])
            tracker.record_move(last_move)
            history.record_move(last_move)
        previous = view
    legal = candidates(
        tracker.current, side, tracker.rights, tracker.previous, apply_king_safety=False
    )[1]
    obs = misty_observation(tracker.current, None, side, False, None)
    return PerspectiveView(
        side, legal, obs.visibility_mask, obs.visible_pieces, 180_000, 2000
    ), history.encoded_tokens(tracker.rights)


def guarded(engine, move, solution):
    """Check a proposed commit with native guards without consuming native RNG."""
    state = engine.rng.getstate()
    try:
        values = solution.action_values_at_root
        checked = move
        if os.environ.get("FOW_COMMIT_MATERIAL_GUARD") == "1":
            checked = engine._commit_material_check(checked, values)
        fraction = engine._hv_prune_frac
        if fraction is None:
            fraction = float(os.environ.get("FOW_HV_PRUNE_FRAC", "0"))
        adaptive = engine._hv_prune_adaptive
        if adaptive is None:
            adaptive = os.environ.get("FOW_HV_PRUNE_ADAPTIVE") == "1"
        if fraction > 0 or adaptive:
            strategy = (
                engine.last_purified.strategy
                if engine.last_purified
                else solution.strategy_at_root
            )
            checked = engine._catastrophe_prune(checked, values, fraction, strategy)
        return checked == move
    finally:
        engine.rng.setstate(state)


@torch.inference_mode()
def snapshot(strategy, view, tokens, policy, seed):
    chosen = strategy.pick_move(view)
    engine, legal = strategy._engine, list(view.own_legal_moves)
    if chosen not in legal:
        raise ValueError("Native choice is outside the legal mask")
    solution = engine.last_solution
    if solution is None:
        return dict(status="no_search", native=chosen.uci())
    logits, _, context = policy(
        boosted_planes(torch.tensor([tokens], dtype=torch.uint8))
    )
    moves = [move for move in legal if move.promotion in (None, chess.QUEEN)]
    if chosen not in moves:
        moves.append(chosen)
    ids = [m.from_square * 64 + m.to_square for m in moves]
    log_probs = logits[0, ids].log_softmax(0).tolist()
    learned = dict(zip(moves, log_probs))
    values = solution.action_values_at_root
    ranked = sorted(
        (move for move in moves if move in values), key=lambda m: (-values[m], m.uci())
    )
    proposals = list(dict.fromkeys([chosen, *ranked[:2], max(moves, key=learned.get)]))
    allowed = [m for m in proposals if m == chosen or guarded(engine, m, solution)]
    if len(allowed) < 2:
        return dict(status="single_candidate", native=chosen.uci())
    # An independent fixed seed samples hypothetical boards, with no recorded-board input.
    fens = engine.enumerator.sample_root_fens(
        n=min(32, engine.enumerator.size), rng=random.Random(seed)
    )
    if not fens:
        raise RuntimeError("Native belief pool is empty after a successful search")
    risks, wins = [], []
    for move in allowed:
        fatal = won = 0
        for fen in fens:
            board = FowBoard(fen)
            board.push(move)
            own, enemy = board.king(view.perspective), board.king(not view.perspective)
            danger = own is None or board.is_attacked_by(not view.perspective, own)
            fatal += int(danger)
            won += int(not danger and enemy is None)
        risks.append(fatal / len(fens))
        wins.append(won / len(fens))
    purified = engine.last_purified.strategy if engine.last_purified else {}
    baseline = float(values.get(chosen, 0.0))
    features = []
    for move, risk, win in zip(allowed, risks, wins):
        value = float(values.get(move, 0.0))
        start = move.from_square if view.perspective else move.from_square ^ 56
        end = move.to_square if view.perspective else move.to_square ^ 56
        features.append(
            [
                value,
                float(move not in values),
                value - baseline,
                float(solution.strategy_at_root.get(move, 0.0)),
                float(purified.get(move, 0.0)),
                risk,
                win,
                float(move == chosen),
                math.log1p(engine.enumerator.size) / 14,
                math.log1p(solution.iterations) / 10,
                math.log1p(solution.n_roots) / 5,
                chess.square_file(start) / 7,
                chess.square_rank(start) / 7,
                chess.square_file(end) / 7,
                chess.square_rank(end) / 7,
                float(move.promotion or 0) / 6,
                learned[move] / 10,
            ]
        )
    if (
        not torch.isfinite(torch.tensor(features)).all()
        or not torch.isfinite(context).all()
    ):
        raise ValueError("Nonfinite native features")
    return dict(
        status="ok",
        native=chosen.uci(),
        candidates=[m.uci() for m in allowed],
        tokens=tokens,
        context=context[0].tolist(),
        features=features,
        iterations=solution.iterations,
        solver_roots=solution.n_roots,
        risk_worlds=len(fens),
    )


class Reranker(nn.Module):
    def __init__(self, context_size, use_history):
        super().__init__()
        self.use_history = use_history
        self.head = nn.Sequential(
            nn.Linear(len(FEATURES) + (context_size if use_history else 0), 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, native, context):
        context = torch.nn.functional.layer_norm(context, context.shape)
        if not self.use_history:
            native = native.clone()
            native[:, -1] = (
                0.0  # The control also omits the history-derived policy probability.
            )
        inputs = (
            torch.cat((native, context.expand(native.shape[0], -1)), dim=1)
            if self.use_history
            else native
        )
        # A zero residual reproduces the actual guarded native choice, including its mixing.
        # Alternatives pay a 0.02 score margin and half any deficit in native value.
        prior = -0.5 * torch.relu(-native[:, 2]) - 0.02 * (1.0 - native[:, 7])
        return prior + self.head(inputs).squeeze(1)
