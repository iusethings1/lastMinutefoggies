"""Opponent policies built from a hypothetical player's private information.

Callables return scores in the supplied move order. CompatibleBelief adds the
uniform support floor; models here never condition on the incoming observation.
"""
from collections import OrderedDict
from dataclasses import dataclass

import chess

from referee import FowBoard, fow_moves, observation
from starters.shared.moves import ObservationTracker, candidates


@dataclass(frozen=True)
class PrivateHistory:
    side: bool
    views: tuple
    own_moves: tuple  # One entry per completed ply; opponent moves are None.
    tokens: tuple
    moves: tuple


def reconstruct_opponent(history):
    """Replay the path as a referee, exposing only the mover's private inputs.

    The hidden board is used solely to generate observations. Neither the
    teacher nor the student receives it or the opponent's hidden move identities.
    """
    from starters.shared.boosted_features import BoostedHistory

    side = len(history) % 2 == 0
    board = FowBoard()
    tracker, encoded = ObservationTracker(side), BoostedHistory(side)
    views, own_moves = [], []
    for ply in range(len(history) + 1):
        view = observation(board, side)
        views.append(view)
        tracker.observe(view)
        encoded.observe(view, ply)
        if ply == len(history):
            break
        move = chess.Move.from_uci(history[ply])
        if move not in fow_moves(board):
            raise ValueError('Hypothetical history contains an unavailable move')
        ours = board.turn == side
        own_moves.append(move if ours else None)
        if ours:
            tracker.record_move(move)
            encoded.record_move(move)
        board.push(move)
    moves = candidates(tracker.current, side, tracker.rights, tracker.previous,
                       apply_king_safety=False)[1]
    return PrivateHistory(side, tuple(views), tuple(own_moves),
                          tuple(encoded.encoded_tokens(tracker.rights)), tuple(moves))


class CachedPrior:
    """Bounded cache keyed by private inputs, including all promotion choices."""
    def __init__(self, cache_size=512):
        if cache_size < 0:
            raise ValueError('cache_size must be nonnegative')
        self.cache_size = cache_size
        self.cache = OrderedDict()

    def __call__(self, history, moves):
        context = reconstruct_opponent(history)
        moves = tuple(moves)
        if len(set(moves)) != len(moves) or set(moves) != set(context.moves):
            raise ValueError('Prior requires the complete observation-available move set')
        # Same private observations and own actions => same model input, even
        # when a different hidden path produced them. No hidden-state cache key.
        key = (context.side, context.views, context.own_moves)
        if key in self.cache:
            self.cache.move_to_end(key)
            scores = self.cache[key]
        else:
            scores = dict(zip(context.moves, self.predict(context)))
            if self.cache_size:
                self.cache[key] = scores
                if len(self.cache) > self.cache_size:
                    self.cache.popitem(last=False)
        return [scores[move] for move in moves]


class MistyTeacherPrior(CachedPrior):
    """Expensive reference: frequencies of Misty's final guarded pick_move.

    Rebuild Misty's observation state for each seed, like the causal teacher
    collector. Earlier own moves are forced evidence, not rerun searches. This
    models a fresh solve from that information, rather than solver carryover
    from a particular live instance. Native belief exhaustion propagates to the
    caller; it must not become a fabricated teacher target.
    """
    def __init__(self, *, profile='v1.6', seeds=(2442311, 2442313),
                 iterations=768, belief_cap=500_000, cache_size=512):
        super().__init__(cache_size)
        if not seeds or iterations < 1 or belief_cap < 1:
            raise ValueError('Teacher needs seeds and positive compute budgets')
        self.profile, self.seeds = profile, tuple(seeds)
        self.iterations, self.belief_cap = iterations, belief_cap

    def predict(self, context):
        from bots.misty.arena import PROFILES, PerspectiveView, misty_observation

        counts = dict.fromkeys(context.moves, 0.)
        for seed in self.seeds:
            strategy = PROFILES[self.profile].build_strategy(
                seed=seed, time_budget_seconds=None, p_max_size=self.belief_cap,
                iterations=self.iterations, capture_telemetry=False)
            try:
                strategy.reset(context.side)
                previous = last_move = None
                for ply, view in enumerate(context.views):
                    if ply:
                        own_move = context.own_moves[ply - 1]
                        obs = misty_observation(view, previous, context.side,
                                                own_move is None, last_move)
                        if own_move is None:
                            strategy.observe_opp_move(obs)
                        else:
                            strategy.observe_own_move(own_move, obs)
                    if ply < len(context.own_moves) and context.own_moves[ply] is not None:
                        last_move = context.own_moves[ply]
                    previous = view
                obs = misty_observation(context.views[-1], None, context.side, False, None)
                chosen = strategy.pick_move(PerspectiveView(
                    context.side, list(context.moves), obs.visibility_mask,
                    obs.visible_pieces, 180_000, 2000))
                if chosen not in counts:
                    raise ValueError('Misty chose an observation-unavailable move')
                counts[chosen] += 1 / len(self.seeds)
            finally:
                strategy.close()
        return list(counts.values())


class MistyStudentPrior(CachedPrior):
    """Fast, frozen executed-choice student; requires a trained checkpoint."""
    def __init__(self, checkpoint, *, cache_size=512):
        import torch
        from search.prior_network import PriorNetwork, FORMAT

        super().__init__(cache_size)
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if saved.get('format') != FORMAT:
            raise ValueError('Expected a Misty executed-choice prior checkpoint')
        self.model = PriorNetwork(**saved['architecture']).eval().requires_grad_(False)
        self.model.load_state_dict(saved['state_dict'])
        self.metadata = {k: v for k, v in saved.items() if k != 'state_dict'}

    def predict(self, context):
        import torch
        from search.prior_network import action_id

        with torch.inference_mode():
            logits = self.model(torch.tensor([context.tokens], dtype=torch.uint8))[0]
            ids = [action_id(move, context.side) for move in context.moves]
            return logits[ids].double().softmax(0).tolist()
