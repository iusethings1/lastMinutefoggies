"""Observation-only recurrent agent for frozen belief policies."""

import time


import torch


from torch.nn import functional as F


from referee import BotFailure


from starters.shared.boosted_features import SYMBOLS, BoostedHistory


from starters.shared.moves import ObservationTracker


from starters.shared.boosted_features import move_code


def move_index(move, side):
    return move.from_square * 73 + move_code(move, side)


class RecurrentAgent:
    def __init__(self, model, seed, temperature=0.9):
        self.model = model
        self.rng = torch.Generator().manual_seed(seed)
        self.temperature = temperature
        self.seconds = []
        self.pending_seconds = 0.0

    def reset(self, side, base, increment):
        self.side = side
        self.state = None
        self.logits = None
        self.tracker = ObservationTracker(side)
        self.history = BoostedHistory(side)

    @torch.inference_mode()
    def observe(self, view, ply):
        start = time.perf_counter()
        self.tracker.observe(view)
        self.history.observe(view, ply)
        aux = self.history.aux(self.tracker.rights)
        now = F.one_hot(torch.tensor([SYMBOLS.index(c) for c in view]), 14).T
        last = F.one_hot(torch.tensor(aux[2:66]), 14).T
        age = torch.tensor(aux[66:]).clamp_max(254).reshape(1, 64) / 254
        previous = F.one_hot(
            torch.tensor(
                [self.history.previous_move[0], self.history.previous_move[2]]
            ),
            65,
        )[:, :64]
        flags = torch.tensor(
            [int(self.side), int((ply % 2 == 0) == self.side), *aux[:2]]
        )[:, None].expand(-1, 64)
        inputs = (
            torch.cat([now, last, age, previous, flags]).reshape(1, 1, 35, 8, 8).float()
        )
        policy, _, _, self.state = self.model(inputs, self.state)
        self.logits = policy[0, 0]
        self.pending_seconds += time.perf_counter() - start

    @torch.inference_mode()
    def act(self, remaining):
        start = time.perf_counter()
        moves = self.tracker.legal_moves()
        if not moves:
            raise BotFailure("No observation-based candidates")
        indices = [move_index(move, self.side) for move in moves]
        probabilities = (self.logits[indices].double() / self.temperature).softmax(0)
        move = moves[int(torch.multinomial(probabilities, 1, generator=self.rng))]
        self.history.record_move(move)
        self.tracker.record_move(move)
        self.seconds.append(self.pending_seconds + time.perf_counter() - start)
        self.pending_seconds = 0.0
        return move.uci()

    def close(self):
        pass
