"""Seeded observation-only policy agent with an optional risk adjustment."""

import time


import chess


import torch


from referee import BotFailure


from rl.policy import PolicyAgent


from search.root_update import kl_reweight


from starters.shared.boosted_features import boosted_planes


class Agent(PolicyAgent):
    def __init__(
        self, model, temperature, seed, risk=None, mean=None, std=None, beta_cap=None
    ):
        super().__init__(model, temperature)
        self.rng = torch.Generator().manual_seed(seed)
        self.risk, self.mean, self.std = risk, mean, std
        self.beta_cap = beta_cap
        self.seconds = []
        self.divergences = []

    @torch.inference_mode()
    def act(self, remaining):
        start = time.perf_counter()
        moves = [
            m for m in self.tracker.legal_moves() if m.promotion in (None, chess.QUEEN)
        ]
        if not moves:
            raise BotFailure("No observation-based move candidates")
        actions = torch.tensor([m.from_square * 64 + m.to_square for m in moves])
        tokens = self.boosted_history.encoded_tokens(self.tracker.rights)
        x = boosted_planes(torch.tensor([tokens], dtype=torch.uint8))
        logits, _, features = self.model(x)
        probabilities = (logits[0, actions].double() / self.temperature).softmax(0)
        if self.risk is not None:
            standardized = ((features - self.mean) / self.std).clamp(-10, 10)
            board = torch.cat([x[:, :14], x[:, -19:]], dim=1)
            risks = self.risk(
                standardized, board, torch.zeros_like(actions), actions
            ).sigmoid()
            tilted, info = kl_reweight(
                probabilities.numpy(),
                -risks.numpy(),
                0.05,
                max_inverse_temperature=self.beta_cap,
            )
            self.divergences.append(info["kl"])
            probabilities = torch.from_numpy(tilted)
        move = moves[int(torch.multinomial(probabilities, 1, generator=self.rng))]
        self.boosted_history.record_move(move)
        self.tracker.record_move(move)
        self.seconds.append(time.perf_counter() - start)
        return move.uci()
