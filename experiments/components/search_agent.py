"""History-aware search agent with an optional Misty opponent prior."""

import time


import chess


import numpy as np


import torch


from referee import BotFailure


from search.belief import TrackingStopped


from search.recovering_belief import RecoveringBelief


from search.root_update import kl_reweight


from search.two_ply import estimate


from starters.shared.boosted_features import boosted_planes


from experiments.components.policy_agent import Agent


from experiments.components.recurrent_agent import RecurrentAgent


DEADLINE = 0.15


CAP, ARCHIVE, EXPANSIONS = 64, 256, 4000


class SearchAgent(Agent):
    def __init__(
        self,
        model,
        seed,
        mode,
        belief=None,
        *,
        lookahead=estimate,
        opponent_prior=None,
        prior_uniform=0.05,
        search_budget=None,
    ):
        super().__init__(model, 0.9, seed)
        self.mode = mode
        self.lookahead = lookahead
        self.opponent_prior = opponent_prior
        self.prior_uniform = prior_uniform
        self.search_budget = DEADLINE if search_budget is None else float(search_budget)
        if not 0 < self.search_budget < float("inf"):
            raise ValueError("Search budget must be finite and positive")
        self.guide = RecurrentAgent(belief, 0) if belief is not None else None
        self.seed = seed
        self.search_rng = np.random.default_rng(seed ^ 0x19E3)
        self.pending = []
        self.events = []
        self.failure = None

    def reset(self, side, base, increment):
        super().reset(side, base, increment)
        self.side = side
        self.particles = RecoveringBelief(
            side,
            cap=CAP,
            archive_cap=ARCHIVE,
            archive_depth=4,
            max_expansions=EXPANSIONS,
            seed=self.seed ^ 0x51A,
            resampling=self.mode,
            opponent_prior=self.opponent_prior,
            prior_uniform=self.prior_uniform,
        )
        if self.guide is not None:
            self.guide.reset(side, base, increment)

    def observe(self, view, ply):
        super().observe(view, ply)
        if self.failure is None:
            self.pending.append((view, ply))

    @torch.inference_mode()
    def act(self, remaining):
        start = time.monotonic()
        deadline = start + min(self.search_budget, max(0.0, remaining - 5.0))
        moves = [
            m for m in self.tracker.legal_moves() if m.promotion in (None, chess.QUEEN)
        ]
        if not moves:
            raise BotFailure("No legal candidate")
        root = self.boosted_history.encoded_tokens(self.tracker.rights)
        logits = self.model(boosted_planes(torch.tensor([root], dtype=torch.uint8)))[0][
            0
        ]
        ids = [m.from_square * 64 + m.to_square for m in moves]
        prior = (logits[ids].double() / self.temperature).softmax(0).numpy()
        selected = prior
        info = None
        status = "inactive"
        if self.failure is None:
            status = "searched"
            try:
                for view, ply in self.pending:
                    if time.monotonic() >= deadline:
                        raise TrackingStopped("deadline")
                    king = None
                    if self.guide is not None:
                        self.guide.observe(view, ply)
                        king = self.guide.model.maps[7].flatten().tolist()
                    self.particles.observe(
                        view, ply, deadline=deadline, king_prior=king
                    )
            except TrackingStopped as e:
                self.failure = str(e)
                status = "tracker_stopped"
            if self.failure is None:
                best = np.argsort(-prior)[:4]
                try:
                    values = self.lookahead(
                        self.model,
                        self.particles.states,
                        [moves[i] for i in best],
                        root,
                        self.search_rng,
                        deadline,
                        temperature=self.temperature,
                    )
                    utilities = np.zeros(len(moves))
                    utilities[best] = values
                    evaluated = np.zeros(len(moves), dtype=bool)
                    evaluated[best] = True
                    selected, info = kl_reweight(
                        prior, utilities, 0.05, evaluated, max_inverse_temperature=4
                    )
                except TimeoutError:
                    status = "search_timeout"
        self.pending.clear()
        move = moves[
            int(torch.multinomial(torch.from_numpy(selected), 1, generator=self.rng))
        ]
        if self.failure is None:
            self.particles.record_move(move)
            if self.guide is not None:
                self.guide.history.record_move(move)
                self.guide.tracker.record_move(move)
        self.boosted_history.record_move(move)
        self.tracker.record_move(move)
        self.seconds.append(time.monotonic() - start)
        self.events.append(
            dict(
                status=status, kl=info["kl"] if info else 0.0, seconds=self.seconds[-1]
            )
        )
        return move.uci()
