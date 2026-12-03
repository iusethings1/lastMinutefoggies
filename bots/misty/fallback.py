"""Keep best320's legal observation history ready if Misty exhausts its belief."""

from pathlib import Path
import sys

import chess
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rl.policy import PolicyAgent, load_policy
from starters.shared.boosted_features import boosted_planes


class Best320Fallback(PolicyAgent):
    def __init__(self, checkpoint, seed):
        torch.set_num_threads(1)
        model, metadata = load_policy(checkpoint)
        if not model.boosted or metadata["update"] != 320 or hasattr(model, "memory"):
            raise ValueError("Expected the frozen boosted best320 checkpoint")
        super().__init__(model.requires_grad_(False), 0.9)
        self.rng = torch.Generator().manual_seed(seed)
        with torch.inference_mode():
            model(torch.zeros(1, model.input_channels, 8, 8))

    def record_move(self, move):
        self.tracker.record_move(move)
        self.boosted_history.record_move(move)

    @torch.inference_mode()
    def act(self, remaining):
        moves = [
            m for m in self.tracker.legal_moves() if m.promotion in (None, chess.QUEEN)
        ]
        if not moves:
            raise RuntimeError("No best320 candidates")
        actions = [m.from_square * 64 + m.to_square for m in moves]
        tokens = self.boosted_history.encoded_tokens(self.tracker.rights)
        logits = self.model(boosted_planes(torch.tensor([tokens], dtype=torch.uint8)))[
            0
        ][0]
        probabilities = (logits[actions].double() / self.temperature).softmax(0)
        move = moves[int(torch.multinomial(probabilities, 1, generator=self.rng))]
        self.record_move(move)
        return move
