"""Play a trained feedforward or recurrent policy using the arena protocol."""
import sys
import math

import chess
import torch

from model import create_policy, encode, ObservationHistory, BoostedHistory, boosted_planes
from moves import OBSERVATION_CHARACTERS, ObservationTracker

TEMPERATURE = 0.9


def load_policy(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = create_policy(checkpoint["kind"], checkpoint.get("activation", "relu"),
                          checkpoint.get("negative_slope", 0.01),
                          **checkpoint.get("model_config", {}))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    model.recurrent = checkpoint["kind"] == "recurrent"
    # PPO exports retain the exact sampling temperature used for rollouts.
    # Historical imitation policies keep the requested 0.9 behavior.
    model.temperature = float(checkpoint.get('inference_temperature', TEMPERATURE))
    if not math.isfinite(model.temperature) or model.temperature <= 0:
        raise ValueError('Checkpoint sampling temperature must be positive and finite')
    return model


def load_policies(checkpoint, alternate_checkpoint=None):
    model = load_policy(checkpoint)
    if alternate_checkpoint is None:
        return model, None
    alternate = load_policy(alternate_checkpoint)
    if (model.recurrent or alternate.recurrent or not model.boosted or not alternate.boosted
            or model.temperature != alternate.temperature):
        raise ValueError('Policy blends require two feedforward boosted checkpoints at the same temperature')
    return model, alternate


def main(checkpoint, alternate_checkpoint=None):
    if sys.stdin.readline().strip() != "fow":
        return
    color, _, _ = sys.stdin.readline().split()
    # Games run on CPU; avoid thread-pool overhead for a single small position.
    torch.set_num_threads(1)
    model, alternate = load_policies(checkpoint, alternate_checkpoint)
    tracker = ObservationTracker(color == "w")
    history = ObservationHistory(getattr(model, 'history_frames', 1))
    boosted_history = BoostedHistory(color == 'w') if getattr(model, 'boosted', False) else None
    observation_ply = 0
    hidden = logits = None
    with torch.inference_mode():
        model(torch.zeros(1, getattr(model, 'input_channels', 14), 8, 8))
        if alternate is not None:
            alternate(torch.zeros(1, alternate.input_channels, 8, 8))
        print("ready", flush=True)
        for raw in sys.stdin:
            line = raw.strip()
            if len(line) == 64 and set(line) <= OBSERVATION_CHARACTERS:
                tracker.observe(line)
                history.observe(line)
                if boosted_history is not None:
                    boosted_history.observe(line, observation_ply)
                observation_ply += 1
                if model.recurrent:
                    logits, hidden = model(encode(line).unsqueeze(0), hidden)
                continue
            float(line)  # Only respond after receiving the clock prompt.
            moves = tracker.legal_moves()
            if not moves:
                return
            # The training target merges promotion types; prefer queen promotion.
            moves = [move for move in moves if move.promotion in (None, chess.QUEEN)]
            if not model.recurrent:
                if boosted_history is not None:
                    tokens = torch.tensor([boosted_history.encoded_tokens(tracker.rights)], dtype=torch.uint8)
                    inputs = boosted_planes(tokens)
                    logits, _, _ = model(inputs)
                else:
                    logits, _, _ = model(encode(history.encoded_view()).unsqueeze(0))
            indices = [move.from_square * 64 + move.to_square for move in moves]
            # Normalize only legal candidates; each new process gets fresh RNG state.
            if alternate is None:
                probabilities = torch.softmax(logits[0, indices] / model.temperature, dim=0)
            else:
                partner, _, _ = alternate(inputs)
                prior = (logits[0, indices].double() / model.temperature).softmax(0)
                other = (partner[0, indices].double() / model.temperature).softmax(0)
                probabilities = .5 * prior + .5 * other
            move = moves[torch.multinomial(probabilities, num_samples=1).item()]
            if boosted_history is not None:
                boosted_history.record_move(move)
            tracker.record_move(move)
            print("move " + move.uci(), flush=True)
