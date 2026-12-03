"""Small CPU policy over boosted private histories, including underpromotions."""
import torch
from torch import nn

from starters.shared.boosted_features import (
    AUX_SIZE, MAGIC, RECORD_SIZE, TOKEN_COUNT, TURNS, move_code,
)

FORMAT = 'misty_executed_prior_v1'
ACTIONS = 73 * 64


def action_id(move, side):
    return move_code(move, side) * 64 + move.from_square


class PriorNetwork(nn.Module):
    """Encode the existing 20-turn private history without expanding 1819 planes.

    Shared byte embeddings encode each record. A small GRU reads valid records
    oldest first; stale sightings and castling rights have a separate projection.
    """
    def __init__(self, embedding=4, hidden=64):
        super().__init__()
        self.architecture = dict(embedding=embedding, hidden=hidden)
        self.embedding = nn.Embedding(256, embedding)
        self.record = nn.Sequential(nn.Linear(RECORD_SIZE * embedding, hidden), nn.ReLU())
        self.memory = nn.GRUCell(hidden, hidden)
        self.aux = nn.Sequential(nn.Linear(AUX_SIZE * embedding, hidden), nn.ReLU())
        self.policy = nn.Linear(2 * hidden, ACTIONS)

    def forward(self, tokens):
        if tokens.ndim != 2 or tokens.shape[1] != TOKEN_COUNT:
            raise ValueError('Expected a batch of boosted history tokens')
        if not torch.all(tokens[:, :2] == tokens.new_tensor(MAGIC)):
            raise ValueError('Expected boosted_v1 token header')
        raw = tokens[:, 2:2 + TURNS * RECORD_SIZE].reshape(-1, TURNS, RECORD_SIZE)
        records = self.record(self.embedding(raw.long()).flatten(2))
        memory = records.new_zeros(len(tokens), self.memory.hidden_size)
        for index in reversed(range(TURNS)):
            updated = self.memory(records[:, index], memory)
            memory = torch.where(raw[:, index, 72:73].bool(), updated, memory)
        aux = self.aux(self.embedding(tokens[:, -AUX_SIZE:].long()).flatten(1))
        return self.policy(torch.cat((memory, aux), 1))
