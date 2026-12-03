"""Frozen actor identities and reusable action-risk head architecture."""

from pathlib import Path


import torch


from torch import nn


ROOT = Path(__file__).resolve().parents[2]


DATA = ROOT / "out/experiments/king-risk-data-20261111"


ACTOR = (
    ROOT
    / "out/experiments/top-eleven-policies-round-robin-5400-20261107/snapshots/06.pt"
)


ACTOR_HASH = "c7177b79558e202e3a0663648b138f87679912a96b397482ac3a6824d629e601"


class RiskHead(nn.Module):
    def __init__(self, feature_dim, spatial):
        super().__init__()
        self.origin = nn.Embedding(64, 16)
        self.destination = nn.Embedding(64, 16)
        self.spatial = (
            nn.Sequential(
                nn.Conv2d(33, 32, 3, padding=1),
                nn.SiLU(),
                nn.Conv2d(32, 32, 3, padding=1),
                nn.SiLU(),
            )
            if spatial
            else None
        )
        self.out = nn.Sequential(
            nn.Linear(feature_dim + 32 + (96 if spatial else 0), 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )

    def forward(self, features, boards, rows, actions):
        origin, dest = actions // 64, actions % 64
        pieces = [features[rows], self.origin(origin), self.destination(dest)]
        if self.spatial is not None:
            maps = self.spatial(boards).flatten(2).transpose(1, 2)
            pieces.extend([maps[rows, origin], maps[rows, dest], maps.mean(1)[rows]])
        return self.out(torch.cat(pieces, dim=1)).squeeze(1)
