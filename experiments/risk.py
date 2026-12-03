"""Frozen action-risk ensemble shared by fitting and evaluation recipes."""

import torch
from torch import nn
from experiments.common import ROOT

VALIDATION = ROOT / "out/experiments/king-risk-head-20261111/fresh-replays"


class RiskEnsemble(nn.Module):
    def __init__(self, heads):
        super().__init__()
        self.heads = nn.ModuleList(heads)

    def forward(self, *args):
        mean_risk = torch.stack([head(*args).sigmoid() for head in self.heads]).mean(0)
        return torch.logit(mean_risk, eps=1e-7)
