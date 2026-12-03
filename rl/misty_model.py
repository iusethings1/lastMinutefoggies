"""Trainable best320 encoder and conditional native-Misty intervention policy."""

import copy
import math

import torch
from torch import nn
from torch.distributions import Categorical

from bots.misty.features import FEATURES
from rl.policy import load_policy
from starters.shared.boosted_features import boosted_planes

FORMAT = 'misty_intervention_ppo_v1'
MAX_CANDIDATES = 4
INITIAL_ACCEPT = .99


class MistyController(nn.Module):
    def __init__(self, initial_policy):
        super().__init__()
        self.encoder = copy.deepcopy(initial_policy.encoder)
        width = initial_policy.policy.in_features
        self.policy = nn.Sequential(nn.Linear(width + len(FEATURES), 128), nn.SiLU(), nn.Linear(128, 1))
        self.value = nn.Sequential(nn.Linear(width + len(FEATURES), 128), nn.SiLU(), nn.Linear(128, 1))
        nn.init.zeros_(self.policy[-1].weight)
        nn.init.zeros_(self.policy[-1].bias)
        nn.init.zeros_(self.value[-1].weight)
        nn.init.zeros_(self.value[-1].bias)
        self.eval()

    def forward(self, tokens, native, mask):
        device = next(self.parameters()).device
        tokens, native, mask = tokens.to(device), native.to(device), mask.to(device)
        context = self.encoder(boosted_planes(tokens))
        context = torch.nn.functional.layer_norm(context, (context.shape[-1],))
        joined = torch.cat((context[:, None].expand(-1, native.shape[1], -1), native), dim=2)
        correction = self.policy(joined).squeeze(-1)
        alternative_count = (mask.sum(1) - 1).clamp_min(1)
        prior = torch.full_like(correction, math.log(1 - INITIAL_ACCEPT))
        prior -= alternative_count.log()[:, None]
        prior[:, 0] = math.log(INITIAL_ACCEPT)
        distribution = Categorical(logits=(prior + correction).masked_fill(~mask, -torch.inf))
        value = self.value(torch.cat((context, native[:, 0]), dim=1)).squeeze(1)
        return distribution, value


def build(initial):
    policy, metadata = load_policy(initial)
    if metadata['update'] != 320 or not policy.boosted or hasattr(policy, 'memory'):
        raise ValueError('Expected frozen feedforward boosted best320')
    return MistyController(policy)


def load(path, initial):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if saved['format'] != FORMAT or saved['features'] != list(FEATURES):
        raise ValueError('Controller checkpoint format changed')
    with torch.random.fork_rng(devices=[]):
        model = build(initial)
    model.load_state_dict(saved['model'])
    return model.eval(), saved


def payload(model, update):
    return dict(format=FORMAT, features=list(FEATURES), update=update,
                model={name: value.detach().cpu().clone() for name, value in model.state_dict().items()})


def candidate_tensor(features):
    if not 2 <= len(features) <= MAX_CANDIDATES:
        raise ValueError('Expected two to four guarded candidates')
    native = torch.zeros(MAX_CANDIDATES, len(FEATURES))
    mask = torch.zeros(MAX_CANDIDATES, dtype=torch.bool)
    native[:len(features)] = torch.tensor(features, dtype=torch.float32)
    mask[:len(features)] = True
    if not torch.isfinite(native).all() or native[0, 7] != 1:
        raise ValueError('Invalid native candidate features')
    return native, mask
