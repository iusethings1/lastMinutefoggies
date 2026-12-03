"""Regression checks for conditional PPO probabilities and encoder fine-tuning."""

import copy
from argparse import Namespace
from pathlib import Path
import tempfile
import time
import unittest

import torch
from torch import nn

from bots.misty.features import FEATURES
from referee import FowBoard, observation
from rl.misty_model import MistyController, candidate_tensor
from rl.misty_ppo import optimizer_for, update
from rl.misty_train import collect
from experiments.common import digest
from starters.shared.boosted_features import BoostedHistory, CHANNELS


class InitialPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(CHANNELS, 4, 1), nn.BatchNorm2d(4),
                                     nn.Dropout(.5), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.policy = nn.Linear(4, 4096)


class ControllerTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(19)
        history = BoostedHistory(True)
        history.observe(observation(FowBoard(), True), 0)
        self.tokens = history.encoded_tokens(3)
        self.features = [[0.] * len(FEATURES) for _ in range(2)]
        self.features[0][0], self.features[1][0] = -.8, .9
        self.features[0][7] = 1.
        self.features[1][2] = 1.7
        self.initial = InitialPolicy().eval()
        self.model = MistyController(self.initial).eval()

    def test_initial_policy_preserves_native_preference_and_mask(self):
        native, mask = candidate_tensor(self.features)
        distribution, value = self.model(torch.tensor([self.tokens], dtype=torch.uint8), native[None], mask[None])
        self.assertAlmostEqual(float(distribution.probs[0, 0].detach()), .99, places=6)
        self.assertEqual(distribution.probs[0, 2:].tolist(), [0., 0.])
        self.assertEqual(float(value.detach()[0]), 0.)
        self.assertTrue(all(p.requires_grad for p in self.model.encoder.parameters()))

    def test_finetuning_does_not_mutate_frozen_proposer(self):
        previous = copy.deepcopy(self.initial.state_dict())
        with torch.no_grad():
            next(self.model.encoder.parameters()).add_(.1)
        for name, value in self.initial.state_dict().items():
            self.assertTrue(torch.equal(value, previous[name]))

    def test_ppo_reconstructs_probabilities_updates_encoder_and_keeps_buffers(self):
        native, mask = candidate_tensor(self.features)
        games = []
        for action, result in ((0, '1-0'), (1, '0-1'), (0, '1-0'), (1, '0-1')):
            with torch.no_grad():
                distribution, value = self.model(torch.tensor([self.tokens], dtype=torch.uint8), native[None], mask[None])
                logp = float(distribution.log_prob(torch.tensor([action]))[0])
            games.append(dict(side='white', replay=dict(result=result), transitions=[dict(
                tokens=self.tokens, features=self.features, action=action,
                log_probability=logp, value=float(value[0]))]))
        buffers = copy.deepcopy(dict(self.model.named_buffers()))
        report = update(self.model, optimizer_for(self.model), games, minibatch=2)
        self.assertLess(report['logp_reconstruction_max_error'], 1e-5)
        self.assertGreater(report['parameter_update_l2']['encoder'], 0.)
        self.assertGreater(report['parameter_update_l2']['policy'], 0.)
        self.assertFalse(self.model.training)
        for name, value in self.model.named_buffers():
            self.assertTrue(torch.equal(value, buffers[name]))

    def test_invalid_candidate_list_is_rejected(self):
        with self.assertRaises(ValueError):
            candidate_tensor(self.features[:1])
        invalid = copy.deepcopy(self.features)
        invalid[0][7] = 0.
        with self.assertRaises(ValueError):
            candidate_tensor(invalid)

    def test_partial_phase_resumes_cached_games_and_detects_corruption(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            actor = output / 'actor.pt'
            actor.write_bytes(b'identity fixture')
            directory = output / 'rounds/eval-0000'
            directory.mkdir(parents=True)
            args = Namespace(output=output, seed=19119, workers=1, game_margin=100.)
            state = dict(update=0)
            args.updates = 1

            def cached(index):
                identity = dict(phase='eval', number=0, index=index, seed=81000000000 + args.seed,
                                side='white' if index == 0 else 'black', actor_sha256=digest(actor))
                torch.save(dict(identity=identity), directory / f'{index:04d}.pt')

            cached(0)
            result = collect(args, state, 'eval', 0, actor, 2, time.monotonic() + 1)
            self.assertIsNone(result)
            self.assertFalse((directory / 'complete.json').exists())
            first_hash = digest(directory / '0000.pt')
            cached(1)
            result = collect(args, state, 'eval', 0, actor, 2, time.monotonic() + 1)
            self.assertEqual(len(result), 2)
            self.assertEqual(digest(directory / '0000.pt'), first_hash)
            # A changed completed artifact must never silently refresh its checksum.
            with (directory / '0000.pt').open('ab') as file:
                file.write(b'changed')
            with self.assertRaises(ValueError):
                collect(args, state, 'eval', 0, actor, 2, time.monotonic() + 1)


if __name__ == '__main__':
    unittest.main()
