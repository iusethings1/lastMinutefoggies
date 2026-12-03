"""Bayes updates, causal inputs, recovery and promotion coverage for priors."""
import math
import tempfile
from pathlib import Path
import time
import unittest
from unittest.mock import patch

import chess
import torch

from referee import FowBoard, fow_moves, observation
from search.belief import CompatibleBelief, TrackingStopped
from search.opponent_prior import CachedPrior, MistyStudentPrior, reconstruct_opponent
from search.prior_network import FORMAT, PriorNetwork, action_id
from search.recovering_belief import RecoveringBelief


class OpponentPriorTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_posterior_uses_prior_before_conditioning(self):
        calls = []

        def prior(history, moves):
            calls.append((history, moves))
            return [float(m.uci() == 'e2e4') for m in moves]

        tracker = CompatibleBelief(False, max_states=None, opponent_prior=prior, prior_uniform=.2)
        board = FowBoard()
        tracker.observe(observation(board, False), 0)
        board.push_uci('e2e4')
        event = tracker.observe(observation(board, False), 1)
        self.assertTrue(tracker.keep_histories)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], ())
        self.assertEqual(set(calls[0][1]), set(fow_moves(FowBoard())))
        self.assertEqual(len(tracker.states), 20)
        self.assertAlmostEqual(event['observation_likelihood'], 1.)
        for state in tracker.states:
            self.assertAlmostEqual(state.weight, .81 if state.history == ('e2e4',) else .01)
        tracker.record_move('d7d5')
        board.push_uci('d7d5')
        event = tracker.observe(observation(board, False), 2)
        self.assertAlmostEqual(event['observation_likelihood'], .81)
        self.assertEqual(len(tracker.states), 1)
        self.assertEqual(tracker.states[0].history, ('e2e4', 'd7d5'))
        self.assertEqual(len(calls), 1)

    def test_own_move_is_executed_evidence(self):
        def forbidden(*args):
            self.fail('Opponent model was queried on our executed move')

        tracker = CompatibleBelief(True, opponent_prior=forbidden)
        board = FowBoard()
        tracker.observe(observation(board, True), 0)
        tracker.record_move('e2e4')
        board.push_uci('e2e4')
        tracker.observe(observation(board, True), 1)
        self.assertEqual(tracker.states[0].history, ('e2e4',))
        self.assertEqual(tracker.states[0].weight, 1.)

    def test_invalid_prior_and_large_scores(self):
        moves = fow_moves(FowBoard())
        for scores in ([1.], [0.] * 20, [-1.] * 20, [math.nan] * 20, [math.inf] * 20):
            tracker = CompatibleBelief(False, opponent_prior=lambda *args: scores)
            with self.assertRaises(ValueError):
                tracker._opponent_probabilities((), moves, None)
        tracker = CompatibleBelief(False, opponent_prior=lambda h, m: [1e308] * len(m))
        self.assertAlmostEqual(sum(tracker._opponent_probabilities((), moves, None)), 1.)
        with self.assertRaises(ValueError):
            CompatibleBelief(False, prior_uniform=0)

    def test_uniform_compatibility(self):
        board = FowBoard()
        trackers = [CompatibleBelief(False, max_states=None, keep_histories=True),
                    CompatibleBelief(False, max_states=None, opponent_prior=lambda h, m: [1.] * len(m))]
        for ply, uci in enumerate(('e2e4', 'd7d5', 'e4d5', 'd8d5')):
            for tracker in trackers:
                tracker.observe(observation(board, False), ply)
                if board.turn is False:
                    tracker.record_move(uci)
            board.push_uci(uci)
        self.assertEqual([(s.history, s.weight) for s in trackers[0].states],
                         [(s.history, s.weight) for s in trackers[1].states])

    def test_deadline_after_model_never_commits_partial_posterior(self):
        deadline = time.monotonic() + 100

        def prior(history, moves):
            clock = patch('search.belief.time.monotonic', return_value=deadline + 1)
            clock.start()
            self.addCleanup(clock.stop)
            return [1.] * len(moves)

        tracker = CompatibleBelief(False, opponent_prior=prior)
        board = FowBoard()
        tracker.observe(observation(board, False), 0)
        board.push_uci('e2e4')
        with self.assertRaisesRegex(TrackingStopped, 'deadline'):
            tracker.observe(observation(board, False), 1, deadline=deadline)
        self.assertEqual(tracker.states, [])

    def test_identical_private_inputs_share_cache(self):
        class Prior(CachedPrior):
            calls = 0

            def predict(self, context):
                self.calls += 1
                return list(range(1, len(context.moves) + 1))

        prior = Prior(cache_size=1)
        first, second = (reconstruct_opponent((m,)) for m in ('e2e3', 'e2e4'))
        self.assertEqual(first.views, second.views)
        self.assertEqual(first.own_moves, second.own_moves)
        self.assertEqual(first.tokens, second.tokens)
        scores = prior(('e2e3',), first.moves)
        self.assertEqual(prior(('e2e4',), tuple(reversed(second.moves))), list(reversed(scores)))
        self.assertEqual(prior.calls, 1)

    def test_same_board_different_private_histories(self):
        paths = [('g1f3', 'g8f6', 'b1c3', 'b8c6'),
                 ('b1c3', 'b8c6', 'g1f3', 'g8f6')]
        boards = []
        for path in paths:
            board = FowBoard()
            for move in path:
                board.push_uci(move)
            boards.append(board)
        self.assertEqual(boards[0].fen(), boards[1].fen())
        contexts = [reconstruct_opponent(path) for path in paths]
        self.assertNotEqual(contexts[0].views, contexts[1].views)
        self.assertNotEqual(contexts[0].tokens, contexts[1].tokens)

    def test_equal_rule_states_keep_distinct_paths(self):
        from collections import Counter
        from referee import position_key
        from search.belief import BeliefState

        paths = [('g1f3', 'g8f6', 'b1c3', 'b8c6'),
                 ('b1c3', 'b8c6', 'g1f3', 'g8f6')]
        board = FowBoard()
        for uci in paths[0]:
            board.push_uci(uci)
        tracker = CompatibleBelief(False, max_states=None,
                                   opponent_prior=lambda h, m: [1.] * len(m))
        tracker.ply = 4
        tracker.tracker.observe(observation(board, False))
        counts = Counter({position_key(board): 1})
        tracker.states = [BeliefState(board.copy(), counts.copy(), .5, path) for path in paths]
        board.push_uci('a2a3')
        tracker.observe(observation(board, False), 5)
        self.assertEqual({s.history[:4] for s in tracker.states}, set(paths))
        self.assertEqual(len(tracker.states), len({s.history for s in tracker.states}))

    def test_recovery_preserves_model(self):
        prior = lambda h, m: [1.] * len(m)
        tracker = RecoveringBelief(False, cap=1, archive_cap=64, seed=0, opponent_prior=prior)
        board = FowBoard()
        tracker.observe(observation(board, False), 0)
        board.push_uci('e2e4')
        tracker.observe(observation(board, False), 1)
        self.assertNotEqual(tracker.states[0].history, ('e2e4',))
        tracker.record_move('d7d5')
        board.push_uci('d7d5')
        event = tracker.observe(observation(board, False), 2)
        self.assertTrue(event['recovered'])
        self.assertIs(tracker.core.opponent_prior, prior)
        self.assertEqual(tracker.core.prior_uniform, .05)

    def test_promotion_ids_and_checkpoint_inference(self):
        for side, prefix in ((True, 'a7a8'), (False, 'a2a1')):
            self.assertEqual(len({action_id(chess.Move.from_uci(prefix + p), side)
                                  for p in 'qrbn'}), 4)
        model = PriorNetwork()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'prior.pt'
            torch.save(dict(format=FORMAT, architecture=model.architecture,
                            state_dict=model.state_dict()), path)
            prior = MistyStudentPrior(path)
            context = reconstruct_opponent(())
            scores = prior((), context.moves)
            self.assertEqual(len(scores), 20)
            self.assertTrue(all(p > 0 for p in scores))
            self.assertAlmostEqual(sum(scores), 1.)


if __name__ == '__main__':
    unittest.main()
