"""Opt-in actual native game/solver integration checks; wrong runtimes error."""
from dataclasses import replace
from fractions import Fraction as F
import unittest

from analysis.obscuro_commit import TimedStep, commit_last
from analysis.obscuro_kluss import HistoryForest
from analysis.obscuro_native_adapter import NativeGame, NativeGadgetSearch, _simplex
from analysis.obscuro_oracle import Chance, Decision, Terminal
from analysis.obscuro_resolve import RootGroup, SharedContinuation
from analysis.test_obscuro_maxmargin import shared
from analysis.test_obscuro_resolve import multi_history_root
from analysis.test_obscuro_reuse import snapshot


def matrix_game(matrix):
    return Decision(1, 'column', tuple((str(j), Decision(0, 'row', tuple(
        (str(i), Terminal(F(matrix[i][j]))) for i in range(len(matrix)))))
        for j in range(len(matrix[0]))))


def asymmetric():
    old = shared().snapshot
    values = {'aL': 3, 'aR': -2, 'bL': -1, 'bR': 2}
    forest = HistoryForest(tuple(replace(n, value_us=F(values[n.history]))
        if n.history in values else n for n in old.forest.nodes))
    new = snapshot(forest, dict(old.root_weights), old.policy_map())
    return SharedContinuation(new, tuple(replace(g, alternate_us=F(-1)) for g in shared().groups))


class NativeGameTests(unittest.TestCase):
    def test_uniform_shared_information_game_has_exact_zero_gap(self):
        game = NativeGame(matrix_game(((1, -1), (-1, 1))))
        game.run(10)
        self.assertEqual(game.metrics().nash_gap, 0)
        self.assertEqual(game.value(), 0)
        self.assertEqual(game.behavioral_policy()[(0, 'row')], {'0': F(1, 2), '1': F(1, 2)})
        self.assertEqual(len(game.infosets), 2)  # no hidden-column leak

    def test_asymmetric_native_last_policy_agrees_with_exact_best_responses(self):
        game = NativeGame(matrix_game(((3, -1), (-2, 2))))
        game.run(4000)
        metrics = game.metrics()
        self.assertLess(float(metrics.nash_gap), .04)
        self.assertAlmostEqual(float(metrics.value), .5, delta=.02)
        self.assertAlmostEqual(float(game.behavioral_policy()[(1, 'column')]['0']), .375, delta=.02)

    def test_interior_hidden_chance_is_not_an_optimized_player(self):
        # Same own infoset appears under hidden chance. Expected L=.2,R=-.2.
        game = NativeGame(Chance(((F(3, 5), Decision(0, 'I', (
            ('L', Terminal(1)), ('R', Terminal(-1))))),
            (F(2, 5), Decision(0, 'I', (('L', Terminal(-1)), ('R', Terminal(1))))))))
        game.run(3)
        self.assertEqual(game.behavioral_policy(), {(0, 'I'): {'L': F(1), 'R': F(0)}})
        self.assertAlmostEqual(game.value(), .2, places=12)
        self.assertEqual(game.metrics().nash_gap, 0)

    def test_reordered_action_members_share_label_identity(self):
        game = NativeGame(Chance(((F(1, 2), Decision(0, 'I', (
            ('L', Terminal(1)), ('R', Terminal(-1))))),
            (F(1, 2), Decision(0, 'I', (('R', Terminal(1)), ('L', Terminal(-1))))))))
        game.run(2)
        self.assertEqual(game.behavioral_policy()[(0, 'I')], {'L': F(1, 2), 'R': F(1, 2)})

    def test_fresh_game_optimizer_is_separate(self):
        tree = Decision(0, 'I', (('win', Terminal(1)), ('lose', Terminal(-1))))
        a = NativeGame(tree)
        a.run(2)
        b = NativeGame(tree)
        self.assertEqual(a.behavioral_policy()[(0, 'I')]['win'], 1)
        self.assertEqual(b.behavioral_policy()[(0, 'I')]['win'], F(1, 2))

    def test_explicit_initial_behavior_does_not_restore_historical_optimizer(self):
        tree = Decision(0, 'I', (('win', Terminal(1)), ('lose', Terminal(-1))))
        game = NativeGame(tree, initial_policy={(0, 'I'): {'win': F(3, 4), 'lose': F(1, 4)}})
        self.assertEqual(game.behavioral_policy()[(0, 'I')]['win'], F(3, 4))
        self.assertEqual(game.engine.visits_get(game.infosets[(0, 'I')]), 0)
        game.step()
        with self.assertRaisesRegex(ValueError, 'fresh optimizer'):
            game.initialize_policy({(0, 'I'): {'win': 1, 'lose': 0}})

    def test_invalid_probability_and_action_shape_fail_visibly(self):
        with self.assertRaises(ValueError):
            NativeGame(Chance(((F(2), Terminal(0)),)))
        with self.assertRaises(ValueError):
            NativeGame(Chance(((F(1, 2), Decision(0, 'I', (('a', Terminal(0)),))),
                               (F(1, 2), Decision(0, 'I', (('b', Terminal(0)),))))))
        for values in ((.2, .2), (-.1, 1.1), (float('nan'), 1)):
            with self.assertRaises(ValueError):
                _simplex(('a', 'b'), values)

    def test_constructed_game_cannot_forget_own_actions(self):
        hidden = Decision(0, 'forgot', (('x', Terminal(1)), ('y', Terminal(-1))))
        with self.assertRaisesRegex(ValueError, 'perfect recall'):
            NativeGame(Decision(0, 'earlier', (('left', hidden), ('right', hidden))))


class NativeGadgetTests(unittest.TestCase):
    def test_shared_continuation_and_unrelated_history_not_loaded(self):
        source = shared()
        before = source.snapshot.profile_fingerprint()
        search = NativeGadgetSearch(source)
        self.assertEqual(len(search.native.infosets), 1)
        self.assertEqual(set(search.current_policy()), {(0, 'I')})
        # Old opponent ancestor O0 is outside the rooted continuation game.
        self.assertNotIn((1, ('continuation', 1, 'O0')), search.native.infosets)
        search.run(4)
        self.assertIs(search.controller.continuation, source)
        self.assertEqual(source.snapshot.profile_fingerprint(), before)

    def test_true_root_optimizers_learn_asymmetric_maxmargin(self):
        search = NativeGadgetSearch(asymmetric())
        step = search.run(4000)
        self.assertEqual(step.transition.mode, 'maxmargin')
        self.assertEqual(step.transition.pmax, 0)
        self.assertAlmostEqual(float(dict(step.transition.maxmargin_policy)['Ja']), .375, delta=.02)
        self.assertAlmostEqual(float(step.policy.policy_map()[(0, 'I')]['L']), .5, delta=.02)
        self.assertLess(float(search.gadget_metrics('maxmargin').nash_gap), .04)
        self.assertAlmostEqual(float(search.gadget_metrics('maxmargin').value), 1.5, delta=.02)
        # Fixed adversarial root choice would not satisfy these nonuniform checks.
        self.assertEqual(step.transition.weights, step.transition.maxmargin_policy)

    def test_safe_root_uses_native_policy_and_p6_commits_it(self):
        source = shared((F(-1, 4), F(-1, 4)))
        search = NativeGadgetSearch(source)
        timed = [TimedStep(search.step(), i) for i in range(1, 11)]
        self.assertEqual(search.controller.history[-1].transition.mode, 'maxmargin')
        trace = commit_last(search.controller, source, 'I', timed,
                            budget_seconds=10, legal_actions=('L', 'R'), seed=42)
        self.assertEqual(dict(trace.raw_policy), search.current_policy()[(0, 'I')])
        self.assertEqual(dict(trace.play_policy), {'L': F(1, 2), 'R': F(1, 2)})
        self.assertEqual(trace.proposal, trace.committed)
        self.assertEqual(trace.iteration, 10)

    def test_unsafe_root_resolve_endpoint_is_learned_from_actual_values(self):
        search = NativeGadgetSearch(shared((2, 2)))
        step = search.run(3)
        self.assertEqual(step.transition.mode, 'resolve')
        self.assertEqual(dict(step.transition.resolve_enter), {'Ja': F(1), 'Jb': F(1)})
        self.assertEqual(dict(step.transition.weights), {'Ja': F(1, 2), 'Jb': F(1, 2)})

    def test_within_group_chance_and_opponent_continuation_policy(self):
        source = multi_history_root()
        group = RootGroup('J', ('a', 'b'), (('a', F(2, 5)), ('b', F(3, 5))),
                          1, 1, 'explicit fixture')
        search = NativeGadgetSearch(SharedContinuation(source, (group,)))
        step = search.run(20)
        self.assertEqual(step.policy.policy_map()[(1, 'K')], {'x': F(1), 'y': F(0)})
        self.assertAlmostEqual(search.last_utilities_opponent[0], .2, places=12)
        self.assertEqual(step.transition.mode, 'resolve')

    def test_invalid_iterations_do_not_advance_controller(self):
        search = NativeGadgetSearch(shared())
        for value in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                search.run(value)
        self.assertEqual(search.controller.history, ())


if __name__ == '__main__':
    unittest.main()
