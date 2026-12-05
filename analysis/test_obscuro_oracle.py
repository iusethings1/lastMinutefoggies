"""P1 regressions: exact known answers and imperfect-information counterexamples.

No Rust extension, Stockfish, Torch, saved weights, or third-party test runner
is required: python -m unittest analysis.test_obscuro_oracle -v
"""
from fractions import Fraction as F
import unittest

from analysis.obscuro_oracle import (
    Chance, Decision, Terminal, normal_form, profile_metrics, solve_zero_sum,
)


class MatrixOracleTests(unittest.TestCase):
    def test_f01_matching_pennies_requires_mixing(self):
        result = solve_zero_sum([[1, -1], [-1, 1]])
        self.assertEqual(result.value, 0)
        self.assertEqual(result.row, (F(1, 2), F(1, 2)))
        self.assertEqual(result.column, (F(1, 2), F(1, 2)))

    def test_f02_asymmetric_game_is_not_uniform_for_both_players(self):
        result = solve_zero_sum([[3, -1], [-2, 2]])
        self.assertEqual(result.value, F(1, 2))
        self.assertEqual(result.row, (F(1, 2), F(1, 2)))
        self.assertEqual(result.column, (F(3, 8), F(5, 8)))

    def test_best_response_gains_have_opposite_player_signs(self):
        metrics = profile_metrics([[1, -1], [-1, 1]], [1, 0], [1, 0])
        self.assertEqual((metrics.value, metrics.best_row_value, metrics.best_column_value), (1, 1, -1))
        self.assertEqual((metrics.row_gain, metrics.column_gain, metrics.nash_gap), (0, 2, 2))

    def test_uniform_asymmetric_profile_has_positive_gap(self):
        metrics = profile_metrics([[3, -1], [-2, 2]], [F(1, 2)]*2, [F(1, 2)]*2)
        self.assertEqual(metrics.value, F(1, 2))
        self.assertEqual(metrics.nash_gap, F(1, 2))

    def test_three_action_mixed_equilibrium(self):
        game = [[0, -1, 1], [1, 0, -1], [-1, 1, 0]]
        result = solve_zero_sum(game)
        self.assertEqual(result.row, (F(1, 3),)*3)
        self.assertEqual(result.column, (F(1, 3),)*3)
        self.assertEqual(result.value, 0)

    def test_rectangular_game_with_dominated_row(self):
        game = [[1, -1], [-1, 1], [-2, -2]]
        result = solve_zero_sum(game)
        self.assertEqual(result.row, (F(1, 2), F(1, 2), F(0)))
        self.assertEqual(result.value, 0)

    def test_pure_saddle_point(self):
        result = solve_zero_sum([[3, 1], [4, 2]])
        self.assertEqual((result.row, result.column, result.value), ((0, 1), (0, 1), 2))

    def test_degenerate_equilibria_compare_certificates_not_one_policy(self):
        game = [[2, 2], [2, 2]]
        result = solve_zero_sum(game)
        self.assertEqual(result.value, 2)
        self.assertEqual(profile_metrics(game, result.row, result.column).nash_gap, 0)
        self.assertEqual(profile_metrics(game, [F(1, 3), F(2, 3)], [1, 0]).nash_gap, 0)

    def test_single_action_players(self):
        self.assertEqual(solve_zero_sum([[3, -4, 2]]).value, -4)
        self.assertEqual(solve_zero_sum([[3], [-4], [2]]).value, 3)

    def test_positive_scale_and_translation(self):
        original = [[3, -1], [-2, 2]]
        shifted = [[7*v-3 for v in row] for row in original]
        result = solve_zero_sum(shifted)
        self.assertEqual(result.value, F(1, 2))
        self.assertEqual((result.row, result.column), ((F(1, 2),)*2, (F(3, 8), F(5, 8))))

    def test_action_permutations_preserve_value_and_remap_policies(self):
        result = solve_zero_sum([[2, -2], [-1, 3]])  # Reverse both F02 action axes.
        self.assertEqual(result.value, F(1, 2))
        self.assertEqual(result.column, (F(5, 8), F(3, 8)))

    def test_decimal_inputs_preserve_exact_expected_value(self):
        self.assertEqual(solve_zero_sum([[0.1, 0.1]]).value, F(1, 10))

    def test_bad_matrix_and_probabilities_are_not_silently_normalized(self):
        for game in ([], [[]], [[1], [1, 2]], [[float('nan')]]):
            with self.subTest(game=game), self.assertRaises(ValueError):
                solve_zero_sum(game)
        for policy in ([1, 1], [-1, 2], [1], [0, 0]):
            with self.subTest(policy=policy), self.assertRaises(ValueError):
                profile_metrics([[1, -1], [-1, 1]], policy, [F(1, 2)]*2)

    def test_large_games_fail_explicitly_instead_of_hanging(self):
        with self.assertRaisesRegex(ValueError, 'vertex budget'):
            solve_zero_sum([[0]*6 for _ in range(6)], max_vertices=10)
        with self.assertRaisesRegex(ValueError, 'action budget'):
            solve_zero_sum([[0]*13])


def guessing_game(reveal=False):
    def decision(bit):
        infoset = f"private-bit-{bit}" if reveal else "unobserved-bit"
        return Decision(0, infoset, tuple(
            (str(guess), Terminal(1 if guess == bit else -1)) for guess in (0, 1)))
    return Chance(((F(1, 2), decision(0)), (F(1, 2), decision(1))))


class InformationConstraintTests(unittest.TestCase):
    def test_hidden_bit_does_not_allow_strategy_fusion(self):
        normal = normal_form(guessing_game())
        self.assertEqual(len(normal.row_plans), 2)
        self.assertEqual(normal.payoffs, ((0,), (0,)))
        self.assertEqual(solve_zero_sum(normal.payoffs).value, 0)

    def test_revealing_information_changes_the_game_value(self):
        normal = normal_form(guessing_game(reveal=True))
        self.assertEqual(len(normal.row_plans), 4)
        self.assertEqual(solve_zero_sum(normal.payoffs).value, 1)

    def test_nonuniform_chance_is_not_treated_as_uniform(self):
        hidden = guessing_game()
        normal = normal_form(Chance(((F(3, 4), hidden.outcomes[0][1]),
                                     (F(1, 4), hidden.outcomes[1][1]))))
        self.assertEqual(normal.payoffs, ((F(1, 2),), (F(-1, 2),)))
        self.assertEqual(solve_zero_sum(normal.payoffs).value, F(1, 2))

    def test_sequential_hidden_action_is_matching_pennies(self):
        def reply(first):
            return Decision(1, 'reply-without-seeing-first', tuple(
                (second, Terminal(1 if first == second else -1)) for second in ('H', 'T')))
        normal = normal_form(Decision(0, 'first', (('H', reply('H')), ('T', reply('T')))))
        self.assertEqual(normal.payoffs, ((1, -1), (-1, 1)))
        self.assertEqual(solve_zero_sum(normal.payoffs).value, 0)

    def test_observing_first_action_gives_opponent_a_winning_response(self):
        def reply(first):
            return Decision(1, f'reply-sees-{first}', tuple(
                (second, Terminal(1 if first == second else -1)) for second in ('H', 'T')))
        normal = normal_form(Decision(0, 'first', (('H', reply('H')), ('T', reply('T')))))
        self.assertEqual(solve_zero_sum(normal.payoffs).value, -1)

    def test_infoset_names_are_scoped_by_player(self):
        child = Decision(1, 'same-name', (('x', Terminal(1)), ('y', Terminal(-1))))
        normal = normal_form(Decision(0, 'same-name', (('a', child),)))
        self.assertEqual(normal.row_plans, ({'same-name': 'a'},))
        self.assertEqual(solve_zero_sum(normal.payoffs).value, -1)

    def test_forgetting_own_action_is_rejected(self):
        later = Decision(0, 'forgot-first-action', (('x', Terminal(1)),))
        game = Decision(0, 'first', (('left', later), ('right', later)))
        with self.assertRaisesRegex(ValueError, 'perfect recall'):
            normal_form(game)

    def test_remembered_own_action_supports_distinct_later_infosets(self):
        game = Decision(0, 'first', tuple((action, Decision(0, f'after-{action}',
            (('x', Terminal(1)), ('y', Terminal(-1))))) for action in ('left', 'right')))
        normal = normal_form(game)
        self.assertEqual(len(normal.row_plans), 8)
        self.assertEqual(solve_zero_sum(normal.payoffs).value, 1)

    def test_infoset_actions_must_agree_but_order_need_not(self):
        a = Decision(0, 'I', (('a', Terminal(1)), ('b', Terminal(-1))))
        b = Decision(0, 'I', (('b', Terminal(-1)), ('a', Terminal(1))))
        self.assertEqual(solve_zero_sum(normal_form(Chance(((F(1, 2), a), (F(1, 2), b)))).payoffs).value, 1)
        bad = Decision(0, 'I', (('c', Terminal(1)),))
        with self.assertRaisesRegex(ValueError, 'inconsistent legal actions'):
            normal_form(Chance(((F(1, 2), a), (F(1, 2), bad))))

    def test_invalid_chance_and_duplicate_actions_fail(self):
        for chance in (Chance(()), Chance(((F(1, 2), Terminal(1)),)),
                       Chance(((F(-1), Terminal(1)), (F(2), Terminal(0))))):
            with self.subTest(chance=chance), self.assertRaises(ValueError):
                normal_form(chance)
        with self.assertRaisesRegex(ValueError, 'Duplicate action'):
            normal_form(Decision(0, 'I', (('a', Terminal(1)), ('a', Terminal(-1)))))

    def test_pure_plan_budget_is_explicit(self):
        with self.assertRaisesRegex(ValueError, 'pure-plan budget'):
            normal_form(guessing_game(reveal=True), max_plans=3)


if __name__ == '__main__':
    unittest.main()
