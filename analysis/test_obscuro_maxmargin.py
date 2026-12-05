"""P5 exact root-game objectives, information constraints and transition receipts."""
from dataclasses import replace
from fractions import Fraction as F
import unittest

from analysis.obscuro_oracle import Chance, Decision, Terminal, normal_form, profile_metrics, solve_zero_sum
from analysis.obscuro_maxmargin import (
    MAXMARGIN_ROOT, ContinuationPolicy, GadgetSearch, MaxmarginGadget, RootTransition, SearchStep,
    blend_root_policies, continuation_fingerprint, maxmargin_root_policy, resolve_enter_policy,
)
from analysis.obscuro_resolve import ResolveGadget, RootGroup, SharedContinuation, continuation_infoset
from analysis.test_obscuro_resolve import fixture_group, multi_history_root, prior_choice
from analysis.test_obscuro_reuse import snapshot
from analysis.obscuro_kluss import HistoryForest


def shared(alternates=(0, 0), reaches=(1, 1)):
    return SharedContinuation(prior_choice(), (
        fixture_group('Ja', 'a', alternate=alternates[0], reach=reaches[0]),
        fixture_group('Jb', 'b', alternate=alternates[1], reach=reaches[1])))


class MaxmarginGameTests(unittest.TestCase):
    def test_shared_mixed_policy_is_required_not_greedy_root_ranking(self):
        game = MaxmarginGadget(shared())
        result = game.solve()
        self.assertEqual(result.margin_objective_us, 0)
        self.assertEqual(result.equilibrium.row, (F(1, 2), F(1, 2)))
        self.assertEqual(maxmargin_root_policy(result, game.continuation), {'Ja': F(1, 2), 'Jb': F(1, 2)})
        self.assertEqual(profile_metrics(result.normal_form.payoffs, result.equilibrium.row,
                                         result.equilibrium.column).nash_gap, 0)
        self.assertTrue(all(min(row) == -1 for row in result.normal_form.payoffs))

    def test_alternate_value_subtraction_has_our_sign(self):
        # Constant -1/4 alternate shifts the matching-pennies margin by +1/4.
        result = MaxmarginGadget(shared((F(-1, 4), F(-1, 4)))).solve()
        self.assertEqual(result.margin_objective_us, F(1, 4))
        result = MaxmarginGadget(shared((F(1, 4), F(1, 4)))).solve()
        self.assertEqual(result.margin_objective_us, F(-1, 4))

    def test_asymmetric_maxmargin_has_nonuniform_adversarial_root_mix(self):
        old = prior_choice()
        values = {'aL': 3, 'aR': -2, 'bL': -1, 'bR': 2}
        forest = HistoryForest(tuple(replace(n, value_us=F(values[n.history]))
                                     if n.history in values else n for n in old.forest.nodes))
        changed = snapshot(forest, dict(old.root_weights), old.policy_map())
        continuation = SharedContinuation(changed, shared().groups)
        result = MaxmarginGadget(continuation).solve()
        self.assertEqual(result.equilibrium.row, (F(1, 2), F(1, 2)))
        self.assertEqual(result.margin_objective_us, F(1, 2))
        self.assertEqual(maxmargin_root_policy(result, continuation), {'Ja': F(3, 8), 'Jb': F(5, 8)})

    def test_root_prior_does_not_weight_maxmargin_objective(self):
        a = MaxmarginGadget(shared(reaches=(F(9, 10), F(1, 10)))).solve()
        b = MaxmarginGadget(shared(reaches=(F(1, 10), F(9, 10)))).solve()
        self.assertEqual(a.margin_objective_us, b.margin_objective_us)
        self.assertEqual(a.equilibrium.row, b.equilibrium.row)

    def test_root_selection_is_not_revealed_to_our_continuation(self):
        normal = normal_form(MaxmarginGadget(shared()).oracle_game())
        self.assertEqual(len(normal.row_plans), 2)
        self.assertTrue(all(set(plan) == {continuation_infoset(0, 'I')} for plan in normal.row_plans))
        wrong = Decision(1, MAXMARGIN_ROOT, tuple(
            (j, Decision(0, ('leaked', j),
                         (('L', Terminal(1 if j == 'Ja' else -1)),
                          ('R', Terminal(-1 if j == 'Ja' else 1))))) for j in ('Ja', 'Jb')))
        wrong_nf = normal_form(wrong)
        self.assertEqual(solve_zero_sum(wrong_nf.payoffs).value, 1)
        self.assertEqual(solve_zero_sum(normal.payoffs).value, 0)

    def test_conditional_chance_and_opponent_recall_are_preserved(self):
        old = multi_history_root()
        root = RootGroup('J', ('a', 'b'), (('a', F(2, 5)), ('b', F(3, 5))), 0, 1, 'explicit fixture')
        gadget = MaxmarginGadget(SharedContinuation(old, (root,)))
        nf = normal_form(gadget.oracle_game())
        self.assertEqual(len(nf.column_plans), 2)  # singleton root choice and shared K action.
        self.assertTrue(all(set(plan) == {MAXMARGIN_ROOT, continuation_infoset(1, 'K')} for plan in nf.column_plans))
        self.assertEqual(gadget.solve().margin_objective_us, F(-1, 5))

    def test_resolve_and_maxmargin_are_distinct_explicit_games(self):
        continuation = shared((F(-1, 4), F(-1, 4)))
        mm = MaxmarginGadget(continuation).solve()
        resolve = ResolveGadget(continuation).solve()
        self.assertEqual(mm.margin_objective_us, F(1, 4))
        self.assertEqual(resolve.margin_objective_us, 0)
        self.assertTrue(all(MAXMARGIN_ROOT in p for p in mm.normal_form.column_plans))
        self.assertTrue(all(('resolve-enter', 'Ja') in p for p in resolve.normal_form.column_plans))

    def test_exact_root_marginals_are_valid_without_converting_continuations(self):
        continuation = shared()
        mm = maxmargin_root_policy(MaxmarginGadget(continuation).solve(), continuation)
        enters = resolve_enter_policy(ResolveGadget(continuation).solve(), continuation)
        self.assertEqual(sum(mm.values()), 1)
        self.assertEqual(set(enters), {'Ja', 'Jb'})
        self.assertTrue(all(0 <= p <= 1 for p in enters.values()))
        self.assertEqual(set(mm), {'Ja', 'Jb'})

    def test_root_solutions_from_changed_alternates_are_rejected(self):
        old = shared()
        changed = shared((F(1, 4), 0))
        with self.assertRaisesRegex(ValueError, 'different root game'):
            maxmargin_root_policy(MaxmarginGadget(old).solve(), changed)
        with self.assertRaisesRegex(ValueError, 'different root game'):
            resolve_enter_policy(ResolveGadget(old).solve(), changed)

    def test_maxmargin_provenance_changes_even_if_root_labels_and_payoffs_match(self):
        old = shared()
        source = old.snapshot
        from analysis.obscuro_reuse import freeze_blueprint
        changed_snapshot = freeze_blueprint(source.forest, dict(source.root_weights), source.policy_map(),
            source.evidence_map(), version=source.version, objective='different-declared-objective')
        changed = SharedContinuation(changed_snapshot, old.groups)
        with self.assertRaisesRegex(ValueError, 'different root game'):
            maxmargin_root_policy(MaxmarginGadget(old).solve(), changed)


class TransitionTests(unittest.TestCase):
    def test_f12_exact_continuous_weights_keep_absolute_scale(self):
        continuation = shared(reaches=(F(9, 10), F(1, 10)))
        result = blend_root_policies(continuation, {'Ja': F(1, 5), 'Jb': F(3, 5)},
                                    {'Ja': F(1, 4), 'Jb': F(3, 4)})
        self.assertEqual(result.pmax, F(3, 5))
        self.assertEqual(dict(result.alpha), {'Ja': F(7, 10), 'Jb': F(3, 10)})
        self.assertEqual(dict(result.weights), {'Ja': F(23, 125), 'Jb': F(51, 125)})
        self.assertEqual(result.mass, F(74, 125))  # .592, not normalized to 1.
        self.assertEqual(result.mode, 'blend')

    def test_maxmargin_endpoint_is_all_exit(self):
        result = blend_root_policies(shared(), {'Ja': 0, 'Jb': 0}, {'Ja': F(1, 3), 'Jb': F(2, 3)})
        self.assertEqual((result.mode, result.pmax), ('maxmargin', 0))
        self.assertEqual(result.weights, result.maxmargin_policy)

    def test_resolve_endpoint_keeps_alpha_times_enter_without_renormalization(self):
        result = blend_root_policies(shared(), {'Ja': 1, 'Jb': F(1, 2)}, {'Ja': 0, 'Jb': 1})
        self.assertEqual((result.mode, result.pmax), ('resolve', 1))
        self.assertEqual(dict(result.weights), {'Ja': F(1, 2), 'Jb': F(1, 4)})
        self.assertEqual(result.mass, F(3, 4))

    def test_near_endpoint_is_not_silently_thresholded(self):
        eps = F(1, 10**12)
        result = blend_root_policies(shared(), {'Ja': eps, 'Jb': 0}, {'Ja': F(1, 2), 'Jb': F(1, 2)})
        self.assertEqual((result.mode, result.pmax), ('blend', eps))
        self.assertNotEqual(result.weights, result.maxmargin_policy)

    def test_probability_coverage_range_and_mass_are_validated(self):
        for enters, maximum in (({'Ja': 0}, {'Ja': 1, 'Jb': 0}),
                                 ({'Ja': -1, 'Jb': 0}, {'Ja': 1, 'Jb': 0}),
                                 ({'Ja': 0, 'Jb': 2}, {'Ja': 1, 'Jb': 0}),
                                 ({'Ja': 0, 'Jb': 0}, {'Ja': 1, 'Jb': 1}),
                                 ({'Ja': 0, 'Jb': 0}, [('Ja', 1), ('Ja', 0), ('Jb', 0)])):
            with self.subTest(enters=enters, maximum=maximum), self.assertRaises(ValueError):
                blend_root_policies(shared(), enters, maximum)

    def test_caller_mutation_cannot_change_captured_root_weights(self):
        enters = {'Ja': F(1, 5), 'Jb': F(3, 5)}
        maximum = {'Ja': F(1, 4), 'Jb': F(3, 4)}
        result = blend_root_policies(shared(), enters, maximum)
        enters['Ja'] = 1
        maximum['Ja'] = 1
        self.assertEqual(dict(result.resolve_enter)['Ja'], F(1, 5))
        self.assertEqual(dict(result.maxmargin_policy)['Ja'], F(1, 4))

    def test_direct_receipt_rejects_forged_mode_or_normalized_blend_weights(self):
        result = blend_root_policies(shared(), {'Ja': F(1, 5), 'Jb': F(3, 5)},
                                     {'Ja': F(1, 4), 'Jb': F(3, 4)})
        with self.assertRaisesRegex(ValueError, 'formula/mode'):
            replace(result, mode='maxmargin')
        with self.assertRaisesRegex(ValueError, 'formula/mode'):
            replace(result, weights=tuple((j, p/result.mass) for j, p in result.weights))

    def test_direct_receipt_copies_mutable_numeric_and_list_inputs(self):
        result = blend_root_policies(shared(), {'Ja': F(1, 5), 'Jb': F(3, 5)},
                                     {'Ja': F(1, 4), 'Jb': F(3, 4)})
        pairs = list(result.resolve_enter)
        copied = RootTransition(result.game_id, list(result.alpha), pairs,
                                list(result.maxmargin_policy), result.pmax, list(result.weights), result.mode)
        pairs[0] = ('Ja', F(1))
        self.assertEqual(copied, result)


class SearchStateTests(unittest.TestCase):
    def test_direct_step_receipt_requires_positive_integer_and_validated_records(self):
        step = GadgetSearch(shared()).step({'Ja': 0, 'Jb': 0}, {'Ja': 1, 'Jb': 0})
        for iteration in (0, -1, True, F(1), '1'):
            with self.subTest(iteration=iteration), self.assertRaisesRegex(ValueError, 'positive integer'):
                replace(step, iteration=iteration)
        for field, value in (('transition', {}), ('policy', {})):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'validated'):
                replace(step, **{field: value})
        self.assertEqual(SearchStep(1, step.transition, step.policy), step)

    def test_same_continuation_identity_and_blueprint_are_kept_across_modes(self):
        continuation = shared()
        before = continuation.snapshot.profile_fingerprint()
        search = GadgetSearch(continuation)
        self.assertIs(search.resolve.continuation, continuation)
        self.assertIs(search.maxmargin.continuation, continuation)
        a = search.step({'Ja': 1, 'Jb': 1}, {'Ja': 1, 'Jb': 0})
        b = search.step({'Ja': 0, 'Jb': 0}, {'Ja': 0, 'Jb': 1})
        c = search.step({'Ja': 1, 'Jb': 1}, {'Ja': 1, 'Jb': 0})
        self.assertEqual([s.transition.mode for s in search.history], ['resolve', 'maxmargin', 'resolve'])
        self.assertIs(a.policy, b.policy)
        self.assertIs(b.policy, c.policy)
        self.assertEqual(a.transition.game_id, c.transition.game_id)
        self.assertEqual(continuation.snapshot.profile_fingerprint(), before)

    def test_explicit_current_policy_updates_do_not_rewrite_old_blueprint(self):
        continuation = shared()
        search = GadgetSearch(continuation)
        old_policy = continuation.snapshot.policy_map()[(0, 'I')]
        supplied = {(0, 'I'): {'L': F(3, 4), 'R': F(1, 4)}}
        a = search.step({'Ja': F(1, 2), 'Jb': F(1, 2)}, {'Ja': F(1, 2), 'Jb': F(1, 2)}, current_policy=supplied)
        supplied[(0, 'I')]['L'] = 0
        self.assertEqual(a.policy.policy_map()[(0, 'I')], {'L': F(3, 4), 'R': F(1, 4)})
        self.assertEqual(continuation.snapshot.policy_map()[(0, 'I')], old_policy)
        b = search.step({'Ja': 0, 'Jb': 0}, {'Ja': 0, 'Jb': 1})
        self.assertIs(a.policy, b.policy)

    def test_policy_exports_are_defensive_and_immutable_records(self):
        search = GadgetSearch(shared())
        mapping = search.current_policy.policy_map()
        mapping[(0, 'I')]['L'] = 0
        self.assertEqual(search.current_policy.policy_map()[(0, 'I')]['L'], F(1, 2))
        copy = ContinuationPolicy(search.current_policy.records)
        self.assertEqual(copy.fingerprint(), search.current_policy.fingerprint())

    def test_invalid_current_policy_fails_before_state_mutation(self):
        search = GadgetSearch(shared())
        before = search.current_policy
        for policy in ({}, {(0, 'I'): {'wrong': 1}}, {(0, 'I'): {'L': 1, 'R': 1}}):
            with self.subTest(policy=policy), self.assertRaises(ValueError):
                search.step({'Ja': 0, 'Jb': 0}, {'Ja': 1, 'Jb': 0}, current_policy=policy)
            self.assertEqual(search.history, ())
            self.assertIs(search.current_policy, before)

    def test_changed_scope_alternates_or_objective_require_new_context(self):
        search = GadgetSearch(shared())
        for changed in (shared((F(1, 10), 0)), shared(reaches=(F(9, 10), F(1, 10)))):
            with self.subTest(changed=changed), self.assertRaisesRegex(ValueError, 'new search'):
                search.step({'Ja': 0, 'Jb': 0}, {'Ja': 1, 'Jb': 0},
                            expected_game_id=continuation_fingerprint(changed))
        self.assertEqual(search.history, ())

    def test_rebinding_to_new_context_starts_new_history_without_mutating_old(self):
        old = GadgetSearch(shared())
        first = old.step({'Ja': 1, 'Jb': 1}, {'Ja': 1, 'Jb': 0})
        new = GadgetSearch(shared((F(1, 10), 0)), old.current_policy)
        second = new.step({'Ja': 0, 'Jb': 0}, {'Ja': 0, 'Jb': 1})
        self.assertEqual(first.iteration, second.iteration)
        self.assertEqual(len(old.history), 1)
        self.assertNotEqual(first.transition.game_id, second.transition.game_id)

    def test_public_context_and_policy_views_cannot_be_reassigned(self):
        search = GadgetSearch(shared())
        for name, value in (('continuation', shared()), ('resolve', None), ('maxmargin', None),
                            ('game_id', 'forged'), ('current_policy', {}), ('history', ())):
            with self.subTest(name=name), self.assertRaises(AttributeError):
                setattr(search, name, value)


if __name__ == '__main__':
    unittest.main()
