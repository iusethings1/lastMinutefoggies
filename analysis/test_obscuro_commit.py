"""P6 exact, fake-wall-clock commit regressions (standard library only)."""
from dataclasses import replace
from fractions import Fraction as F
import unittest

from analysis.obscuro_commit import TimedStep, commit_last
from analysis.obscuro_kluss import Edge, HistoryForest, HistoryNode
from analysis.obscuro_maxmargin import GadgetSearch, maxmargin_root_policy
from analysis.obscuro_resolve import SharedContinuation, retained_root_groups, continuation_infoset
from analysis.obscuro_reuse import retain_observed, evaluate_profile
from analysis.test_obscuro_resolve import prior_choice, fixture_group, multi_history_root
from analysis.test_obscuro_reuse import snapshot, terminal


def setup(actions=('a', 'b', 'c', 'd')):
    forest = HistoryForest((HistoryNode('r', 'r', ('I', 'J'), 'us',
                             tuple(Edge(a, 't'+a) for a in actions)),) +
                           tuple(terminal('t'+a, 0) for a in actions))
    old = snapshot(forest, {'r': 1}, {(0, 'I'): {a: F(1, len(actions)) for a in actions}})
    shared = SharedContinuation(old, (fixture_group('J', 'r'),))
    return GadgetSearch(shared)


def steps(search, policies, times, enter=0):
    result = []
    for policy, time in zip(policies, times):
        record = search.step({'J': enter}, {'J': 1}, current_policy={(0, 'I'): policy})
        result.append(TimedStep(record, time))
    return result


def commit(search, timed, **kwargs):
    options = dict(budget_seconds=10, legal_actions=tuple(search.current_policy.policy_map()[(0, 'I')]), seed=11)
    options.update(kwargs)
    return commit_last(search, search.continuation, 'I', timed, **options)


class PurificationTests(unittest.TestCase):
    def test_f13_unstable_mass_moves_to_top_without_renormalizing(self):
        search = setup(('a', 'b', 'c'))
        timed = steps(search, [dict(a=F(7, 10), b=F(3, 10), c=0),
                               dict(a=F(6, 10), b=F(3, 10), c=F(1, 10))], [6, 9])
        trace = commit(search, timed)
        self.assertEqual(dict(trace.play_policy), dict(a=F(7, 10), b=F(3, 10), c=0))
        self.assertEqual(trace.proposal, trace.committed)

    def test_f13_stability_filter_precedes_top_three(self):
        search = setup()
        timed = steps(search, [dict(a=F(5, 10), b=0, c=F(3, 10), d=F(2, 10)),
                               dict(a=F(4, 10), b=F(3, 10), c=F(2, 10), d=F(1, 10))], [6, 10])
        self.assertEqual(dict(commit(search, timed).play_policy), dict(a=F(7, 10), b=0, c=F(2, 10), d=F(1, 10)))

    def test_four_stable_actions_keep_top_three_and_transfer_fourth(self):
        search = setup()
        timed = steps(search, [dict(a=F(4, 10), b=F(3, 10), c=F(2, 10), d=F(1, 10))], [8])
        trace = commit(search, timed)
        self.assertEqual(dict(trace.play_policy), dict(a=F(5, 10), b=F(3, 10), c=F(2, 10), d=0))
        self.assertEqual(trace.excluded_actions, ('d',))

    def test_top_always_retained_even_if_unstable(self):
        search = setup(('a', 'b'))
        timed = steps(search, [dict(a=0, b=1), dict(a=F(7, 10), b=F(3, 10))], [6, 9])
        trace = commit(search, timed)
        self.assertEqual(trace.stable_actions, ('b',))
        self.assertEqual(dict(trace.play_policy), dict(a=F(7, 10), b=F(3, 10)))

    def test_disappearance_then_reappearance_disqualifies(self):
        search = setup(('a', 'b'))
        timed = steps(search, [dict(a=F(3, 5), b=F(2, 5)), dict(a=1, b=0),
                               dict(a=F(3, 5), b=F(2, 5))], [6, 7, 9])
        self.assertEqual(dict(commit(search, timed).play_policy), dict(a=1, b=0))

    def test_pre_half_disappearance_does_not_disqualify(self):
        search = setup(('a', 'b'))
        timed = steps(search, [dict(a=1, b=0), dict(a=F(3, 5), b=F(2, 5))], [4, 9])
        self.assertEqual(dict(commit(search, timed).play_policy), dict(a=F(3, 5), b=F(2, 5)))

    def test_expensive_late_iteration_uses_wall_time_not_iteration_count(self):
        search = setup(('a', 'b'))
        timed = steps(search, [dict(a=1, b=0)]*3 + [dict(a=F(3, 5), b=F(2, 5))], [1, 2, 3, 9])
        trace = commit(search, timed)
        self.assertEqual(trace.post_half_iterations, (4,))
        self.assertEqual(dict(trace.play_policy), dict(a=F(3, 5), b=F(2, 5)))

    def test_exact_half_boundary_is_excluded(self):
        search = setup(('a', 'b'))
        timed = steps(search, [dict(a=1, b=0), dict(a=F(3, 5), b=F(2, 5))], [5, 6])
        self.assertEqual(commit(search, timed).post_half_iterations, (2,))

    def test_no_post_half_samples_are_conservative_top_only(self):
        for time in (0, 5):
            search = setup(('a', 'b'))
            timed = steps(search, [dict(a=F(3, 5), b=F(2, 5))], [time])
            self.assertEqual(dict(commit(search, timed).play_policy), dict(a=1, b=0))

    def test_zero_probability_actions_never_sampled(self):
        search = setup(('a', 'b', 'c'))
        timed = steps(search, [dict(a=F(3, 5), b=F(2, 5), c=0)], [8])
        trace = commit(search, timed)
        self.assertNotIn('c', trace.stable_actions)
        self.assertIn(trace.proposal, ('a', 'b'))

    def test_resolve_and_intermediate_blend_are_deterministic(self):
        for enter in (1, F(1, 2), F(1, 10**20)):
            search = setup(('a', 'b'))
            timed = steps(search, [dict(a=F(3, 5), b=F(2, 5))], [8], enter=enter)
            trace = commit(search, timed)
            self.assertEqual(dict(trace.play_policy), dict(a=1, b=0))
            self.assertEqual(trace.pmax, enter)

    def test_exact_ties_use_action_identity_independent_of_insertion(self):
        search = setup(('d', 'c', 'b', 'a'))
        timed = steps(search, [dict(d=F(1, 4), c=F(1, 4), b=F(1, 4), a=F(1, 4))], [8])
        trace = commit(search, timed)
        self.assertEqual(trace.top_action, 'a')
        self.assertEqual(dict(trace.play_policy), dict(a=F(1, 2), b=F(1, 4), c=F(1, 4), d=0))

    def test_last_policy_is_used_instead_of_saved_blueprint_or_average(self):
        search = setup(('a', 'b'))
        old_id = search.continuation.snapshot.profile_fingerprint()
        timed = steps(search, [dict(a=F(9, 10), b=F(1, 10)), dict(a=F(1, 5), b=F(4, 5))], [6, 9])
        trace = commit(search, timed)
        self.assertEqual(dict(trace.raw_policy), dict(a=F(1, 5), b=F(4, 5)))
        self.assertEqual(dict(trace.play_policy), dict(a=F(1, 5), b=F(4, 5)))
        self.assertEqual(old_id, search.continuation.snapshot.profile_fingerprint())
        self.assertNotEqual(trace.policy_id, search.history[0].policy.fingerprint())

    def test_seeded_repeatability_and_sampling_frequency(self):
        search = setup(('a', 'b'))
        timed = steps(search, [dict(a=F(7, 10), b=F(3, 10))], [8])
        self.assertEqual(commit(search, timed, seed=42), commit(search, timed, seed=42))
        count = sum(commit(search, timed, seed=s).committed == 'b' for s in range(2000))
        self.assertTrue(530 <= count <= 670, count)


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.search = setup(('a', 'b'))
        self.timed = steps(self.search, [dict(a=F(3, 5), b=F(2, 5))]*2, [6, 9])

    def test_missing_duplicated_or_reordered_iteration_rejected(self):
        for timed in (self.timed[:1], self.timed[1:], self.timed[::-1], [self.timed[0]]*2):
            with self.assertRaises(ValueError):
                commit(self.search, timed)

    def test_standalone_equal_receipt_is_not_controller_provenance(self):
        copy = replace(self.timed[-1].step)
        self.assertEqual(copy, self.timed[-1].step)
        with self.assertRaises(ValueError):
            commit(self.search, [self.timed[0], TimedStep(copy, 9)])

    def test_old_step_history_rejected_after_controller_advances(self):
        self.search.step({'J': 0}, {'J': 1})
        with self.assertRaises(ValueError):
            commit(self.search, self.timed)

    def test_other_controller_same_game_and_cross_game_receipts_rejected(self):
        for other in (setup(('a', 'b')), setup(('a', 'b', 'c'))):
            timed = steps(other, [{a: F(1, len(other.current_policy.policy_map()[(0, 'I')]))
                                  for a in other.current_policy.policy_map()[(0, 'I')]}]*2, [6, 9])
            with self.assertRaises(ValueError):
                commit(self.search, timed)
            with self.assertRaises(ValueError):
                commit_last(self.search, other.continuation, 'I', self.timed,
                            budget_seconds=10, legal_actions=('a', 'b'), seed=1)

    def test_old_profile_substitution_rejected(self):
        old_policy = GadgetSearch(self.search.continuation).current_policy
        self.assertNotEqual(old_policy.fingerprint(), self.search.current_policy.fingerprint())
        old_step = replace(self.timed[-1].step, policy=old_policy)
        with self.assertRaises(ValueError):
            commit(self.search, [self.timed[0], TimedStep(old_step, 9)])

    def test_clock_units_and_nonfinite_ambiguous_values_rejected(self):
        for bad in (True, -1, 1.0, float('nan'), '6', None):
            with self.assertRaises(ValueError):
                TimedStep(self.search.history[0], bad)
        for bad in (0, -1, True, 10.0, '10'):
            with self.assertRaises(ValueError):
                commit(self.search, self.timed, budget_seconds=bad)

    def test_clock_order_future_sample_and_equal_wall_resolution(self):
        with self.assertRaises(ValueError):
            commit(self.search, [TimedStep(self.search.history[0], 9), TimedStep(self.search.history[1], 8)])
        with self.assertRaises(ValueError):
            commit(self.search, self.timed, budget_seconds=8)
        trace = commit(self.search, [TimedStep(s, F(17, 2)) for s in self.search.history])
        self.assertEqual(trace.post_half_iterations, (1, 2))

    def test_final_completed_pass_can_explicitly_overrun_nominal_budget(self):
        timed = [TimedStep(self.search.history[0], 6), TimedStep(self.search.history[1], 11)]
        trace = commit(self.search, timed, allow_final_overrun=True)
        self.assertEqual(trace.budget_seconds, 10)
        self.assertEqual(trace.cutoff_seconds, 5)
        self.assertEqual(trace.search_elapsed_seconds, 11)
        self.assertEqual(trace.final_pass_overrun_seconds, 1)
        self.assertEqual(trace.post_half_iterations, (1, 2))
        for bad in ([TimedStep(s, 11+i) for i, s in enumerate(self.search.history)],):
            with self.assertRaises(ValueError):
                commit(self.search, bad, allow_final_overrun=True)
        with self.assertRaises(ValueError):
            commit(self.search, timed, allow_final_overrun=1)

    def test_explicit_concurrent_final_refinement_bound_preserves_nominal_cutoff(self):
        timed = [TimedStep(s, 11+i) for i, s in enumerate(self.search.history)]
        trace = commit(self.search, timed, allow_final_overrun=True, max_final_overrun_passes=2)
        self.assertEqual(trace.cutoff_seconds, 5)
        self.assertEqual(trace.search_elapsed_seconds, 12)
        self.assertEqual(trace.final_pass_overrun_seconds, 2)
        with self.assertRaises(ValueError):
            commit(self.search, timed, allow_final_overrun=True, max_final_overrun_passes=True)

    def test_invalid_policy_action_coverage_and_mass_rejected_by_controller(self):
        for policy in (dict(a=1), dict(a=1, z=0), dict(a=F(4, 5), b=F(4, 5)), dict(a=2, b=-1)):
            with self.assertRaises(ValueError):
                self.search.step({'J': 0}, {'J': 1}, current_policy={(0, 'I'): policy})

    def test_illegal_positive_support_rejected_without_veto_or_resampling(self):
        for legal in (('a',), (), ('a', 'a'), ('a', 1)):
            with self.assertRaises(ValueError):
                commit(self.search, self.timed, legal_actions=legal)

    def test_wrong_root_seed_and_empty_controller_rejected(self):
        with self.assertRaises(ValueError):
            commit_last(self.search, self.search.continuation, 'J', self.timed,
                        budget_seconds=10, legal_actions=('a', 'b'), seed=1)
        with self.assertRaises(ValueError):
            commit(self.search, self.timed, seed=True)
        empty = setup(('a', 'b'))
        with self.assertRaises(ValueError):
            commit(empty, [])

    def test_multi_infoset_kluss_frontier_is_explicitly_unsupported(self):
        old = multi_history_root()
        shared = SharedContinuation(old, retained_root_groups(old, ('a', 'b')))
        search = GadgetSearch(shared)
        timed = [TimedStep(search.step({'J': 0}, {'J': 1}), 8)]
        # Both Ia and Ib are genuine own frontier infosets. This reference
        # commit supports one entire root infoset, not selecting I inside a
        # larger KLUSS frontier; integration must supply that richer contract.
        with self.assertRaisesRegex(ValueError, 'shared current player infoset'):
            commit_last(search, shared, 'Ia', timed, budget_seconds=10,
                        legal_actions=('go',), seed=1)

    def test_explicit_current_infoset_inside_broader_frontier(self):
        old = multi_history_root()
        shared = SharedContinuation(old, retained_root_groups(old, ('a', 'b')))
        search = GadgetSearch(shared)
        timed = [TimedStep(search.step({'J': 0}, {'J': 1}), 8)]
        trace = commit_last(search, shared, 'Ia', timed, budget_seconds=10,
                            legal_actions=('go',), seed=1, current_histories=('a',))
        self.assertEqual(trace.committed, 'go')
        self.assertEqual(trace.root_infoset, 'Ia')
        for bad in ((), ('b',), ('a', 'b'), ('a', 'a'), ('missing',)):
            with self.assertRaises(ValueError):
                commit_last(search, shared, 'Ia', timed, budget_seconds=10,
                            legal_actions=('go',), seed=1, current_histories=bad)

    def test_explicit_current_cannot_select_one_hidden_state_of_shared_infoset(self):
        old = prior_choice()
        shared = SharedContinuation(old, retained_root_groups(old, ('a', 'b')))
        search = GadgetSearch(shared)
        timed = [TimedStep(search.step({'Ja': 0, 'Jb': 0}, {'Ja': F(1, 2), 'Jb': F(1, 2)}), 8)]
        with self.assertRaises(ValueError):
            commit_last(search, shared, 'I', timed, budget_seconds=10,
                        legal_actions=('L', 'R'), seed=1, current_histories=('a',))


class EndToEndTests(unittest.TestCase):
    def test_retention_gifts_shared_gadgets_transition_and_commit(self):
        old = prior_choice()
        saved = old.profile_fingerprint()
        retained = retain_observed(old, old.evidence_map()['a'][0], new_version='retained')
        self.assertEqual(set(retained.scope.current), {'a', 'b'})
        self.assertEqual(evaluate_profile(old).root_value_us, 0)
        groups = retained_root_groups(old, retained.scope.frontier)
        self.assertEqual({g.infoset for g in groups}, {'Ja', 'Jb'})
        self.assertTrue(all(g.gift.value_us == 0 and g.alternate_us == 0 for g in groups))
        shared = SharedContinuation(old, groups)
        search = GadgetSearch(shared)
        self.assertIs(search.resolve.continuation, search.maxmargin.continuation)
        resolve = search.resolve.solve()
        mm = search.maxmargin.solve()
        self.assertEqual((resolve.margin_objective_us, mm.margin_objective_us), (0, 0))
        # This player acts at the continuation root with NO earlier own action.
        # Hence its row-plan marginal is a valid behavioral root policy here.
        info = continuation_infoset(0, 'I')
        root_policy = {a: sum(p for plan, p in zip(mm.normal_form.row_plans, mm.equilibrium.row)
                              if plan[info] == a) for a in ('L', 'R')}
        self.assertEqual(root_policy, dict(L=F(1, 2), R=F(1, 2)))
        opponent = maxmargin_root_policy(mm, shared)
        # In this zero-margin game all-exit is a valid Resolve tie endpoint;
        # the reference controller accepts explicit policies, not native steps.
        timed = [TimedStep(search.step({g.infoset: 0 for g in groups}, opponent,
                         current_policy={(0, 'I'): root_policy}), t) for t in (6, 9)]
        trace = commit_last(search, shared, 'I', timed, budget_seconds=10,
                            legal_actions=('L', 'R'), seed=42)
        self.assertEqual(trace.mode, 'maxmargin')
        self.assertEqual(dict(trace.play_policy), root_policy)
        self.assertEqual(trace.proposal, trace.committed)
        self.assertEqual(saved, old.profile_fingerprint())
        # One shared own infoset across both hypothetical hidden roots, never
        # a root-conditioned actor policy. Trace exposes no selected world.
        self.assertEqual(set(search.current_policy.policy_map()), {(0, 'I')})
        self.assertNotIn('history', trace.__dataclass_fields__)


if __name__ == '__main__':
    unittest.main()
