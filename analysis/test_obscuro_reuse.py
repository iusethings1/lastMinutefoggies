"""P3 reference regressions, using only Python's standard library."""
from dataclasses import replace
from fractions import Fraction as F
import unittest

from analysis.obscuro_kluss import Edge, HistoryForest, HistoryNode
from analysis.obscuro_oracle import normal_form, solve_zero_sum
from analysis.obscuro_reuse import (
    PrivateHistory, PrivateEvent, freeze_blueprint, evaluate_profile,
    select_current_histories, retain_observed, rebase_retained, optimizer_reset,
)


def terminal(h, value):
    return HistoryNode(h, h, (f'u/{h}', f'o/{h}'), 'terminal', value_us=F(value))


def evidence_for(forest):
    """Fixtures explicitly observe a public step plus each partition's token."""
    by_id = forest.by_id()
    children = {e.child for n in forest.nodes for e in n.edges}
    evidence = {}

    def walk(h, private):
        evidence[h] = private
        node = by_id[h]
        for edge in node.edges:
            child = by_id[edge.child]
            new = []
            for p in (0, 1):
                known = private[p]
                if node.role == ('us' if p == 0 else 'opponent'):
                    known = known.act(edge.action)
                new.append(known.observe(child.infosets[p]))
            walk(edge.child, tuple(new))

    for h in set(by_id) - children:
        walk(h, tuple(PrivateHistory().observe(i) for i in by_id[h].infosets))
    return evidence


def snapshot(forest, roots, policies, *, evidence=None, version='v0', objective='toy'):
    return freeze_blueprint(forest, roots, policies, evidence or evidence_for(forest),
                            version=version, objective=objective)


def two_worlds():
    nodes = [HistoryNode('a', 'same-board', ('I', 'Ja'), 'us',
                         (Edge('L', 'aL'), Edge('R', 'aR'))),
             HistoryNode('b', 'same-board', ('I', 'Jb'), 'us',
                         (Edge('L', 'bL'), Edge('R', 'bR'))),
             terminal('aL', 2), terminal('aR', 0), terminal('bL', -2), terminal('bR', 4)]
    return snapshot(HistoryForest(tuple(nodes)), {'a': F(1, 4), 'b': F(3, 4)},
                    {(0, 'I'): {'L': F(1, 4), 'R': F(3, 4)}})


def mult_turn():
    nodes = [HistoryNode('r', 'board-start', ('I0', 'O0'), 'us',
                         (Edge('A', 'n'), Edge('B', 'wrong'))),
             HistoryNode('n', 'after-A', ('fog-A', 'O1'), 'opponent',
                         (Edge('x', 'x'), Edge('y', 'y'))),
             HistoryNode('wrong', 'after-B', ('fog-B', 'OB'), 'opponent',
                         (Edge('z', 'z'),)),
             HistoryNode('x', 'same-board', ('I1', 'OX'), 'us', (Edge('C', 'xc'),)),
             HistoryNode('y', 'same-board', ('I1', 'OY'), 'us', (Edge('C', 'yc'),)),
             HistoryNode('z', 'same-board', ('wrong-I1', 'OZ'), 'us', (Edge('C', 'zc'),)),
             HistoryNode('xc', 'xc', ('fog-C', 'OX1'), 'opponent', (Edge('next', 'x2'),)),
             HistoryNode('yc', 'yc', ('fog-C', 'OY1'), 'opponent', (Edge('next', 'y2'),)),
             HistoryNode('x2', 'final-same', ('I2', 'OX2'), 'us', (Edge('good', 'xt'), Edge('bad', 'xb'))),
             HistoryNode('y2', 'final-same', ('I2', 'OY2'), 'us', (Edge('good', 'yt'), Edge('bad', 'yb'))),
             terminal('zc', 0), terminal('xt', 1), terminal('xb', -1), terminal('yt', 1), terminal('yb', -1)]
    forest = HistoryForest(tuple(nodes))
    policies = {(0, 'I0'): {'A': F(1, 2), 'B': F(1, 2)},
                (1, 'O1'): {'x': F(1, 3), 'y': F(2, 3)}, (1, 'OB'): {'z': F(1)},
                (0, 'I1'): {'C': F(1)}, (0, 'wrong-I1'): {'C': F(1)},
                (1, 'OX1'): {'next': F(1)}, (1, 'OY1'): {'next': F(1)},
                (0, 'I2'): {'good': F(0), 'bad': F(1)}}
    return snapshot(forest, {'r': 1}, policies)


class ProfileEvaluationTests(unittest.TestCase):
    def test_exact_profile_value_and_shared_infoset_cfv(self):
        result = evaluate_profile(two_worlds())
        self.assertEqual(result.root_value_us, 2)
        info = result.infoset_map()[(0, 'I')]
        self.assertEqual(dict(info.action_cfvs_us), {'L': -1, 'R': 3})
        self.assertEqual((info.cfv_us, info.normalizer, info.conditional_us), (2, 1, 2))

    def test_separate_reaches_and_leaf_perspective(self):
        result = evaluate_profile(two_worlds())
        child = result.node_map()['aR']
        self.assertEqual((child.reach.chance, child.reach.us, child.reach.opponent), (F(1, 4), F(3, 4), 1))
        self.assertEqual(result.node_map()['bL'].value_us, -2)

    def test_opponent_root_sequence_reach_is_not_cardinality_sum(self):
        a = HistoryNode('a', 'a', ('Ia', 'J'), 'us', (Edge('go', 'ta'),))
        b = HistoryNode('b', 'b', ('Ib', 'J'), 'us', (Edge('go', 'tb'),))
        old = snapshot(HistoryForest((a, b, terminal('ta', 1), terminal('tb', -1))),
                       {'a': F(1, 4), 'b': F(3, 4)}, {(0, 'Ia'): {'go': 1}, (0, 'Ib'): {'go': 1}})
        info = evaluate_profile(old).infoset_map()[(1, 'J')]
        self.assertFalse(info.acting)
        self.assertEqual(info.sequence_reach, 1)
        self.assertEqual(info.conditional_us, F(-1, 2))

    def test_counterfactual_values_exclude_opponents_own_reach(self):
        old = mult_turn()
        result = evaluate_profile(old)
        info = result.infoset_map()[(1, 'O1')]
        self.assertEqual(info.sequence_reach, 1)
        self.assertEqual(info.normalizer, F(1, 2))  # Our earlier A probability.
        self.assertEqual(info.cfv_us, F(-1, 2))
        self.assertEqual(info.conditional_us, -1)

    def test_zero_own_reach_does_not_zero_own_counterfactual_value(self):
        old = mult_turn()
        policy = old.policy_map()
        policy[(0, 'I0')] = {'A': 0, 'B': 1}
        zero = snapshot(old.forest, dict(old.root_weights), policy)
        result = evaluate_profile(zero)
        ours = result.infoset_map()[(0, 'I1')]
        self.assertEqual(ours.sequence_reach, 0)
        self.assertEqual(ours.normalizer, 1)
        self.assertEqual(ours.conditional_us, -1)
        opponent = result.infoset_map()[(1, 'O1')]
        self.assertEqual(opponent.normalizer, 0)
        self.assertIsNone(opponent.conditional_us)
        self.assertEqual(opponent.cfv_us, 0)

    def test_read_only_evaluation_does_not_change_policies_or_profile_id(self):
        old = two_worlds()
        before = (old.policies, old.profile_fingerprint())
        self.assertEqual(evaluate_profile(old), evaluate_profile(old))
        self.assertEqual((old.policies, old.profile_fingerprint()), before)

    def test_root_order_changes_neither_values_nor_fingerprints(self):
        old = two_worlds()
        reordered = snapshot(HistoryForest(tuple(reversed(old.forest.nodes))),
                             dict(reversed(old.root_weights)), old.policy_map(), version='other')
        self.assertEqual(old.objective_fingerprint(), reordered.objective_fingerprint())
        self.assertEqual(evaluate_profile(old), evaluate_profile(reordered))


class RetentionTests(unittest.TestCase):
    def test_two_turns_use_full_private_history_and_preserve_equal_boards(self):
        old = mult_turn()
        observed = old.evidence_map()['x'][0]
        self.assertEqual(select_current_histories(old, observed), {'x', 'y'})
        first = retain_observed(old, observed, new_version='v1')
        rebased = rebase_retained(first, {'x': F(1, 3), 'y': F(2, 3)}, objective='turn1')
        observed2 = old.evidence_map()['x2'][0]
        self.assertEqual(select_current_histories(rebased, observed2), {'x2', 'y2'})
        second = retain_observed(rebased, observed2, new_version='v2')
        self.assertEqual(second.current, {'x2', 'y2'})
        self.assertNotIn('z', second.scope.active)
        self.assertEqual(old.forest.by_id()['x'].state, old.forest.by_id()['y'].state)

    def test_own_action_is_evidence_even_when_latest_board_view_matches(self):
        old = mult_turn()
        observed = old.evidence_map()['x'][0]
        wrong = PrivateHistory(tuple(PrivateEvent(e.kind, 'B' if e.kind == 'own_action' and e.value == 'A' else e.value)
                                     for e in observed.events))
        self.assertEqual(select_current_histories(old, wrong), set())
        self.assertNotEqual(observed, wrong)

    def test_no_matching_history_requires_explicit_supplementation(self):
        with self.assertRaisesRegex(LookupError, 'supplementation'):
            retain_observed(mult_turn(), PrivateHistory().observe('unseen'), new_version='v1')

    def test_remap_keeps_logical_identity_and_drops_old_handles(self):
        old = mult_turn()
        retention = retain_observed(old, old.evidence_map()['x'][0], new_version='v1')
        self.assertEqual({h for h, _, _ in retention.remap.entries}, retention.scope.active)
        self.assertEqual(len({new for _, _, new in retention.remap.entries}), len(retention.scope.nodes))
        self.assertIn('r', retention.remap.dropped)
        self.assertEqual(retention.remap.old_version, 'v0')
        self.assertTrue(any(before != after for _, before, after in retention.remap.entries))

    def test_blueprint_reaches_stay_in_old_game_when_new_game_is_rebased(self):
        old = mult_turn()
        before = evaluate_profile(old)
        retention = retain_observed(old, old.evidence_map()['x'][0], new_version='v1')
        new = rebase_retained(retention, {'x': F(1, 3), 'y': F(2, 3)}, objective='new-turn')
        self.assertEqual(before, evaluate_profile(retention.blueprint))
        self.assertEqual(before.node_map()['x'].reach.us, F(1, 2))
        self.assertEqual(evaluate_profile(new).node_map()['x'].reach.us, 1)

    def test_reused_structure_reset_and_independent_cold_game_agree(self):
        old = mult_turn()
        retention = retain_observed(old, old.evidence_map()['x2'][0], new_version='v1')
        new = rebase_retained(retention, {'x2': F(1, 3), 'y2': F(2, 3)}, objective='last-turn')
        reused_nf = normal_form(retention.scope.oracle_game(dict(new.root_weights)))
        reused = solve_zero_sum(reused_nf.payoffs)
        # Cold independent construction deliberately does not use retained IDs.
        from analysis.obscuro_oracle import Chance, Decision, Terminal
        cold = normal_form(Chance(((F(1, 3), Decision(0, 'fresh', (('good', Terminal(F(1))), ('bad', Terminal(F(-1)))))),
                                  (F(2, 3), Decision(0, 'fresh', (('good', Terminal(F(1))), ('bad', Terminal(F(-1)))))))))
        self.assertEqual(reused.value, solve_zero_sum(cold.payoffs).value)
        self.assertEqual(reused.value, 1)
        self.assertTrue(optimizer_reset(old, new).reset_required)


class SnapshotAndResetTests(unittest.TestCase):
    def test_snapshot_copies_mutable_policy_input(self):
        old = two_worlds()
        policy = old.policy_map()
        frozen = snapshot(old.forest, dict(old.root_weights), policy)
        policy[(0, 'I')]['L'] = F(1)
        copied = frozen.policy_map()
        copied[(0, 'I')]['R'] = F(0)
        self.assertEqual(frozen.policy_map()[(0, 'I')], {'L': F(1, 4), 'R': F(3, 4)})

    def test_snapshot_freezes_mutable_numeric_payoffs_and_chance_probabilities(self):
        class MutableNumber:
            def __init__(self, value):
                self.value = value
            def __str__(self):
                return str(self.value)
        reward = MutableNumber(1)
        probability = MutableNumber('1/4')
        complement = MutableNumber('3/4')
        forest = HistoryForest((
            HistoryNode('r', 'r', ('before', 'opp-before'), 'chance',
                        (Edge('a', 'a', probability), Edge('b', 'b', complement))),
            replace(terminal('a', 0), value_us=reward), terminal('b', 0)))
        frozen = snapshot(forest, {'r': 1}, {})
        before = (evaluate_profile(frozen), frozen.profile_fingerprint())
        reward.value = 99
        probability.value, complement.value = '1/2', '1/2'
        self.assertEqual(evaluate_profile(frozen).root_value_us, F(1, 4))
        self.assertEqual((evaluate_profile(frozen), frozen.profile_fingerprint()), before)

    def test_changed_root_weights_or_objective_require_reset(self):
        old = two_worlds()
        for roots, objective in (({'a': F(1, 2), 'b': F(1, 2)}, old.objective),
                                 (dict(old.root_weights), 'gadget-with-new-gifts')):
            new = snapshot(old.forest, roots, old.policy_map(), objective=objective, version='new')
            self.assertTrue(optimizer_reset(old, new).reset_required)

    def test_storage_version_and_policy_change_alone_are_not_objective_changes(self):
        old = two_worlds()
        changed = snapshot(old.forest, dict(old.root_weights), {(0, 'I'): {'L': 1, 'R': 0}}, version='v100')
        self.assertFalse(optimizer_reset(old, changed).reset_required)
        self.assertNotEqual(old.profile_fingerprint(), changed.profile_fingerprint())

    def test_utility_change_requires_reset(self):
        old = two_worlds()
        changed = HistoryForest(tuple(replace(n, value_us=F(999)) if n.history == 'aL' else n for n in old.forest.nodes))
        new = snapshot(changed, dict(old.root_weights), old.policy_map())
        self.assertTrue(optimizer_reset(old, new).reset_required)

    def test_missing_or_invalid_policies_and_weights_rejected(self):
        old = two_worlds()
        for roots, policies in (({'a': 1}, old.policy_map()),
                                (dict(old.root_weights), {}),
                                (dict(old.root_weights), {(0, 'I'): {'L': 1, 'R': 1}})):
            with self.assertRaises(ValueError):
                snapshot(old.forest, roots, policies)

    def test_evidence_cannot_forget_actions_or_merge_private_histories(self):
        old = two_worlds()
        evidence = old.evidence_map()
        evidence['aL'] = (evidence['a'][0], evidence['aL'][1])
        with self.assertRaises(ValueError):
            snapshot(old.forest, dict(old.root_weights), old.policy_map(), evidence=evidence)
        evidence = old.evidence_map()
        evidence['b'] = (PrivateHistory().observe('different'), evidence['b'][1])
        with self.assertRaisesRegex(ValueError, 'merge distinct'):
            snapshot(old.forest, dict(old.root_weights), old.policy_map(), evidence=evidence)

    def test_private_events_have_typed_roles(self):
        with self.assertRaises(ValueError):
            PrivateEvent('hidden-truth', 'board')
        with self.assertRaises(TypeError):
            PrivateHistory(('raw untyped token',))

    def test_passive_infoset_cannot_count_ancestor_and_descendant_twice(self):
        forest = HistoryForest((
            HistoryNode('r', 'r', ('before', 'J'), 'chance', (Edge('go', 'c', F(1)),)),
            HistoryNode('c', 'c', ('current', 'J'), 'us', (Edge('act', 't'),)), terminal('t', 1)))
        opponent = PrivateHistory().observe('unchanged')
        before = PrivateHistory().observe('before')
        current = before.observe('current')
        evidence = {'r': (before, opponent), 'c': (current, opponent),
                    't': (current.act('act').observe('terminal'), opponent.observe('terminal'))}
        with self.assertRaisesRegex(ValueError, 'antichain frontier'):
            snapshot(forest, {'r': 1}, {(0, 'current'): {'act': 1}}, evidence=evidence)


if __name__ == '__main__':
    unittest.main()
