"""P2 paper-derived scope regressions; standard-library only, no Misty imports."""
from dataclasses import replace
from fractions import Fraction as F
import random
import unittest

from analysis.obscuro_kluss import Edge, HistoryForest, HistoryNode, RootHistory, supplement_current_infoset
from analysis.obscuro_oracle import normal_form, profile_metrics, solve_zero_sum


def leaf(history, value=0, *, state=None):
    return HistoryNode(history, state or history, (f"u/{history}", f"o/{history}"),
                       "terminal", value_us=F(value))


def graph_fixture(depth=6):
    # F04: a--b through us; a--c through opponent; c--d through us;
    # d--e through opponent. Tree edges under c are NOT knowledge links.
    nodes = [HistoryNode('a', 'state-a', ('I', 'X'), 'us',
                         (Edge('left', 'aL'), Edge('right', 'aR'))),
             HistoryNode('b', 'state-b', ('I', 'Y'), 'us',
                         (Edge('left', 'bL'), Edge('right', 'bR'))),
             HistoryNode('c', 'state-c', ('neighbor', 'X'), 'us',
                         (Edge('good', 'chain0'), Edge('bad', 'cBad'))),
             HistoryNode('d', 'state-d', ('neighbor', 'Z'), 'us',
                         (Edge('good', 'dGood'), Edge('bad', 'dBad'))),
             HistoryNode('e', 'state-e', ('other', 'Z'), 'us',
                         (Edge('only', 'eEnd'),)),
             leaf('aL', 1), leaf('aR'), leaf('bL'), leaf('bR', 1),
             leaf('cBad', -1), leaf('dGood', -1000), leaf('dBad', 1000), leaf('eEnd', 500)]
    for i in range(depth):
        name = f'chain{i}'
        if i == depth-1:
            nodes.append(leaf(name, 1))
        else:
            nodes.append(HistoryNode(name, name, (f'u/{name}', f'o/{name}'),
                                     'chance', (Edge('next', f'chain{i+1}', F(1)),)))
    return HistoryForest(tuple(nodes))


class KnowledgeScopeTests(unittest.TestCase):
    def test_f04_strict_knowledge_levels(self):
        forest = graph_fixture()
        self.assertEqual(forest.knowledge_set({'a', 'b'}, 1), {'a', 'b'})
        self.assertEqual(forest.knowledge_set({'a', 'b'}, 2), {'a', 'b', 'c'})
        self.assertEqual(forest.knowledge_set({'a', 'b'}, 3), {'a', 'b', 'c', 'd'})
        self.assertEqual(forest.knowledge_set({'a', 'b'}, 4), {'a', 'b', 'c', 'd', 'e'})

    def test_descendant_closure_is_not_a_knowledge_hop(self):
        forest = graph_fixture(depth=10)
        knowledge = forest.knowledge_set({'a', 'b'}, 2)
        self.assertNotIn('chain0', knowledge)
        scope = forest.subgame({'a', 'b'})
        self.assertTrue({f'chain{i}' for i in range(10)} <= scope.active)
        self.assertNotIn('d', scope.active)
        self.assertNotIn('dBad', scope.active)
        self.assertEqual(scope.frontier, ('a', 'b', 'c'))

    def test_ancestors_are_not_pulled_back_by_descendant_closure(self):
        parent = HistoryNode('parent', 'parent', ('before', 'before-opp'), 'chance',
                             (Edge('go', 'a', F(1)),))
        forest = HistoryForest((parent,) + graph_fixture().nodes)
        self.assertNotIn('parent', forest.subgame({'a', 'b'}).active)

    def test_nonacting_opponent_partition_connects_current_roots_to_neighbor(self):
        scope = graph_fixture().subgame({'a', 'b'})
        self.assertIn('c', scope.knowledge)  # All three are us-to-move.
        self.assertEqual(scope.opponent_root_partitions(), {'X': ('a', 'c'), 'Y': ('b',)})

    def test_ids_in_different_players_namespaces_do_not_connect(self):
        forest = HistoryForest((replace(leaf('a'), infosets=('same', 'one')),
                                replace(leaf('b'), infosets=('two', 'same'))))
        self.assertEqual(forest.knowledge_set({'a'}, 9), {'a'})

    def test_same_state_does_not_merge_history_or_private_information(self):
        forest = graph_fixture()
        nodes = tuple(replace(n, state='same-board') if n.history in ('c', 'd') else n
                      for n in forest.nodes)
        scope = HistoryForest(nodes).subgame({'a', 'b'})
        self.assertIn('c', scope.active)
        self.assertNotIn('d', scope.active)

    def test_input_order_does_not_change_scope(self):
        nodes = list(graph_fixture().nodes)
        expected = HistoryForest(tuple(nodes)).subgame({'a', 'b'})
        random.Random(1203).shuffle(nodes)
        actual = HistoryForest(tuple(nodes)).subgame({'b', 'a'})
        self.assertEqual(actual.active, expected.active)
        self.assertEqual(actual.frontier, expected.frontier)
        self.assertEqual(actual.opponent_root_partitions(), expected.opponent_root_partitions())

    def test_knowledge_reference_matches_independent_all_pairs_shortest_paths(self):
        # Different method: Floyd-Warshall over a fixed adjacency matrix, rather
        # than relational layer expansion or Misty's tree-edge BFS.
        rng = random.Random(31203)
        for _ in range(12):
            nodes = tuple(replace(leaf(str(i)), infosets=(str(rng.randrange(4)), str(rng.randrange(4))))
                          for i in range(8))
            forest = HistoryForest(nodes)
            distance = [[0 if i == j else (1 if any(nodes[i].infosets[p] == nodes[j].infosets[p]
                                                   for p in (0, 1)) else 100)
                         for j in range(8)] for i in range(8)]
            for mid in range(8):
                for i in range(8):
                    for j in range(8):
                        distance[i][j] = min(distance[i][j], distance[i][mid]+distance[mid][j])
            for k in range(1, 7):
                expected = {str(i) for i in range(8) if distance[0][i] < k}
                self.assertEqual(forest.knowledge_set({'0'}, k), expected)

    def test_incomplete_or_wrong_current_infoset_is_rejected(self):
        forest = graph_fixture()
        for current in ({'a'}, {'a', 'c'}, {'missing'}, {'aL'}, set()):
            with self.subTest(current=current), self.assertRaises(ValueError):
                forest.subgame(current)

    def test_invalid_order_and_unknown_seeds_are_rejected(self):
        forest = graph_fixture()
        for k in (0, -1, 1.5, True):
            with self.subTest(k=k), self.assertRaises(ValueError):
                forest.knowledge_set({'a'}, k)
        with self.assertRaises(ValueError):
            forest.knowledge_set({'missing'}, 2)
        with self.assertRaises(ValueError):
            forest.descendants({'missing'})


class ScopedGameTests(unittest.TestCase):
    weights = {'a': F(1, 4), 'b': F(1, 4), 'c': F(1, 2)}

    def test_f05_retained_neighbor_can_improve_over_bad_blueprint(self):
        scope = graph_fixture().subgame({'a', 'b'})
        nf = normal_form(scope.oracle_game(self.weights))
        result = solve_zero_sum(nf.payoffs)
        blueprint_index = next(i for i, plan in enumerate(nf.row_plans)
                               if plan['I'] == 'left' and plan['neighbor'] == 'bad')
        blueprint = [F(i == blueprint_index) for i in range(len(nf.row_plans))]
        old = profile_metrics(nf.payoffs, blueprint, [1])
        self.assertEqual(old.value, F(-1, 4))
        self.assertEqual(result.value, F(3, 4))
        self.assertTrue(all(plan['neighbor'] == 'good' for plan, prob in zip(nf.row_plans, result.row) if prob))
        self.assertEqual(profile_metrics(nf.payoffs, result.row, result.column).nash_gap, 0)

    def test_f05_excluded_payoffs_and_policies_do_not_affect_active_game(self):
        forest = graph_fixture()
        before = normal_form(forest.subgame({'a', 'b'}).oracle_game(self.weights))
        # d shares an infoset with retained c; globally optimizing d could bias
        # their policy, but d is outside the constructed game and contributes zero.
        changed = tuple(replace(n, value_us=F(10**9)) if n.history == 'dGood' else n
                        for n in forest.nodes)
        after = normal_form(HistoryForest(changed).subgame({'a', 'b'}).oracle_game(self.weights))
        self.assertEqual(before, after)
        self.assertEqual(solve_zero_sum(after.payoffs).value, F(3, 4))

    def test_current_infoset_remains_one_shared_policy_across_histories(self):
        nf = normal_form(graph_fixture().subgame({'a', 'b'}).oracle_game(self.weights))
        self.assertEqual(len(nf.row_plans), 4)  # I choices times neighbor choices.
        self.assertTrue(all(set(plan) == {'I', 'neighbor'} for plan in nf.row_plans))

    def test_wrongly_including_excluded_neighbor_reverses_the_shared_policy(self):
        # Counterexample to solving a broader game while only masking expansion.
        scope = graph_fixture().subgame({'a', 'b'}, k=3)
        nf = normal_form(scope.oracle_game({'a': F(1, 8), 'b': F(1, 8),
                                          'c': F(1, 4), 'd': F(1, 2)}))
        result = solve_zero_sum(nf.payoffs)
        self.assertTrue(all(plan['neighbor'] == 'bad' for plan, p in zip(nf.row_plans, result.row) if p))

    def test_frontier_weights_cannot_omit_or_add_roots_or_renormalize(self):
        scope = graph_fixture().subgame({'a', 'b'})
        for weights in ({'a': 1}, {'a': 1, 'b': 1, 'c': 1},
                        {'a': 1, 'b': 0, 'c': 0, 'd': 0}, {'a': 2, 'b': -1, 'c': 0}):
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                scope.oracle_game(weights)

    def test_terminal_draw_and_negative_boundary_values_preserve_utility(self):
        forest = HistoryForest((HistoryNode('r', 's', ('I', 'O'), 'us',
                             (Edge('loss', 'l'), Edge('draw', 'd'))), leaf('l', -1), leaf('d', 0)))
        nf = normal_form(forest.subgame({'r'}).oracle_game({'r': 1}))
        self.assertEqual(nf.payoffs, ((-1,), (0,)))
        self.assertEqual(solve_zero_sum(nf.payoffs).value, 0)

    def test_zero_probability_descendants_remain_in_structural_scope(self):
        forest = HistoryForest((HistoryNode('r', 'r', ('I', 'O'), 'us', (Edge('go', 'ch'),)),
            HistoryNode('ch', 'ch', ('after', 'chance-opp'), 'chance',
                        (Edge('live', 'a', F(1)), Edge('zero', 'b', F(0)))),
            leaf('a', 1), leaf('b', -9999)))
        scope = forest.subgame({'r'})
        self.assertEqual(scope.active, {'r', 'ch', 'a', 'b'})
        nf = normal_form(scope.oracle_game({'r': 1}))
        self.assertEqual(solve_zero_sum(nf.payoffs).value, 1)


def roots(count, *, same_state=False):
    return tuple(RootHistory(f'h{i}', 's0' if same_state else f's{i}', 'I', f'retained-opponent-{i}')
                 for i in range(count))


class SupplementationTests(unittest.TestCase):
    def test_f06_target_is_not_a_cap_on_300_retained_histories(self):
        retained = roots(300)
        result = supplement_current_infoset(retained, [f's{i}' for i in range(400)], our_infoset='I', seed=3)
        self.assertEqual(result.target, 256)
        self.assertEqual(result.roots, retained)
        self.assertEqual(result.sampled, ())

    def test_f06_12_retained_request_244_new_states_without_replacement(self):
        result = supplement_current_infoset(roots(12), [f's{i}' for i in range(400)], our_infoset='I', seed=4)
        self.assertEqual(len(result.sampled), 244)
        self.assertEqual(len({r.state for r in result.roots}), 256)
        self.assertTrue(all(r.opponent_singleton_assumed and r.our_infoset == 'I' for r in result.sampled))
        self.assertEqual(len({r.opponent_infoset for r in result.sampled}), 244)
        self.assertTrue(all(r.opponent_infoset not in {old.opponent_infoset for old in result.retained}
                            for r in result.sampled))

    def test_f06_small_belief_samples_only_remaining_eight(self):
        result = supplement_current_infoset(roots(12), [f's{i}' for i in range(20)], our_infoset='I', seed=5)
        self.assertEqual(result.target, 20)
        self.assertEqual({r.state for r in result.sampled}, {f's{i}' for i in range(12, 20)})

    def test_distinct_retained_histories_sharing_state_are_not_merged(self):
        retained = roots(300, same_state=True)
        result = supplement_current_infoset(retained, ['s0', 's1'], our_infoset='I', seed=1)
        self.assertEqual(result.roots, retained)
        self.assertEqual(len(result.roots), 300)
        self.assertEqual(tuple(r.opponent_infoset for r in result.retained),
                         tuple(r.opponent_infoset for r in retained))

    def test_seed_and_belief_input_order_are_reproducible(self):
        states = [f's{i}' for i in range(600)]
        a = supplement_current_infoset(roots(12), states, our_infoset='I', seed=7)
        b = supplement_current_infoset(roots(12), reversed(states), our_infoset='I', seed=7)
        c = supplement_current_infoset(roots(12), states, our_infoset='I', seed=8)
        self.assertEqual(a, b)
        self.assertNotEqual([r.state for r in a.sampled], [r.state for r in c.sampled])

    def test_sampled_history_ids_do_not_collide_with_retained_ids(self):
        retained = (RootHistory('sample/9/0', 's0', 'I', 'sampled-opponent/sample/9/1'),)
        result = supplement_current_infoset(retained, ['s0', 's1', 's2'], our_infoset='I', seed=9)
        self.assertEqual(len({r.history for r in result.roots}), 3)
        self.assertEqual(len({r.opponent_infoset for r in result.roots}), 3)

    def test_invalid_belief_or_current_history_is_rejected(self):
        for retained, states in ((roots(1), []), (roots(1), ['s0', 's0']),
                                 (roots(1)*2, ['s0']),
                                 ((RootHistory('h', 's0', 'wrong-I', 'O'),), ['s0'])):
            with self.subTest(retained=retained, states=states), self.assertRaises(ValueError):
                supplement_current_infoset(retained, states, our_infoset='I', seed=1)
        with self.assertRaises(ValueError):
            supplement_current_infoset((), ['s0'], our_infoset='I', seed=1, minimum=-1)
        with self.assertRaises(ValueError):
            supplement_current_infoset((), ['s0'], our_infoset='', seed=1)

    def test_empty_belief_has_no_fabricated_sample(self):
        result = supplement_current_infoset((), [], our_infoset='I', seed=1)
        self.assertEqual(result.roots, ())
        self.assertEqual(result.target, 0)


class ForestValidationTests(unittest.TestCase):
    def test_duplicate_history_missing_child_cycle_and_merged_paths_fail(self):
        a = leaf('a')
        bad_forests = [(), (a, a),
                       (HistoryNode('r', 'r', ('I', 'O'), 'us', (Edge('x', 'missing'),)),),
                       (HistoryNode('r', 'r', ('I', 'O'), 'us', (Edge('x', 'r'),)),),
                       (HistoryNode('r', 'r', ('I', 'O'), 'us',
                                    (Edge('x', 'a'), Edge('y', 'a'))), a)]
        for nodes in bad_forests:
            with self.subTest(nodes=nodes), self.assertRaises(ValueError):
                HistoryForest(nodes)

    def test_inconsistent_actions_missing_values_and_bad_probabilities_fail(self):
        bad_forests = [
            (replace(leaf('a'), value_us=None),),
            (HistoryNode('a', 'a', ('I', 'O'), 'chance', (Edge('x', 'b', F(1, 2)),)), leaf('b')),
            (HistoryNode('a', 'a', ('I', 'O'), 'us', (Edge('x', 'b', F(1)),)), leaf('b')),
            (HistoryNode('a', 'a', ('I', 'O'), 'us', (Edge('x', 'c'),)),
             HistoryNode('b', 'b', ('I', 'P'), 'us', (Edge('y', 'd'),)), leaf('c'), leaf('d'))]
        for nodes in bad_forests:
            with self.subTest(nodes=nodes), self.assertRaises(ValueError):
                HistoryForest(nodes)


if __name__ == '__main__':
    unittest.main()
