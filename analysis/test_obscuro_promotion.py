"""Safe in-place native leaf promotion for incremental growing-tree search."""
import importlib
import random
import unittest


class PromotionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.native = importlib.import_module('fow_rust')
        state = random.Random(1204).getstate()[1]
        cls.state = state
        if not callable(getattr(cls.engine(), 'promote_node', None)):
            raise RuntimeError('Rebuild native extension with promote_node')

    @classmethod
    def engine(cls):
        return cls.native.EqEngine(list(cls.state[:624]), cls.state[624])

    def leaf(self, e, value, info=999):
        return e.add_node(True, False, value, 0.0, info)

    def decision(self, e, info, owner=True, values=(1., -1.), keys=(10, 11)):
        node = e.add_node(owner, False, 0., 0., info)
        children = [self.leaf(e, value) for value in values]
        e.link_children(node, list(keys), children)
        return node

    def state_at(self, e, info, keys=(10, 11)):
        return (e.visits_get(info), tuple(tuple(getattr(e, name)(info, k) for k in keys)
            for name in ('regret_get', 'last_regret_get', 'last_strategy_get',
                         'visit_count_get', 'value_sum_get', 'value_sq_sum_get')))

    def test_promotion_preserves_parent_id_and_existing_optimizer(self):
        e = self.engine()
        old = self.decision(e, 0)
        e.equilibrium_pass_frozen([old], True, True, [1.])
        target = self.leaf(e, .25)
        parent = e.add_node(True, False, 0., 0., 1)
        e.link_children(parent, [42], [target])
        self.assertEqual(e.root_node_values([parent], True), [.25])
        children = [self.leaf(e, v) for v in (.2, .8)]
        before = self.state_at(e, 0)
        e.promote_node(target, True, 0, [10, 11], children)
        self.assertEqual(e.node_children(parent), ([42], [target]))
        self.assertEqual(e.node_children(target), ([10, 11], children))
        self.assertEqual(e.node_infoset(target), 0)
        self.assertEqual(self.state_at(e, 0), before)
        self.assertEqual(e.root_node_values([parent], True), [.2])
        e.equilibrium_pass_frozen([parent], True, True, [1.])
        self.assertGreater(e.visits_get(0), before[0])
        self.assertGreater(e.last_regret_get(0, 11), 0)

    def test_new_infoset_can_be_seeded_after_promotion(self):
        e = self.engine()
        target = self.leaf(e, -.5)
        children = [self.leaf(e, x) for x in (.75, -.25)]
        e.promote_node(target, False, 7, [10, 11], children)
        self.assertFalse(e.node_to_move_white(target))
        self.assertEqual(e.current_strategy(7, [10, 11]), [.5, .5])
        e.seed_regret(7, 11, 1.)
        self.assertEqual(e.root_node_values([target], True), [-.25])
        self.assertEqual(e.visits_get(7), 0)
        self.assertEqual(e.last_regret_get(7, 11), 0)

    def test_invalid_target_terminal_expanded_chance_and_board_owned(self):
        e = self.engine()
        child = self.leaf(e, 1.)
        terminal = e.add_node(True, True, 0., 1., 0)
        expanded = self.decision(e, 0)
        chance = e.add_chance_node([1.], [child])
        board = e.add_root_from_fen('rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1')
        for target in (999999, terminal, expanded, chance, board):
            with self.subTest(target=target), self.assertRaises(ValueError):
                e.promote_node(target, True, 3, [10], [child])

    def test_self_edge_and_descendant_back_edge_rejected_atomically(self):
        e = self.engine()
        target = self.leaf(e, .25)
        ancestor = e.add_node(True, False, 0., 0., 0)
        e.link_children(ancestor, [42], [target])
        for children in ([target], [ancestor]):
            before = (e.node_children(target), e.node_infoset(target), e.node_leaf_value(target), tuple(e.tree_kluss_sizes()))
            with self.assertRaises(ValueError):
                e.promote_node(target, False, 7, [10], children)
            self.assertEqual((e.node_children(target), e.node_infoset(target), e.node_leaf_value(target), tuple(e.tree_kluss_sizes())), before)

    def test_bad_action_shape_owner_and_stale_state_are_rejected(self):
        e = self.engine()
        self.decision(e, 0)
        target = self.leaf(e, .25)
        children = [self.leaf(e, 1.), self.leaf(e, -1.)]
        cases = ((False, 0, [10, 11], children),
                 (True, 0, [10, 12], children),
                 (True, 3, [10, 10], children),
                 (True, 3, [], []),
                 (True, 3, [10], children),
                 (True, 3, [10], [99999]))
        for owner, info, keys, kids in cases:
            with self.subTest(info=info, keys=keys), self.assertRaises(ValueError):
                e.promote_node(target, owner, info, keys, kids)
            self.assertEqual(e.node_children(target), ([], []))
            self.assertEqual(e.node_infoset(target), 999)
        e.seed_regret(4, 99, 3.)
        with self.assertRaises(ValueError):
            e.promote_node(target, True, 4, [10, 11], children)
        self.assertEqual(e.regret_get(4, 99), 3.)

    def test_malformed_child_graph_and_nonfinite_values_rejected(self):
        e = self.engine()
        target = self.leaf(e, .25)
        cyclic = e.add_node(True, False, 0., 0., 1)
        e.link_children(cyclic, [42], [cyclic])
        nan = self.leaf(e, float('nan'))
        conflict_a = self.decision(e, 2, values=(1., -1.))
        conflict_b = self.decision(e, 2, owner=False, values=(1., -1.))
        for child in (cyclic, nan, e.add_chance_node([.5, .5], [conflict_a, conflict_b])):
            with self.assertRaises(ValueError):
                e.promote_node(target, True, 3, [10], [child])
            self.assertEqual(e.node_children(target), ([], []))
        with self.assertRaises(ValueError):
            e.promote_node(nan, True, 3, [10], [target])

    def test_chance_descendant_and_acyclic_shared_children_are_valid(self):
        e = self.engine()
        target = self.leaf(e, 0.)
        one, minus = self.leaf(e, 1.), self.leaf(e, -1.)
        chance = e.add_chance_node([.25, .75], [one, minus])
        # Repeated immutable descendants are valid native DAGs; callers still
        # own perfect-recall history identity and must not alias observations.
        e.promote_node(target, True, 3, [10, 11], [chance, chance])
        self.assertEqual(e.root_node_values([target], True), [-.5])
        e.equilibrium_pass_frozen([target], True, True, [1.])
        self.assertEqual(e.current_strategy(3, [10, 11]), [.5, .5])

    def test_explicit_scope_remains_explicit_after_promotion(self):
        e = self.engine()
        target = self.leaf(e, .4)
        inner = self.decision(e, 1)
        e.set_solve_scope([target])
        e.promote_node(target, True, 0, [42], [inner])
        self.assertEqual(set(e.kluss_keep_snapshot()), {target})
        e.equilibrium_pass_frozen([target], True, True, [1.])
        self.assertEqual(e.visits_get(1), 0)
        e.set_solve_scope([target, inner] + e.node_children(inner)[1])
        e.equilibrium_pass_frozen([target], True, True, [1.])
        self.assertGreater(e.visits_get(1), 0)


if __name__ == '__main__':
    unittest.main()
