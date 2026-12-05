"""Native solver aggregation and scoped-game regression gates.

Run with the built native runtime and vendored PYTHONPATH; see
docs/obscuro_native_readiness_review.md. These checks are separate from the
standalone P1–P6 reference suite. A failure of the current KLUSS-mask path does
not rule out an adapter constructing a correctly scoped fresh tree.
"""

from __future__ import annotations

import importlib
import random
import unittest


class NativeParityPrerequisites(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Missing/wrong native environments are errors, never silent skips.
        cls.native = importlib.import_module("fow_rust")
        cls.words = random.Random(1204).getstate()[1]
        engine = cls.new_engine()
        required = (
            "add_node", "link_children", "equilibrium_pass_with",
            "current_strategy", "root_node_values", "regret_get",
            "add_root_from_fen", "expand_node", "set_kluss_keep_from",
            "kluss_keep_snapshot", "node_infoset", "visits_get",
            "reset_tree", "tree_kluss_sizes",
        )
        missing = [name for name in required if not callable(getattr(engine, name, None))]
        if missing:
            raise RuntimeError(f"Native runtime lacks required APIs: {missing}")
        if tuple(engine.tree_kluss_sizes()) != (0, 0):
            raise RuntimeError("Fresh native engine failed empty-tree health check")

    @classmethod
    def new_engine(cls):
        return cls.native.EqEngine(list(cls.words[:624]), cls.words[624])

    def shared_roots(self, reverse=False):
        engine = self.new_engine()
        roots = []
        for values in ((1.0, -1.0), (-1.0, 1.0)):
            root = engine.add_node(True, False, 0.0, 0.0, 0)
            children = [
                engine.add_node(False, False, value, 0.0, index + 1)
                for index, value in enumerate(values)
            ]
            engine.link_children(root, [10, 11], children)
            roots.append(root)
        engine.equilibrium_pass_with(roots[::-1] if reverse else roots, True, True)
        return engine, roots

    def test_frozen_shared_infoset_aggregate_is_uniform_in_both_root_orders(self):
        # Independent one-iteration oracle: under the initial uniform profile,
        # each root has value 0; equal-weight action advantages cancel exactly.
        payoffs = ((1.0, -1.0), (-1.0, 1.0))
        advantages = [
            sum(row[action] - sum(row) / 2 for row in payoffs)
            for action in range(2)
        ]
        self.assertEqual(advantages, [0.0, 0.0])
        policies = []
        for reverse in (False, True):
            engine, _ = self.shared_roots(reverse)
            policies.append(list(engine.current_strategy(0, [10, 11])))
        self.assertEqual(
            policies, [[0.5, 0.5], [0.5, 0.5]],
            "A frozen-profile aggregate update must cancel and be root-order invariant",
        )

    def test_kluss_excluded_infosets_receive_no_cfr_visits(self):
        engine = self.new_engine()
        root = engine.add_root_from_fen(
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
        )
        chain = [root]
        for _ in range(6):
            children = engine.expand_node(chain[-1], True)
            self.assertTrue(children, "Diagnostic chain must remain expandable")
            chain.append(children[0][3])
        engine.set_kluss_keep_from([root], 2)
        keep = set(engine.kluss_keep_snapshot())
        excluded = [node for node in chain[:-1] if node not in keep]
        self.assertTrue(excluded, "Fixture must contain expanded excluded nodes")
        infosets = [engine.node_infoset(node) for node in excluded]
        self.assertEqual([engine.visits_get(i) for i in infosets], [0] * len(infosets))
        engine.equilibrium_pass_with([root], True, True)
        self.assertEqual(
            [engine.visits_get(i) for i in infosets], [0] * len(infosets),
            "Current KLUSS-mask solve must not update excluded infosets",
        )

    def test_root_values_match_current_profile_without_regret_mutation(self):
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                engine, roots = self.shared_roots(reverse)
                policy = engine.current_strategy(0, [10, 11])
                before = [engine.regret_get(0, key) for key in (10, 11)]
                expected = [policy[0] - policy[1], policy[1] - policy[0]]
                actual = engine.root_node_values(roots, True)
                for value, wanted in zip(actual, expected, strict=True):
                    self.assertAlmostEqual(value, wanted, places=12)
                self.assertEqual(before, [engine.regret_get(0, key) for key in (10, 11)])
                self.assertEqual(list(policy), list(engine.current_strategy(0, [10, 11])))

    def test_clean_reset_removes_tree_and_optimizer_state(self):
        engine, _ = self.shared_roots()
        self.assertEqual(engine.tree_kluss_sizes()[0], 6)
        # Canceling roots now correctly have zero regrets; seed nonzero state
        # explicitly so reset still tests removal of real optimizer data.
        engine.seed_regret(0, 10, 3.0)
        self.assertEqual(engine.regret_get(0, 10), 3.0)
        engine.reset_tree(list(self.words[:624]), self.words[624])
        self.assertEqual(tuple(engine.tree_kluss_sizes()), (0, 0))
        self.assertEqual([engine.regret_get(0, key) for key in (10, 11)], [0.0, 0.0])
        self.assertEqual(list(engine.current_strategy(0, [10, 11])), [0.5, 0.5])


class NativeFrozenRegressions(unittest.TestCase):
    setUpClass = classmethod(NativeParityPrerequisites.setUpClass.__func__)
    new_engine = classmethod(NativeParityPrerequisites.new_engine.__func__)
    def leaf(self, engine, value):
        return engine.add_node(False, False, value, 0.0, 999)

    def decision(self, engine, owner, infoset, values, keys=(10, 11)):
        node = engine.add_node(owner, False, 0.0, 0.0, infoset)
        engine.link_children(node, list(keys), [self.leaf(engine, x) for x in values])
        return node

    def test_chance_probabilities_weight_both_value_and_counterfactual_delta(self):
        e = self.new_engine()
        a = self.decision(e, True, 0, (1.0, -1.0))
        b = self.decision(e, True, 0, (-1.0, 1.0))
        root = e.add_chance_node([.25, .75], [a, b])
        self.assertEqual(e.equilibrium_pass_frozen([root], True, True, [1.0]), [0.0])
        self.assertEqual([e.last_regret_get(0, k) for k in (10, 11)], [-.5, .5])
        self.assertEqual(e.current_strategy(0, [10, 11]), [0.0, 1.0])
        self.assertEqual(e.root_node_values([root], True), [.5])

    def test_opponent_realization_reach_weights_shared_descendant(self):
        e = self.new_engine()
        a = self.decision(e, True, 1, (1.0, -1.0))
        b = self.decision(e, True, 1, (-1.0, 1.0))
        root = e.add_node(False, False, 0.0, 0.0, 0)
        e.link_children(root, [20, 21], [a, b])
        e.seed_regret(0, 20, .75)
        e.seed_regret(0, 21, .25)
        e.equilibrium_pass_frozen([root], True, True, [1.0])
        self.assertEqual([e.last_regret_get(1, k) for k in (10, 11)], [.5, -.5])
        self.assertEqual(e.current_strategy(1, [10, 11]), [1.0, 0.0])
        self.assertEqual([e.regret_get(0, k) for k in (20, 21)], [.75, .25])

    def test_own_realization_reach_is_excluded_from_counterfactual_delta(self):
        e = self.new_engine()
        child = self.decision(e, True, 1, (1.0, -1.0))
        root = e.add_node(True, False, 0.0, 0.0, 0)
        e.link_children(root, [20, 21], [child, self.leaf(e, 0.0)])
        e.seed_regret(0, 20, 0.)
        e.seed_regret(0, 21, .75)
        e.equilibrium_pass_frozen([root], True, True, [1.0])
        self.assertEqual([e.last_regret_get(1, k) for k in (10, 11)], [1.0, -1.0])
        # Frozen child was uniform, so both root action values were zero.
        self.assertEqual([e.last_regret_get(0, k) for k in (20, 21)], [0.0, 0.0])

    def test_opponent_pov_terminal_and_nonterminal_leaf_signs(self):
        e = self.new_engine()
        root = e.add_node(False, False, 0.0, 0.0, 0)
        terminal = e.add_node(True, True, 0.0, .8, 1)
        boundary = self.leaf(e, -.4)  # stored WHITE perspective
        e.link_children(root, [10, 11], [terminal, boundary])
        values = e.equilibrium_pass_frozen([root], True, False, [.5])
        self.assertAlmostEqual(values[0], -.2)
        for actual, wanted in zip([e.last_regret_get(0,k) for k in (10,11)], [-.3,.3]):
            self.assertAlmostEqual(actual, wanted)

    def test_all_full_cfv_entrypoints_aggregate_and_ignore_root_permutation(self):
        methods = ('equilibrium_pass_with', 'equilibrium_pass_weighted',
                   'equilibrium_pass_weighted_values', 'equilibrium_pass_merged',
                   'equilibrium_pass_merged_weighted', 'equilibrium_pass_reach')
        for method in methods:
            for reverse in (False, True):
                with self.subTest(method=method, reverse=reverse):
                    e = self.new_engine()
                    roots = [self.decision(e, True, 0, row) for row in ((1.,-1.),(-1.,1.))]
                    roots = roots[::-1] if reverse else roots
                    args = [roots, True]
                    if method == 'equilibrium_pass_with': args += [True]
                    elif method == 'equilibrium_pass_reach': args += [[1.,1.],[1.,1.]]
                    elif 'weighted' in method: args += [[1.,1.]]
                    getattr(e, method)(*args)
                    self.assertEqual(e.current_strategy(0,[10,11]), [.5,.5])
                    self.assertEqual([e.last_regret_get(0,k) for k in (10,11)], [0.,0.])

    def test_weighted_values_are_frozen_before_any_root_update(self):
        e = self.new_engine()
        a = self.decision(e,True,0,(1.,-1.))
        b = self.decision(e,True,0,(-1.,1.))
        self.assertEqual(e.equilibrium_pass_weighted_values([a,b],True,[.25,.75]), [0.,0.])
        self.assertEqual([e.last_regret_get(0,k) for k in (10,11)], [-.5,.5])

    def test_explicit_scope_excluded_component_cannot_change_values_or_regrets(self):
        records = []
        for deep in (-100.,100.):
            e = self.new_engine()
            excluded = e.add_node(False,False,.2,0.,1)
            e.link_children(excluded,[10,11],[self.leaf(e,deep),self.leaf(e,-deep)])
            root = e.add_node(True,False,0.,0.,0)
            e.link_children(root,[10,11],[excluded,self.leaf(e,-.2)])
            e.set_solve_scope([root])
            e.equilibrium_pass_with([root],True,True)
            records.append((e.current_strategy(0,[10,11]),e.root_node_values([root],True),
                            [e.last_regret_get(0,k) for k in (10,11)]))
            self.assertEqual(e.visits_get(1),0)
        self.assertEqual(records[0],records[1])
        self.assertEqual(records[0],([1.,0.],[.2],[.2,-.2]))

    def test_invalid_weights_chance_and_infoset_actions_rejected_before_mutation(self):
        e = self.new_engine()
        a = self.decision(e,True,0,(1.,-1.))
        b = self.decision(e,True,0,(1.,-1.),keys=(10,12))
        for weights in ([],[-1.], [float('nan')], [float('inf')]):
            with self.assertRaises(ValueError): e.equilibrium_pass_frozen([a],True,True,weights)
        with self.assertRaises(ValueError): e.equilibrium_pass_frozen([a,b],True,True,[1.,1.])
        self.assertEqual(e.visits_get(0),0)
        for probs, children in (([.2,.2],[a,b]),([1.1,-.1],[a,b]),([1.],[99999])):
            with self.assertRaises(ValueError): e.add_chance_node(probs,children)
        with self.assertRaises(ValueError): e.set_solve_scope([99999])

    def test_chance_selection_uses_fixed_probabilities_and_not_fake_infoset(self):
        e = self.new_engine()
        a, b = self.leaf(e,.2), self.leaf(e,.8)
        root = e.add_chance_node([0.,1.],[a,b])
        for _ in range(10): self.assertEqual(e.select_leaf(root,True),b)
        self.assertEqual(e.visits_get(0),0)

    def test_excluded_expanded_root_is_a_selection_boundary(self):
        e = self.new_engine()
        child = self.leaf(e,.8)
        root = e.add_node(True,False,.2,0.,0)
        e.link_children(root,[10],[child])
        e.set_solve_scope([child])
        self.assertEqual(e.root_node_values([root],True),[.2])
        self.assertIsNone(e.select_leaf(root,True))
        self.assertEqual(e.root_child_values([root],True),[[]])

    def test_chance_relink_cannot_silently_drop_probability_mass(self):
        e = self.new_engine()
        a,b = self.leaf(e,.5), self.leaf(e,.8)
        root = e.add_chance_node([.5,.5],[a,b])
        for children in ([a], [], [a,b,a]):
            with self.assertRaisesRegex(ValueError,'Chance'):
                e.link_children(root,list(range(len(children))),children)
        self.assertEqual(e.equilibrium_pass_frozen([root],True,True,[1.]),[.65])
        self.assertEqual(e.root_node_values([root],True),[.65])

    def test_zero_opponent_chance_and_root_reach_preserve_unvisited_predictor(self):
        for kind in ('opponent','chance','root'):
            with self.subTest(kind=kind):
                e = self.new_engine()
                child = self.decision(e,True,1,(1.,0.))
                e.seed_regret(1,10,2.)
                e.seed_regret(1,11,2.)
                # Give child a nonzero predictor, then make it unreachable.
                e.equilibrium_pass_frozen([child],True,True,[1.])
                before = (e.visits_get(1), [e.regret_get(1,k) for k in (10,11)],
                          [e.last_regret_get(1,k) for k in (10,11)])
                weight = 1.
                if kind == 'opponent':
                    root = e.add_node(False,False,0.,0.,0)
                    e.link_children(root,[20,21],[child,self.leaf(e,.3)])
                    e.seed_regret(0,21,1.)
                elif kind == 'chance': root = e.add_chance_node([0.,1.],[child,self.leaf(e,.3)])
                else: root,weight = child,0.
                result = e.equilibrium_pass_frozen([root],True,True,[weight])
                after = (e.visits_get(1), [e.regret_get(1,k) for k in (10,11)],
                         [e.last_regret_get(1,k) for k in (10,11)])
                self.assertEqual(before,after)
                self.assertEqual(result,[.75] if kind=='root' else [.3])

    def test_asymmetric_hidden_action_game_converges_to_independent_equilibrium(self):
        e = self.new_engine()
        # White chooses row, Black cannot observe it and shares one column
        # infoset. Hand-solved minimax is row(.5,.5), col(.375,.625), value .5.
        rows=[]
        for values in ((3.,-1.),(-2.,2.)):
            rows.append(self.decision(e,False,1,values,keys=(20,21)))
        root=e.add_node(True,False,0.,0.,0)
        e.link_children(root,[10,11],rows)
        for _ in range(1000): e.equilibrium_pass_with([root],True,True)
        row=e.current_strategy(0,[10,11]); col=e.current_strategy(1,[20,21])
        for actual,wanted in zip(row,[.5,.5]): self.assertAlmostEqual(actual,wanted,places=8)
        for actual,wanted in zip(col,[.375,.625]): self.assertAlmostEqual(actual,wanted,places=8)
        self.assertAlmostEqual(e.root_node_values([root],True)[0],.5,places=8)
        our_br=max(3*col[0]-col[1],-2*col[0]+2*col[1])
        opp_br=min(3*row[0]-2*row[1],-row[0]+2*row[1])
        self.assertLess(our_br-opp_br,1e-8)

    def test_first_expansion_seeds_once_and_later_world_preserves_optimizer(self):
        e=self.new_engine()
        first=self.decision(e,True,0,(0.,0.))
        second=self.decision(e,True,0,(0.,0.))
        e.seed_expansion_once(first,[.8,-.2],True)
        self.assertEqual(e.current_strategy(0,[10,11]),[1.,0.])
        # Give both cumulative and predictive state nontrivial values.
        e.seed_regret(0,10,2.)
        e.seed_regret(0,11,2.)
        e.equilibrium_pass_frozen([first],True,True,[1.])
        before=([e.regret_get(0,k) for k in (10,11)],
                [e.last_regret_get(0,k) for k in (10,11)],e.visits_get(0),
                [e.value_sum_get(0,k) for k in (10,11)])
        e.seed_expansion_once(second,[-.9,.9],True)
        after=([e.regret_get(0,k) for k in (10,11)],
               [e.last_regret_get(0,k) for k in (10,11)],e.visits_get(0),
               [e.value_sum_get(0,k) for k in (10,11)])
        self.assertEqual(before,after)
        children=e.node_children(second)[1]
        self.assertEqual([e.node_leaf_value(c) for c in children],[-.9,.9])
        # A full reset makes this genuinely new optimizer state again.
        e.reset_tree(list(self.words[:624]),self.words[624])
        fresh=self.decision(e,True,0,(0.,0.))
        e.seed_expansion_once(fresh,[-.9,.9],True)
        self.assertEqual(e.current_strategy(0,[10,11]),[0.,1.])
        self.assertEqual([e.last_regret_get(0,k) for k in (10,11)],[0.,0.])

    def test_one_time_seed_respects_opponent_pov_and_stable_first_tie(self):
        for values,wanted in (([.7,-.2],[0.,1.]),([.4,.4],[1.,0.])):
            e=self.new_engine()
            root=self.decision(e,False,0,(0.,0.))
            e.seed_expansion_once(root,values,True)
            self.assertEqual(e.current_strategy(0,[10,11]),wanted)

    def test_one_time_seed_rejects_changed_action_set_without_leaf_mutation(self):
        e=self.new_engine()
        first=self.decision(e,True,0,(0.,0.))
        second=self.decision(e,True,0,(.1,.2),keys=(10,12))
        e.seed_expansion_once(first,[.8,-.2],True)
        with self.assertRaisesRegex(ValueError,'action set'):
            e.seed_expansion_once(second,[-.9,.9],True)
        self.assertEqual([e.node_leaf_value(c) for c in e.node_children(second)[1]],[.1,.2])
        self.assertEqual(e.current_strategy(0,[10,11]),[1.,0.])

    def test_legacy_sampled_seed_keeps_historical_reinitialization(self):
        e=self.new_engine()
        first=self.decision(e,True,0,(0.,0.))
        second=self.decision(e,True,0,(0.,0.))
        e.seed_expansion(first,[.8,-.2],True)
        self.assertEqual(e.current_strategy(0,[10,11]),[1.,0.])
        e.seed_expansion(second,[-.9,.9],True)
        self.assertEqual(e.current_strategy(0,[10,11]),[0.,1.])

    def test_actual_growing_solver_routes_fresh_c5_and_legacy_carryover_seeding(self):
        import chess
        from unittest.mock import patch
        from fow_chess.cfr.gt_cfr import solve_multiroot_rust_tree
        native_type=self.native.EqEngine
        class LeafEval:
            eval_wall_ns=0
            children_wall_ns=0
            def evaluate_children(self,board,perspective): return {}
        for full,gadget,infosets,subtree,wanted in (
            (True,False,False,False,'once'),
            (False,True,False,False,'once'),
            (True,False,True,False,'legacy'),
            (True,False,False,True,'legacy'),
            (False,False,False,False,'legacy'),
        ):
            with self.subTest(full=full,gadget=gadget,infosets=infosets,subtree=subtree):
                calls=[]
                class SeedSpy:
                    def __init__(self,*args): self.inner=native_type(*args)
                    def __getattr__(self,name): return getattr(self.inner,name)
                    def seed_expansion(self,*args):
                        calls.append('legacy');return self.inner.seed_expansion(*args)
                    def seed_expansion_once(self,*args):
                        calls.append('once');return self.inner.seed_expansion_once(*args)
                with patch.object(self.native,'EqEngine',SeedSpy):
                    solve_multiroot_rust_tree([chess.Board()], stockfish_eval=LeafEval(),
                        perspective=True,iterations=0,rng=random.Random(7),
                        full_cfv_backprop=full,resolve_gadget=gadget,
                        carryover_infosets=infosets,carryover_subtree=subtree)
                self.assertEqual(calls,[wanted])

    def test_cycle_is_rejected_before_solver_mutation(self):
        e = self.new_engine()
        root = e.add_node(True,False,0.,0.,0)
        e.link_children(root,[10],[root])
        with self.assertRaises(ValueError): e.equilibrium_pass_frozen([root],True,True,[1.])
        self.assertEqual(e.visits_get(0),0)


if __name__ == "__main__":
    unittest.main()
