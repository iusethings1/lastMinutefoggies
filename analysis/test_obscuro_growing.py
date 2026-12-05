"""Actual native incremental game/expansion regressions."""
from fractions import Fraction as F
import random
import unittest

from analysis.obscuro_growing import (
    GrowthChild, Expansion, NativeGrowingSearch, ChessExpander, _ExpansionStats,
)
from analysis.obscuro_chess_game import ExactBelief, ResourceLimit, _infoset
from analysis.obscuro_kluss import HistoryNode, HistoryForest
from analysis.obscuro_partial import PartialBlueprint, evaluate_partial
from analysis.obscuro_resolve import RootGroup, SharedContinuation
from analysis.obscuro_reuse import PrivateHistory, freeze_blueprint


def fixture(*, gadget=True, max_nodes=30):
    own = PrivateHistory().observe('initial-own')
    opponents = {h: PrivateHistory().observe('opponent-'+h) for h in ('A', 'B')}
    nodes = tuple(HistoryNode(h, h, ('I', 'J'+h), 'leaf', value_us=0) for h in ('A', 'B'))
    evidence = {h: (own, opponents[h]) for h in ('A', 'B')}
    saved = freeze_blueprint(HistoryForest(nodes), {'A': F(1, 2), 'B': F(1, 2)}, {}, evidence,
                            version='initial', objective='hidden-root-matching-pennies')
    def provider(h):
        children = []
        for action, value in zip(('a', 'b'), (1, -1) if h == 'A' else (-1, 1)):
            private = (own.act(action).observe('done'), opponents[h].observe('done'))
            child = HistoryNode(h+action, h+action, ('U'+action, 'O'+h),
                                'terminal', value_us=value)
            children.append(GrowthChild(action, child, private))
        return Expansion(tuple(children))
    partial = PartialBlueprint(saved, {'A': 0, 'B': 0})
    if gadget:
        groups = tuple(RootGroup('J'+h, (h,), ((h, F(1)),), 0, F(1, 2), 'fixture') for h in ('A', 'B'))
        source = SharedContinuation(saved, groups)
    else:
        source = partial
    return NativeGrowingSearch(source, {'A': 0, 'B': 0}, provider,
                               plain=not gadget, max_nodes=max_nodes, seed=3)


class GrowingTests(unittest.TestCase):
    def test_one_history_expands_without_forcing_shared_neighbor(self):
        s = fixture()
        s.expand_history('A', initial=True)
        captured = s.snapshot()
        self.assertEqual(captured.snapshot.forest.by_id()['B'].role, 'leaf')
        self.assertEqual(captured.boundary_map(), {'B': 0})
        evaluation = evaluate_partial(captured).infoset_map()[(0, 'I')]
        self.assertEqual(dict(evaluation.action_cfvs_us), {'a': F(1, 2), 'b': F(-1, 2)})
        self.assertEqual(evaluation.cfv_us, F(1, 2))

    def test_growth_preserves_native_id_regret_and_predictor_at_shared_info(self):
        s = fixture()
        s.expand_history('A', initial=True)
        s.step()
        iset = s.infosets[(0, 'I')]
        before = tuple((s.engine.regret_get(iset, i), s.engine.last_regret_get(iset, i),
                        s.engine.visit_count_get(iset, i)) for i in range(2))
        old_ids = dict(s.node_ids)
        s.expand_history('B')
        self.assertEqual(before, tuple((s.engine.regret_get(iset, i), s.engine.last_regret_get(iset, i),
                                       s.engine.visit_count_get(iset, i)) for i in range(2)))
        self.assertTrue(all(s.node_ids[h] == i for h, i in old_ids.items()))
        self.assertEqual(s.revision, 2)

    def test_learned_root_and_continuation_converge_in_hidden_matching_game(self):
        s = fixture()
        s.expand_history('A', initial=True)
        s.expand_history('B', initial=True)
        for _ in range(1000):
            receipt = s.step()
        self.assertAlmostEqual(float(receipt.policy[(0, 'I')]['a']), .5, places=5)
        self.assertAlmostEqual(float(receipt.maxmargin_policy['JA']), .5, places=5)
        self.assertLess(max(abs(float(x)) for x in receipt.group_values_us), 1e-5)
        self.assertEqual(evaluate_partial(s.snapshot()).root_value_us, 0)

    def test_plain_initial_game_never_constructs_fake_gadget(self):
        s = fixture(gadget=False)
        s.expand_history('A', initial=True)
        s.expand_history('B', initial=True)
        result = s.step()
        self.assertIsNone(result.resolve_enter)
        self.assertIsNone(result.maxmargin_policy)
        self.assertEqual(s.root_weights(), (F(1, 2), F(1, 2)))
        self.assertEqual(evaluate_partial(s.snapshot()).root_value_us, 0)

    def test_new_nodes_wait_for_solver_and_bootstrap_is_explicit(self):
        s = fixture()
        with self.assertRaises(ValueError):
            s.expand_history('A')
        self.assertIsNone(s.expand_one(0))
        s.step()
        self.assertIsNotNone(s.expand_one(0))
        with self.assertRaises(ValueError):
            s.expand_history('B', initial=True)

    def test_node_limit_is_explicit_and_does_not_replace_valid_model(self):
        s = fixture(max_nodes=3)
        before = s.snapshot().profile_id
        with self.assertRaises(ResourceLimit):
            s.expand_history('A', initial=True)
        self.assertEqual(s.snapshot().profile_id, before)
        self.assertEqual(s.nodecount, 2)
        self.assertEqual(s.revision, 0)
        self.assertEqual(s.resource_status, 'tree-node-limit')

    def test_root_and_action_receipts_are_read_only(self):
        s = fixture()
        s.expand_history('A', initial=True)
        receipt = s.step()
        with self.assertRaises(TypeError):
            receipt.resolve_enter['JA'] = 1
        with self.assertRaises(TypeError):
            receipt.policy[(0, 'I')]['a'] = 0

    def test_partial_initial_actor_and_missing_provider_rejected(self):
        s = fixture()
        with self.assertRaises(ValueError):
            NativeGrowingSearch(s.continuation, {'A': 0}, s.expander)
        with self.assertRaises(ValueError):
            NativeGrowingSearch(s.continuation, {'A': 0, 'B': 0}, None)

    def test_mutable_numeric_child_cannot_change_native_snapshot_after_capture(self):
        class Mutable:
            def __init__(self, value): self.value = value
            def __str__(self): return str(self.value)
            def __float__(self): return float(self.value)
        s = fixture()
        original = s.expander
        value = Mutable(F(1, 2))
        def provider(h):
            expansion = original(h)
            from dataclasses import replace
            first = expansion.children[0]
            first = GrowthChild(first.action, replace(first.node, value_us=value), first.evidence)
            return Expansion((first,)+expansion.children[1:])
        s.expander = provider
        s.expand_history('A', initial=True)
        value.value = -1
        snapshot = s.snapshot()
        self.assertEqual(snapshot.snapshot.forest.by_id()['Aa'].value_us, F(1, 2))
        self.assertEqual(s.engine.root_node_values([s.node_ids['Aa']], True), [.5])

    def test_virtual_opponent_root_puct_uses_margin_including_nonuniform_alternate(self):
        from dataclasses import replace
        s = fixture()
        groups = tuple(replace(g, alternate_us=F(1) if g.infoset == 'JB' else F(0)) for g in s.groups)
        s.groups = groups
        class PickMax:
            def random(self): return .9
        s.step()
        selected = s.expand_one(1, PickMax())
        self.assertEqual(selected, 'B')

    def test_continuous_expansion_root_weights_retain_absolute_mass(self):
        from dataclasses import replace
        s = fixture()
        s.groups = tuple(replace(g, opponent_sequence_reach=F(9,10) if g.infoset == 'JA' else F(1,10)) for g in s.groups)
        from analysis.obscuro_resolve import resolve_distribution
        s.alpha = dict(resolve_distribution(s.groups).alpha)
        s.root_policies = lambda: ({'JA':F(1,5),'JB':F(3,5)}, {'JA':F(1,4),'JB':F(3,4)})
        self.assertEqual(s.root_weights(), (F(23,125), F(51,125)))
        self.assertEqual(sum(s.root_weights()), F(74,125))
        self.assertIsNone(s.expand_one(0))
        self.assertEqual(s._root_stats.visits, 0)

    def test_zero_root_reach_does_not_create_nonexplorer_zero_q_samples(self):
        from dataclasses import replace
        old = fixture()
        evidence = {h:(PrivateHistory().observe('our-'+h), pair[1])
                    for h,pair in old.evidence.items()}
        nodes = tuple(replace(n,infosets=('I'+n.history,n.infosets[1])) for n in old.nodes.values())
        saved = freeze_blueprint(HistoryForest(nodes), dict(old.base.root_weights), {}, evidence,
                                version='distinct',objective='zero-cf-test')
        groups = tuple(replace(g,alternate_us=F(2) if g.infoset=='JB' else F(0)) for g in old.groups)
        def provider(h):
            result=[]
            for a in ('a','b'):
                private=(evidence[h][0].act(a).observe('end'),evidence[h][1].observe('end'))
                n=HistoryNode(h+a,h+a,('U'+h+a,'O'+h),'terminal',value_us=0)
                result.append(GrowthChild(a,n,private))
            return Expansion(tuple(result))
        s=NativeGrowingSearch(SharedContinuation(saved,groups),{'A':0,'B':0},provider)
        s.expand_history('A',initial=True)
        s.expand_history('B',initial=True)
        s.step()
        s.root_policies=lambda:({'JA':F(1),'JB':F(0)},{'JA':F(1,2),'JB':F(1,2)})
        class ChoosePUCT:
            def random(self):return .9
        self.assertIsNone(s.expand_one(1,ChoosePUCT()))  # visits B then terminal child
        self.assertNotIn((0,'IB'),s._stats)
        self.assertEqual(s._root_stats.chosen['JB'],1)
        self.assertNotIn((0,'IB'),s._conditional()[1])

    def test_nonfinite_native_alternate_rejected_before_iteration(self):
        from dataclasses import replace
        s = fixture()
        groups = tuple(replace(g, alternate_us=F(10**400)) for g in s.groups)
        with self.assertRaises(ValueError):
            NativeGrowingSearch(SharedContinuation(s.base,groups),{'A':0,'B':0},s.expander)

    def test_inconsistent_later_shared_action_set_does_not_mutate_tree(self):
        from dataclasses import replace
        s = fixture()
        s.expand_history('A',initial=True)
        s.step()
        before = s.snapshot().profile_id
        original = s.expander
        def provider(h):
            expansion = original(h)
            changed = replace(expansion.children[1], action='c')
            return Expansion((expansion.children[0], changed))
        s.expander = provider
        with self.assertRaises(ValueError):
            s.expand_history('B')
        self.assertEqual(s.snapshot().profile_id,before)
        self.assertEqual(s.nodecount,4)

    def test_invalid_edge_evidence_cannot_be_published(self):
        from dataclasses import replace
        s=fixture()
        original=s.expander
        def provider(h):
            expansion=original(h)
            child=expansion.children[0]
            # The actor forgot the selected action despite a plausible value.
            child=replace(child,evidence=(s.evidence[h][0].observe('done'),child.evidence[1]))
            return Expansion((child,)+expansion.children[1:])
        s.expander=provider
        before=s.snapshot().profile_id
        with self.assertRaises(ValueError):
            s.expand_history('A',initial=True)
        self.assertEqual(s.snapshot().profile_id,before)
        self.assertEqual(s.nodecount,2)

    def test_terminal_promotion_and_invalid_player_rejected(self):
        s = fixture()
        s.expand_history('A', initial=True)
        with self.assertRaises(ValueError):
            s.expand_history('Aa')
        for bad in (True, -1, 2):
            with self.assertRaises(ValueError):
                s.expand_one(bad)

    def test_expansion_alternates_players_on_attempts(self):
        s = fixture()
        calls = []
        s.expand_one = lambda player, rng: calls.append(player)
        for _ in range(4):
            s.expand_next()
        self.assertEqual(calls, [0, 1, 0, 1])


class ExpansionPolicyTests(unittest.TestCase):
    def test_puct_uses_current_value_and_can_explore_zero_cfr_action(self):
        class PuctRng:
            def random(self): return .9
        stats = _ExpansionStats(('a', 'b'))
        selected = stats.choose({'a': 0, 'b': 1}, {'a': 1, 'b': 0}, PuctRng(), True)
        self.assertEqual(selected, 'b')
        self.assertEqual(stats.visits, 1)
        self.assertEqual(stats.chosen, {'a': 0, 'b': 1})
        self.assertEqual(stats.sum, {'a': 0, 'b': 1})
        self.assertAlmostEqual(stats.variance('b'), F(8, 9))

    def test_unselected_action_keeps_prior_variance_and_does_not_starve(self):
        class PuctRng:
            def random(self): return .9
        stats = _ExpansionStats(('a', 'b'))
        for _ in range(20):
            stats.record({'a': 1, 'b': -1}, 'a')
        self.assertEqual(stats.variance('b'), 1)
        self.assertEqual(stats.sum['b'], 0)
        self.assertEqual(stats.choose({'a': 1, 'b': -1}, {'a': 1, 'b': 0}, PuctRng(), True), 'b')

    def test_uniform_branch_is_uniform_over_support_not_probability(self):
        class SupportRng:
            def random(self): return .1
            def choice(self, support):
                self.support = support
                return support[-1]
        rng = SupportRng()
        stats = _ExpansionStats(('a', 'b', 'c'))
        self.assertEqual(stats.choose(dict(a=0,b=0,c=0), dict(a=F(99,100),b=F(1,100),c=0), rng, True), 'b')
        self.assertEqual(rng.support, ['a', 'b'])


class ChessGrowthTests(unittest.TestCase):
    def test_actual_chess_expands_one_parent_and_preserves_private_evidence(self):
        belief = ExactBelief.initial(True)
        record = belief.histories[0]
        infos = tuple(_infoset(p, record.private[p]) for p in (0, 1))
        leaf = HistoryNode(record.history, record.fen, infos, 'leaf', value_us=0)
        snapshot = freeze_blueprint(HistoryForest((leaf,)), {record.history: 1}, {},
            {record.history: record.private}, version='root', objective='chess-growing')
        provider = ChessExpander({record.history: record}, lambda b, c: 0, True)
        s = NativeGrowingSearch(PartialBlueprint(snapshot, {record.history:0}),
                                expander=provider, plain=True, seed=1)
        s.expand_history(record.history, initial=True)
        self.assertEqual(s.nodecount, 21)
        self.assertEqual(len(s.actions), 1)
        self.assertEqual(len(s.records), 21)
        first = s.step()
        self.assertEqual(len(first.policy[(0, infos[0])]), 20)
        self.assertEqual(len(s.snapshot().boundary_actors), 20)
        selected = s.expand_one(0)
        self.assertTrue(selected.startswith('start/'))
        self.assertGreater(s.nodecount, 21)
        evaluate_partial(s.snapshot())

    def test_failed_chess_expansion_does_not_publish_extra_records(self):
        belief = ExactBelief.initial(True)
        record = belief.histories[0]
        leaf = HistoryNode(record.history, record.fen, tuple(_infoset(p, record.private[p]) for p in (0,1)), 'leaf', value_us=0)
        snapshot = freeze_blueprint(HistoryForest((leaf,)), {record.history:1}, {},
            {record.history:record.private}, version='root', objective='limit')
        provider = ChessExpander({record.history:record}, lambda b,c:0, True)
        s = NativeGrowingSearch(PartialBlueprint(snapshot, {record.history:0}), expander=provider, plain=True,max_nodes=10)
        with self.assertRaises(ResourceLimit):
            s.expand_history(record.history, initial=True)
        self.assertEqual(set(provider.records), {'start'})
        self.assertEqual(s.nodecount, 1)


if __name__ == '__main__':
    unittest.main()
