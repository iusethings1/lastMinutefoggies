"""Growing receipt identity, private-world completeness and revision gates."""
from dataclasses import replace
from fractions import Fraction as F
import unittest

from analysis.obscuro_commit import TimedStep, commit_last
from analysis.obscuro_growing_commit import GrowingGadgetSearch
from analysis.obscuro_kluss import Edge, HistoryForest, HistoryNode
from analysis.obscuro_partial import PartialBlueprint
from analysis.obscuro_resolve import SharedContinuation
from analysis.test_obscuro_resolve import fixture_group
from analysis.test_obscuro_reuse import snapshot, terminal


def game(expanded=False):
    a = HistoryNode('a', 'a', ('I', 'Ja'), 'us', (Edge('L', 'al'), Edge('R', 'ar')))
    b = HistoryNode('b', 'b', ('I', 'Jb'), 'leaf', value_us=0)
    nodes = [a, b, terminal('al', 0), terminal('ar', 0)]
    if expanded:
        nodes[1] = replace(b, role='us', value_us=None, edges=(Edge('L', 'bl'), Edge('R', 'br')))
        nodes.extend((terminal('bl', 1), terminal('br', -1)))
    old = snapshot(HistoryForest(tuple(nodes)), {'a': F(1, 2), 'b': F(1, 2)},
                   {(0, 'I'): {'L': F(1, 2), 'R': F(1, 2)}})
    return PartialBlueprint(old, {} if expanded else {'b': 0})


def setup():
    partial = game()
    shared = SharedContinuation(partial.snapshot, (fixture_group('Ja', 'a'), fixture_group('Jb', 'b')))
    return GrowingGadgetSearch(shared, partial.boundary_actors)


def step(search, t=6):
    return TimedStep(search.step({'Ja': 0, 'Jb': 0}, {'Ja': F(1, 2), 'Jb': F(1, 2)}), t)


def commit(search, timed, **kwargs):
    return commit_last(search, search.continuation, 'I', timed, budget_seconds=10,
                       legal_actions=('L', 'R'), seed=1, current_histories=('a', 'b'), **kwargs)


class GrowingCommitTests(unittest.TestCase):
    def test_partial_current_frontier_uses_common_policy_without_hidden_selection(self):
        search = setup()
        receipt = step(search)
        trace = commit(search, [receipt])
        self.assertEqual(dict(trace.play_policy), dict(L=F(1, 2), R=F(1, 2)))
        self.assertEqual(trace.proposal, trace.committed)
        with self.assertRaises(ValueError):
            commit_last(search, search.continuation, 'I', [receipt], budget_seconds=10,
                        legal_actions=('L', 'R'), seed=1, current_histories=('a',))

    def test_append_only_promotion_preserves_old_timed_support_evidence(self):
        search = setup()
        first = step(search)
        old_id = first.step.transition.game_id
        search.rebind(game(True))
        last = step(search, 9)
        self.assertNotEqual(old_id, search.game_id)
        self.assertTrue(search.valid_history())
        trace = commit(search, [first, last])
        self.assertEqual(trace.post_half_iterations, (1, 2))
        self.assertEqual(trace.game_id, search.game_id)

    def test_expansion_after_last_solver_step_cannot_be_committed(self):
        search = setup()
        receipt = step(search)
        search.rebind(game(True))
        with self.assertRaises(ValueError):
            commit(search, [receipt])

    def test_changed_state_terminal_utility_or_actor_is_not_a_revision(self):
        for mutate in (
            lambda n: replace(n, state='changed') if n.history == 'a' else n,
            lambda n: replace(n, value_us=1) if n.history == 'al' else n,
            lambda n: replace(n, role='opponent') if n.history == 'b' else n,
        ):
            search = setup()
            new = game(True)
            nodes = tuple(mutate(n) for n in new.snapshot.forest.nodes)
            with self.assertRaises(ValueError):
                # Construction may reject illegal actor/private evidence first.
                bad = snapshot(HistoryForest(nodes), dict(new.snapshot.root_weights),
                               new.snapshot.policy_map(), evidence=new.snapshot.evidence_map())
                search.rebind(PartialBlueprint(bad, {}))

    def test_new_roots_or_dropped_history_are_not_expansion(self):
        search = setup()
        new = game(True)
        bad = replace(new.snapshot, root_weights=(('a', F(1, 4)), ('b', F(3, 4))))
        with self.assertRaises(ValueError):
            search.rebind(PartialBlueprint(bad, {}))
        with self.assertRaises(ValueError):
            search.rebind(replace(new, snapshot=replace(new.snapshot, objective='other-game')))

    def test_another_controller_receipt_remains_invalid_across_growth(self):
        search, other = setup(), setup()
        receipt = step(search)
        alternate = step(other)
        with self.assertRaises(ValueError):
            commit(search, [alternate])
        self.assertEqual(receipt.step, alternate.step)


if __name__ == '__main__':
    unittest.main()
