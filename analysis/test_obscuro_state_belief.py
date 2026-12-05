"""Feasible-state projection preserves canonical support and draw state."""
from dataclasses import replace
from collections import Counter
import unittest

from analysis.obscuro_chess_game import ExactBelief, ResourceLimit
from analysis.obscuro_state_belief import ExactStateBelief, course_state_key, relevant_positions
from referee import FowBoard, observation, position_key, outcome


class StateBeliefTests(unittest.TestCase):
    def test_projection_matches_full_history_support_across_hidden_transposition(self):
        board = FowBoard()
        full = ExactBelief.initial(True, max_histories=50000)
        states = ExactStateBelief.initial(True, max_states=50000)
        for uci in ('a2a3', 'b7b6', 'a3a4', 'g7g6'):
            own = board.turn
            board.push_uci(uci)
            view = observation(board, True)
            kwargs = dict(own_action=uci) if own else {}
            full, states = full.advance(view, **kwargs), states.advance(view, **kwargs)
            self.assertEqual({course_state_key(h) for h in full.histories},
                             {course_state_key(h) for h in states.histories})
        self.assertLess(len(states.histories), len(full.histories))
        self.assertIn('course-states', states.exactness)

    def test_zeroing_move_discards_only_unreturnable_repetition_prefix(self):
        h = ExactBelief.initial(True).histories[0]
        b = FowBoard();b.push_uci('e2e4')
        child = ExactBelief.initial(True).advance(observation(b, True), own_action='e2e4').histories[0]
        extra = replace(child, positions=h.positions+child.positions)
        self.assertEqual(course_state_key(child), course_state_key(extra))
        self.assertEqual(relevant_positions(child), (position_key(b),))

    def test_current_reversible_repetition_count_is_not_merged(self):
        h = ExactBelief.initial(True).histories[0]
        b = h.board();b.halfmove_clock=8
        a = replace(h, fen=b.fen(en_passant='fen'), positions=h.positions*2)
        c = replace(a, positions=h.positions*3)
        self.assertNotEqual(course_state_key(a), course_state_key(c))
        self.assertIsNone(outcome(a.board(), Counter(a.positions)))
        self.assertEqual(outcome(c.board(), Counter(c.positions))[1], 'Threefold repetition')

    def test_resource_bound_raises_without_replacing_old_support(self):
        old = ExactStateBelief.initial(False, max_states=1)
        b = FowBoard();b.push_uci('a2a3')
        with self.assertRaises(ResourceLimit):
            old.advance(observation(b, False))
        self.assertEqual(len(old.histories), 1)


if __name__ == '__main__':unittest.main()
