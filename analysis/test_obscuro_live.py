"""Real chess→native→saved blueprint→KLUSS→gadget→wire commit regressions."""
from fractions import Fraction
import unittest

from analysis.obscuro_chess_game import ExactBelief, ResourceLimit
from analysis.obscuro_live import NativeChessSession
from referee import FowBoard, fow_moves, observation


def bias(board, side):
    # A declared synthetic boundary evaluator isolates integration from chess
    # strength; exact first-ply tie selection is e2e4 rather than an opening book.
    return Fraction(board.piece_at(28) is not None and board.piece_at(28).symbol() == 'P')


class LiveIntegrationTests(unittest.TestCase):
    def test_two_turn_native_gadget_reuse_and_no_veto_commit(self):
        session = NativeChessSession(evaluator=bias, max_nodes=20000, seed=4)
        board, belief = FowBoard(), ExactBelief.initial(True)
        first = session.choose(belief, [m.uci() for m in fow_moves(board)], iterations=5)
        self.assertEqual(first.move, 'e2e4')
        self.assertEqual(first.mode, 'initial-game')
        old = session.saved
        old_id = old.profile_fingerprint()
        board.push_uci(first.move)
        belief = belief.advance(observation(board, True), own_action=first.move)
        board.push_uci('a7a6')
        belief = belief.advance(observation(board, True))
        second = session.choose(belief, [m.uci() for m in fow_moves(board)], iterations=5)
        self.assertIn(second.move, [m.uci() for m in fow_moves(board)])
        self.assertIn(second.mode, ('resolve', 'maxmargin', 'blend'))
        self.assertEqual(second.trace.proposal, second.trace.committed)
        self.assertEqual(second.move, second.trace.committed)
        self.assertLess(second.active_nodes, second.model_nodes)
        self.assertEqual(old.profile_fingerprint(), old_id)
        self.assertNotEqual(session.saved.profile_fingerprint(), old_id)
        self.assertEqual(second.exactness, belief.exactness)
        self.assertEqual(second.trace.root_infoset, session.saved.forest.by_id()[belief.histories[0].history].infosets[0])

    def test_three_turn_archive_remains_coherent_after_scoped_rebuild(self):
        session = NativeChessSession(evaluator=bias, max_nodes=50000, seed=4)
        board, belief = FowBoard(), ExactBelief.initial(True)
        from analysis.obscuro_reuse import evaluate_profile
        for turn in range(3):
            result = session.choose(belief, [m.uci() for m in fow_moves(board)], iterations=5)
            evaluate_profile(session.saved)
            self.assertIn(result.move, [m.uci() for m in fow_moves(board)])
            if turn == 2:
                break
            board.push_uci(result.move)
            belief = belief.advance(observation(board, True), own_action=result.move)
            board.push_uci(('a7a6', 'a6a5')[turn])
            belief = belief.advance(observation(board, True))

    def test_black_private_ledger_reports_archive_resource_limit(self):
        def black_bias(board, side):
            return Fraction(board.piece_at(36) is not None and board.piece_at(36).symbol() == 'p')
        session = NativeChessSession(evaluator=black_bias, max_nodes=50000, seed=4)
        board, belief = FowBoard(), ExactBelief.initial(False)
        board.push_uci('a2a3')
        belief = belief.advance(observation(board, False))
        first = session.choose(belief, [m.uci() for m in fow_moves(board)], iterations=3)
        self.assertEqual(first.move, 'e7e5')
        board.push_uci(first.move)
        belief = belief.advance(observation(board, False), own_action=first.move)
        board.push_uci('a3a4')
        belief = belief.advance(observation(board, False))
        saved = session.saved
        with self.assertRaises(ResourceLimit):
            session.choose(belief, [m.uci() for m in fow_moves(board)], iterations=3)
        self.assertIs(session.saved, saved)
        self.assertEqual(session.turn, 1)

    def test_resource_failure_does_not_replace_previous_blueprint(self):
        session = NativeChessSession(evaluator=bias, max_nodes=500, seed=4)
        board, belief = FowBoard(), ExactBelief.initial(True)
        first = session.choose(belief, [m.uci() for m in fow_moves(board)], iterations=2)
        old = session.saved
        board.push_uci(first.move)
        belief = belief.advance(observation(board, True), own_action=first.move)
        board.push_uci('a7a6')
        belief = belief.advance(observation(board, True))
        with self.assertRaises(ResourceLimit):
            session.choose(belief, [m.uci() for m in fow_moves(board)], iterations=2)
        self.assertIs(session.saved, old)
        self.assertEqual(session.turn, 1)

    def test_native_initial_policy_reaches_legal_selection(self):
        session = NativeChessSession(evaluator=bias)
        belief = ExactBelief.initial(True)
        with self.assertRaises(ValueError):
            session.choose(belief, (), iterations=2)
        self.assertIsNone(session.saved)
        self.assertEqual(session.turn, 0)


if __name__ == '__main__':
    unittest.main()
