"""First-move paper gadgets and C.1 public-start blueprint initialization."""
from fractions import Fraction as F
import unittest

from analysis.obscuro_incremental_live import IncrementalChessSession
from analysis.obscuro_state_belief import ExactStateBelief
from analysis.obscuro_commit import CommitTrace
from referee import FowBoard, fow_moves, observation


class FirstSearchTests(unittest.TestCase):
    def test_first_move_for_both_colours_uses_actual_gadgets_and_commit(self):
        for side in (True, False):
            board = FowBoard()
            belief = ExactStateBelief.initial(side)
            if not side:
                board.push_uci('a2a3')
                belief = belief.advance(observation(board, side))
            session = IncrementalChessSession(evaluator=lambda b,c:F(1,4), seed=3, max_nodes=2000)
            legal = tuple(m.uci() for m in fow_moves(board))
            result = session.choose(belief, legal, iterations=3)
            self.assertIsInstance(result.trace, CommitTrace)
            self.assertIn(result.mode, ('resolve', 'maxmargin', 'blend'))
            self.assertEqual(result.move, result.trace.proposal)
            self.assertEqual(result.trace.proposal, result.trace.committed)
            self.assertIn(result.move, legal)
            self.assertIsNotNone(session.saved.prefix_reach)

    def test_initial_alternate_values_use_evaluated_public_start_not_invented_zero(self):
        board = FowBoard();belief = ExactStateBelief.initial(False)
        board.push_uci('a2a3');belief = belief.advance(observation(board, False))
        def evaluator(b, side):
            return F(1,4) if b.board_fen() == FowBoard().board_fen() else F(3,4)
        session = IncrementalChessSession(evaluator=evaluator)
        import random
        _, groups, _, _, _, _ = session._prepare(belief, random.Random(1))
        self.assertTrue(groups)
        self.assertTrue(all(g.alternate_us == F(1,4) for g in groups))


if __name__ == '__main__':unittest.main()
