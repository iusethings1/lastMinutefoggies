"""Actual course-rules/private-history regressions for bounded live integration."""
from dataclasses import replace
from fractions import Fraction
import unittest

import chess

from referee import FowBoard, fow_moves, observation, outcome, position_key
from analysis.obscuro_chess_game import (
    ChessHistory, ExactBelief, InconsistentObservation, ResourceLimit,
    build_chess_game, build_modeled_chess_game, close_archived_infosets,
)
from analysis.obscuro_kluss import HistoryForest, HistoryNode
from analysis.obscuro_reuse import PrivateHistory, evaluate_profile, freeze_blueprint


def leaf(board, side):
    return Fraction(0)


def after_pair(first="g1f3", second="g8f6", *, cap=10000):
    board = FowBoard()
    belief = ExactBelief.initial(True, max_histories=cap)
    board.push_uci(first)
    belief = belief.advance(observation(board, True), own_action=first)
    board.push_uci(second)
    return board, belief.advance(observation(board, True))


class ChessPrivateHistoryTests(unittest.TestCase):
    def test_known_start_both_perspectives_and_status(self):
        for side in (True, False):
            belief = ExactBelief.initial(side)
            self.assertEqual(belief.current_observation, observation(FowBoard(), side))
            self.assertEqual(len(belief.histories), 1)
            self.assertIn("exact-compatible", belief.exactness)
            h = belief.histories[0]
            self.assertEqual(h.private[1].events[-1].value, observation(FowBoard(), not side))

    def test_black_enumerates_white_move_without_hidden_input(self):
        board = FowBoard()
        board.push_uci("g1f3")
        belief = ExactBelief.initial(False).advance(observation(board, False))
        expected = []
        for move in fow_moves(FowBoard()):
            candidate = FowBoard()
            candidate.push(move)
            if observation(candidate, False) == observation(board, False):
                expected.append("start/" + move.uci())
        self.assertEqual({h.history for h in belief.histories}, set(expected))
        self.assertGreater(len(expected), 1)

    def test_hidden_opponent_action_never_enters_our_private_evidence(self):
        _, belief = after_pair()
        self.assertGreater(len(belief.histories), 1)
        self.assertEqual(len({h.private[0] for h in belief.histories}), 1)
        self.assertEqual(len({h.private[1] for h in belief.histories}), len(belief.histories))
        self.assertEqual([e.value for e in belief.current_private.events if e.kind == "own_action"],
                         ["g1f3"])
        self.assertEqual(len({h.fen for h in belief.histories}), len(belief.histories))

    def test_private_conditioning_exactly_matches_all_legal_branches(self):
        board, belief = after_pair()
        expected = []
        before = FowBoard()
        before.push_uci("g1f3")
        for move in fow_moves(before):
            candidate = before.copy()
            candidate.push(move)
            if observation(candidate, True) == observation(board, True):
                expected.append(candidate.fen(en_passant="fen"))
        self.assertCountEqual([h.fen for h in belief.histories], expected)

    def test_history_limit_raises_without_mutating_previous_belief(self):
        belief = ExactBelief.initial(False, max_histories=1)
        board = FowBoard()
        board.push_uci("g1f3")
        with self.assertRaises(ResourceLimit):
            belief.advance(observation(board, False))
        self.assertEqual([h.history for h in belief.histories], ["start"])

    def test_wrong_or_malformed_observation_is_not_silently_repaired(self):
        belief = ExactBelief.initial(False)
        with self.assertRaises(InconsistentObservation):
            belief.advance("-"*64)
        for view in ("?", None, "x"*64):
            with self.assertRaises(ValueError):
                belief.advance(view)

    def test_own_action_required_exactly_on_own_transition(self):
        board = FowBoard()
        board.push_uci("e2e4")
        with self.assertRaises(ValueError):
            ExactBelief.initial(True).advance(observation(board, True))
        with self.assertRaises(ValueError):
            ExactBelief.initial(False).advance(observation(board, False), own_action="e2e4")
        with self.assertRaises(ValueError):
            ExactBelief.initial(True).advance(observation(board, True), own_action="e2e5")

    def test_modeled_input_does_not_assert_exact_completeness(self):
        known = ExactBelief.initial(True)
        modeled = ExactBelief(True, known.histories, 10000)
        self.assertIn("not-established", modeled.exactness)

    def test_wire_observation_conditions_on_public_game_continuation(self):
        board = FowBoard("8/8/8/8/8/2k5/8/K6R w - - 0 1")
        private = tuple(PrivateHistory().observe(observation(board, color)) for color in (True,False))
        h = ChessHistory("fixture", board.fen(), private, (position_key(board),))
        belief = ExactBelief(True, (h,), 10)
        board.push_uci("a1b2")
        with self.assertRaises(InconsistentObservation):
            belief.advance(observation(board, True), own_action="a1b2")
        modeled = belief.advance(observation(board, True), own_action="a1b2", ongoing=False)
        self.assertEqual(len(modeled.histories), 1)


class ChessGameTests(unittest.TestCase):
    def _archived_boundary_fixture(self):
        board = FowBoard("7k/8/8/8/8/8/8/K7 w - - 0 1")
        private = tuple(PrivateHistory().observe(observation(board, color)) for color in (True,False))
        a = ChessHistory("a", board.fen(), private, (position_key(board),))
        b = ChessHistory("b", board.fen(), private, (position_key(board),))
        game = build_modeled_chess_game((a,b), perspective=True, current_private=private[0],
            horizon=3, leaf_evaluator=leaf)
        archive_id = "b/a1a2"
        member = game.snapshot.forest.by_id()[archive_id]
        archive_record = game.history_map()[archive_id]
        removed = game.snapshot.forest.descendants((archive_id,)) - {archive_id}
        nodes = tuple(replace(n, role="leaf", edges=(), value_us=0) if n.history == archive_id else n
                      for n in game.snapshot.forest.nodes if n.history not in removed)
        needed = {(0 if n.role == "us" else 1, n.infosets[0 if n.role == "us" else 1])
                  for n in nodes if n.role in ("us", "opponent")}
        snapshot = freeze_blueprint(HistoryForest(nodes), dict(game.snapshot.root_weights),
            {key: value for key, value in game.snapshot.policy_map().items() if key in needed},
            {h: value for h, value in game.snapshot.evidence_map().items() if h not in removed},
            version="merged-unclosed", objective=game.snapshot.objective)
        records = tuple(h for h in game.histories if h.history not in removed and h.history != archive_id)
        return replace(game, snapshot=snapshot, histories=records), {archive_id: archive_record}

    def test_archive_graft_closes_shared_decisions_without_changing_native_frontier(self):
        game, records = self._archived_boundary_fixture()
        before = game.snapshot.forest.descendants(("a",))
        with self.assertRaisesRegex(ValueError, "acting and nonacting"):
            evaluate_profile(game.snapshot)
        closed = close_archived_infosets(game, records, perspective=True, leaf_evaluator=leaf)
        self.assertEqual(closed.snapshot.forest.descendants(("a",)), before)
        self.assertEqual(closed.snapshot.root_weights, game.snapshot.root_weights)
        self.assertEqual(closed.snapshot.policy_map(), game.snapshot.policy_map())
        self.assertEqual(evaluate_profile(closed.snapshot).root_value_us, 0)
        nodes = closed.snapshot.forest.by_id()
        self.assertEqual(nodes["b/a1a2"].role, "opponent")
        # The new boundary itself shares a White decision, requiring another
        # closure step rather than just expanding the first archived leaf.
        self.assertEqual(nodes["b/a1a2/h8g7"].role, "us")
        self.assertIn("b/a1a2/h8g7/a2a3", nodes)

    def test_archive_closure_limit_leaves_original_blueprint_unchanged(self):
        game, records = self._archived_boundary_fixture()
        fingerprint = game.snapshot.profile_fingerprint()
        with self.assertRaises(ResourceLimit):
            close_archived_infosets(game, records, perspective=True, leaf_evaluator=leaf,
                max_nodes=len(game.snapshot.forest.nodes))
        self.assertEqual(game.snapshot.profile_fingerprint(), fingerprint)

    def test_archive_closure_requires_all_historical_records(self):
        game, records = self._archived_boundary_fixture()
        with self.assertRaisesRegex(ValueError, "every historical node"):
            close_archived_infosets(game, {}, perspective=True, leaf_evaluator=leaf)

    def test_initial_tree_matches_referee_move_space_and_horizon(self):
        game = build_chess_game(ExactBelief.initial(True), horizon=2, leaf_evaluator=leaf)
        nodes = game.snapshot.forest.by_id()
        self.assertEqual(len(nodes), 421)
        self.assertEqual({e.action for e in nodes["start"].edges},
                         {m.uci() for m in fow_moves(FowBoard())})
        self.assertEqual({n.role for n in nodes.values()}, {"us", "opponent", "leaf"})
        self.assertEqual(evaluate_profile(game.snapshot).root_value_us, 0)
        self.assertEqual(game.scope().active, frozenset(nodes))

    def test_hypothetical_worlds_share_our_infoset_not_opponent_infoset(self):
        _, belief = after_pair()
        game = build_chess_game(belief, horizon=1, leaf_evaluator=leaf)
        nodes = game.snapshot.forest.by_id()
        self.assertEqual({nodes[h].infosets[0] for h in game.current_histories},
                         {game.current_infoset})
        self.assertEqual(len({nodes[h].infosets[1] for h in game.current_histories}),
                         len(belief.histories))
        self.assertEqual(set(game.current_histories), {h.history for h in belief.histories})

    def test_leaf_from_old_game_matches_next_current_root_identity(self):
        old = build_chess_game(ExactBelief.initial(True), horizon=2, leaf_evaluator=leaf)
        _, belief = after_pair()
        new = build_chess_game(belief, horizon=1, leaf_evaluator=leaf)
        old_records = old.history_map()
        for h in belief.histories:
            self.assertEqual(old_records[h.history], h)
            self.assertEqual(old.snapshot.forest.by_id()[h.history].infosets,
                             new.snapshot.forest.by_id()[h.history].infosets)

    def test_modeled_neighbors_remain_distinct_from_actual_current_infoset(self):
        old = build_chess_game(ExactBelief.initial(True), horizon=2, leaf_evaluator=leaf)
        _, belief = after_pair()
        roots = [h for h in old.histories if h.history.count("/") == 2]
        game = build_modeled_chess_game(roots, perspective=True,
            current_private=belief.current_private, horizon=1, leaf_evaluator=leaf,
            max_nodes=20000)
        self.assertEqual(set(game.current_histories), {h.history for h in belief.histories})
        self.assertGreater(len(roots), len(game.current_histories))
        self.assertEqual(len(game.snapshot.root_weights), 400)
        self.assertTrue(set(game.current_histories) <= game.scope().active)

    def test_neighbor_horizon_keeps_decisions_free_and_current_roots_deep(self):
        board = FowBoard()
        own = PrivateHistory().observe(observation(board, True))
        other_own = PrivateHistory().observe("modeled-earlier-own-view").observe(observation(board, True))
        opp = PrivateHistory().observe(observation(board, False))
        other_opp = PrivateHistory().observe("modeled-earlier-opp-view").observe(observation(board, False))
        a = ChessHistory("a", board.fen(), (own, opp), (position_key(board),))
        b = ChessHistory("b", board.fen(), (other_own, other_opp), (position_key(board),))
        game = build_modeled_chess_game((a,b), perspective=True, current_private=own,
            horizon=2, neighbor_horizon=1, leaf_evaluator=leaf)
        nodes = game.snapshot.forest.by_id()
        self.assertEqual(nodes["b"].role, "us")
        self.assertEqual(len(nodes["b"].edges), 20)
        self.assertTrue(all(nodes[e.child].role == "leaf" for e in nodes["b"].edges))
        self.assertTrue(all(nodes[e.child].role == "opponent" for e in nodes["a"].edges))
        self.assertEqual(evaluate_profile(game.snapshot).root_value_us, 0)

    def test_neighbor_boundary_closure_preserves_shared_opponent_decisions(self):
        board = FowBoard()
        own = PrivateHistory().observe(observation(board, True))
        other_own = PrivateHistory().observe("modeled-earlier-own-view").observe(observation(board, True))
        opp = PrivateHistory().observe(observation(board, False))
        a = ChessHistory("a", board.fen(), (own, opp), (position_key(board),))
        b = ChessHistory("b", board.fen(), (other_own, opp), (position_key(board),))
        game = build_modeled_chess_game((a,b), perspective=True, current_private=own,
            horizon=2, neighbor_horizon=1, leaf_evaluator=leaf)
        nodes = game.snapshot.forest.by_id()
        self.assertEqual(nodes["a/e2e4"].infosets[1], nodes["b/e2e4"].infosets[1])
        self.assertEqual(nodes["b/e2e4"].role, "opponent")
        self.assertTrue(nodes["b/e2e4"].edges)
        self.assertEqual(evaluate_profile(game.snapshot).root_value_us, 0)

    def test_invalid_neighbor_horizon_rejected(self):
        belief = ExactBelief.initial(True)
        for horizon in (0, 3, True):
            with self.assertRaises(ValueError):
                build_modeled_chess_game(belief.histories, perspective=True,
                    current_private=belief.current_private, horizon=2,
                    neighbor_horizon=horizon, leaf_evaluator=leaf)

    def test_full_width_limit_fails_instead_of_truncating_branches(self):
        belief = ExactBelief.initial(True)
        with self.assertRaises(ResourceLimit):
            build_chess_game(belief, horizon=2, leaf_evaluator=leaf, max_nodes=420)
        self.assertEqual(belief.histories[0].history, "start")

    def test_leaf_evaluator_receives_hypothetical_copies_and_correct_side(self):
        seen = []
        def evaluate(board, side):
            seen.append((board.fen(), side))
            board.clear()
            return Fraction(1, 4)
        game = build_chess_game(ExactBelief.initial(True), horizon=1, leaf_evaluator=evaluate)
        self.assertEqual(len(seen), 20)
        self.assertTrue(all(side for _, side in seen))
        self.assertEqual(evaluate_profile(game.snapshot).root_value_us, Fraction(1, 4))
        self.assertTrue(all(h.board().king(True) is not None for h in game.histories))

    def test_parent_batches_are_called_once_and_feed_child_leaves(self):
        class Batch:
            def __init__(self):
                self.calls = []
            def __call__(self, board, side):
                raise AssertionError("Parent batch values must feed final leaves")
            def children(self, board, side):
                self.calls.append((board.fen(), side))
                return {m.uci(): Fraction(1, 5) for m in fow_moves(board)}
        evaluator = Batch()
        game = build_chess_game(ExactBelief.initial(True), horizon=2, leaf_evaluator=evaluator)
        self.assertEqual(len(evaluator.calls), 21)
        self.assertEqual(len(game.child_values), 21)
        self.assertEqual(evaluate_profile(game.snapshot).root_value_us, Fraction(1, 5))

    def test_parent_batch_must_cover_all_fow_actions(self):
        class Batch:
            def __call__(self, board, side):
                return 0
            def children(self, board, side):
                return {"e2e4": 0}
        with self.assertRaisesRegex(ValueError, "every FoW action"):
            build_chess_game(ExactBelief.initial(True), horizon=1, leaf_evaluator=Batch())

    def test_terminal_score_overrides_parent_seed_receipt_too(self):
        class Batch:
            def __call__(self, board, side):
                return 0
            def children(self, board, side):
                return {m.uci(): 0 for m in fow_moves(board)}
        board = FowBoard("8/8/8/8/8/2k5/8/K6R w - - 0 1")
        private = tuple(PrivateHistory().observe(observation(board, color)) for color in (True,False))
        h = ChessHistory("fixture", board.fen(), private, (position_key(board),))
        game = build_modeled_chess_game((h,), perspective=True, current_private=private[0],
            horizon=1, leaf_evaluator=Batch())
        self.assertEqual(game.child_value_map()["fixture"]["a1b2"], -1)

    def test_bad_leaf_values_and_inputs_fail(self):
        for value in (2, float("nan")):
            with self.assertRaises((ValueError, OverflowError)):
                build_chess_game(ExactBelief.initial(True), horizon=1,
                                 leaf_evaluator=lambda b,s: value)
        with self.assertRaises(ValueError):
            build_chess_game(ExactBelief.initial(False), horizon=1, leaf_evaluator=leaf)
        with self.assertRaises(ValueError):
            build_chess_game(ExactBelief.initial(True), horizon=0, leaf_evaluator=leaf)

    def test_terminal_results_use_referee_king_capturable_rule_and_sign(self):
        # Our rook can capture the opposing king now: referee already declares
        # the position terminal, so the bounded builder must not invent a leaf.
        board = FowBoard("7k/8/8/8/8/8/8/K6R w - - 0 1")
        private = tuple(PrivateHistory().observe(observation(board, color)) for color in (True,False))
        h = ChessHistory("fixture", board.fen(), private, (position_key(board),))
        belief = ExactBelief(True, (h,), 10)
        with self.assertRaisesRegex(ValueError, "terminal roots"):
            build_chess_game(belief, horizon=1, leaf_evaluator=lambda b,s: self.fail("terminal evaluated"))

    def test_terminal_child_uses_referee_outcome_before_evaluator(self):
        board = FowBoard("8/8/8/8/8/2k5/8/K6R w - - 0 1")
        private = tuple(PrivateHistory().observe(observation(board, color)) for color in (True,False))
        h = ChessHistory("fixture", board.fen(), private, (position_key(board),))
        game = build_modeled_chess_game((h,), perspective=True, current_private=private[0],
            horizon=1, leaf_evaluator=lambda b,s: Fraction(1, 3))
        nodes = game.snapshot.forest.by_id()
        # Moving our king onto b2 is FoW-legal even though black then wins by
        # king capture. Orthodox check legality would incorrectly remove it.
        self.assertEqual(nodes["fixture/a1b2"].role, "terminal")
        self.assertEqual(nodes["fixture/a1b2"].value_us, -1)
        for edge in nodes["fixture"].edges:
            child = game.history_map()[edge.child]
            from collections import Counter
            result = outcome(child.board(), Counter(child.positions))
            self.assertEqual(nodes[edge.child].role == "terminal", result is not None)
            if result:
                expected = 0 if result[0] == "1/2-1/2" else 1 if result[0] == "1-0" else -1
                self.assertEqual(nodes[edge.child].value_us, expected)

    def test_castling_through_attack_is_present(self):
        board = FowBoard("k4r2/8/8/8/8/8/8/4K2R w K - 0 1")
        private = tuple(PrivateHistory().observe(observation(board, color)) for color in (True,False))
        h = ChessHistory("fixture", board.fen(), private, (position_key(board),))
        game = build_modeled_chess_game((h,), perspective=True, current_private=private[0],
            horizon=1, leaf_evaluator=leaf)
        after = game.history_map()["fixture/e1g1"].board()
        self.assertEqual(after.piece_at(chess.G1), chess.Piece(chess.KING, True))
        self.assertEqual(after.piece_at(chess.F1), chess.Piece(chess.ROOK, True))

    def test_en_passant_records_actual_capture_and_private_observation(self):
        board = FowBoard("7k/8/8/3pP3/8/8/8/K7 w - d6 0 1")
        private = tuple(PrivateHistory().observe(observation(board, color)) for color in (True,False))
        h = ChessHistory("fixture", board.fen(en_passant="fen"), private, (position_key(board),))
        game = build_modeled_chess_game((h,), perspective=True, current_private=private[0],
            horizon=1, leaf_evaluator=leaf)
        child = game.history_map()["fixture/e5d6"]
        self.assertIsNone(child.board().piece_at(chess.D5))
        self.assertEqual(child.board().piece_at(chess.D6), chess.Piece(chess.PAWN, True))
        self.assertEqual(child.private[1].events[-1].value, observation(child.board(), False))
        self.assertEqual([e.value for e in child.private[0].events if e.kind == "own_action"], ["e5d6"])

    def test_all_four_promotion_choices_survive_without_commit_override(self):
        board = FowBoard("7k/P7/8/8/8/8/8/7K w - - 0 1")
        private = tuple(PrivateHistory().observe(observation(board, color)) for color in (True,False))
        h = ChessHistory("fixture", board.fen(), private, (position_key(board),))
        game = build_modeled_chess_game((h,), perspective=True, current_private=private[0],
            horizon=1, leaf_evaluator=leaf)
        actions = {e.action for e in game.snapshot.forest.by_id()["fixture"].edges}
        self.assertTrue({"a7a8q", "a7a8r", "a7a8b", "a7a8n"} <= actions)

    def test_repetition_positions_feed_canonical_draw_adjudication(self):
        known = ExactBelief.initial(True)
        h = replace(known.histories[0], positions=known.histories[0].positions*3)
        belief = ExactBelief(True, (h,), 10)
        with self.assertRaisesRegex(ValueError, "terminal roots"):
            build_chess_game(belief, horizon=1,
                             leaf_evaluator=lambda b,s: self.fail("draw leaf evaluated"))

    def test_public_terminal_signal_separates_hidden_clock_terminal_from_live_infoset(self):
        # The wire view omits halfmove clocks. After a nonpawn move one modeled
        # world draws while the other still offers Black a decision. Both
        # players know whether the game ended, so those cannot share an infoset.
        a_board, b_board = FowBoard(), FowBoard()
        a_board.halfmove_clock, b_board.halfmove_clock = 99, 98
        private = tuple(PrivateHistory().observe(observation(a_board, color)) for color in (True,False))
        a = ChessHistory("a", a_board.fen(), private, (position_key(a_board),))
        b = ChessHistory("b", b_board.fen(), private, (position_key(b_board),))
        game = build_modeled_chess_game((a,b), perspective=True, current_private=private[0],
            horizon=2, leaf_evaluator=leaf)
        nodes = game.snapshot.forest.by_id()
        self.assertEqual(nodes["a/g1f3"].role, "terminal")
        self.assertEqual(nodes["b/g1f3"].role, "opponent")
        self.assertNotEqual(nodes["a/g1f3"].infosets[1], nodes["b/g1f3"].infosets[1])
        self.assertEqual(evaluate_profile(game.snapshot).root_value_us, 0)

    def test_public_terminal_evidence_cannot_be_forged_on_live_board(self):
        known = ExactBelief.initial(True)
        h = known.histories[0]
        forged = replace(h, private=tuple(p.observe("course-fow/public-game-over") for p in h.private))
        with self.assertRaisesRegex(ValueError, "terminal evidence"):
            ExactBelief(True, (forged,), 10)


if __name__ == "__main__":
    unittest.main()
