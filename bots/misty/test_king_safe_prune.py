"""Real-belief regressions and retained upstream catastrophe-prune controls.

PYTHONPATH=out/external/misty-5ba2c31/src .venv/bin/python -m unittest \
  bots.misty.test_king_safe_prune -v
"""
import importlib.util
import json
import os
from pathlib import Path
import random
import unittest
from unittest.mock import patch

import chess
from fow_chess.engine_v2 import EngineV2

from bots.misty.king_safe_prune import PATCH_ID, catastrophe_prune, install

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / 'experiments/fixtures/misty_guard_reversals.json'


class Belief:
    def __init__(self, fens):
        self.fens, self.size = fens, len(fens)

    def sample_root_fens(self, n, rng):
        return self.fens[:n]


def engine(fens, side=True, adaptive=True):
    e = object.__new__(EngineV2)
    e.perspective = side
    e.enumerator = Belief(fens)
    e.rng = random.Random(271127)
    e._hv_prune_adaptive = adaptive
    e._hv_prune_tau = 12.
    e._hv_prune_pref = 100.
    e._hv_prune_pmax = 8.
    e._hv_prune_king_floor = .02
    return e


def risk(fens, move, side):
    deaths = 0
    for fen in fens:
        board = chess.Board(fen)
        board.push(move)
        king = board.king(side)
        deaths += king is None or board.is_attacked_by(not side, king)
    return deaths / len(fens)


class KingSafePruneTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {'FOW_HV_PRUNE_NET_FLOOR': '300',
                                          'FOW_HV_PRUNE_KING_GAP': '.2',
                                          'FOW_HV_PRUNE_WORLDS': '1000'}, clear=False)
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_real_beliefs_reproduce_upstream_bug_and_preserve_safe_move(self):
        cases = json.loads(FIXTURE.read_text())['cases']
        self.assertEqual(len(cases), 11)
        for case in cases:
            for adaptive in (True, False):
                with self.subTest(source=case['source'], adaptive=adaptive):
                    side = case['side'] == 'white'
                    incoming = chess.Move.from_uci(case['incoming'])
                    values = {chess.Move.from_uci(m): v for m, v in case['values'].items()}
                    strategy = {chess.Move.from_uci(m): v for m, v in case['strategy'].items()}
                    baseline = engine(case['fens'], side, adaptive)
                    old = baseline._catastrophe_prune(incoming, values, .12, strategy)
                    self.assertEqual(risk(case['fens'], incoming, side), 0)
                    if adaptive:  # The historical v1.6 setting; static differs.
                        self.assertEqual(risk(case['fens'], old, side), 1)
                    corrected = engine(case['fens'], side, adaptive)
                    install(corrected)
                    new = corrected._catastrophe_prune(incoming, values, .12, strategy)
                    self.assertIn(new, values)
                    self.assertEqual(risk(case['fens'], new, side), 0)

    def test_material_sacrifice_can_save_king_inside_existing_value_band(self):
        # Reuse the real 15-world belief, making the safe material sacrifice
        # value-comparable to a deliberately unsafe incoming king move.
        case = json.loads(FIXTURE.read_text())['cases'][0]
        safe = chess.Move.from_uci(case['incoming'])
        unsafe = chess.Move.from_uci(case['upstream'])
        for adaptive in (True, False):
            e = engine(case['fens'], case['side'] == 'white', adaptive)
            install(e)
            # Expose both alternatives to the king step's established value band.
            chosen = e._catastrophe_prune(unsafe, {unsafe: .5, safe: .4}, .12, {})
            self.assertEqual(chosen, safe)

    def test_guard_does_not_increase_partial_king_risk(self):
        case = json.loads(FIXTURE.read_text())['cases'][0]
        side = case['side'] == 'white'
        values = {chess.Move.from_uci(m): v for m, v in case['values'].items()}
        # Some candidate actions die in only part of this real belief.
        partial = [m for m in values if 0 < risk(case['fens'], m, side) < 1]
        self.assertTrue(partial)
        for move in partial:
            e = engine(case['fens'], side)
            install(e)
            new = e._catastrophe_prune(move, values, .12, {})
            self.assertLessEqual(risk(case['fens'], new, side), risk(case['fens'], move, side))

    def test_empty_values_and_belief_keep_incoming_move(self):
        move = chess.Move.from_uci('e2e4')
        e = engine([chess.STARTING_FEN])
        self.assertEqual(catastrophe_prune(e, move, {}, .12, {}), move)
        e.enumerator = Belief([])
        self.assertEqual(catastrophe_prune(e, move, {move: .5}, .12, {}), move)

    def test_cornered_king_keeps_legal_incoming_move(self):
        fen = '8/8/8/8/8/2k5/1q6/K7 w - - 0 1'
        moves = list(chess.Board(fen).generate_pseudo_legal_moves())
        self.assertTrue(moves)
        self.assertTrue(all(risk([fen], m, True) == 1 for m in moves))
        e = engine([fen])
        install(e)
        self.assertEqual(e._catastrophe_prune(moves[0], dict.fromkeys(moves, -1.), .12, {}), moves[0])

    def test_failed_guard_keeps_incoming_move(self):
        case = json.loads(FIXTURE.read_text())['cases'][0]
        move = chess.Move.from_uci(case['incoming'])
        values = {chess.Move.from_uci(m): v for m, v in case['values'].items()}
        e = engine(case['fens'], case['side'] == 'white')
        with patch('fow_chess.cfr.gt_cfr._max_opponent_material_gain', side_effect=RuntimeError('probe')):
            self.assertEqual(catastrophe_prune(e, move, values, .12, {}), move)

    def test_install_is_per_engine_and_idempotent(self):
        e, control = engine([chess.STARTING_FEN]), engine([chess.STARTING_FEN])
        original = control._catastrophe_prune.__func__
        install(e)
        install(e)
        self.assertEqual(e.guard_policy, PATCH_ID)
        self.assertIs(e._catastrophe_prune.__func__, catastrophe_prune)
        self.assertIs(control._catastrophe_prune.__func__, original)

    def test_retains_all_five_upstream_material_and_capture_controls(self):
        path = Path(__file__).with_name('_upstream_prune_controls.py')
        spec = importlib.util.spec_from_file_location('upstream_prune_controls', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        class EnvFixture:
            def setenv(self, name, value):
                os.environ[name] = value

            def delenv(self, name, raising=True):
                if raising:
                    del os.environ[name]
                else:
                    os.environ.pop(name, None)
        tests = [value for key, value in vars(module).items() if key.startswith('test_')]
        self.assertEqual(len(tests), 5)
        # These upstream functions use only pytest's environment fixture, which
        # is supplied here with a scoped stdlib equivalent; assertions are intact.
        for test in tests:
            with self.subTest(upstream=test.__name__), patch.dict(os.environ), \
                    patch.object(EngineV2, '_catastrophe_prune', catastrophe_prune):
                test(EnvFixture())


if __name__ == '__main__':
    unittest.main()
