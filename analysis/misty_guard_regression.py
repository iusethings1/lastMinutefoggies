"""Export saved failure beliefs and compare upstream/local prune on fixed roots.

Run with the native Python 3.13 environment used by misty_belief_audit.
This reconstructs observations and calls guards; it runs no games or search.
"""
import hashlib
import json
import logging
from pathlib import Path
import random
import sys
from unittest.mock import patch

from . import misty_belief_audit as replay

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / 'experiments/fixtures/misty_guard_reversals.json'


def export():
    logging.disable(logging.WARNING)
    cases = []
    for path in sorted((replay.OUT / 'root-probes').glob('*.json')):
        probe = json.loads(path.read_text())
        data = json.loads((replay.OUT / 'belief-inputs' / path.name).read_text())
        constructor, captured = replay.PEnumerator, []
        def capture(*args, **kwargs):
            enum = constructor(*args, **kwargs)
            captured.append(enum)
            return enum
        with patch.object(replay, 'PEnumerator', side_effect=capture):
            result = replay.audit(replay.OUT / 'belief-inputs' / path.name)
        assert not result['exhausted']
        assert result['all_recorded_sizes_match'] and result['all_recorded_risks_match']
        root = probe['rows'][-1]
        native = root['native_probe']
        stage = next(s for s in native['stages'] if s['stage'] == '_catastrophe_prune')
        fens = list(captured[0].iter_positions())
        assert len(fens) == root['size']
        cases.append(dict(source=data['file'], side=data['side'], ply=data['terminal_ply'],
                          source_probe_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                          incoming=stage['before'], upstream=stage['after'],
                          values=native['values'], strategy=native['strategy'], fens=fens))
    FIXTURE.parent.mkdir(exist_ok=True)
    payload = dict(upstream_commit='5ba2c31e52868ba79e34e3eb2e042e14847ab4a9',
                                        upstream_engine_sha256='60fc8fbea9b8da431b350511994d27d1f16fc95f3e55773ea9abd06e55d018c5',
                                        cases=cases)
    if FIXTURE.exists():
        assert json.loads(FIXTURE.read_text()) == payload, 'Frozen regression fixture changed'
    else:
        FIXTURE.write_text(json.dumps(payload, indent=2) + '\n')
    print(f'Exported {len(cases)} roots, {sum(len(c["fens"]) for c in cases)} retained worlds: {FIXTURE}', flush=True)


def verify():
    import chess
    from fow_chess.engine_v2 import EngineV2
    from bots.misty.king_safe_prune import PATCH_ID, install
    fixture = json.loads(FIXTURE.read_text())
    class Belief:
        def __init__(self, fens):
            self.fens, self.size = fens, len(fens)
        def sample_root_fens(self, n, rng):
            return self.fens[:n]
    results = []
    for case in fixture['cases']:
        def make_engine():
            e = object.__new__(EngineV2)
            e.perspective = case['side'] == 'white'
            e.enumerator = Belief(case['fens'])
            e.rng = random.Random(271127)
            e._hv_prune_adaptive = True
            e._hv_prune_tau, e._hv_prune_pref, e._hv_prune_pmax = 12., 100., 8.
            e._hv_prune_king_floor = .02
            return e
        def risk(move):
            deaths = 0
            for fen in case['fens']:
                b = chess.Board(fen)
                b.push(move)
                king = b.king(case['side'] == 'white')
                deaths += king is None or b.is_attacked_by(case['side'] != 'white', king)
            return deaths / len(case['fens'])
        incoming = chess.Move.from_uci(case['incoming'])
        values = {chess.Move.from_uci(m): v for m, v in case['values'].items()}
        strategy = {chess.Move.from_uci(m): v for m, v in case['strategy'].items()}
        original = make_engine()._catastrophe_prune(incoming, values, .12, strategy)
        fixed = make_engine()
        install(fixed)
        corrected = fixed._catastrophe_prune(incoming, values, .12, strategy)
        assert risk(incoming) == 0 and risk(original) == 1 and risk(corrected) == 0
        results.append(dict(source=case['source'], worlds=len(case['fens']), incoming=incoming.uci(),
                            upstream=original.uci(), corrected=corrected.uci(),
                            upstream_king_loss_risk=1., corrected_king_loss_risk=0.))
    out = ROOT / 'out/experiments/misty-guard-fix-20261127'
    out.mkdir(exist_ok=True)
    result = dict(policy=PATCH_ID, comparisons=results,
                  fixture_sha256=hashlib.sha256(FIXTURE.read_bytes()).hexdigest(),
                  correction_sha256=hashlib.sha256((ROOT / 'bots/misty/king_safe_prune.py').read_bytes()).hexdigest(),
                  upstream_engine_sha256=hashlib.sha256((ROOT / 'out/external/misty-5ba2c31/src/fow_chess/engine_v2.py').read_bytes()).hexdigest())
    assert result['upstream_engine_sha256'] == fixture['upstream_engine_sha256']
    (out / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
    print(f'Passed {len(results)} fixed-belief comparisons across {sum(r["worlds"] for r in results)} worlds; upstream remains unchanged.')


if __name__ == '__main__':
    if '--export' in sys.argv:
        export()
    else:
        verify()
