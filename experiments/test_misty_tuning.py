"""Targeted campaign planning, selection and artifact-integrity checks."""
from dataclasses import dataclass
import gzip
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import chess

from bots.misty.tuning import configure, emit, select, validate
from experiments.misty_tuning import BASE, HARD, key, load_game, search_configs, stage_plan, summarize


class TuningTests(unittest.TestCase):
    def test_selected_grid_and_validation(self):
        configs=search_configs()
        self.assertEqual(len(configs),29)
        self.assertIn(BASE,configs);self.assertIn(HARD,configs)
        self.assertTrue(any(c['depth']==4 and c['budget']==30 for c in configs))
        self.assertTrue(any(c['samples']==128 for c in configs))
        for update in [dict(depth=5),dict(budget=float('nan')),dict(samples=1.5),dict(profile={'nonsense':1})]:
            with self.assertRaises(ValueError):validate(dict(BASE,**update))

    def test_all_stages_are_deterministic_and_holdouts_disjoint(self):
        catalog={key(BASE):BASE,key(HARD):HARD};reports=[];count=0
        for index in range(11):
            plan=stage_plan(index,reports,catalog)
            self.assertEqual(plan,stage_plan(index,reports,catalog))
            self.assertEqual(len(plan['candidates']),len(set(plan['candidates'])))
            if index not in [0,2]:
                self.assertTrue(all(catalog[k]['guard_policy']=='king-safe-prune-v1' for k in plan['candidates']))
            rows=[]
            for candidate in plan['candidates']:
                for opponent in plan['opponents']:
                    for pair in range(2):
                        for side in ['white','black']:
                            rows.append(dict(candidate=candidate,opponent=opponent,seed=index*10000000+pair,
                                             score=(int(candidate[:2],16)%3)*.5,side=side))
            reports.append(dict(plan=plan,rows=rows))
            count+=len(plan['candidates'])*len(plan['opponents'])*plan['pairs']*2
            if index>=8:self.assertIn(plan['name'],['confirmation-primary','confirmation-panel','confirmation-practical'])
        self.assertEqual(reports[8]['plan']['opponents'],[key(HARD)])
        self.assertEqual(reports[8]['plan']['pairs'],2000)
        self.assertEqual(reports[10]['plan']['clock'],[180.,2.])
        self.assertGreater(count,10000)

    def test_selectors_preserve_declared_support(self):
        a,b,c=map(chess.Move.from_uci,['e2e4','d2d4','g1f3'])
        last={a:.6,b:.3,c:.1};stable={b:1.};values={a:.2,b:.19,c:-.5}
        self.assertEqual(select(last,stable,values,'raw_probability'),{a:1.})
        self.assertEqual(select(last,stable,values,'native_value'),{a:1.})
        narrow=select(last,{a:.6,b:.3,c:.1},values,'narrow_mix')
        self.assertEqual(set(narrow),{a,b});self.assertAlmostEqual(sum(narrow.values()),1)
        self.assertGreater(narrow[a],narrow[b])
        self.assertEqual(select(last,{b:.8,c:.2},{a:1.,b:.1,c:0.},'narrow_mix'),{b:1.})

    def test_environment_isolation(self):
        @dataclass(frozen=True)
        class Profile:
            i_sample_size:int=32
            hv_prune_tau:float=12
        with patch.dict(os.environ,{'FOW_HV_PRUNE_TAU':'999','FOW_STOCKFISH':'/native'},clear=True):
            p=configure(Profile(),dict(BASE,samples=64,profile={'hv_prune_tau':6.}))
            self.assertEqual(p.i_sample_size,64);self.assertEqual(p.hv_prune_tau,6)
            self.assertNotIn('FOW_HV_PRUNE_TAU',os.environ)
            self.assertEqual(os.environ['FOW_STOCKFISH'],'/native')
            self.assertEqual(os.environ['FOW_SF_LEAF_DEPTH'],'1')

    def test_native_and_tuning_telemetry_share_one_file_position(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'trace.jsonl'
            with p.open('w') as stream:
                strategy=SimpleNamespace(_telemetry_fh=stream)
                emit(strategy,p,{'kind':'tuning_config'})
                stream.write(json.dumps({'kind':'native'})+'\n');stream.flush()
                emit(strategy,p,{'kind':'tuning_decision'})
            self.assertEqual([json.loads(s)['kind'] for s in p.read_text().splitlines()],
                             ['tuning_config','native','tuning_decision'])

    def test_cached_corruption_and_protocol_failure_are_not_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'game.json.gz';identity={'side':'white'}
            game=dict(identity=identity,summary={'score':1.},replay={'result':'1-0','reason':'King capturable'},telemetry={})
            with gzip.open(p,'wt') as f:json.dump(game,f)
            self.assertEqual(load_game(p,identity),game)
            with p.open('ab') as f:f.write(b'corrupt')
            with self.assertRaises(ValueError):load_game(p,identity)
            p.with_suffix('.gz.sha256').unlink()
            game['replay'].update(reason='Bot exited',failedSide='black')
            with gzip.open(p,'wt') as f:json.dump(game,f)
            with self.assertRaises(RuntimeError):load_game(p,identity)

    def test_score_denominator_and_color_pair_requirement(self):
        rows=[dict(opponent='x',seed=1,score=v,reason='King capturable',failed_side=None,
                   side=s,plies=80,seconds=5) for v,s in [(1.,'white'),(.5,'black')]]
        result=summarize(rows)
        self.assertEqual(result['score'],.75);self.assertEqual(result['wld'],[1,0,1])
        with self.assertRaises(ValueError):summarize(rows[:1])


if __name__=='__main__':unittest.main()
