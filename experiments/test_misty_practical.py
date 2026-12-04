"""The reduced study cannot schedule the retired long-budget grid."""
import unittest

from experiments.misty_practical import configurations, design, ranking, stage_plan


def report(plan,scores):
    return dict(plan=plan,rows=[dict(candidate=c,opponent=o,seed=p,side=s,score=scores[c])
        for c in plan['candidates'] for o in plan['opponents'] for p in range(plan['pairs']) for s in ['white','black']])


class PracticalTests(unittest.TestCase):
    def test_exact_grid_and_no_long_reference(self):
        catalog,candidates,references=configurations()
        self.assertEqual(len(candidates),7)
        self.assertEqual({(catalog[k]['budget'],catalog[k]['samples']) for k in candidates},
                         {(1.,32),(1.5,32),(2.,32),(3.5,32),(5.,32),(2.,64),(5.,64)})
        self.assertEqual([(catalog[k]['budget'],catalog[k]['samples']) for k in references],[(.5,32),(5.,64)])
        for c in catalog.values():
            self.assertLessEqual(c['budget'],5)
            self.assertEqual(c['depth'],1)
            self.assertEqual(c['guard_policy'],'king-safe-prune-v1')

    def test_616_games_and_distinct_confirmation_opponent(self):
        catalog,candidates,references=configurations();reports=[];sizes=[]
        # Deliberately make the strong reference the development winner.
        scores={k:(1. if k==references[-1] else .5) for k in candidates}
        for i in range(3):
            plan=stage_plan(i,reports,catalog,candidates,references)
            sizes.append(len(plan['candidates'])*len(plan['opponents'])*plan['pairs']*2)
            self.assertEqual(plan['clock'],[180.,2.])
            reports.append(report(plan,scores))
        self.assertEqual(sizes,[224,192,200]);self.assertEqual(sum(sizes),616)
        self.assertNotEqual(plan['candidates'][0],plan['opponents'][0])
        self.assertEqual(plan['candidates'][0],references[-1])

    def test_selected_challenger_faces_frozen_strong_reference(self):
        catalog,candidates,references=configurations();reports=[]
        scores={k:float(k==candidates[1]) for k in candidates}
        for i in range(2):
            p=stage_plan(i,reports,catalog,candidates,references);reports.append(report(p,scores))
        p=stage_plan(2,reports,catalog,candidates,references)
        self.assertEqual(p['candidates'],[candidates[1]])
        self.assertEqual(p['opponents'],[references[-1]])
        # Confirmation outcomes cannot alter selection: only first two reports are read.
        self.assertEqual(p,stage_plan(2,reports+[report(p,{candidates[1]:0.})],catalog,candidates,references))

    def test_exact_ties_prefer_lower_budget(self):
        catalog,candidates,references=configurations()
        p=stage_plan(0,[],catalog,candidates,references)
        ordered=ranking([report(p,dict.fromkeys(candidates,.5))],catalog,candidates)
        self.assertEqual(catalog[ordered[0]]['budget'],1.)

    def test_isolated_smoke_is_six_games(self):
        catalog,candidates,references=configurations(True);reports=[];total=0
        for i in range(3):
            p=stage_plan(i,reports,catalog,candidates,references,True)
            total+=len(p['candidates'])*len(p['opponents'])*p['pairs']*2
            reports.append(report(p,dict.fromkeys(candidates,.5)))
        self.assertEqual(total,design(True)['target_games']);self.assertEqual(total,6)


if __name__=='__main__':unittest.main()
