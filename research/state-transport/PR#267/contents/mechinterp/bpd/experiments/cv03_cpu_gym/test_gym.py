import unittest
from gym import schedules, panel_run, fixture, world, fit, score, ACTIONS
import numpy as np

class GymTests(unittest.TestCase):
    def test_manifest_and_budget(self):
        base,train,c,dev,sealed=schedules(0)
        self.assertEqual(len(base),60)
        self.assertEqual({v[2] for v in c.values()},{140})
        self.assertFalse(set(dev)&set(sealed))
        for a,(k,t,_) in c.items():
            self.assertTrue(set(base)<set(k))
            self.assertFalse(set(sealed)&({r for r,s,f in k}|set().union(*map(set,t.values()))))
    def test_delivery_and_repeatability(self):
        q,w=fixture(0); roots=[world(0,3,i,q,w) for i in range(24)]
        a=fit(roots,4); b=fit(roots,4)
        np.testing.assert_array_equal(a,b)
        r=score(roots[0],a,q,w)
        self.assertAlmostEqual(r['dose'][0],r['dose'][1],places=12)
        self.assertAlmostEqual(r['dose'][0],1.5,places=12)
        self.assertEqual(r['effect'],r['causal']-r['sham'])
    def test_panel(self):
        r=panel_run(0,32)
        self.assertIn(r['adaptive_policy'],('PILOT_ONLY',*ACTIONS))
        self.assertEqual(r['adaptive_delta'],r['policies'][r['adaptive_policy']]['delta'])
        self.assertEqual(r['policies']['PILOT_ONLY']['fits'],10)
        self.assertEqual(r['policies']['ADD_FRESH_ROOTS']['fits'],10)
        for a in ('ADD_FIT_SEEDS','RESAMPLE_SPLITS'): self.assertEqual(r['policies'][a]['fits'],20)
        self.assertTrue(all(not x['key'][0].startswith('c') for x in r['raw_rows']))
        self.assertEqual(len(r['reference_by_fit']),30)

if __name__=='__main__': unittest.main()
