import unittest
import numpy as np
import cv04 as c

class CV04Tests(unittest.TestCase):
    def setUp(self):
        self.b=np.array([.1,.2,.3,.1,.1,.1]); self.d={c.ROOT:np.array([.03,0,0,0,0,0]), 'ADD_FIT_SEEDS':np.array([0,0,.1,0,0,0]),'RESAMPLE_SPLITS':np.array([0,.05,0,0,0,0])}
        self.decision={'decision':'ADD_FIT_SEEDS','components':[1,0,10,0,0,0]}
    def test_shrinkage_endpoints(self):
        self.assertEqual(c.choose(self.decision,self.b,self.d,0)[0],'ADD_FIT_SEEDS')
        self.assertEqual(c.choose(self.decision,self.b,self.d,1)[0],c.ROOT)
    def test_stop_gate(self):
        for a in ('REDESIGN_INTERVENTION','PILOT_ONLY'):
            self.assertEqual(c.choose({'decision':a},self.b,self.d,1),(c.STOP,{}))
    def test_invalid(self):
        with self.assertRaises(ValueError): c.choose(self.decision,self.b,self.d,2)
        with self.assertRaises(ValueError): c.choose({'decision':c.ROOT,'components':[-1]*6},self.b,self.d,.5)
    def test_tie(self):
        d={a:self.d[c.ROOT] for a in self.d}
        self.assertEqual(c.choose(self.decision,self.b,d,1)[0],c.ROOT)
    def test_stress_reproducibility(self):
        q,w=c.g.fixture(0); roots=[c.g.world(0,3,i,q,w) for i in range(24)]
        a=c.stress_fit(roots,7); b=c.stress_fit(roots,7)
        np.testing.assert_array_equal(a,b)
        r=c.g.score(roots[0],a,q,w)
        self.assertAlmostEqual(r['dose'][0],1.5,places=12)
        self.assertAlmostEqual(r['dose'][1],1.5,places=12)
    def test_frozen_dev(self):
        from pathlib import Path
        import json
        path=Path('output/cv03.json')
        if not path.exists(): self.skipTest('raw CV-03 receipt supplied separately')
        self.assertEqual(c.calibrate(path),json.loads(Path('frozen_cv04.json').read_text()))

if __name__=='__main__': unittest.main()
