import unittest
import numpy as np
import cv05 as c

class CV05Tests(unittest.TestCase):
    def test_diagnostics(self):
        k=[(r,s,f) for s in ('0','1') for r in ('a','b') for f in ('0','1')]
        fits={(s,f):([1.,0.],[0.,1.]) for s in ('0','1') for f in ('0','1')}
        d=c.diagnostics(k,[0,0,1,1]*2,fits)
        self.assertEqual(d['loss'],0); self.assertEqual(d['direction'],0)
        d=c.diagnostics(k,[0,1,1,0]*2,fits); self.assertEqual(d['loss'],1)
        fits['1','1']=([-1.,0.],[0.,1.]); self.assertEqual(c.diagnostics(k,[0,1,1,0]*2,fits)['direction'],.5)
        with self.assertRaises(ValueError): c.diagnostics(k[:-1],[0]*7,fits)
    def test_shift(self):
        k=[(r,s,f) for s in ('0','1') for r in ('a','b') for f in ('0','1')]
        fits={(s,f):([1.,0.],[0.,1.]) for s in ('0','1') for f in ('0','1')}
        d=c.diagnostics(k,[0,2,1,3]*2,fits); self.assertEqual(d['loss'],0); self.assertGreater(d['common_shift'],0)
    def test_gate(self):
        r={'feature':'direction','threshold':.1}
        self.assertEqual(c.action('REDESIGN_INTERVENTION',{'direction':1},r),c.STOP)
        self.assertEqual(c.action(c.ROOT,{'direction':.1},r),c.SEEDS)
        self.assertEqual(c.action(c.ROOT,{'direction':None},r),c.ROOT)
        self.assertEqual(c.action(c.SEEDS,{'direction':1},None),c.ROOT)
    def test_fit_parity(self):
        q,w=c.g.fixture(0); rs=[c.g.world(0,3,i,q,w) for i in range(24)]
        for steps,init,fn in [(8,.12,c.old.ORIGINAL_FIT),(1,.8,c.old.stress_fit)]:
            np.testing.assert_array_equal(c.make_fit(steps,init)(rs,42),fn(rs,42))
    def test_reference_batch_parity(self):
        q,w=c.g.fixture(0); rs=[c.g.world(0,5,i,q,w) for i in range(64)]; ds=c.make_fit(8,.12)(rs[:24],42)
        self.assertEqual(c.batch_reference(rs,ds,q,w),np.mean([c.g.score(r,ds,q,w)['effect'] for r in rs]))
    def test_panel_parity(self):
        f={'primary':None,'secondary':c.SECONDARY}; a=c.g.panel_run(0,32); b=c.panel_run(0,32,f,c.make_fit(8,.12))
        self.assertEqual(a['policies'],b['policies']); self.assertEqual(a['raw_rows'],b['raw_rows']); self.assertEqual(a['fit_directions'],b['directions'])
        self.assertEqual(a['decision']['decision'],b['gate'])
        self.assertTrue(all(not r['key'][0].startswith('c') for r in b['raw_rows']))

if __name__=='__main__': unittest.main()
