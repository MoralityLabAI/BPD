import unittest
import numpy as np
import gym as g

class TestGym(unittest.TestCase):
    def test_worlds_and_packet(self):
        roots=set(); hashes=set()
        for split,(count,*_) in g.SPLITS.items():
            for i in range(count):
                w=g.world(split,i); self.assertEqual(w,g.world(split,i))
                self.assertNotIn(w['root'],roots); roots.add(w['root'])
                public=g.packet(w)
                self.assertEqual(set(public),{'schema','rows','support','calibration','limits'})
                for ex in w['support']+w['calibration']+w['query']:
                    h=g.digest(ex['task']); self.assertNotIn(h,hashes); hashes.add(h)
                    self.assertTrue(g.verify(ex['task'],np.flatnonzero(g.labels(ex['mask']))))
        self.assertEqual(len(roots),144)
        self.assertEqual(len(hashes),1728)
    def test_dsl(self):
        p={'terms':[{'op':'freq','rows':[],'value':1,'weight':2.0}]}
        t={'C':[[1,0]]*12,'b':[0]*12,'p':5,'k':1}
        np.testing.assert_array_equal(g.scores(t,p),[2,0])
        for bad in [dict(p,extra=1),{'terms':p['terms']*13},{'terms':p['terms']*2},
                    {'terms':[dict(p['terms'][0],weight=float('nan'))]},
                    {'terms':[dict(p['terms'][0],op='eval')]},
                    {'terms':[dict(p['terms'][0],rows=[True])]},
                    {'terms':[dict(p['terms'][0],value=5)]}]:
            with self.assertRaises(ValueError): g.parse_program(bad,5)
    def test_ordered_search(self):
        import time
        for split in ('dev','transfer_mod','transfer_size','transfer_mix'):
            for i in range(5):
                ex=g.world(split,i)['query'][0]; y=g.labels(ex['mask']); t=ex['task']
                self.assertTrue(g.ordered_search(t,np.argsort(~y),time.perf_counter_ns()+10**9)[1])
                self.assertFalse(g.verify(t,[0,0])); self.assertFalse(g.verify(t,[-1]))
    def test_discovery_frozen(self):
        w=g.world('dev',2); pub=g.packet(w); p=g.discover(pub)
        self.assertEqual(p,g.discover(pub)); self.assertLessEqual(len(p['terms']),12)
        self.assertEqual(g.evaluate(w,p)['program_sha256'],g.digest(p))
    def test_auroc(self):
        y=np.array([False,False,True,True]); self.assertEqual(g.auc(np.zeros(4),y),.5)
        self.assertEqual(g.auc(np.arange(4),y),1.)

if __name__=='__main__': unittest.main()
