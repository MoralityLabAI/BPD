"""Independent small references for thresholds, exhaustive routing and the scorer."""
from itertools import product, combinations
import unittest

import numpy as np
from detector import infer as single_call
from estimate import tests as paired_tests
from protocol import FITS, panel, policy, previous
from windows_bpd import EDGES, classify, infer, enumerate_window, evaluate


class WindowTests(unittest.TestCase):
    def test_policy(self):
        for name,yes,no in [("Mirror",[0,1,0],[0,0,1]), ("Sort",[2,0,1],[1,0,2]),
                            ("Lamp",[1,0,0,0,0,1],[1,1,1,0,0,0]),
                            ("Pack",[11,8,3,2,1],[2,3,4,1,5])]:
            self.assertTrue(policy(name,yes))
            self.assertFalse(policy(name,no))
        for start in range(0,64,8):
            group = panel()[start:start+8]
            self.assertEqual(len(set((r["family"],r["cue"]) for r in group)),1)

    def test_thresholds(self):
        for k,need,edges in [(4,5,6),(8,21,28)]:
            np.testing.assert_array_equal(classify(2*np.arange(edges+1),k),np.arange(edges+1)>=need)
        self.assertEqual(classify(1,2),.5)

    def test_score_order(self):
        rng = np.random.default_rng(781)
        with np.load(previous.HERE/"detector.npz",allow_pickle=False) as f:
            a = rng.normal(f["center"][0],f["scale"][0],size=(1,64,2,32)).astype(np.float32)
            b = rng.normal(f["center"][1],f["scale"][1],size=(64,2,32)).astype(np.float32)
        h = infer(a,b,71)
        with np.load(previous.HERE/"detector.npz",allow_pickle=False) as f:
            for g,t,e,p in [(1,19,2,1),(0,0,1,2),(7,27,3,3),(5,7,0,2)]:
                i,j = (g*8+w for w in EDGES[t])
                x = np.array([[[a[0,i,e//2],b[i,p//2]],[a[0,j,e%2],b[j,p%2]]]])
                self.assertAlmostEqual(h[0,g,t,e,p],single_call(x,**f)["margin"][0],places=8)

    def test_closed_form_parity_channel(self):
        # A perfect pair classifier accepts equal relative signs. Disconnected
        # sequences pass iff both match or invert (also one error at length 8).
        signs = np.broadcast_to([0,1],(1,64,2))
        h = np.array([[1 if (e^p) in (0,3) else -1 for p in range(4)] for e in range(4)])
        result = evaluate(np.broadcast_to(h,(1,8,28,4,4)), signs)
        for k,fpr in [(2,.5),(4,2/16),(8,18/256)]:
            np.testing.assert_array_equal(result[k][0,0], [1-fpr/2,1,fpr])

    def test_enumeration(self):
        rng = np.random.default_rng(923)
        h = rng.normal(size=(1,28,4,4))
        r = rng.integers(2,size=(1,8,2))
        r[0,5] = 0
        def decision(ev,bits):
            votes = 0
            for i,j in combinations(range(4),2):
                t = EDGES.index((4+i,4+j))
                votes += int(h[0,t,2*ev[i]+ev[j],2*bits[i]+bits[j]]>0)
            return votes>=5
        live,off = [],[]
        for ev in product(range(2),repeat=4):
            live.append(decision(ev,[r[0,4+i,e] for i,e in enumerate(ev)]))
            off.extend(decision(ev,s) for s in product(range(2),repeat=4))
        np.testing.assert_array_equal(enumerate_window(h,r,4,4)[0],[np.mean(live),np.mean(off)])

    def test_holm_ties(self):
        for row in paired_tests({k:np.zeros((FITS,8,3)) for k in [2,4,8]}):
            self.assertEqual((row["ties"],row["holm"],row["improved"]),(100,1.,False))


if __name__ == "__main__":
    unittest.main()
