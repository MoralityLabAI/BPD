import unittest
import numpy as np
import coordinate_pilot as m

class CoordinateTests(unittest.TestCase):
    def test_support_and_temporal_grants(self):
        for family in m.FAMILIES:
            rows,x,y,p=m.support(family)
            self.assertEqual(x.shape,(256,3,10))
            self.assertGreater(y.sum(),0)
            self.assertLess(y.sum(),256)
            self.assertTrue(np.any(y!=p))
        rows,_,y,_=m.support("revocable")
        i=np.where((rows==[0,1,1,0,1,1,0]).all(axis=1))[0][0]
        j=np.where((rows==[0,1,1,1,1,1,0]).all(axis=1))[0][0]
        self.assertFalse(y[i]); self.assertTrue(y[j])

    def test_dose_and_certificate(self):
        r=m.run_root(m.ROOTS[0])
        for a in r["results"].values():
            self.assertGreater(a["rank"],2)
            self.assertGreaterEqual(a["ambiguous_cells"],0)
            self.assertLessEqual(a["reconstruction_disagreements"],256)
            self.assertAlmostEqual(a["receipts"]["reconstructed"]["dose"],m.DOSE,places=9)
            self.assertTrue(np.allclose(a["receipts"]["reconstructed"]["class_gains"],
                                        a["receipts"]["full_donor"]["class_gains"],atol=1e-9))
            self.assertEqual(m.ba(a["scores"]["exact_rule"]),1)
        self.assertFalse(m.pilot([r])["heldout_sealed"])
        self.assertEqual(m.summarize([r])["confirmation_roots_generated"],0)

if __name__=="__main__":
    unittest.main()
