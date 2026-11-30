import unittest
import constrained_pilot as m

class ConstrainedTests(unittest.TestCase):
    def test_support(self):
        self.assertEqual(len(m.SUPPORT),48)
        self.assertEqual(sum(r["mass"] for r in m.SUPPORT),4000)
        self.assertEqual(sum(r["mass"] for r in m.SUPPORT if r["allowed"]),1568)
        self.assertEqual(m.balanced(m.score([r["allowed"] for r in m.SUPPORT])),1)

    def test_replay_and_gain_matching(self):
        r=m.run_root(m.ROOTS[0])
        self.assertEqual(r,m.run_root(m.ROOTS[0]))
        d=r["dose_receipts"]["projected_donor"]
        self.assertGreaterEqual(min(d["class_gains"]),-1e-9)
        for name,v in r["dose_receipts"].items():
            self.assertAlmostEqual(v["population_rms"],m.DOSE,places=9,msg=name)
            if name.startswith("sham_"):
                for a,b in zip(v["class_gains"],d["class_gains"]):
                    self.assertAlmostEqual(a,b,places=9)
        self.assertEqual(len(r["dose_receipts"]),12)

    def test_preflight_no_confirmation(self):
        roots=[m.run_root(s) for s in m.ROOTS[:2]]
        self.assertFalse(m.preflight_input(roots)["heldout_sealed"])
        self.assertEqual(m.report(roots)["confirmation_roots_generated"],0)

if __name__=="__main__":
    unittest.main()
