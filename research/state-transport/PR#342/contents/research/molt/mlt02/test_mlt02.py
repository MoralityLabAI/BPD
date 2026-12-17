import unittest
import torch
from run import rosters, choose_budget, suffix_graft, cache_components, CAL, BUDGETS, contrasts

class Tests(unittest.TestCase):
    def test_rosters(self):
        r=rosters()
        self.assertEqual((len(r["training_words"]),len(r["calibration_words"]),len(r["development_words"])),(731,96,91))
        for part in ("calibration","development"):
            rows=r[part+"_pairs"]
            self.assertEqual(len(rows),64)
            self.assertEqual(sum(p["recipient"]["state"] for p in rows),32)
            self.assertEqual(len({(p[s]["initial"],p[s]["word"]) for p in rows for s in ("recipient","donor")}),128)
            self.assertTrue(all(p["recipient"]["state"]!=p["donor"]["state"] for p in rows))
        self.assertFalse(set(r["development_words"])&set(r["prior_scored_words"]))
        self.assertEqual(r,rosters())
    def test_budget(self):
        rows=[dict(budgets={str(b):{"passed":b>=1024} for b in BUDGETS}) for _ in CAL]
        self.assertEqual(choose_budget(rows),1024)
        rows[0]["budgets"]["1024"]["passed"]=False
        self.assertEqual(choose_budget(rows),1536)
        rows[0]["budgets"]["1536"]["passed"]=False
        self.assertIsNone(choose_budget(rows))
        self.assertIsNone(choose_budget(rows[:2]))
    def test_suffix_and_sham(self):
        torch.manual_seed(12)
        def state():
            return dict(position=8,num_loops=1,encoder_kv=[[(torch.randn(2,8,2,4,dtype=torch.float64),torch.randn(2,8,2,4,dtype=torch.float64))]],
                        decoder_kv=[(torch.randn(2,8,2,4,dtype=torch.float64),torch.randn(2,8,2,4,dtype=torch.float64))])
        rec,donor=state(),state()
        before=dict(cache_components(rec))
        for cut in (1,2,4):
            out,receipt=suffix_graft(rec,donor,cut,"encoder")
            for k,t in cache_components(out):
                self.assertTrue(torch.equal(t[:,:-cut],before[k][:,:-cut]))
                target=dict(cache_components(donor))[k] if k.startswith("encoder.") else before[k]
                self.assertTrue(torch.equal(t[:,-cut:],target[:,-cut:]))
            self.assertEqual(receipt["selected_count_per_case"],cut*16)
            sham,r=suffix_graft(rec,donor,cut,"encoder",12)
            self.assertLess(r["max_component_relative_radius_error"],2e-6)
            self.assertLess(r["max_component_relative_displacement_error"],2e-6)
            self.assertTrue(r["untouched_exact"])
        with self.assertRaises(ValueError): suffix_graft(rec,donor,9)
    def test_family(self):
        self.assertEqual(sum(len(contrasts(a)) for a in ("residual","molt_r","molt_kv","umolt")),14)
