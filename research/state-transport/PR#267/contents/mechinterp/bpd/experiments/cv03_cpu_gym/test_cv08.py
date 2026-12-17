import unittest
import torch
import cv08 as g
from test_cv06 import AttentionFixture,fixture_rows

class CV08Tests(unittest.TestCase):
    def test_factorial_delivery(self):
        clean=tuple(torch.full((1,2,3),float(i+1)) for i in range(3)); corrupt=tuple(torch.zeros_like(a) for a in clean)
        for b in g.BITS:
            xs,rec=g.hybrid(clean,corrupt,b)
            for i,name in enumerate(g.NAMES):
                self.assertTrue(torch.equal(xs[i],clean[i] if b[i]=='1' else corrupt[i])); self.assertEqual(rec[name]['selected_sha256'],rec[name]['expected_sha256']); self.assertTrue(rec[name]['exact_delivery'])
        with self.assertRaises(ValueError): g.hybrid(clean,corrupt,'0011')
    def test_fixture(self):
        model=AttentionFixture().eval(); row=fixture_rows()['d00']; r=g.run_root(model,'d00',row)
        self.assertEqual(set(r['arms']),set(g.BITS)); self.assertEqual(r['arms']['000']['native_endpoint_max_error'],0); self.assertEqual(r['arms']['111']['native_endpoint_max_error'],0)
        for b in g.BITS:
            for i,name in enumerate(g.NAMES): self.assertEqual(r['arms'][b]['source_receipt'][name]['selected_sha256'],r['prefix_sha256']['clean' if b[i]=='1' else 'corrupt'][i])
    def test_effects_and_gate(self):
        rows=[]
        for i in range(24):
            arms={b:{'blank_accuracy':.4+.1*int(b[0])+.05*int(b[1])+.2*int(b[2]),'whole_exact':False,'target_correct':True} for b in g.BITS}; rows.append({'root':str(i),'arms':arms})
        s=g.summarize(rows); self.assertAlmostEqual(s['factorial_effects']['H']['mean'],.1); self.assertAlmostEqual(s['factorial_effects']['L']['mean'],.05); self.assertAlmostEqual(s['factorial_effects']['X']['mean'],.2); self.assertAlmostEqual(s['HL_synergy_at_corrupt_X']['mean'],0.); self.assertEqual(s['gate']['selected_state_arm'],'110')
        for r in rows:
            for v in r['arms'].values(): v['blank_accuracy']=1.; v['whole_exact']=True
        self.assertEqual(g.summarize(rows)['gate']['verdict'],'REDESIGN_OR_PILOT_ONLY')
    def test_upstream_mini(self):
        try: from mechinterp.bpd.adapters.trm import build_mini_trm
        except ModuleNotFoundError: self.skipTest('upstream source unavailable in offline fixture')
        model=build_mini_trm(hidden_size=32,num_heads=4,l_layers=2,h_cycles=2,l_cycles=2,puzzle_emb_len=2,seq_len=81)
        r=g.run_root(model,'d00',fixture_rows()['d00']); self.assertEqual(r['arms']['111']['native_endpoint_max_error'],0)

if __name__=='__main__': unittest.main()
