import unittest
import torch
from run import rosters,audit,arrays,batch,guided_graft,cache_components

class TestMLT03(unittest.TestCase):
    def test_roster_and_exact_lexical_null(self):
        r=rosters();a=audit(r)
        self.assertEqual(len(r["training_heads"]),544)
        self.assertEqual(a["development"]["unique_heads"],256)
        self.assertEqual(a["development"]["lexical_donor_signatures"],{1:0,2:0,4:0})
        self.assertEqual(r,rosters())
    def test_arrays_and_batch(self):
        r=rosters();a=arrays(r,"development")
        self.assertEqual(a["recipient"].shape,(64,11))
        self.assertTrue((a["recipient"][:,-4:]==a["donor"][:,-4:]).all())
        self.assertTrue((a["recipient"][:,-4:]==a["same"][:,-4:]).all())
        self.assertTrue((a["recipient"][:,-4:]==a["alternate"][:,-4:]).all())
        x,y=batch(r["training_heads"],torch.Generator().manual_seed(1))
        self.assertEqual(tuple(x.shape),(64,14));self.assertEqual(tuple(y.shape),(64,14))
        self.assertTrue((y[:,0]==-1).all())
    def test_guided_geometry_and_untouched(self):
        torch.manual_seed(42)
        def state():
            return dict(position=11,num_loops=1,sequence_kv=[[(torch.randn(3,11,2,4,dtype=torch.float64),torch.randn(3,11,2,4,dtype=torch.float64))]])
        rec,donor,same=state(),state(),state()
        for cut in (1,2,4):
            out,g=guided_graft(rec,donor,same,cut,5)
            self.assertLess(g["max_component_relative_radius_error"],2e-6)
            self.assertLess(g["max_component_relative_displacement_error"],2e-6)
            self.assertEqual(g["counts"]["guided"],6)
            for (k,t),(j,v) in zip(cache_components(rec),cache_components(out)):
                self.assertEqual(k,j);self.assertTrue(torch.equal(t[:,:-cut],v[:,:-cut]))
    def test_guided_degeneracy(self):
        a=torch.ones((1,11,2,4),dtype=torch.float64)
        def state(t):return dict(position=11,num_loops=1,sequence_kv=[[(t.clone(),t.clone())]])
        out,g=guided_graft(state(a),state(a),state(a),4,5)
        self.assertEqual(g["counts"]["identical"],2)
        self.assertEqual(g["max_component_relative_displacement_error"],0)
        out,g=guided_graft(state(a),state(-a),state(a),4,5)
        self.assertEqual(g["counts"]["radial"],2)
