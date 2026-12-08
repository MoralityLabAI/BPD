import unittest
import torch
from research.bpd_foundations.rlt_gpu03.experiment import unit_tangent, support, choose, imitation
from research.bpd_foundations.rlt01.lens import Lens

class Tests(unittest.TestCase):
    def test_success_first(self):
        loss=torch.tensor([[1.,2.,1.],[3.,1.,1.],[2.,3.,2.]])
        success=torch.tensor([[False,False,True],[True,False,True],[True,False,False]])
        self.assertEqual(choose(loss,success).tolist(),[2,1,0])
    def test_shuffle_support(self):
        t=torch.tensor([0,0,0,1,1,1]); good=torch.tensor([True,False,True,False,True,False])
        mask,perm=support(t,good); self.assertEqual(mask.tolist(),[True,False,True,False,False,False]); self.assertEqual(perm.tolist(),[2,1,0,3,4,5])
        self.assertTrue(torch.equal(t[perm],t)); self.assertTrue((perm[mask]!=torch.arange(6)[mask]).all())
    def test_tangent_and_alignment(self):
        torch.manual_seed(5); l=torch.randn(6,2,32); q=unit_tangent(l,torch.randn_like(l)); t=torch.arange(6)%2
        torch.testing.assert_close((l*q).sum(-1),torch.zeros(6,2),atol=2e-6,rtol=0)
        torch.testing.assert_close(q.norm(dim=-1),torch.ones(6,2)); a=Lens(); mask,perm=support(t,torch.ones(6,dtype=torch.bool))
        o=dict(repeat=True,eligible=mask,perm=perm,q0=q,L1=l.repeat(4,1,1),q1=q.repeat(4,1,1))
        z=imitation(a,l,t,o)+imitation(a,l,t,o,True); z.backward(); self.assertTrue(all(torch.isfinite(p.grad).all() for p in a.parameters()))
        o['eligible']=torch.zeros_like(mask); self.assertEqual(float(imitation(a,l,t,o).detach()),0.)
if __name__=='__main__': unittest.main()
