import math
import unittest
import torch
from research.bpd_foundations.fdn07.consistency import labels, margin, objective, outcome, edit, ninety, identity, WORDS, REV, RESET


class ConsistencyTests(unittest.TestCase):
    def test_exact_unary_contract(self):
        a=labels(torch.tensor([0,1]),torch.arange(6)); b=labels(torch.tensor([1,0]),torch.arange(6))
        self.assertEqual(len(WORDS),20)
        self.assertEqual(len(REV),6)
        self.assertTrue(torch.equal(a[:,RESET],b[:,RESET])); self.assertTrue((a[:,REV]!=b[:,REV]).all())
        logits=torch.nn.functional.one_hot(b,11).float()
        self.assertEqual(outcome(logits,b)["full"],2)
        logits[0,REV[-1],10]=2
        self.assertEqual(outcome(logits,b)["rev_all"],1)
        self.assertEqual(outcome(logits,b)["full"],1)

    def test_worst_loss_prefers_consistency(self):
        gold=torch.zeros(1,20,dtype=torch.long)
        a=torch.zeros(1,20,11); b=a.clone()
        a[...,0]=4.; b[...,0]=4.
        a[:,REV,0]=8.; a[:,REV[-1],0]=-.1
        b[:,REV,0]=1.8
        self.assertLess(float(objective(a,gold,"mean6")),float(objective(b,gold,"mean6")))
        self.assertGreater(float(objective(a,gold,"maximin6")),float(objective(b,gold,"maximin6")))
        self.assertEqual(outcome(a,gold)["rev_all"],0); self.assertEqual(outcome(b,gold)["rev_all"],1)

    def test_matched_geometry_gradient(self):
        torch.manual_seed(29)
        h,l=torch.randn(3,2,8,dtype=torch.float64),torch.randn(3,2,8,dtype=torch.float64)
        def null(x): return x*torch.tensor([0.,0.,1.,1.,1.,1.,1.,1.],dtype=x.dtype)
        q=torch.randn(3,2,2,8,dtype=torch.float64,requires_grad=True)
        eh,el=edit(h,l,q,null)
        self.assertTrue(torch.allclose(eh[...,:2],h[...,:2],atol=1e-12))
        self.assertTrue(torch.allclose(eh.norm(dim=-1),h.norm(dim=-1),atol=1e-12))
        self.assertTrue(torch.allclose((eh-h).norm(dim=-1),math.sqrt(2)*null(h).norm(dim=-1),atol=1e-12))
        self.assertTrue(torch.allclose((el-l).norm(dim=-1),math.sqrt(2)*l.norm(dim=-1),atol=1e-12))
        (eh.sum()+el.sum()).backward(); self.assertTrue(torch.isfinite(q.grad).all()); self.assertGreater(float(q.grad.norm()),0.)
        self.assertTrue(torch.equal(ninety(torch.zeros_like(l),l,identity),torch.zeros_like(l)))
        x=torch.tensor([[[1.,0.,0.]]],dtype=torch.float64)
        y=ninety(x,x,identity); self.assertTrue(torch.allclose((x*y).sum(-1),torch.zeros(1,1,dtype=x.dtype)))


if __name__=="__main__": unittest.main()
