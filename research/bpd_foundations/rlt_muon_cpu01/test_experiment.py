import math
import unittest
from fractions import Fraction
import torch
from research.bpd_foundations.rlt_muon_cpu01.experiment import step, optimizers, PureSudokuTRM, WORDS, REV, RESET


class Toy:
    def __init__(self, f): self.f=f
    def encode_inputs(self,x): return x
    def act_step(self,h,l,emb): return self.f(h), self.f(l)
    def lm_head(self,h): return h


class FeedbackTests(unittest.TestCase):
    def test_constant_endpoint(self):
        h=torch.zeros(1,1,1,dtype=torch.float64); l=h.clone(); x=torch.zeros(1,dtype=torch.long)
        a,b,z=step(Toy(lambda h:torch.ones_like(h)),h,l,x,4,True)
        self.assertEqual(len(z),4); self.assertTrue(torch.equal(a,torch.ones_like(a)))
        self.assertTrue(torch.equal(b,torch.ones_like(b)))
        # The proposal remains the endpoint; advancement follows j/K.
        seen=[]
        def f(h): seen.append(float(h)); return torch.ones_like(h)
        step(Toy(f),h,l,x,4,True)
        self.assertEqual(seen[::2],[0.,.25,.5,.75])
    def test_sharp_scalar_product(self):
        L=Fraction(3,2)
        for k in (1,2,4,8,16):
            h=torch.ones(1,1,1,dtype=torch.float64); x=torch.zeros(1,dtype=torch.long)
            a,_,_=step(Toy(lambda h:float(L)*h),h,h,x,k,True)
            product=math.prod(1+(L-1)/j for j in range(1,k+1))
            self.assertAlmostEqual(float(a),float(product),places=12)
            self.assertLessEqual(float(product),math.exp(float(L-1)*sum(1/j for j in range(1,k+1))))
            b,_,_=step(Toy(lambda h:float(L)*h),h,h,x,k,False)
            self.assertAlmostEqual(float(b),float(L**k),places=12)
    def test_optimizer_partition_and_labels(self):
        m=PureSudokuTRM(hidden_size=32,num_heads=4,l_layers=1,h_cycles=1,l_cycles=1,puzzle_emb_len=1,seq_len=1)
        a,b=optimizers(m,True)
        aa={id(p) for g in a.param_groups for p in g['params']}; bb={id(p) for g in b.param_groups for p in g['params']}
        self.assertFalse(aa&bb); self.assertEqual(aa|bb,{id(p) for p in m.parameters()})
        self.assertTrue(all(p.ndim==2 for g in a.param_groups for p in g['params']))
        self.assertEqual((len(WORDS),len(REV),len(RESET)),(20,6,14))

if __name__=='__main__': unittest.main()
