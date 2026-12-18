"""FDN-05 finite contracts and ridge checks."""
import unittest
import torch
from research.bpd_foundations.fdn05.behavior import WORDS, REV, RESET, FIT_WORDS, TABLE, ridge, margins

class Contracts(unittest.TestCase):
    def test_finite_signature(self):
        self.assertEqual(len(WORDS),20)
        self.assertEqual(len(REV),6)
        self.assertEqual(len(RESET),14)
        for i,w in enumerate(WORDS):
            s=torch.arange(2)
            for op in w: s=TABLE[op,s]
            self.assertEqual(int(s[0]!=s[1]),int(i in REV))
        self.assertEqual(set(FIT_WORDS),{(0,),(1,),(0,0),(1,1)})
    def test_ridge_normal_equation(self):
        g=torch.Generator().manual_seed(9)
        x=torch.randn(32,5,generator=g,dtype=torch.double)
        y=torch.randn(32,4,generator=g,dtype=torch.double)
        for intercept in (False,True):
            w,b=ridge(x,y,intercept)
            X=x-x.mean(0) if intercept else x
            lam=.01*(X.T@X).diag().mean()
            self.assertTrue(torch.allclose(X.T@(x@w+b-y)+lam*w,torch.zeros_like(w),atol=1e-10))
    def test_parity_alignment(self):
        x=torch.zeros(2,4,11); x[:,:,7]=torch.tensor([1.,-1.,1.,1.]); x[0]*=-1
        self.assertTrue(torch.equal(margins(x,torch.tensor([3,7,2,4,5,6])),torch.tensor([[-1.]*4,[1.]*4])))

if __name__=='__main__': unittest.main()
