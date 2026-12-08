import math, unittest
import torch
from research.bpd_foundations.rlt_maximin04.experiment import allocation, fixed_fraction, steer, norm

class Geometry(unittest.TestCase):
    def test_allocation_and_parent(self):
        rh=torch.tensor([.2,1.,2.,4.,0.],dtype=torch.float64); rl=torch.tensor([2.,2.,2.,2.,2.],dtype=rh.dtype)
        for t in (0.,.25,.5,1.):
            a,b=allocation(rh,rl,torch.full_like(rh,t))
            self.assertTrue(torch.allclose(a*a+b*b,(1.5*rl)**2))
            self.assertTrue((a<=1.5*rh+1e-12).all() and (b<=1.5*rl+1e-12).all())
        a,b=allocation(rh,rl,fixed_fraction(rh,rl))
        self.assertTrue(torch.allclose(a,torch.minimum(1.5*rh,1.5*rl/math.sqrt(2))))
    def test_zero_gradient_and_head(self):
        torch.manual_seed(7); x=torch.randn(5,2,8,dtype=torch.float64); x[...,:2]=0
        d=torch.randn_like(x); t=torch.zeros_like(norm(x),requires_grad=True)
        project=lambda y:y*y.new_tensor([0,0,1,1,1,1,1,1])
        a,b=allocation(norm(x),norm(x)*2,t); e=steer(x,d,a,project)
        self.assertTrue(torch.equal(e,x)); e.sum().backward(); self.assertTrue(torch.isfinite(t.grad).all()); self.assertGreater(float(t.grad.abs().sum()),0)
        for f in (.5,1.):
            c,_=allocation(norm(x),norm(x)*2,torch.full_like(t,f)); e=steer(x,d,c,project)
            self.assertTrue(torch.allclose(norm(e),norm(x),atol=1e-10)); self.assertTrue(torch.allclose(norm(e-x),c,atol=1e-10)); self.assertTrue(torch.equal(e[...,:2],x[...,:2]))
    def test_allocation_gradient(self):
        rh=torch.ones(2,2,1,dtype=torch.float64); rl=2*rh; t=torch.ones_like(rh,requires_grad=True)
        a,b=allocation(rh,rl,t); (a+b).sum().backward(); self.assertTrue(torch.isfinite(t.grad).all())
if __name__=='__main__': unittest.main()
