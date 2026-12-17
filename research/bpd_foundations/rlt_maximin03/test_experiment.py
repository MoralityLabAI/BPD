import unittest
import torch
from research.bpd_foundations.rlt_maximin03.experiment import budgets, steer, norm, labels, REV, RESET

class Geometry(unittest.TestCase):
    def test_budget_match(self):
        h=torch.tensor([[[.4],[1.5],[8.]]],dtype=torch.float64); l=torch.tensor([[[2.],[2.],[1.]]],dtype=h.dtype)
        b=budgets(h,l)
        for key,(x,y) in b.items():
            self.assertTrue((x<=1.5*h+1e-12).all() and (y<=1.5*l+1e-12).all())
            want=1.5*torch.minimum(h,l) if key.startswith('common') else 1.5*l
            self.assertTrue(torch.allclose((x*x+y*y).sqrt(),want))
    def test_head_null_and_grad(self):
        torch.manual_seed(3); h=torch.randn(4,2,12,dtype=torch.float64); l=torch.randn_like(h); w=torch.randn(4,12,dtype=h.dtype)
        q=torch.linalg.svd(w,full_matrices=False)[2]; null=lambda z:z-(z@q.T)@q
        x=null(h); d=torch.randn_like(h,requires_grad=True); e=h-x+steer(x,d,norm(x)*1.5,null)
        self.assertTrue(torch.allclose(e@w.T,h@w.T,atol=1e-10)); self.assertTrue(torch.allclose(norm(e),norm(h)))
        self.assertTrue(torch.allclose(norm(e-h),norm(x)*1.5)); e.sum().backward(); self.assertTrue(torch.isfinite(d.grad).all())
        self.assertTrue(torch.equal(steer(l,d,0*norm(l),lambda x:x),l))
    def test_labels(self):
        a=labels(torch.tensor([0,1]),torch.arange(6)); b=labels(torch.tensor([1,0]),torch.arange(6))
        self.assertTrue((a[:,REV]!=b[:,REV]).all()); self.assertTrue(torch.equal(a[:,RESET],b[:,RESET]))
if __name__=='__main__': unittest.main()
