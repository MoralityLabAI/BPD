import unittest
import torch
from research.bpd_foundations.rlt01.lens import Lens, rotate, labels, WORDS, REV, RESET

class Tests(unittest.TestCase):
    def test_geometry_and_gradient(self):
        torch.manual_seed(12)
        x=torch.randn(8,2,32)
        d=torch.randn_like(x).requires_grad_()
        y=rotate(x,d)
        torch.testing.assert_close(y.norm(dim=-1),x.norm(dim=-1))
        torch.testing.assert_close((y-x).norm(dim=-1),x.norm(dim=-1))
        y.square().sum().backward()
        self.assertTrue(torch.isfinite(d.grad).all())
        with self.assertRaises(ValueError):
            rotate(x,torch.zeros_like(x))
    def test_finite_contract(self):
        s=torch.tensor([0,1])
        tok=torch.arange(6)
        a,b=labels(s,tok),labels(1-s,tok)
        self.assertEqual(len(WORDS),20)
        self.assertEqual(len(REV),6)
        self.assertEqual(len(RESET),14)
        self.assertTrue(torch.equal(a[:,RESET],b[:,RESET]))
        self.assertTrue((a[:,REV]!=b[:,REV]).all())
    def test_lens_shape_and_muon(self):
        x=torch.randn(8,2,32); s=torch.arange(8)%2
        a=Lens(); opt=torch.optim.Muon(a.parameters(),lr=.004,weight_decay=.01,adjust_lr_fn='match_rms_adamw')
        z,r,n,d=a(x,s)
        self.assertEqual(tuple(z.shape),(8,4))
        self.assertEqual(tuple(d.shape),tuple(x.shape))
        self.assertEqual(sum(p.numel() for p in a.parameters()),532)
        before=a.E.weight.detach().clone()
        (z.square().mean()+r.square().mean()+n.square().mean()+d.square().mean()).backward()
        opt.step()
        self.assertFalse(torch.equal(before,a.E.weight))
        self.assertTrue(all(torch.isfinite(p).all() for p in a.parameters()))
if __name__=='__main__': unittest.main()
