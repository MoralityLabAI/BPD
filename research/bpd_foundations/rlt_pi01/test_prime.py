import unittest, math
import torch
from research.bpd_foundations.rlt_pi01.prime_cpu import PrimeCPU, orthogonalize
from research.bpd_foundations.rlt02.experiment import step

class Tests(unittest.TestCase):
    def test_zero_and_shapes(self):
        for shape in ((4,64),(64,4),(4,5)):
            a=torch.zeros(shape); self.assertTrue(torch.equal(orthogonalize(a),a.bfloat16()))
            b=torch.randn(shape); out=orthogonalize(b); self.assertEqual(out.shape,b.shape); self.assertTrue(torch.isfinite(out).all())
    def test_update_and_momentum(self):
        p=torch.nn.Parameter(torch.randn(4,5)); opt=PrimeCPU([p]); g=torch.randn_like(p); m=torch.zeros_like(p)
        for _ in range(3):
            before=p.detach().clone(); p.grad=g.clone(); m.mul_(.95).add_(g)
            u=orthogonalize((m*.95+g).bfloat16()); want=before*(1-torch.tensor(.004)*torch.tensor(.01))-u*(torch.tensor(.004)*(.2*math.sqrt(5)))
            opt.step(); torch.testing.assert_close(opt.state[p]['momentum'],m,rtol=0,atol=0); torch.testing.assert_close(p,want,rtol=0,atol=0)
    def test_matched_rms(self):
        p=torch.nn.Parameter(torch.randn(4,64)); opt=PrimeCPU([p]); p.square().sum().backward(); _,actual,_=step(opt,[p],[.002]); self.assertAlmostEqual(actual[0],.002,places=7)
if __name__=='__main__': unittest.main()
