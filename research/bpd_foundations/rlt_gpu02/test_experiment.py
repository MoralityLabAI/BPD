import unittest
import torch
from research.bpd_foundations.rlt_gpu02.experiment import margins, margin_loss, REV2

class Tests(unittest.TestCase):
    def test_strict_margin(self):
        y=torch.zeros(3,20,dtype=torch.long); p=torch.zeros(3,20,11); p[:,:,0]=.5
        p[1,REV2[0],1]=.75; p[2,REV2[0],1]=.5
        torch.testing.assert_close(margins(p,y),torch.tensor([.5,-.25,0.]))
        self.assertTrue((p.argmax(-1)==y)[0,REV2].all()); self.assertFalse((p.argmax(-1)==y)[1,REV2].all())
    def test_margin_gradient(self):
        y=torch.zeros(2,20,dtype=torch.long); p=torch.randn(2,20,11,requires_grad=True)
        margin_loss(p,y).sum().backward(); self.assertTrue(torch.isfinite(p.grad).all())
    def test_shift_invariance(self):
        y=torch.arange(20).repeat(2,1)%11; p=torch.randn(2,20,11); shift=torch.randn(2,20,1)
        torch.testing.assert_close(margins(p,y),margins(p+shift,y)); torch.testing.assert_close(margin_loss(p,y),margin_loss(p+shift,y))
if __name__=='__main__': unittest.main()
