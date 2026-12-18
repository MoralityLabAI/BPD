import unittest
import torch
from trained_dory_bridge_model import ReturnBridge,orthonormal_projection,state_write


class BridgeTests(unittest.TestCase):
    def test_dory_write_and_control_match(self):
        P=orthonormal_projection(128,2560,71401)
        a=torch.arange(128,dtype=torch.float32)+1;b=torch.flip(a,[0]);site=torch.linspace(-1,1,2560)
        x,cx=state_write(site,a,P,.05);y,cy=state_write(site,b,P,.05)
        self.assertFalse(torch.equal(x,y));self.assertAlmostEqual(cx['actual_norm'],cx['requested_norm'],places=5)
        self.assertAlmostEqual(cx['actual_norm'],cy['actual_norm'],places=5)
    def test_trainable_return_has_gradient_and_fixed_dose(self):
        torch.manual_seed(71403);bridge=ReturnBridge();features=torch.randn(5,32);norm=torch.ones(5,1)*7
        delta=bridge(features,norm,.1);self.assertTrue(torch.allclose(delta.norm(dim=1),norm[:,0]*.1,atol=1e-6))
        delta.square().sum().backward();self.assertTrue(torch.isfinite(bridge.linear.weight.grad).all())
        bridge.zero_grad(set_to_none=True);delta=bridge(features,norm,.1);(delta[:,0].sum()).backward();self.assertGreater(float(bridge.linear.weight.grad.norm()),0.)


if __name__=='__main__':unittest.main()
