"""Constructed fixtures for Inkling native atlas; no pretrained weights."""
import unittest
import numpy as np
import torch

from test_pretrained_message_hook import FakeInklingMessage
from causal_atlas_native import (ReadEdgeHook,spherical_edit,scan,select,replay,
    orthobasis,forward_budget)


class TestNativeAtlas(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(90)
        self.module=FakeInklingMessage(width=12,n_layers=3)
        self.b2=torch.randn(1,3,1,12)
        self.b3=torch.randn(1,3,12)
        self.head=torch.randn(5,12)
        self.basis=orthobasis(np.eye(12)[:2])

    def run_model(self,d,sites,amount,matched,hooked):
        def forward():
            state=self.b3.clone()
            for _ in (1,2):
                previous=state
                messages=[self.module(self.b2,previous,layer)[:,:,3] for layer in range(3)]
                state=state+.08*torch.stack(messages).sum(0)
            return (self.head@state[0,-1]).detach().numpy()
        with torch.no_grad():
            if not hooked:
                return forward(),None
            with ReadEdgeHook(self.module,d,sites,amount,matched,nlayers=3) as hook:
                result=forward()
            return result,hook.finish()

    def test_sphere_and_signed_tangent(self):
        x=torch.tensor([1.,2.,3.],dtype=torch.float64)
        d=np.array([1.,0.,0.])
        for sign in (-1,1):
            y,r=spherical_edit(x,d,sign*.08,True)
            self.assertAlmostEqual(r["delivered_l2_fraction"],.08,places=12)
            self.assertAlmostEqual(r["delivered_norm_ratio"],1.,places=12)
        p,_=spherical_edit(x,d,1e-6,False)
        m,_=spherical_edit(x,d,-1e-6,False)
        t=torch.tensor(d)-x*(x@torch.tensor(d))/x.square().sum()
        torch.testing.assert_close((p-m)/2e-6,x.norm()*t,atol=1e-9,rtol=1e-8)

    def test_two_sites_and_replay(self):
        s=scan(self.run_model,self.basis)
        self.assertTrue(s["resolved"])
        self.assertLess(s["tied_sum_relative_error"],.05)
        d,selection=select(s["full"],s["local"],self.basis,123)
        self.assertTrue(selection["local_energy_gate"])
        r=replay(self.run_model,d,1,2)
        self.assertEqual(len(r["arms"]),6)
        for arm in r["arms"].values():
            for item in arm["interventions"]:
                for signed in item["signed"]:
                    hook=signed["hook"]
                    self.assertEqual(hook["calls"],6)
                    self.assertEqual(hook["physical_edits"],len(item["sites"]))

    def test_immutable_source_check_and_cleanup(self):
        with self.assertRaisesRegex(RuntimeError,"immutable"):
            with ReadEdgeHook(self.module,self.basis[:,0],(1,),.08,True,nlayers=3):
                self.module(self.b2,self.b3,0)
                self.module(self.b2,self.b3+1.,1)
        self.assertEqual(len(self.module._forward_pre_hooks),0)
        self.assertEqual(len(self.module._forward_hooks),0)

    def test_radial_and_rank_rejection(self):
        with self.assertRaisesRegex(ValueError,"degenerate"):
            spherical_edit(torch.tensor([1.,0.]),np.array([1.,0.]),.08,True)
        with self.assertRaisesRegex(ValueError,"dependent"):
            orthobasis(np.ones((2,4)))
        self.assertEqual(forward_budget(4,1,1),88)


if __name__=="__main__":
    unittest.main()
