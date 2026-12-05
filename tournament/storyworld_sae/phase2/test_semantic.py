import unittest
import numpy as np
from .semantic_basis import oriented_response,project_panel,ARMS
from .semantic_native import capture_read,donor_panel

class SemanticContracts(unittest.TestCase):
    def test_semantic_orientation(self):
        r=np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])
        q,v,stats=oriented_response(r,np.array([1.,-1.,0.,0.]),np.array([2.,-2.,1.,-1.]),np.ones(4))
        np.testing.assert_allclose(q,[1.,0.]);np.testing.assert_allclose(v,q)
        self.assertEqual(stats["sign_agreement"],.5)
        with self.assertRaisesRegex(ValueError,"unresolved"):oriented_response(r,np.ones(4),-np.ones(4),np.ones(4))
    def test_common_donor_dose(self):
        axes={a:np.array([[1.],[0.]]) if i%2 else np.array([[0.],[1.]]) for i,a in enumerate(ARMS)}
        ed,report=project_panel([0.,0.],[3.,4.],axes,.2)
        self.assertTrue(report["eligible"])
        for a,d in ed.items():self.assertAlmostEqual(np.linalg.norm(d),0. if a=="sham" else .2)
        ed,report=project_panel([0.,0.],[3.,0.],axes,.2)
        self.assertFalse(report["eligible"]);self.assertEqual(ed,{})
    def test_native_patch_scope(self):
        import torch
        from torch import nn
        module=nn.Identity().eval()
        def forward():
            h=torch.tensor([[[1.,2.]]])
            h=module(h);h=module(h);return h[0,0]
        t=capture_read(module,forward,position=0,call=1,delta=np.array([.125,0.]))
        np.testing.assert_array_equal(t["before"],[1.,2.]);np.testing.assert_array_equal(t["after"],[1.125,2.])
        self.assertEqual(t["calls"],2);self.assertFalse(module._forward_pre_hooks)
        with self.assertRaises(ValueError):capture_read(module,forward,position=0,call=2)
        self.assertFalse(module._forward_pre_hooks)
if __name__=="__main__":unittest.main()
