import unittest
import numpy as np
from .transport import kernel,predict,normalized_context
from .transport_native import capture,check_pair,collect_panel

class TransportContracts(unittest.TestCase):
    def test_zero_and_context_kernel(self):
        d=np.eye(2);c=normalized_context(np.eye(2))
        np.testing.assert_array_equal(kernel(d,c,d,c,1.,False),np.eye(2))
        np.testing.assert_array_equal(kernel(d,c,d,c,1.,True),2*np.eye(2))
        f={"D":d,"C":c,"scale":np.array(1.),"response_basis":np.eye(2)[None],
           "linear":np.eye(2)[None],"contextual":np.eye(2)[None]}
        np.testing.assert_array_equal(predict(f,np.zeros_like(d),c,True),np.zeros((2,1,2)))
    def test_hook_order_cleanup_and_dose(self):
        import torch
        from torch import nn
        s=nn.Linear(2,2,bias=False).eval();t=nn.Identity().eval()
        with torch.no_grad():s.weight.copy_(torch.eye(2))
        def forward():
            x=torch.ones(1,2,2);x=t(x);x=s(x);x=t(x);return x[0,-1]
        clean=capture(s,t,forward,position=1,source_call=0,target_calls=[1])
        edit=capture(s,t,forward,position=1,source_call=0,target_calls=[1],delta=np.array([.125,0.]))
        d,audit=check_pair(clean,edit,np.array([.125,0.]))
        self.assertTrue(audit["eligible"]);np.testing.assert_array_equal(d,[.125,0.])
        np.testing.assert_array_equal(edit["target"]-clean["target"],[[.125,0.]])
        _,bad=check_pair(clean,edit,np.array([0.,.125]))
        self.assertFalse(bad["eligible"])
        with self.assertRaisesRegex(ValueError,"precede"):
            capture(s,t,forward,position=1,source_call=0,target_calls=[0])
        self.assertFalse(s._forward_hooks);self.assertFalse(t._forward_pre_hooks)

if __name__=="__main__":unittest.main()
