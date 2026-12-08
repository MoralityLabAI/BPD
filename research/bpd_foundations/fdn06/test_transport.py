import math, unittest
import torch
from research.bpd_foundations.fdn06.transport import chord_for_donor, steer, nearest, labels
from research.bpd_foundations.fdn05.behavior import REV, RESET

class TransportTests(unittest.TestCase):
    def test_donor_and_cap(self):
        x=torch.tensor([[[2.,0.,0.]]],dtype=torch.float64); q=torch.tensor([[[0.,3.,0.]]],dtype=x.dtype)
        self.assertTrue(torch.allclose(steer(x,q,chord_for_donor(x,q,math.pi/2)),torch.tensor([[[0.,2.,0.]]],dtype=x.dtype),atol=1e-12))
        out=steer(x,q,chord_for_donor(x,q,math.pi/4))
        self.assertTrue(torch.allclose(out,torch.tensor([[[math.sqrt(2),math.sqrt(2),0.]]],dtype=x.dtype),atol=1e-12))
    def test_common_null_chord(self):
        def proj(x): return x*torch.tensor([0.,1.,1.],dtype=x.dtype)
        x=torch.tensor([[[0.,1.,0.]],[[0.,2.,0.]]],dtype=torch.float64)
        q=torch.tensor([[[3.,0.,1.]],[[3.,-2.,0.]]],dtype=x.dtype)
        dose=torch.tensor([[[1.]],[[1.]]],dtype=x.dtype); y=steer(x,q,dose,proj)
        self.assertTrue(torch.equal(y[...,0],x[...,0])); self.assertTrue(torch.allclose((y-x).norm(dim=-1,keepdim=True),dose))
        self.assertTrue(torch.equal(steer(x,q,torch.zeros_like(dose),proj),x))
    def test_roster_and_labels(self):
        x=torch.tensor([[[1.,0.]],[[2.,0.]]]); t=torch.tensor([[[1.,0.]],[[2.,0.]],[[10.,0.]]]); s=torch.tensor([0,1]); ts=torch.tensor([0,1,1])
        self.assertEqual(nearest(x,t,s,ts,True).tolist(),[1,0]); self.assertEqual(nearest(x,t,s,ts,False).tolist(),[0,1])
        a,b=labels(s,torch.arange(6)),labels(1-s,torch.arange(6))
        self.assertTrue(torch.equal(a[:,RESET],b[:,RESET])); self.assertTrue((a[:,REV]!=b[:,REV]).all())

if __name__=="__main__": unittest.main()
