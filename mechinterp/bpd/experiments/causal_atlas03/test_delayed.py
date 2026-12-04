import unittest
import numpy as np
import torch
from .delayed import rotate, modes


class TestDelayed(unittest.TestCase):
    def test_matched_chord(self):
        x=torch.tensor([[1.,0.,0.],[0.,2.,0.]],dtype=torch.float64)
        w=torch.tensor([[1.,3.,0.],[0.,1.,2.]],dtype=torch.float64)
        for sign in (-1,1):
            y,r=rotate(x,w,sign*.08,True)
            np.testing.assert_allclose(r["delivered_fraction"],[.08,.08],atol=1e-12)
            np.testing.assert_allclose(r["radius_ratio"],[1.,1.],atol=1e-12)
            self.assertTrue(all(r["valid"]))

    def test_radial_degenerate(self):
        x=torch.tensor([[1.,2.]])
        y,r=rotate(x,2*x,.08,True)
        self.assertTrue(torch.equal(x,y))
        self.assertEqual(r["valid"],[False])

    def test_tangent_derivative(self):
        x=torch.tensor([[1.,2.,0.]],dtype=torch.float64)
        w=torch.tensor([[3.,1.,2.]],dtype=torch.float64)
        p,_=rotate(x,w,1e-6,False)
        m,_=rotate(x,w,-1e-6,False)
        tangent=w-x*(x*w).sum()/x.square().sum()
        torch.testing.assert_close((p-m)/2e-6,tangent,atol=1e-9,rtol=1e-8)

    def test_known_delayed_mode(self):
        early=np.diag([1.,.001])
        late=np.diag([2.,1.])
        d,s=modes(early,late,np.eye(2))
        self.assertTrue(s["source_late_gate"])
        self.assertAlmostEqual(abs(d["delayed"][1]),1.)
        self.assertAlmostEqual(abs(d["future_only"][0]),1.)


if __name__=="__main__":
    unittest.main()
