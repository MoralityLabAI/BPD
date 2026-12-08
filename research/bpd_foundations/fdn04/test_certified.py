"""CPU finite numerical checks of the cap support construction."""
import math, unittest
import torch
from research.bpd_foundations.fdn04.certified import cap_geometry, support, edit, minimum_cap

class GeometryTests(unittest.TestCase):
    def setUp(self): torch.set_num_threads(1)
    def test_circle_grid(self):
        gen=torch.Generator().manual_seed(123); phi=torch.rand(96,1,1,generator=gen,dtype=torch.float64)*math.pi*2-math.pi
        x=torch.zeros(96,1,2,dtype=torch.float64); x[...,0]=1
        q=torch.cat((phi.cos(),phi.sin()),-1); g=cap_geometry(x,q,lambda x:x)
        for cap in (0.,.13,math.pi/3,math.pi/2,math.pi):
            grid=torch.linspace(-cap,cap,8193,dtype=x.dtype); pts=torch.stack((grid.cos(),grid.sin()),1)
            brute=(q[:,0]@pts.T).max(1).values; upper=support(g,cap); actual,_=edit(g,torch.tensor(cap,dtype=x.dtype))
            self.assertTrue(((upper-brute)>=-1e-10).all()); self.assertLess(float((upper-brute).max()),1e-6)
            self.assertTrue(torch.allclose((actual*q).sum((1,2)),upper,atol=1e-10,rtol=0))
    def test_antipodal_and_inactive(self):
        x=torch.tensor([[[1.,0.,0.]],[[1.,0.,0.]],[[0.,0.,0.]]],dtype=torch.float64); q=torch.tensor([[[-2.,0.,0.]],[[0.,0.,0.]],[[2.,0.,0.]]],dtype=x.dtype)
        g=cap_geometry(x,q,lambda x:x); out,_=edit(g,torch.tensor(math.pi/2,dtype=x.dtype))
        self.assertTrue(torch.allclose((out*q).sum((1,2)),support(g,math.pi/2),atol=1e-10,rtol=0)); self.assertTrue(torch.allclose(out.norm(dim=-1),x.norm(dim=-1)))
        self.assertTrue(torch.equal(out[1:],x[1:]))
    def test_projected_minimax_cap(self):
        x=torch.tensor([[[0.,1.,0.]],[[0.,1.,0.]],[[0.,1.,0.]]],dtype=torch.float64); q=torch.tensor([[[0.,-1.,0.]],[[0.,-1.,0.]],[[0.,1.,0.]]],dtype=x.dtype)
        def proj(x): return x*torch.tensor([0.,1.,1.],dtype=x.dtype)
        g=cap_geometry(x,q,proj); const=torch.tensor([0.,-2.,0.],dtype=x.dtype); cap,feasible,f=minimum_cap((g,),const,target=.5)
        self.assertEqual(feasible.tolist(),[True,False,True]); self.assertAlmostEqual(float(cap[0]),2*math.pi/3,places=10); self.assertEqual(float(cap[1]),0.); self.assertEqual(float(cap[2]),0.)
        out,_=edit(g,cap); self.assertTrue(torch.equal(out[...,0],x[...,0])); self.assertAlmostEqual(float(f(cap)[0]),.5,places=10)

if __name__=='__main__': unittest.main()
