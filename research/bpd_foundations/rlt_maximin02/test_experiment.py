import unittest
import torch
from research.bpd_foundations.rlt_maximin02.experiment import edit, norm, labels, margin, score, cost, REV, RESET, WORDS

class MaximinTests(unittest.TestCase):
    def test_spherical_chord_and_gradient(self):
        torch.manual_seed(4)
        x=torch.randn(8,2,32,dtype=torch.float64)
        q=torch.randn_like(x).requires_grad_()
        for d in (.5,1.,1.5,1.9):
            y=edit(x,q,norm(x)*d)
            self.assertTrue(torch.allclose(norm(x),norm(y),atol=1e-10))
            self.assertTrue(torch.allclose(norm(y-x),norm(x)*d,atol=1e-10))
        y.sum().backward()
        self.assertTrue(torch.isfinite(q.grad).all())
    def test_exact_labels(self):
        t=torch.arange(6)
        a,b=labels(torch.tensor([0,1]),t),labels(torch.tensor([1,0]),t)
        self.assertEqual((len(WORDS),len(REV),len(RESET)),(20,4,14))
        self.assertTrue(torch.equal(a[:,RESET],b[:,RESET]))
        self.assertTrue((a[:,REV]!=b[:,REV]).all())
    def test_worst_margin_and_signature(self):
        y=torch.zeros(2,20,dtype=torch.long)
        z=torch.zeros(2,20,11); z[...,0]=2.
        z[0,REV[0],1]=3.
        self.assertEqual(margin(z,y)[:,REV].amin(1).tolist(),[-1.,2.])
        self.assertEqual(score(z,y,z.argmax(-1)==y)['rev4'],1)
        self.assertGreater(float(cost(z,y,'margin')[0]),float(cost(z,y,'margin')[1]))
        self.assertGreater(float(cost(z,y,'ce')[0]),float(cost(z,y,'ce')[1]))
if __name__=='__main__': unittest.main()
