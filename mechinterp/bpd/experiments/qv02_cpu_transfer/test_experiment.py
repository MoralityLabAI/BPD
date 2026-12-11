import unittest
import torch
import experiment as e

class Tests(unittest.TestCase):
    def test_quantizer(self):
        w=torch.tensor([[-3.,-2.,-1.,0.,1.,2.,3.]])
        self.assertTrue(torch.equal(e.quant(w,3),w))
        self.assertTrue(torch.equal(e.quant(torch.zeros(2,8),3),torch.zeros(2,8)))
    def test_transition_labels(self):
        for f in range(4):
            x,t,y=e.examples(e.gen(42),torch.randperm(e.N,generator=e.gen(43)),f,32,16)
            for i in range(16):
                x=t[torch.arange(len(x)),x]
                self.assertTrue(torch.equal(x,y[:,i]))
    def test_project_rank_identity(self):
        w=torch.randn(8,8,generator=e.gen(9))
        a=e.project({'Q':w},{'Q':torch.eye(8)},2)['Q']
        self.assertTrue(torch.allclose(a,e.trunc(w,2),atol=1e-6))
        self.assertLessEqual(int(torch.linalg.matrix_rank(a)),2)
    def test_full_rank_roundtrip(self):
        w=torch.randn(8,8,generator=e.gen(3));g=torch.diag(torch.arange(1,9).float())
        self.assertTrue(torch.allclose(e.project({'Q':w},{'Q':g},8)['Q'],w,atol=2e-6))
    def test_smoke(self):
        a=e.root(10,2)['arms']
        self.assertEqual(len(a),17)
        self.assertAlmostEqual(a['svd3']['pre_norm'],a['weighted3']['pre_norm'],places=5)
        for k in a:
            if k in ('fp','ptq3','ptq2','ptq4'):continue
            if k in ('qv3_to2','qv3_to4','qv4_to4'):continue
            for i in range(5):
                self.assertEqual(round((a[k]['acc'][i]-a['ptq3']['acc'][i])*512),a[k]['recovery'][i]-a[k]['corruption'][i])
if __name__=='__main__':unittest.main()
