import unittest,numpy as np
import torch
from torch import nn
from .loop_lens import SharedLens,fit_arm,predict_all
from .loop_lens_fixture import case,Teacher
class LoopLensContracts(unittest.TestCase):
    def spec(self):
        rng=np.random.default_rng(7);T,D,r,M=3,5,2,4
        return {"Q":np.stack([np.eye(D)[:,:r]]*T),"C":rng.normal(size=(T,r,M)),
          "zmean":np.zeros((T,r)),"zstd":np.ones((T,r)),"mean":np.zeros((T,D)),"std":np.ones((T,D)),
          "sae_ids":np.full((T,r),-1),"sae_mean":np.zeros(D),"sae_scale":np.array(1.),"sae_encoder":np.eye(D),"sae_bias":np.zeros(D),"sae_k":np.array(2)}
    def test_shared_single_visit_and_frozen_head(self):
        spec=self.spec();rng=np.random.default_rng(5);H=rng.normal(size=(8,3,5)).astype(np.float32)
        head=nn.Linear(5,7);before={k:v.clone() for k,v in head.state_dict().items()}
        lens,r=fit_arm(spec,head,H,np.arange(8)%7,H,H*.01,np.ones((8,2))*.001,monitor_count=2,steps=4,batch=4)
        p,rad=predict_all(lens,head,H);self.assertEqual(p.shape,(8,3,7));self.assertLessEqual(rad.max(),2.000001)
        H2=H.copy();H2[:,0]+=20
        p2,_=predict_all(lens,head,H2);np.testing.assert_array_equal(p[:,1:],p2[:,1:])
        for k,v in head.state_dict().items():self.assertTrue(torch.equal(v,before[k]))
        self.assertTrue(all(not x.requires_grad for x in head.parameters()))
        self.assertEqual(r["steps"],4)
    def test_intermediate_unspoken_and_hidden_bit(self):
        x,a,m=case(999,0,1,0,0,2,True,"action","fixture")
        xx,aa,mm=case(999,0,1,0,1,2,True,"action","fixture")
        self.assertTrue(torch.equal(x,xx));self.assertEqual(a,aa);self.assertEqual(m["label"],mm["label"])
        self.assertLess(a,3);self.assertIn(m["label"],(3,4))
        y,b,n=case(999,0,1,0,0,3,True,"action","fixture")
        self.assertLess(b,3);self.assertIn(n["label"],range(5,13))
    def test_map_descriptor_changes_features(self):
        s=self.spec();a=SharedLens(s);s2=dict(s,C=np.zeros_like(s["C"]));b=SharedLens(s2)
        h=torch.ones(1,5);t=torch.tensor([1])
        self.assertFalse(torch.equal(a.features(h,t),b.features(h,t)))
        self.assertEqual(sum(p.numel() for p in a.parameters()),sum(p.numel() for p in b.parameters()))
if __name__=="__main__":unittest.main()
