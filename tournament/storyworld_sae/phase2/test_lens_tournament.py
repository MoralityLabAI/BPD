import unittest,tempfile
import numpy as np
import torch
from torch import nn
from .lens_tournament import TournamentLens,capacity,token_gradients,fit_arm,readouts,gradient_retention,ARMS,PRIMARY
from .constrained_lens import aligned_span
class TournamentContracts(unittest.TestCase):
    def spec(self):
        rng=np.random.default_rng(19);T,D,r,M=3,32,4,13
        Q=np.stack([np.linalg.qr(rng.normal(size=(D,r)))[0] for _ in range(T)])
        return {"Q":Q,"output_basis":aligned_span(Q),"output_origin":aligned_span(Q),"C":rng.normal(size=(T,r,M)),
          "mean":np.zeros((T,D)),"std":np.ones((T,D)),"zmean":np.zeros((T,r)),"zstd":np.ones((T,r)),
          "sae_mean":np.zeros(D),"sae_scale":np.array(1.),"sae_encoder":np.eye(D),"sae_bias":np.zeros(D),
          "sae_k":np.array(6),"sae_ids":np.full((T,r),-1)}
    def test_capacity_and_span(self):
        sp=self.spec()
        self.assertEqual(capacity(sp,PRIMARY[0],3,2587),capacity(sp,PRIMARY[1],3,2587))
        for arm in ARMS:
            c=capacity(sp,arm,3,2587)
            l=TournamentLens(sp,arm=arm,monitor_count=3,width=c["width"])
            self.assertEqual(c["parameters"],sum(p.numel() for p in l.parameters()))
            self.assertLessEqual(c["relative_mismatch"],.02)
        l=TournamentLens(sp,arm=PRIMARY[0],monitor_count=3,width=36)
        with torch.no_grad():l.chart.normal_(0,.2)
        Q=l.output_chart();np.testing.assert_allclose((Q.transpose(1,2)@Q).detach().numpy(),np.stack([np.eye(4)]*3),atol=2e-6)
    def test_gradients_and_training(self):
        sp=self.spec();rng=np.random.default_rng(77);H=rng.normal(size=(8,3,32)).astype(np.float32);E=rng.normal(size=(8,3));E-=E.mean(1,keepdims=True)
        head=nn.Linear(32,13);gold=np.arange(8);old={k:v.clone() for k,v in head.state_dict().items()}
        G=token_gradients(head,H,gold,batch=4);self.assertEqual(G.shape,H.shape)
        arm=PRIMARY[0];cap=capacity(sp,arm,3,2587)
        l,r=fit_arm(sp,head,H,gold,H,H*.02,E,arm=arm,monitor_count=3,width=cap["width"],steps=8,batch=4)
        self.assertGreater(float(l.chart.detach().norm()),0)
        o,rad,leak=readouts(l,head,H);self.assertLessEqual(leak.max(),3e-5)
        H2=H.copy();H2[:,0]+=10;o2,*_=readouts(l,head,H2);np.testing.assert_array_equal(o[:,1:],o2[:,1:])
        self.assertTrue(all(torch.equal(v,head.state_dict()[k]) for k,v in old.items()))
        rr=[{"root_id":str(i//2)} for i in range(8)]
        self.assertTrue(all(0<=v<=1.000001 for v in gradient_retention(l,G,rr)))
        self.assertEqual(r["trainable_parameters"],cap["parameters"])
    def test_raw_features_ignore_maps(self):
        sp=self.spec();a=TournamentLens(sp,arm="raw__learned",monitor_count=3,width=36)
        s=dict(sp,Q=sp["Q"]*9,C=sp["C"]*100)
        b=TournamentLens(s,arm="raw__learned",monitor_count=3,width=36)
        h=torch.ones(2,32);t=torch.tensor([1,2]);torch.testing.assert_close(a.features(h,t),b.features(h,t))
if __name__=="__main__":unittest.main()
