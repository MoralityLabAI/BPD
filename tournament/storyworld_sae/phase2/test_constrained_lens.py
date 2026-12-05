import unittest
import numpy as np
import torch
from torch import nn
from .constrained_lens import aligned_span,capacity,RoutedLens,fit_routed,readouts,validated_rosters
class RoutedContracts(unittest.TestCase):
    def spec(self):
        rng=np.random.default_rng(12);T,D,r,M=3,32,4,13
        Q=np.stack([np.linalg.qr(rng.normal(size=(D,r)))[0] for _ in range(T)])
        return {"Q":Q,"output_basis":aligned_span(Q),"C":rng.normal(size=(T,r,M)),
           "mean":np.zeros((T,D)),"std":np.ones((T,D)),"zmean":np.zeros((T,r)),"zstd":np.ones((T,r)),
           "sae_mean":np.zeros(D),"sae_scale":np.array(1.),"sae_encoder":np.eye(D),"sae_bias":np.zeros(D),
           "sae_k":np.array(6),"sae_ids":np.full((T,r),-1)}
    def test_native_rosters(self):
        from .loop_lens_fixture import LABEL_IDS,MONITOR_IDS
        labels,monitors=validated_rosters(np.array(LABEL_IDS,dtype=np.int64),np.array(MONITOR_IDS,dtype=np.int64),13)
        self.assertEqual(labels,list(range(3,13)))
        self.assertEqual(monitors,list(range(3)))
        self.assertEqual(validated_rosters([12,4],[8,0],13),([12,4],[8,0]))
        for ids in ([13],[True],[1.5],[1,1],[]):
            with self.assertRaises(ValueError):validated_rosters(ids,[0,2],13)
    def test_gauge_and_capacity(self):
        sp=self.spec();B=sp["output_basis"];Q=sp["Q"]
        for b,q in zip(B,Q):np.testing.assert_allclose(b@b.T,q@q.T,atol=1e-9)
        c=capacity(sp,3);self.assertEqual(c["span_parameters"],c["dense_parameters"])
        a=RoutedLens(sp,monitor_count=3,width=c["span_width"])
        b=RoutedLens(sp,monitor_count=3,width=c["dense_width"],dense=True)
        self.assertEqual(sum(x.numel() for x in a.parameters()),sum(x.numel() for x in b.parameters()))
    def test_train_and_single_visit_bound(self):
        sp=self.spec();c=capacity(sp,3);rng=np.random.default_rng(23)
        H=rng.normal(size=(8,3,32)).astype(np.float32);E=rng.normal(size=(8,3));E-=E.mean(1,keepdims=True)
        head=nn.Linear(32,13).eval();old={k:v.clone() for k,v in head.state_dict().items()}
        l,r=fit_routed(sp,head,H,np.arange(8),H,H*.01,E,monitor_count=3,width=c["span_width"],steps=5,batch=4)
        o,rad,leak=readouts(l,head,H)
        self.assertLessEqual(leak.max(),3e-5);self.assertLessEqual(rad.max(),2.00001)
        H2=H.copy();H2[:,0]+=5;o2,*_=readouts(l,head,H2)
        np.testing.assert_array_equal(o[:,1:],o2[:,1:])
        for k,v in old.items():self.assertTrue(torch.equal(head.state_dict()[k],v))
        self.assertEqual(r["trainable_parameters"],c["span_parameters"])
if __name__=="__main__":unittest.main()
