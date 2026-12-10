import unittest
import json
import numpy as np
from .audit import advancement
import torch
from research.bpd_foundations.rlt_gpu01.gym import teacher, rollout as parent_rollout
from .experiment import Allocator, CANDIDATES, GRID, rollout, select_fixed, shuffle_indices, steer


class AllocationTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_advancement_is_json_serializable(self):
        means=dict(shuffle=.01,wrong=.01,sham=.01,full2=0.,corruption=.01)
        for effects,expected in [([.01]*12,False),([.11]*12,True)]:
            result=advancement(False,False,np.array(effects),means)
            self.assertIs(result,expected)
            self.assertEqual(json.loads(json.dumps({"advancement":result}))["advancement"],expected)
        self.assertIs(advancement(True,False,np.array([.11]),means),False)
        self.assertIs(advancement(False,True,np.array([.11]),means),False)

    def test_chord_and_endpoints(self):
        torch.manual_seed(9)
        x=torch.randn(8,2,32); d=torch.randn_like(x)
        a=torch.tensor([0.,.05,.25,.5,.75,.9,.95,1.],requires_grad=True)
        r=x.norm(dim=-1,keepdim=True)
        y=steer(x,d,r*a[:,None,None])
        torch.testing.assert_close(y.norm(dim=-1,keepdim=True),r)
        torch.testing.assert_close((y-x).norm(dim=-1,keepdim=True),r*a[:,None,None],atol=1e-6,rtol=1e-5)
        self.assertTrue(torch.equal(y[0],x[0]))
        y.sum().backward(); self.assertTrue(torch.isfinite(a.grad).all())
        with self.assertRaises(ValueError): steer(x,d,2*r)

    def test_parent_equivalence_and_allocator_grad(self):
        m,t,tr,_,lens,*_=teacher(1262499,8)
        h,l,s=tr; d=lambda x,y,j:lens(x,y)[-1]
        for alpha,repeat in ((.5,True),(1.,False)):
            a=l.new_full((len(l),),alpha)
            new,cert,_=rollout(m,h,l,t,1-s,d,a,True)
            old=parent_rollout(m,h,l,t,1-s,d,repeat)
            torch.testing.assert_close(new,old,atol=2e-4,rtol=2e-4)
            self.assertTrue(cert["h_equal"]); self.assertEqual(cert["head"],0.)
        lens.requires_grad_(False); alloc=Allocator(True)
        p=rollout(m,h,l,t,1-s,d,alloc(lens,l,1-s))
        p.square().mean().backward()
        self.assertTrue(all(q.grad is not None and torch.isfinite(q.grad).all() for q in alloc.parameters()))
        self.assertTrue(all(q.grad is None for q in lens.parameters()))

    def test_train_selection_and_shuffle(self):
        v={name:{"joint":2,"ce":1.} for name in CANDIDATES}
        self.assertEqual(select_fixed(v),"grid0")
        v["grid4"]["joint"]=3;self.assertEqual(select_fixed(v),"grid4")
        v["constant"]={"joint":3,"ce":.9}; self.assertEqual(select_fixed(v),"constant")
        t=torch.tensor([0,1,0,1,1,0])
        ix=shuffle_indices(t)
        self.assertTrue(torch.equal(t,t[ix]))
        self.assertTrue((ix!=torch.arange(len(t))).all())
