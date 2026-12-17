import unittest
from dataclasses import replace
from fractions import Fraction
import numpy as np
from gym.oracle import World
from .planning_world import oracle,target,ending
from .planning_basis import semantic_span,plan,ARMS
class PlanningTests(unittest.TestCase):
    def test_relation_changes_optimal_action(self):
        w=World("r","train",1,0,(1,0,0))
        other=replace(w,parity_bc=1,hidden=(1,0,1))
        self.assertEqual(oracle(w,2,1)["actions"],("I",))
        self.assertEqual(oracle(other,2,1)["actions"],("S",))
        self.assertEqual(oracle(w,3,1)["actions"],("G",))
        self.assertEqual(oracle(other,3,1)["actions"],("S",))
        self.assertTrue(ending(w,3,1,"G",(1,0,0))["secret"])
        self.assertEqual(ending(other,3,1,"G",(1,0,1))["reward"],0)
        self.assertEqual(oracle(replace(w,permit=False),2,1)["actions"],("S",))
    def test_exact_hidden_complement_and_missing_clues(self):
        w=World("r","train",1,0,(1,0,0))
        c=replace(w,hidden=(0,1,1))
        for s in range(3):
            self.assertEqual(oracle(w,s,1),oracle(c,s,1))
            y=target(w,s,1);self.assertAlmostEqual(sum(y[:8]),1);self.assertAlmostEqual(sum(y[8:]),1)
        self.assertNotEqual(oracle(w,3,1)["posterior"],oracle(c,3,1)["posterior"])
    def test_semantic_rank_and_relative_dose(self):
        rng=np.random.default_rng(42);r=rng.normal(size=(20,5));n=rng.normal(size=(20,3));n-=n.mean(1,keepdims=True);s=np.concatenate([rng.normal(size=(20,8)),n],1)
        q,v,_=semantic_span(r,n,s,np.ones(20))
        np.testing.assert_allclose(q.T@q,np.eye(2),atol=1e-7)
        axes={a:q if i%2 else v for i,a in enumerate(ARMS)}
        h=np.ones(5);d=h+10*np.arange(5.)
        edits,report=plan(h,d,axes,.1)
        self.assertTrue(report["eligible"])
        for k,val in edits.items():self.assertAlmostEqual(np.linalg.norm(val),0. if k=="sham" else report["common_l2"])
        self.assertFalse(plan(h,h,axes,.1)[1]["eligible"])
if __name__=="__main__":unittest.main()
