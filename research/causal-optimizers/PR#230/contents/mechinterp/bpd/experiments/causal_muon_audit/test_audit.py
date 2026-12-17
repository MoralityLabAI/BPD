"""Numerical witness checks; no model training."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np
from certificate import best_bound, residual_bound
from audit import summarize, ARMS

_spec=importlib.util.spec_from_file_location(
    "solver",Path(__file__).resolve().parent.parent/"causal_muon02"/"pilot.py")
_solver=importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_solver)


class TestCertificate(unittest.TestCase):
    def test_scalar_identity(self):
        g=np.array([1.,0.])
        h=np.diag([1.,2.])
        d=np.array([.2,0.])
        self.assertEqual(best_bound(g,h,d,1.)["upper_gap"],0.)

    def test_bounds(self):
        rng=np.random.default_rng(86040501)
        for _ in range(300):
            n=9
            g=rng.normal(size=n)
            a=rng.normal(size=(n,n))
            h=a.T@a+.01*np.eye(n)
            a=rng.normal(size=(n,n))
            local=a.T@a+.01*np.eye(n)
            rho=.06
            q=rng.uniform(.05,.99)*rho*np.linalg.norm(g)
            d,_=_solver.minimum_damage(g,local,q,rho)
            optimum,lam=_solver.minimum_damage(g,h,q,rho)
            actual=float(d@h@d-optimum@h@optimum)
            self.assertGreaterEqual(actual,-1e-10)
            self.assertLessEqual(actual,best_bound(g,h,d,rho)["upper_gap"]+1e-10)
            if lam is not None:
                self.assertLess(residual_bound(g,h,optimum,rho,lam)["upper_gap"],1e-8)

    def test_invalid_metric(self):
        with self.assertRaises(AssertionError):
            residual_bound(np.ones(2),np.diag([1.,-1.]),np.zeros(2),1.)


class TestAudit(unittest.TestCase):
    def test_paired_root_accounting(self):
        rows=[]
        for i in range(4):
            arms={}
            for name in ARMS:
                adv=.1 if name=="transport" else 0.
                arms[name]={"prob_gain":adv,"new_probability":.5+adv,
                    "old_eval_drift":.2-adv,"old_eval_budget_ratio":1.1,
                    "old_recovered":0,"old_corrupted":1,"nonzero_steps":8,
                    "total_dose":.1,"trajectory":[{"grid_index":1,"cal_ce":1.,
                    "old_cal_drift":.1} for _ in range(8)]}
            rows.append({"arms":arms,"budget":.2})
        s=summarize(rows)
        self.assertEqual(s["n_roots"],4)
        self.assertEqual(s["contrasts"]["visit_local"]["strictly_dominant_roots"],4)
        self.assertEqual(s["arms"]["transport"]["old_corrupted"],4)
        self.assertAlmostEqual(s["contrasts"]["visit_local"]["transport_probability_advantage"]["mean"],.1)


if __name__=="__main__":
    unittest.main()
