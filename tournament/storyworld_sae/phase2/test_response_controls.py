import unittest
import numpy as np
from .response_controls import query_effect

class QueryTransport(unittest.TestCase):
    def test_finite_query_and_tangent(self):
        rng=np.random.default_rng(17)
        q=rng.normal(size=5);keys=rng.normal(size=(7,5));vals=rng.normal(size=(7,3));W=rng.normal(size=(9,3));d=rng.normal(size=5)
        def explicit(q):
            a=keys@q/np.sqrt(5);p=np.exp(a-a.max());return W@((p/p.sum())@vals)
        exact,tangent=query_effect(q,keys,vals,d,W)
        np.testing.assert_allclose(exact,explicit(q+d)-explicit(q),atol=1e-12)
        np.testing.assert_allclose(tangent,(explicit(q+1e-5*d)-explicit(q-1e-5*d))/2e-5,atol=1e-8)
        zero,_=query_effect(q,keys,vals,np.zeros(5),W)
        np.testing.assert_array_equal(zero,np.zeros(9))
    def test_constant_value_zero_and_geometry(self):
        q=np.array([1.,2.]);k=np.eye(2);v=np.ones((2,3));W=np.ones((4,3))
        e,t=query_effect(q,k,v,np.array([1.,-1.]),W)
        np.testing.assert_allclose(e,0,atol=1e-12);np.testing.assert_allclose(t,0,atol=1e-12)
        with self.assertRaises(ValueError):query_effect(q,k,v,np.ones(3),W)

if __name__=="__main__":unittest.main()
