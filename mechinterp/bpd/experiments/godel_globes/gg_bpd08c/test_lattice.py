import unittest
import numpy as np
from lattice import (as_bf16,independent_pair,symmetric_pair,best_symmetric_component,metrics,pair_geometry,
                     radial_direction,choose_sham,admitted,reader_effect)


class LatticeTests(unittest.TestCase):
    def test_symmetric_states_and_binade_crossings(self):
        b=as_bf16(np.array([0.,1.,-2.,3.125,128.,-0.125]))
        d=np.array([.2,.04,.19,.1,2.,-.01]);p,m=symmetric_pair(b,d)
        self.assertTrue(np.array_equal(p,-m))
        self.assertTrue(np.array_equal(as_bf16(b+p),b+p))
        self.assertTrue(np.array_equal(as_bf16(b+m),b+m))
        self.assertTrue(np.any(p!=0))
        x,y=independent_pair(b,d)
        self.assertTrue(np.array_equal(as_bf16(b+x),b+x))
        self.assertTrue(np.array_equal(as_bf16(b+y),b+y))

    def test_deterministic_radial_candidates_and_metrics(self):
        rng=np.random.default_rng(88);b=as_bf16(rng.normal(size=256));u=rng.normal(size=256);u/=np.linalg.norm(u)
        basis=np.linalg.qr(rng.normal(size=(256,8)))[0];dose=.1*np.linalg.norm(b)
        p,m=symmetric_pair(b,dose*u)
        bp,bm,metric,scale=best_symmetric_component(b,dose*u,basis)
        self.assertTrue(np.array_equal(bp,-bm))
        self.assertGreaterEqual(metric[0]['directional_cosine'],metrics(b,p,dose*u,basis)['directional_cosine'])
        x=choose_sham(b,u,p,m,dose,basis,112)
        y=choose_sham(b,u,p,m,dose,basis,112)
        self.assertEqual(x[-1],y[-1]);self.assertTrue(np.array_equal(x[1],y[1]))
        self.assertAlmostEqual(float(x[0]@b/np.linalg.norm(b)),float(p@b/np.linalg.norm(b)/np.linalg.norm(p)),places=12)
        g=pair_geometry(b,p,m,x[1],x[2],dose)
        self.assertEqual(g['sign_asymmetry_component'],0)
        self.assertEqual(g['sign_asymmetry_sham'],0)
        self.assertGreaterEqual(metrics(b,p,dose*u,basis)['directional_cosine'],.9)

    def test_fail_closed_and_fp32_zero(self):
        with self.assertRaises(ValueError):symmetric_pair(np.zeros(8),np.ones(8))
        cm=[{'directional_cosine':1.,'relative_dose_error':0.}]*2
        pair={'dose_mismatch':.02,'radial_mismatch':0.,'sign_asymmetry_component':0.,'sign_asymmetry_sham':0.}
        self.assertFalse(admitted(cm,cm,pair))
        s={'queries':[[1.,0.,0.],[0.,1.,0.]],'rms_scale':[1.,1.,1.],'eps':1e-6}
        z=reader_effect(s,[1.,2.,3.],[2.,3.,4.],[.01,0.,0.])
        self.assertTrue(z['zero_parity_exact']);self.assertEqual(len(z['gap_change']),2)


if __name__=='__main__':unittest.main()
