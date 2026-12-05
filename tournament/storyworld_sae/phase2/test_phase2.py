import unittest,numpy as np
from .compare import evaluate
from .readout import blend,basis,random_basis,projected_candidate,transport_basis
class Phase2(unittest.TestCase):
    def test_paired_increment_zero(self):
        rows=[]
        for i in range(72):
            rows.append({"id":str(i),"family":"fixture","capture_sha256":"a"*64,
                "passes":{"coda":i<28,"coda_logit":i<30,"bpd_coda_logit":i<30}})
        r=evaluate(rows,[str(i) for i in range(72)],scope="exposed_development",source_capture_sha256="a"*64)
        self.assertEqual(r["scores"],{"coda":28,"coda_logit":30,"bpd_coda_logit":30})
        self.assertEqual(r["contrasts"]["coda_logit_vs_coda"]["unadjusted_exact_case_p"],.5)
        self.assertEqual(r["contrasts"]["bpd_coda_logit_vs_coda_logit"]["delta_pp"],0)
        rows[0]["capture_sha256"]="b"*64
        with self.assertRaisesRegex(ValueError,"mixed"):evaluate(rows,[str(i) for i in range(72)],scope="exposed_development",source_capture_sha256="a"*64)
    def test_null_and_roster(self):
        row={"id":"x","family":"fixture","capture_sha256":"a"*64,"passes":{"coda":True,"coda_logit":None,"bpd_coda_logit":False}}
        r=evaluate([row],["x"],scope="fresh_development",source_capture_sha256="a"*64)
        self.assertEqual(r["failures"]["coda_logit"],1)
        with self.assertRaises(ValueError):evaluate([row],["x","y"],scope="fresh_development",source_capture_sha256="a"*64)
    def test_same_site_dose(self):
        h=np.array([2.,1.,3.]);q=random_basis(3,2,3)
        head=lambda x:np.r_[x,-x]
        y,r=projected_candidate(h,q,logit=head,coda=head,beta=1.,dose=.1)
        self.assertLessEqual(r["delivered_numpy_l2"],.10000000001)
        np.testing.assert_allclose(r["plain_blend"],blend(head(h),head(h)))
        z,_=projected_candidate(h,q,logit=head,coda=head,beta=0.,dose=.1)
        np.testing.assert_allclose(z,r["plain_blend"])
        with self.assertRaises(ValueError):projected_candidate(h,np.eye(2),logit=head,coda=head,dose=.1)
        with self.assertRaises(ValueError):basis(np.ones((3,2)),2)
        q=transport_basis(np.ones((2,3)),np.eye(3),2)
        np.testing.assert_allclose(q.T@q,np.eye(2))
if __name__=="__main__":unittest.main()
