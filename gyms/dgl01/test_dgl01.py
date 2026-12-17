import copy, unittest
import numpy as np
from dgl01 import *

class TestDGL(unittest.TestCase):
    def test_small_exact(self):
        A=np.array([[0]]); B=jordan(0,2); U=np.eye(2,dtype=np.int64)
        c=cert(A,B,U,1); self.assertEqual(c['survived'],1); self.assertTrue(independent_verify(c))
    def test_witness_mutation(self):
        a,b=make_pair('same_rank',0,'train')
        a=copy.deepcopy(a); a['certificate']['dual'][0]=[0]*a['h0']
        with self.assertRaises(AssertionError): independent_verify(a)
        b=copy.deepcopy(b); b['certificate']['boundary_preimages'][0][0]=(b['certificate']['boundary_preimages'][0][0]+1)%P
        # Changing an arbitrary coordinate might fall in ker D. Force an error by zeroing a nonzero witness column.
        for row in b['certificate']['boundary_preimages']: row[0]=0
        with self.assertRaises(AssertionError): independent_verify(b)
    def test_common_basis_invariance(self):
        rng=np.random.default_rng(992)
        for family in ('shift','same_spectrum','same_rank'):
            for i in range(16):
                for row in make_pair(family,i,'train'):
                    A,B,U=(np.array(row[k],dtype=np.int64) for k in ('A','B','U'))
                    S,T=scramble(rng,A.shape[0]),scramble(rng,B.shape[0])
                    result=cert(conj(S,A),conj(T,B),np.kron(S,T)@U%P,row['h0'])
                    self.assertEqual(result['survived'],row['survived'])
    def test_equal_invariants(self):
        for i in range(16):
            a,b=make_pair('same_rank',i,'confirm')
            for key in ('A','U','jordan_A','jordan_B','rank_D','h0','hminus1'):
                self.assertEqual(a[key],b[key])
            self.assertEqual(a['survived'],a['k']); self.assertEqual(b['survived'],0)
    def test_quotient_empty(self):
        a,b=make_pair('shift',0,'train');self.assertEqual(b['h0'],0);self.assertTrue(independent_verify(b))
    def test_split_jordan_formula(self):
        A=blocks(jordan(1,2),jordan(2,3)); B=blocks(jordan(1,3),jordan(2,1),jordan(3,1))
        self.assertEqual(A.shape[0]*B.shape[0]-rank(diff(A,B)),3)

if __name__=='__main__':unittest.main()
