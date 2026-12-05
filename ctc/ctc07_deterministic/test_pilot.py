import unittest
import numpy as np
from experiment import world, oracle, basis, adjoint, iterate, TOL
from followup import joint, world as world_b

class TestPilot(unittest.TestCase):
    def test_bound(self):
        for kind in ('linear','nuisance','task'):
            A,b,w,u,g,L,J=world(.01,kind,2)
            Q,Z,calls=basis(J,w)
            q,r,_=adjoint(b,w,u,g,Q,Z,calls)
            self.assertLessEqual(abs(q-w@oracle(A,b,u,g,L)),r+1e-9)
    def test_contraction(self):
        A,b,w,u,g,L,J=world(.001,'task',3)
        self.assertLess(np.linalg.norm(b)+L,1)
        self.assertLessEqual(np.linalg.norm(J,2),L+1e-12)
    def test_anderson(self):
        A,b,w,u,g,L,J=world(.001,'task',3)
        q,r,calls=iterate(A,b,w,u,g,L,256,True)
        self.assertLessEqual(r,TOL)
        self.assertLessEqual(abs(q-w@oracle(A,b,u,g,L)),r+1e-9)
    def test_joint(self):
        for kind in ('aligned','nuisance','mixed'):
            for seed in (2,3):
                A,b,w,u,g,L,J=world_b(.001,kind,seed)
                q,r,calls,steps=joint(b,w,u,g,L,J)
                self.assertLessEqual(abs(q-w@oracle(A,b,u,g,L)),r+1e-9)
                self.assertLessEqual(calls,17)
    def test_random_control(self):
        A,b,w,u,g,L,J=world(.01,'linear',2)
        Q,Z,calls=basis(J,w,random_seed=2)
        self.assertEqual(calls,8)
        self.assertLess(np.linalg.norm(Q.T@Q-np.eye(8)),1e-12)
