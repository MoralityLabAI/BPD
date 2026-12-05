import unittest
import numpy as np
from .reduced import Reduced,structural,bounded
from .tasks import NEW,generate,orbit
class Tests(unittest.TestCase):
    def test_orbits(self):
        self.assertEqual(orbit([1,2,2],0),([0,1,2],[2]))
        self.assertEqual(orbit([1,0,2],0),([0,1],[0,1]))
    def test_group_splits(self):
        for task in NEW:
            a,b,c=[generate(task,10+i,32,s) for i,s in enumerate(("train","discovery","eval"))]
            self.assertFalse(set(a.group_ids)&set(c.group_ids));self.assertFalse(set(b.group_ids)&set(c.group_ids))
            for batch in (a,b,c):
                for i,detail in enumerate(batch.metadata["case_details"]):
                    target=int(batch.gold[i,0])
                    if task=="blc_permutation": self.assertEqual(target,detail["path"][-1])
                    elif task=="ctc_absorb": self.assertEqual(target,detail["cycle"][0])
                    else: self.assertEqual(target,len(detail["cycle"])-1)
    def test_linear(self):
        rng=np.random.default_rng(5)
        d=np.stack([rng.normal(size=(48,2))*np.array([1.,.1])]+[np.zeros((48,2))]*4,axis=1)
        for t in range(1,5): d[:,t]=d[:,t-1]*np.array([.7,.95])
        r=d@np.array([[0.,.1],[2.,0.]])
        for mode in ("joint","pca","adjoint","random","full"):
            m=Reduced(d,r,rank=2,mode=mode)
            self.assertLess(np.mean((m.predict(d[:,0],4)-r[:,4])**2),1e-4)
        self.assertGreater(structural()["512_step_relative_adjoint_error"],.94)
        self.assertGreater(structural()["restart_wrong_mass"],.999)
        self.assertEqual(bounded([2.,-2.]).tolist(),[1.,-1.])
if __name__=="__main__":unittest.main()
