import unittest
import numpy as np
import torch
from gym import boards, datasets, match, normalize, Model, patch, KEY

class GymTest(unittest.TestCase):
    def test_boards(self):
        b=boards(); self.assertEqual(b.shape,(288,16)); self.assertEqual(len(set(map(tuple,b))),288)
    def test_unique_and_disjoint(self):
        b=boards(); d=datasets('engineering-unit-test',True); seen=set()
        for x,y in d.values():
            ys=set(map(tuple,y)); self.assertFalse(seen & ys); seen |= ys
            for a,t in zip(x,y):
                known=a!=4; self.assertEqual(int((b[:,known]==a[known]).all(1).sum()),1); self.assertTrue(np.array_equal(a[known],t[known]))
    def test_invalid_direction(self):
        for x in (torch.zeros(4),torch.full((4,),float('nan'))):
            with self.assertRaises(ValueError): normalize(x)
    def test_local_patch(self):
        torch.manual_seed(42); torch.set_num_threads(1); m=Model(12); w=dict(m.named_parameters())[KEY]; x=torch.randint(5,(2,16)); base={k:v.detach().clone() for k,v in m.state_dict().items()}
        a,h=m(x,trace=True); b,j=patch(m,w,x,torch.zeros_like(w),trace=True); self.assertTrue(torch.equal(a,b)); self.assertTrue(all(torch.equal(v,u) for v,u in zip(h,j)))
        d,actual=match(lambda z:z,torch.ones(w.numel()),w,.01*w.norm()); self.assertLess(abs(actual-.01),1e-5); patch(m,w,x,d); self.assertTrue(all(torch.equal(v,base[k]) for k,v in m.state_dict().items()))

if __name__=='__main__': unittest.main()
