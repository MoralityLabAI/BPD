import unittest
import torch
from research.bpd_foundations.rlt_gpu01.gym import steer, rollout, transition, labels, REV2, RESET2, teacher, losses
from research.bpd_foundations.rlt01.lens import WORDS, future

class Tests(unittest.TestCase):
    def test_chord_and_gradient(self):
        torch.manual_seed(1); x=torch.randn(8,2,32); d=torch.randn_like(x).requires_grad_(); r=x.norm(dim=-1,keepdim=True)
        y=steer(x,d,r/2); torch.testing.assert_close(y.norm(dim=-1,keepdim=True),r); torch.testing.assert_close((x-y).norm(dim=-1,keepdim=True),r/2); y.sum().backward(); self.assertTrue(torch.isfinite(d.grad).all())
    def test_algebra(self):
        s=torch.tensor([0,1]); t=torch.arange(6); a,b=labels(s,t),labels(1-s,t); self.assertEqual(len(REV2),4); self.assertEqual(len(RESET2),12); self.assertTrue((a[:,REV2]!=b[:,REV2]).all()); self.assertTrue(torch.equal(a[:,RESET2],b[:,RESET2]))
    def test_batched_order(self):
        m,t,_,rows,lens,_,_=teacher(1261599,2); h,l,s=(x[:5] for x in rows)
        with torch.no_grad():
            torch.testing.assert_close(rollout(m,h,l,t,1-s,None),future(m,h,l,t),rtol=2e-4,atol=2e-4)
            p,cert,_=rollout(m,h,l,t,1-s,lambda x,y,j:lens(x,y)[-1],True,True)
            values=[]; r=l.norm(dim=-1,keepdim=True)/2; ll=steer(l,lens(l,1-s)[-1],r)
            for w in WORDS:
                a,b=m.act_step(h,ll,m.encode_inputs(t[w[0]+2].expand(len(h),1)))
                if len(w)==2:
                    b=steer(b,lens(b,transition(1-s,w[0]))[-1],r)
                    a,b=m.act_step(a,b,m.encode_inputs(t[w[1]+2].expand(len(h),1)))
                values.append(m.lm_head(a)[:,-1])
            torch.testing.assert_close(p,torch.stack(values,1),rtol=2e-4,atol=2e-4); self.assertLessEqual(cert['geometry'],1e-4); self.assertTrue(cert['h_equal']); self.assertTrue(torch.isfinite(losses(p,labels(1-s,t))).all())
if __name__=='__main__':
    torch.set_num_threads(1); unittest.main()
