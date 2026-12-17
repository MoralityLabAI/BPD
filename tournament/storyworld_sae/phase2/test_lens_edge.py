import unittest
import torch
import torch.nn.functional as F
from .lens_adjoint import replay_adjoint,permutation_consistency
class EdgeAdjoint(unittest.TestCase):
    def test_exact_two_endpoint_and_parameter_pullback(self):
        torch.set_num_threads(1);torch.manual_seed(402);dt=torch.float64
        w=torch.nn.Parameter(torch.randn(4,4,dtype=dt)*.2)
        lens=torch.nn.Parameter(torch.randn(4,3,dtype=dt)*.2)
        h0=torch.randn(2,4,dtype=dt)*.3
        target=torch.tensor([0,2]);perm=torch.tensor([[1,2,0],[2,0,1]])
        def step(h,t):return torch.tanh(h@w+.02*t)
        def local(h,t):return F.cross_entropy(h@lens,target)*.3
        def edge(h,n,t):
            return .2*permutation_consistency(h@lens,n@lens,perm)+.01*w.square().sum()
        for T in (1,4,9):
            for frozen in (False,True):
                lens.requires_grad_(not frozen);params=(w,) if frozen else (w,lens)
                h=h0.clone().requires_grad_(True);z=h;loss=local(z,0)
                for t in range(T):
                    nxt=step(z,t);loss=loss+edge(z,nxt,t)+local(nxt,t+1);z=nxt
                gs=torch.autograd.grad(loss,(h,*params))
                for k in sorted({1,min(3,T),T}):
                    r=replay_adjoint(step,local,h0,params,depth=T,interval=k,edge_loss=edge)
                    self.assertAlmostEqual(r.loss,float(loss.detach()),places=11)
                    self.assertEqual(r.receipt["edge_loss_count"],T)
                    for a,b in zip((r.initial_grad,*r.parameter_grads),gs):torch.testing.assert_close(a,b,atol=2e-11,rtol=2e-10)
    def test_impure_edge_fails(self):
        w=torch.nn.Parameter(torch.eye(2,dtype=torch.float64));h=torch.ones(1,2,dtype=torch.float64);calls=[0]
        def edge(a,b,t):
            calls[0]+=1;return (a-b).square().sum()+calls[0]*.01
        with self.assertRaisesRegex(ValueError,"edge loss"):
            replay_adjoint(lambda a,t:a@w,lambda a,t:a.sum()*0,h,[w],depth=3,interval=2,edge_loss=edge)
if __name__=="__main__":unittest.main()
