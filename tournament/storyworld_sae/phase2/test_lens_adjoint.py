import json,unittest
import torch
from .lens_adjoint import replay_adjoint,semantic_pullback_loss,permutation_consistency,gradient_agreement

torch.set_num_threads(1)
class AdjointContracts(unittest.TestCase):
    def test_local_lens_losses_and_tied_parameter_replay(self):
        torch.manual_seed(19);dt=torch.float64
        W=torch.nn.Parameter(torch.randn(5,5,dtype=dt)*.12)
        b=torch.nn.Parameter(torch.randn(5,dtype=dt)*.1)
        # A trainable lens, a fixed native output head. Visit-addressed
        # deterministic masks represent the replayed random choices.
        P=torch.nn.Parameter(torch.randn(5,3,dtype=dt)*.1)
        H=torch.randn(5,3,dtype=dt);x=torch.randn(2,5,dtype=dt)*.1
        init=torch.randn(2,5,dtype=dt)*.2
        maximum=0.;tests=0;records=[]
        for T in (1,3,8,16,32):
            for freeze_lens in (False,True):
                P.requires_grad_(not freeze_lens)
                params=(W,b) if freeze_lens else (W,b,P)
                masks=[(torch.rand(2,5,generator=torch.Generator().manual_seed(91+t),dtype=dt)>.15).to(dt) for t in range(T)]
                y=[torch.tensor([t%3,(t+1)%3]) for t in range(T+1)]
                def step(h,t):return torch.tanh((h*masks[t])@W+x+b)
                def loss(h,t):
                    native=torch.nn.functional.cross_entropy(h@H,y[t]) if t==T else h.sum()*0
                    return native+.3*torch.nn.functional.cross_entropy(h@P,y[t])
                h=init.clone().requires_grad_(True);z=h;obj=loss(z,0)
                for t in range(T):
                    z=step(z,t);obj=obj+loss(z,t+1)
                ref=torch.autograd.grad(obj,(h,*params))
                for k in sorted({1,min(T,3),min(T,5),T}):
                    r=replay_adjoint(step,loss,init,params,depth=T,interval=k)
                    self.assertAlmostEqual(r.loss,float(obj.detach()),places=11)
                    torch.testing.assert_close(r.output,z.detach(),atol=1e-11,rtol=1e-10)
                    for got,want in zip((r.initial_grad,*r.parameter_grads),ref):
                        torch.testing.assert_close(got,want,atol=1e-11,rtol=1e-10)
                        maximum=max(maximum,float((got-want).abs().max()))
                    tests+=1;records.append({"depth":T,"stride":k,"frozen_lens":freeze_lens,"receipt":r.receipt})
        self.assertTrue(all(p.grad is None for p in (W,b,P)))
        print("LENS_CAT_ADJOINT "+json.dumps({"cases":tests,"max_absolute_gradient_error":maximum,"runs":records},sort_keys=True))
    def test_reversible_semantics_and_nonneural_inverse(self):
        a=torch.tensor([[1.,2.,-.5],[.5,-1.,3.]],dtype=torch.float64,requires_grad=True)
        p=torch.tensor([[2,0,1],[1,2,0]])
        inv=p.argsort(-1);b=a.detach().gather(1,inv).requires_grad_(True)
        self.assertAlmostEqual(float(permutation_consistency(a,b,p)),0.,places=13)
        c=b.detach().clone();c[0,0]+=1
        self.assertGreater(float(permutation_consistency(a,c,p)),0.)
        with self.assertRaisesRegex(ValueError,"bijection"):permutation_consistency(a,b,torch.tensor([[0,0,1],[0,1,2]]))
        mask=torch.tensor([[True,False,True],[False,True,False]])
        loss=semantic_pullback_loss(a,mask)
        expected=-(a.softmax(-1)*mask).sum(-1).log().mean()
        torch.testing.assert_close(loss,expected)
        g=torch.autograd.grad(loss,a)[0];self.assertTrue(torch.isfinite(g).all())
        with self.assertRaisesRegex(ValueError,"support"):semantic_pullback_loss(a,torch.zeros_like(mask))
    def test_gradient_agreement(self):
        a=[torch.tensor([1.,2.])];b=[torch.tensor([2.,4.])]
        self.assertAlmostEqual(gradient_agreement(a,b)["cosine"],1.)
        self.assertAlmostEqual(gradient_agreement(a,[-b[0]])["cosine"],-1.)
        self.assertIsNone(gradient_agreement(a,[torch.zeros(2)])["cosine"])
    def test_fail_closed_and_shared_leaf(self):
        W=torch.nn.Parameter(torch.eye(2,dtype=torch.float64));h=torch.ones(1,2,dtype=torch.float64)
        def step(z,t):return z@W
        def loss(z,t):return z.square().mean()
        with self.assertRaisesRegex(ValueError,"unique"):replay_adjoint(step,loss,h,[W,W],depth=2)
        calls=[0]
        def mut(z,t):
            calls[0]+=1
            return z@W+calls[0]*.01
        with self.assertRaisesRegex(ValueError,"parity"):replay_adjoint(mut,loss,h,[W],depth=3,interval=2)
if __name__=="__main__":unittest.main()
