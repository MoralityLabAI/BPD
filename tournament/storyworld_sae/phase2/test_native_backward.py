import unittest,os
from pathlib import Path
import torch
from torch import nn
from .native_backward import ExpertReplay,qualify,effective_delta_norm,factor_hash,direction_trials,CappedReferenceTape,capture_gradient,compare
# CI uses the actual pinned SLT04 utility, on a small recurrent instrument.
from .native_stage0 import bind_sources
_,util,_=bind_sources(Path(os.environ["LENS_CAT_LT_ROOT"]))
bind_dense,Prefix=util.bind_dense,util.Prefix

class Expert(nn.Module):
    def __init__(self):
        super().__init__();self.register_buffer("weight",torch.randn(6,6)*.2)
    def forward(self,h):
        return torch.sin(h@self.weight)+.2*h
class Core(nn.Module):
    def __init__(self):
        super().__init__();self.emb=nn.Embedding(11,6);self.shared=nn.Linear(6,6)
        self.expert=Expert();self.head=nn.Linear(6,11)
    def forward(self,row):
        h=self.emb(torch.tensor(row.token_ids)).sum(0,keepdim=True)
        for _ in range(3):h=self.expert(self.shared(h))+h*.5
        return self.head(h)[0]
class NativeBackwardContract(unittest.TestCase):
    def test_replay_and_finite_update(self):
        torch.set_num_threads(1);torch.manual_seed(41)
        m=Core();a=bind_dense(m,m,"shared",rank=2,seed=1);before=factor_hash(a)
        r=qualify(m,a,[m.expert],Prefix("smoke",(1,2),4),
            gradient_rtol=1e-5,logit_atol=1e-6,radii=(.005,.02,.08),minimum_signal=1e-7,relative_error_limit=.05)
        self.assertTrue(r["qualified"])
        self.assertEqual(r["full_tape"]["expert_calls"],3)
        self.assertGreater(r["expert_replay"]["recomputed_expert_calls"],0)
        self.assertLess(r["gradient_comparison"]["relative_l2"],1e-5)
        self.assertEqual(before,factor_hash(a))
        self.assertNotIn("forward",m.expert.__dict__)
        self.assertTrue(all(p.grad is None for p in m.parameters()))
    def test_capped_reference_tape(self):
        torch.set_num_threads(1);torch.manual_seed(78)
        m=Core();a=bind_dense(m,m,"shared",rank=2,seed=3);row=Prefix("smoke",(1,2),4)
        plain=capture_gradient(m,a,[m.expert],row,replay=False,expected_visits=3)
        tape=CappedReferenceTape(100000,include_cpu=True)
        saved=capture_gradient(m,a,[m.expert],row,replay=False,expected_visits=3,reference_tape=tape)
        self.assertLess(compare(plain["gradients"],saved["gradients"])["relative_l2"],1e-6)
        self.assertLess(compare(plain["visit_gradients"],saved["visit_gradients"])["relative_l2"],1e-6)
        self.assertGreater(tape.receipt()["unpack_calls"],0)
        before=factor_hash(a)
        with self.assertRaisesRegex(RuntimeError,"tape cap"):
            capture_gradient(m,a,[m.expert],row,replay=False,expected_visits=3,
                reference_tape=CappedReferenceTape(1,include_cpu=True))
        self.assertEqual(before,factor_hash(a))
        self.assertNotIn("forward",m.expert.__dict__)
    def test_low_rank_weight_accounting(self):
        torch.manual_seed(14)
        a,b,c,d=torch.randn(5,2),torch.randn(2,7),torch.randn(5,2),torch.randn(2,7)
        want=float((c.double()@d.double()-a.double()@b.double()).norm())
        self.assertAlmostEqual(effective_delta_norm(a,b,c,d),want,places=11)
        self.assertEqual(effective_delta_norm(a,b,a,b),0.)
    def test_rollback_after_failure(self):
        m=Core();a=bind_dense(m,m,"shared",rank=2,seed=1);before=factor_hash(a)
        def bad(_):raise RuntimeError("failed native forward")
        with self.assertRaisesRegex(RuntimeError,"failed native"):
            direction_trials(bad,a,Prefix("x",(1,),2),tuple(torch.ones_like(p) for p in a.leaves()),radii=(.01,))
        self.assertEqual(before,factor_hash(a))
    def test_bad_invocation_roster(self):
        m=Core();a=bind_dense(m,m,"shared",rank=2,seed=1)
        with self.assertRaisesRegex(ValueError,"invocation count"):
            qualify(m,a,[m.expert],Prefix("smoke",(1,2),4),expected_visits=2)
if __name__=="__main__":unittest.main()
