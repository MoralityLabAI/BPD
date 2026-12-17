import unittest
import torch
from research.bpd_foundations.rlt02.experiment import batch_future, step, joint_ce
from research.bpd_foundations.rlt01.lens import future, REV, RESET
from research.bpd_foundations.fdn03.causal import PureSudokuTRM

class Tests(unittest.TestCase):
    def test_batched_order(self):
        torch.manual_seed(1); m=PureSudokuTRM(hidden_size=32,num_heads=4,l_layers=1,h_cycles=1,l_cycles=1,puzzle_emb_len=1,seq_len=1)
        h,l=m.init_states(5); t=torch.arange(1,7)
        with torch.no_grad():
            torch.testing.assert_close(batch_future(m,h,l,t),future(m,h,l,t),rtol=1e-5,atol=1e-5)
    def test_update_rms(self):
        p=torch.nn.Parameter(torch.randn(4,8)); opt=torch.optim.Muon([p],lr=.004,adjust_lr_fn='match_rms_adamw')
        p.square().sum().backward(); _,actual,_=step(opt,[p],[.006]); self.assertAlmostEqual(actual[0],.006,places=7)
    def test_joint(self):
        p=torch.zeros(2,20,11); y=torch.zeros(2,20,dtype=torch.long)
        self.assertAlmostEqual(float(joint_ce(p,y,True)),float(torch.log(torch.tensor(11.))),places=6)
        p[:,REV[0],0]=-10
        self.assertGreater(float(joint_ce(p,y,True)),float(joint_ce(p,y,False)))
if __name__=='__main__': unittest.main()
