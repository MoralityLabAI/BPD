"""Verify gradients traverse the frozen native TRM into the return bridge."""
from pathlib import Path
import sys,unittest
import torch
import torch.nn.functional as F

root=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(root/'work/fdn07-checkout'));sys.path.insert(0,str(root/'work'))
import research.bpd_foundations.fdn07.consistency as gym
from trained_dory_bridge_model import ReturnBridge

class Integration(unittest.TestCase):
    def test_trainable_bridge_through_frozen_native_model(self):
        ck=torch.load('D:/Codex/fdn07-live-dory-20261208/native-model.pt',map_location='cpu',weights_only=False)
        m=gym.PureSudokuTRM(hidden_size=32,num_heads=4,l_layers=1,h_cycles=1,l_cycles=1,puzzle_emb_len=1,seq_len=1).cpu().float()
        m.load_state_dict(ck['state_dict']);m.eval();m.requires_grad_(False);tokens=torch.tensor(ck['tokens'])
        with torch.no_grad():h,l,_=gym.roll(m,[(0,(0,0))],tokens)[-1];encoded=m.encode_inputs(tokens[2].reshape(1,1))
        torch.manual_seed(71403);bridge=ReturnBridge();feature=torch.randn(1,32);norm=encoded[:,-1].norm(dim=-1,keepdim=True)
        delta=bridge(feature,norm,.1);modified=torch.cat((encoded[:,:-1],encoded[:,-1:]+delta[:,None,:]),dim=1)
        hh,ll=m.act_step(h,l,modified);loss=F.cross_entropy(gym.head(m,hh)[:,-1],tokens[0].reshape(1));loss.backward()
        self.assertTrue(torch.isfinite(bridge.linear.weight.grad).all());self.assertGreater(float(bridge.linear.weight.grad.norm()),0.)
        self.assertTrue(all(p.grad is None for p in m.parameters()))
        self.assertAlmostEqual(float(delta.detach().norm()),float(norm*.1),places=5)

if __name__=='__main__':unittest.main()
