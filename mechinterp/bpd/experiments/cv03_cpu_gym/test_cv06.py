import unittest, time, json
from pathlib import Path
import cv06 as c
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class AttentionFixture(nn.Module):
    """Random attention recurrence for offline interface checks only."""
    def __init__(self):
        super().__init__(); torch.manual_seed(7)
        self.hidden_size=16; self.puzzle_emb_len=2; self.h_cycles=2; self.l_cycles=2
        self.emb=nn.Embedding(11,16); self.qkv=nn.Linear(16,48); self.out=nn.Linear(16,16); self.ff=nn.Linear(16,16); self.head=nn.Linear(16,9)
    def encode_inputs(self,tokens):
        e=self.emb(tokens); return torch.cat((torch.zeros(1,2,16),e),1)
    def init_states(self,n): return torch.zeros(n,83,16),torch.zeros(n,83,16)
    def run_l_level(self,state,injection):
        h=state+injection; q,k,v=self.qkv(h).chunk(3,-1); h=F.rms_norm(h+self.out(F.scaled_dot_product_attention(q,k,v)),(16,)); return F.rms_norm(h+self.ff(h).tanh(),(16,))
    def act_step(self,h,l,x):
        for _ in range(self.h_cycles):
            for _ in range(self.l_cycles): l=self.run_l_level(l,h+x)
            h=self.run_l_level(h,l)
        return h,l
    def digit_logits(self,h): return self.head(h[:,2:])


def fixture_rows():
    *_,dev,fresh=c.schedule(); base=''.join(str((3*r+r//3+j)%9+1) for r in range(9) for j in range(9)); out={}
    for i,r in enumerate(dev+fresh):
        a=''.join(str((int(x)-1+i)%9+1) for x in base); q=list(a); cell=(i*7)%81; q[cell]='.'; q[(cell+7)%81]='.'; cor=q.copy(); cor[(cell+14)%81]='.'
        out[r]={'question':''.join(q),'corrupt':''.join(cor),'answer':a,'cell':cell}
    return out


class CV06Tests(unittest.TestCase):
    def setUp(self): self.model=AttentionFixture().eval(); self.rows=fixture_rows()
    def test_cache_parity_and_nonmutation(self):
        row=self.rows['d00']; cache=c.prefix(self.model,row['corrupt']); hashes=[c.tensor_sha(x) for x in cache]; z,_=c.resume(self.model,cache,row['cell']); self.assertTrue(torch.equal(z,c.native_logits(self.model,row['corrupt'])))
        _,r=c.resume(self.model,cache,row['cell'],np.arange(1,17)); self.assertLess(r['relative_vector_error'],1e-5); self.assertEqual(r['off_site_max'],0); self.assertEqual(hashes,[c.tensor_sha(x) for x in cache])
    def test_fit_pair(self):
        rs=[c.capture(self.model,r) for r in list(self.rows.values())[:4]]; a=c.fit_pair(rs,6); b=c.fit_pair(rs,6); self.assertTrue(all(i!=j for i,j in enumerate(a[2]))); self.assertEqual(a[2],b[2]); np.testing.assert_array_equal(a[0],b[0]); np.testing.assert_allclose(np.linalg.norm(a[0],axis=1),1)
    def test_manifest(self):
        base,tr,plans,dev,fresh=c.schedule(); self.assertEqual(len(base),40); self.assertEqual({k:len(v[0])-len(base) for k,v in plans.items()},{'ADD_FRESH_ROOTS':40,'ADD_FIT_SEEDS':20,'RESAMPLE_SPLITS':16}); self.assertFalse(set(dev)&set(fresh))
    def test_full_fixture(self):
        t=time.process_time(); r=c.run(self.model,self.rows,'random_attention_fixture',None,True); r['cpu_seconds_total']=time.process_time()-t; self.assertEqual(r['zero_edit_max_logit_difference'],0); self.assertEqual(len(r['scores']),116); self.assertEqual(len(r['fit_factors']),19); self.assertEqual(len(r['prefix_hashes']),16); self.assertTrue(all(x['repair']['delivery']['relative_vector_error']<1e-5 for x in r['scores'])); self.assertTrue(all(x['sham']['delivery']['relative_vector_error']<1e-5 for x in r['scores'])); Path('fixture_receipt.json').write_text(json.dumps(r,indent=2,sort_keys=True)+'\n')
    def test_upstream_mini(self):
        try: from mechinterp.bpd.adapters.trm import build_mini_trm
        except ModuleNotFoundError: self.skipTest('upstream repository source absent in local offline fixture')
        model=build_mini_trm(hidden_size=32,num_heads=4,l_layers=2,h_cycles=2,l_cycles=2,puzzle_emb_len=2,seq_len=81); row=self.rows['d00']; cache=c.capture(model,row); logits,rec=c.resume(model,cache['cache'],row['cell']); self.assertTrue(torch.equal(logits,c.native_logits(model,row['corrupt']))); _,d=c.resume(model,cache['cache'],row['cell'],np.arange(1,33)); self.assertLess(d['relative_vector_error'],1e-5)

if __name__=='__main__': unittest.main()
