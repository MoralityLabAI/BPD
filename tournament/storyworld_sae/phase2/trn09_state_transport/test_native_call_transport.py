"""CPU hook contract on a scheduler-shaped synthetic torch module."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
import torch
from torch import nn
from native_call_transport import SITES, FIELDS, compare_logits, digest, run


class Reader(nn.Module):
    def forward(self, bank, partial, index):
        z = partial.float() + bank.float().sum(-2)/8
        return torch.stack([z*(i+1)/16 for i in range(4)], -2)


class Layer(nn.Module):
    def __init__(self, i):
        super().__init__()
        self.i = i
        self.is_block_boundary = i % 6 == 0
        self.seen = []

    def forward(self, h, bank, messages=None, **kwargs):
        self.seen.append((h.detach().clone(), bank.detach().clone(), None if messages is None else messages.detach().clone()))
        z = h.float() + bank.float().sum(-2)/32 + h.float().cumsum(1)/32
        if messages is not None:
            z = z + messages.sum(-2)/8
        return (z + z.roll(1, -1)/16).to(h.dtype)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.config = SimpleNamespace(loop_layer_index_start=6, loop_layer_index_end=18,
            loop_num_passes=3, hidden_size=8, unpadded_vocab_size=13)
        self.model.layers = nn.ModuleList(Layer(i) for i in range(24))
        self.model.message_input = Reader()
        self.register_buffer('head', torch.arange(104, dtype=torch.float32).reshape(8,13).sin())
        self.fault = None

    def forward(self, input_ids, attention_mask, use_cache, logits_to_keep):
        h = ((input_ids[...,None]*torch.arange(1,9) % 17)/16).to(torch.bfloat16)
        b = h.new_empty((1,h.shape[1],0,h.shape[-1]))
        positions = torch.arange(h.shape[1])[None]
        for layer in self.model.layers: layer.seen.clear()
        def step(i, message=None, offset=0):
            nonlocal h,b
            layer = self.model.layers[i]
            args = (h,b) if message is None else (h,b,message)
            kw = dict(position_ids=positions, cache=None, cache_offset=offset)
            if self.fault == 'position' and i == 17: kw['position_ids'] = positions+1
            if self.fault == 'offset' and i == 17: kw['cache_offset'] = 999
            if self.fault == 'alias' and i == 17: args = (h,h.unsqueeze(-2),*args[2:])
            if self.fault == 'nonfinite' and i == 17: args = (h*float('nan'),*args[1:])
            z = layer(*args, **kw)
            if layer.is_block_boundary: b = torch.cat([b,h.unsqueeze(-2)], -2)
            h = z
        for i in range(6): step(i)
        pre_h,pre_b = h,b
        for i in range(6,18): step(i)
        for p in (1,2):
            pb,ph = b[...,pre_b.shape[-2]+1:,:],h
            h,b = pre_h,pre_b
            for i in range(6,18):
                if self.fault == 'skip' and p == 1 and i == 8: continue
                m = self.model.message_input(pb,ph,i-6)
                step(i,m,18 if p==1 else 30)
        for i in range(18,24): step(i)
        final = (h.float() + b.float().sum(-2)/32)[:,-1:] @ self.head
        return SimpleNamespace(logits=10*torch.tanh(final/10))


class Contract(unittest.TestCase):
    def setUp(self):
        self.m = Model().eval()
        self.a = torch.tensor([[1,2,3,4]])
        self.b = torch.tensor([[5,6,3,4]])

    def capture(self, ids, site=29):
        return run(self.m,ids,'root',site,2)

    def test_clean_parity_all_sites(self):
        with torch.inference_mode():
            baseline = self.m(input_ids=self.a, attention_mask=torch.ones_like(self.a), use_cache=False, logits_to_keep=1).logits
        for site in SITES:
            c,z,_ = self.capture(self.a,site)
            self.assertEqual(compare_logits(z,baseline),0)
            self.assertEqual(set(c.vectors),set(FIELDS if site in (29,41) else FIELDS[:2]))
            self.assertEqual(c.message_source is not None, site in (29,41))

    def test_all_supports_both_directions(self):
        from itertools import combinations
        count=0
        for site in SITES:
            for host,donor in ((self.a,self.b),(self.b,self.a)):
                h,z,_=self.capture(host,site); d,_,_=self.capture(donor,site)
                keys=tuple(h.vectors)
                for k in range(1,len(keys)+1):
                    for support in combinations(keys,k):
                        _,self_z,self_receipt=run(self.m,host,'root',site,2,source=h,support=support,expected=h)
                        self.assertEqual(compare_logits(self_z,z),0)
                        self.assertTrue(all(row['l2']==0 for row in self_receipt))
                        edited,_,receipt=run(self.m,host,'root',site,2,source=d,support=support,expected=h)
                        self.assertEqual({row['field'] for row in receipt},set(support))
                        for row in receipt:
                            name=row['field']; dose=(d.vectors[name].double()-h.vectors[name].double()).norm().item()
                            self.assertEqual(row['l2'],dose)
                            self.assertGreater(dose,0)
                        self.assertTrue(edited.edited)
                        count+=1
        self.assertEqual(count,52)

    def test_no_persistent_bank_edit(self):
        # The caller owns its bank; a prehook edit at visit 44 (physical 20)
        # is not installed as the input bank at physical 21.
        h,_,_=self.capture(self.a,44); d,_,_=self.capture(self.b,44)
        # Obtain the recipient's next-bank digest rather than the donor's.
        self.capture(self.a,44); clean_next=digest(self.m.model.layers[21].seen[-1][1])
        run(self.m,self.a,'root',44,2,source=d,support=('snapshots',),expected=h)
        self.assertEqual(digest(self.m.model.layers[21].seen[-1][1]),clean_next)
        actual=self.m.model.layers[20].seen[-1][1][0,2]
        self.assertEqual(digest(actual),digest(d.vectors['snapshots']))
        self.assertNotEqual(digest(actual),digest(h.vectors['snapshots']))

    def test_missing_messages(self):
        h,_,_=self.capture(self.a,17); d,_,_=self.capture(self.b,17)
        with self.assertRaisesRegex(ValueError,'unsupported'): run(self.m,self.a,'root',17,2,source=d,support=('messages',),expected=h)

    def test_bad_capture(self):
        h,_,_=self.capture(self.a); d,_,_=self.capture(self.b)
        for bad in (replace(d,root='other'),replace(d,site=41),replace(d,position=1),replace(d,edited=True),replace(d,tokens=(5,6,9,4))):
            with self.assertRaisesRegex(ValueError,'misaligned'): run(self.m,self.a,'root',29,2,source=bad,support=('main',),expected=h)
        with self.assertRaisesRegex(ValueError,'recipient tokens'): run(self.m,self.a,'root',29,2,source=d,support=('main',),expected=d)

    def test_invalid_support_and_expected(self):
        h,_,_=self.capture(self.a); d,_,_=self.capture(self.b)
        for support in (('main','main'),('cache',)):
            with self.assertRaisesRegex(ValueError,'invalid support'): run(self.m,self.a,'root',29,2,source=d,support=support,expected=h)
        with self.assertRaisesRegex(ValueError,'baseline'): run(self.m,self.a,'root',29,2,source=d,support=('main',))
        bad=replace(h,hashes={})
        with self.assertRaisesRegex(ValueError,'replay mismatch'): run(self.m,self.a,'root',29,2,source=d,support=('main',),expected=bad)

    def test_faults_cleanup(self):
        for fault in ('position','offset','alias','nonfinite','skip'):
            self.m.fault=fault
            with self.assertRaises(ValueError): self.capture(self.a)
            self.assertTrue(all(not layer._forward_pre_hooks for layer in self.m.model.layers))
            self.assertFalse(self.m.model.message_input._forward_pre_hooks)
        self.m.fault=None; self.capture(self.a)

    def test_logits_gate(self):
        a=torch.tensor([[[1.,2.,3.]]]); self.assertEqual(compare_logits(a,a),0)
        for b in (a+1,a.flip(-1),a[:,:,:2],a*float('nan')):
            with self.assertRaises(ValueError): compare_logits(a,b)


if __name__=='__main__': unittest.main(verbosity=2)
