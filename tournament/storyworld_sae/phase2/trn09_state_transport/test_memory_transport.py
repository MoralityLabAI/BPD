"""Engineering fixture and independent explicit scheduler replacement oracle."""
from dataclasses import replace
import unittest
import torch
from test_native_call_transport import Model
from memory_transport import FIELDS, SUPPORTS, run_memory, compare_logits, digest


def explicit(model, ids, position, target, source, support, reads):
    """Independent fixture reference: change saved sources inside scheduler."""
    h = ((ids[...,None]*torch.arange(1,9)%17)/16).to(torch.bfloat16)
    bank = h.new_empty((1,h.shape[1],0,h.shape[-1]))
    stages = []
    def step(i, message=None, offset=0):
        nonlocal h,bank
        layer = model.model.layers[i]
        args = (h,bank) if message is None else (h,bank,message)
        z = layer(*args,position_ids=torch.arange(ids.shape[1])[None],cache=None,cache_offset=offset)
        if layer.is_block_boundary: bank = torch.cat([bank,h.unsqueeze(-2)],-2)
        h = z
    for i in range(6): step(i)
    pre_h,pre_b = h,bank
    for i in range(6,18): step(i)
    for p in (1,2):
        pb,ph = bank[...,pre_b.shape[-2]+1:,:],h
        stages.append((digest(pb),digest(ph)))
        changed = [pb.clone(),ph.clone()]
        if p == target:
            for k in range(2):
                if FIELDS[k] in support: changed[k][0,position] = source.vectors[k]
        h,bank = pre_h,pre_b
        for i in range(12):
            b,v = changed if p == target and i in reads else (pb,ph)
            step(i+6,model.model.message_input(b,v,i),18 if p == 1 else 30)
    for i in range(18,24): step(i)
    final = (h.float()+bank.float().sum(-2)/32)[:,-1:] @ model.head
    return 10*torch.tanh(final/10),tuple(stages)


class Test(unittest.TestCase):
    def setUp(self):
        self.m = Model().eval()
        self.a,self.b = torch.tensor([[1,2,3,4]]),torch.tensor([[5,6,3,4]])

    def clean(self, ids, p=1):
        return run_memory(self.m,ids,'fixture',p,2)

    def edit(self, ids,p,source,expected,support,reads=tuple(range(12))):
        return run_memory(self.m,ids,'fixture',p,2,source=source,expected=expected,support=support,reads=reads)

    def test_clean_and_self_parity(self):
        for ids in (self.a,self.b):
            c,z,r = self.clean(ids)
            direct = self.m(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False,logits_to_keep=1).logits
            self.assertEqual(compare_logits(z,direct),0)
            self.assertEqual(len(r),24)
            for p in (1,2):
                for support in SUPPORTS:
                    _,out,receipt = self.edit(ids,p,c[p-1],c[p-1],support)
                    self.assertEqual(compare_logits(z,out),0)
                    self.assertEqual(sum(x['edited'] for x in receipt),12)
                    self.assertTrue(all(x['l2']==[0,0] for x in receipt))

    def test_all_donors_against_explicit_oracle(self):
        count = 0
        for h,d in ((self.a,self.b),(self.b,self.a)):
            c,_,_ = self.clean(h); donor,_,_ = self.clean(d)
            for p in (1,2):
                for support in SUPPORTS:
                    caps,out,r = self.edit(h,p,donor[p-1],c[p-1],support)
                    z,stages = explicit(self.m,h,2,p,donor[p-1],support,tuple(range(12)))
                    self.assertEqual(compare_logits(z,out),0)
                    self.assertEqual(tuple(x.full_hashes for x in caps),stages)
                    edited = [x for x in r if x['edited']]
                    self.assertEqual(len(edited),12)
                    self.assertEqual(len({tuple(x['delivered']) for x in edited}),1)
                    for x in edited:
                        for k,name in enumerate(FIELDS):
                            dose=(donor[p-1].vectors[k].double()-c[p-1].vectors[k].double()).norm().item() if name in support else 0
                            self.assertEqual(x['l2'][k],dose)
                            self.assertEqual(dose>0,name in support)
                    self.assertTrue(all(x['delivered']==x['original'] for x in r if not x['edited']))
                    if p == 1: self.assertNotEqual(caps[1].full_hashes,c[1].full_hashes)
                    else: self.assertEqual(caps[0].full_hashes,c[0].full_hashes)
                    count += 1
        self.assertEqual(count,12)

    def test_single_reader_control(self):
        c,_,_=self.clean(self.a); d,_,_=self.clean(self.b)
        for p in (1,2):
            _,full,fr=self.edit(self.a,p,d[p-1],c[p-1],FIELDS)
            _,single,sr=self.edit(self.a,p,d[p-1],c[p-1],FIELDS,(11,))
            z,_=explicit(self.m,self.a,2,p,d[p-1],FIELDS,(11,))
            self.assertEqual(compare_logits(z,single),0)
            self.assertFalse(torch.equal(full,single))
            self.assertEqual([x['reader'] for x in sr if x['edited']],[11])
            self.assertEqual([x['l2'] for x in sr if x['edited']],[x['l2'] for x in fr if x['edited'] and x['reader']==11])

    def test_bad_capture_and_roster(self):
        c,_,_=self.clean(self.a); d,_,_=self.clean(self.b)
        for bad in (replace(d[0],root='bad'),replace(d[0],receiving_pass=2),replace(d[0],clean=False),replace(d[0],vectors=(d[0].vectors[0]+1,d[0].vectors[1]))):
            with self.assertRaises(ValueError): self.edit(self.a,1,bad,c[0],FIELDS)
        for reads in ((),(0,0),(12,),(-1,),(2,1)):
            with self.assertRaises(ValueError): self.edit(self.a,1,d[0],c[0],FIELDS,reads)
        with self.assertRaises(ValueError): self.edit(self.a,1,d[0],d[0],FIELDS)
        with self.assertRaises(ValueError): self.edit(self.a,1,d[0],replace(c[0],full_hashes=('bad','bad')),FIELDS)

    def test_fault_cleanup(self):
        for fault in ('skip','position','offset'):
            self.m.fault=fault
            with self.assertRaises(ValueError): self.clean(self.a)
            self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in self.m.modules()))
        self.m.fault=None; self.clean(self.a)

    def test_reader_mutation_and_foreign_hook(self):
        reader=self.m.model.message_input
        handle=reader.register_forward_pre_hook(lambda *a: None)
        try:
            with self.assertRaisesRegex(ValueError,'external hooks'): self.clean(self.a)
        finally: handle.remove()
        original=reader.forward
        def corrupt(b,h,i):
            out=original(b,h,i); h.add_(1); return out
        reader.forward=corrupt
        try:
            with self.assertRaisesRegex(ValueError,'mutated'): self.clean(self.a)
        finally: reader.forward=original
        self.clean(self.a)


if __name__ == '__main__': unittest.main(verbosity=2)
