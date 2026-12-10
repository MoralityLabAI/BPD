import itertools
import json
from pathlib import Path
import random
import tempfile
import unittest

import numpy as np
import torch

import diagnose as d
from capture_teacher import capture_teacher

SEED=1262410


def fixture(folder,other=False):
    folder.mkdir(); a={}
    a['tokens']=np.array(random.Random(SEED).sample(range(1,11),6))
    a['train_ids']=np.array([(s,*w,*([-1]*(3-k))) for k in (1,2) for s in (0,1) for w in itertools.product(range(4),repeat=k)])
    a['held_ids']=np.array([(s,*w) for s in (0,1) for w in itertools.product(range(4),repeat=3)])
    def states(ids):
        s=ids[:,0].copy()
        for i in range(1,4):
            op=ids[:,i]; s=np.where(op==1,1-s,np.where(op>=2,op-2,s))
        return s
    a['train_state']=states(a['train_ids']); a['state']=states(a['held_ids'])
    for k,s in (('train_cf',1-a['train_state']),('gold',a['state']),('counterfactual',1-a['state'])): a[k]=d.expected(s,a['tokens'])
    ix=np.arange(128)
    for bit in (0,1):
        rows=np.flatnonzero(a['state']==bit); ix[rows]=np.roll(rows,1)
    a['shuffle_index']=ix
    for k,shape in [('teacher_loss_history',(128,)),('H',(128,2,32)),('L',(128,2,32)),('direction_loss',(96,2)),('train_z',(40,4)),('held_z',(128,4)),('constant_loss',(96,)),('adaptive_loss',(96,)),('constant_params',(1,)),('adaptive_params',(6,))]: a[k]=np.zeros(shape,np.float32)
    if other: a['H'][0,0,0]=1e-4
    def logits(y,n):
        p=np.zeros((*y.shape,11),np.float32); p[:,:,0]=1
        np.put_along_axis(p[:n],y[:n,:,None],2,axis=-1)
        return p
    train_counts=dict(grid0=21 if other else 4,grid4=2 if other else 8,adaptive=7)
    held_counts=dict(grid0=76 if other else 19,grid4=14 if other else 22,adaptive=17 if other else 28)
    r=dict(seed=SEED,teacher_sha256='b' if other else 'a',initial_lens_sha256='c',frozen_lens_sha256='d',fits={n:{'weight_sha256':'e'} for n in ('constant','adaptive')},train_selection={},arms={})
    for n in d.TRAIN:
        a[n+'_train_alpha']=np.zeros(40,np.float32); p=a[n+'_train_logits']=logits(a['train_cf'],train_counts.get(n,0)); h,ce=d.score(p,a['train_cf']); r['train_selection'][n]=dict(joint=int(h.sum()),ce=ce)
    for n in d.ARMS:
        a[n+'_alpha']=np.zeros(128,np.float32); a[n+'_logits']=logits(a['counterfactual'],held_counts.get(n,0)); r['arms'][n]=dict(rev2=held_counts.get(n,0))
        for k,shape in [('L0',(128,2,32)),('L1',(512,2,32)),('L1_edit',(512,2,32))]: a[n+'_'+k]=np.zeros(shape,np.float32)
    r['selected_fixed']='grid0' if other else 'grid4'; r['primary']=(held_counts['adaptive']-held_counts[r['selected_fixed']])/128
    p=folder/f'raw-{SEED}.npz'; np.savez(p,**a)
    m=dict(root=r,source_sha256=d.SOURCE,raw_sha256=d.sha(p),environment={'torch':'b' if other else 'a'})
    (folder/f'root-{SEED}.json').write_text(json.dumps(m)); return a,m


# A tiny stand-in with the original teacher's source anchors; no BPD model is fetched.
def fake_teacher(seed,steps):
    torch.manual_seed(seed); tokens=torch.tensor([1,2,3,4,5,6])
    PureSudokuTRM=torch.nn.Linear
    m=PureSudokuTRM(2,2)
    opt=torch.optim.AdamW(m.parameters(),lr=.004); history=[]
    for _ in range(steps):
        loss=m(torch.ones(2,2)).square().mean(); history.append(float(loss.detach()))
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval().requires_grad_(False)
    tr=(torch.ones(2,2),torch.ones(2,2),torch.tensor([0,1])); dev=tr
    return m,tokens,tr,dev,torch.nn.Linear(2,2),float(loss.detach()),history


class Tests(unittest.TestCase):
    def setUp(self): self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup); self.path=Path(self.tmp.name)
    def test_archive_and_decomposition(self):
        a,b=self.path/'a',self.path/'b'; fixture(a); fixture(b,True); r=d.compare_roots(a,b,SEED)
        self.assertEqual(r['first_byte_difference'],['cpu_teacher','H']); self.assertEqual(r['first_outside_tolerance'],['cpu_teacher','H'])
        self.assertEqual(r['first_argmax_flip'],['train_rollout','grid0_train_logits'])
        self.assertEqual(r['effect_change_pp'],-50.78125); self.assertEqual(r['adaptive_change_pp'],-8.59375); self.assertEqual(r['selected_static_change_pp'],42.1875)
        self.assertEqual(r['fixed_left_choice_effect_change_pp'],-2.34375); self.assertTrue(r['valid']); self.assertFalse(r['same_host_exact']); json.dumps(r,allow_nan=False)
    def test_exact(self):
        a=self.path/'a'; fixture(a); r=d.compare_roots(a,a,SEED); self.assertTrue(r['same_host_exact']); self.assertIsNone(r['first_byte_difference'])
    def test_archive_hash_failure(self):
        a=self.path/'a'; fixture(a); p=a/f'raw-{SEED}.npz'; p.write_bytes(p.read_bytes()+b'x')
        with self.assertRaisesRegex(ValueError,'hash mismatch'): d.load_root(a,SEED)
    def test_identity_failure_even_with_new_hash(self):
        a=self.path/'a'; arr,m=fixture(a); arr['held_ids']=arr['held_ids'][::-1]; p=a/f'raw-{SEED}.npz'; np.savez(p,**arr); m['raw_sha256']=d.sha(p); (a/f'root-{SEED}.json').write_text(json.dumps(m))
        with self.assertRaisesRegex(ValueError,'identity'): d.load_root(a,SEED)
    def test_receipt_failure(self):
        a=self.path/'a'; arr,m=fixture(a); m['root']['selected_fixed']='grid0'; (a/f'root-{SEED}.json').write_text(json.dumps(m))
        with self.assertRaisesRegex(ValueError,'selection receipt'): d.compare_roots(a,a,SEED)
    def test_tiny_flip_and_signed_zero(self):
        a=np.full((1,1,11),-1.,np.float32); b=a.copy(); a[...,0]=1e-8; a[...,1]=0; b[...,0]=0; b[...,1]=1e-8
        r=d.compare_tensor(a,b,logits=True); self.assertEqual(r['status'],'within_tolerance'); self.assertEqual(r['argmax_flips'],1)
        self.assertEqual(d.compare_tensor(np.array([-0.]),np.array([0.]))['status'],'within_tolerance')
    def test_invalid_schema(self):
        self.assertEqual(d.compare_tensor(np.array([np.nan]),np.array([np.nan]))['status'],'invalid_tensor')
        self.assertEqual(d.compare_tensor(np.array([1]),np.array([1.]))['status'],'schema_mismatch')
        self.assertFalse(d.compare_stages({}, {}, [('one',['key'])])['valid'])
        with self.assertRaises(ValueError): d.compare_stages({}, {}, [],atol=-1)
    def test_capture_replay_and_plan(self):
        torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
        before=fake_teacher(SEED,8); c,plan=capture_teacher(fake_teacher,torch,SEED,8); after=fake_teacher(SEED,8)
        for k,v in before[0].state_dict().items(): self.assertTrue(torch.equal(v,after[0].state_dict()[k])); self.assertTrue(np.array_equal(v.numpy(),c.arrays['03_teacher_final/weight.'+k]))
        self.assertTrue(any('opt.' in k for k in c.arrays)); self.assertTrue(any('grad.' in k for k in c.arrays))
        c2,p2=capture_teacher(fake_teacher,torch,SEED,8); f=d.fingerprint(torch); self.assertEqual(f['sha256'],d.json_hash(f['settings']))
        a,b=self.path/'a.npz',self.path/'b.npz'; c.save(a,SEED,f,d.SOURCE,plan); c2.save(b,SEED,f,d.SOURCE,p2)
        self.assertTrue(d.compare_captures(a,b)['same_host_exact'])
        with self.assertRaisesRegex(ValueError,'plan'): c.save(self.path/'bad.npz',SEED,f,d.SOURCE,plan[:-1])
    def test_cli_replay_exit(self):
        a,b=self.path/'a',self.path/'b'; fixture(a); fixture(b,True)
        import subprocess,sys
        args=[sys.executable,str(Path(d.__file__)), 'archive',str(a),str(b),'--same-host']
        p=subprocess.run(args,capture_output=True,text=True); self.assertEqual(p.returncode,2,p.stderr); self.assertEqual(json.loads(p.stdout)['root'],SEED)


if __name__=='__main__': unittest.main()
