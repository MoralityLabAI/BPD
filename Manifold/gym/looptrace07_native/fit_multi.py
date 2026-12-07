"""Bounded native FP32 pulse/persistent fitting with shared coordinates."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from mechinterp.loopscope02.scripts import trm_sudoku as trm
from .fit_sudoku import before_final, validate, score
from .tinylora import TinyLoRA


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--bundle', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--support', choices=('attention', 'mlp', 'distributed'), required=True)
    p.add_argument('--mode', choices=('pulse', 'persistent'), required=True)
    p.add_argument('--steps', type=int, default=2)
    a = p.parse_args()
    start = time.perf_counter()
    torch.set_num_threads(1)
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    checkpoint = sha(a.checkpoint)
    if checkpoint != trm.TRM_CHECKPOINTS['gaoxin492']['sha256']:
        raise ValueError('checkpoint hash mismatch')
    bundle = json.loads(a.bundle.read_bytes())
    train, dev = bundle['shots'][:2]
    for row in (train, dev):
        validate(row['question'], row['answer'])
    m = trm.PureSudokuTRM.from_state_dict(torch.load(a.checkpoint, map_location='cpu', weights_only=True), dtype=torch.float32).eval()
    m.requires_grad_(False)
    modules = {'attention': m.layers[0].o_proj, 'mlp': m.layers[0].down_proj}
    names = ('attention', 'mlp') if a.support == 'distributed' else (a.support,)
    coords = torch.nn.Parameter(torch.zeros(4))
    adapters = {name:TinyLoRA(modules[name].weight, coords, rank=1, seed=9001+i) for i,name in enumerate(names)}
    states = {key:before_final(m, row['question']) for key,row in (('train',train),('dev',dev))} if a.mode == 'pulse' else {}
    mask = torch.tensor([c=='.' for c in train['question']])
    labels = torch.tensor([int(c)-1 for c in train['answer']])
    def doses():
        return {n:float(adapters[n].delta().detach().norm()/modules[n].weight.detach().norm()) for n in names}
    def clamp():
        with torch.no_grad():
            mx = max(doses().values())
            if mx > .01:
                coords.mul_(.01/mx)
    def run(row, key, active=True, audit=False):
        calls = []
        handles = []
        def make_hook(name):
            def hook(_module, inputs, output):
                request = adapters[name](inputs[0])
                edited = output + request
                if audit:
                    q = request.detach(); actual = edited.detach()-output.detach()
                    norm = q.norm().item()
                    calls.append({'site':name,'requested_l2':norm,
                                  'relative_l2':(actual-q).norm().item()/norm if norm else None})
                return edited
            return hook
        if active:
            handles = [modules[n].register_forward_hook(make_hook(n)) for n in names]
        try:
            if a.mode == 'pulse':
                h = m.run_l_level(*states[key])
            else:
                x = m.encode_inputs(trm.encode_questions([row['question']], 'cpu'))
                h,l = m.init_states(1)
                h,l = m.act_step(h,l,x)
            return m.digit_logits(h), calls
        finally:
            for handle in handles:
                handle.remove()
    def delivered(calls):
        expected = len(names) * (1 if a.mode=='pulse' else m.h_cycles*(m.l_cycles+1))
        return len(calls)==expected and all(v['relative_l2'] is not None and v['relative_l2']<=.01 for v in calls)
    with torch.no_grad():
        clean_train,_=run(train,'train',active=False)
        clean_dev,_=run(dev,'dev',active=False)
        zero_train,zero_train_calls=run(train,'train',audit=True)
        zero_dev,zero_dev_calls=run(dev,'dev',audit=True)
        expected = len(names) * (1 if a.mode=='pulse' else m.h_cycles*(m.l_cycles+1))
        zero_parity = bool(torch.equal(clean_train,zero_train) and torch.equal(clean_dev,zero_dev)
                           and len(zero_train_calls)==expected and len(zero_dev_calls)==expected
                           and all(v['requested_l2']==0 for v in zero_train_calls+zero_dev_calls))
        if not zero_parity:
            raise RuntimeError('zero-hook digit logits differ from clean')
        gen=torch.Generator().manual_seed(9009)
        coords.copy_(torch.randn(4,generator=gen)); clamp()
        _,pre_train=run(train,'train',audit=True)
        _,pre_dev=run(dev,'dev',audit=True)
        preflight=delivered(pre_train) and delivered(pre_dev)
        coords.zero_()
    a.out.mkdir(parents=True,exist_ok=True)
    if not preflight:
        (a.out/'receipt.json').write_text(json.dumps({'status':'PRETRAIN_DELIVERY_FAILED','pretrain':pre_train+pre_dev},indent=2)+'\n')
        raise SystemExit(2)
    optimizer=torch.optim.Adam([coords],lr=.002)
    losses=[]
    for _ in range(a.steps):
        optimizer.zero_grad(set_to_none=True)
        logits,_=run(train,'train')
        loss=F.cross_entropy(logits[0,mask],labels[mask])
        loss.backward(); optimizer.step(); clamp()
        losses.append(float(loss.detach()))
    with torch.no_grad():
        edited_train,train_calls=run(train,'train',audit=True)
        edited_dev,dev_calls=run(dev,'dev',audit=True)
        passed=delivered(train_calls) and delivered(dev_calls)
        arrays={'coordinates':coords.detach().numpy()}
        for n in names:
            for k in ('u_sigma','vh','projection'):
                arrays[n+'_'+k]=getattr(adapters[n],k).numpy()
            arrays[n+'_delta']=adapters[n].delta().detach().numpy()
        np.savez_compressed(a.out/'adapter.npz',**arrays)
        receipt={'status':'DELIVERY_PASSED' if passed else 'DELIVERY_FAILED',
                 'scope':'one checkpoint and two previously exposed roots; engineering only',
                 'checkpoint_sha256':checkpoint,'fixture_sha256':sha(a.bundle),'adapter_sha256':sha(a.out/'adapter.npz'),
                 'support':a.support,'mode':a.mode,'sites':list(names),'coordinates':4,'rank_bound':1,
                 'training_steps':a.steps,'optimizer':'Adam','learning_rate':.002,'losses':losses,'doses':doses(),
                 'zero_hook_digit_logits_exact':zero_parity,
                 'pretrain_delivery':pre_train+pre_dev,'trained_delivery':train_calls+dev_calls,
                 'train':{'clean':score(clean_train,train['question'],train['answer']),
                          'edited':score(edited_train,train['question'],train['answer']) if passed else None},
                 'dev':{'clean':score(clean_dev,dev['question'],dev['answer']),
                        'edited':score(edited_dev,dev['question'],dev['answer']) if passed else None},
                 'elapsed_seconds':time.perf_counter()-start}
    (a.out/'receipt.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'status':receipt['status'],'support':a.support,'mode':a.mode,'losses':losses,'doses':receipt['doses']}))
    if not passed:
        raise SystemExit(2)


if __name__=='__main__':
    main()
