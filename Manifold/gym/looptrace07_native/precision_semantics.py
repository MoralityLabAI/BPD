"""LT-07V: measure compute-semantics drift separately from edit delivery.

Fixed benign weight requests, two exposed Sudoku roots. Architecture
fixtures in CI; native runs require explicitly supplied cached weights.
No edit optimization, new data or behavioral benchmark.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from mechinterp.loopscope02.scripts import trm_sudoku as trm

from .checkpoint_monitor import ROOT,REG,sha,load_model,model_fingerprint,tsha
from .fit_sudoku import validate
from . import visit_atlas as va

LOCK=ROOT/'LT07V_REGISTRATION.json'
def norm(z):return float(z.detach().double().norm())
def relative(a,b):return norm(a-b)/max(norm(b),1e-30)

def exposed(seed,lock):
    assert seed in lock['seeds']
    p=ROOT/'lt07k_development'/str(seed)/'receipt.json';r=json.loads(p.read_text())
    assert r['seed']==seed and r['status']=='ALL_ADMITTED'
    assert hashlib.sha256(r['question'].encode()).hexdigest()==r['root_sha256']
    validate(r['question'],r['answer'])
    return {'seed':seed,'question':r['question'],'root_sha256':r['root_sha256'],'root_receipt_sha256':sha(p)}

def represented_hash(m):
    h=hashlib.sha256()
    for k,v in sorted(m.state_dict().items()):
        a=v.detach().float().cpu().contiguous().numpy()
        h.update(json.dumps([k,list(a.shape)],separators=(',',':')).encode()+b'\0')
        h.update(a.tobytes())
    return h.hexdigest()

@torch.no_grad()
def run(m,tokens,delta,mode,gate):
    roles=va.schedule(m);assert roles==tuple(['L']*6+['H'])*3
    state=m.init_states(1);x=m.encode_inputs(tokens)
    clean=delta is None; trace=[va.stack(state).float().clone()]
    calls=[];cap={};current=0;seen=[]
    def hook(_m,inp,out):
        seen.append(current)
        active=not clean and (mode=='persistent' or current==20)
        request=F.linear(inp[0].float(),delta) if active else torch.zeros_like(out,dtype=torch.float32)
        added=F.linear(inp[0],delta.to(out.dtype)) if active else torch.zeros_like(out)
        result=out+added if active else out
        actual=result.float()-out.float()
        n=norm(request)
        err=relative(actual,request) if n else None
        calls.append({'visit':current,'active':active,'requested_l2':n,'actual_l2':norm(actual),
            'relative_error':err,'zero_exact':bool(torch.equal(result,out)) if not n else None,
            'admitted':bool(err<=gate) if n else bool(torch.equal(result,out))})
        if active:
            key=f'v{current:02d}'
            for suffix,t in [('input',inp[0]),('base',out),('request',request),('added',added),('result',result)]:
                cap[key+'_'+suffix]=t.float().detach().cpu().numpy().copy()
        return result
    if clean:
        # Unhooked baseline, followed by exact explicit-loop/native parity.
        for current,role in enumerate(roles):
            state=va.step(m,x,state,role);trace.append(va.stack(state).float().clone())
        h,l=m.act_step(*m.init_states(1),x)
        assert torch.equal(va.stack(state),va.stack((h,l)))
    else:
        with m.layers[0].o_proj.register_forward_hook(hook):
            for current,role in enumerate(roles):
                state=va.step(m,x,state,role);trace.append(va.stack(state).float().clone())
        assert seen==list(range(21)) and len(calls)==21
    y=m.lm_head(state[0]).float()
    z=torch.stack(trace)
    assert torch.isfinite(y).all() and torch.isfinite(z).all()
    return z,y,calls,cap

def drift(b0,b1,f0,f1):
    clean=norm(f0-b0);bd=norm(b1-b0);fd=norm(f1-f0)
    diff=norm((f1-f0)-(b1-b0))
    return {'clean_precision_gap_l2':clean,'bf16_edit_displacement_l2':bd,
        'promoted_edit_displacement_l2':fd,'difference_in_differences_l2':diff,
        'clean_gap_over_promoted_edit_l2':clean/fd if fd>0 else None,
        'edit_difference_over_promoted_edit_l2':diff/fd if fd>0 else None}

def experiment(name,checkpoint,fixture,root,mode,out,reg,lock):
    start=time.monotonic();out.mkdir(parents=True,exist_ok=False)
    m,ds,prov=load_model(name,checkpoint,reg,fixture)
    m.bfloat16();m.cos=m.cos.float();m.sin=m.sin.float()
    represented=represented_hash(m)
    # Keep precisely the same fixed direction/dose relative to the
    # represented base weight in both compute paths.
    delta=ds['fit']
    delta=delta*(lock['relative_weight_norm']*norm(m.layers[0].o_proj.weight)/norm(delta))
    assert abs(norm(delta)/norm(m.layers[0].o_proj.weight)-lock['relative_weight_norm'])<1e-6
    tokens=trm.encode_questions([root['question']],'cpu')
    arrays={'delta':delta.numpy()};rows={}
    for dtype in lock['precisions']:
        if dtype=='promoted_fp32':m.float()
        assert represented_hash(m)==represented
        z,y,_,_=run(m,tokens,None,mode,lock['delivery_gate'])
        zz,zy,zc,_=run(m,tokens,torch.zeros_like(delta),mode,lock['delivery_gate'])
        parity=torch.equal(z,zz) and torch.equal(y,zy)
        assert parity and all(c['admitted'] for c in zc)
        ez,ey,calls,cap=run(m,tokens,delta,mode,lock['delivery_gate'])
        active=[c for c in calls if c['active']]
        assert len(active)==(1 if mode=='pulse' else 21)
        assert all(c['requested_l2']>0 for c in active)
        rows[dtype]={'zero_full_head_coupled_trajectory_parity':bool(parity),
            'delivery_pass':all(c['admitted'] for c in calls),'calls':calls,'zero_calls':zc}
        arrays.update({dtype+'_clean_trace':z.numpy(),dtype+'_zero_trace':zz.numpy(),
            dtype+'_edited_trace':ez.numpy(),dtype+'_clean_head':y.numpy(),
            dtype+'_zero_head':zy.numpy(),dtype+'_edited_head':ey.numpy()})
        arrays.update({dtype+'_'+k:v for k,v in cap.items()})
    b0,b1,f0,f1=[torch.from_numpy(arrays[k]) for k in ('bf16_clean_trace','bf16_edited_trace','promoted_fp32_clean_trace','promoted_fp32_edited_trace')]
    y0,y1,z0,z1=[torch.from_numpy(arrays[k]) for k in ('bf16_clean_head','bf16_edited_head','promoted_fp32_clean_head','promoted_fp32_edited_head')]
    metrics={'terminal_coupled':drift(b0[-1],b1[-1],f0[-1],f1[-1]),
        'full_head':drift(y0,y1,z0,z1),'visits':[{'boundary':i,**drift(b0[i],b1[i],f0[i],f1[i])} for i in range(22)],
        'clean_digit_argmax_disagreements':int((y0[:,16:,2:11].argmax(-1)!=z0[:,16:,2:11].argmax(-1)).sum())}
    path=out/'responses.npz';np.savez_compressed(path,**arrays)
    receipt={'identity':prov,'root':root,'model':name,'mode':mode,'represented_state_sha256':represented,
        'registration_sha256':sha(LOCK),'source_sha256':sha(Path(__file__)),'delta_sha256':tsha(delta.numpy()),
        'responses_sha256':sha(path),'precision_rows':rows,'metrics':metrics,
        'status':'PROMOTED_DELIVERY_PASSED' if rows['promoted_fp32']['delivery_pass'] else 'PROMOTED_DELIVERY_FAILED',
        'seconds':time.monotonic()-start}
    (out/'receipt.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'model':name,'seed':root['seed'],'mode':mode,'status':receipt['status'],
        'bf16_delivery_pass':rows['bf16']['delivery_pass'],'seconds':receipt['seconds']}),flush=True)
    return rows['promoted_fp32']['delivery_pass']

def main():
    p=argparse.ArgumentParser();p.add_argument('--fixture',action='store_true')
    p.add_argument('--model');p.add_argument('--checkpoint',type=Path);p.add_argument('--seed',type=int)
    p.add_argument('--mode',choices=['pulse','persistent']);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);reg=json.loads(REG.read_text());lock=json.loads(LOCK.read_text())
    if a.fixture:
        if any(v is not None for v in (a.model,a.checkpoint,a.seed,a.mode)):p.error('fixture uses fixed complete matrix')
        models=lock['models'];seeds=lock['seeds'];modes=lock['modes']
    else:
        if a.model not in lock['native_models'] or a.seed not in lock['seeds'] or not a.mode or not a.checkpoint:
            p.error('native run requires fixed model/root/mode and explicit cached checkpoint')
        models=[a.model];seeds=[a.seed];modes=[a.mode]
    passed=True
    with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH):
        for name in models:
            for seed in seeds:
                row=exposed(seed,lock)
                for mode in modes:
                    folder=a.out/name/f'{seed}-{mode}'
                    passed=experiment(name,a.checkpoint,a.fixture,row,mode,folder,reg,lock) and passed
    if not passed:raise SystemExit(2)
if __name__=='__main__':main()
