"""LT-07B: bounded native Sudoku FP32 TinyLoRA derivative and fitting pilot."""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from mechinterp.loopscope02.scripts import trm_sudoku as trm
from mechinterp.dark_fiber_gyms.sudoku_roster import generate_diverse_solution, delete_clues, count_solutions
from mechinterp.dark_fiber_gyms.core import row_basis
from .tinylora import TinyLoRA, normalize_delta

CAP = .01
SITE = 'layers.0.o_proj'
SEEDS = (72601, 72602, 72611, 72612)

def sha(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

def boards():
    out=[]
    for seed in SEEDS:
        rng=random.Random(seed)
        a=generate_diverse_solution(rng); q=delete_clues(a,45,rng)
        assert q is not None and count_solutions(q)==1 and count_solutions(a)==1
        assert all(c=='.' or c==d for c,d in zip(q,a))
        out.append({'seed':seed,'question':q,'answer':a,
                    'id':hashlib.sha256(q.encode()).hexdigest()})
    assert len({z['id'] for z in out})==4
    assert len({z['answer'] for z in out})==4
    return out

def run(m,board,delta=None,receipt=False):
    module=m.layers[0].o_proj; calls=[]; visits=0; states=[]
    def hook(mod,inputs,out):
        nonlocal visits
        visits+=1
        added=F.linear(inputs[0],delta)
        edited=out+added
        if receipt:
            requested=added.float(); actual=edited.float()-out.float()
            n=float(requested.norm()); err=float((actual-requested).norm())
            calls.append({'visit':visits-1,'requested_l2':n,'delivered_l2':float(actual.norm()),
                          'error_l2':err,'relative_l2':err/n if n else None,
                          'pass':err/n<=.01 if n else bool(torch.equal(out,edited))})
        return edited
    h=module.register_forward_hook(hook) if delta is not None else None
    try:
        x=m.encode_inputs(trm.encode_questions([board['question']], 'cpu'))
        zh,zl=m.init_states(1)
        for hc in range(m.h_cycles):
            for _ in range(m.l_cycles): zl=m.run_l_level(zl,zh+x)
            zh=m.run_l_level(zh,zl)
            if receipt: states.append((zh.detach().clone(),zl.detach().clone()))
        if h is not None: assert visits==m.h_cycles*(m.l_cycles+1)
        return m.digit_logits(zh),calls,states
    finally:
        if h is not None: h.remove()

def objective(logits,board):
    target=trm.encode_answers([board['answer']], 'cpu')
    mask=torch.tensor([[x=='.' for x in board['question']]])
    return F.cross_entropy(logits[mask],target[mask])

def score(logits,board):
    target=trm.encode_answers([board['answer']], 'cpu')
    mask=torch.tensor([[x=='.' for x in board['question']]])
    hit=logits.argmax(-1)==target
    return {'blank_nll':float(objective(logits,board)),'blank_correct':int(hit[mask].sum()),
            'blank_count':int(mask.sum()),'board_exact':bool(hit.all())}

def load(path):
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest==trm.TRM_CHECKPOINTS['gaoxin492']['sha256'], 'checkpoint hash mismatch'
    sd=torch.load(path,map_location='cpu',weights_only=True)
    m=trm.PureSudokuTRM.from_state_dict(sd,dtype=torch.float32).eval()
    for p in m.parameters(): p.requires_grad_(False)
    return m,digest

def parity(m,b):
    with torch.no_grad():
        l,_,_=run(m,b); zero=torch.zeros_like(m.layers[0].o_proj.weight)
        z,c,_=run(m,b,zero,True)
        zh,zl=m.init_states(1); x=m.encode_inputs(trm.encode_questions([b['question']],'cpu'))
        zh,zl=m.act_step(zh,zl,x)
        assert torch.equal(l,z) and torch.equal(l,m.digit_logits(zh))
        assert all(r['pass'] for r in c)
    return True

def derivative(m,adapter,board):
    w=m.layers[0].o_proj.weight
    g=torch.Generator().manual_seed(72621)
    raw=torch.randn_like(adapter.coordinates)
    with torch.no_grad():
        adapter.coordinates.copy_(raw)
        d=adapter.delta().detach()
        direction=raw*(CAP*w.norm()/d.norm())
        adapter.coordinates.zero_()
    loss=objective(run(m,board,adapter.delta())[0],board)
    grad=torch.autograd.grad(loss,adapter.coordinates)[0]
    assert torch.isfinite(grad).all()
    ad=float(grad@direction); checks=[]
    with torch.no_grad():
        for eps in (.1,.03,.01):
            adapter.coordinates.copy_(eps*direction)
            lp=float(objective(run(m,board,adapter.delta())[0],board))
            adapter.coordinates.copy_(-eps*direction)
            lm=float(objective(run(m,board,adapter.delta())[0],board))
            fd=(lp-lm)/(2*eps); err=abs(fd-ad)
            checks.append({'eps':eps,'fd':fd,'abs_error':err,'pass':err<=max(1e-4,.03*abs(ad))})
        adapter.coordinates.zero_()
    # Agreement with zero below the absolute tolerance does not validate a derivative.
    resolved = abs(ad) > 1e-4 and any(abs(z['fd']) > 1e-4 for z in checks)
    return {'autograd':ad,'gradient_l2':float(grad.norm()),'direction_l2':float(direction.norm()),
            'passes':sum(z['pass'] for z in checks),'checks':checks,'resolved_signal':resolved,
            'pass':resolved and sum(z['pass'] for z in checks)>=2}

def spectrum_sham(d):
    g=torch.Generator().manual_seed(72631)
    # Obtain spectrum using the actual delta, then randomize orientation.
    sv=torch.linalg.svdvals(d)[:2]
    u=torch.linalg.qr(torch.randn(d.shape[0],2,generator=g),mode='reduced')[0]
    v=torch.linalg.qr(torch.randn(d.shape[1],2,generator=g),mode='reduced')[0]
    z=(u*sv)@v.T
    assert torch.allclose(torch.linalg.svdvals(z)[:2],sv,atol=1e-6,rtol=1e-5)
    assert abs(float(z.norm()-d.norm()))<=1e-5
    return z

def geometry(clean,edit,basis):
    out=[]
    for i,((ch,cl),(eh,el)) in enumerate(zip(clean,edit)):
        row={'h_cycle':i}
        for name,z in [('z_h',eh-ch),('z_l',el-cl)]:
            z=z[:,16:]; v=(z@basis)@basis.T
            n=float(z.square().sum())
            row[name]={'l2':n**.5,'visible_energy_fraction':float(v.square().sum())/n if n>0 else 0.}
        out.append(row)
    return out

def fit(m,adapter,roster,outdir):
    w=m.layers[0].o_proj.weight
    opt=torch.optim.Adam([adapter.coordinates],lr=.01)
    steps=[]
    for step in range(4):
        board=roster[step%2]
        loss=objective(run(m,board,adapter.delta())[0],board)
        opt.zero_grad(); loss.backward()
        grad=adapter.coordinates.grad
        assert grad is not None and torch.isfinite(grad).all()
        grad_norm=float(grad.norm()); opt.step()
        with torch.no_grad():
            n=adapter.delta().norm()
            adapter.coordinates.mul_((CAP*w.norm()/n.clamp_min(1e-12)).clamp(max=1.))
            dose=float(adapter.delta().norm()/w.norm())
            assert dose<=CAP+1e-6
        steps.append({'step':step,'board':board['id'],'pre_step_blank_nll':float(loss.detach()),
                      'gradient_l2':grad_norm,'post_step_dose':dose})
    d=adapter.delta().detach(); assert torch.isfinite(d).all() and d.norm()>0
    sham=spectrum_sham(d)
    basis=row_basis(m.lm_head.weight[2:11]-m.lm_head.weight[2:11].mean(0))
    rows=[]
    with torch.no_grad():
        for i,b in enumerate(roster):
            clean,_,h0=run(m,b,receipt=True)
            row={'board':b['id'],'split':'train' if i<2 else 'engineering_eval','clean':score(clean,b)}
            for name,z in [('fit',d),('sham',sham)]:
                logits,calls,h=run(m,b,z,True)
                row[name]={**score(logits,b),'delivery_pass':all(c['pass'] for c in calls),
                           'calls':calls,'geometry':geometry(h0,h,basis)}
            rows.append(row)
    artifact=outdir/'adapter.pt'
    torch.save({'coordinates':adapter.coordinates.detach(),'u_sigma':adapter.u_sigma,'vh':adapter.vh,
                'projection':adapter.projection,'delta':d,'sham':sham},artifact)
    return {'steps':steps,'rows':rows,'delta_sha256':sha(d),'sham_sha256':sha(sham),
            'adapter_file_sha256':hashlib.sha256(artifact.read_bytes()).hexdigest(),
            'dose':float(d.norm()/w.norm()),'coordinates':adapter.coordinates.detach().tolist(),
            'delivery_pass':all(r[name]['delivery_pass'] for r in rows for name in ('fit','sham'))}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--mode',choices=['fd','fit'],required=True); p.add_argument('--out',type=Path,required=True); a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    start=time.monotonic(); torch.set_num_threads(1); torch.manual_seed(72600)
    m,digest=load(a.checkpoint); roster=boards(); w=m.layers[0].o_proj.weight
    coords=nn.Parameter(torch.zeros(4)); adapter=TinyLoRA(w,coords,rank=2,seed=72620)
    result={'scope':'native FP32 exposed engineering boards; one ACT step; no full benchmark or BPD causal claim',
            'checkpoint_sha256':digest,'site':SITE,'rank':2,'coordinates':4,'cap':CAP,'roster':roster,
            'zero_parity':parity(m,roster[0])}
    if a.mode=='fd': result['derivative']=derivative(m,adapter,roster[0]); passed=result['derivative']['pass']
    else:
        result['fit']=fit(m,adapter,roster,a.out); passed=result['fit']['delivery_pass']
    result['seconds']=time.monotonic()-start
    (a.out/'receipt.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2,allow_nan=False))
    if not passed: raise SystemExit(2)

if __name__=='__main__': main()
