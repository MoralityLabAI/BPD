"""CPU native RLT development pilot; run under external resource supervisor."""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .balance import Full, Subspace, pack, forward, coordinate, pca_basis, random_basis, TARGET, STATE
from research.bpd_foundations.rlt01.lens import Lens, RESET
from research.bpd_foundations.rlt_gpu01.gym import teacher, rollout, labels, losses, digest, score, REV2

FIT = tuple(range(1263001,1263013))
DEV = tuple(range(1263101,1263113))
SMOKE_FIT = (1263197,1263198)
SMOKE_DEV = (1263199,)
TRAINED = ('direct','scaled8','compensated8','lr8_equivalent','target4','state16','pca16','random16')
ARMS = ('clean',*TRAINED,'wrong_scaled8','scalar','sham0','sham1','sham2','sham3')


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def save_json(p,obj):
    tmp=p.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n'); tmp.replace(p)


def configure():
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_flash_sdp(False); torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True); torch.backends.cuda.enable_cudnn_sdp(False)


def base():
    torch.manual_seed(1261890)
    return Lens().float()


def objective(model,tokens,rows,w,centers):
    h,l,s=rows; target=1-s
    z,r,n,d=forward(w,l,target)
    obs=F.mse_loss(r,l.flatten(1)/8)+F.mse_loss(z[:,0],(2*s-1).float())+F.mse_loss(n,centers[target].flatten(1)/8)
    p=rollout(model,h,l,tokens,target,lambda x,y,j:forward(w,x,y)[-1],False)
    return obs+2*losses(p,labels(target,tokens)).mean()


def fit_basis(w,out,smoke):
    g=[]; ids=[]; records=[]
    for seed in (SMOKE_FIT if smoke else FIT):
        m,t,tr,_,_,_,_=teacher(seed,8 if smoke else 128)
        h,l,s=tr; centers=torch.stack([l[s==i].mean(0) for i in range(2)])
        th=digest(m); x=w.clone().requires_grad_(True)
        for a in range(0,len(s),2 if smoke else 4):
            rows=tuple(v[a:a+(2 if smoke else 4)] for v in tr)
            grad=torch.autograd.grad(objective(m,t,rows,x,centers),x)[0].detach()
            if not torch.isfinite(grad).all() or grad.norm()==0: raise ValueError('invalid fit gradient')
            g.append(grad); ids.append(seed)
        assert digest(m)==th
        records.append(dict(seed=seed,teacher_sha256=th))
    g=torch.stack(g); ids=torch.tensor(ids)
    q,s=pca_basis(g,ids)
    np.savez(out/'basis.npz',base=w.numpy(),gradients=g.numpy(),fit_roots=ids.numpy(),q=q.numpy(),s=s.numpy())
    save_json(out/'basis.json',dict(fit_roots=records,sha256=sha(out/'basis.npz')))
    return q.float()


def run(seed,q,smoke):
    m,t,tr,dev,_,teacher_loss,history=teacher(seed,8 if smoke else 128)
    thash=digest(m); native=base(); w=pack(native); h,l,s=tr
    centers=torch.stack([l[s==i].mean(0) for i in range(2)])
    dh,dl,ds=dev; assert len(ds)==128
    for x,y in zip(native(l,1-s),forward(w,l,1-s)): assert torch.equal(x,y)
    models={'direct':Full(w),'scaled8':Full(w,8),'compensated8':Full(w,8,True),'lr8_equivalent':Full(w),'target4':Subspace(w,coordinate(w,TARGET)),'state16':Subspace(w,coordinate(w,STATE)),'pca16':Subspace(w,q),'random16':Subspace(w,random_basis(w,16,1263020))}
    opts={k:a.optimizer(canonical_boost=8.) if k=='lr8_equivalent' else a.optimizer() for k,a in models.items()}
    for a in models.values(): assert torch.equal(a.weights(),w)
    traces={k:[] for k in models}; max_null=0.; max_lr8=0.; first_ratio=None
    for step in range(2 if smoke else 96):
        for k,a in models.items():
            opt=opts[k]; opt.zero_grad(set_to_none=True)
            cost=objective(m,t,tr,a.weights(),centers)
            if not torch.isfinite(cost): raise ValueError('nonfinite objective '+k)
            cost.backward()
            if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in a.parameters()): raise ValueError('nonfinite gradient '+k)
            if step==0 and k=='scaled8':
                torch.testing.assert_close(a.rz.grad,8*models['direct'].rz.grad,rtol=1e-5,atol=1e-7)
                first_ratio=float(a.rz.grad.norm()/models['direct'].rz.grad.norm()) if models['direct'].rz.grad.norm()>0 else None
            traces[k].append(float(cost.detach())); opt.step()
        with torch.no_grad():
            a,c=models['direct'].weights(),models['compensated8'].weights()
            max_null=max(max_null,float((a-c).abs().max())); torch.testing.assert_close(a,c,rtol=2e-5,atol=2e-6)
            b,d=models['scaled8'].weights(),models['lr8_equivalent'].weights()
            max_lr8=max(max_lr8,float((b-d).abs().max())); torch.testing.assert_close(b,d,rtol=2e-5,atol=2e-6)
    raw=dict(H=dh.numpy(),L=dl.numpy(),state=ds.numpy(),tokens=t.numpy(),teacher_loss_history=np.asarray(history),initial=w.numpy())
    gold,cf=labels(ds,t),labels(1-ds,t)
    dirs={k:lambda x,y,j,a=a:a(x,y)[-1] for k,a in models.items()}
    dirs['wrong_scaled8']=dirs['scaled8']; dirs['clean']=None
    dirs['scalar']=lambda x,y,j:(2*y-1).float()[:,None,None]*(centers[1]-centers[0])
    for j in range(4):
        d=torch.randn(dl.shape,generator=torch.Generator().manual_seed(seed+60000+j))
        dirs[f'sham{j}']=lambda x,y,k,d=d:d
    fits={}; outcomes={}; hits={}
    with torch.no_grad():
        clean=rollout(m,dh,dl,t,1-ds,None).argmax(-1)==gold
        for k in ARMS:
            p,cert,states=rollout(m,dh,dl,t,ds if k=='wrong_scaled8' else 1-ds,dirs[k],False,True)
            outcomes[k]=dict(score(p,gold,cf,clean),certificate=cert)
            hits[k]=(p.argmax(-1)==cf)[:,REV2].all(1).numpy()
            raw[k+'_logits']=p.numpy(); raw[k+'_L0']=states['L0'].numpy()
            if k in models:
                a=models[k]; raw[k+'_weights']=a.weights().numpy(); raw[k+'_trace']=np.array(traces[k]); fits[k]=dict(final_train_loss=float(objective(m,t,tr,a.weights(),centers)),canonical_displacement=float((a.weights()-w).norm()))
        assert np.array_equal(hits['direct'],hits['compensated8'])
        assert np.array_equal(hits['scaled8'],hits['lr8_equivalent'])
        torch.testing.assert_close(torch.from_numpy(raw['scaled8_logits']),torch.from_numpy(raw['lr8_equivalent_logits']),rtol=2e-4,atol=2e-4)
        torch.testing.assert_close(torch.from_numpy(raw['direct_logits']),torch.from_numpy(raw['compensated8_logits']),rtol=2e-4,atol=2e-4)
    assert digest(m)==thash
    primary=float(hits['scaled8'].mean()-hits['direct'].mean())
    shams=[float(hits['sham0'].mean()-hits['sham1'].mean()),float(hits['sham2'].mean()-hits['sham3'].mean())]
    return dict(seed=seed,teacher_sha256=thash,teacher_loss=teacher_loss,first_gradient_ratio=first_ratio,compensated_max_weight_error=max_null,lr8_equivalent_max_weight_error=max_lr8,arms=outcomes,fits=fits,primary=primary,shams=shams,paired_gain=int((hits['scaled8']&~hits['direct']).sum()),paired_loss=int((~hits['scaled8']&hits['direct']).sum())),raw


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--out',type=Path,required=True); p.add_argument('--smoke',action='store_true'); p.add_argument('--smoke-receipt',type=Path); a=p.parse_args(); configure()
    hashes={name:sha(Path(__file__).with_name(name)) for name in ('balance.py','gym.py')}
    if not a.smoke:
        if a.smoke_receipt is None: p.error('audited CPU smoke required')
        r=json.loads(a.smoke_receipt.read_text()); assert r['scope']=='engineering smoke' and r['source_hashes']==hashes and r['torch']==str(torch.__version__) and [x['seed'] for x in r['roots']]==list(SMOKE_DEV)
    a.out.mkdir(parents=True,exist_ok=False); roots=[]; start=time.monotonic()
    try:
        q=fit_basis(pack(base()),a.out,a.smoke)
        for seed in (SMOKE_DEV if a.smoke else DEV):
            r,raw=run(seed,q,a.smoke); f=a.out/f'raw-{seed}.npz'; np.savez(f,**raw); r['raw_sha256']=sha(f); roots.append(r); save_json(a.out/'partial.json',dict(roots=roots)); print(seed,r['primary'],flush=True)
    except Exception as e:
        save_json(a.out/'failure.json',dict(error=repr(e),completed=roots)); raise
    save_json(a.out/'receipt.json',dict(scope='engineering smoke' if a.smoke else 'fresh development',source_hashes=hashes,torch=str(torch.__version__),python=platform.python_version(),numpy=np.__version__,seconds=time.monotonic()-start,roots=roots))
    if not a.smoke:
        save_json(a.out/'pilot.json',dict(schema_version=1,experiment_id='RLT-BALANCE-01',independent_unit='independently fitted native model and symbol root in one unary algebra',alpha='0.05',scientific_min_effect='0.10',target_effect='0.20',measurement_resolution='1/128',sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=1,confirm_units_planned=64,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=[dict(unit_id=str(r['seed']),paired_effect=str(r['primary']),sham_effects=list(map(str,r['shams']))) for r in roots]))


if __name__=='__main__': main()
