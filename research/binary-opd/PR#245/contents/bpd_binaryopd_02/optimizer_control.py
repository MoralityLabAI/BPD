"""Follow-up control: Muon vs norm-matched Nesterov and AdamW LR sweep."""
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
from torch.optim._muon import _adjust_lr, _zeropower_via_newtonschulz
import gym

ARMS=[('muon',.01),('momentum_normmatched',.01),('adam',.004),('adam',.008),('adam',.016),('adam',.032)]


def fit(seed,arm,train,control,steps=2000,batchsize=48):
    name,lr=arm; torch.manual_seed(seed); model=gym.Policy()
    gen=torch.Generator().manual_seed(seed+1000); maskgen=torch.Generator().manual_seed(seed+2000)
    mats=[p for p in model.parameters() if p.ndim==2]; biases=[p for p in model.parameters() if p.ndim==1]
    opt=torch.optim.AdamW(model.parameters() if name=='adam' else biases,lr=lr if name=='adam' else .008,weight_decay=0.)
    bufs=[torch.zeros_like(p) for p in mats]; active=scored=0; norms=[]; angles=[]; t0=time.monotonic()
    for _ in range(steps):
        logp,r,ell,n,f,d=gym.batch(model,*train[:2],gen,maskgen,'positive',.02,b=batchsize)
        active+=int(torch.count_nonzero(r)); scored+=n
        model.zero_grad(); (-(logp*r).mean()).backward()
        if name!='adam':
            with torch.no_grad():
                for p,b in zip(mats,bufs):
                    b.lerp_(p.grad,.05); u=p.grad.lerp(b,.95)
                    o=_zeropower_via_newtonschulz(u,(3.4445,-4.775,2.0315),5,1e-7).to(u.dtype)
                    nu,no=u.norm(),o.norm(); angles.append(float((u*o).sum()/(nu*no).clamp_min(1e-12)))
                    update=o if name=='muon' else u*(no/nu.clamp_min(1e-12))
                    scale=_adjust_lr(lr,'match_rms_adamw',p.shape); norms.append(float(update.norm()*scale)); p.add_(update,alpha=-scale)
        opt.step()
    return dict(seed=seed,arm=name,lr=lr,active=active,scored=scored,mean_matrix_update_norm=float(np.mean(norms)) if norms else None,mean_muon_momentum_cosine=float(np.mean(angles)) if angles else None,seconds=time.monotonic()-t0,eval=gym.evaluate(model,control))


def main():
    torch.set_num_threads(1); p=argparse.ArgumentParser(); p.add_argument('--seed',type=int,required=True); p.add_argument('--steps',type=int,default=2000); p.add_argument('--out',type=Path,required=True); a=p.parse_args()
    gym.SPLITS['control']=128; sp=gym.worlds(); hashes={k:hashlib.sha256(json.dumps([(t,x.tolist(),g.tolist()) for t,x,g in rows],separators=(',',':')).encode()).hexdigest() for k,rows in sp.items()}
    assert len({(t,tuple(x)) for rows in sp.values() for t,x,g in rows})==1152
    train=gym.packed(sp['train']); control=gym.packed(sp['control']); rows=[]
    for arm in ARMS:
        row=fit(a.seed,arm,train,control,steps=a.steps); rows.append(row); print(a.seed,arm,row['eval']['pointer_acc_4'],row['eval']['xor_acc_4'],flush=True)
        a.out.write_text(json.dumps(dict(config=dict(steps=a.steps,batch=48),split_sha256=hashes,rows=rows),indent=2)+'\n')
if __name__=='__main__': main()
