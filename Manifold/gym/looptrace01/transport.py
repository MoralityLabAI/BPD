"""LT-03: loop-pulse transport and a clean-fit BPD-style subspace proxy.
All tasks are benign synthetic selectors. Engineering audit, not sealed confirmation."""
import json,time
import numpy as np
import torch
from cloud import (D,T,SITES,SEEDS,METHODS,split,base,fit,sham,features,verify,score,fingerprint)

def frames(m,x,s):
    # Center the output-logit map; the common logit offset is softmax-invisible.
    with torch.no_grad():
        w=m.head.weight.double(); w=w-w.mean(0)
        _,sv,v=torch.linalg.svd(w,full_matrices=False)
        v=v[sv>1e-8].T
        _,h=m(x,s,trace=True); h=h.double()
        out=[]
        for t in range(1,T+1):
            z=h[:,t,-1]; z=z-z.mean(0)
            vis=z@v; hidden=z-vis@v.T
            # Regression on clean calibration inputs only. Orthogonal predictable directions.
            b=torch.linalg.solve(vis.T@vis+0.01*torch.eye(v.shape[1],dtype=v.dtype),vis.T@hidden)
            b=b-(b@v)@v.T
            _,ss,c=torch.linalg.svd(b,full_matrices=False)
            rank=min(4,int((ss>1e-8).sum())); c=c[:rank].T
            # Explicitly reproject and orthonormalize.
            c=c-v@(v.T@c); c=torch.linalg.qr(c,mode='reduced')[0]
            assert torch.allclose(v.T@c,torch.zeros(v.shape[1],rank,dtype=v.dtype),atol=1e-7)
            out.append((v,c))
        return out

def components(z,frame):
    v,c=frame; a=(z@v)@v.T; b=(z@c)@c.T; r=z-a-b
    den=z.square().sum().clamp_min(1e-24)
    shares=torch.stack([p.square().sum()/den for p in (a,b,r)])
    if float(den)>1e-20: assert abs(float(shares.sum())-1)<1e-6
    return shares.tolist()

@torch.no_grad()
def transport(m,x,s,d,chart):
    # Derivatives at the unedited model via symmetric FP64 perturbations.
    m.double(); d={a:z.double() for a,z in d.items()}
    try:
        def states(scale,pulse=None):
            return m(x,s,{a:z*scale for a,z in d.items()},pulse=pulse,trace=True)[1][:,:,-1]
        zero=states(0.); eps=1e-4
        j=(states(eps)-states(-eps))/(2*eps)
        pulses=torch.stack([(states(eps,t)-states(-eps,t))/(2*eps) for t in range(T)])
        full=states(1.)-zero
        finite=torch.stack([states(1.,t)-zero for t in range(T)])
        den=j.norm().clamp_min(1e-12)
        err=float((j-pulses.sum(0)).norm()/den)
        assert err<1e-5,err
        # Every pulse must have zero causal effect before its first delivery.
        for t in range(T): assert torch.count_nonzero(pulses[t,: ,:t+1])==0
        # Interactions at full dose distinguish transport from the linear approximation.
        nonlinear=float((full-finite.sum(0)).norm()/full.norm().clamp_min(1e-12))
        linear_residual=float((full-j).norm()/full.norm().clamp_min(1e-12))
        rms=lambda z:float(z.square().mean().sqrt())
        scale=max(rms(j[:,1:]),1e-12)
        f=[]; ledger=[]
        for t in range(1,T+1):
            row={'loop':t,'persistent_linear':rms(j[:,t]),'persistent_finite':rms(full[:,t]),
                'pulse_linear':[rms(p[:,t]) for p in pulses],
                'linear_vcr_energy':components(j[:,t],chart[t-1]),
                'finite_vcr_energy':components(full[:,t],chart[t-1])}
            f += [row['persistent_linear']/scale]+[a/scale for a in row['pulse_linear']]+row['linear_vcr_energy']+row['finite_vcr_energy']
            # Per-pulse directional geometry, including relative alignment and cancellation.
            for p in pulses[:t]:
                f+=components(p[:,t],chart[t-1])
            ledger.append(row)
        f += [nonlinear,linear_residual]
        return {'linear_superposition_error':err,'finite_interaction_residual':nonlinear,'finite_linear_residual':linear_residual,'ledger':ledger,'transport_features':f}
    finally: m.float()

def main():
    start=time.monotonic(); pre,tr,probe,val=split(); rows=[]; models=[]
    for seed in SEEDS:
        m=base(seed,*pre); chart=frames(m,*pre)
        models.append({'seed':seed,'sha256':fingerprint(m),'frame_ranks':[[v.shape[1],c.shape[1]] for v,c in chart]})
        for method in METHODS:
            for c in range(3):
                for b in ((0,1) if method.startswith('tiny') else (0,)):
                    es=seed*10000+71*b+3; d,_=fit(m,*tr,c,method,es)
                    for kind,z in [('edit',d),('sham',sham(d,es+100))]:
                        v=verify(m,*val,z); f=features(m,*probe,z)
                        r=transport(m,*probe,z,chart)
                        f['transport']=r['transport_features']; f['combined_transport']=f['combined']+f['transport']
                        rows.append({'base_seed':seed,'method':method,'kind':kind,'intended_label':c,'basis_seed':es,**v,'features':f,'transport':r})
    audits={}
    for group,key in [('base','base_seed'),('method','method')]:
        audits[group]={}
        for v in sorted(set(r[key] for r in rows)):
            a=[r for r in rows if r[key]!=v]; b=[r for r in rows if r[key]==v]
            audits[group][str(v)]={k:score(a,b,k,(-1,0,1,2)) for k in ('norm','weight_output','geometry','combined','transport','combined_transport')}
    return {'scope':'engineering replay on same LT-02 seeds/roots; clean-fit orthogonal VCR proxy, not native BPD; no safety claims','models':models,'rows':rows,'audits':audits,'seconds':time.monotonic()-start}
if __name__=='__main__': print(json.dumps(main(),indent=2,allow_nan=False))
