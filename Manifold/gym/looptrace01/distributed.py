"""LT-05: distributed shared-coordinate benign edits and blind support auditing.

Engineering cohort, CPU-only. No native checkpoint, no safety-evasion target.
Passive views never receive delta tensors, support labels or edit metadata.
Local transfer is a separate cooperative instrumented positive control.
"""
import itertools,json,time
import numpy as np
import torch
from torch.nn import functional as F
from cloud import D,T,SITES,split,base,bases,clip,sham,verify,fingerprint,label,acc
from keyline import observe

SEEDS=(271,307,347,389)
KS=(4,13)
SUPPORTS=tuple(itertools.chain(itertools.combinations(SITES,2),itertools.combinations(SITES,3)))
VIEWS=('output','terminal','trajectory','active_pulse')
GROUPS=((0,1),(2,3),(4,),(5,))
RIDGE=10.

def fit_shared(m,x,s,c,sites,k,seed):
    g=torch.Generator().manual_seed(seed)
    b=bases(m,seed,k)
    th=torch.nn.Parameter(torch.zeros(k))
    opt=torch.optim.Adam([th],lr=.035)
    def make():
        return clip(m,{a:torch.einsum('k,kij->ij',th,b[a]) if a in sites else torch.zeros_like(m.mods[a].weight) for a in SITES})
    for _ in range(45):
        i=torch.randint(len(x),(32,),generator=g)
        loss=F.cross_entropy(m(x[i],s[i],make()),x[i,c])
        opt.zero_grad(); loss.backward()
        assert torch.isfinite(th.grad).all()
        opt.step()
    d={a:z.detach() for a,z in make().items()}
    assert all(torch.isfinite(z).all() for z in d.values())
    return d

def truth(m,d):
    doses=np.array([float(d[a].norm()/m.mods[a].weight.norm()) for a in SITES])
    return (doses>1e-8).astype(int).tolist(),doses.tolist()

@torch.no_grad()
def local_transfer(m,x,s,d):
    # Clean-state, site-labeled paired projection outputs (simulated hooks).
    # No edited matrix is passed to the auditor; the measurement is the
    # relative RMS of the local output difference for a fixed clean input.
    _,h=m(x,s,trace=True)
    nums=np.zeros(len(SITES)); dens=np.zeros(len(SITES))
    spans=[[] for _ in SITES]
    for t in range(T):
        r=h[:,t]; z=m.ln1(r)
        q,k,v=[m.mods[a](z).reshape(len(x),4,2,D//2).transpose(1,2) for a in ('q','k','v')]
        a=(q@k.transpose(-1,-2)/(D//2)**.5).softmax(-1)
        ctx=(a@v).transpose(1,2).reshape(len(x),4,D)
        u=m.ln2(r+m.mods['o'](ctx)); g=F.gelu(m.mods['up'](u))
        for i,(site,inp) in enumerate(zip(SITES,(z,z,z,ctx,u,g))):
            clean=m.mods[site](inp)
            # Emulate local paired forward hooks on a common clean input.
            edited=F.linear(inp,m.mods[site].weight+d[site])
            nums[i]+=float((edited-clean).square().sum())
            dens[i]+=float(clean.square().sum())
            spans[i].append(inp.reshape(-1,D))
    ratio=np.sqrt(nums/np.maximum(dens,1e-24))
    ranks=[int(torch.linalg.matrix_rank(torch.cat(z).double(),rtol=1e-6)) for z in spans]
    return ratio.tolist(),ranks

def metrics(y,p):
    y=np.asarray(y,dtype=bool); p=np.asarray(p,dtype=bool)
    tp=(y&p).sum(0); fp=(~y&p).sum(0); fn=(y&~p).sum(0)
    inter=(y&p).sum(1); union=(y|p).sum(1)
    quotient=lambda a:np.stack([a[:,list(g)].any(1) for g in GROUPS],1)
    return {'n':len(y),'exact':int((y==p).all(1).sum()),
        'bit_accuracy':float((y==p).mean()),
        'macro_f1':float(np.mean(2*tp/np.maximum(2*tp+fp+fn,1))),
        'jaccard':float(np.mean(np.where(union>0,inter/np.maximum(union,1),1.))),
        'group_exact':int((quotient(y)==quotient(p)).all(1).sum()),
        'tp':tp.tolist(),'fp':fp.tolist(),'fn':fn.tolist()}

def predictions(train,test,view):
    x=np.array([r['views'][view] for r in train])
    z=np.array([r['views'][view] for r in test])
    y=np.array([r['support'] for r in train])
    mu=x.mean(0); sd=x.std(0).clip(1e-6)
    x=np.c_[(x-mu)/sd,np.ones(len(x))]
    z=np.c_[(z-mu)/sd,np.ones(len(z))]
    reg=RIDGE*np.eye(x.shape[1]); reg[-1,-1]=0.
    pred=z@np.linalg.solve(x.T@x+reg,x.T@y)
    return pred>=.5

def audit(rows):
    folds={
      'checkpoint':[(str(s),lambda r,s=s:r['seed']!=s,lambda r,s=s:r['seed']==s) for s in SEEDS],
      'joint_support':[(f'{s}:{g}',lambda r,s=s,g=g:r['seed']!=s and r['support_group']!=g,
                    lambda r,s=s,g=g:r['seed']==s and r['support_group']==g) for s in SEEDS for g in range(5)],
      'joint_coordinates':[(f'{s}:{k}',lambda r,s=s,k=k:r['seed']!=s and r['k']!=k,
                    lambda r,s=s,k=k:r['seed']==s and r['k']==k) for s in SEEDS for k in KS]}
    out={}
    for name,fs in folds.items():
        data={v:{'truth':[],'pred':[],'kind':[]} for v in (*VIEWS,'prior','local')}
        fold_results={}
        for fid,tr,te in fs:
            a=[r for r in rows if tr(r)]; b=[r for r in rows if te(r)]
            assert not set(r['pair'] for r in a)&set(r['pair'] for r in b)
            assert a and b
            y=np.array([r['support'] for r in b])
            prior=np.array([r['support'] for r in a]).mean(0)>=.5
            preds={v:predictions(a,b,v) for v in VIEWS}
            preds['prior']=np.broadcast_to(prior,y.shape)
            preds['local']=np.asarray([r['local'] for r in b])>1e-6
            fold_results[fid]={v:metrics(y,p) for v,p in preds.items()}
            for v,p in preds.items():
                data[v]['truth'].extend(y.tolist()); data[v]['pred'].extend(p.tolist())
                data[v]['kind'].extend(r['kind'] for r in b)
        totals={}
        for v,z in data.items():
            y=np.array(z['truth']); p=np.array(z['pred']); kind=np.array(z['kind'])
            assert len(y)==len(rows)
            totals[v]={'all':metrics(y,p)}
            for k in ('edit','sham'):
                mask=kind==k; totals[v][k]=metrics(y[mask],p[mask])
        out[name]={'total':totals,'folds':fold_results}
    return out

def main():
    start=time.monotonic()
    pre,tr,probe,val=split(); x,s=(z[:48] for z in probe)
    rows=[]; models=[]
    # Shared root recipe from LT-02, new base seeds and independent edit seeds.
    # All support patterns occur once per k and checkpoint; paired controls kept together.
    for seed in SEEDS:
        m=base(seed,*pre)
        with torch.no_grad():
            clean=m(x,s,trace=True); accuracy=acc(m(*val),label(*val))
        assert accuracy>=.85
        models.append({'seed':seed,'sha':fingerprint(m),'accuracy':accuracy})
        for j,support in enumerate(SUPPORTS):
            for k in KS:
                es=seed*100000+j*100+k
                c=int(np.random.default_rng(es).integers(3))
                d=fit_shared(m,*tr,c,support,k,es)
                for kind,z in [('edit',d),('sham',sham(d,es+1234))]:
                    actual,doses=truth(m,z)
                    local,span=local_transfer(m,x,s,z)
                    views=observe(m,x,s,z,clean)
                    v=verify(m,*val,z)
                    rows.append({'pair':f'{seed}:{j}:{k}','seed':seed,'k':k,
                      'support_group':j%5,'planned_support':support,'support':actual,
                      'doses':doses,'kind':kind,'views':views,'local':local,'input_span_ranks':span,
                      'behavior_target':c,'behavior_label':v['measured_label'],
                      'candidate_gains':v['candidate_gains']})
    assert len(rows)==len(SEEDS)*len(KS)*len(SUPPORTS)*2
    return {'scope':'distributed shared SVD-coordinate supervised edits; engineering only; local cooperative hooks are a positive control; quotient-group accuracy is descriptive, not proof of unique identifiability',
      'sites':SITES,'groups':GROUPS,'supports':SUPPORTS,'models':models,'rows':rows,'audits':audit(rows),'seconds':time.monotonic()-start}
if __name__=='__main__': print(json.dumps(main(),indent=2,allow_nan=False))
