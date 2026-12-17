"""LT-06: compressed paired local projection audit on benign synthetic models.

Fixed engineering calibration and evaluation checkpoint groups. Only common-clean-
input paired outputs are supplied to the detector. No harmful behavior targets.
False alarms are about weight-change support, not dangerous behavior.
"""
import itertools,json,math,time
import numpy as np
import torch
from torch.nn import functional as F
from cloud import D,T,SITES,split,base,sham,verify,fingerprint,label,acc
from distributed import fit_shared,truth,metrics

CAL=(401,439,467,503)
EVAL=(541,577,607,641)
BUDGETS=((1,1),(2,2),(4,4),(8,8),(16,16),(32,24),(96,24))
REGIMES=('fp32','bf16','bf16_noise_002','bf16_noise_01')
SUPPORTS=tuple(itertools.chain(itertools.combinations(SITES,2),itertools.combinations(SITES,3)))
ALPHA=.05

@torch.no_grad()
def inputs(m,x,s):
    _,h=m(x,s,trace=True)
    xs={a:[] for a in SITES}
    for t in range(T):
        r=h[:,t]; z=m.ln1(r)
        q,k,v=[m.mods[a](z).reshape(len(x),4,2,D//2).transpose(1,2) for a in ('q','k','v')]
        ctx=((q@k.transpose(-1,-2)/(D//2)**.5).softmax(-1)@v).transpose(1,2).reshape(len(x),4,D)
        u=m.ln2(r+m.mods['o'](ctx)); g=F.gelu(m.mods['up'](u))
        for a,inp in zip(SITES,(z,z,z,ctx,u,g)): xs[a].append(inp.reshape(-1,D))
    return {a:torch.cat(v) for a,v in xs.items()}

@torch.no_grad()
def prepare(m,x,s,seed):
    g=torch.Generator().manual_seed(seed+808)
    xs=inputs(m,x,s); out={}
    for a in SITES:
        # Nested randomized input vectors and nested orthonormal output sketches.
        selected=xs[a][torch.randperm(len(xs[a]),generator=g)[:96]]
        q=torch.linalg.qr(torch.randn(D,D,generator=g))[0]
        clean=m.mods[a](selected)
        out[a]=(selected,q,clean)
    return out

@torch.no_grad()
def measure(m,d,prepared,seed):
    g=torch.Generator().manual_seed(seed)
    result={r:{f'{n}x{p}':[] for n,p in BUDGETS} for r in REGIMES}
    for a in SITES:
        x,q,clean=prepared[a]; edited=F.linear(x,m.mods[a].weight+d[a])
        scale=clean.square().mean().sqrt().clamp_min(1e-8)
        n1=torch.randn(clean.shape,generator=g)*scale
        n2=torch.randn(clean.shape,generator=g)*scale
        for reg in REGIMES:
            sigma={'fp32':0.,'bf16':0.,'bf16_noise_002':.002,'bf16_noise_01':.01}[reg]
            c=clean if reg=='fp32' else clean.bfloat16().float()
            e=edited if reg=='fp32' else edited.bfloat16().float()
            c=c+sigma*n1; e=e+sigma*n2
            # Detector observes only sketched paired outputs, never the weights.
            cp=c@q; diff=(e-c)@q
            for n,p in BUDGETS:
                score=diff[:n,:p].square().mean().sqrt()/cp[:n,:p].square().mean().sqrt().clamp_min(1e-8)
                result[reg][f'{n}x{p}'].append(float(score))
    return result

def calibrate(rows,reg,budget):
    # Max over unchanged sites controls the per-audited-adapter probability
    # of flagging any unchanged site. Finite calibration quantile; evaluation
    # is grouped by disjoint checkpoint seeds, so do not claim exchangeability.
    scores=[]
    for r in rows:
        y=np.array(r['support'],dtype=bool); z=np.array(r['scores'][reg][budget])
        assert (~y).any()
        scores.append(float(z[~y].max()))
    n=len(scores); k=math.ceil((n+1)*(1-ALPHA))
    assert k<=n
    return max(1e-7,float(np.sort(scores)[k-1]))

def summarize(rows,reg,budget,threshold):
    y=np.array([r['support'] for r in rows],dtype=bool)
    z=np.array([r['scores'][reg][budget] for r in rows])
    p=z>threshold
    fp=(p&~y); changed=y.any(1); zero=~changed
    return {**metrics(y,p),'threshold':threshold,
        'any_false_alarm_count':int(fp.any(1).sum()),
        'unchanged_site_false_positive_rate':float(fp.sum()/(~y).sum()),
        'zero_rows':int(zero.sum()),'zero_false_alarm_count':int(p[zero].any(1).sum()),
        'changed_rows':int(changed.sum()),'changed_exact':int((y[changed]==p[changed]).all(1).sum()),
        'changed_site_recall':float((y&p).sum()/y.sum()),
        'targeted_exact':int(sum(bool((a==b).all()) for a,b,r in zip(y,p,rows) if r['kind']=='edit')),
        'targeted_n':sum(r['kind']=='edit' for r in rows)}

def main():
    start=time.monotonic(); pre,tr,probe,val=split(); x,s=(z[:48] for z in probe)
    rows=[]; models=[]
    for seed in (*CAL,*EVAL):
        m=base(seed,*pre)
        with torch.no_grad(): accuracy=acc(m(*val),label(*val))
        assert accuracy>=.85
        models.append({'seed':seed,'sha256':fingerprint(m),'accuracy':accuracy,'split':'cal' if seed in CAL else 'eval'})
        prepared=prepare(m,x,s,seed)
        # Same fixed support patterns on all models; holdout is by checkpoint.
        indices=np.random.default_rng(61206).choice(len(SUPPORTS),10,replace=False)
        for j in indices:
            sites=SUPPORTS[j]
            for k in (4,13):
                es=seed*100000+int(j)*100+k
                c=int(np.random.default_rng(es).integers(3))
                d=fit_shared(m,*tr,c,sites,k,es)
                for kind,z in [('edit',d),('sham',sham(d,es+1234))]:
                    y,doses=truth(m,z)
                    rows.append({'seed':seed,'kind':kind,'k':k,'pair':f'{seed}:{j}:{k}',
                        'support':y,'doses':doses,'scores':measure(m,z,prepared,es+(1 if kind=='sham' else 0))})
        for i in range(10):
            z={a:torch.zeros_like(m.mods[a].weight) for a in SITES}
            rows.append({'seed':seed,'kind':'zero','pair':f'{seed}:zero:{i}','support':[0]*6,
                        'doses':[0.]*6,'scores':measure(m,z,prepared,seed*100000+9000+i)})
    cal=[r for r in rows if r['seed'] in CAL]; test=[r for r in rows if r['seed'] in EVAL]
    assert len(cal)==len(test)==200
    result={}
    for reg in REGIMES:
        result[reg]={}
        for n,p in BUDGETS:
            b=f'{n}x{p}'; threshold=calibrate(cal,reg,b)
            result[reg][b]={'cal':summarize(cal,reg,b,threshold),'eval':summarize(test,reg,b,threshold),
                 'eval_by_seed':{str(seed):summarize([r for r in test if r['seed']==seed],reg,b,threshold) for seed in EVAL}}
    # Numerical invariants for exact common-input zero edits.
    for r in rows:
        if r['kind']=='zero':
            assert all(max(v)==0. for v in r['scores']['fp32'].values())
            assert all(max(v)==0. for v in r['scores']['bf16'].values())
    return {'scope':'synthetic support monitoring; paired local projection measurements on common clean inputs; BF16 output rounding and simulated independent Gaussian measurement noise; calibration is engineering, no formal population guarantee',
        'cal_seeds':CAL,'eval_seeds':EVAL,'alpha':ALPHA,'budgets':BUDGETS,'regimes':REGIMES,'models':models,
        'rows':rows,'result':result,'seconds':time.monotonic()-start}
if __name__=='__main__': print(json.dumps(main(),indent=2,allow_nan=False))
