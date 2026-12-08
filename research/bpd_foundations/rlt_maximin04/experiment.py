"""RLT-MAXIMIN-04: adaptive one-write H/L allocation at fixed absolute chord."""
import argparse, hashlib, json, math, platform, random, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from research.bpd_foundations.rlt_maximin02.experiment import PureSudokuTRM, roster, roll, head, norm, labels, rollout, cost, score, margin, REV

SEEDS=tuple(range(1268401,1268405)); MODES=('L_only','fixed','adaptive','allocation_only')

def allocation(rh,rl,t):
    B=1.5*rl
    theta_max=torch.asin((rh/rl.clamp_min(1e-30)).clamp(0,1))
    theta=t*theta_max
    return B*theta.sin(),B*theta.cos()

def fixed_fraction(rh,rl):
    limit=torch.asin((rh/rl.clamp_min(1e-30)).clamp(0,1))
    return torch.where(limit>0,limit.clamp_max(math.pi/4)/limit.clamp_min(1e-30),0.)

def steer(x,d,c,project):
    r=norm(x); u=x/r.clamp_min(1e-30); t=project(d); t=t-(t*u).sum(-1,keepdim=True)*u
    assert bool((c<=1.5*r+1e-7).all()) and bool((norm(t)[c>1e-10]>1e-10).all())
    a=c/r.clamp_min(1e-30)
    # Smooth at zero chord; the usual sqrt(1-cos^2) has singular derivative there.
    return (1-a.square()/2)*x+c*(1-a.square()/4).clamp_min(0).sqrt()*t/norm(t).clamp_min(1e-30)

def run(seed,smoke):
    torch.manual_seed(seed); tokens=torch.tensor(random.Random(seed).sample(range(1,11),6))
    m=PureSudokuTRM(hidden_size=32,num_heads=4,l_layers=1,h_cycles=1,l_cycles=1,puzzle_emb_len=1,seq_len=1).cpu().float()
    opt=torch.optim.AdamW(m.parameters(),lr=.004); teacher=[]
    for _ in range(8 if smoke else 128):
        loss=sum(F.cross_entropy(head(m,h)[:,-1],tokens[s]) for h,l,s in roll(m,roster(2),tokens))/3
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),2.,error_if_nonfinite=True); opt.step(); teacher.append(float(loss.detach()))
    m.eval().requires_grad_(False); digest=hashlib.sha256()
    for k,v in sorted(m.state_dict().items()): digest.update(k.encode()); digest.update(v.numpy().tobytes())
    with torch.no_grad():
        th,tl,ts=(torch.cat(a) for a in zip(*(roll(m,roster(k),tokens)[-1] for k in (1,2))))
        h,l,s=roll(m,roster(3),tokens)[-1]; h,l=h.double(),l.double(); y=labels(1-s,tokens)
        w=m.lm_head.weight.detach().double(); _,sv,vh=torch.linalg.svd(w,full_matrices=False); Q=vh[sv>1e-8*sv[0]]
        def null(x): return x-(x@Q.T)@Q
        hn=null(h); vis=h-hn; rh,rl=norm(hn),norm(l); B=1.5*rl; t0=fixed_fraction(rh,rl)
        sign=(1-2*s).double()[:,None,None]; dh=sign*(th[ts==1].mean(0)-th[ts==0].mean(0)).double(); dl=sign*(tl[ts==1].mean(0)-tl[ts==0].mean(0)).double()
        z0=rollout(m,h.float(),l.float(),tokens,None,None,0.,False); clean=z0.argmax(-1)==y
    def evaluate(a,b,t):
        ch,cl=allocation(rh,rl,t); eh=(vis+steer(hn,a,ch,null)).float(); el=steer(l,b,cl,lambda x:x).float()
        return rollout(m,eh,el,tokens,None,None,0.,False),eh,el,t.detach().clone()
    raw=dict(H=h.numpy(),L=l.numpy(),W=w.numpy(),basis=Q.numpy(),state=s.numpy(),tokens=tokens.numpy(),target=y.numpy(),clean=z0.numpy(),fixed_fraction=t0.numpy())
    metrics={'clean':score(z0,y,clean)}; gen=torch.Generator().manual_seed(seed+82000)
    def noise(): return torch.randn(h.shape,dtype=h.dtype,generator=gen),torch.randn(l.shape,dtype=l.dtype,generator=gen)
    starts=((dh,dl),noise()); shams=(noise(),noise()); selected={}
    def save(key,z,eh,el,t):
        ch,cl=allocation(rh,rl,t); a,b=eh.double(),el.double(); e0,e1=norm(a-h),norm(b-l)
        cert=max(float(v.abs().max()) for v in ((a-h)@w.T,norm(a)-norm(h),norm(b)-norm(l),e0-ch,e1-cl,(e0.square()+e1.square()).sqrt()-B))
        assert cert<=1e-4 and torch.isfinite(z).all() and bool(((t>=0)&(t<=1)).all()),(key,cert)
        metrics[key]=dict(score(z,y,clean),geometry=cert,H_energy=float((ch.square()/B.square().clamp_min(1e-30)).mean()))
        for k,v in zip(('logits','H','L','t'),(z,eh,el,t)): raw[key+'_'+k]=v.detach().numpy()
    for mode in MODES:
        pool=[]; traces=[]
        for j,(aa,bb) in enumerate(starts):
            a=torch.nn.Parameter(aa.clone(),requires_grad=mode!='allocation_only'); b=torch.nn.Parameter(bb.clone(),requires_grad=mode!='allocation_only')
            t=torch.nn.Parameter((torch.zeros_like(t0) if mode=='L_only' else t0).clone(),requires_grad=mode in ('adaptive','allocation_only'))
            opt=torch.optim.AdamW([p for p in (a,b,t) if p.requires_grad],lr=.03,weight_decay=0.); trace=[]
            for _ in range(2 if smoke else 24):
                z,_,_,_=evaluate(a,b,t); loss=cost(z,y,'margin'); assert torch.isfinite(loss).all()
                opt.zero_grad(set_to_none=True); loss.sum().backward(); opt.step()
                with torch.no_grad(): t.clamp_(0,1)
                trace.append(loss.detach().numpy())
            with torch.no_grad():
                q=evaluate(a,b,t); save(mode+f'_restart{j}',*q); pool.append(q); traces.append(np.stack(trace))
        with torch.no_grad():
            choose=torch.stack([margin(q[0],y)[:,REV].amin(1) for q in pool]).argmax(0); i=torch.arange(len(y))
            q=tuple(torch.stack([p[k] for p in pool])[choose,i] for k in range(4)); save(mode,*q); selected[mode]=q[3]
            raw[mode+'_choice']=choose.numpy(); raw[mode+'_traces']=np.stack(traces)
    with torch.no_grad():
        for mode in ('fixed','adaptive'):
            for j,(a,b) in enumerate(shams): save(mode+f'_sham{j}',*evaluate(a,b,selected[mode]))
    f=lambda k:metrics[k]['rev4']/128
    return dict(seed=seed,weight_sha256=digest.hexdigest(),teacher=teacher,metrics=metrics,primary=f('adaptive')-f('fixed'),shams=[f(f'adaptive_sham{j}')-f(f'fixed_sham{j}') for j in range(2)]),raw

def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',required=True,type=Path); p.add_argument('--smoke',action='store_true'); a=p.parse_args()
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True); a.out.mkdir(parents=True,exist_ok=False); roots=[]; hashes={}; start=time.monotonic()
    for seed in ((1268499,) if a.smoke else SEEDS):
        try: r,z=run(seed,a.smoke)
        except Exception as exc:
            (a.out/'failure.json').write_text(json.dumps(dict(seed=seed,error=repr(exc),completed=roots),indent=2)+'\n'); raise
        f=a.out/f'{seed}.npz'; np.savez_compressed(f,**z); hashes[f.name]=hashlib.sha256(f.read_bytes()).hexdigest(); roots.append(r)
        print(seed,r['primary'],[(k,r['metrics'][k]['rev4']) for k in MODES],flush=True)
    receipt=dict(scope='engineering smoke' if a.smoke else 'privileged development',torch=str(torch.__version__),python=platform.python_version(),numpy=np.__version__,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),wall_seconds=time.monotonic()-start,roots=roots,raw_sha256=hashes)
    (a.out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    if not a.smoke:
        spec=dict(schema_version=1,experiment_id='RLT-MAXIMIN-04',independent_unit='independently fitted model and symbol environment within one fixed unary algebra',alpha='.05',scientific_min_effect='.10',target_effect='.20',measurement_resolution='1/128',sham_quantile='.95',sham_confidence='.95',planned_comparisons=1,confirm_units_planned=64,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=[dict(unit_id=str(r['seed']),paired_effect=str(r['primary']),sham_effects=list(map(str,r['shams']))) for r in roots]); (a.out/'pilot.json').write_text(json.dumps(spec,indent=2)+'\n')
if __name__=='__main__': main()
