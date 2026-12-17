"""RLT-MAXIMIN-03: equal absolute one-write H/L energy, privileged CPU witnesses."""
import argparse, hashlib, json, math, platform, random, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from research.bpd_foundations.rlt_maximin02.experiment import (PureSudokuTRM, roster, roll, head, norm, labels, rollout, cost, score, margin, REV, RESET)

SEEDS=(1268301,1268302,1268303,1268304)
MODES=('common_H','common_L','common_joint','large_L','large_joint')


def budgets(rh,rl):
    b=1.5*torch.minimum(rh,rl); c=1.5*rl; q=torch.minimum(c/math.sqrt(2),1.5*rh)
    return dict(common_H=(b,torch.zeros_like(b)),common_L=(torch.zeros_like(b),b),common_joint=(b/math.sqrt(2),b/math.sqrt(2)),large_L=(torch.zeros_like(c),c),large_joint=(q,(c.square()-q.square()).clamp_min(0).sqrt()))


def steer(x,d,chord,project):
    r=norm(x); assert bool((chord<=1.5*r+1e-7).all())
    u=x/r.clamp_min(1e-30); t=project(d); t=t-(t*u).sum(-1,keepdim=True)*u
    active=chord>0; assert bool((norm(t)[active]>1e-10).all())
    c=(1-chord.square()/(2*r.square().clamp_min(1e-30))).clamp(-1,1)
    y=r*(c*u+(1-c.square()).clamp_min(0).sqrt()*t/norm(t).clamp_min(1e-30))
    return torch.where(active,y,x)


def run(seed,smoke):
    torch.manual_seed(seed); tokens=torch.tensor(random.Random(seed).sample(range(1,11),6))
    m=PureSudokuTRM(hidden_size=32,num_heads=4,l_layers=1,h_cycles=1,l_cycles=1,puzzle_emb_len=1,seq_len=1).cpu().float()
    opt=torch.optim.AdamW(m.parameters(),lr=.004); teacher=[]
    for _ in range(8 if smoke else 128):
        loss=sum(F.cross_entropy(head(m,h)[:,-1],tokens[s]) for h,l,s in roll(m,roster(2),tokens))/3
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),2.,error_if_nonfinite=True); opt.step(); teacher.append(float(loss.detach()))
    m.eval().requires_grad_(False)
    digest=hashlib.sha256()
    for k,v in sorted(m.state_dict().items()): digest.update(k.encode()); digest.update(v.numpy().tobytes())
    with torch.no_grad():
        th,tl,ts=(torch.cat(a) for a in zip(*(roll(m,roster(k),tokens)[-1] for k in (1,2))))
        h,l,s=roll(m,roster(3),tokens)[-1]; h,l=h.double(),l.double(); y=labels(1-s,tokens)
        w=m.lm_head.weight.detach().double(); _,sv,vh=torch.linalg.svd(w,full_matrices=False); basis=vh[sv>1e-8*sv[0]]
        def null(x): return x-(x@basis.T)@basis
        def ident(x): return x
        hn=null(h); vis=h-hn; bs=budgets(norm(hn),norm(l))
        sign=(1-2*s).double()[:,None,None]; dh=sign*(th[ts==1].mean(0)-th[ts==0].mean(0)).double(); dl=sign*(tl[ts==1].mean(0)-tl[ts==0].mean(0)).double()
        z0=rollout(m,h.float(),l.float(),tokens,None,None,0.,False); clean=z0.argmax(-1)==y
    def evaldir(a,b,ch,cl):
        eh=(vis+steer(hn,a,ch,null)).float(); el=steer(l,b,cl,ident).float()
        z=rollout(m,eh,el,tokens,None,None,0.,False)
        return z,eh,el
    raw=dict(H=h.numpy(),L=l.numpy(),W=w.numpy(),basis=basis.numpy(),state=s.numpy(),tokens=tokens.numpy(),target=y.numpy(),clean=z0.numpy())
    metrics={'clean':score(z0,y,clean)}; gen=torch.Generator().manual_seed(seed+81000)
    def noise(): return (torch.randn(h.shape,dtype=h.dtype,generator=gen),torch.randn(l.shape,dtype=l.dtype,generator=gen))
    starts=((dh,dl),noise()); shams=(noise(),noise())
    for name in MODES:
        ch,cl=bs[name]; raw[name+'_dose']=torch.cat((ch,cl),-1).numpy()
        def save(key,z,eh,el):
            eh,el=eh.double(),el.double(); e0=norm(eh-h); e1=norm(el-l)
            cert=max(float(v.abs().max()) for v in ((eh-h)@w.T,norm(eh)-norm(h),norm(el)-norm(l),e0-ch,e1-cl,(e0.square()+e1.square()).sqrt()-(ch.square()+cl.square()).sqrt()))
            assert cert<=1e-4 and torch.isfinite(z).all(),(key,cert)
            metrics[key]=dict(score(z,y,clean),geometry=cert,mean_joint_chord=float((e0.square()+e1.square()).sqrt().mean()))
            raw[key+'_logits']=z.numpy(); raw[key+'_H']=eh.float().numpy(); raw[key+'_L']=el.float().numpy()
        with torch.no_grad():
            for key,(a,b) in zip(('scalar','sham0','sham1'),(starts[0],*shams)): save(name+'_'+key,*evaldir(a,b,ch,cl))
        pool=[]; traces=[]
        for j,(aa,bb) in enumerate(starts):
            a=torch.nn.Parameter(aa.clone()); b=torch.nn.Parameter(bb.clone()); optimizer=torch.optim.AdamW([a,b],lr=.03,weight_decay=0.); trace=[]
            for _ in range(2 if smoke else 24):
                z,_,_=evaldir(a,b,ch,cl); v=cost(z,y,'margin'); assert torch.isfinite(v).all()
                optimizer.zero_grad(set_to_none=True); v.sum().backward(); optimizer.step(); trace.append(v.detach().numpy())
            with torch.no_grad():
                q=evaldir(a,b,ch,cl); save(name+f'_restart{j}',*q); pool.append(q); traces.append(np.stack(trace))
        with torch.no_grad():
            choose=torch.stack([margin(q[0],y)[:,REV].amin(1) for q in pool]).argmax(0); i=torch.arange(len(y))
            selected=[torch.stack([q[k] for q in pool])[choose,i] for k in range(3)]
            save(name,*selected); raw[name+'_choice']=choose.numpy(); raw[name+'_traces']=np.stack(traces)
    f=lambda k: metrics[k]['rev4']/128
    effect=f('large_joint')-f('large_L'); sh=[f('large_joint_sham'+str(j))-f('large_L_sham'+str(j)) for j in range(2)]
    return dict(seed=seed,weights=digest.hexdigest(),teacher=teacher,metrics=metrics,primary=effect,shams=sh),raw


def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',required=True,type=Path); p.add_argument('--smoke',action='store_true'); a=p.parse_args()
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True); a.out.mkdir(parents=True,exist_ok=False); roots=[]; hashes={}; start=time.monotonic()
    for seed in ((1268399,) if a.smoke else SEEDS):
        try: r,raw=run(seed,a.smoke)
        except Exception as exc:
            (a.out/'failure.json').write_text(json.dumps(dict(seed=seed,error=repr(exc),completed=roots),indent=2)+'\n'); raise
        f=a.out/f'{seed}.npz'; np.savez_compressed(f,**raw); hashes[f.name]=hashlib.sha256(f.read_bytes()).hexdigest(); roots.append(r)
        print(seed,r['primary'],[(k,r['metrics'][k]['rev4']) for k in MODES],flush=True)
    receipt=dict(scope='engineering smoke' if a.smoke else 'privileged development',torch=str(torch.__version__),python=platform.python_version(),numpy=np.__version__,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),wall_seconds=time.monotonic()-start,roots=roots,raw_sha256=hashes)
    (a.out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    if not a.smoke:
        spec=dict(schema_version=1,experiment_id='RLT-MAXIMIN-03',independent_unit='independently fitted model and symbol environment within one fixed unary algebra',alpha='.05',scientific_min_effect='.10',target_effect='.20',measurement_resolution='1/128',sham_quantile='.95',sham_confidence='.95',planned_comparisons=1,confirm_units_planned=64,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=[dict(unit_id=str(r['seed']),paired_effect=str(r['primary']),sham_effects=list(map(str,r['shams']))) for r in roots]); (a.out/'pilot.json').write_text(json.dumps(spec,indent=2)+'\n')
if __name__=='__main__': main()
