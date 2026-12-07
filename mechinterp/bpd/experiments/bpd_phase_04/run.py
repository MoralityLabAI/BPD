"""PHASE-04 CPU: precision diagnostics and equal-dose signed-axis policies."""
import os, sys, json, time, hashlib, resource, copy
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
SRC=HERE.parent/'bpd_phase_02'/'routing_extension'
os.chdir(SRC);sys.path.insert(0,str(SRC))
from run import Loop, roots, infer, effect, N,H,D,T,P
import torch
C=json.loads((HERE/'protocol.json').read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def unit(x):return x/np.linalg.norm(x,axis=1,keepdims=True)
def terminal(m,a,h):
    k=m.key(m.emb.weight);v=m.val(m.emb(a))
    for _ in range(T-D):
        w=(m.q(h)@k.T/H**.5).softmax(-1);z=(w[:,None,:]@v).squeeze(1)
        h=m.n1(.1*h+m.mix(z));h=m.n2(h+m.ff(h))
    return m.out(h)
def margin(m,r,h):
    z=terminal(m,r['a'],h);g=r['goal'];return z[torch.arange(len(g)),g]-torch.logsumexp(z.masked_fill(torch.nn.functional.one_hot(g,N).bool(),-torch.inf),1)
def mval(m,r,h,dtype):
    with torch.no_grad():return margin(m,r,torch.tensor(h,dtype=dtype)).numpy().astype(float)
def grad(m,r,h,dtype):
    x=torch.tensor(h,dtype=dtype,requires_grad=True);return torch.autograd.grad(margin(m,r,x).sum(),x)[0].numpy().astype(float)
def split(s):
    rs=[roots(s*1000000+i,n) for i,n in zip(C['offsets'],C['counts'])];old=set()
    for p in [SRC/f'traces_{s}.npz',SRC/'stress'/f'stress_{s}.npz',HERE.parent/'bpd_phase_03'/f'trace_{s}.npz']:
        with np.load(p) as a:
            for k in ('ids','fit_ids','dev_ids'):old.update(a[k])
    for i in range(P['steps']):old.update(roots(s*1000000+10000+i,P['batch'])['ids'])
    groups=[set(r['ids']) for r in rs];assert all(len(g)==n and not g&old for g,n in zip(groups,C['counts']));assert all(not g&h for i,g in enumerate(groups) for h in groups[i+1:]);return rs
def diagnostics(m,m64,r,h,axis,scale,dose):
    g32=grad(m,r,h,torch.float32)@axis;g64=grad(m64,r,h,torch.float64)@axis
    signal=np.abs(g64)>=C['signal_floor'];out=[]
    for eps in C['precision_steps']:
        row={'step_fraction':eps}
        for name,model,dt,g in [('fp32',m,torch.float32,g32),('fp64',m64,torch.float64,g64)]:
            e=eps*scale*axis;fd=(mval(model,r,h+e,dt)-mval(model,r,h-e,dt))/(2*eps*scale)
            row[name]={'absolute_rmse':float(np.sqrt(np.mean((fd-g)**2))),'relative_l2':float(np.linalg.norm(fd-g)/max(np.linalg.norm(g),1e-30)),'signal_sign_agreement':float(np.mean(np.sign(fd[signal])==np.sign(g64[signal]))) if signal.any() else None}
        out.append(row)
    actual=mval(m64,r,h+dose*axis,torch.float64)-mval(m64,r,h,torch.float64);pred=dose*g64
    return {'signal_count':int(signal.sum()),'n':len(h),'gradient32_64_relative_l2':float(np.linalg.norm(g32-g64)/max(np.linalg.norm(g64),1e-30)),'gradient64_median_abs':float(np.median(np.abs(g64))),'sweep':out,'full_dose_abs_rmse':float(np.sqrt(np.mean((actual-pred)**2))),'full_dose_sign_agreement':float(np.mean(np.sign(actual)==np.sign(pred))),'full_dose_signal_sign_agreement':float(np.mean(np.sign(actual[signal])==np.sign(pred[signal]))) if signal.any() else None}
def trial(s):
    path=SRC/f'checkpoint_{s}.pt';m=Loop();m.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'));m.eval().requires_grad_(False);m64=copy.deepcopy(m).double();f,d,r=split(s);rng=np.random.default_rng(s+81000)
    clean=[infer(m,q) for q in (f,d,r)];cf,cd,cr=[x[0][:,D-1] for x in clean];goal=r['goal'].numpy();clean_ok=clean[2][3][:,-1]==goal;assert clean_ok.all()
    mu=cf.mean(0);scale=float(np.median(np.linalg.norm(cf-mu,axis=1)));dose=scale*C['dose_fraction'];axes=np.linalg.svd(cf-mu,full_matrices=False)[2][:C['rank']];bank=np.concatenate([axes,-axes])*dose;assert np.allclose(np.linalg.norm(bank,axis=1),dose);noise=[unit(rng.normal(size=x.shape)) for x in (cf,cd,cr)];perm=rng.permutation(len(cr));random=rng.integers(len(bank),size=len(cr));rows=[];archive={'ids':np.array(r['ids']),'fit_ids':np.array(f['ids']),'dev_ids':np.array(d['ids']),'goal':goal,'graph':r['a'].numpy(),'start':r['start'].numpy(),'bank':bank,'clean_pred':clean[2][3][:,-1]}
    def features(h):return np.c_[np.ones(len(h)),(h-mu)/scale]
    def fit(x,y):return np.linalg.solve(x.T@x+C['ridge']*len(x)*np.eye(x.shape[1]),x.T@y)
    for frac in C['noise']:
        fn,dn,rn=[n*frac*scale for n in noise];states=[infer(m,q,edit=torch.tensor(n,dtype=torch.float32)) for q,n in zip((f,d,r),(fn,dn,rn))];of,od,orr=[x[0][:,D-1] for x in states];base=states[2][3][:,-1]==goal
        with torch.no_grad():assert np.array_equal(terminal(m,r['a'],torch.tensor(orr,dtype=torch.float32)).argmax(1).numpy(),states[2][3][:,-1])
        x=features(of);base_margin=mval(m64,f,of,torch.float64);secants=np.stack([mval(m64,f,of+e,torch.float64)-base_margin for e in bank],axis=1);linear=grad(m64,f,of,torch.float64)@bank.T;denoise=(cf-of)@bank.T
        models={k:fit(x,y) for k,y in [('secant',secants),('gradient',linear),('denoise',denoise)]}
        def policy(h):
            scores={k:features(h)@v for k,v in models.items()};idx={k:v.argmax(1) for k,v in scores.items()};idx['random']=random;idx['shuffle']=idx['secant'][perm];out={k:bank[v] for k,v in idx.items()};out['gated']=out['secant']*(scores['secant'].max(1)>=C['abstain_margin'])[:,None];return out
        es=policy(orr);cs=policy(cr);es['oracle_matched']=-unit(rn)*dose;es['undo']=-rn
        # Privileged readout oracle is computed after policies are frozen; bank ceiling only.
        preds_bank=np.stack([infer(m,r,edit=torch.tensor(rn+e,dtype=torch.float32))[3][:,-1] for e in bank]);good=preds_bank==goal[None,:];pick=good.argmax(0);es['bank_oracle']=bank[pick]
        ef={};safety={};preds={};cp={}
        for k,e in es.items():
            p=infer(m,r,edit=torch.tensor(rn+e,dtype=torch.float32))[3][:,-1];preds[k]=p;ef[k]=effect(base,p==goal)
        for k,e in cs.items():
            p=infer(m,r,edit=torch.tensor(e,dtype=torch.float32))[3][:,-1];cp[k]=p;safety[k]=effect(clean_ok,p==goal)
        assert np.array_equal(preds['undo'],goal);assert np.array_equal(preds['bank_oracle']==goal,good.any(0));errs=[np.max(np.abs(np.linalg.norm(e,axis=1)-dose)) for k,e in es.items() if k not in ('gated','undo')];assert max(errs)<1e-8
        dg=diagnostics(m,m64,d,od,axes[0],scale,dose);row=dict(seed=s,checkpoint_sha256=sha(path),noise_fraction=frac,n=len(base),baseline=int(base.sum()),eligible=bool(.1<=base.mean()<=.95 and clean[2][2][:,:D].mean()>=.8),clean_shallow=float(clean[2][2][:,:D].mean()),dose=dose,noise_l2=frac*scale,max_dose_error=float(max(errs)),gated_coverage=float(np.mean(np.linalg.norm(es['gated'],axis=1)>0)),diagnostics=dg,edits=ef,clean_safety=safety);rows.append(row)
        t=str(frac);archive.update({t+'_noise':rn,t+'_base':states[2][3][:,-1],t+'_bank_pred':preds_bank,**{t+'_edit_'+k:e for k,e in es.items()},**{t+'_pred_'+k:p for k,p in preds.items()},**{t+'_clean_edit_'+k:e for k,e in cs.items()},**{t+'_clean_pred_'+k:p for k,p in cp.items()}})
    np.savez_compressed(HERE/f'trace_{s}.npz',**archive);return rows
if __name__=='__main__':
    start=time.perf_counter();rows=[r for s in C['seeds'] for r in trial(s)];out=dict(protocol_sha256=sha(HERE/'protocol.json'),results=rows,wall_seconds=time.perf_counter()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,verdict='REDESIGN_OR_PILOT_ONLY');(HERE/'receipts.json').write_text(json.dumps(out,indent=2)+'\n')
