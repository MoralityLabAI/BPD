"""Objective-conditioned rank-three transport. Reuse frozen PHASE-02b weights."""
import os, sys, json, hashlib, time, resource
from pathlib import Path
HERE=Path(__file__).resolve().parent
SRC=HERE.parent/'bpd_phase_02'/'routing_extension'
os.chdir(SRC); sys.path.insert(0,str(SRC))
from run import Loop, roots, infer, cov, spec, effect, N,H,D,T,P
import numpy as np
import torch
from scipy.linalg import eigh
C=json.loads((HERE/'protocol.json').read_text())
R=C['rank']; K=C['pca_dim']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def norm(v,d):
    n=np.linalg.norm(v,axis=1,keepdims=True); assert np.all(np.isfinite(n)&(n>0));return v/n*d
def continue_from(m,a,h):
    k=m.key(m.emb.weight); v=m.val(m.emb(a))
    for _ in range(T-D):
        w=(m.q(h)@k.T/H**.5).softmax(-1); z=(w[:,None,:]@v).squeeze(1)
        h=m.n1(.1*h+m.mix(z)); h=m.n2(h+m.ff(h))
    return m.out(h)
def margin(m,a,h,g):
    z=continue_from(m,a,h); idx=torch.arange(len(g)); rival=z.masked_fill(torch.nn.functional.one_hot(g,N).bool(),-torch.inf)
    return z[idx,g]-torch.logsumexp(rival,dim=1)
def gradients(m,r,h):
    x=torch.tensor(h,dtype=torch.float32,requires_grad=True)
    q=margin(m,r['a'],x,r['goal']); return torch.autograd.grad(q.sum(),x)[0].detach().numpy().astype(float)
def margins(m,r,h):
    with torch.no_grad():return margin(m,r['a'],torch.tensor(h,dtype=torch.float32),r['goal']).numpy().astype(float)
def basis(x):return np.linalg.svd(x,full_matrices=False)[2][:R].T
def design(h,mu,s):return np.c_[np.ones(len(h)),(h-mu)/s]
def fit(x,y):return np.linalg.solve(x.T@x+C['ridge']*len(x)*np.eye(x.shape[1]),x.T@y)
def read_checkpoint(seed):
    m=Loop(); path=SRC/f'checkpoint_{seed}.pt';m.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'));m.eval();m.requires_grad_(False);return m,sha(path)
def split(seed):
    f,d,r=[roots(seed*1000000+i,n) for i,n in zip(C['root_offsets'],C['root_counts'])]
    old=set();a=np.load(SRC/f'traces_{seed}.npz');b=np.load(SRC/'stress'/f'stress_{seed}.npz')
    for q in (a,b):
        for key in ('ids','fit_ids','dev_ids'):old.update(q[key])
    for step in range(P['steps']):old.update(roots(seed*1000000+10000+step,P['batch'])['ids'])
    groups=[set(x['ids']) for x in (f,d,r)];assert all(len(g)==n for g,n in zip(groups,C['root_counts']));assert all(not g&old for g in groups);assert all(not g&h for i,g in enumerate(groups) for h in groups[i+1:]);return f,d,r

def trial(seed):
    m,ck=read_checkpoint(seed); f,d,r=split(seed);rng=np.random.default_rng(seed+70000)
    clean=[infer(m,q) for q in (f,d,r)]; cf,cd,cr=[x[0][:,D-1] for x in clean]; clean_ok=clean[2][3][:,-1]==r['goal'].numpy();assert clean_ok.all()
    mu=cf.mean(0);scale=float(np.median(np.linalg.norm(cf-mu,axis=1)));dose=C['dose_fraction']*scale
    shallow=clean[0][0][:,:D].reshape(-1,H);mean=shallow.mean(0);V=np.linalg.svd(shallow-mean,full_matrices=False)[2][:K].T;B=cov((shallow-mean)@V)
    rand=np.linalg.qr(rng.normal(size=(H,R)))[0]; noises=[norm(rng.normal(size=x.shape),1) for x in (cf,cd,cr)];perm=rng.permutation(len(cr));result=[];arrays={'ids':np.array(r['ids']),'fit_ids':np.array(f['ids']),'dev_ids':np.array(d['ids']),'graph':r['a'].numpy(),'start':r['start'].numpy(),'goal':r['goal'].numpy(),'clean_pred':clean[2][3][:,-1]}
    for frac in C['noise_fractions']:
        fn,dn,rn=[x*frac*scale for x in noises];fh,dh,rh=[infer(m,q,edit=torch.tensor(n,dtype=torch.float32)) for q,n in zip((f,d,r),(fn,dn,rn))];of,od,orr=[x[0][:,D-1] for x in (fh,dh,rh)];goal=r['goal'].numpy();base=rh[3][:,-1]==goal
        # Validate the continuation implementation against unedited full-model predictions.
        with torch.no_grad():assert np.array_equal(continue_from(m,r['a'],torch.tensor(orr,dtype=torch.float32)).argmax(1).numpy(),rh[3][:,-1])
        g=gradients(m,f,of); U=basis(g); target=cf-of; W=basis(target); X=design(of,mu,scale); beta=fit(X,g); den=fit(X,target)
        Q=(dh[0][:,D:].reshape(-1,H)-mean)@V;vals,vecs,condition=spec(cov(Q),B);high=np.linalg.qr(V@vecs[:,-R:])[0][:,:R]
        def policy(h):
            x=design(h,mu,scale); gp=x@beta; dp=x@den
            obj=norm((gp@U)@U.T,dose)
            return dict(objective=obj,random_gradient=norm((gp@rand)@rand.T,dose),denoise=norm((dp@W)@W.T,dose),high=norm(-((h-mean)@high)@high.T,dose),sign_flip=-obj,full_gradient=norm(gp,dose))
        es=policy(orr);es['shuffled']=es['objective'][perm];es['oracle_matched']=-norm(rn,dose);es['oracle_undo']=-rn;cs=policy(cr);cs['shuffled']=cs['objective'][perm]
        ef={};safety={};preds={};cpreds={}
        for k,e in es.items():
            pr=infer(m,r,edit=torch.tensor(rn+e,dtype=torch.float32))[3][:,-1];preds[k]=pr;ef[k]=effect(base,pr==goal)
        for k,e in cs.items():
            pr=infer(m,r,edit=torch.tensor(e,dtype=torch.float32))[3][:,-1];cpreds[k]=pr;safety[k]=effect(clean_ok,pr==goal)
        assert np.array_equal(preds['oracle_undo'],clean[2][3][:,-1]);deltas=[np.max(np.abs(np.linalg.norm(e,axis=1)-dose)) for k,e in es.items() if k!='oracle_undo'];assert max(deltas)<1e-7, (seed,frac,dose,{k:(float(np.linalg.norm(e,axis=1).min()),float(np.linalg.norm(e,axis=1).max())) for k,e in es.items()})
        # Derivatives evaluated only on dev. Fixed direction and two finite step sizes.
        gd=gradients(m,d,od);ed=policy(od)['objective'];unit=norm(ed,1);eps=.001*scale
        lin=(gd*unit).sum(1);fd=(margins(m,d,od+eps*unit)-margins(m,d,od-eps*unit))/(2*eps);actual=margins(m,d,od+ed)-margins(m,d,od);pred=(gd*ed).sum(1)
        row=dict(seed=seed,checkpoint_sha256=ck,noise_fraction=frac,n=len(base),baseline=int(base.sum()),clean_shallow=float(clean[2][2][:,:D].mean()),eligible=bool(.10<=base.mean()<=.95 and clean[2][2][:,:D].mean()>=.80),dose=dose,noise_l2=frac*scale,max_dose_error=float(max(deltas)),gamma=float(vals[-1]),gevp_condition=condition,objective_energy_fraction=float(np.sum((g@U)**2)/np.sum(g*g)),dev_gradient_central_relative_rmse=float(np.linalg.norm(fd-lin)/max(np.linalg.norm(lin),1e-12)),dev_full_step_relative_remainder=float(np.linalg.norm(actual-pred)/max(np.linalg.norm(pred),1e-12)),dev_full_step_sign_agreement=float(np.mean(np.sign(actual)==np.sign(pred))),edits=ef,clean_safety=safety)
        result.append(row);tag=str(frac).replace('.','p');arrays.update({tag+'_noise':rn.astype('float32'),tag+'_baseline':rh[3][:,-1],tag+'_grad_fd':fd,tag+'_grad_linear':lin,tag+'_margin_actual':actual,tag+'_margin_linear':pred,**{tag+'_edit_'+k:e.astype('float32') for k,e in es.items()},**{tag+'_pred_'+k:p for k,p in preds.items()},**{tag+'_clean_edit_'+k:e.astype('float32') for k,e in cs.items()},**{tag+'_clean_pred_'+k:p for k,p in cpreds.items()}});print(json.dumps(row),flush=True)
    np.savez_compressed(HERE/f'trace_{seed}.npz',**arrays);return result

def aggregate(rows):
    methods=['objective','random_gradient','denoise','high','sign_flip','shuffled','full_gradient','oracle_matched','oracle_undo']; eligible=[r for r in rows if r['eligible']];tot={k:{m:sum(r['edits'][k][m] for r in eligible) for m in ('repair','harm','net','solved','n')} for k in methods};clean={k:sum(r['clean_safety'][k]['harm'] for r in eligible) for k in methods if k in eligible[0]['clean_safety']}; rng=np.random.default_rng(314159);contrasts={}
    for k in ('zero','random_gradient','denoise','high','sign_flip','shuffled'):
        groups=[]
        for seed in C['seeds']:
            a=np.load(HERE/f'trace_{seed}.npz');g=a['goal'];diff=[]
            for r in eligible:
                if r['seed']!=seed:continue
                t=str(r['noise_fraction']).replace('.','p');p=a[t+'_pred_objective']==g;q=a[t+'_baseline' if k=='zero' else t+'_pred_'+k]==g;diff.append(p.astype(float)-q)
            if diff:groups.append(np.mean(diff,axis=0))
        vals=np.stack(groups);boot=np.mean(np.stack([x[rng.integers(len(x),size=(2000,len(x)))].mean(1) for x in vals]),axis=0);contrasts[k]={'delta':float(vals.mean()),'ci95':np.quantile(boot,[.025,.975]).tolist(),'per_seed':vals.mean(1).tolist()}
    n=sum(r['n'] for r in eligible);gates={'rank_matched_improvement':all(contrasts[k]['delta']>=.02 and contrasts[k]['ci95'][0]>0 for k in ('random_gradient','denoise','high')),'positive_each_seed':all(x>0 for x in contrasts['zero']['per_seed']),'clean_safety':clean['objective']/n<=.02};return dict(eligible_conditions=len(eligible),root_dose_cases=n,distinct_roots=sum(C['root_counts'][2] for s in C['seeds'] if any(r['seed']==s for r in eligible)),totals=tot,clean_harms=clean,contrasts=contrasts,gates=gates,verdict='DEVELOPMENT_ADVANCEMENT_CANDIDATE' if all(gates.values()) else 'REDESIGN_OR_PILOT_ONLY')
if __name__=='__main__':
    t=time.perf_counter();rows=[r for s in C['seeds'] for r in trial(s)];out=dict(protocol_sha256=sha(HERE/'protocol.json'),results=rows,summary=aggregate(rows),wall_seconds=time.perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);(HERE/'receipts.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out['summary'],indent=2))
