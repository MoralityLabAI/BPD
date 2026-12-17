"""JESTA-10 development: information-weighted component plasticity."""
import json,sys,os
import numpy as np
import run09 as r
R,K,D,A,T=r.R,r.K,r.D,r.A,r.T
B=r.B; I=r.I; BASE=26170000; LAMBDA=6.; CAP=.05
ARMS=('global','rls','oracle_mode','frozen_bank','always','observed','posterior','info','shuffle0','shuffle1','pooled_gate')
# Fresh independent templates; generator uses offset only in the template RNG.
old_template=r.template
r.template=lambda i:old_template(i+10000)

def priors():
    p=np.full((R,B),.85/(B-1));p[:,0]=.15;return p

def stats(m,P,sm,Ps,cross,u):
    f=np.concatenate((sm,np.broadcast_to(u,(*sm.shape[:-1],A))),-1)
    ff=r.outer(f,f);yf=r.outer(m,f);ff[...,:D,:D]+=Ps;yf[...,:,:D]+=cross
    return ff,yf

def reference(data,fit):
    # Fixed bank, constant hazard. All gate labels are computed after current measurement.
    x,u,_,_,o,idx,vis,*_=[v[:,0] for v in data];W,G,Q,C,rn,bank=fit
    models=np.concatenate((W[:,None],bank),1);mu=np.zeros((R,B,D));P=np.broadcast_to(I,(R,B,D,D)).copy();pi=priors();prior=pi.copy()
    allocations=[];post=[];total=[];kls=[];preds=[]
    for t in range(T):
        mu,P,pr=r.mix(mu,P,pi,prior);a=models[...,:D];p=r.mv(a,mu)+r.mv(models[...,D:],u[:,t,None]);V=r.sym(a@P@r.tr(a)+Q[:,None]);c,n=r.sensor(fit,idx,t)
        m,P1,ll,*_=r.update(mu,P,models,Q[:,None],c,n,u[:,t,None],o[:,t,None],vis[:,t,None]);pi=r.softmax(np.log(pr)+ll)
        d=m-p;kl=.5*(np.trace(np.linalg.solve(V,P1),axis1=-2,axis2=-1)+np.sum(d*np.linalg.solve(V,d[...,None])[...,0],-1)-D+np.linalg.slogdet(V)[1]-np.linalg.slogdet(P1)[1]);assert kl.min()>-1e-8
        kl=np.maximum(kl,0);mode=np.sum(pi*(np.log(np.maximum(pi,1e-300))-np.log(pr)),1);joint=np.maximum(0,mode+np.sum(pi*kl,1));mass=np.where(vis[:,t],np.minimum(1,joint),0)
        w=pi*kl;den=w.sum(1,keepdims=True);alloc=np.divide(w,den,out=pi.copy(),where=den>1e-15)*mass[:,None]
        allocations.append(alloc);post.append(pi*mass[:,None]);total.append(mass);kls.append(joint);preds.append(r.mixture(m,P1,pi)[0]);mu,P=m,P1
    alloc,post,total,kls,preds=map(lambda v:np.stack(v,1),(allocations,post,total,kls,preds));assert np.max(np.abs(alloc.sum(-1)-total))<1e-12 and np.max(np.abs(post.sum(-1)-total))<1e-12
    assert np.max(np.abs(kls[~vis]))<1e-10 and not np.any(alloc[~vis]);shams=[]
    for seed in (26171001,26171002):
        rng=np.random.default_rng(seed);ix=rng.random(alloc.shape).argsort(-1);s=np.take_along_axis(alloc,ix,-1);assert np.array_equal(np.sort(s,-1),np.sort(alloc,-1));shams.append(s)
    return dict(info=alloc,posterior=post,shuffle0=shams[0],shuffle1=shams[1],mass=total,kl=kls,pred=preds)

def increment(W,F,Y,alpha,G):
    # Single-transition expected moments; anchor at the current operator.
    d=alpha[...,None,None]*(Y-W@F)@np.linalg.inv(alpha[...,None,None]*F+LAMBDA*G)
    # Per-component Euclidean cap, not a gauge-invariant clipping rule.
    norm=np.linalg.norm(d,axis=(-1,-2));d*=np.minimum(1,CAP/np.maximum(norm,1e-30))[...,None,None]
    return d

def learner(data,fit,arm,ref):
    x,u,_,_,o,idx,vis,*_=[v[:,0] for v in data];W,G,Q,C,rn,bank=fit
    pooled=arm=='pooled_gate';n=1 if pooled else B;models=W[:,None].copy() if pooled else np.concatenate((W[:,None],bank),1)
    mu=np.zeros((R,n,D));P=np.broadcast_to(I,(R,n,D,D)).copy();pi=np.ones((R,1)) if pooled else priors();prior=pi.copy()
    preds=[];mass=np.zeros(R);displacement=np.zeros(R);blackout_error=0.;max_step=0.;min_cov=1e10
    for t in range(T):
        if not pooled:mu,P,pr=r.mix(mu,P,pi,prior)
        else:pr=pi
        c,noise=r.sensor(fit,idx,t);m,P1,ll,sm,Ps,cross,_=r.update(mu,P,models,Q[:,None],c,noise,u[:,t,None],o[:,t,None],vis[:,t,None]);pi=r.softmax(np.log(pr)+ll);z,V=r.mixture(m,P1,pi);preds.append(z);mu,P=m,P1
        min_cov=min(min_cov,float(np.linalg.eigvalsh(V).min()));assert np.isfinite(V).all() and np.max(np.abs(pi.sum(1)-1))<1e-12
        F,Y=stats(m,P1,sm,Ps,cross,u[:,t,None]);missing=~vis[:,t]
        if missing.any():blackout_error=max(blackout_error,float(np.max(np.abs((Y-models@F)[missing]))))
        if arm=='frozen_bank':alpha=np.zeros_like(pi)
        elif arm=='always':alpha=pi
        elif arm=='observed':alpha=pi*vis[:,t,None]
        elif pooled:alpha=ref['mass'][:,t,None]
        else:alpha=ref[arm][:,t]
        d=increment(models,F,Y,alpha,G[:,None]);
        if missing.any():assert np.max(np.abs(d[missing]))<1e-10
        models=models+d;max_step=max(max_step,float(np.linalg.norm(d,axis=(-1,-2)).max()));mass+=alpha.sum(1);displacement+=np.linalg.norm(d,axis=(-1,-2)).sum(1)
    assert min_cov>-1e-8 and max_step<=CAP+1e-12 and blackout_error<1e-8
    return np.stack(preds,1),dict(mass=mass.tolist(),displacement=displacement.tolist(),max_step=max_step,max_blackout_residual=blackout_error,min_cov=min_cov,branch_steps=n*T)

def condition(data,fit):
    ref=reference(data,fit);out={};diag={};pred={}
    for arm in ARMS:
        if arm in ('global','rls','oracle_mode'):
            p,d,_=r.reader(data,fit,arm,None)
        else:p,d=learner(data,fit,arm,ref)
        out[arm]=r.score(p,data);diag[arm]=d;pred[arm]=p
    assert np.max(np.abs(pred['frozen_bank']-ref['pred']))<1e-10
    for arm in ('posterior','shuffle0','shuffle1','pooled_gate'):np.testing.assert_allclose(diag[arm]['mass'],diag['info']['mass'],atol=1e-10,rtol=0)
    # always and observed must agree: an unobserved transition is a component fixed point.
    fixed=float(np.max(np.abs(pred['always']-pred['observed'])));assert fixed<1e-10
    diag['audit']=dict(always_observed_max=fixed,mean_kl=float(ref['kl'].mean()),mean_mass=float(ref['mass'].sum(1).mean()))
    return out,diag,pred,ref

def main():
    tr=np.arange(R*4).reshape(R,4)+26172000;no=np.arange(R).reshape(R,1)+26173000;sh=np.arange(R).reshape(R,1)+26174000;assert len(set(tr.flat)|set(no.flat)|set(sh.flat))==R*6
    td,th=r.dataset(tr,False);nd,nh=r.dataset(no,False);sd,shh=r.dataset(sh,True);fit=r.fitbank(td)
    n,ng,_,_=condition(nd,fit);s,sg,p,ref=condition(sd,fit)
    again,_,=learner(sd,fit,'info',ref);assert np.array_equal(again,p['info'])
    mod=[v.copy() for v in sd];mod[4][:,:,181:]+=2*mod[6][:,:,181:,None];mr=reference(mod,fit);mp,_=learner(mod,fit,'info',mr);assert np.array_equal(mr['info'][:,:181],ref['info'][:,:181]) and np.array_equal(mp[:,:181],p['info'][:,:181])
    e=s['info'][:,0];effects={'primary':(s['shuffle0'][:,0]+s['shuffle1'][:,0])/2-e,**{k:s[k][:,0]-e for k in ('global','rls','frozen_bank','always','observed','posterior','pooled_gate','oracle_mode')},'nominal_sham':(n['shuffle0'][:,0]+n['shuffle1'][:,0])/2-n['info'][:,0]};sham=s['shuffle0'][:,0]-s['shuffle1'][:,0]
    boot=np.random.default_rng(26175000).integers(0,R,(2000,R));contrasts={k:dict(mean=float(v.mean()),wins=int((v>0).sum()),losses=int((v<0).sum()),ci=np.quantile(v[boot].mean(1),[.025,.975]).tolist()) for k,v in effects.items()}
    pilot=dict(schema_version=1,experiment_id='JESTA-10-information-allocation',independent_unit='independent dynamics and sensor template with disjoint fit/dev worlds',alpha='0.05',scientific_min_effect='0.02',target_effect='0.08',measurement_resolution='0.000001',sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=10,confirm_units_planned=128,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=[dict(unit_id=str(BASE+i),paired_effect=f'{v:.10f}',sham_effects=[f'{w:.10f}']) for i,(v,w) in enumerate(zip(effects['primary'],sham))])
    result=dict(roots=R,hashes=dict(train=th,nominal=nh,shift=shh),aggregate={k:{a:v.mean(0).tolist() for a,v in z.items()} for k,z in [('nominal',n),('shift',s)]},rows={k:{a:v.tolist() for a,v in z.items()} for k,z in [('nominal',n),('shift',s)]},diagnostics=dict(nominal=ng,shift=sg),contrasts=contrasts,pilot=pilot,checks=['seed_disjoint','posterior_normalization','covariance_psd','matched_allocation_mass_and_permutation','blackout_component_fixed_point','always_observed_parity','reference_frozen_parity','same_path_replay','suffix_causality','update_cap'],numpy=np.__version__,python=sys.version)
    print(json.dumps(result,sort_keys=True,separators=(',',':')))
if __name__=='__main__':main()
