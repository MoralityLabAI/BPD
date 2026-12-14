"""JESTA-11: prospective parameter information, equal delivered update dose."""
import argparse, hashlib, importlib.util, json, platform, subprocess, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
DEP = '7edd3629a17a935e59c8162ed7f18e7b5ef807246db25d0c8b0abbc959d0b74b'
PLANNER = '9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602'
D, F, B, T = 4, 7, 9, 384
DOSE, REG = .02, 6.
ARMS = ('global','rls','oracle_mode','frozen_bank','parameter','posterior',
        'state_kl','roundrobin','random0','random1','pooled_dose')
MATCHED = ARMS[4:]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dependency():
    p = HERE / 'run09.py'
    if not p.is_file(): p = HERE.parent / 'jesta-09' / 'run.py'
    if digest(p) != DEP: raise RuntimeError('JESTA-09 dependency hash mismatch')
    spec = importlib.util.spec_from_file_location('jesta09_pinned', p)
    r = importlib.util.module_from_spec(spec); spec.loader.exec_module(r)
    return r


def tr(x): return x.swapaxes(-1,-2)
def sym(x): return (x+tr(x))*.5
def mv(a,b): return (a@b[...,None])[...,0]
def outer(a,b): return a[..., :,None]*b[...,None,:]


def parameter_step(cov, a, noise, visible):
    """Fixed-feature Gaussian design score and covariance-only assimilation."""
    ac = a @ cov
    s = sym(noise + ac @ tr(a))
    sg, ld = np.linalg.slogdet(s); ng, nd = np.linalg.slogdet(noise)
    assert np.all(sg == 1) and np.all(ng == 1)
    info = np.where(visible, np.maximum(0., .5*(ld-nd)), 0.)
    k = tr(np.linalg.solve(s, ac))
    j = np.eye(cov.shape[-1]) - k @ a
    post = sym(j @ cov @ tr(j) + k @ noise @ tr(k))
    return info, np.where(visible[...,None,None], post, cov)


def design(c, f):
    # Row-major vec(M); sensor-space design is C tensor f^T.
    return (c[..., :, :, None] * f[..., None, None, :]).reshape(*f.shape[:-1], c.shape[-2], D*F)


def metric_norm(delta, g, hi):
    return np.sqrt(np.maximum(0., np.sum(delta * ((hi @ delta) @ g), axis=(-1,-2))))


def dose_step(m, ff, yf, g, hi, active):
    d = tr(np.linalg.solve(tr(ff + REG*g), tr(yf-m@ff)))
    n = metric_norm(d,g,hi)
    if np.any(active & (n < 1e-12)):
        raise RuntimeError('DELIVERY_FAILED: zero direction at assigned write')
    d *= np.where(active, DOSE/np.maximum(n,1e-30), 0.)[...,None,None]
    delivered = metric_norm(d,g,hi)
    assert np.max(np.abs(delivered - DOSE*active)) < 1e-10
    return d, delivered


def reference(r, data, fit, seeds):
    _,u,_,_,o,idx,vis,*_ = [v[:,0] for v in data]
    w,g,q,_,_,bank = fit; n=len(w)
    models=np.concatenate((w[:,None],bank),1)
    mu=np.zeros((n,B,D)); p=np.broadcast_to(np.eye(D),(n,B,D,D)).copy()
    prior=np.full((n,B),.85/(B-1)); prior[:,0]=.15; pi=prior.copy()
    # Fixed train-only prior scale, row-major vectorization.
    lam=np.repeat(np.stack([.2*np.kron(qi,np.linalg.inv(gi)) for qi,gi in zip(q,g)])[:,None],B,axis=1)
    slots={k:[] for k in ('parameter','posterior','state_kl','roundrobin','random0','random1')}
    rng0=[np.random.default_rng(int(s)+900001) for s in seeds]
    rng1=[np.random.default_rng(int(s)+900002) for s in seeds]
    scores=[]; branches=[]; predictions=[]; min_eig=np.inf; blackout=0.; age=np.zeros(n,int)
    for t in range(T):
        mu,p,pr=r.mix(mu,p,pi,prior); c,rn=r.sensor(fit,idx,t)
        a=models[...,:D]; v=sym(a@p@tr(a)+q[:,None]); mean=mv(a,mu)+mv(models[...,D:],u[:,t,None])
        f=np.concatenate((mu,np.broadcast_to(u[:,t,None],(n,B,F-D))),-1)
        h=design(c,f); noise=sym(c@v@tr(c)+rn)
        # Sensor availability/index and action known before current measurement value.
        # Plug-in belief mean and noise: approximation, not exact joint state/parameter MI.
        info,next_lam=parameter_step(lam,h,noise,vis[:,t,None])
        if (~vis[:,t]).any():
            blackout=max(blackout,float(np.max(np.abs((next_lam-lam)[~vis[:,t]]))))
        lam=next_lam; min_eig=min(min_eig,float(np.linalg.eigvalsh(lam).min()))
        slots['parameter'].append(np.argmax(pr*info,axis=1));scores.append(info)
        m,p1,ll,*_=r.update(mu,p,models,q[:,None],c,rn,u[:,t,None],o[:,t,None],vis[:,t,None]);pi=r.softmax(np.log(pr)+ll)
        d=m-mean
        kl=.5*(np.trace(np.linalg.solve(v,p1),axis1=-2,axis2=-1)+np.sum(d*mv(np.linalg.inv(v),d),-1)-D+np.linalg.slogdet(v)[1]-np.linalg.slogdet(p1)[1])
        slots['posterior'].append(pi.argmax(1));slots['state_kl'].append((pi*np.maximum(0,kl)).argmax(1))
        slots['roundrobin'].append(age%B);age+=vis[:,t]
        slots['random0'].append(np.array([s.integers(B) for s in rng0]));slots['random1'].append(np.array([s.integers(B) for s in rng1]))
        predictions.append(r.mixture(m,p1,pi)[0]);branches.append(pi);mu,p=m,p1
    assert min_eig>=-1e-10 and blackout==0.
    return {k:np.where(vis,np.stack(v,1),-1) for k,v in slots.items()},np.stack(predictions,1),dict(
        min_parameter_eigenvalue=min_eig,blackout_covariance_change=blackout,
        parameter_scores=np.stack(scores,1),reference_posterior=np.stack(branches,1))


def learner(r,data,fit,arm,schedule):
    _,u,_,_,o,idx,vis,*_=[v[:,0] for v in data];w,g,q,_,_,bank=fit;n=len(w)
    pooled=arm=='pooled_dose';k=1 if pooled else B
    models=w[:,None].copy() if pooled else np.concatenate((w[:,None],bank),1)
    mu=np.zeros((n,k,D));p=np.broadcast_to(np.eye(D),(n,k,D,D)).copy()
    prior=np.ones((n,1)) if pooled else np.full((n,B),.85/(B-1));
    if not pooled: prior[:,0]=.15
    pi=prior.copy();hi=np.linalg.inv(q);out=[];dose=[];max_black=0.;max_model=0.;min_cov=np.inf
    for t in range(T):
        if not pooled:mu,p,pr=r.mix(mu,p,pi,prior)
        else:pr=pi
        c,rn=r.sensor(fit,idx,t)
        m,p1,ll,sm,ps,cross,_=r.update(mu,p,models,q[:,None],c,rn,u[:,t,None],o[:,t,None],vis[:,t,None])
        pi=r.softmax(np.log(pr)+ll);z,v=r.mixture(m,p1,pi);out.append(z)
        assert np.isfinite(z).all() and np.max(np.abs(pi.sum(-1)-1))<1e-12
        min_cov=min(min_cov,float(np.linalg.eigvalsh(v).min()))
        f=np.concatenate((sm,np.broadcast_to(u[:,t,None],(n,k,F-D))),-1)
        ff=outer(f,f);yf=outer(m,f);ff[...,:D,:D]+=ps;yf[...,:,:D]+=cross
        missing=~vis[:,t]
        if missing.any():max_black=max(max_black,float(np.max(np.abs((yf-models@ff)[missing]))))
        active=np.zeros((n,k),bool)
        if arm!='frozen_bank':
            ids=np.flatnonzero(vis[:,t]); chosen=np.zeros(len(ids),int) if pooled else schedule[ids,t]
            active[ids,chosen]=True
        d,delivered=dose_step(models,ff,yf,g[:,None],hi[:,None],active)
        new_models=models+d
        actual=metric_norm(new_models-models,g[:,None],hi[:,None])
        np.testing.assert_allclose(actual,delivered,rtol=0,atol=1e-10)
        assert np.array_equal(new_models[~active],models[~active])
        models=new_models;dose.append(actual.sum(-1));mu,p=m,p1
        max_model=max(max_model,float(metric_norm(models,g[:,None],hi[:,None]).max()))
        if max_model>50 or not np.isfinite(models).all():raise RuntimeError('STABILITY_FAILED')
    assert min_cov>-1e-8 and max_black<1e-8
    return np.stack(out,1),np.stack(dose,1),dict(min_state_eigenvalue=min_cov,max_blackout_residual=max_black,max_model_metric_norm=max_model)


def condition(r,data,fit,seeds):
    sched,ref,diag=reference(r,data,fit,seeds);pred={};out={};doses={};details={}
    vis=data[6][:,0]
    for a in ARMS:
        if a in ('global','rls','oracle_mode'):
            p,d,_=r.reader(data,fit,a,None);details[a]=d
        else:
            p,d,details[a]=learner(r,data,fit,a,sched.get(a));doses[a]=d
            np.testing.assert_allclose(d,DOSE*vis if a in MATCHED else 0.,rtol=0,atol=1e-10)
        pred[a]=p;out[a]=r.score(p,data)
    np.testing.assert_allclose(pred['frozen_bank'],ref,rtol=0,atol=1e-10)
    return out,pred,sched,doses,diag,details


def unit_tests():
    rng=np.random.default_rng(26180000);tests=[]
    c=np.array([[2.]]);a=np.array([[3.]]);noise=np.array([[4.]])
    i,p=parameter_step(c,a,noise,np.array(True));assert abs(float(i)-.5*np.log(5.5))<1e-12 and abs(float(p[0,0])-4/11)<1e-12
    i,p=parameter_step(c,a,noise,np.array(False));assert i==0 and np.array_equal(p,c);tests.append('scalar_information_and_blackout')
    i,_=parameter_step(np.zeros_like(c),a,noise,np.array(True));assert i==0;tests.append('known_parameter_zero_information')
    m=rng.normal(size=(D,F));f=rng.normal(size=(F,F));ff=f@f.T+np.eye(F);yf=m@ff+rng.normal(size=(D,F));g=ff+.1*np.eye(F);h=np.eye(D)*2
    p=np.linalg.qr(rng.normal(size=(F,F)))[0]@np.diag(np.linspace(.4,2,F));q=np.linalg.qr(rng.normal(size=(D,D)))[0]@np.diag([.5,1,2,3]);pi=np.linalg.inv(p)
    d,_=dose_step(m,ff,yf,g,np.linalg.inv(h),np.array(True));d2,_=dose_step(q@m@pi,p@ff@p.T,q@yf@p.T,p@g@p.T,np.linalg.inv(q@h@q.T),np.array(True));np.testing.assert_allclose(d2,q@d@pi,rtol=0,atol=1e-12);tests.append('metric_dose_gauge')
    c=rng.normal(size=(2,D));f=rng.normal(size=F);lam=np.kron(h,np.linalg.inv(g));v=np.eye(2)*.2;A=design(c,f);Q=np.kron(q,pi.T);i,l=parameter_step(lam,A,v,np.array(True));i2,l2=parameter_step(Q@lam@Q.T,design(c@np.linalg.inv(q),p@f),v,np.array(True));np.testing.assert_allclose(i,i2,atol=1e-12,rtol=0);np.testing.assert_allclose(l2,Q@l@Q.T,atol=1e-12,rtol=0);tests.append('parameter_information_gauge')
    d,_=dose_step(m,ff,m@ff,g,np.linalg.inv(h),np.array(False));assert not np.any(d);tests.append('no_write_without_information')
    try:dose_step(m,ff,m@ff,g,np.linalg.inv(h),np.array(True))
    except RuntimeError:tests.append('zero_direction_fails_closed')
    else:raise AssertionError('delivery gate missing')
    return tests


def run(phase):
    r=dependency();n=2 if phase=='smoke' else 64; r.R=n;old=r.template;r.template=lambda i:old(i+(30000 if phase=='smoke' else 20000))
    # Smoke templates and world seeds cannot overlap full development.
    offset=10000 if phase=='smoke' else 0
    trseeds=np.arange(n*4).reshape(n,4)+26182000+offset
    no=np.arange(n).reshape(n,1)+26183000+offset;sh=np.arange(n).reshape(n,1)+26184000+offset
    assert len(set(trseeds.flat)|set(no.flat)|set(sh.flat))==6*n
    td,th=r.dataset(trseeds,False);nd,nh=r.dataset(no,False);sd,shh=r.dataset(sh,True);fit=r.fitbank(td)
    nominal,_,_,_,_,_=condition(r,nd,fit,no[:,0]);shift,pred,sched,doses,diag,details=condition(r,sd,fit,sh[:,0])
    again,d,_=learner(r,sd,fit,'parameter',sched['parameter']);assert np.array_equal(again,pred['parameter']) and np.array_equal(d,doses['parameter'])
    mod=[v.copy() for v in sd];mod[4][:,:,181:]+=2*mod[6][:,:,181:,None];ms,_,md=reference(r,mod,fit,sh[:,0]);mp,_,_=learner(r,mod,fit,'parameter',ms['parameter']);assert np.array_equal(ms['parameter'][:,:182],sched['parameter'][:,:182]);assert np.array_equal(mp[:,:181],pred['parameter'][:,:181]);assert np.array_equal(md['parameter_scores'][:,:182],diag['parameter_scores'][:,:182])
    tests=unit_tests()+['seed_disjoint','reference_frozen_parity','posterior_covariance_and_normalization','all_arm_exact_metric_dose','blackout_fixed_point','same_path_replay','prospective_gate_suffix_causality']
    # No scored smoke metrics leave this function. Smoke seeds cannot enter planner.
    if phase=='smoke':return dict(phase=phase,roots=n,checks=tests,arms=list(ARMS),scientific_benchmark=False,dependency_sha256=DEP)
    e=shift['parameter'][:,0];effects={k:shift[k][:,0]-e for k in ('posterior','state_kl','roundrobin','global','rls','frozen_bank','pooled_dose','oracle_mode')};effects['random_mean']=(shift['random0'][:,0]+shift['random1'][:,0])/2-e;effects['nominal_posterior']=nominal['posterior'][:,0]-nominal['parameter'][:,0]
    sham=shift['random0'][:,0]-shift['random1'][:,0];boot=np.random.default_rng(26185000).integers(0,n,(2000,n));contrasts={k:dict(mean=float(v.mean()),wins=int((v>0).sum()),losses=int((v<0).sum()),ci=np.quantile(v[boot].mean(1),[.025,.975]).tolist()) for k,v in effects.items()}
    pilot=dict(schema_version=1,experiment_id='JESTA-11-parameter-allocation',independent_unit='independent template with disjoint fit and development worlds',alpha='0.05',scientific_min_effect='0.02',target_effect='0.08',measurement_resolution='0.000001',sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=10,confirm_units_planned=128,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=[dict(unit_id=str(s),paired_effect=f'{v:.10f}',sham_effects=[f'{w:.10f}']) for s,v,w in zip(sh[:,0],effects['posterior'],sham)])
    return dict(phase=phase,roots=n,checks=tests,hashes=dict(train=th,nominal=nh,shift=shh),seeds=dict(train=trseeds.tolist(),nominal=no.tolist(),shift=sh.tolist()),aggregate={k:{a:v.mean(0).tolist() for a,v in group.items()} for k,group in [('nominal',nominal),('shift',shift)]},rows={k:{a:v.tolist() for a,v in group.items()} for k,group in [('nominal',nominal),('shift',shift)]},contrasts=contrasts,pilot=pilot,shift_schedule={k:v.tolist() for k,v in sched.items()},shift_dose={k:v.tolist() for k,v in doses.items()},shift_parameter_scores=diag['parameter_scores'].tolist(),shift_reference_posterior=diag['reference_posterior'].tolist(),diagnostics=details,reference_diagnostics={k:v for k,v in diag.items() if not isinstance(v,np.ndarray)},environment=dict(python=sys.version,numpy=np.__version__,platform=platform.platform()),dependency_sha256=DEP)


def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['smoke','development'],required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--preflight',type=Path,default=HERE/'preflight.py');args=p.parse_args()
    if args.phase=='development' and digest(args.preflight)!=PLANNER:raise RuntimeError('planner hash mismatch')
    args.out.mkdir(parents=True,exist_ok=False)
    result=run(args.phase)
    target=args.out/('smoke.json' if args.phase=='smoke' else 'receipt.json');target.write_text(json.dumps(result,sort_keys=True,separators=(',',':'))+'\n')
    if args.phase=='development':
        pilot=args.out/'pilot.json';pilot.write_text(json.dumps(result['pilot'],sort_keys=True)+'\n')
        status=subprocess.run([sys.executable,str(args.preflight),'--pilot',str(pilot),'--strict','--report','--out',str(args.out/'preflight.json')]);
        (args.out/'status.json').write_text(json.dumps(dict(preflight_exit=status.returncode,confirmation_authorized=False))+'\n')
        if status.returncode not in (0,2):raise RuntimeError('planner execution failed')
    print(target)

if __name__=='__main__':main()
