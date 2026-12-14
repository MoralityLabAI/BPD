"""JESTA-12: shared cumulative statistics vs responsibility-specialized residuals.
Development only. CPU/RTX 3050 FP64. See PROTOCOL.md.
"""
import argparse, hashlib, importlib.util, json, platform, subprocess, sys, time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
DEP = "7edd3629a17a935e59c8162ed7f18e7b5ef807246db25d0c8b0abbc959d0b74b"
PREFLIGHT = "9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602"
ARMS = ("frozen", "pooled", "shared", "shrink_only", "hybrid", "sham0", "sham1")
DOSE, FORGET, RIDGE, SHRINK, HAZARD = .02, .98, 6., .25, 1/24

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def dependency(n, smoke):
    p = HERE.parent / "jesta-09" / "run.py"
    if sha(p) != DEP:
        raise RuntimeError("generator hash mismatch")
    spec = importlib.util.spec_from_file_location("j09", p)
    r = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(r)
    r.R = n
    old = r.template
    r.template = lambda i: old(i + (71000 if smoke else 70000))
    return r

def tr(x): return x.transpose(-1, -2)
def sym(x): return (x+tr(x))*.5
def mv(a,b): return (a @ b.unsqueeze(-1)).squeeze(-1)
def outer(a,b): return a.unsqueeze(-1)*b.unsqueeze(-2)
def right_solve(y,x): return tr(torch.linalg.solve(tr(x),tr(y)))

def mixture(mu,p,pi):
    z = (pi[...,None]*mu).sum(1)
    d = mu-z[:,None]
    return z, sym((pi[...,None,None]*(p+outer(d,d))).sum(1))

def mix(mu,p,pi):
    pr = (1-HAZARD)*pi + HAZARD/pi.shape[1]
    keep = ((1-HAZARD)*pi/pr)[...,None]
    z,v = mixture(mu,p,pi)
    m = keep*mu+(1-keep)*z[:,None]
    cov = keep[...,None]*(p+outer(mu-m,mu-m))+(1-keep[...,None])*(v[:,None]+outer(z[:,None]-m,z[:,None]-m))
    return m,sym(cov),pr

def update(mu,p,w,q,c,r,u,o,vis):
    a=w[...,:4]
    pred=mv(a,mu)+mv(w[...,4:],u)
    v=sym(a@p@tr(a)+q)
    cp=c@v
    s=sym(cp@tr(c)+r)
    k=tr(torch.linalg.solve(s,cp))
    e=o-mv(c,pred)
    m=pred+mv(k,e)
    eye=torch.eye(4,dtype=w.dtype,device=w.device)
    j=eye-k@c
    post=sym(j@v@tr(j)+k@r@tr(k))
    ll=-.5*(torch.linalg.slogdet(s).logabsdet+(e*mv(torch.linalg.inv(s),e)).sum(-1))
    m=torch.where(vis[...,None],m,pred)
    post=torch.where(vis[...,None,None],post,v)
    ll=torch.where(vis,ll,0.)
    j=tr(torch.linalg.solve(v,a@p))
    sm=mu+mv(j,m-pred)
    ps=sym(p+j@(post-v)@tr(j))
    cross=post@tr(j)
    return m,post,ll,sm,ps,cross

def rms(delta,g,qi):
    return ((delta*((qi@delta)@g)).sum((-2,-1)).mean(1).clamp_min(0)).sqrt()

def candidate(w,w0,g,ff,yf,count,arm):
    pooled_f=ff.sum(1,keepdim=True)
    pooled_y=yf.sum(1,keepdim=True)
    global_target=right_solve(pooled_y+RIDGE*w0@g,pooled_f+RIDGE*g)
    if arm in ("shared","pooled"):
        return (global_target-w.mean(1,keepdim=True)).expand_as(w)
    if arm=="shrink_only":
        return global_target-w
    local=right_solve(yf+RIDGE*global_target@g,ff+RIDGE*g)
    rho=(count/(count+16.))[...,None,None]
    target=global_target+rho*(local-global_target)
    return target-w

def normalize(direction,g,qi,vis):
    norm=rms(direction,g,qi)
    scale=torch.where(vis,DOSE/norm.clamp_min(1e-30),0.)
    return direction*scale[:,None,None,None],norm

def tensor(x,device):
    return torch.as_tensor(x,dtype=torch.float64,device=device)

def run_arm(data,fit,arm,seed,device):
    n=len(fit[0]); k=1 if arm=="pooled" else 9
    w0,g,q,cs,rs,bank=(tensor(x,device) for x in fit)
    w0=w0[:,None]; g=g[:,None]; q=q[:,None]; qi=torch.linalg.inv(q)
    full=torch.cat((w0,bank),1)
    w=(w0+SHRINK*(full-full.mean(1,keepdim=True))) if k==9 else w0.clone()
    initial=w.clone()
    u=tensor(data[1][:,0],device)
    o=tensor(data[4][:,0],device)
    idx=torch.as_tensor(data[5][:,0],dtype=torch.long,device=device)
    vis=torch.as_tensor(data[6][:,0],dtype=torch.bool,device=device)
    nsteps=u.shape[1]
    ids=torch.arange(n,device=device)[:,None]
    mu=torch.zeros((n,k,4),dtype=w.dtype,device=device)
    p=torch.eye(4,dtype=w.dtype,device=device).expand(n,k,4,4).clone()
    pi=torch.full((n,k),1/k,dtype=w.dtype,device=device)
    ff=torch.zeros((n,k,7,7),dtype=w.dtype,device=device)
    yf=torch.zeros((n,k,4,7),dtype=w.dtype,device=device)
    count=torch.zeros((n,k),dtype=w.dtype,device=device)
    permutations=None
    if arm.startswith("sham"):
        rng=np.random.default_rng(seed)
        permutations=torch.as_tensor(np.stack([[rng.permutation(k) for _ in range(n)] for _ in range(nsteps)]),device=device)
    preds=[]; doses=[]; radii=[]; probs=[]; eigs=[]; zero=[]; fixed=[]; stat_fixed=[]; norms=[]
    for t in range(nsteps):
        vt=vis[:,t]
        mu,p,pr=mix(mu,p,pi) if k>1 else (mu,p,pi)
        c=cs[ids,idx[:,t]][:,None]
        r=torch.diag_embed(rs[ids,idx[:,t]])[:,None]
        ut=u[:,t,None]
        m,p1,ll,sm,ps,cross=update(mu,p,w,q,c,r,ut,o[:,t,None],vt[:,None])
        pi=torch.softmax(pr.log()+ll,1)
        z,v=mixture(m,p1,pi)
        preds.append(z); probs.append(pi); eigs.append(torch.linalg.eigvalsh(v).amin())
        mu,p=m,p1
        prev=w
        if arm!="frozen":
            f=torch.cat((sm,ut.expand(n,k,3)),-1)
            f1=outer(f,f); f1[...,:4,:4]+=ps
            y1=outer(m,f); y1[...,:,:4]+=cross
            wf=pi[...,None,None]*f1
            wy=pi[...,None,None]*y1
            mass=pi
            if permutations is not None:
                perm=permutations[t]
                wf=wf[ids,perm]; wy=wy[ids,perm]; mass=mass[ids,perm]
            new_f=torch.where(vt[:,None,None,None],FORGET*ff+wf,ff)
            new_y=torch.where(vt[:,None,None,None],FORGET*yf+wy,yf)
            new_count=torch.where(vt[:,None],FORGET*count+mass,count)
            stat_fixed.append(torch.stack(((new_f-ff)[~vt].abs().sum(),(new_y-yf)[~vt].abs().sum(),(new_count-count)[~vt].abs().sum())).max())
            ff,yf,count=new_f,new_y,new_count
            d=candidate(w,w0,g,ff,yf,count,arm)
            delta,norm=normalize(d,g,qi,vt)
            zero.append((vt&(norm<1e-12)).sum()); norms.append(norm)
            w=w+delta
        fixed.append((w-prev)[~vt].abs().sum())
        doses.append(rms(w-prev,g,qi))
        radii.append(rms(w-initial,g,qi))
    pred=torch.stack(preds,1); dose=torch.stack(doses,1); prob=torch.stack(probs,1)
    expected=vis.to(w.dtype)* (0. if arm=="frozen" else DOSE)
    diagnostic=dict(
        dose_error=float((dose-expected).abs().max()),
        blackout_write=float(torch.stack(fixed).max()),
        blackout_statistics=float(torch.stack(stat_fixed).max()) if stat_fixed else 0.,
        zero_direction=int(torch.stack(zero).sum()) if zero else 0,
        max_radius=float(torch.stack(radii).max()),
        min_cov=float(torch.stack(eigs).min()),
        posterior_error=float((prob.sum(-1)-1).abs().max()),
        min_visible_direction=float(torch.stack(norms,1)[vis].min()) if norms else None,
        branch_steps=k*nsteps,
    )
    if (not torch.isfinite(pred).all() or not torch.isfinite(w).all()
        or diagnostic["dose_error"]>1e-9 or diagnostic["blackout_write"]!=0
        or diagnostic["blackout_statistics"]!=0 or diagnostic["zero_direction"]
        or diagnostic["max_radius"]>50 or diagnostic["min_cov"]<-1e-8
        or diagnostic["posterior_error"]>1e-12):
        raise RuntimeError("delivery/stability failure: "+str(diagnostic))
    return pred.cpu().numpy(), dose.cpu().numpy(), prob.cpu().numpy(), diagnostic

def exact_checks():
    # Reachable minimum energy is invariant under invertible latent gauges.
    rng=np.random.default_rng(26219999)
    a=rng.normal(size=(4,4))*.15
    b=rng.normal(size=(4,3))
    c=np.concatenate([np.linalg.matrix_power(a,i)@b for i in range(3)],1)
    v=rng.normal(size=4)
    gauge=np.diag([.3,1.,2.,5.])
    energy=v@np.linalg.solve(c@c.T,v)
    cg=gauge@c; vg=gauge@v
    np.testing.assert_allclose(energy,vg@np.linalg.solve(cg@cg.T,vg),rtol=1e-11)
    u=c.T@np.linalg.solve(c@c.T,v)
    np.testing.assert_allclose(c@u,v,atol=1e-11)
    np.testing.assert_allclose(u@u,energy,rtol=1e-11)
    # Replicated operators must get the same RMS physical norm as one copy.
    d=torch.ones((1,1,4,7),dtype=torch.float64)
    g=torch.eye(7,dtype=d.dtype)[None,None]
    q=torch.eye(4,dtype=d.dtype)[None,None]
    torch.testing.assert_close(rms(d,g,q),rms(d.expand(1,9,4,7),g,q))
    return ["control_energy_gauge","minimum_energy_witness","replicated_dose_parity"]

def generate(smoke):
    n=2 if smoke else 64
    r=dependency(n,smoke)
    off=10000 if smoke else 0
    train=np.arange(n*4).reshape(n,4)+26272000+off
    nom=np.arange(n).reshape(n,1)+26273000+off
    shift=np.arange(n).reshape(n,1)+26274000+off
    assert len(set(train.flat)|set(nom.flat)|set(shift.flat))==6*n
    td,th=r.dataset(train,False); nd,nh=r.dataset(nom,False); sd,sh=r.dataset(shift,True)
    return r,r.fitbank(td),nd,sd,shift[:,0],dict(train=th,nominal=nh,shift=sh)

def execute(smoke,device,out):
    checks=exact_checks()
    r,fit,nom,shift,roots,hashes=generate(smoke)
    rows={}; diagnostics={}; traces={}
    for label,data in (("nominal",nom),("shift",shift)):
        rows[label]={}; diagnostics[label]={}; traces[label]={}
        for arm in ARMS:
            pred,dose,pi,diag=run_arm(data,fit,arm,26276000+(arm=="sham1"),device)
            rows[label][arm]=r.score(pred,data)
            np.savez_compressed(out/(label+"-"+arm+".npz"),pred=pred,dose=dose,posterior=pi,**({} if smoke else {"score":rows[label][arm]}))
            diagnostics[label][arm]=diag
            traces[label][arm]=dict(pred=pred.tolist(),dose=dose.tolist(),posterior=pi.tolist())
        # Historical pooled RLS; unconstrained dose and blackout-stat updates.
        p,d,_=r.reader(data,fit,"rls",None)
        rows[label]["legacy_rls"]=r.score(p,data); diagnostics[label]["legacy_rls"]=d
        np.savez_compressed(out/(label+"-legacy_rls.npz"),pred=p,**({} if smoke else {"score":rows[label]["legacy_rls"]}))
        p,d,_=r.reader(data,fit,"oracle_mode",None)
        rows[label]["oracle_mode"]=r.score(p,data); diagnostics[label]["oracle_mode"]=d
        np.savez_compressed(out/(label+"-oracle_mode.npz"),pred=p,**({} if smoke else {"score":rows[label]["oracle_mode"]}))
    checks+=["seed_disjoint","all_arm_delivered_dose","blackout_writes_and_statistics","finite_psd_posteriors"]
    if smoke:
        # CPU replay and suffix causality on independent smoke roots.
        a=run_arm(shift,fit,"hybrid",26276000,device)
        b=run_arm(shift,fit,"hybrid",26276000,device)
        for x,y in zip(a[:3],b[:3]): np.testing.assert_array_equal(x,y)
        altered=[v.copy() for v in shift]
        altered[4][:,:,180:]+=2*altered[6][:,:,180:,None]
        c=run_arm(altered,fit,"hybrid",26276000,device)
        for x,y in zip(a[:3],c[:3]): np.testing.assert_array_equal(x[:,:180],y[:,:180])
        checks+=["same_device_replay","causal_suffix"]
        # Engineering-only parity witnesses; never use smoke effects in EvalMath.
        return dict(checks=checks,scientific_benchmark=False,diagnostics=diagnostics,hashes=hashes)
    s=rows["shift"]; e=s["shared"][:,0]-s["hybrid"][:,0]
    sham=s["sham0"][:,0]-s["sham1"][:,0]
    contrasts={a:(s[a][:,0]-s["hybrid"][:,0]) for a in s if a!="hybrid"}
    contrasts["nominal_shared"]=rows["nominal"]["shared"][:,0]-rows["nominal"]["hybrid"][:,0]
    rng=np.random.default_rng(26275000); boot=rng.integers(0,len(e),(2000,len(e)))
    summaries={a:dict(mean=float(v.mean()),wins=int((v>0).sum()),losses=int((v<0).sum()),ci=np.quantile(v[boot].mean(1),[.025,.975]).tolist()) for a,v in contrasts.items()}
    pilot=dict(schema_version=1,experiment_id="JESTA-12-shared-residual",independent_unit="independent dynamics/sensor template and disjoint fit/dev worlds",alpha="0.05",scientific_min_effect="0.02",target_effect="0.08",measurement_resolution="0.000001",sham_quantile="0.95",sham_confidence="0.95",planned_comparisons=len(contrasts),confirm_units_planned=128,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=[dict(unit_id=str(i),paired_effect=f"{v:.10f}",sham_effects=[f"{w:.10f}"]) for i,v,w in zip(roots,e,sham)])
    return dict(checks=checks,hashes=hashes,roots=roots.tolist(),rows={k:{a:v.tolist() for a,v in group.items()} for k,group in rows.items()},contrasts=summaries,pilot=pilot,diagnostics=diagnostics,traces=traces)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--phase",choices=["smoke","development"],required=True)
    p.add_argument("--device",choices=["cpu","cuda"],required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--preflight",type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    try:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        if a.device=="cuda":
            if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
                raise RuntimeError("Expose exactly one CUDA device, the RTX 3050")
            if "3050" not in torch.cuda.get_device_name(0):
                raise RuntimeError("3050 only")
            free,total=torch.cuda.mem_get_info()
            if free<2300*1024**2 or total>5*1024**3:
                raise RuntimeError("VRAM preflight failed")
            torch.cuda.set_per_process_memory_fraction(.60)
        if a.phase=="development" and (not a.preflight or sha(a.preflight)!=PREFLIGHT):
            raise RuntimeError("pinned preflight required")
        t=time.monotonic()
        result=execute(a.phase=="smoke",a.device,a.out)
        result["environment"]=dict(python=sys.version,platform=platform.platform(),numpy=np.__version__,torch=torch.__version__,device=a.device,gpu=torch.cuda.get_device_name(0) if a.device=="cuda" else None,peak_allocated=torch.cuda.max_memory_allocated() if a.device=="cuda" else 0,peak_reserved=torch.cuda.max_memory_reserved() if a.device=="cuda" else 0,seconds=time.monotonic()-t,source_sha256=sha(__file__),dependency_sha256=DEP)
        (a.out/"receipt.json").write_text(json.dumps(result,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")
        status=dict(confirmation_authorized=False,preflight_exit=None)
        if a.phase=="development":
            pilot=a.out/"pilot.json"; pilot.write_text(json.dumps(result["pilot"],sort_keys=True)+"\n",encoding="utf-8")
            rc=subprocess.run([sys.executable,str(a.preflight),"--pilot",str(pilot),"--strict","--report","--out",str(a.out/"preflight.json")]).returncode
            status["preflight_exit"]=rc
            if rc not in (0,2): raise RuntimeError("planner execution failed")
        (a.out/"status.json").write_text(json.dumps(status)+"\n")
    except Exception as e:
        (a.out/"failure.json").write_text(json.dumps(dict(error=repr(e),confirmation_authorized=False))+"\n")
        raise

if __name__=="__main__":
    main()
