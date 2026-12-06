"""BF16 target-state geometry; no model calls or stochastic response selection."""
import hashlib, json, math
import numpy as np
import torch


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def as_bf16(x):
    return torch.as_tensor(np.asarray(x),dtype=torch.float64).to(torch.bfloat16).float().double().numpy()


def check_base(b):
    b=np.asarray(b,dtype=np.float64)
    if b.ndim!=1 or not np.isfinite(b).all() or not np.array_equal(as_bf16(b),b) or np.linalg.norm(b)==0:
        raise ValueError('source must be a finite nonzero BF16 state')
    return b


def independent_pair(b, delta):
    b=check_base(b);delta=np.asarray(delta,dtype=np.float64)
    if delta.shape!=b.shape or not np.isfinite(delta).all():raise ValueError('invalid delta')
    return as_bf16(b+delta)-b,as_bf16(b-delta)-b


def symmetric_pair(b,delta):
    b=check_base(b);delta=np.asarray(delta,dtype=np.float64)
    plus,minus=independent_pair(b,delta)
    candidate=np.zeros_like(delta);cost=np.abs(delta)
    # Check the nearest lattice state on each side and its two neighbors.
    # This search is per coordinate, uses no model response, and retains zero
    # when no tested symmetric pair is closer to the requested displacement.
    for state,sign in ((b+plus,1.),(b+minus,-1.)):
        t=torch.as_tensor(state,dtype=torch.bfloat16)
        for neighbor in (t,torch.nextafter(t,torch.full_like(t,float('inf'))),
                          torch.nextafter(t,torch.full_like(t,float('-inf')))):
            c=sign*(neighbor.float().double().numpy()-b)
            good=(as_bf16(b+c)==b+c)&(as_bf16(b-c)==b-c)
            better=good&(np.abs(c-delta)<cost)
            candidate=np.where(better,c,candidate);cost=np.where(better,np.abs(c-delta),cost)
    if not (np.array_equal(as_bf16(b+candidate),b+candidate) and np.array_equal(as_bf16(b-candidate),b-candidate)):
        raise ValueError('symmetric BF16 state not representable')
    return candidate,-candidate


def metrics(b,d,target,basis):
    n=np.linalg.norm(d);t=np.linalg.norm(target)
    if t<=0 or n<=0:raise ValueError('zero intervention')
    e=b/np.linalg.norm(b)
    return {'norm':float(n),'relative_dose_error':float(abs(n/t-1)),
            'directional_cosine':float(d@target/(n*t)),
            'radial_projection':float(d@e),'state_radius':float(np.linalg.norm(b+d)),
            'subspace_fraction':float(np.linalg.norm(basis.T@d)/n)}


def best_symmetric_component(b,target,basis):
    choices=[]
    for scale in np.linspace(.95,1.05,21):
        p,m=symmetric_pair(b,target*scale)
        try: mp=metrics(b,p,target,basis);mm=metrics(b,m,-target,basis)
        except ValueError:continue
        if mp['relative_dose_error']<=.05 and mm['relative_dose_error']<=.05:
            choices.append((-mp['directional_cosine'],abs(float(scale)-1),p,m,mp,mm,float(scale)))
    if not choices:raise ValueError('no symmetric component in dose band')
    choices.sort(key=lambda x:(x[0],x[1])); _,_,p,m,mp,mm,scale=choices[0]
    return p,m,[mp,mm],scale


def pair_geometry(b,cp,cm,sp,sm,dose):
    e=b/np.linalg.norm(b)
    return {'sign_asymmetry_component':float(np.linalg.norm(cp+cm)/dose),
            'sign_asymmetry_sham':float(np.linalg.norm(sp+sm)/dose),
            'dose_mismatch':float(max(abs(np.linalg.norm(cp)-np.linalg.norm(sp)),abs(np.linalg.norm(cm)-np.linalg.norm(sm)))/dose),
            'radial_mismatch':float(max(abs((cp-sp)@e),abs((cm-sm)@e))/dose),
            'state_radius_mismatch':float(max(abs(np.linalg.norm(b+cp)-np.linalg.norm(b+sp)),abs(np.linalg.norm(b+cm)-np.linalg.norm(b+sm)))/dose)}


def radial_direction(b,u,seed,radial_target=None):
    e=b/np.linalg.norm(b);original=float(u@e);t=u-original*e;tn=np.linalg.norm(t)
    if tn<=1e-8:raise ValueError('radial component direction')
    t/=tn;g=np.random.default_rng(seed).normal(size=len(b));g-=e*(g@e);g-=t*(g@t)
    n=np.linalg.norm(g)
    if n<=1e-12:raise ValueError('degenerate tangent')
    a=original if radial_target is None else float(radial_target)
    if abs(a)>=1:raise ValueError('invalid requested radial projection')
    return a*e+math.sqrt(1-a*a)*g/n


def choose_sham(b,u,cp,cm,dose,basis,seed,count=64):
    best=None
    # Match the snapped component's measured dose and radial displacement.
    sham_dose=float(np.linalg.norm(cp))
    radial_target=float(cp@(b/np.linalg.norm(b))/sham_dose)
    for i in range(count):
        s=radial_direction(b,u,seed+i,radial_target);sp,sm=symmetric_pair(b,sham_dose*s)
        try:
            q=pair_geometry(b,cp,cm,sp,sm,dose)
            mp=metrics(b,sp,dose*s,basis);mm=metrics(b,sm,-dose*s,basis)
        except ValueError:continue
        score=max(q['dose_mismatch'],q['radial_mismatch'])
        valid=all(z['directional_cosine']>=.99 and z['relative_dose_error']<=.05 for z in (mp,mm))
        key=(not valid,score,i)
        if best is None or key<best[0]:best=(key,s,sp,sm,q,mp,mm,i)
    if best is None:raise ValueError('no nonzero sham candidate')
    _,s,sp,sm,q,mp,mm,i=best
    return s,sp,sm,q,mp,mm,i


def admitted(cm,sm,pair):
    return (all(x['directional_cosine']>=.99 and x['relative_dose_error']<=.05 for x in cm+sm)
            and pair['dose_mismatch']<=.01 and pair['radial_mismatch']<=.01
            and pair['sign_asymmetry_component']<=1e-12 and pair['sign_asymmetry_sham']<=1e-12)


def reader32(spec,a,b):
    a=np.asarray(a,np.float32);b=np.asarray(b,np.float32)
    q=np.asarray(spec['queries'],np.float32)*np.asarray(spec['rms_scale'],np.float32)
    eps=np.float32(spec['eps']);d=np.float32(len(b))
    r2=np.sqrt(np.sum(a*a,dtype=np.float32)+d*eps,dtype=np.float32)
    r3=np.sqrt(np.sum(b*b,dtype=np.float32)+d*eps,dtype=np.float32)
    gap=(q@b/r3)-(q@a/r2)
    beta=np.float32(1)/(np.float32(1)+np.exp(-gap,dtype=np.float32))
    return gap,beta


def reader_effect(spec,a,b,delta):
    b=np.asarray(b,np.float32);d=np.asarray(delta,np.float32)
    g0,p0=reader32(spec,a,b);gz,pz=reader32(spec,a,b+np.zeros_like(b))
    if not (np.array_equal(g0,gz) and np.array_equal(p0,pz)):raise ValueError('FP32 zero parity')
    g1,p1=reader32(spec,a,b+d)
    q=np.asarray(spec['queries'],np.float64)*np.asarray(spec['rms_scale'],np.float64)
    bb=b.astype(np.float64);rho=np.sqrt(bb@bb+len(bb)*spec['eps']); score=q@bb/rho
    jac=q/rho-score[:,None]*bb[None,:]/rho**2
    actual=g1.astype(np.float64)-g0.astype(np.float64);linear=jac@d.astype(np.float64)
    return {'gap_change':actual.tolist(),'beta_change':(p1-p0).astype(np.float64).tolist(),
            'linear_gap_prediction':linear.tolist(),'nonlinear_gap_residual':(actual-linear).tolist(),
            'zero_parity_exact':True}
