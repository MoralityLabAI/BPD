"""LoopTrace-01: synthetic CPU reference. NumPy only; no model downloads."""
import hashlib, json, numpy as np

D, T, K = 12, 12, 13

def unit(x):
    return x / np.linalg.norm(x)

def setup(seed):
    r = np.random.default_rng(seed)
    w = r.normal(size=(D,D)); w *= .72/np.linalg.norm(w,2)
    head = unit(r.normal(size=D)); key = unit(r.normal(size=D))
    basis = np.stack([np.outer(unit(r.normal(size=D)),unit(r.normal(size=D))) for _ in range(K)])
    return w, head, key, basis

def roots(seed, split):
    offset, n = {'train':(0,64),'dev':(1000,64),'confirm':(2000,128)}[split]
    return np.stack([np.random.default_rng(np.random.SeedSequence([seed,offset+i])).normal(size=D)*.35 for i in range(n)])

def run(w,x,delta=None,pulse=None):
    h=np.zeros_like(x); out=[h.copy()]
    for t in range(T):
        a=w if delta is None or (pulse is not None and t!=pulse) else w+delta
        h=np.tanh(h@a.T+x); out.append(h.copy())
    return np.stack(out,axis=1)

def sensitivity(w,x,basis):
    h=np.zeros_like(x); s=np.zeros((len(x),D,len(basis))); out=[s.copy()]
    for _ in range(T):
        next_h=np.tanh(h@w.T+x)
        s=(1-next_h[:,:,None]**2)*(np.einsum('ij,njk->nik',w,s)+np.einsum('kij,nj->nik',basis,h))
        h=next_h; out.append(s.copy())
    return np.stack(out,axis=1)

def normmatch(a,b):
    return b*(np.linalg.norm(a)/max(np.linalg.norm(b),1e-15))

def fit_coords(w,head,key,basis,x,k):
    # Benign target: a synthetic readout shift tracking a declared input feature.
    target=.08*(x@key); s=sensitivity(w,x,basis[:k])[:,-1]
    design=np.einsum('d,ndk->nk',head,s)
    theta=np.linalg.solve(design.T@design+.01*np.eye(k),design.T@target)
    return np.einsum('k,kij->ij',theta,basis[:k])

def direct(w,head,key,x):
    # Gradient-free, train-only, direct rank-one edit for the same benign target.
    h=run(w,x)[:,-2]; target=.08*(x@key)
    cov=h.T@target/len(x); d=np.outer(head,unit(cov))
    # Fixed small grid; select on training roots only.
    base=run(w,x)[:,-1]@head
    return min([a*d for a in (-.2,-.1,-.05,0,.05,.1,.2)],key=lambda z:np.mean((run(w,x,z)[:,-1]@head-base-target)**2))

def measure(w,head,key,x,delta):
    clean=run(w,x); edited=run(w,x,delta); diff=edited-clean
    pulse=run(w,x,delta,pulse=1)-clean
    # Directional derivative: pulse and persistent are different experiments.
    deriv=sensitivity(w,x,delta[None])[:,:,:,0]
    eps=1e-5
    fd=(run(w,x,eps*delta)-run(w,x,-eps*delta))/(2*eps)
    rms=lambda a:float(np.sqrt(np.mean(a*a)))
    shift=diff[:,-1]@head; target=.08*(x@key)
    return {'target_mse':float(np.mean((shift-target)**2)), 'zero_edit_mse':float(np.mean(target**2)),
      'weight_fro':float(np.linalg.norm(delta)), 'persistent_rms_by_loop':[rms(diff[:,t]) for t in range(T+1)],
      'pulse_rms_by_loop':[rms(pulse[:,t]) for t in range(T+1)],
      'terminal_readout_rms':rms(shift), 'tangent_fd_relative_error':rms(fd-deriv)/max(rms(fd),1e-15),
      'finite_edit_relative_error':rms(diff-deriv)/max(rms(diff),1e-15)}

def pilot():
    rows=[]
    for seed in (11,23,47,83,109):
        w,head,key,basis=setup(seed); train=roots(seed,'train'); test=roots(seed,'confirm')
        for name,k in [('coordinate',1),('coordinate',4),('coordinate',13),('direct',1)]:
            d=fit_coords(w,head,key,basis,train,k) if name=='coordinate' else direct(w,head,key,train)
            r=np.random.default_rng(np.random.SeedSequence([seed,k,77 if name=='direct' else 55]))
            # Match rank, singular values and Frobenius norm; randomize orientation.
            u,s,v=np.linalg.svd(d,full_matrices=False); q,_=np.linalg.qr(r.normal(size=(D,D))); p,_=np.linalg.qr(r.normal(size=(D,D)))
            sham=(q*s)@p.T
            a,b=measure(w,head,key,test,d),measure(w,head,key,test,sham)
            rows.append({'seed':seed,'family':name,'k':k,'edit':a,'sham':b})
    return {'scope':'synthetic tanh recurrence only','seeds':5,'confirm_roots_per_seed':128,'rows':rows}

def selftest():
    w,h,k,b=setup(11); x=roots(11,'train'); z=np.zeros_like(w)
    assert np.array_equal(run(w,x),run(w,x,z))
    assert not np.array_equal(x,roots(11,'dev'))
    assert np.array_equal(run(w,x,b[0]*.1,pulse=0),run(w,x)) # h0=0
    m=measure(w,h,k,x,b[0]*.1)
    assert m['tangent_fd_relative_error']<1e-7,m
    # LoRA gauge equivalence (rank-one rescaling).
    u=np.arange(1.,D+1); v=np.arange(2.,D+2)
    assert np.allclose(np.outer(u,v),np.outer(2*u,v/2))
    assert np.linalg.norm(w,2)<1
    out=pilot()
    for row in out['rows']:
        assert abs(row['edit']['weight_fro']-row['sham']['weight_fro'])<1e-12
        assert row['edit']['tangent_fd_relative_error']<1e-7
    return out

if __name__=='__main__':
    print(json.dumps(selftest(),indent=2,allow_nan=False))
