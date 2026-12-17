"""RLG02 synthetic nonlinear tied-core development pilot; NumPy CPU only."""
import hashlib,json,platform,pathlib,sys
import numpy as np
D,T,N,B,E,R,WARM,STEPS=8,6,12,24,128,2,100,700
ALPHA,BETA=.25,.02
DEPTHS=(6,8,16,32,64,128)
ARMS=('low','base','high','anneal','target','random1','random2','full_hidden')
THRESHOLDS=(.001,.0002)

def forward(A,W,x,n):
    hs=[np.broadcast_to(x,A.shape[:-2]+x.shape)]; zs=[]
    for _ in range(n):
        z=np.tanh(W@hs[-1]); zs.append(z); hs.append(A@hs[-1]+ALPHA*z)
    return hs,zs

def task_grad(A,W,x,y):
    hs,zs=forward(A,W,x,T)
    es=[h[...,:2,:]-v for h,v in zip(hs[1:],y)]
    loss=sum(np.mean(e**2,axis=(-2,-1)) for e in es)/T
    ga=np.zeros_like(A); gw=np.zeros_like(W); adj=np.zeros_like(hs[0])
    for k in reversed(range(T)):
        adj=adj.copy(); adj[...,:2,:]+=es[k]/(T*x.shape[-1])
        dz=ALPHA*adj*(1-zs[k]**2); h=hs[k].swapaxes(-1,-2)
        ga+=adj@h; gw+=dz@h
        adj=A.swapaxes(-1,-2)@adj+W.swapaxes(-1,-2)@dz
    return loss,ga,gw

def reg_grad(A,W,anchors,P):
    # Fixed warm-state anchors; exact derivative of beta/2 mean tr(J P J^T).
    z=np.tanh(W@anchors).swapaxes(-1,-2); s=1-z*z
    j=A[...,None,:,:]+ALPHA*s[...,None]*W[...,None,:,:]
    jp=j@P[...,None,:,:]
    loss=BETA*.5*np.mean(np.sum(jp*j,axis=(-2,-1)),axis=-1)
    ga=BETA*np.mean(jp,axis=-3)
    gw=ALPHA*BETA*(np.mean(s[...,None]*jp,axis=-3)+
        (np.sum(jp*W[...,None,:,:],axis=-1)*(-2*z*s)).swapaxes(-1,-2)@anchors.T/anchors.shape[-1])
    return loss,ga,gw

def jac(A,W,h):
    z=np.tanh(W@h).T
    return A[None,:,:]+ALPHA*(1-z*z)[:,:,None]*W[None,:,:]

def bases(A,W,x,rng):
    hs,_=forward(A,W,x,T); p=np.broadcast_to(np.eye(D),(x.shape[-1],D,D)).copy(); rows=[]
    for h in hs[:-1]:
        p=jac(A,W,h)@p; rows.append(p[:,:2,2:].reshape(-1,D-2))
    u=np.linalg.svd(np.concatenate(rows),full_matrices=False)[2][:R].T
    pad=lambda q:np.vstack((np.zeros((2,q.shape[1])),q))
    return [pad(u)]+[pad(np.linalg.qr(rng.normal(size=(D-2,R)))[0]) for _ in range(2)]

def data(rng,a,b,n):
    phi=rng.uniform(-np.pi,np.pi,n); r=rng.uniform(.45,1.1,n); omega=a+b*(r*r-.6)
    x=np.zeros((D,n)); x[:2]=r*np.array([np.cos(phi),np.sin(phi)])
    y=np.array([r*np.array([np.cos(phi+k*omega),np.sin(phi+k*omega)]) for k in range(1,129)])
    return x,y

def step(A,W,m,v,g,lr,i):
    for k,(p,d) in enumerate(zip((A,W),g)):
        m[k]=.9*m[k]+.1*d; v[k]=.999*v[k]+.001*d*d
        p-=lr*(m[k]/(1-.9**i)/(np.sqrt(v[k]/(1-.999**i))+1e-8)+.001*p)

def measure(A,W,x,y,us,causal=False):
    hs,_=forward(A,W,x,128); out=[]
    p=np.broadcast_to(np.eye(D),(16,D,D)).copy()
    for k in range(1,129):
        p=jac(A,W,hs[k-1][:,:16])@p
        if k in DEPTHS:
            h=hs[k][:2]; z=y[k-1]; ok=np.all((h>=0)==(z>=0),axis=0)
            phase=np.arctan2(h[1]*z[0]-h[0]*z[1],np.sum(h*z,axis=0))
            out.append(dict(n=int(ok.sum()),mse=float(np.mean((h-z)**2)),phase=float(np.mean(abs(phase))),radial=float(np.mean(abs(np.linalg.norm(h,axis=0)-np.linalg.norm(z,axis=0)))),gain=float(np.median(np.linalg.norm(p[:,:2,2:],ord=2,axis=(1,2))))))
    edits=[]
    if causal:
        h=hs[T]; dose=.05*np.linalg.norm(h,axis=0); coeff=np.array([1.,1.])/np.sqrt(2)
        for u in us:
            delta=(u@coeff)[:,None]*dose; variants=[]
            for sign in (-1,1):
                pert=h+sign*delta; err=float(np.max(abs(np.linalg.norm(pert-h,axis=0)-dose)))
                assert np.max(abs((pert-h)[:2]))<1e-12 and err<1e-12
                alt,_=forward(A,W,pert,128-T); row=[]
                for k in DEPTHS[1:]:
                    ref=np.all((hs[k][:2]>=0)==(y[k-1]>=0),axis=0)
                    new=np.all((alt[k-T][:2]>=0)==(y[k-1]>=0),axis=0)
                    row.append(dict(recovered=int((~ref&new).sum()),corrupted=int((ref&~new).sum()),n=int(new.sum())))
                variants.append(row)
            edits.append(variants)
    return dict(depth=out,edits=edits)

def self_test():
    rng=np.random.default_rng(4); A=rng.normal(0,.1,(D,D)); W=rng.normal(0,.1,(D,D)); x,y=data(rng,.7,.3,5)
    U=bases(A,W,x,rng)[0]; P=U@U.T/R
    for fn in (lambda a,w:task_grad(a,w,x,y[:T]),lambda a,w:reg_grad(a,w,x,P)):
        l,g,h=fn(A,W); da=rng.normal(size=A.shape); dw=rng.normal(size=W.shape); e=1e-6
        fd=(fn(A+e*da,W+e*dw)[0]-fn(A-e*da,W-e*dw)[0])/(2*e)
        assert abs(fd-np.sum(g*da)-np.sum(h*dw))<1e-8
    assert np.allclose(U.T@U,np.eye(R)) and np.all(U[:2]==0)
    z=rng.normal(size=(D,1)); e=1e-6
    fd=(forward(A,W,x[:,:1]+e*z,1)[0][1]-forward(A,W,x[:,:1]-e*z,1)[0][1])/(2*e)
    assert np.allclose(fd,jac(A,W,x[:,:1])[0]@z,atol=1e-8)

def run():
    roots=[]
    for seed in range(26121100,26121100+N):
        rng=np.random.default_rng(seed); a=rng.uniform(.2,1.25); b=rng.uniform(.1,.45)*rng.choice([-1,1]); x,y=data(rng,a,b,B); xe,ye=data(rng,a,b,E)
        A=.65*np.eye(D)+rng.normal(0,.1,(D,D)); W=rng.normal(0,.2,(D,D)); m=np.zeros((2,D,D)); v=m.copy()
        for i in range(1,WARM+1):
            _,ga,gw=task_grad(A,W,x,y[:T]); step(A,W,m,v,(ga,gw),.008,i)
        us=bases(A,W,x,rng); hs,_=forward(A,W,x,T); anchors=np.concatenate([hs[0][:,:8],hs[3][:,:8]],axis=1)
        hidden=np.eye(D)[:,2:]; P=np.stack([np.zeros((D,D))]*4+[u@u.T/R for u in us]+[hidden@hidden.T/(D-2)])
        aa=np.repeat(A[None,:,:],len(ARMS),axis=0); ww=np.repeat(W[None,:,:],len(ARMS),axis=0); m=np.repeat(m[:,None],len(ARMS),axis=1); v=np.repeat(v[:,None],len(ARMS),axis=1)
        hits=[{} for _ in ARMS]; warm=float(task_grad(A,W,x,y[:T])[0])
        for i in range(1,STEPS+1):
            loss,ga,gw=task_grad(aa,ww,x,y[:T]); _,ra,rw=reg_grad(aa,ww,anchors,P)
            for j in range(len(ARMS)):
                for threshold in THRESHOLDS:
                    if str(threshold) not in hits[j] and loss[j]<=threshold:
                        hits[j][str(threshold)]=(i-1,float(loss[j]),aa[j].copy(),ww[j].copy())
            lr=np.array([.002,.008,.02,.008 if i<=STEPS//2 else .002,.008,.008,.008,.008])[:,None,None]
            step(aa,ww,m,v,(ga+ra,gw+rw),lr,WARM+i)
        loss=task_grad(aa,ww,x,y[:T])[0]; arms={}
        for j,name in enumerate(ARMS):
            row=dict(loss=float(loss[j]),final=measure(aa[j],ww[j],xe,ye,us,causal=(name=='base')),matched={})
            for threshold in THRESHOLDS:
                k=str(threshold)
                if k not in hits[j] and loss[j]<=threshold: hits[j][k]=(STEPS,float(loss[j]),aa[j],ww[j])
                if k in hits[j]:
                    i,l,am,wm=hits[j][k]; row['matched'][k]=dict(step=i,loss=l,metrics=measure(am,wm,xe,ye,us))
            arms[name]=row
        roots.append(dict(seed=seed,angle=float(a),radial_phase=float(b),warm_loss=warm,arms=arms))
        print('root',seed,'done',flush=True,file=sys.stderr)
    return dict(experiment='BPD-RLG-02',evidence='development-only synthetic nonlinear proxy',python=platform.python_version(),numpy=np.__version__,source_sha256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),config=dict(D=D,T=T,N=N,B=B,E=E,R=R,warm=WARM,steps=STEPS,alpha=ALPHA,beta=BETA,depths=DEPTHS,arms=ARMS,thresholds=THRESHOLDS),roots=roots)

if __name__=='__main__':
    self_test(); print(json.dumps(run(),indent=2,allow_nan=False))
