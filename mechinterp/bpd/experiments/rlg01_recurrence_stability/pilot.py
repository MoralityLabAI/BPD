"""BPD-RLG-01: exploratory synthetic linear recurrence, no sealed data.
Run: OPENBLAS_NUM_THREADS=1 python pilot.py > results.json
"""
import json, numpy as np, platform, hashlib, pathlib, time
D,T,N,R,STEPS,WARM=10,6,12,2,800,100
DEPTHS=(6,8,16,32,64,128)
ARMS=('low','base','high','anneal','target','random1','random2','isotropic')
B=np.eye(D)[:,:2]; C=B.T

def loss_grad(A,Y):
    H=[np.broadcast_to(B,A.shape[:-2]+B.shape)]
    for _ in range(T): H.append(A@H[-1])
    E=[None]+[H[k][...,:2,:]-Y[k-1] for k in range(1,T+1)]
    loss=sum(np.sum(e*e,axis=(-2,-1)) for e in E[1:])/(4*T)
    G=np.zeros_like(A); adj=np.zeros_like(H[0])
    for k in range(T,0,-1):
        adj=adj.copy(); adj[...,:2,:]+=E[k]/(2*T)
        G+=adj@np.swapaxes(H[k-1],-1,-2)
        adj=np.swapaxes(A,-1,-2)@adj
    return loss,G

def basis(A,rng):
    # Training-horizon observability of hidden directions, frozen at warm checkpoint.
    p=np.eye(D); obs=[]
    for _ in range(T): p=A@p; obs.append(p[:2,2:])
    v=np.linalg.svd(np.concatenate(obs),full_matrices=False)[2][:R].T
    pad=lambda q:np.vstack((np.zeros((2,q.shape[1])),q))
    return pad(v),pad(np.linalg.qr(rng.normal(size=(D-2,R)))[0]),pad(np.linalg.qr(rng.normal(size=(D-2,R)))[0])

def measure(A,Y,x):
    if not np.isfinite(A).all(): return {'failed':True,'acc':[0.]*len(DEPTHS),'mse':[None]*len(DEPTHS),'rho':None,'train_loss':None,'gain64':None}
    y=A.copy(); acc=[]; mse=[]; p=np.eye(D); teacher=np.eye(2)
    for k in range(1,max(DEPTHS)+1):
        p=A@p; teacher=Y@teacher
        if k in DEPTHS:
            h=p[:2,:2]@x; z=teacher@x
            # exact 4-quadrant classification, common evaluation inputs within root
            acc.append(float(np.mean(np.all((h>=0)==(z>=0),axis=0))))
            mse.append(float(np.mean((h-z)**2)))
    return {'failed':False,'acc':acc,'mse':mse,'rho':float(max(abs(np.linalg.eigvals(A)))),'train_loss':float(loss_grad(A,np.array([np.linalg.matrix_power(Y,k) for k in range(1,T+1)]))[0]),'gain64':float(np.linalg.norm(np.linalg.matrix_power(A,64)[:2,2:],2))}

def edited(A,U,dose):
    delta=A@U@U.T; norm=np.linalg.norm(delta); return A-dose*delta/norm if norm>1e-12 else A.copy()

def run():
    roots=[]
    for root in range(N):
        rng=np.random.default_rng(26012100+root)
        angle=rng.uniform(.20,1.25); Y=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
        targets=np.array([np.linalg.matrix_power(Y,k) for k in range(1,T+1)])
        A=.55*np.eye(D)+rng.normal(0,.13,(D,D))
        for _ in range(WARM): A-=.025*loss_grad(A,targets)[1]
        u,v,w=basis(A,rng); hidden=np.eye(D)[:,2:]; P=np.stack([np.zeros((D,D))]*4+[u@u.T/R,v@v.T/R,w@w.T/R,hidden@hidden.T/(D-2)])
        aa=np.repeat(A[None,:,:],len(ARMS),axis=0); failed=np.zeros(len(ARMS),bool)
        for step in range(STEPS):
            lr=np.array([.025,.1,.25,.1 if step<400 else .025,.1,.1,.1,.1])[:,None,None]
            _,g=loss_grad(aa,targets); g+=.04*(aa@P)
            aa-=lr*g
            bad=(~np.isfinite(aa).all(axis=(1,2)))|(np.max(abs(aa),axis=(1,2))>5)
            failed|=bad; aa[failed]=0
        phase=rng.uniform(-np.pi,np.pi,256); x=np.array([np.cos(phase),np.sin(phase)])
        metrics={arm:measure(a if not fail else np.full_like(a,np.nan),Y,x) for arm,a,fail in zip(ARMS,aa,failed)}
        # Causal equal-Frobenius-dose weight edits on the common unregularized baseline.
        a=aa[1]; dose=.05*np.linalg.norm(a)
        edits={name:measure(edited(a,q,dose),Y,x) for name,q in [('target',u),('random1',v),('random2',w)]} if not failed[1] else {}
        if edits:
            for name,q in [('target',u),('random1',v),('random2',w)]: edits[name]['dose']=float(np.linalg.norm(edited(a,q,dose)-a))
        roots.append({'seed':26012100+root,'angle':float(angle),'arms':metrics,'edits':edits})
    return {'experiment':'BPD-RLG-01','evidence':'development pilot only','python':platform.python_version(),'numpy':np.__version__,'source_sha256':hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),'config':{'D':D,'T':T,'N':N,'rank':R,'steps':STEPS,'warm':WARM,'depths':DEPTHS,'arms':ARMS},'roots':roots}

def self_test():
    rng=np.random.default_rng(1); A=rng.normal(0,.1,(D,D)); Y=rng.normal(0,.1,(T,2,2)); V=rng.normal(size=(D,D)); eps=1e-6
    l,g=loss_grad(A,Y); fd=(loss_grad(A+eps*V,Y)[0]-loss_grad(A-eps*V,Y)[0])/(2*eps)
    assert abs(fd-np.sum(g*V))<1e-8
    u,v,w=basis(A,rng)
    for q in (u,v,w):
        assert np.allclose(q.T@q,np.eye(R)); assert np.allclose(C@q,0)
        assert np.isclose(np.linalg.norm(edited(A,q,.05)-A),.05)
    assert np.allclose(loss_grad(np.stack([A,A]),Y)[0],[l,l])

if __name__=='__main__':
    self_test(); print(json.dumps(run(),indent=2,allow_nan=False))
