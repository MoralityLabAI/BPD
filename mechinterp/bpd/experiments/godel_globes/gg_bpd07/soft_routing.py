"""GG-BPD-07: frozen atlas, full leave-one-instruction-out crossover.
Only a diagnostic oracle uses future Jacobians at test time. Finite forecasts
compress a single input pulse; the clean preactivation and suffix stay exact.
"""
import sys
from pathlib import Path
if not (Path(__file__).parent / "core.py").exists():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "gg_bpd06"))
from core import *
from transfer import samples
from shared_atlas import fit_sparse


def features(m,h,pre,g,u,v):
    gain=1-np.tanh(pre.detach().numpy().astype(float))**2
    W=g[:,None,:]*gain[:,:,None]*u[None,:,:]
    E=np.einsum('od,ndk->nko',m.r.weight.detach().numpy().astype(float),W)
    vn=(v*v).sum(1)
    mag=(W*W).sum(1)*vn
    inst=(E*E).sum(2)*vn
    act=(h.numpy()@v.T)**2*g*g*(u*u).sum(0)
    return np.stack([mag,inst,act,np.broadcast_to(g*g,mag.shape)],-1),E


def fit_scores(X,y):
    # Component intercept + shared coefficients, no instruction IDs.
    scale=np.maximum(np.median(X,axis=(0,1)),1e-12)
    F=np.log1p(X/scale); ym=np.log(np.maximum(y,1e-12))
    fm=F.mean(0); bm=ym.mean(0); z=(F-fm).reshape(-1,F.shape[-1]); b=(ym-bm).ravel()
    beta=np.linalg.solve(z.T@z+10*np.eye(z.shape[1]),z.T@b)
    return scale,fm,bm,beta


def predict_scores(X,fit):
    scale,fm,bm,beta=fit
    return (np.log1p(X/scale)-fm)@beta+bm


def learn_atlas(m,seed,op,n=384):
    h,q,pre,g,u,v,atoms,scores=samples(m,np.random.default_rng(7100000+seed*7+op),n,4,op)
    X,E=features(m,h,pre,g,u,v);fit=fit_scores(X,scores)
    sel=mask_top(predict_scores(X,fit),20).astype(bool)
    F=atoms*sel[:,:,None,None]; M=F.sum(1); C=np.einsum('noi,noj->ij',M,M)
    w=(scores*sel).sum(0)/np.maximum((v*v).sum(1),1e-12)
    U0,r0=qframes(v,w,seed*7+op,True)
    a=np.zeros(n,int); allsel=np.ones((A,K),bool)
    # fit_signed sees only preselected writes, so zeroed components cannot alter loss.
    B,r,hist=fit_signed(F,a,allsel,U0,r0,True);r=r[0]
    # Both share the actual union span; PCA rotates within it.
    Q,S,_=np.linalg.svd(np.concatenate(B,axis=1),full_matrices=False)
    if S[-1]<1e-8: raise ValueError('rank deficient union')
    Q=Q@topframe(Q.T@C@Q,10)
    P=topframe(C,10)
    masks=fit_sparse(F,a,allsel,v,Q)[0]; masks_p=fit_sparse(F,a,allsel,v,P)[0]
    fixed=mask_top(scores.mean(0)[None],20).astype(bool)[0]
    return dict(fit=fit,B=B,r=r,Q=Q,P=P,masks=masks,masks_p=masks_p,fixed=fixed,hist=hist)


def route_globe(E,v,B,sel,r,steps=2):
    # Exact signed residual reduction under the one-step reader proxy.
    V=np.stack([v@projector(b) for b in B]); n=len(E)
    routes=np.broadcast_to(r,(n,K)).copy(); rows=np.arange(n)
    W=V[routes,np.arange(K)]; Eg=E*sel[:,:,None]
    res=np.einsum('nko,nki->noi',Eg,W-v)
    for _ in range(steps):
        for c in range(K):
            old=routes[:,c]; d=Eg[:,c,:,None]*(V[1-old,c]-V[old,c])[:,None,:]
            use=sel[:,c] & ((2*res*d+d*d).sum((1,2)) < -1e-12)
            res+=d*use[:,None,None];routes[:,c]=np.where(use,1-old,old)
    return V[routes,np.arange(K)],routes


def route_sparse(E,v,Q,sel,mask,steps=2):
    V=v@Q; Eg=E*sel[:,:,None]; n=len(E)
    masks=np.broadcast_to(mask,(n,K,10)).copy();target=np.einsum('nko,ki->noi',Eg,V)
    res=np.einsum('nko,nki->noi',Eg,V*masks)-target
    for _ in range(steps):
        for c in range(K):
            x=Eg[:,c,:,None]*V[c][None,None,:];old=masks[:,c];base=res-x*old[:,None,:]
            cost=(2*base*x+x*x).sum(1);new=mask_top(-cost,5).astype(bool)
            use=sel[:,c] & ((cost*(new.astype(int)-old.astype(int))).sum(1)<-1e-12)
            masks[:,c]=np.where(use[:,None],new,old);res=base+x*masks[:,c,None,:]
    assert np.all(masks.sum(-1)==5)
    return (V*masks)@Q.T,masks


@torch.no_grad()
def evaluate(m,seed,op,atlas,depth,novel,n=192):
    rng=np.random.default_rng(7200000+seed*7+op+1000*depth)
    h,q,pre,g,u,v,atoms,scores=samples(m,rng,n,depth,op,novel)
    X,E=features(m,h,pre,g,u,v);Efuture=np.einsum('nkoi,ki->nko',atoms,v)/np.maximum((v*v).sum(1)[None,:,None],1e-12)
    ss={k:mask_top(s,20).astype(bool) for k,s in [('activation',X[:,:,2]),('instant',X[:,:,1]),('learned',predict_scores(X,atlas['fit'])),('oracle',scores)]}
    ss['fixed']=np.broadcast_to(atlas['fixed'],(n,K)); ss['random']=mask_top(rng.random((n,K)),20).astype(bool)
    assert all(np.all(s.sum(1)==20) for s in ss.values())
    B,r,Q,P=atlas['B'],atlas['r'],atlas['Q'],atlas['P']; masks=atlas['masks'];mp=atlas['masks_p']; Vg=chart_matrix(v,B,r[None,:],np.array([0]))[0]
    Vs=(v@Q*masks)@Q.T;Vp=(v@P*mp)@P.T
    d=rng.normal(size=(n,D,8));d/=np.linalg.norm(d,axis=1,keepdims=True)
    def cont(z):
        for j in range(1,4):z=m.step(z,q[:,j,None].expand(n,8))
        return m.r(z).numpy().astype(float)
    def pulse(dx):
        dt=torch.tensor(T(dx)*.8,dtype=torch.float32)
        return (cont(torch.tanh(pre[:,None,:]+dt))-cont(torch.tanh(pre[:,None,:]-dt)))/2
    target=pulse(u@(v@d*g[:,:,None]));den=np.linalg.norm(target)
    dt=torch.tensor(T(d)*.8,dtype=torch.float32); direct=(cont(m.step(h[:,None,:]+dt,q[:,0,None].expand(n,8)))-cont(m.step(h[:,None,:]-dt,q[:,0,None].expand(n,8))))/2
    assert np.linalg.norm(direct-target)/den<2e-5
    def score(read,s):return float(np.linalg.norm(pulse(u@(read@d*g[:,:,None]*s[:,:,None]))-target)/den)
    metrics={}
    for key,s in ss.items():
        metrics['full_'+key]=score(v,s);metrics['globe_static_'+key]=score(Vg,s);metrics['sparse_static_'+key]=score(Vs,s)
    s=ss['learned']; dg,dr=route_globe(E,v,B,s,r);ds,dm=route_sparse(E,v,Q,s,masks);dp,_=route_sparse(E,v,P,s,mp)
    metrics.update(globe_dynamic=score(dg,s),sparse_dynamic=score(ds,s),sparse_pca_dynamic=score(dp,s),sparse_pca_static=score(Vp,s),global10=score(v@projector(Q),s))
    # Same destination-information diagnostic for both; true delayed Jacobian unavailable to primary router.
    s=ss['oracle'];og,_=route_globe(Efuture,v,B,s,r);os,_=route_sparse(Efuture,v,Q,s,masks)
    metrics.update(globe_oracle=score(og,s),sparse_oracle=score(os,s))
    changed=float(np.sum((dr!=r)*ss['learned'])/np.sum(ss['learned']));sc=float(np.sum(np.any(dm!=masks,axis=-1)*ss['learned'])/np.sum(ss['learned']))
    return dict(depth=depth,novel=novel,metrics=metrics,globe_route_change=changed,sparse_route_change=sc)


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint-dir',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--seeds',nargs='+',type=int,default=list(range(401,407)));p.add_argument('--ops',nargs='+',type=int,default=list(range(A)));args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    for seed in args.seeds:
        path=args.checkpoint_dir/f'model_{seed}.pt';m=Model();m.load_state_dict(torch.load(path,weights_only=True));m.eval()
        for op in args.ops:
            out=args.output/f'fold_{seed}_{op}.json'
            if out.exists():continue
            atlas=learn_atlas(m,seed,op);z=dict(seed=seed,excluded=op,checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),principal_cosines=np.linalg.svd(atlas['B'][0].T@atlas['B'][1],compute_uv=False).tolist(),B=atlas['B'].tolist(),score_beta=atlas['fit'][-1].tolist(),fit_history=atlas['hist'],tests=[evaluate(m,seed,op,atlas,d,n) for d in [12,20] for n in [False,True]])
            out.write_text(json.dumps(z,indent=2));print(seed,op,{k:round(z['tests'][-1]['metrics'][k],3) for k in ['full_fixed','full_learned','globe_dynamic','sparse_dynamic','sparse_pca_dynamic']},flush=True)
if __name__=='__main__':main()
