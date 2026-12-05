"""Exploratory soft gluing after the primary routing crossover.
Derived geodesic charts cost five coefficients and ceil(log2(count)) route bits.
Only the instantaneous reader determines routing at evaluation time.
"""
from soft_routing import *

def geodesic(B,count):
    l,s,rt=np.linalg.svd(B[0].T@B[1]); p=B[0]@l;q=B[1]@rt.T
    th=np.arccos(np.clip(s,0,1)); st=np.sin(th)
    if min(st)<1e-9: raise ValueError('ill-conditioned principal angle')
    e=(q-p*s)/st
    W=np.stack([p*np.cos(a*th)+e*np.sin(a*th) for a in np.linspace(0,1,count)])
    assert np.allclose(T(W)@W,np.eye(5),atol=1e-8)
    assert np.allclose(projector(W)[[0,-1]],projector(B),atol=1e-8)
    return W

def multi_route(E,v,B,sel,r,steps=2):
    # Start at the same two endpoints as the primary experiment.
    V=v@projector(B);n=len(E);k=len(B);routes=np.broadcast_to(r*(k-1),(n,K)).copy();Eg=E*sel[:,:,None]
    res=np.einsum('nko,nki->noi',Eg,V[routes,np.arange(K)]-v)
    for _ in range(steps):
        for c in range(K):
            old=routes[:,c]; base=res-Eg[:,c,:,None]*(V[old,c]-v[c])[:,None,:]
            # Squared costs over candidate charts; same signed reader as primary.
            ds=Eg[:,c,None,:,None]*(V[:,c]-v[c])[None,:,None,:]
            costs=(2*base[:,None]*ds+ds*ds).sum((2,3));new=costs.argmin(1)
            use=sel[:,c] & (costs[np.arange(n),new]<costs[np.arange(n),old]-1e-12)
            routes[:,c]=np.where(use,new,old);res=base+ds[np.arange(n),routes[:,c]]
    return V[routes,np.arange(K)],routes

@torch.no_grad()
def eval_geo(m,seed,op,atlas,depth,n=192):
    rng=np.random.default_rng(7200000+seed*7+op+1000*depth)
    h,q,pre,g,u,v,atoms,scores=samples(m,rng,n,depth,op,True)
    X,E=features(m,h,pre,g,u,v);sel=mask_top(predict_scores(X,atlas['fit']),20).astype(bool)
    rng.random((n,K)) # same draw as main experiment
    d=rng.normal(size=(n,D,8));d/=np.linalg.norm(d,axis=1,keepdims=True)
    def cont(z):
        for j in range(1,4):z=m.step(z,q[:,j,None].expand(n,8))
        return m.r(z).numpy().astype(float)
    def pulse(dx):
        dt=torch.tensor(T(dx)*.8,dtype=torch.float32)
        return (cont(torch.tanh(pre[:,None,:]+dt))-cont(torch.tanh(pre[:,None,:]-dt)))/2
    target=pulse(u@(v@d*g[:,:,None]));den=np.linalg.norm(target);z={}
    for k in [2,3,5]:
        B=geodesic(atlas['B'],k);vr,route=multi_route(E,v,B,sel,atlas['r']);p=pulse(u@(vr@d*g[:,:,None]*sel[:,:,None]));z[str(k)]={'nrmse':float(np.linalg.norm(p-target)/den),'interior_fraction':float(np.sum((route>0)&(route<k-1)&sel)/sel.sum())}
    return z

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint-dir',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--primary',type=Path,required=True);args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    for seed in range(401,407):
        m=Model();m.load_state_dict(torch.load(args.checkpoint_dir/f'model_{seed}.pt',weights_only=True));m.eval()
        for op in range(A):
            out=args.output/f'geo_{seed}_{op}.json';
            if out.exists():continue
            a=learn_atlas(m,seed,op);z={str(dep):eval_geo(m,seed,op,a,dep) for dep in [12,20]}
            ref=json.loads((args.primary/f'fold_{seed}_{op}.json').read_text())
            for d in [12,20]:
                r=next(t['metrics']['globe_dynamic'] for t in ref['tests'] if t['depth']==d and t['novel']);assert abs(r-z[str(d)]['2']['nrmse'])<1e-7,(r,z[str(d)])
            out.write_text(json.dumps(z,indent=2));print(seed,op,z['20'],flush=True)
if __name__=='__main__':main()
