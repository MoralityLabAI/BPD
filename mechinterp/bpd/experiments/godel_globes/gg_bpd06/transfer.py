"""Leave-one-instruction-out atlas fit; model itself previously trained all six.
One held-out instruction per checkpoint; not a zero-shot reasoning claim.
"""
from shared_atlas import *

@torch.no_grad()
def samples(m,rng,n,depth,excluded,test=False):
    allowed=np.array([i for i in range(A) if i!=excluded]);x=torch.tensor(rng.integers(0,2,(n,N)),dtype=torch.float32);a=torch.tensor(rng.choice(allowed,(n,depth+4)));h=m.run(x,a[:,:depth])[:,-1];q=a[:,depth:].clone()
    if test:q[:,0]=excluded
    H,J=trace(m,h,q);R=m.r.weight.numpy().astype(float);u=m.u.weight.numpy().astype(float);v=m.v.weight.numpy().astype(float);g=m.g(q[:,0]).numpy().astype(float);pre=m.u(m.v(h)*m.g(q[:,0]))+m.b(q[:,0]);gain=1-H[:,1]**2;tail=np.broadcast_to(R,(n,N,D)).copy()
    for j in range(3,0,-1):tail=tail@J[:,j]
    E=(tail*gain[:,None,:])@u*g[:,None,:];atoms=E.transpose(0,2,1)[:,:,:,None]*v[None,:,None,:];score=(atoms**2).sum((2,3));return h,q,pre,g,u,v,atoms,score

def fit_transfer(m,seed,op):
    h,q,pre,g,u,v,atoms,scores=samples(m,np.random.default_rng(seed+6300000),768,4,op);a=np.zeros(len(q),int);mask=mask_top(scores.mean(0)[None],20).astype(bool)[0];sel=np.broadcast_to(mask,(A,K)).copy();F=atoms*mask[None,:,None,None];M=F.sum(1);C=np.einsum('noi,noj->ij',M,M);w=(scores*mask).sum(0)/np.maximum((v*v).sum(1),1e-12)
    U0,r0=qframes(v,w,seed+631,True);B,r,h=fit_signed(atoms,a,sel,U0,r0,True);reads={'free_overlap':chart_matrix(v,B,r,np.array([0]))[0],'full_selected':v}
    for s in [2,3]:
        V,Bs,rs,hs=fit_shared(F,a,sel,init_shared(B,C,s),r,s);reads[f'shared_{s}']=chart_matrix(v,Bs,rs,np.array([0]))[0]
        U=topframe(C,10-s);support=fit_sparse(F,a,sel,v,U);reads[f'sparse_{10-s}']=((v@U)*support[0])@U.T;reads[f'global_{10-s}']=v@projector(U)
    U=topframe(C,5);reads['global_5']=v@projector(U);return mask,reads

@torch.no_grad()
def test_transfer(m,seed,op,mask,reads,novel):
    rng=np.random.default_rng(seed+6400000);n=256;num=8;h,q,pre,g,u,v,atoms,s=samples(m,rng,n,20,op,novel);d=rng.normal(size=(n,D,num));d/=np.linalg.norm(d,axis=1,keepdims=True)
    def cont(z):
        for j in range(1,4):z=m.step(z,q[:,j,None].expand(n,num))
        return m.r(z).numpy().astype(float)
    def apply(delta):
        dt=torch.tensor(T(delta)*.8,dtype=torch.float32);return (cont(torch.tanh(pre[:,None,:]+dt))-cont(torch.tanh(pre[:,None,:]-dt)))/2
    exact=apply(u@(v@d*g[:,:,None]));subset=apply(u@(v@d*g[:,:,None]*mask[None,:,None]));metrics={}
    for key,vr in reads.items():
        pred=apply(u@(vr@d*g[:,:,None]*mask[None,:,None]));metrics[key]={'nrmse':float(np.linalg.norm(pred-exact)/np.linalg.norm(exact)),'chart_nrmse':float(np.linalg.norm(pred-subset)/np.linalg.norm(subset))}
    return metrics

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint-dir',type=Path,required=True);p.add_argument('--output',type=Path,default=Path('.'));args=p.parse_args()
    for seed in range(401,407):
        op=seed-401;m=Model();path=args.checkpoint_dir/f'model_{seed}.pt';m.load_state_dict(torch.load(path,weights_only=True));m.eval();mask,reads=fit_transfer(m,seed,op);z={'seed':seed,'heldout_first_operation':names[op],'operation_id':op,'selected':mask.astype(int).tolist(),'checkpoint_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'seen':test_transfer(m,seed,op,mask,reads,False),'heldout':test_transfer(m,seed,op,mask,reads,True)};(args.output/f'transfer_{seed}.json').write_text(json.dumps(z,indent=2));print(seed, names[op],{k:round(v['nrmse'],4) for k,v in z['heldout'].items()},flush=True)
