"""GG-BPD-06. Exact shared backbone with orthogonal private directions."""
from core import *
import hashlib

def fit_shared(F,a,selected,V,routes,s):
    r=10-s;k=5-s;routes=routes.copy();target=F.sum(1);denom=float(np.sum(target**2));ids=[list(range(5)),list(range(s))+list(range(5,r))]
    def groups():return np.stack([np.einsum('nk,nkij->nij',routes[a]==j,F) for j in range(2)])
    hist=[]
    for _ in range(5):
        g=groups();param=torch.nn.Parameter(torch.tensor(V,dtype=torch.float64));opt=torch.optim.Adam([param],lr=.025);gt=torch.tensor(g);tt=torch.tensor(target);best=None
        for i in range(81):
            Q=torch.linalg.qr(param)[0];B=torch.stack([Q[:,idx] for idx in ids]);P=B@B.transpose(-1,-2);loss=((gt@P[:,None]).sum(0)-tt).square().sum()/denom;val=float(loss.detach())
            if best is None or val<best[0]:best=(val,Q.detach().numpy().copy())
            if i<80:opt.zero_grad();loss.backward();opt.step()
        V=best[1];B=np.stack([V[:,idx] for idx in ids]);P=projector(B)
        for op in range(A):
            ff=F[a==op];res=(g[:,a==op]@P[:,None]).sum(0)-target[a==op]
            for _ in range(3):
                changed=0
                for c in np.flatnonzero(selected[op]):
                    j=routes[op,c];delta=ff[:,c]@(P[1-j]-P[j]);cost=2*np.sum(res*delta)+np.sum(delta**2)
                    if cost < -1e-12:routes[op,c]=1-j;res+=delta;changed+=1
                if not changed:break
        hist.append(float(np.sum(((groups()@P[:,None]).sum(0)-target)**2)/denom))
    assert np.allclose(V.T@V,np.eye(r),atol=1e-9)
    assert np.allclose(np.linalg.svd(B[0].T@B[1],compute_uv=False),[1]*s+[0]*(5-s),atol=1e-9)
    assert np.all(np.diff(hist)<=1e-10)
    return V,B,routes,hist

def fit_sparse(F,a,selected,v,U):
    r=U.shape[1];atom=F@U;target=atom.sum(1);coef=v@U;masks=np.tile(mask_top(abs(coef),5).astype(bool),(A,1,1))
    for op in range(A):
        x=atom[a==op];res=np.einsum('nkoi,ki->noi',x,masks[op])-target[a==op]
        for _ in range(20):
            changed=0
            for c in np.flatnonzero(selected[op]):
                old=masks[op,c].copy();base=res-x[:,c]*old;cost=(2*base*x[:,c]+x[:,c]**2).sum((0,1));new=np.zeros(r,bool);new[np.argsort(cost,kind='stable')[:5]]=True
                if cost[new].sum()<cost[old].sum()-1e-12:masks[op,c]=new;res=base+x[:,c]*new;changed+=1
            if not changed:break
    assert np.all(masks.sum(-1)==5)
    return masks

def init_shared(B,C,s):
    l,_,rt=np.linalg.svd(B[0].T@B[1]);p=B[0]@l;q=B[1]@rt.T;S=np.linalg.qr(p[:,:s]+q[:,:s])[0] if s else np.empty((D,0));return np.linalg.qr(np.concatenate([S,p[:,s:],q[:,s:],topframe(C,D)],axis=1))[0][:,:10-s]

def fit(m,seed):
    h,q,pre,g,u,v,atoms,scores,_=setup(m,np.random.default_rng(seed+6100000),768,4);a=q[:,0].numpy();selected=mask_top(np.stack([scores[a==j].mean(0) for j in range(A)]),20).astype(bool);F=atoms*selected[a,:,None,None];M=F.sum(1);C=np.einsum('noi,noj->ij',M,M);weight=(scores*selected[a]).sum(0)/np.maximum((v*v).sum(1),1e-12)
    U0,r0=qframes(v,weight,seed+601,True);B,r,h=fit_signed(atoms,a,selected,U0,r0,True);U0d,r0d=qframes(v,weight,seed+602,False);Bd,rd,hd=fit_signed(atoms,a,selected,U0d,r0d,False)
    read={'free_overlap':chart_matrix(v,B,r,np.arange(A)),'disjoint':chart_matrix(v,Bd,rd,np.arange(A)),'full_selected':np.broadcast_to(v,(A,K,D)).copy()};info={'free_overlap':{'frames':B.tolist(),'routes':r.tolist(),'history':h,'spectrum':np.linalg.svd(B[0].T@B[1],compute_uv=False).tolist()},'disjoint':{'frames':Bd.tolist(),'routes':rd.tolist(),'history':hd}}
    for s in range(1,5):
        V,Bs,rs,hs=fit_shared(F,a,selected,init_shared(B,C,s),r,s);key=f'shared_{s}';read[key]=chart_matrix(v,Bs,rs,np.arange(A));info[key]={'basis':V.tolist(),'frames':Bs.tolist(),'routes':rs.tolist(),'history':hs,'spectrum':np.linalg.svd(Bs[0].T@Bs[1],compute_uv=False).tolist()}
    for rnk in range(5,11):
        U=topframe(C,rnk);read[f'global_{rnk}']=np.broadcast_to(v@projector(U),(A,K,D)).copy()
        if rnk>=6:
            support=fit_sparse(F,a,selected,v,U);read[f'sparse_{rnk}']=((v@U)[None,:,:]*support)@U.T
    E=np.einsum('nkoi,ki->nko',F,v)/np.maximum((v*v).sum(1)[None,:,None],1e-12)
    for name,vr in read.items():info.setdefault(name,{})['dev_nrmse']=float(np.linalg.norm(np.einsum('nko,nki->noi',E,vr[a])-M)/np.linalg.norm(M))
    return selected,read,info

@torch.no_grad()
def evaluate(m,seed,depth,selected,read):
    rng=np.random.default_rng(seed+6200000+depth);n=256;num=8;h,q,pre,g,u,v,atoms,_,_=setup(m,rng,n,depth);a=q[:,0].numpy();mask=selected[a];d=rng.normal(size=(n,D,num));d/=np.linalg.norm(d,axis=1,keepdims=True)
    def cont(z):
        for j in range(1,4):z=m.step(z,q[:,j,None].expand(n,num))
        return m.r(z).numpy().astype(float)
    def apply(delta,dose):
        dt=torch.tensor(T(delta)*dose,dtype=torch.float32);p,mi=cont(torch.tanh(pre[:,None,:]+dt)),cont(torch.tanh(pre[:,None,:]-dt));return (p-mi)/2
    exact=u@(v@d*g[:,:,None]);subset=u@(v@d*g[:,:,None]*mask[:,:,None]);delta={key:u@(vr[a]@d*g[:,:,None]*mask[:,:,None]) for key,vr in read.items()};out=[]
    for dose in [.15,.8,1.5]:
        target=apply(exact,dose);sub=apply(subset,dose);dt=torch.tensor(T(d)*dose,dtype=torch.float32);p,mi=cont(m.step(h[:,None,:]+dt,q[:,0,None].expand(n,num))),cont(m.step(h[:,None,:]-dt,q[:,0,None].expand(n,num)));assert np.linalg.norm((p-mi)/2-target)/np.linalg.norm(target)<2e-5
        metrics={}
        for key,dx in delta.items():
            pred=apply(dx,dose);metrics[key]={'nrmse':float(np.linalg.norm(pred-target)/np.linalg.norm(target)),'chart_nrmse':float(np.linalg.norm(pred-sub)/np.linalg.norm(sub))}
        out.append({'depth':depth,'dose':dose,'metrics':metrics})
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint-dir',type=Path,required=True);p.add_argument('--output',type=Path,default=Path('.'));p.add_argument('--seeds',nargs='+',type=int,default=list(range(401,407)));args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    for seed in args.seeds:
        path=args.checkpoint_dir/f'model_{seed}.pt';m=Model();m.load_state_dict(torch.load(path,weights_only=True));m.eval();sel,reads,info=fit(m,seed);rows=sum([evaluate(m,seed,dep,sel,reads) for dep in [12,20,32]],[]);result={'seed':seed,'checkpoint_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'selected':sel.astype(int).tolist(),'fit':info,'tests':rows};(args.output/f'shared_{seed}.json').write_text(json.dumps(result,indent=2));print(seed,{k:round(v['nrmse'],4) for k,v in rows[4]['metrics'].items()},flush=True)
if __name__=='__main__':main()
