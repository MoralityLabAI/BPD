"""JESTA-08: causal episode-switch Gaussian bank, posterior-moment ridge memory."""
import hashlib,json,sys
import numpy as np
R,K,L,D,A=64,4,24,4,3
ARMS=('global','generic','moment','means','hard','cue','learned','shuffle0','shuffle1','feedback','oracle')
I=np.eye(D)

def sha(*xs):
    h=hashlib.sha256()
    for x in xs:h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()
def outer(a,b):return a[..., :,None]*b[...,None,:]
def tr(a):return a.swapaxes(-1,-2)
def mv(a,b):return (a@b[...,None])[...,0]
def sym(a):return (a+tr(a))*.5
def softmax(v):
    e=np.exp(v-v.max(-1,keepdims=True));return e/e.sum(-1,keepdims=True)
def template(i):
    r=np.random.default_rng(26150000+i);a=np.linalg.qr(r.normal(size=(D,D)))[0]*.65;b=r.normal(0,.35,(D,A));c=r.normal(size=(8,D));c/=np.linalg.norm(c,axis=-1,keepdims=True);return a,b,c

def world(i,seed,cycles,shift):
    a,b,c=template(i);r=np.random.default_rng(int(seed));aa=a+r.normal(0,.20,(K,D,D));aa*=np.minimum(1,.94/np.linalg.norm(aa,ord=2,axis=(1,2)))[:,None,None];bb=b+r.normal(0,.34,(K,D,A));w=np.concatenate((aa,bb),-1)
    keys=r.normal(size=(K,8));keys/=np.linalg.norm(keys,axis=-1,keepdims=True);order=np.concatenate([r.permutation(K) for _ in range(cycles)]);n=len(order)*L;mode=np.repeat(order,L);x=np.zeros((n+1,D));x[0]=r.normal(0,.5,D);u=r.normal(0,.8,(n,A));cue=[]
    for j,k in enumerate(order):
        v=keys[k]+r.normal(0,.28 if shift else .14,8);cue.append(v/np.linalg.norm(v))
    for t,k in enumerate(mode):x[t+1]=w[k]@np.r_[x[t],u[t]]+r.normal(0,.06,D)
    idx=np.array([r.choice(8,2,False) for _ in range(n)]);sd=.16 if shift else .08
    obs=np.tanh(np.einsum('ntd,nd->nt',c[idx],x[1:])+r.normal(0,sd,(n,2)));obs=np.arctanh(np.clip(obs,-.9999,.9999));visible=np.array([((t%L)>= (8 if shift else 3)) and (t%L< (15 if shift else 19) or t%L>=21) for t in range(n)]);obs[~visible]=0
    return x,u,np.array(cue),obs,idx,visible,order,w,c,np.array(sd)
def dataset(seeds,cycles,shift):
    rows=[world(i,s,cycles,shift) for i,row in enumerate(seeds) for s in row];return [np.stack(v).reshape(*seeds.shape,*v[0].shape) for v in zip(*rows)],[sha(*v) for v in rows]

def fitbank(td):
    x,u,keys,o,idx,vis,order,ww,c,sd=td;f=np.concatenate((x[:,:,:-1],u),-1).reshape(R,-1,D+A);y=x[:,:,1:].reshape(R,-1,D);G=tr(f)@f/f.shape[1]+.1*np.eye(D+A);W=tr(np.linalg.solve(tr(f)@f+.1*G,tr(f)@y));e=y-mv(W[:,None],f);Q=tr(e)@e/e.shape[1]+.003*I
    # Root-specific sensors are fitted on only the observed training channels.
    C=np.zeros((R,8,D));noise=np.zeros((R,8))
    for k in range(8):
        m=(idx==k)&vis[...,None];X=x[:,:,1:,None,:]*m[...,None];X=X.reshape(R,-1,D);Y=(o*m).reshape(R,-1);C[:,k]=np.linalg.solve(tr(X)@X+.1*I,(tr(X)@Y[...,None]))[...,0];e=np.einsum('rd,rbtd->rbt',C[:,k],x[:,:,1:])[...,None]-o;noise[:,k]=np.maximum(.002,(e**2*m).sum((1,2,3))/m.sum((1,2,3)))
    # Generic bank from first training world; true state labels only in training.
    ff=f.reshape(R,4,8,L,7)[:,0];yy=y.reshape(R,4,8,L,4)[:,0];bank=(yy.swapaxes(-1,-2)@ff+6*W[:,None]@G[:,None])@np.linalg.inv(tr(ff)@ff+6*G[:,None])
    # Fit per-root supervised cue-pair scorer; train same-mode labels only.
    ix,iy=np.triu_indices(8,1);a,b=keys[:,:,ix],keys[:,:,iy];feat=pair(a,b).reshape(R,-1,18);label=(order[:,:,ix]==order[:,:,iy]).reshape(R,-1);w=np.zeros((R,18));
    for _ in range(80):
        z=np.einsum('rni,ri->rn',feat,w);p=1/(1+np.exp(-np.clip(z,-30,30)));grad=np.einsum('rni,rn->ri',feat,p-label)/feat.shape[1]+.01*w;w-=.4*grad
    return W,G,Q,C,noise,bank,w

def pair(a,b):
    prod=a*b;return np.concatenate((np.ones_like(prod[...,:1]),prod.sum(-1,keepdims=True),prod,np.abs(a-b)),-1)

def update(mu,P,W,Q,C,noise,u,obs,visible):
    # Each branch has its own Gaussian posterior; log likelihood includes logdet.
    a=W[...,:D];p=mv(a,mu)+mv(W[...,D:],u);V=sym(a@P@tr(a)+Q)
    if visible:
        cp=C@V;S=sym(cp@tr(C)+noise);k=tr(np.linalg.solve(S,cp));e=obs-mv(C,p);m=p+mv(k,e);j=I-k@C;P1=sym(j@V@tr(j)+k@noise@tr(k));ll=-.5*(np.linalg.slogdet(S)[1]+np.sum(e*np.linalg.solve(S,e[...,None])[...,0],-1))
    else:m,P1,ll=p,V,np.zeros(p.shape[:-1])
    # one-step conditional smoothing of x_t with current observation x_{t+1} signal
    J=tr(np.linalg.solve(V,a@P));sm=mu+mv(J,m-p);Ps=sym(P+J@(P1-V)@tr(J));cross=P1@tr(J)
    return m,P1,ll,sm,Ps,cross

def moments(m,P,sm,Ps,cross,u,pi,with_cov):
    f=np.concatenate((sm,np.broadcast_to(u,(*sm.shape[:-1],A))),-1);ff=outer(f,f);yf=outer(m,f)
    if with_cov:ff[...,:D,:D]+=Ps;yf[...,:,:D]+=cross
    return np.sum(pi[...,None,None]*ff,axis=1),np.sum(pi[...,None,None]*yf,axis=1)
def mixture(mu,P,pi):
    m=np.sum(pi[...,None]*mu,axis=1);cov=np.sum(pi[...,None,None]*(P+outer(mu-m[:,None],mu-m[:,None])),axis=1);return m,sym(cov)
def solveop(ff,yf,W,G):return (yf+6*W@G)@np.linalg.inv(ff+6*G)

def gauge(j):
    qs=[]
    for i in range(R):
        r=np.random.default_rng(26154000+32*i+j);a=np.linalg.qr(r.normal(size=(D,D)))[0];b=np.linalg.qr(r.normal(size=(D,D)))[0];qs.append(a@np.diag([.25,.63,1.6,4])@b)
    q=np.stack(qs);p=np.broadcast_to(np.eye(7),(R,7,7)).copy();p[:,:4,:4]=q;return q,p

def reader(data,fit,arm,shared=None,transport=False,mutate=False):
    x,u,cue,o,idx,vis,order,truew,truec,sd=[v[:,0].copy() for v in data];n=u.shape[1];W0,G0,Q0,C0,r0,bank,scorer=fit
    if mutate:o[:,181:]+=2*vis[:,181:,None]
    mu=np.zeros((R,D));P=np.broadcast_to(I,(R,D,D)).copy();cache=[];own=[];rng=np.random.default_rng(26155000+(1 if arm=='shuffle1' else 0));oldq=np.broadcast_to(I,(R,D,D));oldp=np.broadcast_to(np.eye(7),(R,7,7));out=[];pis=[];cache_trace=[];fftrace=[];maxdev=0.;mincov=1e10;updates=0;branches=0
    for j in range(n//L):
        q,p=gauge(j) if transport else (oldq,oldp);rel=q@np.linalg.inv(oldq);relp=p@np.linalg.inv(oldp);mu=mv(rel,mu);P=rel@P@tr(rel);cache=[(key,rel@v@np.linalg.inv(relp)) for key,v in cache];oldq,oldp=q,p;qi=np.linalg.inv(q);pii=np.linalg.inv(p)
        W=q@W0@pii;G=p@G0@tr(p);Q=q@Q0@tr(q);C=C0@qi
        vals=cache if shared is None else [(key,q@v@pii) for key,v in shared[j]]
        if arm=='generic':vals=[(np.zeros((R,8)),q@v@pii) for v in bank.transpose(1,0,2,3)]
        if arm=='oracle':
            v=q@truew[np.arange(R),order[:,j]]@pii;models=v[:,None];prob=np.ones((R,1));Q=q@(.06**2*I)@tr(q);C=truec@qi;noise=np.repeat(sd[:,None]**2,8,axis=1)
        elif arm=='global' or not vals:models=W[:,None];prob=np.ones((R,1));noise=r0
        else:
            keys,v=map(lambda a:np.stack(a,1),zip(*vals));m=len(vals);noise=r0
            log=12*np.einsum('rki,ri->rk',keys,cue[:,j]);
            if arm=='learned':log=np.einsum('rki,ri->rk',pair(keys,np.broadcast_to(cue[:,j,None],keys.shape)),scorer)
            if arm=='generic':log=np.zeros_like(log)
            if arm.startswith('shuffle'):
                perm=rng.random((R,m)).argsort(-1);v=np.take_along_axis(v,perm[...,None,None],1)
            prob=np.concatenate((np.full((R,1),.15),.85*softmax(log)),1);models=np.concatenate((W[:,None],v),1)
            if arm=='hard':prob=np.eye(m+1)[np.argmax(prob,axis=1)]
        # All bank arms execute all present branches, even hard one-hot.
        k=models.shape[1];bmu=np.broadcast_to(mu[:,None],(R,k,D)).copy();bP=np.broadcast_to(P[:,None],(R,k,D,D)).copy();ff=np.zeros((R,7,7));yf=np.zeros((R,D,7));prior=prob.copy()
        for t in range(j*L,(j+1)*L):
            ct=C[np.arange(R)[:,None],idx[:,t]][:,None];rn=np.eye(2)*noise[np.arange(R)[:,None],idx[:,t]][:,None,None,:];ub=u[:,t,None,:];m,P1,ll,sm,Ps,cross=update(bmu,bP,models,Q[:,None],ct,rn,ub,o[:,t,None],bool(vis[0,t]));assert np.all(vis[:,t]==vis[0,t])
            if arm not in ('cue','hard') and vis[0,t]:prob=softmax(np.log(np.maximum(prob,1e-300))+ll)
            else:prob=prior.copy() if arm in ('cue','hard') else prob
            z,V=mixture(m,P1,prob);out.append(mv(qi,z));pis.append(prob.copy());mincov=min(mincov,float(np.linalg.eigvalsh(V).min()));assert np.max(np.abs(prob.sum(-1)-1))<1e-12 and np.isfinite(V).all()
            a,b=moments(m,P1,sm,Ps,cross,ub,prob,arm!='means');ff+=a;yf+=b;bmu,bP=m,P1;mu,P=z,V;updates+=int(vis[0,t])*k;branches+=k
        op=solveop(ff,yf,W,G);maxdev=max(maxdev,float(np.linalg.norm(qi@op@p-W0,axis=(1,2)).max()));assert np.linalg.eigvalsh(sym(ff)).min()>-1e-8
        own.append((cue[:,j],qi@op@p));cache=(cache+[(cue[:,j],op)])[-8:];cache_trace.append(qi@op@p);fftrace.append(np.linalg.inv(p)@ff@tr(np.linalg.inv(p)))
    assert mincov>-1e-8
    # Each tuple contains only operators completed strictly before episode j.
    history=[own[max(0,j-8):j] for j in range(n//L)];return np.stack(out,1),pis,history,np.stack(cache_trace,1),np.stack(fftrace,1),dict(max_operator_deviation=maxdev,min_cov_eigenvalue=mincov,branch_steps=branches,measurement_updates=updates)

def score(pred,data):
    x=data[0][:,0,1:];vis=data[5][:,0];e=np.mean((pred-x)**2,-1)[:,K*L:];b=e/(e+.05);early=np.arange(e.shape[1])%L<8;black=~vis[:,K*L:];return np.stack((b[:,early].mean(1),b.mean(1),e[:,early].mean(1),e.mean(1),(e*black).sum(1)/black.sum(1)),-1)

def run_condition(data,fit):
    glob=reader(data,fit,'global');# Recompute mean-only bank using same fixed global KF trajectory.
    meanwriter=reader(data,fit,'means',shared=[[] for _ in glob[2]])
    out={};ds={};preds={}
    for arm in ARMS:
        a=glob if arm=='global' else reader(data,fit,arm,shared=None if arm in ('feedback','generic','oracle') else meanwriter[2] if arm=='means' else glob[2]);preds[arm]=a;out[arm]=score(a[0],data);ds[arm]=dict(a[-1],posterior_entropy_mean=float(np.mean([-np.sum(p*np.log(np.maximum(p,1e-300)),axis=-1).mean() for p in a[1][K*L:]])))
    return out,ds,preds

def main():
    trseeds=np.arange(R*4).reshape(R,4)+26151000;nom=np.arange(R).reshape(R,1)+26152000;shift=np.arange(R).reshape(R,1)+26153000;assert len(set(trseeds.flat)|set(nom.flat)|set(shift.flat))==R*6
    td,th=dataset(trseeds,2,False);nd,nh=dataset(nom,4,False);sd,sh=dataset(shift,4,True);fit=fitbank(td);n,ndg,_=run_condition(nd,fit);s,sdg,sp=run_condition(sd,fit)
    can=sp['feedback'];g=reader(sd,fit,'feedback',transport=True);a=max(float(np.max(np.abs(can[i]-g[i]))) for i in (0,3,4));p=max(float(np.max(np.abs(v-w))) for v,w in zip(can[1],g[1]));assert max(a,p)<1e-8,(a,p)
    mut=reader(sd,fit,'feedback',mutate=True);assert np.array_equal(can[0][:,:181],mut[0][:,:181]);again=reader(sd,fit,'feedback');assert np.array_equal(can[0],again[0]);assert np.array_equal(can[3],again[3])
    e=s['moment'][:,0];effects={'primary':(s['shuffle0'][:,0]+s['shuffle1'][:,0])/2-e,**{k:s[k][:,0]-e for k in ('global','generic','means','hard','cue','learned','feedback','oracle')}};sham=s['shuffle0'][:,0]-s['shuffle1'][:,0];boot=np.random.default_rng(26156000).integers(0,R,(2000,R));contrasts={k:dict(mean=float(v.mean()),wins=int((v>0).sum()),losses=int((v<0).sum()),ci=np.quantile(v[boot].mean(1),[.025,.975]).tolist()) for k,v in effects.items()}
    pilot=dict(schema_version=1,experiment_id='JESTA-08-association',independent_unit='independent dynamics and sensor template with disjoint train/dev worlds',alpha='0.05',scientific_min_effect='0.02',target_effect='0.10',measurement_resolution='0.000001',sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=9,confirm_units_planned=128,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=[dict(unit_id=str(26150000+i),paired_effect=f'{v:.10f}',sham_effects=[f'{w:.10f}']) for i,(v,w) in enumerate(zip(effects['primary'],sham))])
    print(json.dumps(dict(roots=R,hashes=dict(train=th,nominal=nh,shift=sh),aggregate={k:{a:v.mean(0).tolist() for a,v in r.items()} for k,r in [('nominal',n),('shift',s)]},rows={k:{a:v.tolist() for a,v in r.items()} for k,r in [('nominal',n),('shift',s)]},diagnostics=dict(nominal=ndg,shift=sdg),contrasts=contrasts,pilot=pilot,gauge=dict(max_state_operator_stat_error=a,max_weight_error=p,episode_gauges=R*16,forecast_vectors=R*384),checks=['seed_disjoint','covariance_psd','weights_normalized','sufficient_stats_psd','gauge_full_feedback','suffix_mutation','exact_feedback_replay'],numpy=np.__version__,python=sys.version),sort_keys=True,separators=(',',':')))
if __name__=='__main__':main()
