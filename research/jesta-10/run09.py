"""JESTA-09: hidden boundaries, IMM and recursive episodic operators."""
import hashlib,json,sys
import numpy as np
R,K,D,A,T=64,4,4,3,384
B=9; I=np.eye(D); HAZ=1/24
ARMS=('global','rls','generic','correct','shuffle0','shuffle1','hard','periodic','oracle_boundary','oracle_mode')
def tr(x):return x.swapaxes(-1,-2)
def sym(x):return (x+tr(x))*.5
def mv(a,b):return (a@b[...,None])[...,0]
def outer(a,b):return a[..., :,None]*b[...,None,:]
def sha(*xs):
    h=hashlib.sha256()
    for x in xs:h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()
def softmax(x):
    v=np.exp(x-x.max(-1,keepdims=True));return v/v.sum(-1,keepdims=True)
def unit(v):return v/np.maximum(1e-30,np.linalg.norm(v,axis=-1,keepdims=True))
def template(i):
    r=np.random.default_rng(26160000+i);a=np.linalg.qr(r.normal(size=(D,D)))[0]*.65;b=r.normal(0,.35,(D,A));c=unit(r.normal(size=(8,D)));return a,b,c

def world(i,seed,shift):
    a,b,c=template(i);r=np.random.default_rng(int(seed));aa=a+r.normal(0,.20,(K,D,D));aa*=np.minimum(1,.94/np.linalg.norm(aa,ord=2,axis=(1,2)))[:,None,None];bb=b+r.normal(0,.34,(K,D,A));w=np.concatenate((aa,bb),-1)
    keys=unit(r.normal(size=(K,8)));order=list(r.permutation(K));modes=[];end=[];early=[];j=0
    while len(modes)<T:
        k=int(order[j]) if j<K else int(r.choice([m for m in range(K) if m!=modes[-1]]));n=min(T-len(modes),int(r.integers(12,37)));start=len(modes);returned=k in modes
        modes.extend([k]*n);end.extend([False]*(n-1)+[True]);early.extend([returned and a<8 for a in range(n)]);j+=1
    mode=np.array(modes);x=np.zeros((T+1,D));x[0]=r.normal(0,.5,D);u=r.normal(0,.8,(T,A))
    for t,k in enumerate(mode):x[t+1]=w[k]@np.r_[x[t],u[t]]+r.normal(0,.06,D)
    sd=.16 if shift else .08;idx=np.array([r.choice(8,2,False) for _ in range(T)]);vis=r.random(T)<(.28 if shift else .55);obs=np.einsum('ntd,nd->nt',c[idx],x[1:])+r.normal(0,sd,(T,2));obs[~vis]=0
    cv=r.random(T)<.25;cue=unit(keys[mode]+r.normal(0,.28 if shift else .14,(T,8)));cue[~cv]=0
    return x,u,cue,cv,obs,idx,vis,np.array(end),np.array(early),mode,w,c,np.array(sd)
def dataset(seeds,shift):
    rows=[world(i,s,shift) for i,row in enumerate(seeds) for s in row];return [np.stack(v).reshape(*seeds.shape,*v[0].shape) for v in zip(*rows)],[sha(*v) for v in rows]
def fitbank(td):
    x,u,_,_,o,idx,vis,end,*_=td;f=np.concatenate((x[:,:,:-1],u),-1).reshape(R,-1,7);y=x[:,:,1:].reshape(R,-1,D);G=tr(f)@f/f.shape[1]+.1*np.eye(7);W=tr(np.linalg.solve(tr(f)@f+.1*G,tr(f)@y));e=y-mv(W[:,None],f);Q=tr(e)@e/e.shape[1]+.003*I
    C=np.zeros((R,8,D));noise=np.zeros((R,8))
    for k in range(8):
        m=(idx==k)&vis[...,None];X=(x[:,:,1:,None,:]*m[...,None]).reshape(R,-1,D);Y=(o*m).reshape(R,-1);C[:,k]=np.linalg.solve(tr(X)@X+.1*I,tr(X)@Y[...,None])[...,0];er=np.einsum('rd,rbtd->rbt',C[:,k],x[:,:,1:])[...,None]-o;noise[:,k]=np.maximum(.002,(er**2*m).sum((1,2,3))/m.sum((1,2,3)))
    bank=[]
    for i in range(R):
        f0=np.concatenate((x[i,0,:-1],u[i,0]),-1);y0=x[i,0,1:];start=0;ops=[]
        for stop in np.flatnonzero(end[i,0])[:8]+1:
            a,b=f0[start:stop],y0[start:stop];ops.append((b.T@a+6*W[i]@G[i])@np.linalg.inv(a.T@a+6*G[i]));start=stop
        assert len(ops)==8;bank.append(ops)
    return W,G,Q,C,noise,np.array(bank)

def update(mu,P,W,Q,C,noise,u,obs,vis):
    a=W[...,:D];p=mv(a,mu)+mv(W[...,D:],u);V=sym(a@P@tr(a)+Q);cp=C@V;S=sym(cp@tr(C)+noise);k=tr(np.linalg.solve(S,cp));e=obs-mv(C,p);m=p+mv(k,e);j=I-k@C;P1=sym(j@V@tr(j)+k@noise@tr(k));ll=-.5*(np.linalg.slogdet(S)[1]+np.sum(e*np.linalg.solve(S,e[...,None])[...,0],-1))
    m=np.where(vis[...,None],m,p);P1=np.where(vis[...,None,None],P1,V);ll=np.where(vis,ll,0)
    J=tr(np.linalg.solve(V,a@P));sm=mu+mv(J,m-p);Ps=sym(P+J@(P1-V)@tr(J));cross=P1@tr(J)
    nis=np.sum(e*np.linalg.solve(S,e[...,None])[...,0],-1)
    return m,P1,ll,sm,Ps,cross,nis

def moments(m,P,sm,Ps,cross,u,pi):
    f=np.concatenate((sm,np.broadcast_to(u,(*sm.shape[:-1],A))),-1);ff=outer(f,f);yf=outer(m,f);ff[...,:D,:D]+=Ps;yf[...,:,:D]+=cross
    return np.sum(pi[...,None,None]*ff,axis=1),np.sum(pi[...,None,None]*yf,axis=1)
def mixture(mu,P,pi):
    m=np.sum(pi[...,None]*mu,axis=1);cov=np.sum(pi[...,None,None]*(P+outer(mu-m[:,None],mu-m[:,None])),axis=1);return m,sym(cov)
def mix(mu,P,pi,prior):
    pr=(1-HAZ)*pi+HAZ*prior;keep=np.divide((1-HAZ)*pi,pr,out=np.zeros_like(pr),where=pr>0);m,V=mixture(mu,P,pi);other=1-keep
    n=keep[...,None]*mu+other[...,None]*m[:,None];cov=keep[...,None,None]*(P+outer(mu-n,mu-n))+other[...,None,None]*(V[:,None]+outer(m[:,None]-n,m[:,None]-n));return n,sym(cov),pr

def sensor(fit,idx,t):
    c=fit[3][np.arange(R)[:,None],idx[:,t]][:,None];rn=np.eye(2)*fit[4][np.arange(R)[:,None],idx[:,t]][:,None,None,:];return c,rn

def detector(data,fit):
    x,u,cue,cv,o,idx,vis,*_= [v[:,0] for v in data];W,G,Q,C,r0,bank=fit;mu=np.zeros((R,1,D));P=np.broadcast_to(I,(R,1,D,D)).copy();p=np.zeros(R);age=np.zeros(R,int);key=np.zeros((R,8));split=[];forced=[];probs=[];pred=[]
    for t in range(T):
        c,rn=sensor(fit,idx,t);mu,P,_,_,_,_,nis=update(mu,P,W[:,None],Q[:,None],c,rn,u[:,t,None],o[:,t,None],vis[:,t,None]);pred.append(mu[:,0].copy());age+=1
        # Broad Gaussian evidence in 2D: log BF=-log 4 + 3/8 NIS.
        score=np.where(vis[:,t],-np.log(4)+.375*nis[:,0],0);known=np.linalg.norm(key,axis=-1)>0;cos=np.sum(unit(key)*cue[:,t],-1);score+=np.where(cv[:,t]&known,4*(.65-cos),0)
        p=HAZ+(1-HAZ)*p;logit=np.log(np.maximum(p,1e-15))-np.log(np.maximum(1-p,1e-15));p=1/(1+np.exp(-np.clip(logit+score,-50,50)));probs.append(p.copy());key+=cue[:,t]
        hard=age>=48;fire=((age>=6)&(p>=.6))|hard;split.append(fire.copy());forced.append(hard.copy());p[fire]=0;age[fire]=0;key[fire]=0
    return np.stack(split,1),np.stack(forced,1),np.stack(probs,1),np.stack(pred,1)

def reader(data,fit,arm,split):
    x,u,cue,cv,o,idx,vis,end,early,mode,truew,truec,sd=[v[:,0] for v in data];W,G,Q,C,r0,bank=fit;multi=arm not in ('global','rls','oracle_mode');n=B if multi else 1
    mu=np.zeros((R,n,D));P=np.broadcast_to(I,(R,n,D,D)).copy();pi=np.zeros((R,n));pi[:,0]=1;slots=np.broadcast_to(W[:,None],(R,8,D,7)).copy();keys=np.zeros((R,8,8));valid=np.zeros((R,8),bool);ptr=np.zeros(R,int);order=np.broadcast_to(np.arange(8),(R,8)).copy();latest=np.zeros((R,8));keysum=np.zeros_like(latest);ff=np.zeros((R,7,7));yf=np.zeros((R,D,7));current=W.copy();pred=[];trace=[];writes=np.zeros(R,int);mincov=1e10;minff=1e10;maxdev=0.;rng=np.random.default_rng(26164000+(arm=='shuffle1'))
    if arm=='generic':slots=bank.copy();valid[:]=True
    for t in range(T):
        latest=np.where(cv[:,t,None],cue[:,t],latest);keysum+=cue[:,t]
        if multi:
            v=np.take_along_axis(slots,order[...,None,None],1) if arm.startswith('shuffle') else slots;models=np.concatenate((W[:,None],v),1);log=12*np.einsum('rki,ri->rk',keys,latest);log=np.where(valid,log,-1e100);weights=softmax(log)*valid;weights/=np.maximum(weights.sum(1,keepdims=True),1e-30);has=valid.any(1);prior=np.concatenate(((1-.85*has)[:,None],.85*weights),1)
            if arm=='hard':prior=np.eye(B)[prior.argmax(1)]
            mu,P,pr=mix(mu,P,pi,prior)
        elif arm=='oracle_mode':models=truew[np.arange(R),mode[:,t]][:,None];pr=pi
        else:models=current[:,None];pr=pi
        c,rn=sensor(fit,idx,t);q=Q[:,None]
        if arm=='oracle_mode':c=truec[np.arange(R)[:,None],idx[:,t]][:,None];rn=np.eye(2)*sd[:,None,None,None]**2;q=.06**2*I
        m,P1,ll,sm,Ps,cross,_=update(mu,P,models,q,c,rn,u[:,t,None],o[:,t,None],vis[:,t,None]);lp=np.log(np.maximum(pr,1e-300))+ll;pi=softmax(lp)* (pr>0);pi/=pi.sum(1,keepdims=True);z,V=mixture(m,P1,pi);pred.append(z);mu,P=m,P1
        assert np.max(np.abs(pi.sum(1)-1))<1e-12 and np.isfinite(V).all();mincov=min(mincov,float(np.linalg.eigvalsh(V).min()))
        if arm not in ('global','generic','oracle_mode'):
            a,b=moments(m,P1,sm,Ps,cross,u[:,t,None],pi)
            if arm=='rls':ff=.98*ff+a;yf=.98*yf+b;current=(yf+6*W@G)@np.linalg.inv(ff+6*G);writes+=1
            else:
                ff+=a;yf+=b;fire=split[:,t] if arm!='periodic' and arm!='oracle_boundary' else np.full(R,(t+1)%24==0) if arm=='periodic' else end[:,t]
                ids=np.flatnonzero(fire)
                if len(ids):
                    op=(yf[ids]+6*W[ids]@G[ids])@np.linalg.inv(ff[ids]+6*G[ids]);slots[ids,ptr[ids]]=op;keys[ids,ptr[ids]]=unit(keysum[ids]);valid[ids,ptr[ids]]=True;ptr[ids]=(ptr[ids]+1)%8;writes[ids]+=1
                    if arm.startswith('shuffle'):
                        for i in ids:
                            j=np.flatnonzero(valid[i]);order[i,j]=rng.permutation(j)
                    minff=min(minff,float(np.linalg.eigvalsh(sym(ff[ids])).min()));maxdev=max(maxdev,float(np.linalg.norm(op-W[ids],axis=(1,2)).max()));ff[ids]=0;yf[ids]=0;keysum[ids]=0;mu[ids]=z[ids,None];P[ids]=V[ids,None];pi[ids]=0;pi[ids,0]=1
        trace.append(pi.copy())
    assert mincov>-1e-8 and minff>-1e-8
    return np.stack(pred,1),dict(writes=writes.tolist(),branch_steps=n*T,min_cov=mincov,min_stat=minff,max_op_dev=maxdev),np.stack(trace,1)

def score(p,data):
    x=data[0][:,0,1:];early=data[8][:,0,96:];black=~data[6][:,0,96:];e=np.mean((p-x)**2,-1)[:,96:];b=e/(e+.05);assert early.sum(1).min()>0 and black.sum(1).min()>0
    return np.stack(((b*early).sum(1)/early.sum(1),b.mean(1),(e*early).sum(1)/early.sum(1),e.mean(1),(e*black).sum(1)/black.sum(1)),-1)
def detection_stats(split,forced,data):
    true=data[7][:,0].copy();true[:,-1]=False;out=[]
    for i in range(R):
        a=np.flatnonzero(split[i,:-1]);b=np.flatnonzero(true[i]);pool=set(b.tolist());hits=0
        for t in a:
            match=sorted((abs(t-j),j) for j in pool if abs(t-j)<=3)
            if match:hits+=1;pool.remove(match[0][1])
        out.append([len(a),len(b),hits,int(forced[i,:-1].sum())])
    return np.array(out)
def condition(data,fit):
    split,forced,prob,glob=detector(data,fit);out={};diag={};pred={};posterior={}
    for arm in ARMS:
        p,d,pi=reader(data,fit,arm,split);out[arm]=score(p,data);diag[arm]=d;pred[arm]=p;posterior[arm]=pi
    assert np.max(np.abs(pred['global']-glob))<1e-12
    for arm in ('shuffle0','shuffle1','hard'):assert diag[arm]['writes']==diag['correct']['writes'] and diag[arm]['branch_steps']==diag['correct']['branch_steps']
    return out,diag,pred,posterior,split,detection_stats(split,forced,data)

def main():
    trseeds=np.arange(R*4).reshape(R,4)+26161000;nom=np.arange(R).reshape(R,1)+26162000;shift=np.arange(R).reshape(R,1)+26163000;assert len(set(trseeds.flat)|set(nom.flat)|set(shift.flat))==R*6
    td,th=dataset(trseeds,False);nd,nh=dataset(nom,False);sd,sh=dataset(shift,True);fit=fitbank(td);n,ng,_,_,_,nt=condition(nd,fit);s,sg,sp,pi,ss,st=condition(sd,fit)
    mod=[v.copy() for v in sd];mod[2][:,:,181:]*=-1;mod[4][:,:,181:]+=2*mod[6][:,:,181:,None];ms,_,_,_=detector(mod,fit);mp,_,mpi=reader(mod,fit,'correct',ms);assert np.array_equal(ss[:,:181],ms[:,:181]) and np.array_equal(sp['correct'][:,:181],mp[:,:181]) and np.array_equal(pi['correct'][:,:181],mpi[:,:181]);again,_,_=reader(sd,fit,'correct',ss);assert np.array_equal(again,sp['correct'])
    e=s['correct'][:,0];effects={'primary':(s['shuffle0'][:,0]+s['shuffle1'][:,0])/2-e,**{k:s[k][:,0]-e for k in ('global','rls','generic','hard','periodic','oracle_boundary','oracle_mode')},'nominal_sham':(n['shuffle0'][:,0]+n['shuffle1'][:,0])/2-n['correct'][:,0]};sham=s['shuffle0'][:,0]-s['shuffle1'][:,0];boot=np.random.default_rng(26165000).integers(0,R,(2000,R));contrasts={k:dict(mean=float(v.mean()),wins=int((v>0).sum()),losses=int((v<0).sum()),ci=np.quantile(v[boot].mean(1),[.025,.975]).tolist()) for k,v in effects.items()}
    pilot=dict(schema_version=1,experiment_id='JESTA-09-recursive-association',independent_unit='independent dynamics and sensor template with disjoint fit/dev worlds',alpha='0.05',scientific_min_effect='0.02',target_effect='0.08',measurement_resolution='0.000001',sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=9,confirm_units_planned=128,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=[dict(unit_id=str(26160000+i),paired_effect=f'{v:.10f}',sham_effects=[f'{w:.10f}']) for i,(v,w) in enumerate(zip(effects['primary'],sham))])
    print(json.dumps(dict(roots=R,hashes=dict(train=th,nominal=nh,shift=sh),aggregate={k:{a:v.mean(0).tolist() for a,v in r.items()} for k,r in [('nominal',n),('shift',s)]},rows={k:{a:v.tolist() for a,v in r.items()} for k,r in [('nominal',n),('shift',s)]},diagnostics=dict(nominal=ng,shift=sg),detector=dict(nominal=nt.tolist(),shift=st.tolist()),contrasts=contrasts,pilot=pilot,checks=['seed_disjoint','covariance_psd','weights_normalized','sufficient_stats_psd','recursive_dose_match','suffix_mutation','exact_feedback_replay','detector_global_parity'],numpy=np.__version__,python=sys.version),sort_keys=True,separators=(',',':')))
if __name__=='__main__':main()
