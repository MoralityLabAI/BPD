"""SDA-BPD-08: development-only streaming routing sketch, native online updates.
Run from this directory after building native.so; uses SDA07's C ABI.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import ctypes as ct
import json, pathlib, time, sys, hashlib, platform
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent
lib=ct.CDLL(str(HERE/'native.so'))
I,P,D=ct.c_int,ct.c_void_p,ct.c_double
for name,args in {'threads':[I],'packed':[I,I,I,I,P,P,P,P,P,P], 'dense':[I,I,P,P,P], 'train_dense':[I,I,P,P,P,D,P,P], 'train_sketch':[I,I,I,I,I,P,P,P,P,P,P,D,P,P,P,I,P,P]}.items():
    getattr(lib,name).argtypes=args;getattr(lib,name).restype=None

def ptr(a):
    assert a.flags.c_contiguous
    return a.ctypes.data

def unit(x):
    return np.ascontiguousarray(x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-15))

def permutation(rng,d): return rng.permutation(d).astype(np.uint16)

def state(d,b,r,p,rng):
    return [p.copy(),np.zeros((d,b)),np.zeros((r,d)),unit(rng.normal(size=(r,d))) if r else np.empty((0,d))]

def read(s,X):
    p,B,U,V=s;d,b=B.shape;Y=np.empty_like(X)
    lib.packed(d,b,len(U),len(X),ptr(p),ptr(B),ptr(U),ptr(V),ptr(X),ptr(Y));return Y

def init_edges(d,k,rng):
    assert k<d
    out=np.empty((d,k),np.uint16)
    for i in range(d):
        a=rng.choice(d-1,k,replace=False);out[i]=a+(a>=i)
    return out

def refresh(nbr,sums,rng):
    d,k=nbr.shape;keep=k//2
    for i in range(d):
        # rank only observations from the completed epoch; no future samples.
        order=np.argsort(-np.abs(sums[i]),kind='stable')[:keep]
        a=list(map(int,nbr[i,order]));seen=set(a+[i])
        while len(a)<k:
            j=int(rng.integers(d))
            if j not in seen:a.append(j);seen.add(j)
        nbr[i]=a
    sums.fill(0.)

def greedy_pairs(n,edges,fallback):
    used=np.zeros(n,bool);pairs=[]
    # weight tuples are sparse; tie-break by coordinate IDs.
    for (a,b),w in sorted(edges.items(),key=lambda z:(-z[1],z[0])):
        if a!=b and not used[a] and not used[b]:pairs.append((a,b));used[a]=used[b]=True
    left=[int(i) for i in fallback if not used[i]]
    pairs.extend(zip(left[::2],left[1::2]))
    assert len(pairs)*2==n
    return pairs

def regroup(nbr,sums,fallback):
    d,k=nbr.shape;edges={}
    for i in range(d):
        for j,v in zip(nbr[i],sums[i]):
            j=int(j);a,b=sorted((i,j));edges[a,b]=edges.get((a,b),0.)+abs(float(v))
    pairs=greedy_pairs(d,edges,fallback)
    labels=np.empty(d,np.int32)
    for h,(i,j) in enumerate(pairs):labels[i]=labels[j]=h
    second={}
    for (i,j),w in edges.items():
        a,b=sorted((int(labels[i]),int(labels[j])))
        if a!=b:second[a,b]=second.get((a,b),0.)+w
    # Same fallback order across arms (first occurrence of each pair).
    fb=list(dict.fromkeys(int(labels[i]) for i in fallback))
    qq=greedy_pairs(d//2,second,fb)
    p=np.array([x for a,b in qq for h in (a,b) for x in pairs[h]],np.uint16)
    assert len(np.unique(p))==d
    return p,len(edges),len(second)

def migrate(s,new):
    p,B,U,V=s;d,b=B.shape;inv=np.empty(d,np.int32);inv[p]=np.arange(d,dtype=np.int32)
    out=np.zeros_like(B);kept=0.
    for h in range(0,d,b):
        q=new[h:h+b];old=inv[q]
        for i in range(b):
            for j in range(b):
                if old[i]//b==old[j]//b:
                    a=B[old[i],old[j]%b];out[h+i,j]=a;kept+=a*a
    lost=max(0.,float(np.sum(B*B))-kept)
    s[0]=new.copy();s[1]=out
    return lost

def materialize_block(s):
    p,B=s[:2];d,b=B.shape;A=np.zeros((d,d))
    for h in range(0,d,b):q=p[h:h+b];A[np.ix_(q,q)]=B[h:h+b]
    return A

def migration_smoke():
    rng=np.random.default_rng(77);s=state(16,4,2,permutation(rng,16),rng);s[1][:]=rng.normal(size=s[1].shape)
    A=materialize_block(s);new=permutation(rng,16);mask=np.zeros_like(A,bool)
    for h in range(0,16,4):q=new[h:h+4];mask[np.ix_(q,q)]=True
    loss=migrate(s,new);err=float(np.max(np.abs(materialize_block(s)-A*mask)))
    assert err==0 and abs(loss-float(np.sum(A[~mask]**2)))<1e-10
    return {'max_error':err,'energy_error':abs(loss-float(np.sum(A[~mask]**2)))}

def teacher(rng,d,p,kind):
    B=np.zeros((d,d))
    for h in range(0,d,4):q=p[h:h+4];B[np.ix_(q,q)]=rng.normal(size=(4,4))
    B*=np.sqrt(d)/np.linalg.norm(B)
    if kind in ('local','anisotropic'):return B
    if kind=='permutation':
        A=np.zeros_like(B);A[np.arange(d),rng.permutation(d)]=rng.choice([-1.,1.],d);return A
    C=unit(rng.normal(size=(2,d))).T@unit(rng.normal(size=(2,d)));C*=np.sqrt(d)/np.linalg.norm(C)
    A=.8*B+.6*C;return A*np.sqrt(d)/np.linalg.norm(A)

def stream(root,reg,d=64,n=2048,q=64):
    rng=np.random.default_rng(np.random.SeedSequence([0x5a1808,root,reg]));p=permutation(rng,d);p2=permutation(rng,d)
    kind=('local','rank2','moving','anisotropic','permutation')[reg]
    A=teacher(rng,d,p,kind);Z=teacher(rng,d,p2,kind) if kind=='moving' else A
    scale=np.exp(rng.uniform(-1.3,1.3,d)) if kind=='anisotropic' else np.ones(d)
    X=unit(rng.normal(size=(n,d))*scale);Y=np.ascontiguousarray(X@A.T);Y[n//2:]=X[n//2:]@Z.T
    bad=rng.random(n)<.10;Y[bad]=unit(rng.normal(size=(int(bad.sum()),d)))
    TX=unit(rng.normal(size=(q,d))*scale);TY=np.ascontiguousarray(TX@Z.T)
    return p,p2,A,Z,X,Y,TX,TY

def offmass(A,p,b):
    kept=0.
    for h in range(0,len(p),b):q=p[h:h+b];kept+=float(np.sum(A[np.ix_(q,q)]**2))
    return max(0.,1-kept/float(np.sum(A*A)))

def run_arm(root,reg,arm,data,k=12,epoch=256,lr=.8):
    p,p2,A,Z,X,Y,TX,TY=data;n,d=X.shape
    rng=np.random.default_rng(np.random.SeedSequence([0x7a1808,root,reg]));start=permutation(rng,d)
    b=8 if arm=='block8' else 16 if arm in ('wide16','known16') else 4;r=0 if arm=='block8' else 2
    if arm=='dense':
        W=np.zeros((d,d));work=np.empty(d);losses=np.empty(n);t=time.perf_counter();lib.train_dense(d,n,ptr(W),ptr(X),ptr(Y),lr,ptr(work),ptr(losses));ms=1000*(time.perf_counter()-t);out=TX@W.T
        return {'nmse':float(np.mean(np.sum((out-TY)**2,axis=1))),'test_losses':np.sum((out-TY)**2,axis=1).tolist(),'write_losses':losses.tolist(),'train_ms':ms,'route_ms':0.,'state_bytes':W.nbytes,'scratch_bytes':work.nbytes,'route_events':[]}
    s=state(d,b,r,p if arm in ('known','known16') else start,rng);work=np.empty(d+2*r);losses=np.empty(n)
    sketch=arm in ('prefix','target','residual','sham0','sham1','sham2','sham3')
    nbr=init_edges(d,k,rng) if sketch else np.empty((0,0),np.uint16);sums=np.zeros(nbr.shape)
    perm=permutation(np.random.default_rng(np.random.SeedSequence([0x51a0,root,reg,int(arm[-1]) if arm.startswith('sham') else 0])),d)
    route_events=[];train_ms=0.;route_ms=0.;peak_edges=0;peak_second=0
    for h in range(0,n,epoch):
        # Prefix freezes after the first completed epoch; shams use shuffled response coordinates.
        active=sketch and (arm!='prefix' or h==0)
        mode=(2 if arm.startswith('sham') else 1 if arm=='residual' else 0) if active else -1
        pp,B,U,V=s;t=time.perf_counter();lib.train_sketch(d,b,r,k,min(epoch,n-h),ptr(pp),ptr(B),ptr(U),ptr(V),ptr(X[h:]),ptr(Y[h:]),lr,ptr(work),ptr(nbr),ptr(sums),mode,ptr(perm),ptr(losses[h:]));train_ms+=1000*(time.perf_counter()-t)
        # No regroup after final write, because it would discard state without a recovery interval.
        if active and h+epoch<n:
            t=time.perf_counter();new,e,e2=regroup(nbr,sums,permutation(rng,d));old=s[0];lost=migrate(s,new);refresh(nbr,sums,rng);route_ms+=1000*(time.perf_counter()-t);peak_edges=max(peak_edges,e);peak_second=max(peak_second,e2)
            route_events.append({'after':h+epoch,'changed_positions':int(np.sum(old!=new)),'discarded_energy':lost,'offmass':offmass(A if h+epoch<=n//2 else Z,new,b),'edges':e,'pair_edges':e2})
    out=read(s,TX);test=np.sum((out-TY)**2,axis=1);assert np.isfinite(test).all() and np.isfinite(losses).all()
    # state bytes include sketch arrays and persistent sham permutation (charged to all sketch arms).
    payload=sum(a.nbytes for a in s)+nbr.nbytes+sums.nbytes+(perm.nbytes if sketch else 0)
    # Lower bound on numerical migration buffers, not Python dictionary / sort workspace.
    scratch=work.nbytes+(s[1].nbytes+d*4+d*2 if sketch else 0)
    return {'nmse':float(test.mean()),'test_losses':test.tolist(),'write_losses':losses.tolist(),'train_ms':train_ms,'route_ms':route_ms,'state_bytes':payload,'scratch_bytes':scratch,'route_events':route_events,'final_offmass':offmass(Z,s[0],b),'peak_edges':peak_edges,'peak_pair_edges':peak_second}

def campaign():
    lib.threads(1);roots=[];arms=('dense','block8','wide16','known16','known','random','prefix','target','residual','sham0','sham1','sham2','sham3');regimes=('local','rank2','moving','anisotropic','permutation')
    for root in range(1000,1064):
        rr={}
        for j,reg in enumerate(regimes):
            data=stream(root,j);rr[reg]={a:run_arm(root,j,a,data) for a in arms}
        roots.append({'id':f'sda08-dev-{root}','regimes':rr})
    summary={g:{a:{f:float(np.mean([r['regimes'][g][a][f] for r in roots])) for f in ('nmse','train_ms','route_ms','state_bytes','scratch_bytes')} for a in arms} for g in regimes}
    # Primary moving regime only, continuous bounded gain vs prefix. Shuffled
    # response controls are intervention-matched in schedule and degree, not
    # guaranteed to match migration energy or to estimate a pure placebo null.
    pilot=[]
    for r in roots:
        row=r['regimes']['moving'];score=lambda a:1/(1+row[a]['nmse']);base=score('prefix')
        pilot.append({'unit_id':r['id'],'paired_effect':str(score('target')-base),'sham_effects':[str(score(f'sham{i}')-base) for i in range(4)]})
    return {'schema':'sda-bpd-08-dev-v1','roots':roots,'summary':summary,'pilot':pilot,'migration':migration_smoke(),'arms':arms,'regimes':regimes,'d':64,'writes':2048,'queries':64,'epoch':256,'degree':12,'environment':{'platform':platform.platform(),'numpy':np.__version__},'sha256':{x:hashlib.sha256((HERE/x).read_bytes()).hexdigest() for x in ('pilot.py','sketch.cpp')}}

if __name__=='__main__':
    print(json.dumps(campaign(),separators=(',',':')))
