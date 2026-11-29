"""SDA09 frozen development protocol: 12 independent roots/dimension, 5 dimensions,
5 nested regimes. Projection12 and uniform24 primary, same-order total workspace;
all data are fresh, no protected cohorts. Bounded loss score 1/(1+MSE) gain; floor
.02, target .05; two shuffled-response negative controls against uniform24.
No confirmation. Native FP64 only. Fixed k=12 or 24, 32 temporal CountSketch
buckets, four 8-bit sign tables, at most 24 entries per queried bucket, 4
structured + 2 random proposals/row/epoch. Regroup gate fixed before scoring.
Quality: 8 epochs; 2048 writes d64/128, 4096 writes otherwise; 64 clean queries.
Compare supplied original route, fixed random, wider fixed block, uniform12,
uniform24, projection12, gated projection12 and two shuffled controls. Dense
reference d<=128 only. Resource receipts charge all router vector capacities,
not object/allocator overhead, stack, input/output or audit scratch. Runtime
measures separate native training and regroup; no native LM claim.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
import ctypes as ct, pathlib, sys, json, time, gzip, platform, hashlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent
lib=ct.CDLL(str(HERE/'native.so'));I,P,D=ct.c_int,ct.c_void_p,ct.c_double
for name,args,ret in [
 ('threads',[I],None),('packed',[I,I,I,I,P,P,P,P,P,P],None),('dense',[I,I,P,P,P],None),('train_dense',[I,I,P,P,P,D,P,P],None),
 ('create_router',[I,I,I,I,ct.c_uint32],P),('destroy_router',[P],None),('router_bytes',[P,I],ct.c_size_t),('train_epoch',[P,I,I,I,I,P,P,P,P,P,P,D,P,P],None),('regroup_router',[P,P,P,I,P],None),('route_coverage',[P,P],D)]:
 f=getattr(lib,name);f.argtypes=args;f.restype=ret

def ptr(a): assert a.flags.c_contiguous;return a.ctypes.data

def unit(x): return np.ascontiguousarray(x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-15))
def route(r,d): return r.permutation(d).astype(np.uint16)
def state(d,b,r,p,rng): return [p.copy(),np.zeros((d,b)),np.zeros((r,d)),unit(rng.normal(size=(r,d))) if r else np.empty((0,d))]
def read(s,X):
 p,B,U,V=s;d,b=B.shape;Y=np.empty_like(X);lib.packed(d,b,len(U),len(X),ptr(p),ptr(B),ptr(U),ptr(V),ptr(X),ptr(Y));return Y

def teacher(rng,d,kind):
 p=route(rng,d)
 if kind=='permutation':
  q=rng.permutation(d);sign=rng.choice([-1.,1.],d)
  return p,lambda X:np.ascontiguousarray(X[:,q]*sign)
 s=state(d,4,2,p,rng);s[1][:]=rng.normal(size=s[1].shape);s[1]*=np.sqrt(d)/np.linalg.norm(s[1]);
 if kind in ('rank2','moving'):
  s[1]*=.8;u=unit(rng.normal(size=(2,d)));v=unit(rng.normal(size=(2,d)));energy=np.sum((u@u.T)*(v@v.T));s[2][:]=u*.6*np.sqrt(d/energy);s[3][:]=v
 return p,lambda X:read(s,X)

def stream(d,root,g):
 rng=np.random.default_rng(np.random.SeedSequence([0x9092026,d,root,g]));kind=('local','rank2','moving','anisotropic','permutation')[g]
 p,f=teacher(rng,d,kind);p2,f2=teacher(rng,d,kind) if kind=='moving' else (p,f)
 n=2048 if d<=128 else 4096;scale=np.exp(rng.uniform(-1.3,1.3,d)) if kind=='anisotropic' else np.ones(d)
 X=unit(rng.normal(size=(n,d))*scale);Y=f(X);Y[n//2:]=f2(X[n//2:]);bad=rng.random(n)<.1;Y[bad]=unit(rng.normal(size=(int(bad.sum()),d)))
 TX=unit(rng.normal(size=(64,d))*scale);TY=f2(TX)
 return p,p2,X,Y,TX,TY

def recall(p,truth):
 g=np.empty(len(p),int);g[truth]=np.arange(len(p))//4
 return float(np.mean([g[a]==g[b] for h in range(0,len(p),4) for i,a in enumerate(p[h:h+4]) for b in p[h+i+1:h+4]]))

ARMS=['known','random','wide64','uniform12','uniform24','projection12','projection_gate','sham0','sham1']
REGS=['local','rank2','moving','anisotropic','permutation']
def arm(d,root,g,name,data):
 p,p2,X,Y,TX,TY=data;n=len(X);ep=n//8;lr=.8
 rng=np.random.default_rng(np.random.SeedSequence([0x1909,d,root,g]));p0=route(rng,d);losses=np.empty(n)
 if name=='dense':
  A=np.zeros((d,d));w=np.empty(d);t=time.perf_counter_ns();lib.train_dense(d,n,ptr(A),ptr(X),ptr(Y),lr,ptr(w),ptr(losses));tm=(time.perf_counter_ns()-t)/1e6;pred=TX@A.T;test=np.sum((pred-TY)**2,axis=1);return dict(nmse=float(test.mean()),train_ms=tm,regroup_ms=0.,persistent=A.nbytes,workspace=w.nbytes,events=[],test_losses=test.tolist(),write_losses=losses.tolist())
 b=64 if name=='wide64' else 4;s=state(d,b,2,p if name=='known' else p0,rng);w=np.empty(d+4);h=None;events=[];tm=rm=0.;persistent=sum(a.nbytes for a in s);workspace=w.nbytes
 if name in ('uniform12','uniform24','projection12','projection_gate','sham0','sham1'):
  k=24 if name=='uniform24' else 12;m=0 if name.startswith('uniform') else 32;mode=2 if name.startswith('sham') else 0;seed=int(rng.integers(1,2**32-1,dtype=np.uint32));seed^=0x41801 if name=='sham1' else 0
  h=lib.create_router(d,k,m,mode,seed);assert h; persistent+=lib.router_bytes(h,0);workspace+=lib.router_bytes(h,1)
 try:
  for start in range(0,n,ep):
   q,B,U,V=s;truth=p if start<n//2 else p2;cover=lib.route_coverage(h,ptr(truth)) if h else None
   t=time.perf_counter_ns();lib.train_epoch(h,d,b,2,ep,ptr(q),ptr(B),ptr(U),ptr(V),ptr(X[start:]),ptr(Y[start:]),lr,ptr(w),ptr(losses[start:]));tm+=(time.perf_counter_ns()-t)/1e6
   if h and start+ep<n:
    o=np.empty(7);t=time.perf_counter_ns();lib.regroup_router(h,ptr(q),ptr(B),int(name=='projection_gate'),ptr(o));rm+=(time.perf_counter_ns()-t)/1e6
    assert len(np.unique(q))==d and o[5]<=d*k and o[6]<=d*k
    events.append(dict(after=start+ep,coverage=cover,recall=recall(q,truth),accept=int(o[0]),discarded=float(o[1]) if o[0] else 0.,proposed_discarded=float(o[1]),gain=float(o[2]),threshold=float(o[3]),changed=int(o[4]),edges=int(o[5]),pair_edges=int(o[6])))
  pred=read(s,TX);test=np.sum((pred-TY)**2,axis=1);assert np.isfinite(test).all() and np.isfinite(losses).all()
  return dict(nmse=float(test.mean()),train_ms=tm,regroup_ms=rm,persistent=persistent,workspace=workspace,events=events,test_losses=test.tolist(),write_losses=losses.tolist(),final_recall=recall(s[0],p2) if b==4 else None,final_coverage=lib.route_coverage(h,ptr(p2)) if h else None)
 finally:
  if h:lib.destroy_router(h)

def run(task):
 d,root=task;lib.threads(1);path=HERE/'roots'/f'{d}_{root}.json.gz'
 if path.exists():return str(path)
 regimes={}
 for g,name in enumerate(REGS):
  data=stream(d,root,g);regimes[name]={a:arm(d,root,g,a,data) for a in ARMS+(['dense'] if d<=128 else [])}
 row=dict(id=f'sda09-{d}-{root}',d=d,root=root,regimes=regimes);tmp=path.with_suffix('.tmp')
 with gzip.open(tmp,'wt',compresslevel=1) as f:json.dump(row,f,separators=(',',':'))
 tmp.replace(path);return str(path)

if __name__=='__main__':
 (HERE/'roots').mkdir(exist_ok=True);tasks=[(d,i) for d in (64,128,256,512,1024) for i in range(12)]
 if len(sys.argv)>1:tasks=[(int(sys.argv[1]),i) for i in range(int(sys.argv[2]),int(sys.argv[3]))]
 with ProcessPoolExecutor(max_workers=4) as pool:
  for path in pool.map(run,tasks):print(path,flush=True)
