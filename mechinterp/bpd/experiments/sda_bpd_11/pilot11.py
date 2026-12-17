"""SDA11 frozen development campaign; 8 roots/dimension (256 and 1024).
5 nested regimes, 8 epochs, 4096/8192 writes, 64 clean queries.
Primary: edge4 vs optimized full; mean error gap <= .02 and cost ratio <= .8 per d.
Compare legacy full, exact optimized top4, temporal half, edge2, edge4,
edge4+hold2, FP32 full. Timings randomized in four single-thread workers.
No confirmation; independent unit root within dimension, no pooled sham claim.
"""
import pathlib,hashlib
H=pathlib.Path(__file__).resolve().parent
parent=H.parent/'sda_bpd_09'/'pilot.py';s=parent.read_text();assert hashlib.sha256(s.encode()).hexdigest()=='b75cbe44850341e8062e76f457a9ec72dc4756e8de6a9fee9f34316d2a75c01f'
s=s[:s.index('ARMS=')].replace('[0x9092026,d,root,g]','[0x5a11c026,d,root,g]').replace('n=2048 if d<=128 else 4096','n=max(4096,8*d)')
exec(compile(s,str(parent),'exec'))
libs={64:lib,32:ct.CDLL(str(H/'native32.so'))}
for prec,L in libs.items():
 T=ct.c_double if prec==64 else ct.c_float
 for name,args,ret in [('threads',[I],None),('packed',[I,I,I,I,P,P,P,P,P,P],None),('create_router11',[I,I,I,I,ct.c_uint32,I,I,I,I],P),('destroy_router',[P],None),('router_bytes',[P,I],ct.c_size_t),('train_epoch',[P,I,I,I,I,P,P,P,P,P,P,T,P,P],None),('regroup_router',[P,P,P,I,P],None),('route_coverage',[P,P],T),('take_edge_samples11',[P],I),('train_profile11',[P,I,I,I,I,P,P,P,P,P,P,T,P,P,P],None)]:
  f=getattr(L,name);f.argtypes=args;f.restype=ret
# precision, sketch stride, edge stride, exact-fast, hold interval
CONFIG={'legacy':(64,1,1,0,1),'full':(64,1,1,1,1),'temporal_half':(64,2,1,1,1),'edge2':(64,1,2,1,1),'edge4':(64,1,4,1,1),'edge4_hold2':(64,1,4,1,2),'fp32':(32,1,1,1,1)}
DIMS=(256,1024);REGS=('local','rank2','moving','anisotropic','permutation')
def arm11(d,root,g,name,data,profile=False):
 p,p2,X,Y,TX,TY=data;n=len(X);ep=n//8;prec,ts,es,fast,hold=CONFIG[name];L=libs[prec];L.threads(1);dtype=np.float64 if prec==64 else np.float32
 rng=np.random.default_rng(np.random.SeedSequence([0x11a9,d,root,g]));s=state(d,4,2,route(rng,d),rng);s=[s[0],*(x.astype(dtype) for x in s[1:])];seed=int(rng.integers(1,2**32-1,dtype=np.uint32));h=L.create_router11(d,12,32,0,seed,ts,es,fast,hold);assert h
 X=np.ascontiguousarray(X,dtype=dtype);Y=np.ascontiguousarray(Y,dtype=dtype);TX=np.ascontiguousarray(TX,dtype=dtype);work=np.empty(d+4,dtype);losses=np.empty(n,dtype);events=[];tm=rm=0.;stage=np.zeros(3)
 persistent=sum(x.nbytes for x in s)+L.router_bytes(h,0);workspace=work.nbytes+L.router_bytes(h,1)
 try:
  for start in range(0,n,ep):
   q,B,U,V=s;args=(h,d,4,2,ep,ptr(q),ptr(B),ptr(U),ptr(V),ptr(X[start:]),ptr(Y[start:]),.8,ptr(work),ptr(losses[start:]))
   t=time.perf_counter_ns()
   if profile:
    ns=np.empty(3,dtype);L.train_profile11(*args,ptr(ns));stage+=ns/1e6
   else:L.train_epoch(*args)
   tm+=(time.perf_counter_ns()-t)/1e6;count=L.take_edge_samples11(h);assert count==ep//es
   if start+ep<n:
    o=np.empty(14,dtype);t=time.perf_counter_ns();L.regroup_router(h,ptr(q),ptr(B),1,ptr(o));rm+=(time.perf_counter_ns()-t)/1e6
    assert len(np.unique(q))==d and o[5]<=d*12 and o[6]<=d*12 and o[9]==o[10] and np.isfinite(o).all()
    events.append(dict(after=start+ep,edge_samples=count,route=q.tolist(),stats=o.astype(float).tolist()))
  pred=np.empty_like(TX);L.packed(d,4,2,len(TX),*(ptr(x) for x in s),ptr(TX),ptr(pred));test=np.sum((pred.astype(float)-TY)**2,axis=1);assert np.isfinite(test).all() and np.isfinite(losses).all()
  return dict(mse=float(test.mean()),train_ms=tm,regroup_ms=rm,stage_ms=stage.tolist(),persistent=persistent,workspace=workspace,events=events,test_losses=test.tolist(),write_losses=losses.astype(float).tolist(),final_recall=recall(s[0],p2),final_coverage=float(L.route_coverage(h,ptr(p2))))
 finally:L.destroy_router(h)
def run11(task):
 d,root=task;path=H/'roots'/f'{d}_{root}.json.gz'
 if path.exists():return str(path)
 regimes={}
 for g,name in enumerate(REGS):
  data=stream(d,root,g);rng=np.random.default_rng(np.random.SeedSequence([0x11aa,d,root,g]));z={a:arm11(d,root,g,a,data) for a in rng.permutation(list(CONFIG))}
  # Both exact candidate rankers must have identical routes and all losses.
  assert z['legacy']['write_losses']==z['full']['write_losses'] and z['legacy']['test_losses']==z['full']['test_losses'] and z['legacy']['events']==z['full']['events']
  regimes[name]=z
 row=dict(id=f'sda11-{d}-{root}',d=d,root=root,regimes=regimes);tmp=path.with_suffix('.tmp')
 with gzip.open(tmp,'wt',compresslevel=1) as f:json.dump(row,f,separators=(',',':'))
 tmp.replace(path);return str(path)
if __name__=='__main__':
 (H/'roots').mkdir(exist_ok=True);tasks=[(d,i) for d in DIMS for i in range(8)]
 if len(sys.argv)>1:tasks=[(int(sys.argv[1]),i) for i in range(int(sys.argv[2]),int(sys.argv[3]))]
 with ProcessPoolExecutor(max_workers=4) as pool:
  for path in pool.map(run11,tasks):print(path,flush=True)
