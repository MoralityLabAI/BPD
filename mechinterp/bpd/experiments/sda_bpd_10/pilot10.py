"""SDA10 DEVELOPMENT registration, frozen before scoring.
32 fresh roots (8 per d=64,256,512,1024), five nested regimes, 8 epochs.
Writes 2048/4096/4096/8192, q=64. Data seeds disjoint from SDA09.
Primary operational contrast gated stride4 vs gated full, evaluated per dimension:
mean raw MSE gap <=.02 and mean native train+regroup time <=80% of full.
No noninferiority claim; timing on concurrent workers is descriptive.
Adaptive uses observed projected/random edge scores, stride2, periodic exploration.
Alternate proposal every second epoch, stride2. Same memory layout. Matched
migration control preserves intersection count on its own trajectory and chooses
from eight within-old-block coordinate permutations by closest discarded energy.
It is a negative control, not an independently calibrated placebo/sham.
No sealed confirmation, no native model evidence. Dense baseline d<=256.
"""
import pathlib,hashlib
H=pathlib.Path(__file__).resolve().parent
parent=H.parent/'sda_bpd_09'/'pilot.py'
s=parent.read_text();assert hashlib.sha256(s.encode()).hexdigest()=='b75cbe44850341e8062e76f457a9ec72dc4756e8de6a9fee9f34316d2a75c01f'
s=s[:s.index('ARMS=')].replace('[0x9092026,d,root,g]','[0x5a10c026,d,root,g]').replace('n=2048 if d<=128 else 4096','n=max(2048, 8*d, 4096 if d>=256 else 0)')
exec(compile(s,str(parent),'exec'))
lib.create_router10.argtypes=[I,I,I,I,ct.c_uint32,I,I,I,I];lib.create_router10.restype=P
DIMS=(64,256,512,1024)
REGS=['local','rank2','moving','anisotropic','permutation']
CONFIG={
 'uniform12':(12,0,1,1,0,0,0), 'uniform24':(24,0,1,1,0,0,0),
 'full':(12,32,1,1,0,0,0),'gate_full':(12,32,1,1,0,0,1),
 'gate_stride4':(12,32,4,1,0,0,1),'gate_alternate':(12,32,2,2,0,0,1),
 'gate_adaptive':(12,32,2,1,1,0,1),'migration_null':(12,32,1,1,0,1,1)}
ARMS=['known','random','wide128',*CONFIG]
def arm10(d,root,g,name,data):
 p,p2,X,Y,TX,TY=data;n=len(X);ep=n//8;lr=.8
 rng=np.random.default_rng(np.random.SeedSequence([0x10a9,d,root,g]));p0=route(rng,d);losses=np.empty(n)
 if name=='dense':
  A=np.zeros((d,d));w=np.empty(d);t=time.perf_counter_ns();lib.train_dense(d,n,ptr(A),ptr(X),ptr(Y),lr,ptr(w),ptr(losses));tm=(time.perf_counter_ns()-t)/1e6;pred=TX@A.T;test=np.sum((pred-TY)**2,axis=1)
  return dict(mse=float(test.mean()),train_ms=tm,regroup_ms=0.,persistent=A.nbytes,workspace=w.nbytes,events=[],test_losses=test.tolist(),write_losses=losses.tolist())
 b=min(128,d) if name=='wide128' else 4;s=state(d,b,2,p if name=='known' else p0,rng);w=np.empty(d+4);h=None;events=[];tm=rm=0.;persistent=sum(a.nbytes for a in s);workspace=w.nbytes
 if name in CONFIG:
  k,m,stride,interval,adaptive,sham,gate=CONFIG[name];seed=int(rng.integers(1,2**32-1,dtype=np.uint32))
  h=lib.create_router10(d,k,m,0,seed,stride,interval,adaptive,sham);assert h;persistent+=lib.router_bytes(h,0);workspace+=lib.router_bytes(h,1)
 try:
  for start in range(0,n,ep):
   q,B,U,V=s;truth=p if start<n//2 else p2;cover=lib.route_coverage(h,ptr(truth)) if h else None
   t=time.perf_counter_ns();lib.train_epoch(h,d,b,2,ep,ptr(q),ptr(B),ptr(U),ptr(V),ptr(X[start:]),ptr(Y[start:]),lr,ptr(w),ptr(losses[start:]));tm+=(time.perf_counter_ns()-t)/1e6
   if h and start+ep<n:
    o=np.empty(14);t=time.perf_counter_ns();lib.regroup_router(h,ptr(q),ptr(B),gate,ptr(o));rm+=(time.perf_counter_ns()-t)/1e6
    assert len(np.unique(q))==d and o[5]<=d*k and o[6]<=d*k and o[9]==o[10] and np.isfinite(o).all()
    events.append(dict(after=start+ep,coverage=cover,recall=recall(q,truth),accept=int(o[0]),discarded=float(o[1]) if o[0] else 0.,proposed_discarded=float(o[7]),dose_error=float(o[8]),support_count=int(o[9]),gain=float(o[2]),threshold=float(o[3]),changed=int(o[4]),edges=int(o[5]),pair_edges=int(o[6]),sketch_samples=int(o[11]),projection_slots=int(o[12]),evidence_ratio=float(o[13])))
  pred=read(s,TX);test=np.sum((pred-TY)**2,axis=1);assert np.isfinite(test).all() and np.isfinite(losses).all()
  return dict(mse=float(test.mean()),train_ms=tm,regroup_ms=rm,persistent=persistent,workspace=workspace,events=events,test_losses=test.tolist(),write_losses=losses.tolist(),final_recall=recall(s[0],p2) if b==4 else None,final_coverage=lib.route_coverage(h,ptr(p2)) if h else None)
 finally:
  if h:lib.destroy_router(h)
def run10(task):
 d,root=task;lib.threads(1);path=H/'roots'/f'{d}_{root}.json.gz'
 if path.exists():return str(path)
 regimes={}
 for g,name in enumerate(REGS):
  data=stream(d,root,g);arms=ARMS+(['dense'] if d<=256 else []);rng=np.random.default_rng(np.random.SeedSequence([0x19aa,d,root,g]));regimes[name]={a:arm10(d,root,g,a,data) for a in rng.permutation(arms)}
 row=dict(id=f'sda10-{d}-{root}',d=d,root=root,regimes=regimes);tmp=path.with_suffix('.tmp')
 with gzip.open(tmp,'wt',compresslevel=1) as f:json.dump(row,f,separators=(',',':'))
 tmp.replace(path);return str(path)
if __name__=='__main__':
 (H/'roots').mkdir(exist_ok=True);tasks=[(d,i) for d in DIMS for i in range(8)]
 if len(sys.argv)>1:tasks=[(int(sys.argv[1]),i) for i in range(int(sys.argv[2]),int(sys.argv[3]))]
 with ProcessPoolExecutor(max_workers=4) as pool:
  for path in pool.map(run10,tasks):print(path,flush=True)
