"""CV-03: CPU-only development gym for cost-aware recurrent intervention evaluation.
Run against pinned EvalMath CV-02. Procedural frozen tied recurrence, not a native BPD checkpoint.
"""
import os, resource, signal, time, argparse, json, hashlib
from pathlib import Path
from collections import defaultdict
from contextlib import contextmanager
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
CAP=2*1024**3
resource.setrlimit(resource.RLIMIT_AS,(CAP,CAP))
import numpy as np
from spiral_ln.evaluation_cv02 import Planner, weights, audit_extension, digest
from spiral_ln.evaluation_cv import audit_manifest

SEED=20261207
D,V=12,8
ACTIONS=('ADD_FRESH_ROOTS','ADD_FIT_SEEDS','RESAMPLE_SPLITS')
# Declared work units, not a wall-time equivalence claim.
FIT_COST,SCORE_COST,ROOT_COST=8,1,4
FLOOR=.05

@contextmanager
def deadline():
    def expired(*_): raise TimeoutError('25 second arm limit')
    old=signal.signal(signal.SIGALRM,expired); signal.setitimer(signal.ITIMER_REAL,25)
    try: yield
    finally:
        signal.setitimer(signal.ITIMER_REAL,0); signal.signal(signal.SIGALRM,old)


def rng(*ids): return np.random.default_rng(np.random.SeedSequence([SEED,*ids]))


def fixture(panel):
    q,_=np.linalg.qr(rng(panel,1).normal(size=(D,D)))
    w=q@np.diag(np.linspace(.93,.55,D))@q.T
    return q,w


def world(panel, kind, i, q, w):
    g=rng(panel,kind,i); difficulty=i%2
    # All views share a task root and a signed corruption mechanism.
    s=g.choice([-1.,1.]); cue=np.full(V,s)
    latent=g.normal(0,.7,(V,6,D)); latent[:,:,0]+=g.normal(0,.35)
    h=np.zeros((V,D))
    for t in range(3): h=h@w+latent[:,t]@q.T
    damage=np.zeros((V,D)); damage[:,0]=s*(1.4+.9*difficulty)+g.normal(0,.22,V)
    damage[:,1:]=g.normal(0,.3,(V,D-1)); damage[:,1]+=s*g.normal(0,.9)
    corrupt=h+damage@q.T
    clean_final=h.copy()
    for t in range(3,6): clean_final=clean_final@w+latent[:,t]@q.T
    return {'cue':cue,'clean':h,'corrupt':corrupt,'suffix':latent[:,3:]@q.T,
            'target':clean_final@q[:,0]>=0}


def unit(x):
    n=np.linalg.norm(x)
    if n<1e-12: raise ValueError('degenerate intervention direction')
    return x/n


def fit(worlds, seed):
    # Train a signed rank-one state correction on paired clean/corrupt states.
    # Matched sham uses a shuffled independent sign per training root.
    g=np.random.default_rng(seed); n=len(worlds)
    target=np.array([((r['clean']-r['corrupt'])*r['cue'][:,None]).mean(axis=0) for r in worlds])
    signs=np.ones(n); signs[:n//2]=-1; g.shuffle(signs)
    a,b=g.normal(0,.12,(2,D)); indices=g.integers(n,size=(8,4))
    for ix in indices:
        a+=.35*(target[ix].mean(axis=0)-a)
        b+=.35*((target[ix]*signs[ix,None]).mean(axis=0)-b)
    return unit(a),unit(b)


def score(r,directions,q,w):
    dose=1.5
    def pred(direction):
        h=r['corrupt']+dose*r['cue'][:,None]*direction
        for t in range(3): h=h@w+r['suffix'][:,t]
        return h@q[:,0]>=0
    a,b=directions
    acc=[float(np.mean(pred(d)==r['target'])) for d in (a,b,np.zeros(D),-a)]
    norm=[float(np.linalg.norm(dose*d)) for d in (a,b)]
    if abs(norm[0]-norm[1])>1e-12 or abs(norm[0]-dose)>1e-12: raise ValueError('delivery gate failed')
    return {'effect':acc[0]-acc[1],'causal':acc[0],'sham':acc[1],
            'zero':acc[2],'negative':acc[3],'dose':norm}


def schedules(panel):
    all_roots=[f'd{i:02}' for i in range(30)]; fresh=[f'f{i:02}' for i in range(10)]
    dev=all_roots+fresh; sealed=[f'c{i:02}' for i in range(60)]; g=rng(panel,2)
    def split(pool):
        te=sorted(str(x) for parity in (0,1) for x in g.choice([r for r in pool if int(r[1:])%2==parity],3,replace=False))
        return te,sorted(set(all_roots)-set(te))
    tests={}; train={}
    for s in range(5): tests[str(s)],train[str(s)]=split(all_roots)
    base=tuple((r,s,str(f)) for s in train for f in (0,1) for r in tests[s]); seen=sorted({r for r,s,f in base})
    more_t=dict(train); more=[]
    for s in range(5,10):
        te,more_t[str(s)]=split(seen); more.extend((r,str(s),str(f)) for f in (0,1) for r in te)
    candidates={
        'ADD_FRESH_ROOTS':(base+tuple((r,s,str(f)) for r in fresh for s in train for f in (0,1)),train,140),
        'ADD_FIT_SEEDS':(base+tuple((r,s,str(f)) for s in train for f in (2,3) for r in tests[s]),train,140),
        'RESAMPLE_SPLITS':(base+tuple(more),more_t,140)}
    audit_manifest(base,train,dev,sealed)
    for action,(k,t,cost) in candidates.items():
        audit_extension(base,train,k,t,action,dev,sealed)
        new=set(k)-set(base); fits={(s,f) for r,s,f in new}-{(s,f) for r,s,f in base}
        roots={r for r,s,f in new}-{r for r,s,f in base}
        assert cost==len(new)*SCORE_COST+len(fits)*FIT_COST+len(roots)*ROOT_COST
    return base,train,candidates,dev,sealed


def panel_run(panel, reference_n):
    q,w=fixture(panel); base,train,candidates,dev,sealed=schedules(panel)
    worlds={}; acquisition={}
    for r in dev:
        start=time.process_time(); worlds[r]=world(panel,3 if r[0]=='d' else 4,int(r[1:]),q,w); acquisition[r]=time.process_time()-start
    fits={}; refs={}; rows={}; times=defaultdict(float); raw=[]
    def collect(keys,t):
        for r,s,f in keys:
            k=(s,f)
            if k not in fits:
                with deadline():
                    start=time.process_time(); seed=int(rng(panel,6,int(s),int(f)).integers(2**32)); fits[k]=fit([worlds[x] for x in t[s]],seed)
                    times['fit']+=time.process_time()-start
            if (r,s,f) not in rows:
                with deadline():
                    start=time.process_time(); rows[r,s,f]=score(worlds[r],fits[k],q,w); times['score']+=time.process_time()-start
    collect(base,train)
    planner=Planner(base,train,candidates,mode='root'); decision=planner.decide([rows[k]['effect'] for k in base],FLOOR)
    def measure(keys):
        ww=np.array(weights(keys,'root'),float); val=np.array([rows[k]['effect'] for k in keys]); ref=np.array([refs[k[1:]] for k in keys]);
        return {'estimate':float(ww@val),'reference':float(ww@ref),'delta':float(ww@(val-ref)),
                'groups':len({k[0] for k in keys}),'rows':len(keys),'fits':len({k[1:] for k in keys})}
    pilot_time={**times,'acquire':sum(acquisition[r] for r in dev if r[0]=='d')}; tranche={}
    # Counterfactual replay of every frozen policy AFTER the pilot choice.
    for action,(k,t,cost) in candidates.items():
        before=dict(times); collect(k,t)
        tranche[action]={name:times[name]-before.get(name,0.) for name in times}
        tranche[action]['acquire']=sum(acquisition[r] for r in dev if r[0]=='f') if action=='ADD_FRESH_ROOTS' else 0.
    # Reference risk is computed only after allocation and all replay arms.
    reference_start=time.process_time(); reference=[world(panel,5,i,q,w) for i in range(reference_n)]
    for k in fits:
        with deadline(): refs[k]=float(np.mean([score(x,fits[k],q,w)['effect'] for x in reference]))
    reference_cpu=time.process_time()-reference_start
    outcome={'PILOT_ONLY':measure(base),**{action:measure(k) for action,(k,t,cost) in candidates.items()}}
    selected=decision['decision']; used=selected if selected in ACTIONS else 'PILOT_ONLY'
    for k,v in sorted(rows.items()): raw.append({'key':list(k),**v})
    return {'panel':panel,'pilot_train_sha256':digest(train),'sealed_ids_sha256':digest(sealed),'decision':decision,
            'policies':outcome,'adaptive_policy':used,'adaptive_delta':outcome[used]['delta'],
            'cpu_seconds':{'pilot':pilot_time,'tranches':tranche,'offline_reference':reference_cpu},'raw_rows':raw,
            'pilot_train':train,'candidate_manifests':{a:{'keys':k,'train':t,'sha256':digest({'keys':k,'train':t})} for a,(k,t,_) in candidates.items()},
            'fit_directions':{'/'.join(k):[v.tolist() for v in ds] for k,ds in sorted(fits.items())},
            'reference_by_fit':{'/'.join(k):v for k,v in sorted(refs.items())}}


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--panels',type=int,default=8); p.add_argument('--reference-roots',type=int,default=256); p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if not 1<=args.panels<=128 or not 32<=args.reference_roots<=2048: p.error('bounded panel/reference counts required')
    t=time.process_time(); records=[panel_run(i,args.reference_roots) for i in range(args.panels)]
    metrics={a:float(np.mean([r['policies'][a]['delta']**2 for r in records])) for a in ('PILOT_ONLY',*ACTIONS)}
    metrics['ADAPTIVE']=float(np.mean([r['adaptive_delta']**2 for r in records]))
    data={'schema':'BPD/CV-03/v1','evidence':'procedural_development_only','seed':SEED,'floor_diagnostic':FLOOR,
          'budget_units':140,'cost_model':{'fit':FIT_COST,'score':SCORE_COST,'new_root':ROOT_COST},
          'reference_roots_per_panel':args.reference_roots,'mse_benchmark_adjusted_delta':metrics,
          'adaptive_counts':{a:sum(r['adaptive_policy']==a for r in records) for a in ('PILOT_ONLY',*ACTIONS)},
          'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
          'evalmath_sha256':{m:hashlib.sha256(Path(__import__('spiral_ln.'+m,fromlist=['']).__file__).read_bytes()).hexdigest() for m in ('evaluation_cv','evaluation_cv02')},
          'cpu_seconds':time.process_time()-t,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          'address_space_cap_bytes':CAP,'records':records}
    args.out.parent.mkdir(parents=True,exist_ok=True); args.out.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
    print(json.dumps({k:v for k,v in data.items() if k!='records'},indent=2))

if __name__=='__main__': main()
