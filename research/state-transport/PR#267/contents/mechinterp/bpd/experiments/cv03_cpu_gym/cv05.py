"""CV-05: pilot-only fit disagreement allocation, procedural CPU gym."""
import gym as g
import cv04 as old
import argparse, hashlib, json, resource, time
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from spiral_ln.evaluation_cv02 import Planner, weights
ROOT, SEEDS, SPLIT = g.ACTIONS
STOP='PILOT_ONLY'
DEV_HASHES={'cv03':'1292a1b6b304b28daf179cf3d44fa7ef1b77d92ffd76f4ebd77b640406d5715d','cv04':'fd1542143bc83362a65a459357da171735126745026f7f34d402ca0a8a2c9131'}
REGIMES={'standard':[20261213,48,8,.12],'fit_stress':[20261214,64,1,.8],
         'initialization_only':[20261215,24,8,.8],'updates_only':[20261216,24,1,.12]}
GRID={'loss':[.2,.3,.4,.5,.6,.7], 'direction':[.025,.05,.1,.2,.3,.4,.5]}
SECONDARY={'loss':.3,'direction':.1}
BOOT=10000
REF=512

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def diagnostics(keys, effects, fits):
    """Center paired losses within split; compare signed causal directions."""
    cells=defaultdict(dict)
    for (r,s,f),v in zip(keys,effects,strict=True):
        if f in cells[s,r]: raise ValueError('duplicate row')
        cells[s,r][f]=float(v)
    by=defaultdict(list)
    for (s,r),v in sorted(cells.items()):
        if set(v)!={'0','1'} or not all(np.isfinite(list(v.values()))): raise ValueError('two matched pilot fits required')
        by[s].append([v['0'],v['1']])
    if len(by)<2 or min(map(len,by.values()))<2: raise ValueError('insufficient split support')
    D=M=U=0.; angles=[]; sham=[]
    for s,rows in sorted(by.items()):
        a=np.asarray(rows); m=a.mean(1); d=(a[:,0]-a[:,1])/2
        D+=float(np.sum((d-d.mean())**2)); M+=float(np.sum((m-m.mean())**2)); U+=len(d)*float(d.mean()**2)
        for arm,arr in enumerate((angles,sham)):
            x,y=(np.asarray(fits[s,f][arm],float) for f in ('0','1'))
            if x.ndim!=1 or x.shape!=y.shape or not np.isfinite(x).all() or not np.isfinite(y).all() or min(np.linalg.norm(x),np.linalg.norm(y))<1e-12: raise ValueError('invalid direction')
            arr.append(float(np.clip((1-(x@y)/(np.linalg.norm(x)*np.linalg.norm(y)))/2,0,1)))
    return {'loss':D/(D+M) if D+M else None,'common_shift':U/(D+M+U) if D+M+U else None,
            'direction':float(np.mean(angles)),'sham_direction':float(np.mean(sham)),
            'splits':len(by),'root_split_pairs':len(cells)}

def action(gate, features, rule):
    if gate not in g.ACTIONS: return STOP
    if rule is None: return ROOT
    x=features.get(rule['feature'])
    return SEEDS if x is not None and np.isfinite(x) and x>=rule['threshold'] else ROOT

def pilot_record(r):
    keys=sorted(set.intersection(*(set(map(tuple,m['keys'])) for m in r['candidate_manifests'].values())))
    y={tuple(row['key']):row['effect'] for row in r['raw_rows']}
    fits={tuple(k.split('/')):v for k,v in r['fit_directions'].items()}
    return {'features':diagnostics(keys,[y[k] for k in keys],fits),
            'gate':r['decision'].get('cv02_decision',r['decision']['decision']),
            'errors':{a:r['policies'][a]['delta']**2 for a in (STOP,*g.ACTIONS)}}

def loss(r,a): return r['errors'][a if r['gate'] in g.ACTIONS else STOP]

def calibrate(a,b):
    for name,p in [('cv03',a),('cv04',b)]:
        if sha(p)!=DEV_HASHES[name]: raise ValueError('development hash mismatch '+name)
    a,b=(json.loads(Path(p).read_text()) for p in (a,b))
    groups={'standard':[pilot_record(r) for r in a['records']+b['records']['standard']],
            'fit_stress':[pilot_record(r) for r in b['records']['fit_stress']]}
    idx={k:np.random.default_rng(20261217+i).integers(len(v),size=(BOOT,len(v))) for i,(k,v) in enumerate(groups.items())}
    pilot={k:np.mean([r['errors'][STOP] for r in v]) for k,v in groups.items()}
    rows=[]
    for feature,thresholds in GRID.items():
        for t in thresholds:
            rule={'feature':feature,'threshold':t}; stats={}; bs=[]
            for k,rs in groups.items():
                acts=[action(r['gate'],r['features'],rule) for r in rs]; d=np.array([loss(r,z)-loss(r,ROOT) for r,z in zip(rs,acts)]) / pilot[k]
                boot=d[idx[k]].mean(axis=1); bs.append(boot)
                stats[k]={'overrides':acts.count(SEEDS),'relative_difference':float(d.mean()),'ci':np.quantile(boot,[.025,.975]).tolist()}
            balanced=(bs[0]+bs[1])/2; upper=float(np.quantile(balanced,.975)); overrides=sum(s['overrides'] for s in stats.values())
            rows.append({**rule,'groups':stats,'overrides':overrides,'balanced_relative_difference':float(np.mean([s['relative_difference'] for s in stats.values()])),
                         'balanced_ci':np.quantile(balanced,[.025,.975]).tolist(),'eligible':overrides>=8 and upper<=0 and stats['standard']['ci'][1]<=.05})
    eligible=[r for r in rows if r['eligible']]; best=min(eligible,key=lambda r:r['balanced_relative_difference']) if eligible else None
    return {'schema':'BPD/CV-05/frozen/v1','dev_hashes':DEV_HASHES,'regimes':REGIMES,'reference_roots':REF,'grid':rows,
            'primary':{k:best[k] for k in ('feature','threshold')} if best else None,'secondary':SECONDARY,
            'development_counts':{k:{'panels':len(v),'gate_pass':sum(r['gate'] in g.ACTIONS for r in v)} for k,v in groups.items()},
            'guard':'>=8 overrides; balanced relative-difference bootstrap upper <=0; standard upper <=0.05 pilot MSE. Equal weight regimes. Descriptive tuning only.'}

def make_fit(updates,init):
    def fit(worlds,seed):
        rng=np.random.default_rng(seed); n=len(worlds)
        target=np.array([((r['clean']-r['corrupt'])*r['cue'][:,None]).mean(axis=0) for r in worlds])
        signs=np.ones(n); signs[:n//2]=-1; rng.shuffle(signs)
        a,b=rng.normal(0,init,(2,g.D)); indices=rng.integers(n,size=(updates,4))
        for ix in indices:
            a+=.35*(target[ix].mean(axis=0)-a); b+=.35*((target[ix]*signs[ix,None]).mean(axis=0)-b)
        return g.unit(a),g.unit(b)
    return fit

def batch_reference(worlds, directions,q,w):
    batch={k:np.concatenate([r[k] for r in worlds],axis=0) for k in ('cue','corrupt','suffix','target')}
    return g.score(batch,directions,q,w)['effect']

def panel_run(panel,ref_n,frozen,fit):
    q,w=g.fixture(panel); base,train,candidates,dev,sealed=g.schedules(panel)
    worlds={}; acquisition={}; fits={}; rows={}; times=defaultdict(float)
    for r in dev:
        t=time.process_time(); worlds[r]=g.world(panel,3 if r[0]=='d' else 4,int(r[1:]),q,w); acquisition[r]=time.process_time()-t
    def collect(keys,tr):
        for r,s,f in keys:
            k=s,f
            if k not in fits:
                with g.deadline():
                    t=time.process_time(); fits[k]=fit([worlds[x] for x in tr[s]],int(g.rng(panel,6,int(s),int(f)).integers(2**32))); times['fit']+=time.process_time()-t
            if (r,s,f) not in rows:
                with g.deadline():
                    t=time.process_time(); rows[r,s,f]=g.score(worlds[r],fits[k],q,w); times['score']+=time.process_time()-t
    collect(base,train)
    t=time.process_time(); y=[rows[k]['effect'] for k in base]
    baseline=Planner(base,train,candidates,mode='root').decide(y,g.FLOOR)
    features=diagnostics(base,y,fits); gate=baseline['decision']
    choices={'CV02':gate if gate in g.ACTIONS else STOP,'CV05':action(gate,features,frozen['primary']),
             **{k.upper():action(gate,features,{'feature':k,'threshold':v}) for k,v in frozen['secondary'].items()}}
    planner_cpu=time.process_time()-t
    pilot_time={**times,'acquire':sum(acquisition[r] for r in dev if r[0]=='d')}; tranche={}
    for a,(keys,tr,cost) in candidates.items():
        before=dict(times); collect(keys,tr); tranche[a]={k:times[k]-before.get(k,0.) for k in times}; tranche[a]['acquire']=sum(acquisition[r] for r in dev if r[0]=='f') if a==ROOT else 0.
    t=time.process_time(); reference=[g.world(panel,5,i,q,w) for i in range(ref_n)]; refs={}
    for k,v in fits.items():
        with g.deadline(): refs[k]=batch_reference(reference,v,q,w)
    ref_cpu=time.process_time()-t
    def measure(keys):
        ww=np.asarray(weights(keys,'root'),float); val=np.array([rows[k]['effect'] for k in keys]); ref=np.array([refs[k[1:]] for k in keys]);
        return {'estimate':float(ww@val),'reference':float(ww@ref),'delta':float(ww@(val-ref)),'groups':len({k[0] for k in keys}),'rows':len(keys),'fits':len({k[1:] for k in keys})}
    out={STOP:measure(base),**{a:measure(k) for a,(k,tr,cost) in candidates.items()}}
    assert all(k[0] not in sealed for k in rows)
    return {'panel':panel,'seed':g.SEED,'gate':gate,'features':features,'choices':choices,'baseline':baseline,'policies':out,
            'train':train,'candidate_manifests':{a:{'keys':k,'train':tr,'sha256':g.digest({'keys':k,'train':tr})} for a,(k,tr,cost) in candidates.items()},
            'sealed_ids_sha256':g.digest(sealed),'raw_rows':[{'key':list(k),**v} for k,v in sorted(rows.items())],
            'directions':{'/'.join(k):[v.tolist() for v in ds] for k,ds in sorted(fits.items())},'reference_by_fit':{'/'.join(k):v for k,v in refs.items()},
            'cpu_seconds':{'pilot':pilot_time,'tranches':tranche,'planner':planner_cpu,'offline_reference':ref_cpu}}

def summarize(records,seed):
    def chosen(r,p):
        if p in r['choices']: return r['choices'][p]
        return p if r['gate'] in g.ACTIONS else STOP
    policies=(STOP,*g.ACTIONS,'CV02','CV05','LOSS','DIRECTION')
    vals={p:np.array([r['policies'][chosen(r,p)]['delta']**2 for r in records]) for p in policies}
    idx=np.random.default_rng(seed).integers(len(records),size=(BOOT,len(records))); pilot=vals[STOP][idx].mean(1); fresh=vals[ROOT][idx].mean(1)
    out={}
    for p,v in vals.items():
        b=v[idx].mean(1); out[p]={'mse':float(v.mean()),'reduction_vs_pilot':float(1-v.mean()/vals[STOP].mean()),'reduction_ci':np.quantile(1-b/pilot,[.025,.975]).tolist(),'difference_vs_fresh':float((v-vals[ROOT]).mean()),'difference_vs_fresh_ci':np.quantile(b-fresh,[.025,.975]).tolist(),'choices':dict(Counter(chosen(r,p) for r in records))}
    active=[r for r in records if r['gate'] in g.ACTIONS]
    def auc(feature):
        x=[r['features'][feature] for r in active if r['policies'][SEEDS]['delta']**2<r['policies'][ROOT]['delta']**2 and r['features'][feature] is not None]
        y=[r['features'][feature] for r in active if r['policies'][SEEDS]['delta']**2>r['policies'][ROOT]['delta']**2 and r['features'][feature] is not None]
        return {'auc':float(np.mean([float(a>b)+.5*float(a==b) for a in x for b in y])) if x and y else None,'seed_wins':len(x),'root_wins':len(y)}
    return {'panels':len(records),'gate_pass':len(active),'metrics':out,'winner_auc':{f:auc(f) for f in ('loss','direction')},'median_features':{f:float(np.median([r['features'][f] for r in active if r['features'][f] is not None])) if active and any(r['features'][f] is not None for r in active) else None for f in ('loss','direction')},'mean_tranche_cpu_seconds':{a:float(np.mean([sum(r['cpu_seconds']['tranches'][a].values()) for r in records])) for a in g.ACTIONS}}

def run(path,out,regime):
    frozen=json.loads(Path(path).read_text()); assert frozen['schema']=='BPD/CV-05/frozen/v1' and frozen['regimes']==REGIMES and frozen['dev_hashes']==DEV_HASHES and frozen['secondary']==SECONDARY and frozen['reference_roots']==REF
    t=time.process_time(); seed,n,steps,init=REGIMES[regime]; g.SEED=seed; fit=make_fit(steps,init); rows=[]
    for i in range(n): rows.append(panel_run(i,REF,frozen,fit))
    p=Path(__file__).parent
    receipt={'schema':'BPD/CV-05/v1','evidence':'procedural_development_only','regime':regime,'frozen_sha256':sha(path),'sources':{f:sha(p/f) for f in ('cv05.py','gym.py','cv04.py','spiral_ln/evaluation_cv.py','spiral_ln/evaluation_cv02.py','test_cv05.py')},'summary':summarize(rows,20261218+list(REGIMES).index(regime)),'resources':{'cpu_seconds':time.process_time()-t,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'address_space_cap_bytes':g.CAP},'records':rows}
    Path(out).write_text(json.dumps(receipt,sort_keys=True,indent=2)+'\n'); print(json.dumps({k:v for k,v in receipt.items() if k!='records'},indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__); s=p.add_subparsers(dest='cmd',required=True)
    c=s.add_parser('freeze'); c.add_argument('--cv03',required=True); c.add_argument('--cv04',required=True); c.add_argument('--out',required=True)
    r=s.add_parser('run'); r.add_argument('--frozen',required=True); r.add_argument('--out',required=True); r.add_argument('--regime',choices=REGIMES,required=True)
    a=p.parse_args()
    if a.cmd=='freeze': Path(a.out).write_text(json.dumps(calibrate(a.cv03,a.cv04),sort_keys=True,indent=2)+'\n')
    else: run(a.frozen,a.out,a.regime)

if __name__=='__main__': main()
