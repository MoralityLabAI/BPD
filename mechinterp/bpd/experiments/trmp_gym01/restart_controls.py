"""TRMP-GYM-12B: static allocation, common initialization, time-specific tuning."""
import json, random, time, resource, sys
import numpy as np
import restart as r
MODES=('one','two','parallel','greedy','ucb','learned')
GAINS=(2.4,4.8,9.6); AMPS=(.05,.2)

def run(d,mode,g,a,seed,w,budget=None):
    c=r.C
    try:
        if mode in ('one','two'):r.C=1 if mode=='one' else 2
        return r.run(d,'parallel' if mode in ('one','two') else mode,g,a,seed,w,limit=40 if budget is None else 80,seconds=budget)
    finally:r.C=c

def fast_eliminate(rows,n):
    # Highest-pivot row echelon basis, then ascending back substitution.
    basis=[0]*n;mask=(1<<n)-1;rank=0
    for row in rows:
        while row&mask:
            j=(row&mask).bit_length()-1
            if not basis[j]:basis[j]=row;rank+=1;break
            row^=basis[j]
        else:
            if row>>n:raise ValueError('inconsistent')
    if rank!=n:return rank,None
    sol=0
    for j,row in enumerate(basis):
        val=(row>>n)^((row&sol).bit_count()&1);sol|=val<<j
    return rank,sol

def exact(d):
    t=time.process_time();n=d['kn'].shape[1];pred=[]
    for ix,sg,kn in zip(d['ix'].tolist(),d['sg'].tolist(),d['kn'].tolist()):
        rows=[(1<<j)|(int(v<0)<<n) for j,v in enumerate(kn) if v];rows += [sum(1<<j for j in row if j<n)|(int(v<0)<<n) for row,v in zip(ix,sg)]
        rank,sol=fast_eliminate(rows,n);assert rank==n;pred.append([1-2*(sol>>j&1) for j in range(n)])
    p=np.array(pred);e=r.Env(d['ix'],d['sg'],d['kn']);ok=e.count(p)==e.m;elapsed=time.process_time()-t;assert ok.all() and np.array_equal(p,d['truth'])
    return dict(solved=len(p),graphs=len(p),cpu=elapsed)

def check():
    assert fast_eliminate([1,2],2)==(2,0)
    assert fast_eliminate([1],2)==(1,None)
    try:fast_eliminate([1,5],2)
    except ValueError:pass
    else:raise AssertionError('accepted inconsistent')
    cases=0
    rng=random.Random(3939999)
    for n in range(1,20):
        for _ in range(30):
            sol=rng.randrange(1<<n);rows=[a|(((a&sol).bit_count()&1)<<n) for a in [rng.randrange(1<<n) for _ in range(n+5)]]
            assert fast_eliminate(rows,n)==r.eliminate(rows,n);cases+=1
    return cases

def main():
    t=time.process_time();checks=check();dev=[(3940000+i*100+j,r.make(3940000+i*100+j,s)) for i in range(3) for j,s in enumerate(r.TEST)];w,fit=r.train_controller(dev);budgets={};cal=[]
    for j in range(4):
        for seed,d in dev:
            if seed%100!=j:continue
            for _ in range(3):cal.append(dict(stratum=j,**run(d,'parallel',4.8,.2,seed+400,w)))
        budgets[j]=float(np.median([q['cpu'] for q in cal if q['stratum']==j]))
    tune=[]
    for seed,d in dev:
        jobs=[(m,g,a) for m in MODES for g in GAINS for a in AMPS];random.Random(seed).shuffle(jobs)
        for m,g,a in jobs:tune.append(dict(seed=seed,mode=m,gain=g,amp=a,**run(d,m,g,a,seed+400,w,budgets[seed%100])))
    chosen={m:max([(g,a) for g in GAINS for a in AMPS],key=lambda p:(sum(q['solved'] for q in tune if q['mode']==m and (q['gain'],q['amp'])==p),-p[0],-p[1])) for m in MODES}
    rows=[];timed=[];baselines=[]
    for i in range(8):
        for j,spec in enumerate(r.TEST):
            seed=3950000+i*100+j;d=r.make(seed,spec);baselines.append(dict(root=i,stratum=j,seed=seed,**exact(d)));jobs=[(m,a) for m in MODES for a in AMPS];random.Random(seed).shuffle(jobs)
            for m,a in jobs:rows.append(dict(root=i,stratum=j,seed=seed,mode=m,amp=a,**run(d,m,4.8,a,seed+400,w)))
            order=list(MODES);random.Random(seed+1).shuffle(order)
            for m in order:g,a=chosen[m];timed.append(dict(root=i,stratum=j,seed=seed,mode=m,gain=g,amp=a,budget=budgets[j],**run(d,m,g,a,seed+400,w,budgets[j])))
        print('root',i+1,file=sys.stderr,flush=True)
    def summary(rs):
        out={}
        for m in MODES:
            a=[q for q in rs if q['mode']==m];root=[sum(q['solved'] for q in a if q['root']==i) for i in range(8)];out[m]=dict(exact=sum(root)/(8*4*r.B),root_counts=root,strata=[sum(q['solved'] for q in a if q['stratum']==j)/(8*r.B) for j in range(4)],mean_ms=1000*float(np.mean([q['cpu'] for q in a])),mean_passes=float(np.mean([q['passes'] for q in a])))
        return out
    return dict(schema='TRMP-GYM-12B/v1',scope='exploratory same initialization and optimized exact baseline; time-specific tuning',seeds=[3950000+i*100 for i in range(8)],dev_seeds=[3940000+i*100 for i in range(3)],checks=checks,fit=fit,budgets=budgets,chosen=chosen,fixed={str(a):summary([q for q in rows if q['amp']==a]) for a in AMPS},timed=summary(timed),exact=baselines,rows=rows,timed_rows=timed,tuning=tune,calibration=cal,cpu=time.process_time()-t,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,reserved=[610000,610063])
if __name__=='__main__':print(json.dumps(main(),indent=2))
