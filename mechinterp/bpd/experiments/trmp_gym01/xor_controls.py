"""TRMP-GYM-08B: equal-dose source transfer and separately tuned CPU policies."""
import json,time,random,resource
import torch
import xor_prior as x
MODES=('target','full','source','shuffled','random','momentum')
DOSES=(.10,.20,.40)
ALPHAS=(.25,.50)
BUDGET=.06

def jobs():
    return [(m,d,a) for m in MODES for d in DOSES for a in (ALPHAS if m in ('source','shuffled','random','momentum') else (0.,))]

def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1);start=time.process_time();tune=[];fresh=[];equal=[];chosen={}
    for i in range(3):
        seed=2820000+i;m,p,c,targets=x.setup(seed,96)
        for f,tr,te in targets:
            specs=jobs();random.Random(seed+(f=='ternary')).shuffle(specs)
            for mode,d,a in specs:
                r=x.run(m,p,tr,te,mode,d,a,k=4,budget=BUDGET,overhead=c.get(mode,0.)/2);tune.append(dict(seed=seed,family=f,**r))
    for mode in MODES:
        scores=[]
        for _,d,a in [j for j in jobs() if j[0]==mode]:
            rr=[r for r in tune if r['mode']==mode and r['dose']==d and r['alpha']==a];s=x.aggregate(rr)
            # Optimize exact solves, break ties with log loss and smaller norm.
            scores.append((-s['exact'],s['loss'],d,a))
        _,_,d,a=min(scores);chosen[mode]=(d,a)
    for i in range(8):
        seed=2830000+i;m,p,c,targets=x.setup(seed,96)
        for f,tr,te in targets:
            specs=list(MODES);random.Random(seed+(f=='ternary')).shuffle(specs)
            for mode in specs:
                d,a=chosen[mode];r=x.run(m,p,tr,te,mode,d,a,k=4,budget=BUDGET,overhead=c.get(mode,0.)/2);fresh.append(dict(seed=seed,family=f,**r))
            # Identical target access, norm, and source mixing strength for source/null arms.
            for d in (.20,.40):
                for mode in MODES:
                    a=.5 if mode in ('source','shuffled','random','momentum') else 0.
                    r=x.run(m,p,tr,te,mode,d,a,k=4,overhead=c.get(mode,0.)/2);equal.append(dict(seed=seed,family=f,**r))
    def summarize(rows):
        means={};paired={}
        for mode in MODES:
            rr=[r for r in rows if r['mode']==mode];means[mode]=x.aggregate(rr);paired[mode]={}
            for metric in ('acc','exact'):
                ds=[]
                for seed in sorted({r['seed'] for r in rr}):
                    a=[r['test'][metric] for r in rr if r['seed']==seed];b=[r['test'][metric] for r in rows if r['seed']==seed and r['mode']=='target'];ds.append(sum(a)/len(a)-sum(b)/len(b))
                paired[mode][metric]=dict(deltas=ds,mean=sum(ds)/len(ds),wins=sum(d>0 for d in ds),ties=sum(d==0 for d in ds))
        return dict(means=means,paired=paired)
    return dict(schema='TRMP-GYM-08B/v1',scope='exploratory independent equal-dose and separately tuned timed XOR experiments',config=dict(tune_seeds=[2820000,2820002],fresh_seeds=[2830000,2830007],budget=BUDGET,reuse=2,doses=DOSES,alphas=ALPHAS,selection='max mean development whole-instance solve fraction, then lower loss and smaller dose',reserved=[610000,610063]),env=dict(torch=torch.__version__,threads=1,cpu=time.process_time()-start,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),chosen=chosen,timed=summarize(fresh),equal_dose={str(d):summarize([r for r in equal if r['dose']==d]) for d in (.20,.40)},tuning_rows=tune,timed_rows=fresh,equal_rows=equal)

if __name__=='__main__':print(json.dumps(main(),indent=2))
