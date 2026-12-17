"""TRMP-GYM-07B: independent per-policy dose selection under stale target gradients."""
import argparse, copy, json, random, resource, time
import torch
import transfer as tr
from component_gauge import Model, rng, B, R

MODES=('svd2','full','initial','pair','blend')
DOSES=(.005,.015,.03,.055)
KS=(1,4)


def root(seed,chosen=None):
    torch.manual_seed(seed); m=Model(); tr.train_base(m,rng(seed+17),8); banks,prior,costs,info=tr.source(m,seed); rows=[]
    for drift in (0,4):
        tgt=copy.deepcopy(m); tr.train_base(tgt,rng(seed+50),drift)
        for fi,family in enumerate(('mapping','tail')):
            g=rng(seed+20000+100*drift+fi); train=[tr.target_batch(g,B,18,R,family) for _ in range(tr.STEPS)]; test=tr.target_batch(g,128,32,10,family)
            jobs=[(mode,k,d) for mode in MODES for k in KS for d in (DOSES if chosen is None else [chosen[f'{k}:{mode}']])]; random.Random(seed+drift+fi).shuffle(jobs)
            for mode,k,d in jobs:
                tr.DOSE=d
                row=tr.run(tgt,banks,prior,train,test,mode,k); row.update(drift=drift,family=family,edit_norm=d,source_cpu=costs.get(mode,0.)); rows.append(row)
    return dict(seed=seed,source_costs=costs,rows=rows)


def aggregate(roots,k,mode,d=None):
    rs=[[r for r in a['rows'] if r['mode']==mode and r['k']==k and (d is None or r['edit_norm']==d)] for a in roots]; n=len(roots); avg=lambda f:sum(sum(f(r) for r in x)/len(x) for x in rs)/n
    return dict(acc=avg(lambda r:r['test']['acc']),exact=avg(lambda r:r['test']['exact']),loss=avg(lambda r:r['test']['loss']),repair_ms=1000*avg(lambda r:r['cpu']),charged_ms=1000*avg(lambda r:r['cpu']+r['source_cpu']/4),dose=avg(lambda r:r['edit_norm']))


def main(n,tune_n):
    torch.set_num_threads(1); torch.set_num_interop_threads(1); t0=time.process_time(); tune=[root(2600000+i) for i in range(tune_n)]; chosen={}; tuning={}
    for k in KS:
        for mode in MODES:
            key=f'{k}:{mode}'; tab=[aggregate(tune,k,mode,d) for d in DOSES]; tuning[key]=tab; chosen[key]=min(tab,key=lambda x:(x['loss'],x['dose']))['dose']
    fresh=[root(2700000+i,chosen) for i in range(n)]; means={}; paired={}
    for k in KS:
        for mode in MODES:
            key=f'{k}:{mode}'; means[key]=aggregate(fresh,k,mode)
            if mode!='svd2':
                ds=[sum(r['test']['acc'] for r in a['rows'] if r['k']==k and r['mode']==mode)/4-sum(r['test']['acc'] for r in a['rows'] if r['k']==k and r['mode']=='svd2')/4 for a in fresh]; paired[key]=dict(deltas=ds,mean=sum(ds)/n,wins=sum(d>0 for d in ds),ties=sum(d==0 for d in ds))
    return dict(schema='TRMP-GYM-07B/v1',scope='exploratory independent dose tuning; unequal per-step dose, same target-call allowance and update count',config=dict(tune_roots=tune_n,tune_seed=2600000,fresh_roots=n,fresh_seed=2700000,edit_norms=DOSES,selection='minimum mean development depth-10 loss',reserved=[610000,610063]),env=dict(torch=torch.__version__,cpu=time.process_time()-t0,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),chosen=chosen,tuning=tuning,means=means,paired=paired,tune=tune,fresh=fresh)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--roots',type=int,default=8); p.add_argument('--tune-roots',type=int,default=4); a=p.parse_args(); print(json.dumps(main(a.roots,a.tune_roots),indent=2))
