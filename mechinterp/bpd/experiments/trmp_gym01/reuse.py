"""TRMP-GYM-09: source sample/reuse scaling with exact total-gradient matching."""
import argparse,json,random,time,resource,platform,sys
import torch
import xor_prior as x
import mod3 as m3
SAMPLES=(1,2,4,8);REUSE=(2,4,8);K=4;B=12;FAMILIES=('mixed','ternary')

def setup(api,seed,n_targets):
    torch.manual_seed(seed);m=api.Net();opt=torch.optim.Adam(m.parameters(),lr=.008);r=random.Random(seed+1000)
    for _ in range(8):
        b=api.batch(r,B,12,'pair');l=api.obj(m,b,4,None,deep=True);opt.zero_grad();l.backward();opt.step()
    m.requires_grad_(False);w=m.msg.weight.detach();r=random.Random(seed+2000);s=[];sh=[];cost=[];costsh=[]
    for j in range(8):
        t=time.process_time();d=api.batch(r,B,18,'pair');s.append(api.grad(m,d,w));cost.append(time.process_time()-t)
        t=time.process_time();p=torch.randperm(18,generator=torch.Generator().manual_seed(seed+3000+j));sh.append(api.grad(m,d,w,p));costsh.append(time.process_time()-t)
    targs=[]
    for j in range(n_targets):
        r=random.Random(seed+4000+j);family=FAMILIES[j%2];train=[api.batch(r,B,18,family) for _ in range(12)];test=api.batch(r,48,26,family);targs.append((family,train,test))
    return m,s,sh,cost,costsh,targs

def normalize(z):return z/z.norm().clamp_min(1e-12)
def run(api,m,target,dose,alpha,prior=None,extra=0):
    family,train,test=target;w=m.msg.weight.detach().clone();t=time.process_time();calls=0;angles=[];norms=[]
    for j in range(K):
        n=extra//K+int(j<extra%K);g=api.grad(m,train[j],w);calls+=1
        if n:
            gg=[api.grad(m,train[K+sum(extra//K+int(i<extra%K) for i in range(j))+i],w) for i in range(n)];g=(g+sum(gg))/(n+1);calls+=n
        if prior is not None:
            angles.append(float((normalize(g)*normalize(prior)).sum()));g=(1-alpha)*normalize(g)+alpha*normalize(prior)
        u,s,v=torch.linalg.svd(g,full_matrices=False);d=normalize((u[:,:2]*s[:2])@v[:2]);delta=dose*d
        assert abs(float(delta.norm())-dose)<2e-6
        assert int(torch.linalg.matrix_rank(delta,atol=1e-6,rtol=0))<=2
        w=w-delta;norms.append(float(delta.norm()))
    elapsed=time.process_time()-t;assert calls==K+extra
    return dict(calls=calls,cpu=elapsed,angle=sum(angles)/len(angles) if angles else None,dose_sum=sum(norms),test=api.score(m,test,w))

def avg(xs,fn):return sum(fn(x) for x in xs)/len(xs)
def study(field,roots,tune_roots):
    api=x if field==2 else m3;base=3100000 if field==2 else 3200000;t0=time.process_time();tune=[]
    for i in range(tune_roots):
        seed=base+i;m,s,sh,c,cs,targets=setup(api,seed,2);p=torch.stack(s[:4]).mean(0)
        for dose in (.10,.20,.40,.80):
            for j,t in enumerate(targets):
                a=run(api,m,t,dose,0);tune.append(dict(seed=seed,target=j,mode='target',dose=dose,alpha=0,**a))
                for alpha in (.25,.5):
                    a=run(api,m,t,dose,alpha,p);tune.append(dict(seed=seed,target=j,mode='source',dose=dose,alpha=alpha,**a))
    candidates=[]
    for dose in (.10,.20,.40,.80):
        a=avg([z for z in tune if z['dose']==dose and z['mode']=='target'],lambda z:z['test']['loss'])
        for alpha in (.25,.5):
            b=avg([z for z in tune if z['dose']==dose and z['alpha']==alpha and z['mode']=='source'],lambda z:z['test']['loss']);candidates.append(dict(dose=dose,alpha=alpha,loss=(a+b)/2))
    choice=min(candidates,key=lambda z:(z['loss'],z['dose'],z['alpha']));dose,alpha=choice['dose'],choice['alpha'];rows=[];costs=[]
    print('field',field,'choice',choice,file=sys.stderr,flush=True)
    for i in range(roots):
        seed=base+10000+i;m,s,sh,c,cs,targets=setup(api,seed,8);costs.append(dict(seed=seed,source_gradient_seconds=c,shuffled_gradient_seconds=cs));rnd=torch.Generator().manual_seed(seed+5000);randoms=[torch.randn(s[0].shape,generator=rnd) for _ in range(8)]
        for j,t in enumerate(targets):
            extras=sorted({0}|{k//n+int(j<k%n) for k in SAMPLES for n in REUSE if j<n})
            jobs=[('target',0,e,None) for e in extras]
            for k in SAMPLES:jobs += [('source',k,0,torch.stack(s[:k]).mean(0)),('shuffled',k,0,torch.stack(sh[:k]).mean(0)),('random',k,0,torch.stack(randoms[:k]).mean(0))]
            random.Random(seed+j).shuffle(jobs)
            for mode,k,e,p in jobs:
                a=run(api,m,t,dose,alpha,p,e);rows.append(dict(seed=seed,target=j,family=t[0],mode=mode,samples=k,extra=e,**a))
        print(f'field {field} root {i+1}/{roots}',file=sys.stderr,flush=True)
    lookup={(z['seed'],z['target'],z['mode'],z['samples'],z['extra']):z for z in rows};costlookup={z['seed']:z for z in costs};summary=[]
    for k in SAMPLES:
        for n in REUSE:
            per=[]
            for seed in sorted(costlookup):
                record={'seed':seed};c=costlookup[seed];sc=sum(c['source_gradient_seconds'][:k]);shc=sum(c['shuffled_gradient_seconds'][:k]);
                for mode in ('target','target_equal_total','source','shuffled','random'):
                    rr=[]
                    for j in range(n):
                        key=(seed,j,'target',0,k//n+int(j<k%n) if mode=='target_equal_total' else 0) if mode.startswith('target') else (seed,j,mode,k,0)
                        rr.append(lookup[key])
                    oh=sc if mode=='source' else shc if mode=='shuffled' else 0.
                    record[mode]=dict(exact=avg(rr,lambda z:z['test']['exact']),acc=avg(rr,lambda z:z['test']['acc']),loss=avg(rr,lambda z:z['test']['loss']),charged_ms=1000*(sum(z['cpu'] for z in rr)+oh)/n,gradient_calls=sum(z['calls'] for z in rr)+(k if mode in ('source','shuffled') else 0),solved=sum(z['test']['solved'] for z in rr),graphs=sum(z['test']['graphs'] for z in rr))
                assert record['source']['gradient_calls']==record['target_equal_total']['gradient_calls']==K*n+k
                per.append(record)
            means={mode:{metric:avg(per,lambda z:z[mode][metric]) for metric in ('exact','acc','loss','charged_ms','gradient_calls')} for mode in ('target','target_equal_total','source','shuffled','random')}
            paired={}
            for mode in ('target','target_equal_total','shuffled','random'):
                ds=[z['source']['exact']-z[mode]['exact'] for z in per];paired[mode]=dict(mean=avg(ds,lambda z:z),wins=sum(d>0 for d in ds),ties=sum(d==0 for d in ds),deltas=ds)
            summary.append(dict(samples=k,reuse=n,means=means,paired=paired,roots=per))
    return dict(schema='TRMP-GYM-09/v1',field=field,scope='exploratory same-field arity transfer; exact total-gradient and update norm comparison, not equal CPU',config=dict(roots=roots,tune_roots=tune_roots,tune_seed_start=base,eval_seed_start=base+10000,source_samples=SAMPLES,reuse=REUSE,target_calls=K,graphs_per_target=48,reserved=[610000,610063]),env=dict(torch=torch.__version__,python=platform.python_version(),threads=1,cpu=time.process_time()-t0,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),choice=choice,candidates=candidates,tune=tune,costs=costs,summary=summary,rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--field',type=int,choices=(2,3),required=True);p.add_argument('--roots',type=int,default=8);p.add_argument('--tune-roots',type=int,default=3);a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1);print(json.dumps(study(a.field,a.roots,a.tune_roots),indent=2))
