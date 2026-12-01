"""TRMP-GYM-11B: uniquely solvable XOR systems with zero peeling frontier."""
import json,random,time,resource,sys
import torch
import xor_prior as api
from prior_geometry import setup,M
from gain_control import rollout,repaired,propagate,score_row

# Every factor has >=2 unknowns, and full-rank coefficient matrix. Reject
# rank-deficient draws using the independent integer GF(2) verifier.
def batch(r,b,n):
    IX=[];SG=[];KN=[];Y=[];attempts=0
    for _ in range(b):
        while True:
            attempts+=1;assert attempts<=100*b
            y=[r.randrange(2) for _ in range(n)];anchors=r.sample(range(n),2);unknown=[i for i in range(n) if i not in anchors]
            ids=[]
            # Mix all-unknown ternary rows with one-anchor/two-unknown rows.
            for j in range(2*n):
                ids.append(r.sample(unknown,3) if r.random()<.5 else r.sample(unknown,2)+[r.choice(anchors)])
            rels=[(q,sum(y[k] for k in q)%2) for q in ids];a=[(j,y[j]) for j in anchors]
            try:sol=api.verify(n,a,rels)
            except AssertionError:continue
            assert sol==y and all(sum(k in anchors for k in q)<=1 for q in ids);break
        kn=[0.]*n
        for j,v in a:kn[j]=1.-2*v
        IX.append(ids);SG.append([1.-2*v for q,v in rels]);KN.append(kn);Y.append([1.-2*v for v in sol])
    return (torch.tensor(IX),torch.tensor(SG),torch.tensor(KN),torch.tensor(Y)),attempts

def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1);t0=time.process_time();rows=[];prows=[];attempts=0;graphs=0
    gain={ 'base':{'fixed':2.4,'adaptive':4.8},'target':{'fixed':2.4,'adaptive':2.4},'source':{'fixed':1.2,'adaptive':1.2}}
    for i in range(8):
        seed=3830000+i;m,p,c,_,_=setup(api,seed)
        for j in range(4):
            r=random.Random(seed+11000+j);tr=[]
            for k in range(4):
                d,a=batch(r,12,18);tr.append(d);attempts+=a;graphs+=12
            te,a=batch(r,48,26);attempts+=a;graphs+=48;tar=('stalled',tr,te)
            pp=propagate(te,26);assert pp['solved']==0 and pp['known']==96 and pp['rounds']==1;prows.append(dict(seed=seed,target=j,**pp))
            for state in ('base','target','source'):
                w,calls,cpu=repaired(m,p,tar,state)
                for mode in ('clean','fixed','adaptive','direct') if state=='base' else ('clean','fixed','adaptive'):
                    g=19.2 if mode=='direct' else gain[state].get(mode,0.);row=score_row(m,te,w,mode,g,seed+12000+j,trace=True)
                    if mode=='direct':
                        z,_,_=rollout(m,te,w,mode,g,seed+12000+j);assert torch.count_nonzero(z)==0
                    rows.append(dict(seed=seed,target=j,state=state,mode=mode,gain=g,target_calls=calls,repair_cpu=cpu,source_cpu=c['source']/4 if state=='source' else 0.,**row))
        print('stalled root',i+1,file=sys.stderr,flush=True)
    means={};pairs={}
    for state,mode in sorted({(r['state'],r['mode']) for r in rows}):
        a=[r for r in rows if r['state']==state and r['mode']==mode];means[f'{state}:{mode}']=dict(exact=sum(r['solved'] for r in a)/sum(r['graphs'] for r in a),acc=sum(r['correct'] for r in a)/sum(r['unknown'] for r in a),root_counts=[sum(r['solved'] for r in a if r['seed']==3830000+i) for i in range(8)],mean_ms=1000*sum(r['cpu'] for r in a)/len(a))
    return dict(schema='TRMP-GYM-11B/v1',scope='exploratory stalled-peeling uniquely solvable XOR; gains frozen from 11A; no native TRMP/BPD',config=dict(seeds=[3830000,3830007],targets=4,graphs_per_target=48,relations='2n ternary rows with <=1 anchor',reserved=[610000,610063]),cpu=time.process_time()-t0,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,generated_systems=graphs,generator_attempts=attempts,means=means,propagation=prows,rows=rows)
if __name__=='__main__':print(json.dumps(main(),indent=2))
