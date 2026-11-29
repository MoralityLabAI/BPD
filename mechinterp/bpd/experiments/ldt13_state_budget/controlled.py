"""LDT13B: controlled complementary gate panel; follows exposed pilot A."""
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
from experiment import H,HEAD,fit,evaluate,agg,check_oracle
ROOTS={'train':list(range(7101,7197)), 'dev':list(range(8101,8125)), 'pilot':list(range(9101,9165))}

def world(root,split):
    r=np.random.default_rng(root+14112026); pilot=split=='pilot'
    g=1+root%2; tail=int(r.integers(8,11) if pilot else r.integers(5,8));k=g+tail;n=1<<k;c=int(r.integers(1,4))
    polarity=(root//2)%2;easy=1 if (root//4)%2 else -1;ratio=[2.5,3.5,4.,4.5,6.][(root//8)%5];a=max(1,round(ratio*tail*c));b=a;s=a
    gate=np.array([int(z).bit_count()%2==polarity for z in range(1<<g)]);ids=np.arange(n);low=ids&((1<<tail)-1);hard=np.array([int(z).bit_count()%2==1 for z in low]);good=np.where(gate[ids>>tail],hard,easy>0);gain=np.where(good,a,-a).astype(float)
    prob=[good.reshape(1<<t,-1).mean(1) for t in range(k+1)];mean=[gain.reshape(1<<t,-1).mean(1) for t in range(k+1)];stop=[np.maximum(0,m) for m in mean];V=[None]*(k+1);Q=[None]*(k+1)
    for t in range(k,-1,-1):
        q=np.stack([(V[t+d].reshape(1<<t,-1).mean(1)-d*c-stop[t]) if (d:=min(h,k-t)) else np.full(1<<t,-s) for h in H],1);Q[t]=q;V[t]=stop[t]+np.maximum(0,q.max(1))-HEAD
    fixed=np.array([z.mean()-t*c-HEAD for t,z in enumerate(stop)]);gp=[gate.reshape(1<<t,-1).mean(1) for t in range(g+1)];desc=np.array([g/4,tail/8,c/s,1,1,easy,.5,polarity,1,0,0],np.float32)
    # Hard parity means no strict prefix of tail improves decision payoff; gate alone also does not improve prior best payoff.
    base=(a/2 if easy>0 else 0);fixed_closed=base-HEAD+max(0,a/4-c*(g+tail));adaptive_plan=base+a/4-c*(g+tail/2)-2.5*HEAD
    assert abs(fixed.max()-fixed_closed)<1e-8
    assert V[0][0]>=max(base-HEAD,adaptive_plan)-1e-8
    return dict(root=root,split=split,g=g,tail=tail,k=k,n=n,c=c,a=a,b=b,s=s,family=0,gain=gain,prob=prob,mean=mean,stop=stop,V=V,Q=Q,fixed=fixed,gp=gp,desc=desc,closed_fixed=fixed_closed,gate_plan=adaptive_plan)

def run(epochs,seeds):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);worlds={s:[world(r,s) for r in roots] for s,roots in ROOTS.items()};runs=[]
    for seed in seeds:
        t=time.perf_counter();models,loss=fit(worlds['train'],seed,epochs);print('trained',seed,loss,'sec',round(time.perf_counter()-t,2),flush=True)
        dev=[evaluate(models,w,seed) for w in worlds['dev']];pilot=[evaluate(models,w,seed) for w in worlds['pilot']];runs.append(dict(seed=seed,loss=loss,dev=dev,pilot=pilot));print('scored',seed,flush=True)
    return dict(evidence='controlled synthetic neural budget allocation; exposed redesign after panel A',epochs=epochs,seeds=seeds,roots=ROOTS,head_cost=HEAD,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),base_source_sha256=hashlib.sha256(Path(__file__).with_name('experiment.py').read_bytes()).hexdigest(),independent_checks=check_oracle(),closed_form_world_checks=sum(map(len,worlds.values())),parameters={n:sum(p.numel() for p in m.parameters()) for n,m in models.items()},dev=agg([r for run in runs for r in run['dev']]),pilot=agg([r for run in runs for r in run['pilot']]),runs=runs,limitations='known gate parity contract; primary oracle readout; root-only optimum exact; offline shams; no actual latency or neural causal intervention; exposed design, not confirmation')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--epochs',type=int,default=18);p.add_argument('--seeds',type=int,nargs='+',default=[51,52]);p.add_argument('--out',required=True,type=Path);a=p.parse_args();r=run(a.epochs,a.seeds);a.out.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({'pilot':r['pilot'],'parameters':r['parameters']},indent=2))
