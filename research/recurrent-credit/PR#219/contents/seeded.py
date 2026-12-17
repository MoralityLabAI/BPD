"""TRMP-GYM-11C: initialized direct recurrence and parity-consistency controls."""
import json,random,time,resource,sys
import torch
import xor_prior as api
from prior_geometry import setup
from gain_control import score_row,exact
from stalled import batch

# Search only on independent development roots; inference does not read labels.
# Use a single initialized trajectory, or 4 restarts chosen by constraint satisfaction.
GAINS=(2.4,4.8,9.6,19.2)
AMPS=(.05,.2,1.)
MODES=('constant','random','random4','anchor')
@torch.no_grad()
def direct(data,gain,amp,mode,seed):
    ix,sg,kn,_=data;b,n=kn.shape;flat=ix.flatten(1);valid=flat!=n
    deg=torch.zeros(b,n+1).scatter_add_(1,flat,valid.float())[:,:n].clamp_min(1)
    r=torch.Generator().manual_seed(seed);best=None;best_count=None;t0=time.process_time();calls=0
    for j in range(4 if mode=='random4' else 1):
        if mode=='constant':z=torch.full_like(kn,amp)
        elif mode=='anchor':z=amp*kn.sum(1,keepdim=True).sign().expand_as(kn);z=torch.where(z!=0,z,torch.full_like(z,amp))
        else:z=amp*(2*torch.randint(2,kn.shape,generator=r).float()-1)
        for t in range(10):
            p=torch.cat((torch.where(kn!=0,kn,z.tanh()),torch.ones(b,1)),1);v=p.gather(1,flat).reshape_as(ix);a,c,d=v.unbind(-1)
            vals=(sg[...,None]*torch.stack((c*d,a*d,a*c),-1)).flatten(1)*valid
            sums=torch.zeros(b,n+1).scatter_add_(1,flat,vals)[:,:n];z=gain*sums/deg;calls+=1
        pred=torch.cat((torch.where(kn!=0,kn,torch.where(z>=0,1.,-1.)),torch.ones(b,1)),1)
        count=(pred.gather(1,flat).reshape_as(ix).prod(-1)==sg).sum(1)
        if best is None:best=z;best_count=count
        else:take=count>best_count;best=torch.where(take[:,None],z,best);best_count=torch.maximum(best_count,count)
    elapsed=time.process_time()-t0;return dict(**exact(data,best),cpu=elapsed,passes=calls)

def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1);t0=time.process_time();tune=[];rows=[]
    for i in range(3):
        seed=3840000+i
        for j in range(4):
            data,_=batch(random.Random(seed+1000+j),48,26)
            for mode in MODES:
                for g in GAINS:
                    for a in AMPS:tune.append(dict(seed=seed,target=j,mode=mode,gain=g,amp=a,**direct(data,g,a,mode,seed+j)))
    chosen={}
    for mode in MODES:
        tab=[]
        for g in GAINS:
            for a in AMPS:
                r=[q for q in tune if q['mode']==mode and q['gain']==g and q['amp']==a];tab.append((-sum(q['solved'] for q in r),sum(q['loss'] for q in r),g,a))
        _,_,g,a=min(tab);chosen[mode]=(g,a)
    print('chosen',chosen,file=sys.stderr,flush=True)
    for i in range(8):
        seed=3850000+i;m,p,c,_,_=setup(api,seed)
        for j in range(4):
            data,_=batch(random.Random(seed+1000+j),48,26)
            for mode in MODES:
                g,a=chosen[mode];rows.append(dict(seed=seed,target=j,mode=mode,gain=g,amp=a,**direct(data,g,a,mode,seed+j)))
            for mode,g in [('clean',0.),('fixed',2.4),('adaptive',4.8)]:
                a=score_row(m,data,m.msg.weight.detach(),mode,g,seed+j);rows.append(dict(seed=seed,target=j,mode='neural_'+mode,gain=g,amp=None,passes=10,**a))
        print('fresh root',i+1,file=sys.stderr,flush=True)
    means={}
    for mode in MODES+('neural_clean','neural_fixed','neural_adaptive'):
        a=[q for q in rows if q['mode']==mode];means[mode]=dict(exact=sum(q['solved'] for q in a)/sum(q['graphs'] for q in a),acc=sum(q['correct'] for q in a)/sum(q['unknown'] for q in a),root_counts=[sum(q['solved'] for q in a if q['seed']==3850000+i) for i in range(8)],cpu_ms=1000*sum(q['cpu'] for q in a)/len(a),passes=a[0]['passes'])
    return dict(schema='TRMP-GYM-11C/v1',scope='exploratory direct initialization control, no neural weight training on target',config=dict(tune_seeds=[3840000,3840002],eval_seeds=[3850000,3850007],targets=4,graphs_per_target=48,gains=GAINS,amps=AMPS,reserved=[610000,610063]),cpu=time.process_time()-t0,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,chosen=chosen,means=means,tuning=tune,rows=rows)
if __name__=='__main__':print(json.dumps(main(),indent=2))
