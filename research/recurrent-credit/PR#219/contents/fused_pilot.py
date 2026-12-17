"""TRMP-GYM-03B: exact compact batched suffix BPTT, CPU fixture."""
import argparse,json,random,resource,time,platform
import torch
from torch import nn
import torch_pilot as base
from torch_pilot import Model,T,N,D,B,W,score

@torch.no_grad()
def cache(m,A,x):
    z=m.enc(x).tanh(); h=[torch.cat((z[:,None,:],z.new_zeros(len(x),N-1,W)),1)]; a=[z.new_zeros(len(x),W)]; r=[]
    for _ in range(T):
        r.append(A@h[-1]); q=(m.maps[0](h[-1])+m.maps[1](r[-1])).tanh()
        h.append(torch.cat((z[:,None,:],q[:,1:,:]),1)); a.append((m.maps[2](a[-1])+m.maps[3](h[-1][:,1,:])).tanh())
    return z,h,a,r,m.out(a[-1]).squeeze(-1)

@torch.no_grad()
def backward(m,A,x,y,c,ks,compact=True):
    z,h,a,r,logit=c; b=len(x); k=torch.as_tensor(ks); w=[v.weight for v in m.maps]
    dl=-y*torch.sigmoid(-y*logit)/b; ga=dl[:,None]*m.out.weight; gh=torch.zeros_like(h[-1]); gz=torch.zeros_like(z)
    g=[torch.zeros_like(v) for v in w]; work=0
    for t in range(T,T-max(ks),-1):
        active=k>=T-t+1
        if compact:
            idx=active.nonzero().flatten(); ha=h[t][idx]; hp=h[t-1][idx]; ap=a[t-1][idx]; av=a[t][idx]; rp=r[t-1][idx]; aa=A[idx]; da=ga[idx]; dh=gh[idx]; work+=len(idx)
        else:
            idx=slice(None); ha=h[t]; hp=h[t-1]; ap=a[t-1]; av=a[t]; rp=r[t-1]; aa=A; da=ga*active[:,None]; dh=gh*active[:,None,None]; work+=b
        d=da*(1-av.square()); g[2]+=d.T@ap; g[3]+=d.T@ha[:,1,:]; dh[:,1,:]+=d@w[3]
        gz[idx]+=dh[:,0,:]; q=dh*(1-ha.square()); q[:,0,:]=0
        g[0]+=q.reshape(-1,W).T@hp.reshape(-1,W); g[1]+=q.reshape(-1,W).T@rp.reshape(-1,W)
        ga.zero_(); gh.zero_(); ga[idx]=d@w[2]; gh[idx]=q@w[0]+aa.transpose(1,2)@(q@w[1])
    gz+=gh[:,0,:]*(k==T)[:,None]
    m.enc.weight.grad=(gz*(1-z.square())).T@x; m.out.weight.grad=(dl[:,None]*a[-1]).sum(0,keepdim=True); m.out.bias.grad=dl.sum().reshape(1)
    for v,gg in zip(m.maps,g):v.weight.grad=gg
    assert work==(sum(ks) if compact else b*max(ks));return work

@torch.no_grad()
def trace(m,c):
    v=m.out(torch.stack(c[2][1:],dim=1)).squeeze(-1); v2,v4,v6,end=(v[:,j-1] for j in (2,4,6,10))
    rec=((v4*end<0)&(v6*end>0)).nonzero().flatten().tolist(); don=((v2*end>0)&(v4*end>0)&(v2.abs()>=.8*v4.abs())).nonzero().flatten().tolist()
    rec.sort(key=lambda i:-float(abs(v6[i]-v4[i])));don.sort(key=lambda i:-float(abs(v2[i])));h=[4]*len(v)
    for i,j in zip(rec[:4],don[:4]):h[i]=6;h[j]=2
    return h

def rand(b,r,n=None):
    ids=list(range(b));r.shuffle(ids);n=b//2 if n is None else n;h=[4]*b
    for i in ids[:n]:h[i]=2
    for i in ids[n:2*n]:h[i]=6
    return h

def grouped(m,A,x,y,ks):
    for k in sorted(set(ks)):
        ids=[i for i,h in enumerate(ks) if h==k];z=m(A[ids],x[ids],k);(nn.functional.softplus(-y[ids]*z).sum()/len(x)).backward()

def parity():
    counts=cases=0;maxabs=maxlog=0.
    for dtype in [torch.float64,torch.float32]:
        for seed in range(1400000,1400003):
            torch.manual_seed(seed);m=Model().to(dtype);A,x,y,_=base.dataset(seed)[0][0];A,x,y=(q.to(dtype) for q in (A,x,y));r=random.Random(seed)
            for ks in [[0]*B,[T]*B,[4]*B,rand(B,r),[r.randrange(T+1) for _ in range(B)],[0,10]*8,trace(m,cache(m,A,x))]:
                m.zero_grad(set_to_none=True);grouped(m,A,x,y,ks);gold=[p.grad.clone() if p.grad is not None else torch.zeros_like(p) for p in m.parameters()];c=cache(m,A,x)
                maxlog=max(maxlog,float((m(A,x,T).detach()-c[-1]).abs().max()))
                for compact in [False,True]:
                    m.zero_grad(set_to_none=True);backward(m,A,x,y,c,ks,compact)
                    for p,g in zip(m.parameters(),gold):
                        e=float((p.grad-g).abs().max());maxabs=max(maxabs,e);counts+=p.numel();assert torch.allclose(p.grad,g,rtol=2e-4 if dtype==torch.float32 else 1e-10,atol=2e-7 if dtype==torch.float32 else 1e-12),(dtype,ks,e)
                    cases+=1
    return dict(elements=counts,cases=cases,max_abs_grad=maxabs,max_abs_logit=maxlog)

MODES=['group_fixed','group_full','group_random','mask_random','compact_fixed','compact_full','compact_random','compact_trace','compact_sham']
def step(m,opt,data,mode,r,dose=None):
    A,x,y,_=data;opt.zero_grad(set_to_none=True);c=None;b=len(x)
    if mode.endswith('fixed'):ks=[4]*b
    elif mode.endswith('full'):ks=[T]*b
    elif mode.endswith('random'):ks=rand(b,r)
    elif mode.endswith('trace'):c=cache(m,A,x);ks=trace(m,c)
    elif mode.endswith('sham'):ks=rand(b,r,dose)
    else:raise ValueError(mode)
    if mode.startswith('group'):grouped(m,A,x,y,ks);work=sum(ks)
    else:
        if c is None:c=cache(m,A,x)
        work=backward(m,A,x,y,c,ks,not mode.startswith('mask'))
    nn.utils.clip_grad_norm_(m.parameters(),3.);opt.step();return sum(ks),work,ks.count(6)

def run(seed,ds,mode,lr,steps=None,budget=None,doses=None,eval_ood=True):
    torch.manual_seed(seed);m=Model();opt=torch.optim.SGD(m.parameters(),lr=lr);r=random.Random(seed+131);i=logical=physical=0;schedule=[];cpu0=time.process_time();wall0=time.perf_counter()
    while i<len(ds[0]):
        if steps is not None and i>=steps:break
        if budget is not None and i>0 and time.process_time()-cpu0>=budget:break
        a,b,n=step(m,opt,ds[0][i],mode,r,None if doses is None else doses[i%len(doses)]);logical+=a;physical+=b;schedule.append(n);i+=1
    return dict(seed=seed,mode=mode,lr=lr,updates=i,cpu_seconds=time.process_time()-cpu0,wall_seconds=time.perf_counter()-wall0,logical_rounds=logical,physical_rounds=physical,swaps=sum(schedule),schedule=schedule,exhausted=i==len(ds[0]),iid=score(m,ds[1]),ood=score(m,ds[2]) if eval_ood else None)

def agg(rows):
    a=lambda k:sum(r[k] for r in rows)/len(rows)
    return dict(n=len(rows),updates=a('updates'),cpu_seconds=a('cpu_seconds'),wall_seconds=a('wall_seconds'),cpu_ms_per_update=1000*sum(r['cpu_seconds'] for r in rows)/sum(r['updates'] for r in rows),logical_rounds=a('logical_rounds'),physical_rounds=a('physical_rounds'),swaps=a('swaps'),iid_loss=sum(r['iid']['loss'] for r in rows)/len(rows),ood_accuracy=sum(r['ood']['acc'] for r in rows)/len(rows) if rows[0]['ood'] is not None else None,ood_loss=sum(r['ood']['loss'] for r in rows)/len(rows) if rows[0]['ood'] is not None else None,exhausted=sum(r['exhausted'] for r in rows))

def main(budget=.12):
    checks=parity();base.STEPS=160;warm=base.dataset(1410000)
    for m in MODES:run(1410000,warm,m,.11,steps=3,doses=[2] if m.endswith('sham') else None,eval_ood=False)
    timing=[]
    for j in range(5):
        order=MODES[j:]+MODES[:j]
        if j%2:order=order[::-1]
        for m in order:timing.append(dict(repeat=j,**run(1410000,warm,m,.11,steps=24,doses=[2] if m.endswith('sham') else None,eval_ood=False)))
    tm={m:agg([r for r in timing if r['mode']==m]) for m in MODES}
    family=['group_fixed','group_full','group_random','compact_fixed','compact_full','compact_random','compact_trace'];lrs=[.055,.11,.22];tuning=[];chosen={}
    for i in range(3):
        seed=1420000+i;ds=base.dataset(seed);jobs=[(m,lr) for m in family for lr in lrs];random.Random(seed).shuffle(jobs)
        for m,lr in jobs:tuning.append(run(seed,ds,m,lr,budget=budget,eval_ood=False))
    for m in family:chosen[m]=min(lrs,key=lambda lr:sum(r['iid']['loss'] for r in tuning if r['mode']==m and r['lr']==lr))
    results=[];dose_results=[]
    for i in range(8):
        seed=1430000+i;ds=base.dataset(seed);order=family[:];random.Random(seed).shuffle(order)
        for m in order:results.append(run(seed,ds,m,chosen[m],budget=budget))
        tr=run(seed,ds,'compact_trace',chosen['compact_trace'],steps=48);sh=run(seed,ds,'compact_sham',chosen['compact_trace'],steps=48,doses=tr['schedule']);fx=run(seed,ds,'compact_fixed',chosen['compact_trace'],steps=48);assert tr['schedule']==sh['schedule'];dose_results.extend([tr,sh,fx])
    means={m:agg([r for r in results if r['mode']==m]) for m in family};dm={m:agg([r for r in dose_results if r['mode']==m]) for m in ['compact_trace','compact_sham','compact_fixed']}
    def pair(rows,a,b):
        d=[r['ood']['acc']-next(q['ood']['acc'] for q in rows if q['seed']==r['seed'] and q['mode']==b) for r in rows if r['mode']==a];return dict(deltas=d,mean=sum(d)/len(d),wins=sum(x>0 for x in d),ties=sum(x==0 for x in d))
    return dict(schema='TRMP-GYM-03B/v1',scope='independent dense CPU graph fixture, batched manual BPTT, not a compiled kernel or upstream TRMP/BPD',env=dict(torch=torch.__version__,python=platform.python_version(),threads=torch.get_num_threads(),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),config=dict(B=B,W=W,T=T,N=N,params=sum(p.numel() for p in Model().parameters()),budget=budget,stream_batches=base.STEPS,timing_steps=24,timing_repeats=5,tune_roots=[1420000,1420002],eval_roots=[1430000,1430007],reserved=[610000,610063],lrs=lrs,eval_examples=256),checks=checks,timing=timing,timing_means=tm,tuning=tuning,chosen_lr=chosen,matched_time=results,matched_time_means=means,matched_time_pairs={m:pair(results,m,'compact_fixed') for m in family if m!='compact_fixed'},dose_matched=dose_results,dose_matched_means=dm,dose_pairs={m:pair(dose_results,'compact_trace',m) for m in ['compact_fixed','compact_sham']})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--budget',type=float,default=.12);a=p.parse_args();print(json.dumps(main(a.budget),indent=2))
