"""TRMP-GYM-03C: sorted-prefix backward and dense-mask crossover."""
import json, random, time, resource, platform
import torch
from torch import nn
import torch_pilot as base
import fused_pilot as f
from torch_pilot import Model,T,W,B,score

@torch.no_grad()
def prefix(m,A,x,y,c,ks):
    z,h,a,r,logit=c; b=len(x); order=sorted(range(b),key=lambda i:-ks[i]); ordered=[ks[i] for i in order]
    if order!=list(range(b)):
        idx=torch.tensor(order);A,x,y,z,logit=(v[idx] for v in (A,x,y,z,logit));h=[v[idx] for v in h];a=[v[idx] for v in a];r=[v[idx] for v in r]
    w=[v.weight for v in m.maps];dl=-y*torch.sigmoid(-y*logit)/b;ga=dl[:,None]*m.out.weight;gh=torch.zeros_like(h[-1]);gz=torch.zeros_like(z);g=[torch.zeros_like(v) for v in w];n=b;work=0
    for t in range(T,T-max(ks),-1):
        while n and ordered[n-1]<T-t+1:n-=1
        if not n:break
        work+=n;ha=h[t][:n];hp=h[t-1][:n];ap=a[t-1][:n];av=a[t][:n];rp=r[t-1][:n]
        d=ga[:n]*(1-av.square());g[2]+=d.T@ap;g[3]+=d.T@ha[:,1,:];dh=gh[:n];dh[:,1,:]+=d@w[3]
        gz[:n]+=dh[:,0,:];q=dh*(1-ha.square());q[:,0,:]=0
        g[0]+=q.reshape(-1,W).T@hp.reshape(-1,W);g[1]+=q.reshape(-1,W).T@rp.reshape(-1,W)
        ga=d@w[2];gh=q@w[0]+A[:n].transpose(1,2)@(q@w[1])
    nfull=sum(k==T for k in ks);gz[:nfull]+=gh[:nfull,0,:]
    m.enc.weight.grad=(gz*(1-z.square())).T@x;m.out.weight.grad=(dl[:,None]*a[-1]).sum(0,keepdim=True);m.out.bias.grad=dl.sum().reshape(1)
    for v,gg in zip(m.maps,g):v.weight.grad=gg
    assert work==sum(ks);return work

def parity():
    count=cases=0;err=0.
    for dt in (torch.float32,torch.float64):
        for seed in range(1450000,1450003):
            torch.manual_seed(seed);m=Model().to(dt);A,x,y,_=base.dataset(seed)[0][0];A,x,y=[v.to(dt) for v in (A,x,y)];r=random.Random(seed)
            for ks in ([0]*B,[T]*B,[4]*B,f.rand(B,r),[r.randrange(T+1) for _ in range(B)],[0,10]*8,f.trace(m,f.cache(m,A,x))):
                m.zero_grad(set_to_none=True);f.grouped(m,A,x,y,ks);gold=[p.grad.clone() if p.grad is not None else torch.zeros_like(p) for p in m.parameters()];m.zero_grad(set_to_none=True);prefix(m,A,x,y,f.cache(m,A,x),ks)
                for p,g in zip(m.parameters(),gold):
                    count+=p.numel();err=max(err,float((p.grad-g).abs().max()));assert torch.allclose(p.grad,g,rtol=2e-4 if dt==torch.float32 else 1e-10,atol=2e-7 if dt==torch.float32 else 1e-12)
                cases+=1
    return dict(elements=count,cases=cases,max_abs_grad=err)

def step(m,opt,ds,mode,r,dose=None):
    if not mode.startswith('prefix') and mode!='mask_trace' and mode!='mask_fixed' and mode!='mask_sham':return f.step(m,opt,ds,mode,r,dose)
    A,x,y,_=ds;opt.zero_grad(set_to_none=True);c=f.cache(m,A,x)
    if mode.endswith('random'):ks=f.rand(len(x),r)
    elif mode.endswith('fixed'):ks=[4]*len(x)
    elif mode.endswith('trace'):ks=f.trace(m,c)
    elif mode.endswith('sham'):ks=f.rand(len(x),r,dose)
    else:raise ValueError(mode)
    work=prefix(m,A,x,y,c,ks) if mode.startswith('prefix') else f.backward(m,A,x,y,c,ks,False)
    nn.utils.clip_grad_norm_(m.parameters(),3.);opt.step();return sum(ks),work,ks.count(6)

def run(seed,ds,mode,lr,steps=None,budget=None,doses=None,eval_ood=True):
    torch.manual_seed(seed);m=Model();opt=torch.optim.SGD(m.parameters(),lr=lr);r=random.Random(seed+131);i=logical=physical=0;schedule=[];cpu0=time.process_time();wall0=time.perf_counter()
    while i<len(ds[0]):
        if steps is not None and i>=steps:break
        if budget is not None and i and time.process_time()-cpu0>=budget:break
        a,b,n=step(m,opt,ds[0][i],mode,r,None if doses is None else doses[i]);logical+=a;physical+=b;schedule.append(n);i+=1
    return dict(seed=seed,mode=mode,lr=lr,updates=i,cpu_seconds=time.process_time()-cpu0,wall_seconds=time.perf_counter()-wall0,logical_rounds=logical,physical_rounds=physical,swaps=sum(schedule),schedule=schedule,exhausted=i==len(ds[0]),iid=score(m,ds[1]),ood=score(m,ds[2]) if eval_ood else None)

def main():
    checks=parity();base.STEPS=192;ds=base.dataset(1460000);modes=['group_random','mask_random','compact_random','prefix_random'];timing=[]
    for b in (16,64,128):
        mult=b//B;bs=[]
        for i in range(0,128,mult):
            batch=ds[0][i:i+mult];bs.append(tuple(torch.cat([q[j] for q in batch]) for j in range(3))+(None,))
        big=(bs,ds[1],ds[2]);steps=min(16,len(bs))
        for m in modes:run(1460000,big,m,.11,steps=2,eval_ood=False)
        for rep in range(4):
            order=modes[rep:]+modes[:rep]
            if rep%2:order=order[::-1]
            for m in order:timing.append(dict(batch=b,rep=rep,**run(1460000,big,m,.11,steps=steps,eval_ood=False)))
    summaries={str(b):{m:f.agg([r for r in timing if r['batch']==b and r['mode']==m]) for m in modes} for b in (16,64,128)}
    # Select cheapest backend from development timing only at actual batch size.
    backend=min(modes,key=lambda m:summaries['16'][m]['cpu_ms_per_update']);kind=backend.split('_')[0]
    # Fixed strong baseline, all efficient random backends, full and trace with fastest manual backend if group wins use mask.
    trace_kind=kind if kind in ('prefix','mask','compact') else 'mask';family=['group_fixed','group_full','mask_random','prefix_random',trace_kind+'_trace'];lrs=[.055,.11,.22];budget=.12;tune=[];chosen={}
    for i in range(3):
        seed=1470000+i;d=base.dataset(seed);jobs=[(m,lr) for m in family for lr in lrs];random.Random(seed).shuffle(jobs)
        for m,lr in jobs:tune.append(run(seed,d,m,lr,budget=budget,eval_ood=False))
    for m in family:chosen[m]=min(lrs,key=lambda lr:sum(q['iid']['loss'] for q in tune if q['mode']==m and q['lr']==lr))
    results=[];doses=[]
    for i in range(8):
        seed=1480000+i;d=base.dataset(seed);order=family[:];random.Random(seed).shuffle(order)
        for m in order:results.append(run(seed,d,m,chosen[m],budget=budget))
        tm=trace_kind+'_trace';sm=trace_kind+'_sham';lr=chosen[tm];t=run(seed,d,tm,lr,steps=48);s=run(seed,d,sm,lr,steps=48,doses=t['schedule']);a=run(seed,d,'group_fixed',lr,steps=48);assert t['schedule']==s['schedule'];doses.extend([t,s,a])
    means={m:f.agg([r for r in results if r['mode']==m]) for m in family};dose_means={m:f.agg([r for r in doses if r['mode']==m]) for m in (trace_kind+'_trace',trace_kind+'_sham','group_fixed')}
    def pair(rows,m,ref):
        d=[r['ood']['acc']-next(q['ood']['acc'] for q in rows if q['seed']==r['seed'] and q['mode']==ref) for r in rows if r['mode']==m];return dict(deltas=d,mean=sum(d)/len(d),wins=sum(v>0 for v in d),ties=sum(v==0 for v in d))
    return dict(schema='TRMP-GYM-03C/v1',scope='exploratory sorted-prefix BPTT and kernel crossover on same independent CPU graph fixture',env=dict(torch=torch.__version__,python=platform.python_version(),threads=torch.get_num_threads(),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),checks=checks,config=dict(batches=[16,64,128],timing_seed=1460000,tune_seeds=[1470000,1470002],eval_seeds=[1480000,1480007],reserved=[610000,610063],budget=budget,stream_batches=base.STEPS,lrs=lrs,eval_per_root=256),timing=timing,timing_means=summaries,fastest_dev_backend=backend,tune=tune,chosen_lr=chosen,results=results,means=means,paired={m:pair(results,m,'group_fixed') for m in family if m!='group_fixed'},dose_results=doses,dose_means=dose_means,dose_pairs={m:pair(doses,trace_kind+'_trace',m) for m in (trace_kind+'_sham','group_fixed')})
if __name__=='__main__':print(json.dumps(main(),indent=2))
