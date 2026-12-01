"""TRMP-GYM-05A: counterfactual repair-trained rank-one dictionaries, CPU pilot."""
import json, time, resource, platform, math, argparse
import torch
from torch import nn
from torch.nn import functional as F
from component_gauge import Model,batch,rng,loss,atoms,W,C,Q,B,T,R,S
FIT=32; STEPS=16; ROOTS=8; DOSE=.055
MODES=['noop','initial','behavior','repair','joint','joint_random','random','grad_rank1','grad_rank1_full','full']

def normalize(a): return a/a.flatten(1).norm(dim=1).clamp_min(1e-10)[:,None,None]
def factors(w,g):
    u,s,vh=torch.linalg.svd(w,full_matrices=False)
    return torch.cat([vh.T*s.sqrt(),.1*torch.randn(W,C-W,generator=g)],1),torch.cat([s.sqrt()[:,None]*u.T,.02*torch.randn(C-W,W,generator=g)],0)
def grad(m,b,w,k=4):
    w=w.detach().requires_grad_(True); l=loss(m,b,R,k,w); return torch.autograd.grad(l,w)[0].detach()
def rank1(g):
    u,s,vh=torch.linalg.svd(g,full_matrices=False);return torch.outer(u[:,0],vh[0])
def vector_loss(m,b,ws,t):
    p,x,y=b; n=len(ws); h=m.enc(x).tanh()[None].expand(n,-1,-1,-1)
    ix=p[None,:,:,None].expand(n,-1,-1,W)
    for _ in range(t):
        a=h.gather(2,ix); h=(m.selfmap(h)+torch.einsum('cbni,coi->cbno',a,ws)).tanh()
    z=m.head(h); return -z.log_softmax(-1).gather(-1,y[None,:,-1,:,None].expand(n,-1,-1,-1)).mean((1,2,3))
def score(m,b,w,t):
    with torch.no_grad():
        p,x,y=b; z=m(p,x,t,weight=w)[:,-1]; hit=z.argmax(-1)==y[:,-1]
        return dict(acc=float(hit.float().mean()),exact=float(hit.all(1).float().mean()),correct=int(hit.sum()),graphs=int(hit.all(1).sum()),nodes=hit.numel(),loss=float(F.cross_entropy(z.flatten(0,1),y[:,-1].flatten())))
def fit_bank(m,initial,episodes,kind,seed):
    v,u=[nn.Parameter(q.clone()) for q in initial]; opt=torch.optim.Adam([v,u],lr=.008); g=rng(seed); w0=m.msg.weight.detach(); t0=time.process_time(); hist=[]; calls=0
    for i,(w,b,query,supervised) in enumerate(episodes):
        opt.zero_grad(); rec=(v@u).T; faithful=(rec-w0).square().mean(); beh=faithful*0; outcome=faithful*0
        if kind in ('behavior','joint'):
            p,x,_=supervised
            with torch.no_grad(): target=m(p,x,T)
            mask=(torch.rand(C,generator=g)<.75).float(); pred=m(p,x,T,weight=((v*mask)@u/.75).T)
            beh=F.kl_div(pred.log_softmax(-1),target.softmax(-1),reduction='sum')/(target.numel()/Q)
        if kind in ('repair','joint'):
            gg=grad(m,b,w); a=atoms(v,u); proj=torch.einsum('coi,oi->c',a,gg)/(gg.norm()+1e-12); direction=proj.detach().sign(); ws=w[None]-DOSE*direction[:,None,None]*a
            vals=vector_loss(m,query,ws,R); calls+=C
            # Learn directions and selection under a differentiable approximation of the deployed top-projection rule.
            prob=(proj.abs()/0.12).softmax(0); outcome=(prob*vals).sum()
        objective=20*faithful + beh + (8*outcome if kind in ('repair','joint') else 0) + .002*(v.norm(dim=0)-u.norm(dim=1)).square().mean()
        objective.backward();opt.step()
        if i in (0,FIT-1):hist.append(dict(behavior=float(beh.detach()),faith=float(faithful.detach()),repair_loss=float(outcome.detach())))
    with torch.no_grad():
        a=atoms(v,u).detach(); rec=(v@u).T; residual=float((rec-w0).norm()/w0.norm())
        assert torch.allclose(rec+(w0-rec),w0,atol=1e-7,rtol=1e-6)
    return a,dict(cpu=time.process_time()-t0,history=hist,residual=residual,candidate_query_forwards=calls)
def repair(m,bank,train,tests,mode,seed):
    w=m.msg.weight.detach().clone(); g0=rng(seed); t0=time.process_time(); ratios=[]; choices=[]; doses=[]
    for b in train:
        if mode=='noop':continue
        g=grad(m,b,w,R if mode=='grad_rank1_full' else 4)
        if mode=='full': d=g/g.norm(); ix=-1
        elif mode in ('grad_rank1','grad_rank1_full'):d=rank1(g);ix=-1
        else:
            q=torch.einsum('coi,oi->c',bank,g); ix=int(torch.randint(len(bank),(1,),generator=g0)) if mode=='joint_random' else int(q.abs().argmax()); d=bank[ix]*q[ix].sign()
        delta=DOSE*d; assert abs(float(delta.norm())-DOSE)<1e-6
        if mode!='full':assert int(torch.linalg.matrix_rank(delta,atol=1e-6,rtol=0))==1
        ratios.append(float((g*d).sum()/(torch.linalg.matrix_norm(g,ord=2)+1e-12))); choices.append(ix); doses.append(float(delta.norm())); w=w-delta
    elapsed=time.process_time()-t0
    return dict(mode=mode,cpu=elapsed,dose_total=sum(doses),net_edit=float((w-m.msg.weight).norm()),mean_local_rank1_efficiency=sum(ratios)/max(1,len(ratios)),choices=choices,ood8=score(m,tests[0],w,8),ood10=score(m,tests[1],w,10))
def root(i):
    seed=2100000+i;torch.manual_seed(seed);m=Model(); opt=torch.optim.Adam(m.parameters(),lr=.008); g=[rng(seed+1000*j) for j in range(1,9)]
    for _ in range(8):
        b=batch(g[0],B,12,T);l=loss(m,b,T,deep=True);opt.zero_grad();l.backward();opt.step()
    m.requires_grad_(False);w=m.msg.weight.detach().clone(); init=factors(w,g[1]); bank={'initial':atoms(*init).detach(),'random':atoms(torch.randn(W,C,generator=g[1]),torch.randn(C,W,generator=g[1]))};episodes=[];t0=time.process_time()
    for j in range(FIT):
        if j%8==0:w=m.msg.weight.detach().clone()
        b=batch(g[2],B,18,R); query=batch(g[3],8,18,R); sup=batch(g[4],B,12,T); episodes.append((w.clone(),b,query,sup));w=w-DOSE*rank1(grad(m,b,w))
    episode_cpu=time.process_time()-t0; vector_error=0.
    with torch.no_grad():
        w,b,q,_=episodes[0];ws=torch.stack([w,w+.01*bank['initial'][0],w-.01*bank['initial'][1]]); gold=torch.stack([loss(m,q,R,weight=z) for z in ws]);vector_error=float((gold-vector_loss(m,q,ws,R)).abs().max());assert vector_error<2e-6
    fits={}
    for k in ('behavior','repair','joint'):bank[k],fits[k]=fit_bank(m,init,episodes,k,seed+9000)
    bank['joint_random']=bank['joint']; train=[batch(g[5],B,18,R) for _ in range(STEPS)];tests=[batch(g[6],128,24,8),batch(g[7],128,32,10)]; order=MODES[:]; import random;random.Random(seed).shuffle(order)
    return dict(seed=seed,episode_cpu=episode_cpu,vector_loss_error=vector_error,fits=fits,arms=[repair(m,bank.get(k),train,tests,k,seed+10000) for k in order])
def main(n):
    torch.set_num_threads(1);torch.set_num_interop_threads(1); t0=time.process_time();rows=[root(i) for i in range(n)];means={};paired={}
    for k in MODES:
        a=[next(q for q in r['arms'] if q['mode']==k) for r in rows];mean=lambda f:sum(f(q) for q in a)/n
        means[k]={s:{p:mean(lambda q:q[s][p]) for p in ('acc','exact','loss')} for s in ('ood8','ood10')};means[k].update(cpu=mean(lambda q:q['cpu']),efficiency=mean(lambda q:q['mean_local_rank1_efficiency']),net_edit=mean(lambda q:q['net_edit']))
        for s in ('ood8','ood10'):
            d=[next(q for q in r['arms'] if q['mode']=='joint')[s]['acc']-v[s]['acc'] for r,v in zip(rows,a)];paired.setdefault(k,{})[s]=dict(mean=sum(d)/n,wins=sum(x>0 for x in d),ties=sum(x==0 for x in d),deltas=d)
    return dict(schema='TRMP-GYM-05A/v1',scope='exploratory counterfactual repair-trained tied factors on colored permutation pointer walks; no full BPDTrainer',env=dict(torch=torch.__version__,python=platform.python_version(),threads=1,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,cpu=time.process_time()-t0),config=dict(roots=n,seed_start=2100000,fit=FIT,steps=STEPS,base_steps=8,dose=DOSE,W=W,C=C,query_depth=R,reserved=[610000,610063]),means=means,paired=paired,roots=rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--roots',type=int,default=ROOTS);a=p.parse_args();print(json.dumps(main(a.roots),indent=2))
