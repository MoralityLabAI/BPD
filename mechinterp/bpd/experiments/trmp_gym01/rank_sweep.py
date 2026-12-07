"""TRMP-GYM-05B: rank budget and validation-guided edit controls."""
import argparse,json,time,resource,platform,random
import torch
from torch.nn import functional as F
from component_gauge import Model,batch,rng,loss,W,B,T,R
from repair_fit import grad,rank1,score,vector_loss,DOSE,STEPS
ROOTS=8
MODES=['noop','r1','r2','r4','r8','full','r1_full_horizon','r1_query','r1_shuffled_query','r1_line_search','r1_mixture']

def direction(g,k):
    if k>=W:return g/g.norm()
    u,s,vh=torch.linalg.svd(g,full_matrices=False); d=(u[:,:k]*s[:k])@vh[:k,:];return d/d.norm()

def run_arm(m,episodes,tests,mode,seed):
    w=m.msg.weight.detach().clone(); t0=time.process_time(); qf=qb=0; doses=[]; selected=[]; improvement=[]; cos=[]
    for step,(b,q,sh) in enumerate(episodes):
        if mode=='noop':continue
        g=grad(m,b,w,R if mode=='r1_full_horizon' else 4)
        if mode in ('r1','r2','r4','r8','full','r1_full_horizon'):
            k={'r1':1,'r2':2,'r4':4,'r8':8,'full':W,'r1_full_horizon':1}[mode];d=direction(g,k);i=-1
        elif mode in ('r1_query','r1_shuffled_query'):
            # Both query arms have identical candidate generation and evaluation cost.
            # The sham permutes the independent query labels along the graph-node axis.
            gq=grad(m,q if mode=='r1_query' else sh,w,4);qb+=1;d=rank1(gq);k=1;i=-1
        else:
            # Equal-size candidate menus, query forward only, no test data access.
            # Mixture menu spans gradients from successive suffix windows. Line-search
            # control uses top singular directions at several singular indices.
            k=1
            if mode=='r1_mixture':
                gg=[grad(m,b,w,h) for h in (2,6)];qb+=2
                base=[rank1(g),rank1(gg[0]),rank1(gg[1])]
            else:
                u,s,vh=torch.linalg.svd(g,full_matrices=False)
                base=[torch.outer(u[:,i],vh[i]) for i in range(3)]
            dirs=torch.stack(base+[-z for z in base]); vals=vector_loss(m,q,w[None]-DOSE*dirs,R);qf+=len(dirs);i=int(vals.argmin());d=dirs[i]
        delta=DOSE*d;assert abs(float(delta.norm())-DOSE)<1e-6
        assert int(torch.linalg.matrix_rank(delta,atol=1e-6,rtol=0))<=k
        cos.append(float((d*g).sum()/(g.norm()+1e-12)));w=w-delta;doses.append(float(delta.norm()));selected.append(i)
    elapsed=time.process_time()-t0
    return dict(mode=mode,cpu=elapsed,dose_total=sum(doses),net_edit=float((w-m.msg.weight).norm()),query_candidate_forwards=qf,extra_backward_calls=qb,mean_alignment=sum(cos)/max(1,len(cos)),selected=selected,ood8=score(m,tests[0],w,8),ood10=score(m,tests[1],w,10))

def root(i):
    seed=2200000+i;torch.manual_seed(seed);m=Model();opt=torch.optim.Adam(m.parameters(),lr=.008);g=[rng(seed+j*1000) for j in range(1,6)]
    for _ in range(8):
        b=batch(g[0],B,12,T);l=loss(m,b,T,deep=True);opt.zero_grad();l.backward();opt.step()
    m.requires_grad_(False);episodes=[]
    for _ in range(STEPS):
        b=batch(g[1],B,18,R);q=batch(g[2],8,18,R);p,x,y=q;sh=(p,x,y[:,:,torch.randperm(y.size(-1),generator=g[2])]);episodes.append((b,q,sh))
    tests=[batch(g[3],128,24,8),batch(g[4],128,32,10)];order=MODES[:];random.Random(seed).shuffle(order)
    return dict(seed=seed,arms=[run_arm(m,episodes,tests,k,seed) for k in order])

def main(n):
    torch.set_num_threads(1);torch.set_num_interop_threads(1);t0=time.process_time();rows=[root(i) for i in range(n)];means={};pairs={}
    for k in MODES:
        a=[next(q for q in r['arms'] if q['mode']==k) for r in rows];mean=lambda f:sum(f(q) for q in a)/n
        means[k]={s:{p:mean(lambda q:q[s][p]) for p in ('acc','exact','loss')} for s in ('ood8','ood10')};means[k].update(cpu=mean(lambda q:q['cpu']),extra_backward=mean(lambda q:q['extra_backward_calls']),query_forwards=mean(lambda q:q['query_candidate_forwards']),alignment=mean(lambda q:q['mean_alignment']),net_edit=mean(lambda q:q['net_edit']))
        for s in ('ood8','ood10'):
            d=[v[s]['acc']-next(q for q in r['arms'] if q['mode']=='r1')[s]['acc'] for r,v in zip(rows,a)];pairs.setdefault(k,{})[s]=dict(mean=sum(d)/n,wins=sum(x>0 for x in d),ties=sum(x==0 for x in d),deltas=d)
    return dict(schema='TRMP-GYM-05B/v1',scope='exploratory rank sweep and independent query-guided repair, no native BPD',env=dict(torch=torch.__version__,python=platform.python_version(),threads=1,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,cpu=time.process_time()-t0),config=dict(roots=n,seed_start=2200000,steps=STEPS,dose=DOSE,W=W,query_depth=R,reserved=[610000,610063]),means=means,paired=pairs,roots=rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--roots',type=int,default=ROOTS);a=p.parse_args();print(json.dumps(main(a.roots),indent=2))
