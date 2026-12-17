"""TRMP-GYM-06: rank-constrained coalition repair on CPU, exploratory."""
import argparse, json, math, platform, random, resource, time
import torch
from torch import nn
from torch.nn import functional as F
from component_gauge import Model, batch, rng, loss, atoms, W, C, Q, B, T, R
from repair_fit import factors, grad, score, vector_loss, DOSE, rank1

STEPS, FIT = 16, 32
PAIRS = torch.combinations(torch.arange(C), r=2)


def pair_projection(bank, g, pairs=PAIRS):
    """Exact projection for independent normalized atoms; exclude ill-conditioned pairs."""
    a = bank.flatten(1)
    i, j = pairs.T
    cross = (a[i]*a[j]).sum(1)
    p = a@g.flatten(); pi, pj = p[i], p[j]
    det = 1-cross.square(); valid = det > 1e-5
    c1 = (pi-cross*pj)/det.clamp_min(1e-5)
    c2 = (pj-cross*pi)/det.clamp_min(1e-5)
    # Degenerate pairs use their better single atom.
    pick_i = pi.abs() >= pj.abs()
    c1 = torch.where(valid, c1, torch.where(pick_i, pi, 0.))
    c2 = torch.where(valid, c2, torch.where(pick_i, 0., pj))
    d = c1[:,None]*a[i]+c2[:,None]*a[j]
    return d.reshape(-1,W,W), d.square().sum(1)


def omp(bank,g,k,random_ids=None):
    a=bank.flatten(1); b=g.flatten(); residual=b.clone(); basis=[]; ids=[]
    for t in range(k):
        z=a.clone()
        for q in basis: z=z-(z@q)[:,None]*q
        norms=z.norm(dim=1); util=(z@residual).abs()/norms.clamp_min(1e-9)
        util[norms<1e-5]=-1
        if ids: util[ids]=-1
        i=int(random_ids[t]) if random_ids is not None else int(util.argmax())
        if norms[i]<1e-5 or i in ids: continue
        q=z[i]/norms[i]; basis.append(q); ids.append(i); residual=residual-(residual@q)*q
    d=(b-residual).reshape(W,W)
    return d,ids


def direction(g,k):
    if k==W: return g/g.norm().clamp_min(1e-12)
    u,s,vh=torch.linalg.svd(g,full_matrices=False); z=(u[:,:k]*s[:k])@vh[:k]
    return z/z.norm().clamp_min(1e-12)


def checks():
    gen=rng(72991); err=0.; count=0
    for _ in range(8):
        a=atoms(torch.randn(W,C,generator=gen,dtype=torch.float64),torch.randn(C,W,generator=gen,dtype=torch.float64)); g=torch.randn(W,W,generator=gen,dtype=torch.float64)
        ds,energy=pair_projection(a,g)
        for j,ij in enumerate(PAIRS):
            q=a[ij].flatten(1).T; ref=q@torch.linalg.lstsq(q,g.flatten()).solution
            err=max(err,float((ds[j].flatten()-ref).abs().max())); assert torch.allclose(ds[j].flatten(),ref,atol=1e-9,rtol=1e-8); count+=1
        d,ids=omp(a,g,4); q=a[ids].flatten(1).T; ref=q@torch.linalg.lstsq(q,g.flatten()).solution
        assert torch.allclose(d.flatten(),ref,atol=1e-9,rtol=1e-8)
        assert energy.max()<=torch.linalg.svdvals(g)[:2].square().sum()+1e-8
    # Duplicate and opposing atoms are legal; projection remains finite.
    a[1]=a[0]; a[2]=-a[0]; ds,e=pair_projection(a,g); assert torch.isfinite(ds).all() and torch.isfinite(e).all()
    return dict(pair_lstsq_cases=count,max_abs_error=err,omp_cases=8,degenerate_pair_test=True)


def setup(seed,stream=STEPS):
    torch.manual_seed(seed); m=Model(); opt=torch.optim.Adam(m.parameters(),lr=.008); g=[rng(seed+j*1000) for j in range(1,10)]
    for _ in range(8):
        b=batch(g[0],B,12,T); l=loss(m,b,T,deep=True); opt.zero_grad(); l.backward(); opt.step()
    m.requires_grad_(False); w=m.msg.weight.detach(); initial=factors(w,g[1]); train=[batch(g[5],B,18,R) for _ in range(stream)]; tests=[batch(g[6],128,24,8),batch(g[7],128,32,10)]
    return m,g,initial,train,tests


def episodes(m,g):
    out=[]; w0=m.msg.weight.detach(); w=w0.clone()
    for i in range(FIT):
        if i%8==0: w=w0.clone()
        b=batch(g[2],B,18,R); q=batch(g[3],8,18,R); sup=batch(g[4],B,12,T); out.append((w.clone(),b,q,sup)); w=w-DOSE*direction(grad(m,b,w),2)
    return out


def fit(m,initial,eps,kind,seed):
    v,u=[nn.Parameter(q.clone()) for q in initial]; opt=torch.optim.Adam([v,u],lr=.008); gen=rng(seed); w0=m.msg.weight.detach(); t0=time.process_time(); hist=[]; queries=0
    for w,b,q,sup in eps:
        opt.zero_grad(); rec=(v@u).T; faith=(rec-w0).square().mean(); p,x,_=sup
        with torch.no_grad(): target=m(p,x,T)
        mask=(torch.rand(C,generator=gen)<.75).float(); pred=m(p,x,T,weight=((v*mask)@u/.75).T)
        beh=F.kl_div(pred.log_softmax(-1),target.softmax(-1),reduction='sum')/(target.numel()/Q)
        gg=grad(m,b,w); a=atoms(v,u); proj=a.flatten(1)@gg.flatten()
        if kind=='single':
            ds=a*proj.detach().sign()[:,None,None]; energy=proj.abs()
        else:
            # Top six single atoms define 15 differentiable pair proposals.
            top=proj.detach().abs().topk(6).indices; pairs=torch.combinations(top,r=2)
            d,e=pair_projection(a,gg,pairs); energy=e.clamp_min(1e-12).sqrt(); ds=d/energy[:,None,None]
        weights=(energy/(.12*gg.norm().clamp_min(1e-12))).softmax(0); vals=vector_loss(m,q,w[None]-DOSE*ds,R); queries+=len(ds)
        objective=20*faith+beh+8*(weights*vals).sum()+.002*(v.norm(dim=0)-u.norm(dim=1)).square().mean()
        objective.backward(); opt.step(); hist.append(float(objective.detach()))
        assert math.isfinite(hist[-1])
    return (v.detach(),u.detach()),dict(cpu=time.process_time()-t0,query_candidates=queries,initial_objective=hist[0],final_objective=hist[-1],relative_residual=float((((v@u).T-w0).norm()/w0.norm()).detach()))


def banks_for(m,g,initial,seed):
    t0=time.process_time(); eps=episodes(m,g); prep=time.process_time()-t0
    single,si=fit(m,initial,eps,'single',seed+9000); pair,pi=fit(m,initial,eps,'pair',seed+9000)
    t0=time.process_time(); q,_=torch.linalg.qr(torch.randn(C,C,generator=g[8])); v,u=pair; vr,ur=v@q,q.T@u
    err=float(((vr@ur)-(v@u)).abs().max()); assert err<2e-6
    random_bank=atoms(torch.randn(W,C,generator=g[8]),torch.randn(C,W,generator=g[8]))
    banks=dict(initial=atoms(*initial),single=atoms(*single),pair=atoms(*pair),rotated=atoms(vr,ur),random=random_bank)
    extra=time.process_time()-t0
    return banks,dict(prep=prep,single=si,pair=pi,gauge_error=err,bank_build_cpu=extra)


def arm(m,bank,train,tests,mode,seed,overhead=0.,budget=None):
    w=m.msg.weight.detach().clone(); gen=rng(seed); t0=time.process_time(); efficiencies=[]; edits=[]; choices=[]; actual=[]; count=0
    method,k=mode.rsplit('_',1); k=int(k)
    for b in train:
        if method=='noop': break
        if budget is not None and overhead+time.process_time()-t0>=budget: break
        g=grad(m,b,w); ng=g.norm(); assert ng>1e-10
        if method=='svd': d=direction(g,k); ids=[]
        elif method=='exhaust':
            ds,e=pair_projection(bank,g); i=int(e.argmax()); d=ds[i]; ids=PAIRS[i].tolist()
        else:
            ids0=torch.randperm(C,generator=gen)[:k].tolist() if method=='shuffle' else None
            d,ids=omp(bank,g,k,ids0)
        d=d/d.norm().clamp_min(1e-12); delta=DOSE*d
        assert abs(float(delta.norm())-DOSE)<1e-6
        rank=int(torch.linalg.matrix_rank(delta,atol=1e-6,rtol=0)); assert rank<=k
        opt=torch.linalg.svdvals(g)[:k].norm(); eff=float((d*g).sum()/opt); assert -1e-5<=eff<=1.0001
        efficiencies.append(eff); actual.append(rank); edits.append(float(delta.norm())); choices.append(ids); w=w-delta; count+=1
    cpu=time.process_time()-t0
    return dict(mode=mode,cpu=cpu,overhead=overhead,total_cpu=cpu+overhead,updates=count,exhausted=count==len(train),efficiency=sum(efficiencies)/max(1,count),rank_max=max(actual,default=0),dose=sum(edits),net_edit=float((w-m.msg.weight).norm()),choices=choices,ood8=score(m,tests[0],w,8),ood10=score(m,tests[1],w,10))


def root(seed,timed=False,budget=.35):
    m,g,initial,train,tests=setup(seed,stream=400 if timed else STEPS); banks,fit_info=banks_for(m,g,initial,seed); costs=dict(initial=0.,random=0.,single=fit_info['prep']+fit_info['single']['cpu'],pair=fit_info['prep']+fit_info['pair']['cpu'],rotated=fit_info['prep']+fit_info['pair']['cpu']); costs={k:v+fit_info['bank_build_cpu'] for k,v in costs.items()}
    if timed: specs=[('omp_2','pair'),('omp_4','pair'),('omp_2','initial'),('svd_2',None),('svd_4',None),('svd_12',None)]
    else: specs=[('noop_1',None),('svd_2',None),('svd_4',None),('svd_12',None),('shuffle_2','pair'),('exhaust_2','pair')]+[('omp_'+str(k),b) for b in banks for k in (2,4)]
    random.Random(seed).shuffle(specs); results=[]
    for mode,key in specs:
        r=arm(m,banks.get(key),train,tests,mode,seed+11000,costs.get(key,0.),budget if timed else None); r['mode']=mode+('_'+key if key else ''); results.append(r)
    return dict(seed=seed,fit=fit_info,arms=results)


def main(n,seed,timed,budget):
    torch.set_num_threads(1); torch.set_num_interop_threads(1); check=checks(); t0=time.process_time(); rows=[root(seed+i,timed,budget) for i in range(n)]; means={}; pairs={}
    for mode in sorted(q['mode'] for q in rows[0]['arms']):
        a=[next(q for q in r['arms'] if q['mode']==mode) for r in rows]; avg=lambda f:sum(f(q) for q in a)/n
        means[mode]={s:{p:avg(lambda q:q[s][p]) for p in ('acc','exact','loss')} for s in ('ood8','ood10')}; means[mode].update(**{k:avg(lambda q:q[k]) for k in ('cpu','overhead','total_cpu','updates','efficiency','dose','net_edit','exhausted')})
        if mode!='svd_2':
            for s in ('ood8','ood10'):
                d=[v[s]['acc']-next(q for q in r['arms'] if q['mode']=='svd_2')[s]['acc'] for r,v in zip(rows,a)]; pairs.setdefault(mode,{})[s]=dict(mean=sum(d)/n,wins=sum(x>0 for x in d),ties=sum(x==0 for x in d),deltas=d)
    return dict(schema='TRMP-GYM-06/v1',scope='exploratory component coalition, independent pointer-walk fixture, no native BPD',env=dict(torch=torch.__version__,python=platform.python_version(),threads=1,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,cpu=time.process_time()-t0),config=dict(roots=n,seed_start=seed,timed=timed,budget=budget,base_steps=8,fit=FIT,steps=STEPS,stream=400 if timed else STEPS,dose=DOSE,reserved=[610000,610063]),checks=check,means=means,paired_vs_svd2=pairs,roots=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--roots',type=int,default=8); p.add_argument('--seed',type=int,default=2300000); p.add_argument('--timed',action='store_true'); p.add_argument('--budget',type=float,default=.35); a=p.parse_args(); print(json.dumps(main(a.roots,a.seed,a.timed,a.budget),indent=2))
