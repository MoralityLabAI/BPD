"""TRMP-GYM-07: source-only dictionary reuse, target access and signed gauge transport."""
import argparse, copy, json, random, resource, time, platform
import torch
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F
from component_gauge import Model, batch, rng, loss, atoms, W, C, Q, B, T, R
from repair_fit import factors, grad, score, DOSE
from coalition import episodes, fit, omp, direction, FIT, STEPS

KSET=(0,1,4,16)
MODES=('svd2','full','initial','pair','rotated','random','source_atoms','blend')


def target_batch(g,b,n,t,family):
    if family=='mapping':
        p=torch.randint(n,(b,n),generator=g)
    elif family=='tail':
        perm=torch.rand(b,n,generator=g).argsort(1); p=torch.empty_like(perm)
        for i in range(b):
            cycle=int(torch.randint(3,max(4,n//3+1),(1,),generator=g))
            p[i,perm[i,:-1]]=perm[i,1:]; p[i,perm[i,-1]]=perm[i,n-cycle]
    else: raise ValueError(family)
    c=torch.randint(Q,(b,n),generator=g); walk=torch.arange(n).expand(b,-1); ys=[]
    for _ in range(t):
        walk=p.gather(1,walk); ys.append(c.gather(1,walk))
    y=torch.stack(ys,1); pp,cc,yy=p.tolist(),c.tolist(),y.tolist()
    for i in range(b):
        for j in range(n):
            v=j
            for k in range(t):
                v=pp[i][v]; assert yy[i][k][j]==cc[i][v]
    assert all(len(set(row))<n for row in pp) if family=='tail' else True
    return p,F.one_hot(c,Q).float(),y


def train_base(m,g,steps):
    m.requires_grad_(True); opt=torch.optim.Adam(m.parameters(),lr=.008)
    for _ in range(steps):
        b=batch(g,B,12,T); l=loss(m,b,T,deep=True); opt.zero_grad(); l.backward(); opt.step()
    m.requires_grad_(False)


def source(m,seed):
    g=[rng(seed+1000*j) for j in range(1,10)]; w=m.msg.weight.detach()
    t0=time.process_time(); initial=factors(w,g[1]); init=atoms(*initial); init_cpu=time.process_time()-t0
    t0=time.process_time(); eps=episodes(m,g); prep=time.process_time()-t0
    t0=time.process_time(); pair,info=fit(m,initial,eps,'pair',seed+9000); bank=atoms(*pair); pair_cpu=time.process_time()-t0
    t0=time.process_time(); q,_=torch.linalg.qr(torch.randn(C,C,generator=g[8])); v,u=pair; rotated=atoms(v@q,q.T@u); rot_cpu=time.process_time()-t0
    gauge_error=float((v@u-(v@q)@(q.T@u)).abs().max()); assert gauge_error<2e-6
    t0=time.process_time(); random_bank=atoms(torch.randn(W,C,generator=g[8]),torch.randn(C,W,generator=g[8])); random_cpu=time.process_time()-t0
    # Cheap source baseline uses 32 source batches at the original checkpoint,
    # independent from fit episodes; same batch shape and source family.
    t0=time.process_time(); gg=[grad(m,batch(g[5],B,18,R),w) for _ in range(FIT)]; prior=torch.stack(gg).mean(0); prior_cpu=time.process_time()-t0
    t0=time.process_time(); va=[]; ua=[]
    for j in range(0,FIT,2):
        u,s,vh=torch.linalg.svd(gg[j],full_matrices=False); n=2 if j<16 else 1
        va.append(vh[:n].T); ua.append(u[:,:n].T)
    sa=atoms(torch.cat(va,1),torch.cat(ua,0)); assert len(sa)==C
    sa_cpu=time.process_time()-t0
    banks=dict(initial=init,pair=bank,rotated=rotated,random=random_bank,source_atoms=sa)
    costs=dict(initial=init_cpu,pair=init_cpu+prep+pair_cpu,rotated=init_cpu+prep+pair_cpu+rot_cpu,random=random_cpu,source_atoms=prior_cpu+sa_cpu,blend=prior_cpu,source_svd=prior_cpu,source_pair=init_cpu+prep+pair_cpu+prior_cpu)
    return banks,prior,costs,dict(fit=info,prep_cpu=prep,gauge_error=gauge_error,source_gradients=FIT)


def run(m,banks,prior,train,test,mode,k):
    w=m.msg.weight.detach().clone(); t0=time.process_time(); calls=0; fallback=0; update=None; edits=[]; eff=[]
    for i in range(STEPS):
        if mode=='noop':break
        if i==0 or (k and i%(STEPS//k)==0):
            g=grad(m,train[i],w) if k else prior; calls+=int(k>0)
            if mode=='blend':
                g=.75*g/g.norm().clamp_min(1e-12)+.25*prior/prior.norm().clamp_min(1e-12)
            if mode in ('svd2','blend','source_svd'): update=direction(g,2)
            elif mode=='full':update=direction(g,W)
            else:
                key='pair' if mode=='source_pair' else mode
                d,_=omp(banks[key],g,2)
                if d.norm()<1e-9: d=direction(g,2); fallback+=1
                update=d/d.norm().clamp_min(1e-12)
            assert abs(float(update.norm())-1)<1e-5
            assert int(torch.linalg.matrix_rank(update,atol=1e-5,rtol=0))<=(W if mode=='full' else 2)
            if k:eff.append(float((update*g).sum()/(g.norm()+1e-12)))
        delta=DOSE*update; w=w-delta; edits.append(float(delta.norm()))
    cpu=time.process_time()-t0; assert calls==(0 if mode=='noop' else k)
    return dict(mode=mode,k=k,cpu=cpu,gradient_calls=calls,fallback=fallback,edits=len(edits),dose=sum(edits),net_edit=float((w-m.msg.weight).norm()),local_alignment=sum(eff)/max(1,len(eff)),test=score(m,test,w,10))


@torch.no_grad()
def states(m,b):
    p,x,_=b; h=m.enc(x).tanh(); hs=[h]
    for _ in range(T):
        h=(m.selfmap(h)+m.msg(h.gather(1,p[...,None].expand(-1,-1,W)))).tanh(); hs.append(h)
    return torch.stack(hs).reshape(-1,W)


def gauge(m,P):
    z=copy.deepcopy(m)
    with torch.no_grad():
        z.enc.weight.copy_(P@m.enc.weight); z.enc.bias.copy_(P@m.enc.bias)
        z.msg.weight.copy_(P@m.msg.weight@P.T); z.selfmap.weight.copy_(P@m.selfmap.weight@P.T); z.head.weight.copy_(m.head.weight@P.T)
    return z


def align(src,tgt,cal):
    x=states(src,cal); y=states(tgt,cal); x=x-x.mean(0); y=y-y.mean(0)
    r=(y/y.norm(dim=0).clamp_min(1e-9)).T@(x/x.norm(dim=0).clamp_min(1e-9)); i,j=linear_sum_assignment(-r.abs().numpy()); H=torch.zeros(W,W); H[i,j]=r[i,j].sign(); return H,float(r[i,j].abs().mean())


def root(seed):
    torch.manual_seed(seed); m=Model(); train_base(m,rng(seed+17),8); banks,prior,costs,info=source(m,seed); rows=[]; gauge_rows=[]
    for drift in (0,4):
        tgt=copy.deepcopy(m); train_base(tgt,rng(seed+50),drift)
        drift_norm=float((tgt.msg.weight-m.msg.weight).norm())
        for fi,family in enumerate(('mapping','tail')):
            g=rng(seed+20000+100*drift+fi); train=[target_batch(g,B,18,R,family) for _ in range(STEPS)]; test=target_batch(g,128,32,10,family)
            specs=[('noop',0),('source_svd',0),('source_pair',0)]+[(mode,k) for k in KSET[1:] for mode in MODES]; random.Random(seed+drift+fi).shuffle(specs)
            for mode,k in specs:
                a=run(tgt,banks,prior,train,test,mode,k); a.update(drift=drift,family=family,source_cpu=costs.get(mode,0.),drift_norm=drift_norm); rows.append(a)
            if drift==4 and family=='tail':
                g1=rng(seed+30000); P=torch.eye(W)[torch.randperm(W,generator=g1)]*(2*torch.randint(2,(W,1),generator=g1)-1); perm=gauge(tgt,P)
                with torch.no_grad():
                    p,x,_=test; err=float((tgt(p,x,10)-perm(p,x,10)).abs().max()); assert err<1e-5
                g0=grad(tgt,train[0],tgt.msg.weight); g2=grad(perm,train[0],perm.msg.weight); ge=float((P@g0@P.T-g2).abs().max()); assert ge<1e-6
                t0=time.process_time(); cal=batch(g1,16,12,T); H,corr=align(m,perm,cal); acpu=time.process_time()-t0
                for mode,mat in [('unaligned',torch.eye(W)),('estimated',H),('oracle',P)]:
                    t0=time.process_time(); tr=mat@banks['pair']@mat.T; t_cpu=time.process_time()-t0; a=run(perm,{'pair':tr},prior,train,test,'pair',4); a.update(mode=mode,alignment_cpu=(acpu if mode=='estimated' else 0.)+t_cpu); gauge_rows.append(a)
                a=run(perm,{},prior,train,test,'svd2',4); a.update(alignment_cpu=0.); gauge_rows.append(a)
                info.update(gauge_logit_error=err,gauge_gradient_error=ge,estimated_gauge_correct=int((H==P).all(1).sum()),estimated_corr=corr,alignment_cpu=acpu)
    return dict(seed=seed,source=info,source_costs=costs,rows=rows,gauge=gauge_rows)


def main(n,seed):
    torch.set_num_threads(1); torch.set_num_interop_threads(1); t0=time.process_time(); roots=[root(seed+i) for i in range(n)]; means={}; pair={}
    for k in KSET:
        for mode in (('noop','source_svd','source_pair') if k==0 else MODES):
            rr=[[r for r in a['rows'] if r['mode']==mode and r['k']==k] for a in roots]; avg=lambda f:sum(sum(f(r) for r in x)/len(x) for x in rr)/n
            means[f'{k}:{mode}']=dict(acc=avg(lambda r:r['test']['acc']),exact=avg(lambda r:r['test']['exact']),loss=avg(lambda r:r['test']['loss']),repair_ms=1000*avg(lambda r:r['cpu']),source_ms=1000*avg(lambda r:r['source_cpu']),charged_ms_per_target=1000*avg(lambda r:r['cpu']+r['source_cpu']/4))
            if k and mode!='svd2':
                ds=[sum(r['test']['acc'] for r in x)/4-sum(r['test']['acc'] for r in a['rows'] if r['mode']=='svd2' and r['k']==k)/4 for x,a in zip(rr,roots)]; pair[f'{k}:{mode}']=dict(deltas=ds,mean=sum(ds)/n,wins=sum(d>0 for d in ds),ties=sum(d==0 for d in ds))
    gauge_means={}
    for mode in ('unaligned','estimated','oracle','svd2'):
        rs=[next(r for r in a['gauge'] if r['mode']==mode) for a in roots]; gauge_means[mode]=dict(acc=sum(r['test']['acc'] for r in rs)/n,exact=sum(r['test']['exact'] for r in rs)/n,alignment_ms=1000*sum(r['alignment_cpu'] for r in rs)/n)
    return dict(schema='TRMP-GYM-07/v1',scope='exploratory source reuse across graph topology and checkpoint drift; independent behavioral-fit proxy',env=dict(torch=torch.__version__,python=platform.python_version(),threads=1,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,cpu=time.process_time()-t0),config=dict(roots=n,seed_start=seed,source_fit=FIT,target_edits=STEPS,dose=DOSE,target_access=KSET,drift_steps=[0,4],families=['mapping','tail'],target_test_graphs=128,reserved=[610000,610063]),means=means,paired=pair,gauge_means=gauge_means,roots=roots)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--roots',type=int,default=8); p.add_argument('--seed',type=int,default=2500000); a=p.parse_args(); print(json.dumps(main(a.roots,a.seed),indent=2))
