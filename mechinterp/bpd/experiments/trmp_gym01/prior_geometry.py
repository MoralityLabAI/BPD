"""TRMP-GYM-10: source-prior geometry and pooled target controls."""
import argparse,json,random,resource,time,sys,platform
import torch
import xor_prior as gf2
import mod3 as gf3
K,B,M=4,12,8
MODES=('target','target_equal','source','pooled','shuffled','random','angle','svd_gauge','early','late','source_only')
def unit(z):
    n=z.norm();assert n>1e-12;return z/n
def rank2(z):
    u,s,v=torch.linalg.svd(z,full_matrices=False);return unit((u[:,:2]*s[:2])@v[:2])
def angle_null(g,p,r):
    g,p=unit(g),unit(p);c=(g*p).sum().clamp(-1,1);z=torch.randn(g.shape,generator=r,dtype=g.dtype);z=unit(z-(z*g).sum()*g);out=c*g+torch.sqrt((1-c*c).clamp_min(0))*z
    err=abs(float((out*g).sum()-c));assert err<2e-6 and abs(float(out.norm())-1)<2e-6;return out,err
def gauge_null(g,d,r):
    # Sign changes in both SVD bases preserve G, inner product, rank and spectrum.
    u,s,vh=torch.linalg.svd(g,full_matrices=False);v=vh.T;sign=2*torch.randint(2,(len(s),),generator=r)-1
    if bool((sign==sign[0]).all()):sign[0]*=-1
    out=((u*sign)@u.T)@d@((v*sign)@v.T);err=abs(float(((out-d)*unit(g)).sum()));se=float((torch.linalg.svdvals(out)-torch.linalg.svdvals(d)).abs().max())
    assert err<4e-6 and se<4e-6 and abs(float(out.norm())-1)<4e-6
    return out,err,se,float((out-d).norm())
def setup(api,seed):
    torch.manual_seed(seed);m=api.Net();opt=torch.optim.Adam(m.parameters(),lr=.008);r=random.Random(seed+1000)
    for _ in range(8):
        data=api.batch(r,B,12,'pair');l=api.obj(m,data,4,None,deep=True);opt.zero_grad();l.backward();opt.step()
    m.requires_grad_(False);w=m.msg.weight.detach();cost={};p={}
    t=time.process_time();data=api.batch(random.Random(seed+2000),B,18,'pair');p['source']=api.grad(m,data,w);cost['source']=time.process_time()-t
    t=time.process_time();perm=torch.randperm(18,generator=torch.Generator().manual_seed(seed+3000));p['shuffled']=api.grad(m,data,w,perm);cost['shuffled']=time.process_time()-t
    # One 12-graph minibatch, independent calibration streams, six graphs per family.
    t=time.process_time();counts=[1+int((j-seed%M)%M<4) for j in range(M)];assert sum(counts)==B and sum(counts[::2])==sum(counts[1::2])==6
    pieces=[api.batch(random.Random(seed+6000+j),c,18,('mixed','ternary')[j%2]) for j,c in enumerate(counts)];pooled=tuple(torch.cat([q[i] for q in pieces],0) for i in range(len(pieces[0])));p['pooled']=api.grad(m,pooled,w);cost['pooled']=time.process_time()-t
    t=time.process_time();p['random']=torch.randn(w.shape,generator=torch.Generator().manual_seed(seed+7000));cost['random']=time.process_time()-t
    targets=[]
    for j in range(M):
        r=random.Random(seed+4000+j);fam=('mixed','ternary')[j%2];tr=[api.batch(r,B,18,fam) for _ in range(K+1)];te=api.batch(r,48,26,fam);targets.append((fam,tr,te))
    return m,p,cost,targets,counts
def run(api,m,p,target,mode,seed,j,dose,alpha):
    fam,train,test=target;w=m.msg.weight.detach().clone();r=torch.Generator().manual_seed(seed+8000+j);calls=0;cpu0=time.process_time();trace=[]
    for k in range(K):
        if mode=='source_only':d=rank2(p['source']);rec={}
        else:
            g=api.grad(m,train[k],w);calls+=1
            if mode=='target_equal' and j==seed%M and k==(seed//M+seed%M)%K:g=(g+api.grad(m,train[K],w))/2;calls+=1
            gu=unit(g);prior=p['source'];rec={'gradient_norm':float(g.norm()),'source_cos':float((unit(prior)*gu).sum())}
            active=mode in ('source','pooled','shuffled','random','angle','svd_gauge') or (mode=='early' and k<2) or (mode=='late' and k>=2)
            if active:
                prior=p[mode] if mode in ('pooled','shuffled','random') else prior
                if mode=='angle':prior,err=angle_null(g,prior,r);rec['angle_error']=err
                d=rank2((1-alpha)*gu+alpha*unit(prior));rec['prior_cos']=float((unit(prior)*gu).sum())
                if mode=='svd_gauge':d,err,se,dis=gauge_null(g,d,r);rec.update(gauge_angle_error=err,gauge_spectrum_error=se,gauge_displacement=dis)
            else:d=rank2(g)
            rec['update_cos']=float((unit(d)*gu).sum())
        delta=dose*d;assert abs(float(delta.norm())-dose)<4e-6;assert int(torch.linalg.matrix_rank(delta,atol=2e-6,rtol=0))<=2
        w=w-delta;trace.append(rec)
    cpu=time.process_time()-cpu0;return dict(mode=mode,target=j,family=fam,calls=calls,cpu=cpu,trace=trace,test=api.score(m,test,w),dose=dose,alpha=alpha)
def main(field,roots):
    torch.set_num_threads(1);torch.set_num_interop_threads(1);t=time.process_time();api=gf2 if field==2 else gf3;dose=.4 if field==2 else .8;alpha=.5;start=3500000 if field==2 else 3600000;rows=[];summaries=[]
    om={'source':'source','pooled':'pooled','shuffled':'shuffled','random':'random','angle':'source','svd_gauge':'source','early':'source','late':'source','source_only':'source'}
    for i in range(roots):
        seed=start+i;m,p,c,targets,counts=setup(api,seed);rr=[]
        for j,target in enumerate(targets):
            order=list(MODES);random.Random(seed+j).shuffle(order)
            for mode in order:rr.append(run(api,m,p,target,mode,seed,j,dose,alpha))
        rec={'seed':seed,'costs':c,'pool_counts':counts,'source_pool_cos':float((unit(p['source'])*unit(p['pooled'])).sum()),'arms':{}}
        for mode in MODES:
            a=[q for q in rr if q['mode']==mode];solved=sum(q['test']['solved'] for q in a);n=sum(q['test']['graphs'] for q in a);calls=sum(q['calls'] for q in a);oh=c.get(om.get(mode,''),0.)
            rec['arms'][mode]=dict(solved=solved,graphs=n,exact=solved/n,acc=sum(q['test']['acc'] for q in a)/M,loss=sum(q['test']['loss'] for q in a)/M,target_calls=calls,charged_gradients=calls+int(om.get(mode) not in (None,'random')),charged_ms_per_target=1000*(sum(q['cpu'] for q in a)+oh)/M)
        assert rec['arms']['source']['charged_gradients']==rec['arms']['pooled']['charged_gradients']==rec['arms']['target_equal']['charged_gradients']==33
        rows.extend(dict(seed=seed,**q) for q in rr);summaries.append(rec)
        print(f'GF({field}) root {i+1}/{roots}: '+', '.join(f'{m}={rec["arms"][m]["solved"]}' for m in ('target_equal','source','pooled','angle','svd_gauge')),flush=True,file=sys.stderr)
    means={};paired={}
    for mode in MODES:
        a=[r['arms'][mode] for r in summaries];means[mode]={k:sum(q[k] for q in a)/roots for k in ('exact','acc','loss','charged_ms_per_target','charged_gradients')};ds=[r['arms']['source']['exact']-r['arms'][mode]['exact'] for r in summaries];paired[mode]=dict(deltas=ds,mean=sum(ds)/roots,wins=sum(d>0 for d in ds),ties=sum(d==0 for d in ds))
    gtrace=[v for q in rows if q['mode']=='svd_gauge' for v in q['trace']];atrace=[v for q in rows if q['mode']=='angle' for v in q['trace']]
    diag=dict(angle_cases=len(atrace),max_raw_angle_error=max(v['angle_error'] for v in atrace),gauge_cases=len(gtrace),max_gauge_angle_error=max(v['gauge_angle_error'] for v in gtrace),max_gauge_spectrum_error=max(v['gauge_spectrum_error'] for v in gtrace),mean_gauge_displacement=sum(v['gauge_displacement'] for v in gtrace)/len(gtrace),mean_source_pool_cos=sum(r['source_pool_cos'] for r in summaries)/roots)
    return dict(schema='TRMP-GYM-10/v1',field=field,scope='exploratory geometry and pooled target control; same dose/4 updates; source/pooled/equal-target have 33 total calls; not equal CPU',config=dict(roots=roots,seed_start=start,targets=M,graphs_per_target=48,dose=dose,alpha=alpha,reserved=[610000,610063]),env=dict(torch=torch.__version__,python=platform.python_version(),threads=1,cpu=time.process_time()-t,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),means=means,paired=paired,diagnostics=diag,roots=summaries,rows=rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--field',type=int,choices=(2,3),default=2);p.add_argument('--roots',type=int,default=8);a=p.parse_args();print(json.dumps(main(a.field,a.roots),indent=2))
