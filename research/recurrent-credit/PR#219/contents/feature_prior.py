"""TRMP-GYM-10C: architecture-derived parity direction and source feature ablations."""
import json,random,time,resource,sys
import torch
import xor_prior as api
from prior_geometry import setup,unit,rank2,K,M

# Input features 0..5 are signed, 6,7,8,10,11 unsigned, 9 anchor sign.
# Global variable sign inversion reverses mean and the anchor value; the
# relation RHS changes with parity arity. The output head is the signed readout.
ODD=(0,1,2,3,4,5,9); EVEN=(6,7,8,10,11)
MODES=('target','target_equal','source','pooled','odd_source','even_source','analytic_odd','analytic_mean','analytic_random_head','analytic_signed_features','late_analytic')

def make_priors(m,p,seed):
    s=p['source'];head=unit(m.head.weight.detach().flatten());g=torch.Generator().manual_seed(seed+9000)
    odd=torch.zeros(s.shape[1]);odd[list(ODD)]=1;mean=torch.zeros_like(odd);mean[0]=1;msg=odd.clone();msg[9]=0
    # A descent step along negative outer(head, features) increases readout
    # gain on a positive signed message in the linearized hidden update.
    priors=dict(source=s,pooled=p['pooled'],odd_source=s*odd[None,:],even_source=s*(1-odd)[None,:],analytic_odd=-torch.outer(head,unit(msg)),analytic_mean=-torch.outer(head,mean))
    z=torch.randn(head.shape,generator=g);z=unit(z-(z*head).sum()*head);priors['analytic_random_head']=-torch.outer(z,unit(msg))
    # Same output direction and feature support, randomized signs on the six message features.
    f=msg*(2*torch.randint(2,msg.shape,generator=g)-1);f[0]=1;f[1]=-1;priors['analytic_signed_features']=-torch.outer(head,unit(f));priors['late_analytic']=priors['analytic_odd']
    diag=dict(source_odd_energy=float(priors['odd_source'].square().sum()/s.square().sum()),source_analytic_cos=float((unit(s)*unit(priors['analytic_odd'])).sum()),source_mean_cos=float((unit(s)*unit(priors['analytic_mean'])).sum()),pooled_analytic_cos=float((unit(p['pooled'])*unit(priors['analytic_odd'])).sum()))
    return priors,diag

def run(m,target,p,mode,seed,j):
    fam,train,test=target;w=m.msg.weight.detach().clone();t=time.process_time();calls=0;cos=[]
    for k in range(K):
        g=api.grad(m,train[k],w);calls+=1
        if mode=='target_equal' and j==seed%M and k==(seed//M+seed%M)%K:g=(g+api.grad(m,train[K],w))/2;calls+=1
        if mode in p and (mode!='late_analytic' or k>=2):
            a=unit(p[mode]);cos.append(float((unit(g)*a).sum()));d=rank2(.5*unit(g)+.5*a)
        else:d=rank2(g)
        delta=.4*d;assert abs(float(delta.norm())-.4)<4e-6 and int(torch.linalg.matrix_rank(delta,atol=2e-6,rtol=0))<=2;w=w-delta
    cpu=time.process_time()-t;return dict(mode=mode,target=j,family=fam,calls=calls,cpu=cpu,prior_cos=cos,test=api.score(m,test,w))

def main(roots=8):
    torch.set_num_threads(1);torch.set_num_interop_threads(1);t=time.process_time();rows=[];rec=[]
    for i in range(roots):
        seed=3700000+i;m,p,cost,targets,_=setup(api,seed);ts=time.process_time();priors,diag=make_priors(m,p,seed);construct=time.process_time()-ts;rr=[]
        for j,target in enumerate(targets):
            order=list(MODES);random.Random(seed+j).shuffle(order)
            for mode in order:rr.append(run(m,target,priors,mode,seed,j))
        a={}
        for mode in MODES:
            v=[q for q in rr if q['mode']==mode];oh=(cost['source'] if mode in ('source','odd_source','even_source') else cost['pooled'] if mode=='pooled' else 0)+(construct if mode in priors and mode not in ('source','pooled') else 0);calls=sum(q['calls'] for q in v)+int(mode in ('source','pooled','odd_source','even_source'));n=sum(q['test']['graphs'] for q in v);solved=sum(q['test']['solved'] for q in v);a[mode]=dict(solved=solved,graphs=n,exact=solved/n,acc=sum(q['test']['acc'] for q in v)/M,loss=sum(q['test']['loss'] for q in v)/M,charged_ms=1000*(sum(q['cpu'] for q in v)+oh)/M,charged_gradients=calls)
        assert a['source']['charged_gradients']==a['target_equal']['charged_gradients']==a['pooled']['charged_gradients']==33 and a['analytic_odd']['charged_gradients']==32
        rec.append(dict(seed=seed,diag=diag,construction_seconds=construct,source_costs=cost,arms=a));rows.extend(dict(seed=seed,**q) for q in rr);print(f'root {i+1}/{roots}: '+', '.join(f'{m}={a[m]["solved"]}' for m in ('target_equal','source','odd_source','even_source','analytic_odd','analytic_mean')),file=sys.stderr,flush=True)
    means={mode:{k:sum(r['arms'][mode][k] for r in rec)/roots for k in ('exact','acc','loss','charged_ms','charged_gradients')} for mode in MODES};paired={}
    for mode in MODES:
        ds=[r['arms'][mode]['exact']-r['arms']['target_equal']['exact'] for r in rec];d2=[r['arms'][mode]['exact']-r['arms']['source']['exact'] for r in rec];paired[mode]=dict(vs_target_equal=dict(mean=sum(ds)/roots,wins=sum(d>0 for d in ds),ties=sum(d==0 for d in ds),deltas=ds),vs_source=dict(mean=sum(d2)/roots,wins=sum(d>0 for d in d2),ties=sum(d==0 for d in d2),deltas=d2))
    return dict(schema='TRMP-GYM-10C/v1',scope='exploratory architecture-derived gradient prior, GF(2) only; no native BPD',config=dict(roots=roots,seed_start=3700000,dose=.4,alpha=.5,targets=M,graphs_per_target=48,odd=ODD,even=EVEN,reserved=[610000,610063]),env=dict(torch=torch.__version__,cpu=time.process_time()-t,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,threads=1),means=means,paired=paired,roots=rec,rows=rows)
if __name__=='__main__':print(json.dumps(main(),indent=2))
