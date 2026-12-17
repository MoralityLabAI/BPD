"""TRMP-GYM-11: inference-time signed message gain, matched local perturbations.
Independent engineered GF(2) factor graph fixture; no native TRMP/BPD.
"""
import argparse,json,random,time,resource,platform,sys
import torch
from torch.nn import functional as F
import xor_prior as api
from prior_geometry import setup,unit,rank2,K,M

GAINS=(.1,.3,.6,1.2,2.4,4.8,9.6,19.2)
MODES=('clean','fixed','adaptive','adaptive_sham','orthogonal','reverse','late','early','mean_only','direct')
T=10

def exact(data,z):
    ix,sg,kn,y=data;p=torch.where(kn!=0,kn,torch.where(z>=0,1.,-1.));hits=p==y
    v=torch.cat((p,torch.ones(len(y),1)),1).gather(1,ix.flatten(1)).reshape_as(ix)
    sat=(v.prod(-1)==sg).all(1);assert torch.equal(sat,hits.all(1))
    mask=kn==0;return dict(solved=int(sat.sum()),graphs=len(y),correct=int(hits[mask].sum()),unknown=int(mask.sum()),loss=float(F.softplus(-y*z)[mask].mean()))

@torch.no_grad()
def rollout(m,data,w,mode='clean',gain=0.,seed=0,trace=False):
    ix,sg,kn,y=data;b,n=kn.shape;h=kn[...,None]*m.anchor;out=[];flat=ix.flatten(1);valid=flat!=n
    deg=torch.zeros(b,n+1).scatter_add_(1,flat,valid.float())[:,:n].clamp_min(1)
    head=unit(m.head.weight.flatten());g=torch.Generator().manual_seed(seed);ortho=torch.randn(head.shape,generator=g);ortho=unit(ortho-(ortho*head).sum()*head)
    assert abs(float((ortho*head).sum()))<1e-6
    mask=kn==0;stats=[];prev=None;diag_err=0.;dose_checks=0;max_dose_err=0.;direct_z=torch.zeros_like(kn)
    for t in range(T):
        z=direct_z if mode=='direct' else m.head(h).squeeze(-1);p=torch.where(kn!=0,kn,z.tanh());p=torch.cat((p,torch.ones(b,1)),1)
        v=p.gather(1,flat).reshape_as(ix);a,c,d=v.unbind(-1);vals=(sg[...,None]*torch.stack((c*d,a*d,a*c),-1)).reshape(b,-1)*valid
        sums=torch.zeros(b,n+1).scatter_add_(1,flat,vals)[:,:n];ab=torch.zeros(b,n+1).scatter_add_(1,flat,vals.abs())[:,:n]
        mean=sums/deg;confidence=ab/deg;odd=[mean,mean*confidence,mean.pow(3),sums/(1+deg),mean*deg.sqrt(),mean*mean.abs()]
        features=torch.stack(odd+[confidence,mean.abs(),deg.log1p()/3,kn,kn.abs(),torch.ones_like(kn)],-1)
        if mode=='direct':
            direct_z=gain*mean;logit=direct_z;out.append(logit)
            if trace:stats.append(dict(**exact(data,logit),message_agreement=float((mean[mask]*y[mask]).mean()),mean_abs_message=float(mean[mask].abs().mean()),confidence=float(logit[mask].abs().mean())))
            continue
        pre=m.selfmap(h)+F.linear(features,w)+kn[...,None]*m.anchor
        base=pre.tanh();response=((1-base.square())*head.square()).sum(-1)
        s=features[...,:6].sum(-1)/6**.5
        # Label-free controller dampens conflicting factors and saturated local readout response.
        gate=(mean.abs()/confidence.clamp_min(1e-8)).clamp(0,1)*response
        amp=gain*s
        if mode in ('adaptive','adaptive_sham','orthogonal','reverse'):
            amp=amp*gate
        if mode=='adaptive_sham':
            # Preserve each graph's vector of absolute edit doses, randomize its
            # placement among unknown variables only; preserve local message sign.
            a0=amp.clone()
            ids=mask.nonzero()[:,1].reshape(b,n-2);pick=torch.rand((b,n-2),generator=g).argsort(1);values=a0.gather(1,ids).gather(1,pick).abs();sign=s.gather(1,ids).sign();sign=torch.where(sign!=0,sign,torch.ones_like(sign));amp.scatter_(1,ids,values*sign)
            e=float((amp[mask].square().sum()-a0[mask].square().sum()).abs());assert e<1e-3*(1+float(a0[mask].square().sum()));max_dose_err=max(max_dose_err,e);dose_checks+=1
        if mode=='reverse':amp=-amp
        if mode=='mean_only':amp=gain*mean
        if mode=='clean' or (mode=='early' and t>=T//2) or (mode=='late' and t<T//2):amp=torch.zeros_like(s)
        # Restrict all interventions to unknown variables; no anchor changes.
        amp=amp*mask;direction=ortho if mode=='orthogonal' else head
        delta=amp[...,None]*direction;h=(pre+delta).tanh();logit=m.head(h).squeeze(-1);out.append(logit)
        if trace:
            # Exact same-state derivative along the signed feature direction;
            # the signed quantity has the sign of the incoming message.
            deriv=s*((1-base.square())*head*m.head.weight.flatten()).sum(-1)
            eps=1e-3;fd=(m.head((pre+eps*s[...,None]*head).tanh())-m.head((pre-eps*s[...,None]*head).tanh())).squeeze(-1)/(2*eps)
            e=float((fd-deriv).abs().max());diag_err=max(diag_err,e);assert torch.allclose(fd,deriv,atol=3e-4,rtol=.004),(mode,e)
            base_logit=m.head(base).squeeze(-1);hit=(torch.where(logit>=0,1.,-1.)==y)&mask;prevhit=prev if prev is not None else (torch.where(z>=0,1.,-1.)==y)&mask
            cert=exact(data,logit)
            stats.append(dict(**cert,mean_abs_message=float(mean[mask].abs().mean()),message_agreement=float((mean[mask]*y[mask]).mean()),mean_local_susceptibility=float(response[mask].mean()),mean_applied_amp=float(amp[mask].abs().mean()),rms_preactivation_dose=float(amp[mask].square().mean().sqrt()),saturation=float((h[mask].abs()>.95).float().mean()),mean_abs_logit=float(logit[mask].abs().mean()),wrong_confident=float(((logit[mask]*y[mask])<-1).float().mean()),same_state_signed_logit_change=float(((logit-base_logit)*s.sign())[mask].mean()),same_state_true_margin_change=float(((logit-base_logit)*y)[mask].mean()),corrected=int((hit&~prevhit).sum()),harmed=int((prevhit&~hit).sum())))
            prev=hit
    return torch.stack(out,1),stats,dict(max_fd_error=diag_err,sham_dose_checks=dose_checks,max_dose_error=max_dose_err)

@torch.no_grad()
def propagate(data,rounds):
    ix,sg,kn,y=data;b,n=kn.shape;belief=kn.clone();flat=ix.flatten(1);valid=flat!=n;t0=time.process_time();history=[]
    for t in range(rounds):
        pad=torch.cat((belief,torch.ones(b,1)),1);v=pad.gather(1,flat).reshape_as(ix);a,c,d=v.unbind(-1)
        vals=(sg[...,None]*torch.stack((c*d,a*d,a*c),-1)).flatten(1)*valid
        pos=torch.zeros(b,n+1).scatter_add_(1,flat,(vals>0).float())[:,:n];neg=torch.zeros(b,n+1).scatter_add_(1,flat,(vals<0).float())[:,:n]
        assert not bool(((pos>0)&(neg>0)).any());known=belief!=0
        nxt=torch.where(pos>0,1.,torch.where(neg>0,-1.,0.));assert not bool(((nxt!=0)&known&(nxt!=belief)).any())
        new=torch.where(known,belief,nxt);history.append(int((new!=0).sum()))
        if torch.equal(new,belief):break
        belief=new
    elapsed=time.process_time()-t0
    assert not bool(((belief!=0)&(belief!=y)).any())
    # Only score a certificate when all variables are known. Unresolved is abstention, not a random guess.
    solved=(belief!=0).all(1);p=torch.cat((belief,torch.ones(b,1)),1).gather(1,flat).reshape_as(ix)
    assert bool(((p.prod(-1)==sg).all(1)==solved).all())
    return dict(solved=int(solved.sum()),graphs=b,known=int((belief!=0).sum()),variables=b*n,rounds=len(history),cpu=elapsed,history=history)

def repaired(m,p,target,mode):
    w=m.msg.weight.detach().clone();t=time.process_time();calls=0
    for j in range(K if mode!='base' else 0):
        g=api.grad(m,target[1][j],w);calls+=1
        if mode=='source':g=.5*unit(g)+.5*unit(p['source'])
        d=rank2(g);delta=.4*d;assert abs(float(delta.norm())-.4)<2e-6 and int(torch.linalg.matrix_rank(delta,atol=2e-6,rtol=0))<=2;w=w-delta
    return w,calls,time.process_time()-t

def score_row(m,data,w,mode,gain,seed,trace=False):
    t=time.process_time();z,stats,checks=rollout(m,data,w,mode,gain,seed,trace=False);elapsed=time.process_time()-t
    if trace:
        zz,stats,checks=rollout(m,data,w,mode,gain,seed,trace=True);assert torch.equal(z,zz)
    return dict(**exact(data,z[:,-1]),cpu=elapsed,trace=stats,checks=checks)

def main(roots=8,tune_roots=4):
    torch.set_num_threads(1);torch.set_num_interop_threads(1);t0=time.process_time();tuning=[];rows=[];propagation=[];parity=0;max_parity=0.
    # Tune independently for each repair state and policy on disjoint roots.
    # Controls of adaptive use its selected gain, not independently tuned amplitudes.
    candidate_modes=('fixed','adaptive','late','early','mean_only','direct')
    for i in range(tune_roots):
        seed=3800000+i;m,p,c,targets,_=setup(api,seed)
        for j,target in enumerate(targets[:4]):
            for state in ('base','target','source'):
                w,_,_=repaired(m,p,target,state)
                for mode in candidate_modes:
                    if mode=='direct' and state!='base':continue
                    for gain in GAINS:
                        row=score_row(m,target[2],w,mode,gain,seed+j);tuning.append(dict(seed=seed,target=j,state=state,mode=mode,gain=gain,**row))
        print('tune root',i+1,flush=True,file=sys.stderr)
    chosen={}
    for state in ('base','target','source'):
        for mode in candidate_modes:
            if mode=='direct' and state!='base':continue
            tab=[]
            for gain in GAINS:
                rr=[r for r in tuning if r['state']==state and r['mode']==mode and r['gain']==gain];tab.append((-sum(r['solved'] for r in rr),sum(r['loss'] for r in rr),gain))
            chosen[f'{state}:{mode}']=min(tab)[2]
    print('chosen',chosen,flush=True,file=sys.stderr)
    for i in range(roots):
        seed=3820000+i;m,p,c,targets,_=setup(api,seed)
        for j,target in enumerate(targets):
            for rounds in (10,26):propagation.append(dict(seed=seed,target=j,family=target[0],cap=rounds,**propagate(target[2],rounds)))
            for state in ('base','target','source'):
                w,calls,repair_cpu=repaired(m,p,target,state);gold=m(target[2],T,weight=w);zz,_,_=rollout(m,target[2],w);e=float((gold-zz).abs().max());max_parity=max(max_parity,e);assert torch.equal(gold,zz);parity+=1
                order=list(MODES);random.Random(seed+j).shuffle(order)
                for mode in order:
                    if mode=='direct' and state!='base':continue
                    key='adaptive' if mode in ('adaptive_sham','orthogonal','reverse') else mode
                    gain=chosen.get(f'{state}:{key}',0.);row=score_row(m,target[2],w,mode,gain,seed+10000+j,trace=True)
                    rows.append(dict(seed=seed,target=j,family=target[0],state=state,mode=mode,gain=gain,repair_cpu=repair_cpu,source_cpu=c['source']/M if state=='source' else 0.,target_calls=calls,**row))
        print('eval root',i+1,flush=True,file=sys.stderr)
    means={};paired={};stats={}
    for state in ('base','target','source'):
        for mode in MODES:
            rr=[r for r in rows if r['state']==state and r['mode']==mode]
            if not rr:continue
            key=f'{state}:{mode}';n=len(rr);means[key]=dict(exact=sum(r['solved'] for r in rr)/sum(r['graphs'] for r in rr),acc=sum(r['correct'] for r in rr)/sum(r['unknown'] for r in rr),loss=sum(r['loss'] for r in rr)/n,forward_ms=1000*sum(r['cpu'] for r in rr)/n,charged_ms=1000*sum(r['cpu']+r['repair_cpu']+r['source_cpu'] for r in rr)/n,target_calls=sum(r['target_calls'] for r in rr)/n)
            root_values=[];deltas=[]
            for seed in sorted({r['seed'] for r in rr}):
                a=sum(r['solved'] for r in rr if r['seed']==seed);b=sum(r['solved'] for r in rows if r['seed']==seed and r['state']==state and r['mode']=='clean');ng=sum(r['graphs'] for r in rr if r['seed']==seed);root_values.append(a);deltas.append((a-b)/ng)
            paired[key]=dict(root_counts=root_values,mean=sum(deltas)/len(deltas),wins=sum(d>0 for d in deltas),ties=sum(d==0 for d in deltas),deltas=deltas)
            stats[key]=[{k:sum(r['trace'][j][k] for r in rr)/n for k in rr[0]['trace'][j]} for j in range(T)]
    checks=dict(clean_parity_cases=parity,max_clean_error=max_parity,max_fd_error=max(r['checks']['max_fd_error'] for r in rows),sham_dose_cases=sum(r['checks']['sham_dose_checks'] for r in rows),max_sham_dose_error=max(r['checks']['max_dose_error'] for r in rows))
    return dict(schema='TRMP-GYM-11/v1',scope='exploratory inference-time signed-message gain on engineered GF2 graph model; no native TRMP/BPD',config=dict(tune_roots=tune_roots,roots=roots,tune_seeds=[3800000,3800000+tune_roots-1],eval_seeds=[3820000,3820000+roots-1],gains=GAINS,targets=M,graphs_per_target=48,reserved=[610000,610063]),env=dict(torch=torch.__version__,python=platform.python_version(),threads=1,cpu=time.process_time()-t0,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),chosen=chosen,checks=checks,means=means,paired=paired,pass_means=stats,tuning=tuning,rows=rows,propagation=propagation)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--roots',type=int,default=8);p.add_argument('--tune-roots',type=int,default=4);a=p.parse_args();print(json.dumps(main(a.roots,a.tune_roots),indent=2))
