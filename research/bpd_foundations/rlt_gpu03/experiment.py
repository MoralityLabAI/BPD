"""Train-only trajectory distillation; native GPU01 teacher and geometry."""
import copy, hashlib, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from research.bpd_foundations.fdn03.causal import roster
from research.bpd_foundations.rlt_gpu01.gym import teacher, rollout, labels, losses, score, digest, sync, REV2, transition

SEEDS=tuple(range(1261901,1261913)); SMOKE=1261999


def unit_tangent(x,d):
    u=F.normalize(x,dim=-1); return F.normalize(d-(d*u).sum(-1,keepdim=True)*u,dim=-1)


def support(target,success):
    eligible=torch.zeros_like(success); perm=torch.arange(len(target),device=target.device)
    for bit in (0,1):
        ids=torch.where((target==bit)&success)[0]
        if len(ids)>=2: eligible[ids]=True; perm[ids]=ids.roll(1)
    return eligible,perm


def choose(loss,success):
    """Prefer joint success; within that set choose minimum final loss, first tie."""
    valid=success|~success.any(0,keepdim=True)
    return loss.masked_fill(~valid,torch.inf).argmin(0)


def alignment(a,x,target,teacher_dir,mask):
    pred=unit_tangent(x,a(x,target)[-1]); truth=unit_tangent(x,teacher_dir)
    err=1-(pred*truth).sum(-1)
    return (err*mask[:,None]).sum()/(mask.sum()*err.shape[1]).clamp_min(1)


def imitation(a,l,target,oracle,shuffled=False):
    mask,perm=oracle['eligible'],oracle['perm']; ix=perm if shuffled else torch.arange(len(l),device=l.device)
    loss=alignment(a,l,target,oracle['q0'][ix],mask)
    if oracle['repeat']:
        q=oracle['q1'].reshape(4,len(l),*l.shape[1:])[:,ix].flatten(0,1)
        t=torch.cat([transition(target,i) for i in range(4)])
        loss=(loss+alignment(a,oracle['L1'],t,q,mask.repeat(4)))/2
    return loss


def fit_oracle(m,h,l,s,tokens,steps,restarts,noise,repeat):
    """Only accepts the training roster. Held-recipient optimization is forbidden."""
    assert len(s)==40
    target=1-s; y=labels(target,tokens); all0=[]; all1=[]; allp=[]; allc=[]; alltrace=[]
    for _ in range(restarts):
        d0=nn.Parameter(noise(l.shape)); d1=nn.Parameter(noise(l.repeat(4,1,1).shape)) if repeat else None
        opt=torch.optim.AdamW([d0,d1] if repeat else [d0],lr=.03,weight_decay=.01); trace=[]
        def direction(x,t,j): return d0 if j==0 else d1
        for _ in range(steps):
            c=losses(rollout(m,h,l,tokens,target,direction,repeat),y); assert torch.isfinite(c).all()
            trace.append(c.detach()); opt.zero_grad(set_to_none=True); c.sum().backward(); opt.step()
        with torch.no_grad():
            p=rollout(m,h,l,tokens,target,direction,repeat); c=losses(p,y); assert torch.isfinite(c).all()
            allp.append(p); allc.append(c); all0.append(d0.detach().clone()); alltrace.append(torch.stack(trace))
            if repeat: all1.append(d1.detach().clone())
    with torch.no_grad():
        ps,cs,ds=torch.stack(allp),torch.stack(allc),torch.stack(all0)
        success=(ps.argmax(-1)==y)[:,:,REV2].all(2); idx=choose(cs,success); rows=torch.arange(len(l),device=l.device)
        d0=ds[idx,rows]; d1=torch.stack(all1)[idx.repeat(4),torch.arange(4*len(l),device=l.device)] if repeat else None
        p,cert,state=rollout(m,h,l,tokens,target,lambda x,t,j:d0 if j==0 else d1,repeat,True)
        torch.testing.assert_close(p,ps[idx,rows],atol=2e-4,rtol=2e-4)
        good=(p.argmax(-1)==y)[:,REV2].all(1); eligible,perm=support(target,good)
        data=dict(repeat=repeat,success=good,eligible=eligible,perm=perm,q0=unit_tangent(l,d0),**state)
        if repeat: data['q1']=unit_tangent(state['L1'],d1)
        raw={k:v.cpu().numpy() for k,v in data.items() if torch.is_tensor(v)}
        raw.update(index=idx.cpu().numpy(),restart_logits=ps.cpu().numpy(),restart_loss=cs.cpu().numpy(),restart_d0=ds.cpu().numpy(),train_loss=torch.stack(alltrace).cpu().numpy(),logits=p.cpu().numpy())
        if repeat: raw['restart_d1']=torch.stack(all1).cpu().numpy()
        return data,raw,dict(success=int(good.sum()),eligible=int(eligible.sum()),certificate=cert)


def parity(m,tokens,rows,lens,device):
    """Engineering check with synthetic supervision on training rows, even if teacher coverage is zero."""
    g=torch.Generator().manual_seed(39); _,l,s=rows; random_d=torch.randn(l.shape,generator=g)
    result={}
    for mode in ('ce','distill'):
        def measure(dev):
            model=copy.deepcopy(m).to(dev); a=copy.deepcopy(lens).to(dev); h,l,s=(x.to(dev) for x in rows); t=tokens.to(dev); q=random_d.to(dev)
            def call():
                a.zero_grad(set_to_none=True); p=rollout(model,h,l,t,1-s,lambda x,y,j:a(x,y)[-1]); cost=losses(p,labels(1-s,t)).mean()
                if mode=='distill': cost=cost+alignment(a,l,1-s,q,torch.ones_like(s,dtype=torch.bool))
                cost.backward(); return p
            sync(dev); start=time.perf_counter(); call(); sync(dev); warm=time.perf_counter()-start; start=time.perf_counter()
            for _ in range(5): p=call()
            sync(dev); return p.detach().cpu(),[x.grad.detach().cpu() for x in a.parameters()],warm,(time.perf_counter()-start)/5
        a,b=measure(torch.device('cpu')),measure(device)
        torch.testing.assert_close(a[0],b[0],atol=2e-4,rtol=2e-4); assert torch.equal(a[0].argmax(-1),b[0].argmax(-1))
        for x,y in zip(a[1],b[1]): torch.testing.assert_close(x,y,atol=2e-4,rtol=2e-4)
        result[mode]=dict(argmax_equal=True,max_logit_error=float((a[0]-b[0]).abs().max()),max_grad_error=max(float((x-y).abs().max()) for x,y in zip(a[1],b[1])),cpu_warm=a[2],device_warm=b[2],cpu_seconds=a[3],device_seconds=b[3])
    return dict(argmax_equal=True,objectives=result)


def row_ids(k):
    return [(int(s),*map(int,w),*([-1]*(3-k))) for s,w in roster(k)]


def run(seed,device,smoke=False):
    m,tokens,tr,dev,base,teacher_loss,history=teacher(seed,8 if smoke else 128); thash=digest(m)
    check=parity(m,tokens,tr,base,device) if smoke else None
    m=m.to(device); tokens=tokens.to(device); th,tl,ts=(x.to(device) for x in tr); base=base.to(device)
    centers=torch.stack([tl[ts==i].mean(0) for i in range(2)]); steps=2 if smoke else 96; restarts=1 if smoke else 4
    tg,tc=labels(ts,tokens),labels(1-ts,tokens); target=1-ts
    with torch.no_grad(): tb=rollout(m,th,tl,tokens,target,None).argmax(-1)==tg
    fits={}; fitted={}; arms={}; hits={}; raw={'teacher_loss_history':np.asarray(history),'train_ids':np.asarray(row_ids(1)+row_ids(2)),'held_ids':np.asarray(row_ids(3))}
    g=torch.Generator().manual_seed(seed+50000)
    def noise(shape): return torch.randn(shape,generator=g).to(device)
    def cool():
        if device.type=='cuda' and not smoke:
            from research.bpd_foundations.rlt_gpu01.thermal import cooldown
            cooldown()
    def lensdir(a): return lambda x,y,j:a(x,y)[-1]
    oracles={}; oracle_meta={}
    for repeat in (False,True):
        suffix='repeat' if repeat else 'once'; cool(); o,archive,meta=fit_oracle(m,th,tl,ts,tokens,steps,restarts,noise,repeat)
        oracles[suffix]=o; oracle_meta[suffix]=meta; raw.update({f'oracle_{suffix}_{k}':v for k,v in archive.items()})
        for mode in ('ce','distill','shuffle'):
            name=mode+'_'+suffix; cool(); a=copy.deepcopy(base); opt=torch.optim.AdamW(a.parameters(),lr=.004,weight_decay=.01); trace=[]; sync(device); start=time.perf_counter()
            for _ in range(steps):
                z,r,n,_=a(tl,target); obs=F.mse_loss(r,tl.flatten(1)/8)+F.mse_loss(z[:,0],(2*ts-1).float())+F.mse_loss(n,centers[target].flatten(1)/8)
                p=rollout(m,th,tl,tokens,target,lensdir(a),repeat); ce=losses(p,tc).mean(); il=imitation(a,tl,target,o,mode=='shuffle') if mode!='ce' else ce.new_zeros(())
                cost=obs+2*ce+il; assert torch.isfinite(cost); trace.append(torch.stack((cost.detach(),obs.detach(),ce.detach(),il.detach())))
                opt.zero_grad(set_to_none=True); cost.backward(); opt.step()
            sync(device); elapsed=time.perf_counter()-start; fitted[name]=a
            with torch.no_grad():
                p=rollout(m,th,tl,tokens,target,lensdir(a),repeat); fits[name]=dict(train=score(p,tg,tc,tb),true_alignment_loss=float(imitation(a,tl,target,o)),shuffled_alignment_loss=float(imitation(a,tl,target,o,True)),weight_sha256=digest(a),seconds=elapsed)
                raw[name+'_train_logits']=p.cpu().numpy(); raw[name+'_train_loss']=torch.stack(trace).cpu().numpy()
    v=nn.Parameter(noise((2,32))); opt=torch.optim.AdamW([v],lr=.004,weight_decay=.01); trace=[]
    def fixed(x,y,j): return (2*y-1).float()[:,None,None]*v
    for _ in range(steps):
        cost=losses(rollout(m,th,tl,tokens,target,fixed),tc).mean(); assert torch.isfinite(cost); trace.append(cost.detach()); opt.zero_grad(set_to_none=True); cost.backward(); opt.step()
    raw['fixed_train_loss']=torch.stack(trace).cpu().numpy(); fits['fixed']=dict(weight_sha256=hashlib.sha256(v.detach().cpu().numpy().tobytes()).hexdigest())
    # Policy fitting is complete. Held rows are used only for ordinary evaluation.
    h,l,s=(x.to(device) for x in dev); gold,cf=labels(s,tokens),labels(1-s,tokens)
    with torch.no_grad(): clean=rollout(m,h,l,tokens,1-s,None).argmax(-1)==gold
    def scalar(x,y,j): return (2*y-1).float()[:,None,None]*(centers[1]-centers[0])
    def evaluate(name,d,repeat=False,target=None):
        with torch.no_grad():
            p,cert,states=rollout(m,h,l,tokens,1-s if target is None else target,d,repeat,True)
            arms[name]=dict(score(p,gold,cf,clean),certificate=cert); hits[name]=(p.argmax(-1)==cf)[:,REV2].all(1).cpu().numpy(); raw[name+'_logits']=p.cpu().numpy()
            raw.update({name+'_'+k:x.cpu().numpy() for k,x in states.items()})
    evaluate('clean',None)
    for name,a in fitted.items(): evaluate(name,lensdir(a),name.endswith('_repeat'))
    evaluate('scalar',scalar); evaluate('fixed',fixed)
    evaluate('wrong_distill_once',lensdir(fitted['distill_once']),False,s); evaluate('wrong_distill_repeat',lensdir(fitted['distill_repeat']),True,s)
    with torch.no_grad():
        o=oracles['once']; eligible=(1-s[:,None]==target[None,:])&o['success'][None,:]
        distances=(l[:,None]-tl[None,:]).flatten(2).norm(dim=-1); idx=distances.masked_fill(~eligible,torch.inf).argmin(1); available=eligible.any(1)
        nn_dir=torch.where(available[:,None,None],o['q0'][idx],scalar(l,1-s,0)); raw['nearest_index']=torch.where(available,idx,-1).cpu().numpy()
    evaluate('nearest_once',lambda x,y,j:nn_dir)
    for j in range(4):
        d=noise(l.shape); evaluate(f'sham{j}',lambda x,y,k:d)
    assert digest(m)==thash
    raw.update({k:x.cpu().numpy() for k,x in dict(H=h,L=l,state=s,tokens=tokens,gold=gold,counterfactual=cf,train_H=th,train_L=tl,train_state=ts,train_gold=tg,train_cf=tc,train_clean_correct=tb).items()})
    a,b=hits['distill_once'],hits['ce_once']; shams=[float(hits[f'sham{j}'].mean()-hits[f'sham{j+1}'].mean()) for j in (0,2)]
    return dict(seed=seed,teacher_sha256=thash,teacher_loss=teacher_loss,initial_lens_sha256=digest(base),parity=check,oracles=oracle_meta,fits=fits,arms=arms,primary=float(a.mean()-b.mean()),shams=shams,sham_minus_clean=[float(hits[f'sham{j}'].mean()-hits['clean'].mean()) for j in range(4)],paired_gain=int((a&~b).sum()),paired_loss=int((~a&b).sum())),raw
