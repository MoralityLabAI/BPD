"""Decision-aligned recurrent lens study; inherited GPU01 geometry and teacher."""
import copy, hashlib, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from research.bpd_foundations.rlt_gpu01.gym import teacher, rollout, labels, score, losses, digest, sync, REV2, RESET2
from research.bpd_foundations.rlt_gpu01.thermal import cooldown

SEEDS=tuple(range(1261801,1261813)); SMOKE=1261899
GAMMA=.25


def margins(p,y):
    target=p.gather(-1,y.unsqueeze(-1)).squeeze(-1)
    other=p.masked_fill(F.one_hot(y,p.shape[-1]).bool(),-torch.inf).max(-1).values
    return (target-other)[:,REV2].min(1).values


def margin_loss(p,y):
    ce=F.cross_entropy(p.transpose(1,2),y,reduction='none')
    return (F.relu(GAMMA-margins(p,y))+ce[:,RESET2].mean(1))/2


def scored(p,gold,cf,clean):
    m=margins(p,cf)
    return dict(score(p,gold,cf,clean),positive_margin=int((m>0).sum()),zero_hinge=int((m>=GAMMA).sum()),near_zero=int((m.abs()<=1e-6).sum()),mean_min_margin=float(m.mean()))


def parity(model,tokens,rows,lens,device):
    result={}
    for name,loss_fn in [('ce',losses),('margin',margin_loss)]:
        def measure(dev):
            m=copy.deepcopy(model).to(dev); a=copy.deepcopy(lens).to(dev); h,l,s=(x.to(dev) for x in rows); t=tokens.to(dev)
            def call():
                a.zero_grad(set_to_none=True); p=rollout(m,h,l,t,1-s,lambda x,y,j:a(x,y)[-1],True)
                loss_fn(p,labels(1-s,t)).mean().backward(); return p
            sync(dev); start=time.perf_counter(); call(); sync(dev); warm=time.perf_counter()-start
            start=time.perf_counter()
            for _ in range(5): p=call()
            sync(dev); return p.detach().cpu(),[q.grad.detach().cpu() for q in a.parameters()],warm,(time.perf_counter()-start)/5
        a,b=measure(torch.device('cpu')),measure(device)
        torch.testing.assert_close(a[0],b[0],atol=2e-4,rtol=2e-4)
        assert torch.equal(a[0].argmax(-1),b[0].argmax(-1))
        for x,y in zip(a[1],b[1]): torch.testing.assert_close(x,y,atol=2e-4,rtol=2e-4)
        result[name]=dict(argmax_equal=True,max_logit_error=float((a[0]-b[0]).abs().max()),max_grad_error=max(float((x-y).abs().max()) for x,y in zip(a[1],b[1])),cpu_warm=a[2],device_warm=b[2],cpu_seconds=a[3],device_seconds=b[3])
    return dict(argmax_equal=True,objectives=result)


def run(seed,device,smoke=False):
    m,tokens,tr,dev,base,teacher_loss,history=teacher(seed,8 if smoke else 128); thash=digest(m)
    check=parity(m,tokens,dev,base,device) if smoke else None
    m=m.to(device); tokens=tokens.to(device); th,tl,ts=(x.to(device) for x in tr); h,l,s=(x.to(device) for x in dev); base=base.to(device)
    centers=torch.stack([tl[ts==i].mean(0) for i in range(2)]); steps=2 if smoke else 96
    tg,tc=labels(ts,tokens),labels(1-ts,tokens); gold,cf=labels(s,tokens),labels(1-s,tokens)
    with torch.no_grad(): tb=rollout(m,th,tl,tokens,1-ts,None).argmax(-1)==tg; clean=rollout(m,h,l,tokens,1-s,None).argmax(-1)==gold
    fits={}; fitted={}; arms={}; hits={}; raw={'teacher_loss_history':np.asarray(history)}
    def lensdir(a): return lambda x,y,j:a(x,y)[-1]
    for kind,fn in [('ce',losses),('margin',margin_loss)]:
        for repeat in (False,True):
            name=kind+('_repeat' if repeat else '_once'); a=copy.deepcopy(base); opt=torch.optim.AdamW(a.parameters(),lr=.004,weight_decay=.01); trace=[]; sync(device); start=time.perf_counter()
            for _ in range(steps):
                z,r,n,_=a(tl,1-ts); obs=F.mse_loss(r,tl.flatten(1)/8)+F.mse_loss(z[:,0],(2*ts-1).float())+F.mse_loss(n,centers[1-ts].flatten(1)/8)
                p=rollout(m,th,tl,tokens,1-ts,lensdir(a),repeat); cost=obs+2*fn(p,tc).mean(); assert torch.isfinite(cost)
                trace.append(torch.stack((cost.detach(),obs.detach(),losses(p,tc).mean().detach(),margin_loss(p,tc).mean().detach())))
                opt.zero_grad(set_to_none=True); cost.backward(); opt.step()
            sync(device); elapsed=time.perf_counter()-start; fitted[name]=a
            with torch.no_grad():
                p=rollout(m,th,tl,tokens,1-ts,lensdir(a),repeat); fits[name]=dict(train=scored(p,tg,tc,tb),ce=float(losses(p,tc).mean()),margin_loss=float(margin_loss(p,tc).mean()),weight_sha256=digest(a),seconds=elapsed)
                raw[name+'_train_loss']=torch.stack(trace).cpu().numpy(); raw[name+'_train_logits']=p.cpu().numpy()
    g=torch.Generator().manual_seed(seed+50000)
    def noise(shape): return torch.randn(shape,generator=g).to(device)
    v=nn.Parameter(noise((2,32))); opt=torch.optim.AdamW([v],lr=.004,weight_decay=.01)
    def fixed(x,y,j): return (2*y-1).float()[:,None,None]*v
    trace=[]
    for _ in range(steps):
        cost=losses(rollout(m,th,tl,tokens,1-ts,fixed),tc).mean(); assert torch.isfinite(cost); trace.append(cost.detach()); opt.zero_grad(set_to_none=True); cost.backward(); opt.step()
    raw['fixed_train_loss']=torch.stack(trace).cpu().numpy(); fits['fixed']=dict(weight_sha256=hashlib.sha256(v.detach().cpu().numpy().tobytes()).hexdigest())
    def scalar(x,y,j): return (2*y-1).float()[:,None,None]*(centers[1]-centers[0])
    def evaluate(name,d,repeat=False,target=None):
        with torch.no_grad():
            p,cert,states=rollout(m,h,l,tokens,1-s if target is None else target,d,repeat,True)
            arms[name]=dict(scored(p,gold,cf,clean),certificate=cert); hits[name]=(p.argmax(-1)==cf)[:,REV2].all(1).cpu().numpy()
            raw[name+'_logits']=p.cpu().numpy()
            for k,x in states.items(): raw[name+'_'+k]=x.cpu().numpy()
    evaluate('clean',None)
    for name,a in fitted.items(): evaluate(name,lensdir(a),name.endswith('_repeat'))
    evaluate('scalar',scalar); evaluate('fixed',fixed); evaluate('wrong_margin_repeat',lensdir(fitted['margin_repeat']),True,s)
    for j in range(4):
        d0=noise(l.shape); d1=noise((4*len(l),*l.shape[1:])); evaluate(f'sham{j}',lambda x,y,k:d0 if k==0 else d1,True)
    for repeat in (False,True):
        if device.type=='cuda' and not smoke:
            cooldown()
        name='priv_repeat' if repeat else 'priv_once'; best=torch.full((len(l),),torch.inf,device=device); sel0=torch.zeros_like(l); sel1=torch.zeros_like(l.repeat(4,1,1)); idx=torch.full((len(l),),-1,device=device,dtype=torch.long); finals=[]; traces=[]; logits=[]
        for j in range(1 if smoke else 4):
            d0=nn.Parameter(noise(l.shape)); d1=nn.Parameter(noise(sel1.shape)) if repeat else None
            opt=torch.optim.AdamW([d0,d1] if repeat else [d0],lr=.03,weight_decay=.01); trace=[]
            def direction(x,y,k): return d0 if k==0 else d1
            for _ in range(steps):
                c=margin_loss(rollout(m,h,l,tokens,1-s,direction,repeat),cf); assert torch.isfinite(c).all(); trace.append(c.detach()); opt.zero_grad(set_to_none=True); c.sum().backward(); opt.step()
            with torch.no_grad():
                p=rollout(m,h,l,tokens,1-s,direction,repeat); c=margin_loss(p,cf); assert torch.isfinite(c).all(); take=c<best
                best=torch.minimum(best,c); sel0=torch.where(take[:,None,None],d0,sel0)
                if repeat: sel1=torch.where(take.repeat(4)[:,None,None],d1,sel1)
                idx=torch.where(take,j,idx); finals.append(c.cpu().numpy()); traces.append(torch.stack(trace).cpu().numpy()); logits.append(p.cpu().numpy())
        evaluate(name,lambda x,y,k:sel0 if k==0 else sel1,repeat)
        raw[name+'_losses']=np.stack(finals); raw[name+'_index']=idx.cpu().numpy(); raw[name+'_train_loss']=np.stack(traces); raw[name+'_restart_logits']=np.stack(logits)
    assert digest(m)==thash
    raw.update({k:x.cpu().numpy() for k,x in dict(H=h,L=l,state=s,tokens=tokens,gold=gold,counterfactual=cf,train_gold=tg,train_cf=tc,train_clean_correct=tb).items()})
    a,b=hits['margin_repeat'],hits['ce_repeat']; shams=[float(hits[f'sham{j}'].mean()-hits[f'sham{j+1}'].mean()) for j in (0,2)]
    return dict(seed=seed,teacher_sha256=thash,teacher_loss=teacher_loss,initial_lens_sha256=digest(base),parity=check,fits=fits,arms=arms,primary=float(a.mean()-b.mean()),shams=shams,sham_minus_clean=[float(hits[f'sham{j}'].mean()-hits['clean'].mean()) for j in range(4)],paired_gain=int((a&~b).sum()),paired_loss=int((~a&b).sum())),raw
