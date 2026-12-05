"""BinaryOPD Stage 1: shared stochastic recurrent operator, exact teachers."""
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

N=8
BITS=((np.arange(N)[:,None] >> np.arange(3)) & 1).astype(np.float32)
SPLITS={'train':128,'dev':64,'pilot':128,'confirm':128}
DEPTHS=(1,2,4,8,16)
ARMS=[('kl',1.,'adam','all'),('binary',1.,'adam','all'),
      ('positive',.02,'adam','all'),('ternary',.02,'adam','all'),
      ('random',.02,'adam','all'),('loop_positive',.02,'adam','all'),
      ('kl',1.,'sgd','all'),('binary',1.,'sgd','all'),
      ('positive',.02,'sgd','all'),('positive',.02,'sgd','active'),
      ('random',.02,'sgd','active'),('positive',.05,'adam','all'),
      ('positive',.10,'adam','all'),('positive',.02,'adam','active'),
      ('positive',.02,'sgdmatch','all'),('random',.02,'sgdmatch','all'),
      ('binary',1.,'muon','all'),('positive',.02,'muon','all'),('frozen',0.,'adam','all')]

def worlds():
    rng=np.random.default_rng(20261205)
    splits={k:[] for k in SPLITS}; seen=set()
    for key,count in SPLITS.items():
        for task in (0,1):
            for _ in range(count):
                while True:
                    table=rng.permutation(N) if task==0 else rng.integers(N,size=N)
                    signature=(task,tuple(table.tolist()))
                    if signature not in seen:
                        seen.add(signature); break
                gold=table if task==0 else np.arange(N)^table
                splits[key].append((task,table,gold))
    return splits

def packed(rows):
    task=np.array([x[0] for x in rows]); table=np.stack([x[1] for x in rows]); gold=np.stack([x[2] for x in rows]); b=len(rows)
    # Candidate edge features: source bits, destination bits, supplied row value, task bit.
    x=np.concatenate([np.broadcast_to(BITS[None,:,None,:],(b,N,N,3)),
                      np.broadcast_to(BITS[None,None,:,:],(b,N,N,3)),
                      np.broadcast_to(BITS[table][:,:,None,:],(b,N,N,3)),
                      np.broadcast_to(task[:,None,None,None],(b,N,N,1))],axis=-1)
    return torch.tensor(x,dtype=torch.float32),torch.tensor(gold,dtype=torch.long),torch.tensor(task)

class Policy(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Linear(10,32),nn.Tanh(),nn.Linear(32,32),nn.Tanh(),nn.Linear(32,1))
    def logits(self,x): return self.net(x).squeeze(-1)

def unroll(p,s,d):
    h=F.one_hot(s,N).float(); out=[]
    for _ in range(d):
        h=torch.bmm(h[:,None,:],p).squeeze(1); out.append(h)
    return out

def oracle(g,s,d):
    a=[]
    for _ in range(d):
        s=g.gather(1,s[:,None]).squeeze(1); a.append(s)
    return a

def mask_reward(ell,mode,density,gen,k=None):
    if mode=='kl': return ell.clone()
    if mode=='binary': return ell.sign()
    r=torch.zeros_like(ell)
    if mode=='frozen': return r
    k=max(1,int(np.ceil(density*ell.numel()))) if k is None else min(k,ell.numel())
    if mode in ('positive','loop_positive'):
        ids=torch.where(ell>0)[0]; ids=ids[torch.argsort(ell[ids],descending=True,stable=True)[:k]]
    elif mode=='ternary': ids=torch.argsort(ell.abs(),descending=True,stable=True)[:k]
    elif mode=='random': ids=torch.randperm(len(ell),generator=gen)[:k]
    else: raise ValueError(mode)
    r[ids]=ell[ids].sign(); return r

def sample(p,gen): return torch.multinomial(p.detach().clamp_min(1e-12),1,generator=gen).squeeze(1)

def batch(model,x,g,gen,maskgen,mode,density,b=64,decisions=3):
    ids=torch.randint(len(x),(b,),generator=gen); x,g=x[ids],g[ids]; p=model.logits(x).softmax(-1)
    s=torch.randint(N,(b,),generator=gen); d=int(torch.tensor([1,2,4])[torch.randint(3,(1,),generator=gen)].item())
    logps=[]; ells=[]; final_positions=0
    for _ in range(decisions):
        hs=unroll(p,s,d); targets=oracle(g,s,d)
        # Intermediate samples are local student-policy draws; only final draws advance the rollout.
        levels=range(d) if mode=='loop_positive' else (d-1,)
        for k in levels:
            a=sample(hs[k],gen); lp=hs[k].gather(1,a[:,None]).squeeze(1).clamp_min(1e-12).log()
            q=torch.where(a==targets[k],.9,.1/(N-1)); logps.append(lp); ells.append(q.log()-lp.detach())
            if k==d-1: s=a; final_positions+=b
    logp=torch.cat(logps); ell=torch.cat(ells)
    # Match the number of active reward slots to final-only positive supervision.
    r=mask_reward(ell,mode,density,maskgen,k=int(np.ceil(density*final_positions)) if mode=='loop_positive' else None)
    return logp,r,ell,len(ell),final_positions,d

@torch.no_grad()
def evaluate(model,data,init_model=None):
    x,g,task=data; logits=model.logits(x); p=logits.softmax(-1); starts=torch.arange(N).repeat(len(x)); p=p.repeat_interleave(N,0); gt=g.repeat_interleave(N,0); tt=task.repeat_interleave(N)
    hs=unroll(p,starts,max(DEPTHS)); targets=oracle(gt,starts,max(DEPTHS)); out={}
    for d in DEPTHS:
        h=hs[d-1]; gold=targets[d-1]; q=torch.full_like(h,.1/(N-1)); q.scatter_(1,gold[:,None],.9)
        for t,label in ((0,'pointer'),(1,'xor')):
            sel=tt==t; out[f'{label}_acc_{d}']=float((h.argmax(-1)[sel]==gold[sel]).float().mean())
            out[f'{label}_tv_{d}']=float((h[sel]-q[sel]).abs().sum(-1).mean()/2)
    if init_model is not None:
        # Remove one top singular component of learned logit change at one loop.
        # Column-permuted same-component sham preserves Frobenius norm exactly.
        delta=logits-init_model.logits(x); u,s,vh=torch.linalg.svd(delta,full_matrices=False); component=u[:,:,:1]*s[:,None,:1]*vh[:,:1,:]
        normal=logits.softmax(-1); sham_acc=[]; depth=4
        for k in (0,1,3):
            def acc_with(change):
                edit=(logits-change).softmax(-1).repeat_interleave(N,0); h=F.one_hot(starts,N).float()
                for j in range(depth): h=torch.bmm(h[:,None,:],edit if j==k else p).squeeze(1)
                return float((h.argmax(-1)==targets[depth-1]).float().mean())
            out[f'base_acc4_loop{k+1}']=float((hs[depth-1].argmax(-1)==targets[depth-1]).float().mean())
            out[f'ablate_acc4_loop{k+1}']=acc_with(component)
            out[f'sham_acc4_loop{k+1}']=float(np.mean([acc_with(component.roll(shifts,2)) for shifts in (1,2,3,4,5,6,7)]))
            out[f'ablate_norm_loop{k+1}']=float(component.norm())
    return out

def fit(seed,arm,train,dev,confirm,steps,batchsize):
    mode,density,opt,normalize=arm; torch.manual_seed(seed); model=Policy(); init=Policy(); init.load_state_dict(model.state_dict());
    gen=torch.Generator().manual_seed(seed+1000); maskgen=torch.Generator().manual_seed(seed+2000)
    if opt=='muon':
        optimizers=[torch.optim.Muon([p for p in model.parameters() if p.ndim==2],lr=.01,weight_decay=0.,adjust_lr_fn='match_rms_adamw'),torch.optim.AdamW([p for p in model.parameters() if p.ndim==1],lr=.008,weight_decay=0.)]
    else: optimizers=[torch.optim.AdamW(model.parameters(),lr=.008,weight_decay=0.) if opt=='adam' else torch.optim.SGD(model.parameters(),lr=.3)]
    active=scored=sampled=0; norms=[]; seconds=time.monotonic()
    for _ in range(steps):
        logp,r,ell,n,f,d=batch(model,*train[:2],gen,maskgen,mode,density,b=batchsize)
        a=int(torch.count_nonzero(r)); active+=a; scored+=n; sampled+=f
        if mode=='frozen': continue
        loss=-(logp*r).sum()/max(1,a if normalize=='active' else n)
        if opt=='sgdmatch':
            ref=torch.autograd.grad(-(logp*ell).mean(),tuple(model.parameters()),retain_graph=True)
            ref_norm=torch.sqrt(sum((g*g).sum() for g in ref))
        for optimizer in optimizers: optimizer.zero_grad()
        loss.backward(); norm=torch.sqrt(sum((p.grad**2).sum() for p in model.parameters())); norms.append(float(norm))
        if opt=='sgdmatch' and norm>0:
            for p in model.parameters(): p.grad.mul_(ref_norm/norm)
        for optimizer in optimizers: optimizer.step()
    return dict(seed=seed,mode=mode,density=density,opt=opt,normalize=normalize,active=active,scored=scored,trajectory_positions=sampled,mean_grad_norm=float(np.mean(norms)) if norms else 0.,seconds=time.monotonic()-seconds,dev=evaluate(model,dev),confirm=evaluate(model,confirm,init))

def tests(splits,data):
    sigs=[{(t,tuple(a.tolist())) for t,a,g in rows} for rows in splits.values()]; assert all(not a&b for i,a in enumerate(sigs) for b in sigs[i+1:]); assert sum(map(len,sigs))==896
    for key,(x,g,t) in data.items():
        p=F.one_hot(g,N).float(); starts=torch.zeros(len(x),dtype=torch.long)
        for h,y in zip(unroll(p,starts,8),oracle(g,starts,8)): assert torch.equal(h.argmax(-1),y)
    gen=torch.Generator().manual_seed(0); ell=torch.tensor([3.,-4.,2.,-1.]); assert mask_reward(ell,'positive',.5,gen).tolist()==[1,0,1,0]; assert mask_reward(ell,'ternary',.5,gen).tolist()==[1,-1,0,0]
    model=Policy(); z=model.logits(data['train'][0][:4]); assert z.shape==(4,N,N); assert sum(p.numel() for p in model.parameters())==1441
    return ['disjoint_worlds','exact_unroll','positive_mask','ternary_mask','parameter_count']

def main():
    torch.set_num_threads(1); p=argparse.ArgumentParser(); p.add_argument('--steps',type=int,default=160); p.add_argument('--seeds',type=int,default=3); p.add_argument('--batch',type=int,default=48); p.add_argument('--out',type=Path,default=Path('receipt.json')); p.add_argument('--pilot',action='store_true'); p.add_argument('--seed-start',type=int,default=0); a=p.parse_args()
    sp=worlds(); data={k:packed(v) for k,v in sp.items()}; checks=tests(sp,data); hashes={k:hashlib.sha256(json.dumps([(t,x.tolist(),g.tolist()) for t,x,g in rows],separators=(',',':')).encode()).hexdigest() for k,rows in sp.items()}
    rows=[]
    for seed in range(a.seed_start,a.seed_start+a.seeds):
        for arm in ARMS[:3] if a.pilot else ARMS:
            row=fit(seed,arm,data['train'],data['dev'],data['pilot' if a.pilot else 'confirm'],a.steps,a.batch); rows.append(row); print(seed,arm,row['confirm']['pointer_acc_4'],row['confirm']['xor_acc_4'],round(row['seconds'],2),flush=True)
            a.out.write_text(json.dumps(dict(config=dict(steps=a.steps,seeds=a.seeds,seed_start=a.seed_start,batch=a.batch,params=1441,torch=torch.__version__,split_sizes={k:len(v) for k,v in sp.items()}),split_sha256=hashes,checks=checks,rows=rows),indent=2)+'\n')
if __name__=='__main__': main()
