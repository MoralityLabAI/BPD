"""Structured recurring-world training; one native fit, development diagnostics."""
import copy, json
from dataclasses import replace
from statistics import mean
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from headroom import world, digest
from native import Jesta, State, anti_collapse

B, STEPS, L, MODES = 8, 64, 8, 4
TRAIN, DEV = 26123000, 26124000

def batch(seeds, cycles=3):
    worlds=[world(s,modes=MODES,length=L,cycles=cycles) for s in seeds]
    x,u,cue,_=map(np.stack,zip(*worlds))
    obs=np.concatenate((x,cue),axis=-1)
    return torch.tensor(obs,dtype=torch.float32),torch.tensor(u,dtype=torch.float32),[
        digest(*w) for w in worlds]

def clean(x):
    return torch.cat((x[...,:4],torch.zeros_like(x[...,4:])),dim=-1)

class Structured(nn.Module):
    def __init__(self):
        super().__init__()
        self.core=Jesta(obs=12,act=3,latent=16,width=48,rank=8,
                        heads=4,horizons=3,cache=32)
        self.readout=nn.Sequential(nn.Linear(16,48),nn.SiLU(),nn.Linear(48,4))
        self.plan=nn.Linear(9,48)

    def plan_latent(self,out,actions):
        return out["future"]+self.plan(actions.flatten(1)).reshape(len(actions),3,16)

def clone_state(s):
    return State(s.h.clone(),s.w.clone(),[v.clone() for v in s.keys],
        [v.clone() for v in s.features],[v.clone() for v in s.residuals],s.surprise.clone())

def state_tensors(s):
    return [s.h,s.w,s.surprise,*s.keys,*s.features,*s.residuals]

def equal_state(a,b):
    x,y=state_tensors(a),state_tensors(b)
    return len(x)==len(y) and all(torch.equal(v,w) for v,w in zip(x,y))

def imagine(net,obs,actions,s):
    # No observe() or writes to persistent W/cache on speculative paths.
    local=clone_state(s)
    result=[]
    for i in range(actions.shape[1]):
        out=net.core.forecast(obs,actions[:,i],local,route=True)
        physical=net.readout(out["pred"])
        result.append(physical)
        obs=torch.cat((physical,torch.zeros_like(obs[...,4:])),dim=-1)
        local=replace(local,h=out["h"])
    assert torch.equal(local.w,s.w)
    assert all(torch.equal(a,b) for a,b in zip(
        local.keys+local.features+local.residuals,s.keys+s.features+s.residuals))
    return torch.stack(result,dim=1)

def train(net):
    opt=torch.optim.AdamW((p for p in net.parameters() if p.requires_grad),lr=.002)
    history=[]; hashes=[]
    for step in range(STEPS):
        x,u,hs=batch(range(TRAIN+step*B,TRAIN+(step+1)*B))
        hashes.extend(hs)
        s=net.core.initial(B); terms=[]; online=[]
        for t in range(64):
            out=net.core.forecast(x[:,t],u[:,t],s,route=True)
            clean_now=clean(x[:,t]); z0=net.core.encoder(clean_now)
            online.append(z0)
            s,z=net.core.observe(s,out,clean(x[:,t+1]))
            y=x[:,t+1,:4]
            with torch.no_grad():
                e0=(out["p"]-z).square().mean(-1)
                e1=(out["pred"]-z).square().mean(-1)
                benefit=e0/(e0+.05)-e1/(e1+.05)
            term=F.mse_loss(out["p"],z)+F.mse_loss(out["pred"],z)
            term+=F.mse_loss(net.readout(out["p"]),y)+F.mse_loss(net.readout(out["pred"]),y)
            term+=.5*F.mse_loss(net.readout(z0),clean_now[:,:4])
            term+=.1*F.mse_loss(out["utility"],benefit)
            if t%L<=L-3:
                future=net.plan_latent(out,u[:,t:t+3])
                with torch.no_grad():
                    target=net.core.target(clean(x[:,t+1:t+4]))
                term+=.25*F.mse_loss(future,target)
                term+=.5*F.mse_loss(net.readout(future),x[:,t+1:t+4,:4])
            terms.append(term)
        reg,std=anti_collapse(torch.stack(online,dim=1))
        objective=torch.stack(terms).mean()+reg
        opt.zero_grad(set_to_none=True);objective.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all()
                   for p in net.parameters() if p.requires_grad)
        assert all(p.grad is None for p in net.core.target.parameters())
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step();net.core.ema(.97)
        history.append(dict(step=step,objective=objective.item(),latent_std=std.item()))
    return history,hashes

def covariance(z):
    z=z.reshape(-1,z.shape[-1]).double()
    centered=z-z.mean(0); cov=centered.T@centered/(len(z)-1)
    eig=torch.linalg.eigvalsh(cov).clamp_min(0)
    mass=eig/eig.sum().clamp_min(1e-30)
    std=cov.diagonal().clamp_min(0).sqrt()
    return dict(mean_std=std.mean().item(),min_std=std.min().item(),
        below_point1=int((std<.1).sum()),below_point5=int((std<.5).sum()),
        effective_rank=torch.exp(-(mass*mass.clamp_min(1e-30).log()).sum()).item(),
        eigenvalues=eig.tolist())

@torch.no_grad()
def evaluate(net,x,u):
    net.eval(); n=len(x); s=net.core.initial(n)
    err={a:[] for a in ("full","bypass","shuffled","persistence")}
    latent={a:[] for a in ("full","bypass")}
    multi={a:[] for a in ("direct_plan","speculative","persistence")}
    online=[];target=[];checks=[]
    for t in range(u.shape[1]):
        out=net.core.forecast(x[:,t],u[:,t],s,route=True,audit=True)
        y=x[:,t+1,:4]; z=net.core.target(clean(x[:,t+1]))
        wrong=out["p"]
        if s.keys:
            shuffled=replace(s,features=[v.roll(1,0) for v in s.features],
                residuals=[v.roll(1,0) for v in s.residuals])
            wrong=out["p"]+.5*net.core.correction(out["key"],shuffled)
        if t>=MODES*L:
            estimates={"full":net.readout(out["pred"]),"bypass":net.readout(out["p"]),
                "shuffled":net.readout(wrong),"persistence":x[:,t,:4]}
            for a,p in estimates.items():err[a].append((p-y).square().mean(-1))
            latent["full"].append((out["pred"]-z).square().mean(-1))
            latent["bypass"].append((out["p"]-z).square().mean(-1))
            online.append(net.core.encoder(clean(x[:,t])))
            target.append(net.core.target(clean(x[:,t])))
            if t%L<=L-3:
                a=u[:,t:t+3]; truth=x[:,t+1:t+4,:4]
                if not checks:
                    snapshot=clone_state(s)
                    imagined=imagine(net,x[:,t],a,s)
                    alternate=a.clone();alternate[:,1]+=1
                    changed=imagine(net,x[:,t],alternate,s)
                    assert equal_state(s,snapshot)
                    assert not torch.equal(imagined[:,1:],changed[:,1:])
                    checks.extend(["speculative_state_isolated","future_action_changes_rollout"])
                else:imagined=imagine(net,x[:,t],a,s)
                plans={"direct_plan":net.readout(net.plan_latent(out,a)),
                       "speculative":imagined,
                       "persistence":x[:,t,None,:4].expand_as(truth)}
                for k,p in plans.items():multi[k].append((p-truth).square().mean(-1))
        s,_=net.core.observe(s,out,clean(x[:,t+1]))
    E={k:torch.stack(v,dim=1) for k,v in err.items()}
    Z={k:torch.stack(v,dim=1) for k,v in latent.items()}
    M={k:torch.stack(v,dim=1) for k,v in multi.items()}
    early=torch.arange(E["full"].shape[1])%L<2
    rows=[]
    for i in range(n):
        rows.append(dict(seed=DEV+i,physical={k:v[i].mean().item() for k,v in E.items()},
            early={k:v[i,early].mean().item() for k,v in E.items()},
            latent={k:v[i].mean().item() for k,v in Z.items()},
            horizon={k:v[i].mean(0).tolist() for k,v in M.items()}))
    aggregate={k:{a:mean(r[k][a] for r in rows) for a in rows[0][k]}
               for k in ("physical","early","latent")}
    aggregate["horizon"]={k:torch.stack(v,dim=1).mean((0,1)).tolist()
                          for k,v in multi.items()}
    return dict(aggregate=aggregate,rows=rows,online=covariance(torch.stack(online,1)),
                target=covariance(torch.stack(target,1)),checks=checks)

def main():
    torch.set_num_threads(1);torch.manual_seed(261218)
    torch.use_deterministic_algorithms(True)
    net=Structured();init=copy.deepcopy(net)
    history,train_hashes=train(net)
    x,u,dev_hashes=batch(range(DEV,DEV+32))
    result=dict(torch=torch.__version__,numpy=np.__version__,
        trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
        total=sum(p.numel() for p in net.parameters()),history=history,
        train_hashes=train_hashes,dev_hashes=dev_hashes,
        trained=evaluate(net,x,u),untrained=evaluate(init,x,u))
    print(json.dumps(result,sort_keys=True,separators=(",",":")))

if __name__=="__main__":
    main()
