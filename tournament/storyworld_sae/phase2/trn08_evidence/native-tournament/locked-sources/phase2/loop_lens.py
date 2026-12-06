"""TRN05: train shared token translators with frozen visit-specific atlas maps.

The final native head is frozen. Every runtime read uses one hidden vector and
its visit address. Oracle labels and paired native interventions are offline.
"""
from __future__ import annotations
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from gym.sae import fit_sae
from gym.analyze import fit_probe,predict
from .transport import weights,root_average
from .readout import basis,random_basis

ARMS=("plain","clean_supervised","sae","bpd_native","joint_bpd","joint_random_source",
      "joint_no_descriptor","joint_shuffled","random_0","random_1")
RANK=4
def unit_rows(x):
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
def wrms(x,w):
    return max(float(np.sqrt(np.average(np.sum(x*x,axis=-1),weights=w))),1e-12)
def normal_columns(x):
    return x/max(float(np.linalg.norm(x)),1e-12)
def onehot(ids,roster):
    index={v:i for i,v in enumerate(roster)}
    if len(index)!=len(roster) or any(int(y) not in index for y in ids):raise ValueError("label outside frozen training roster")
    return np.eye(len(roster))[np.array([index[int(y)] for y in ids])]
def weighted_fit(x,y,w,ridge=.1):
    return np.linalg.solve(x.T@(w[:,None]*x)+ridge*np.eye(x.shape[1]),x.T@(w[:,None]*y))
def unique_indices(rows):
    seen={};out=[]
    for i,row in enumerate(rows):
        k=row["case_id"]
        if k not in seen:seen[k]=i;out.append(i)
    return np.asarray(out)
def fit_maps(meta,bank,labels,*,label_ids,monitor_ids,rank=RANK,seed=51):
    """Learn all frozen maps using TRAIN-only audited signed response rows.

    label_ids and monitor_ids are fixed global native vocabulary coordinates,
    not per-question answer options. The map descriptor is a low-dimensional
    learned projection of signed finite responses, not a ground-truth label.
    """
    rows=meta["rows"]
    if {r["split"] for r in rows}!={"train"}:raise ValueError("map discovery must be train-only")
    if not 1<=rank<=32 or len(label_ids)>64 or len(monitor_ids)>64 or not monitor_ids or not label_ids or len(set(monitor_ids))!=len(monitor_ids):raise ValueError("invalid fixed map budget")
    if set(labels)!={r["case_id"] for r in rows}:raise ValueError("intermediate label roster mismatch")
    if any(type(i)is not int or not 0<=i<bank["head_delta"].shape[-1] for i in label_ids+monitor_ids):raise ValueError("native token coordinate out of range")
    Y=onehot([labels[r["case_id"]] for r in rows],label_ids)
    H=bank["clean"].astype(float);R=bank["response"].astype(float)
    N=bank["head_delta"][:,monitor_ids].astype(float);idx=unique_indices(rows)
    for i,row in enumerate(rows):
        j=idx[[rows[k]["case_id"] for k in idx].index(row["case_id"])]
        if not np.array_equal(H[i],H[j]):raise ValueError("clean capture changed within case")
    clean=H[idx];y=Y[idx];clean_rows=[rows[i] for i in idx];cw=weights(clean_rows)
    if rank>min(clean.shape[-1],len(label_ids)):raise ValueError("unsupported rank")
    sae,sae_log=fit_sae(clean.reshape(-1,H.shape[-1]),n_features=max(32,2*rank),k=6,steps=250,seed=seed)
    D=H.shape[-1];T=H.shape[1];M=len(monitor_ids)+len(label_ids)
    mean=clean.mean(axis=0);std=np.maximum(clean.std(axis=0),.05)
    specs={arm:{"Q":[],"C":[],"zmean":[],"zstd":[],"sae_ids":[]} for arm in ARMS}
    diagnostics=[]
    for t in range(T):
        h=clean[:,t];hc=h-mean[t];zsae=sae.encode(h);sp=fit_probe(zsae,y,1.)
        rawQ=basis((hc*np.sqrt(cw)[:,None]).T,rank)
        # SAE control uses actual sparse feature values, selected using clean
        # intermediate-label covariance, with identical feature budget.
        rel=(zsae-zsae.mean(0)).T@(cw[:,None]*(y-y.mean(0)))
        sid=np.argsort(-np.linalg.norm(rel,axis=1),kind="stable")[:rank]
        def clean_z(Q,sae_ids=None):
            z=hc@Q if sae_ids is None else zsae[:,sae_ids]
            zm=np.average(z,axis=0,weights=cw)
            zs=np.maximum(np.sqrt(np.average((z-zm)**2,axis=0,weights=cw)),1e-5)
            return (z-zm)/zs,zm,zs
        def store(name,Q,C,zm,zs,ids=None):
            a=specs[name];a["Q"].append(Q);a["C"].append(C);a["zmean"].append(zm);a["zstd"].append(zs)
            a["sae_ids"].append(np.full(rank,-1,dtype=int) if ids is None else ids)
        z,zm,zs=clean_z(rawQ)
        cc=np.concatenate([np.zeros((rank,len(monitor_ids))),normal_columns(weighted_fit(z,y,cw))],axis=1)
        store("plain",rawQ,np.zeros((rank,M)),zm,zs);store("clean_supervised",rawQ,cc,zm,zs)
        sq=sae.physical_decoder[sid].T
        z,zm,zs=clean_z(sq,sid)
        sc=np.concatenate([np.zeros((rank,len(monitor_ids))),normal_columns(weighted_fit(z,y,cw))],axis=1)
        store("sae",sq,sc,zm,zs,sid)
        st={}
        for arm,name in (("component","joint_bpd"),("random","joint_random_source")):
            mask=np.array([r["arm"]==arm for r in rows]);rr=[r for r,k in zip(rows,mask) if k];w=weights(rr)
            response=R[mask,t];native=N[mask]
            decoded=predict(sae.encode(H[mask,t]+response),sp)-predict(sae.encode(H[mask,t]),sp)
            native=native/wrms(native,w);decoded=decoded/wrms(decoded,w)
            U=unit_rows(response)
            # Two semantic blocks can differ in meaning; no assertion that
            # final-action and unspoken-intermediate labels are the same.
            Mjoint=U.T@(w[:,None]*np.concatenate([native,decoded],axis=1))
            Q=basis(Mjoint,rank)
            z,zm,zs=clean_z(Q)
            dz=(response@Q)/zs
            C=np.concatenate([normal_columns(weighted_fit(dz,native,w)),normal_columns(weighted_fit(dz,decoded,w))],axis=1)
            store(name,Q,C,zm,zs)
            if arm=="component":
                # Final native head has only a few active action directions.
                # Native-only control uses physical response SVD for rank
                # support, then fits the native effect descriptor.
                B=basis((response*np.sqrt(w)[:,None]).T,rank)
                _,bm,bs=clean_z(B)
                bc=np.concatenate([normal_columns(weighted_fit((response@B)/bs,native,w)),np.zeros((rank,len(label_ids)))],axis=1)
                store("bpd_native",B,bc,bm,bs)
                store("joint_no_descriptor",Q,np.zeros_like(C),zm,zs)
                store("joint_shuffled",Q,C.copy(),zm,zs)
            st[arm]={"native_rms":wrms(N[mask],w),"semantic_rms":wrms(predict(sae.encode(H[mask,t]+response),sp)-predict(sae.encode(H[mask,t]),sp),w)}
        for j in (0,1):
            Q=random_basis(D,rank,seed+100*t+j)
            z,zm,zs=clean_z(Q)
            C=np.concatenate([np.zeros((rank,len(monitor_ids))),normal_columns(weighted_fit(z,y,cw))],axis=1)
            store(f"random_{j}",Q,C,zm,zs)
        diagnostics.append(st)
    # Shuffle descriptors across physical visits, preserving the basis and
    # descriptor parameter count. This is a fixed negative control.
    specs["joint_shuffled"]["C"]=specs["joint_shuffled"]["C"][1:]+specs["joint_shuffled"]["C"][:1]
    for arm,s in specs.items():
        for k,v in list(s.items()):s[k]=np.stack(v)
        s.update(mean=mean,std=std,sae_mean=sae.mean,sae_scale=np.array(sae.scale),sae_encoder=sae.encoder,
                 sae_bias=sae.encoder_bias,sae_k=np.array(sae.k))
    return specs,{"sae_fit":sae_log,"sae_clean":sae.metrics(clean.reshape(-1,D)),"visits":diagnostics,
                  "map_roots":len({r["root_id"] for r in rows}),"map_cases":len(clean),"map_rows":len(rows),"rank":rank,
                  "label_ids":label_ids,"monitor_ids":monitor_ids}

class SharedLens(nn.Module):
    """A trainable shared translator; frozen per-visit maps are buffers."""
    def __init__(self,spec,*,width=48,radius=2.):
        super().__init__()
        for k,v in spec.items():
            self.register_buffer(k,torch.as_tensor(v,dtype=torch.long if k in ("sae_ids","sae_k") else torch.float32))
        T,D=self.mean.shape;r=self.Q.shape[-1];M=self.C.shape[-1]
        self.radius=float(radius);self.n_visits=T
        self.net=nn.Sequential(nn.Linear(D+r+M+T,width),nn.GELU())
        self.translate=nn.Linear(width,D)
        self.aux=nn.Linear(width,M)  # only first monitor_count used for native effects
        nn.init.zeros_(self.translate.weight);nn.init.zeros_(self.translate.bias)
    def features(self,h,t):
        if h.ndim!=2 or h.shape[-1]!=self.mean.shape[-1] or t.ndim!=1 or len(t)!=len(h):raise ValueError("single-visit batch shape")
        hc=h-self.mean[t]
        z=torch.einsum("bd,bdr->br",hc,self.Q[t])
        # All arms except SAE use linear site-aligned coordinates. The SAE
        # arm uses actual selected sparse codes, with the same rank.
        if int(self.sae_ids[0,0])>=0:
            pre=((h-self.sae_mean)/self.sae_scale)@self.sae_encoder+self.sae_bias
            positive=pre.clamp_min(0)
            val,ind=positive.topk(int(self.sae_k),dim=-1)
            codes=torch.zeros_like(positive).scatter(1,ind,val)
            z=codes.gather(1,self.sae_ids[t])
        z=(z-self.zmean[t])/self.zstd[t]
        descriptor=torch.einsum("br,brm->bm",z,self.C[t])
        return torch.cat([hc/self.std[t],z,descriptor,F.one_hot(t,self.n_visits).float()],dim=-1)
    def forward(self,h,t):
        hidden=self.net(self.features(h,t))
        d=self.translate(hidden);dn=d.norm(dim=-1,keepdim=True)
        delta=self.radius*h.norm(dim=-1,keepdim=True)*d/(1.+dn)
        return h+delta,self.aux(hidden),delta
    def logits(self,h,t,head,head_dtype=torch.float32):
        edited,aux,delta=self(h,t)
        return head(edited.to(head_dtype)).float(),aux,delta

def fit_arm(spec,head,clean,labels,causal_clean,causal_response,causal_effect,*,monitor_count,
            steps=240,seed=0,batch=32,device="cpu",head_dtype=torch.float32,causal_weight=.05):
    """Identical supervised and auxiliary budgets for each arm.

    causal_effect is measured final-head probability change in a fixed global
    monitor roster. No invented oracle effect for perturbed hidden states.
    The aux predictor estimates paired changes, not intermediate labels on edits.
    """
    torch.manual_seed(seed)
    lens=SharedLens(spec).to(device);head.eval()
    for p in head.parameters():p.requires_grad_(False)
    H=torch.as_tensor(clean,dtype=torch.float32);Y=torch.as_tensor(labels,dtype=torch.long)
    B=torch.as_tensor(causal_clean,dtype=torch.float32);R=torch.as_tensor(causal_response,dtype=torch.float32)
    E=torch.as_tensor(causal_effect,dtype=torch.float32)
    if H.ndim!=3 or B.ndim!=3 or R.shape!=B.shape or H.shape[1:]!=B.shape[1:] or E.shape!=(len(B),monitor_count) or Y.shape!=(len(H),):raise ValueError("training bank geometry")
    if not all(torch.isfinite(x).all() for x in (H,B,R,E)):raise ValueError("nonfinite training bank")
    T=H.shape[1]
    # Normalize the small measured effect, but cap the inverse scale to avoid
    # amplifying numerical noise into the optimization objective.
    scale=max(float(E.square().mean().sqrt()),1e-5)
    opt=torch.optim.AdamW(lens.parameters(),lr=.003,weight_decay=.001)
    gen=torch.Generator().manual_seed(seed+919)
    history=[]
    for step in range(steps):
        idx=torch.randint(len(H),(batch,),generator=gen);t=torch.randint(T,(batch,),generator=gen)
        h=H[idx,t].to(device);tv=t.to(device);y=Y[idx].to(device)
        logits,_,delta=lens.logits(h,tv,head,head_dtype)
        token=F.cross_entropy(logits,y)
        j=torch.randint(len(B),(batch,),generator=gen);u=torch.randint(T,(batch,),generator=gen)
        b=B[j,u].to(device);r=R[j,u].to(device);uv=u.to(device);target=E[j].to(device)/scale
        _,a0,_=lens(b,uv);_,a1,_=lens(b+r,uv)
        # The auxiliary head predicts normalized finite probability changes.
        causal=F.mse_loss((a1-a0)[:,:monitor_count],target)
        loss=token+causal_weight*causal+.001*(delta.norm(dim=-1)/h.norm(dim=-1).clamp_min(1e-6)).square().mean()
        opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(lens.parameters(),2.);opt.step()
        if step in (0,steps//2-1,steps-1):history.append({"step":step+1,"token_nll":float(token.detach()),"causal_normalized_mse":float(causal.detach())})
    return lens.eval(),{"steps":steps,"batch":batch,"seed":seed,"trainable_parameters":sum(p.numel() for p in lens.parameters()),
                        "label_cases":len(H),"paired_effect_rows":len(B),"causal_scale":scale,"history":history}
def predict_all(lens,head,states,*,device="cpu",head_dtype=torch.float32,batch=32):
    """Only one activation per individual read; no oracle or multi-visit input."""
    h=torch.as_tensor(states,dtype=torch.float32)
    outputs=[];radii=[]
    with torch.no_grad():
        for t in range(h.shape[1]):
            zz=[];rr=[]
            for j in range(0,len(h),batch):
                v=h[j:j+batch,t].to(device);tt=torch.full((len(v),),t,device=device,dtype=torch.long)
                logits,_,delta=lens.logits(v,tt,head,head_dtype)
                zz.append(logits.cpu().numpy());rr.append((delta.norm(dim=1)/v.norm(dim=1).clamp_min(1e-6)).cpu().numpy())
            outputs.append(np.concatenate(zz));radii.append(np.concatenate(rr))
    return np.stack(outputs,axis=1),np.stack(radii,axis=1)
