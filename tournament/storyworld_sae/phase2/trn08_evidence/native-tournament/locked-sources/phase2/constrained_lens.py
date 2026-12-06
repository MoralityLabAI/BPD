"""TRN06: shared single-visit translators restricted to transported spans."""
from __future__ import annotations
import json,zipfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from .loop_lens import SharedLens,fit_maps,onehot,weighted_fit,normal_columns,unique_indices,ARMS as MAP_ARMS
from .readout import basis
from .transport import weights,sha
from .response_controls import audited_bank

ARMS=(*MAP_ARMS,"plain_dense","joint_bpd_dense","joint_random_source_dense")
PRIMARY=("joint_bpd","joint_random_source")
RANK=4

def centered_effect_bank(manifest,monitor_ids):
    """Replay actual logits, not inferred logit changes or oracle effects."""
    m,a,audit=audited_bank(manifest)
    p=Path(manifest);ids=list(monitor_ids)
    if not 2<=len(ids)<=64 or len(set(ids))!=len(ids) or any(type(i)is not int or not 0<=i<a["head_delta"].shape[-1] for i in ids):raise ValueError("invalid monitor roster")
    reports=json.loads((p.parent/"panels.json").read_text())
    effects=[];max_error=0.;raw_rows=[]
    for report in reports:
        name=report["raw_file"]
        if Path(name).name!=name:raise ValueError("invalid raw path")
        ap=p.parent.parent/"raw"/name
        if sha(ap)!=report["raw_sha256"]:raise ValueError("raw panel changed")
        with zipfile.ZipFile(ap) as z:
            if sum(i.file_size for i in z.infolist())>64*1024**2:raise ValueError("panel allocation cap")
        with np.load(ap,allow_pickle=False) as z:
            def logits(arm):
                l=z[arm+"__logits"]
                if l.shape!=(a["head_delta"].shape[-1],) or not np.isfinite(l).all():raise ValueError("complete finite native head required")
                q=l.astype(float)-float(l.max());q=np.exp(q);q/=q.sum()
                err=float(np.max(np.abs(q-z[arm+"__probabilities"])))
                if err>2e-6:raise ValueError("logit/probability parity failed")
                return l.astype(float),err
            l,e=logits("clean");max_error=max(max_error,e)
            for arm in ("component","random"):
                for sign in ("plus","minus"):
                    q,e=logits(arm+"_"+sign);max_error=max(max_error,e)
                    delta=(q-l)[ids];effects.append(delta-delta.mean())
                    raw_rows.append({k:report[k] for k in ("case_id","root_id","split","prompt_sha256","token_ids_sha256","component","dose")}|{"arm":arm,"sign":sign})
            q,e=logits("sham");max_error=max(max_error,e)
            if np.max(abs(q-l))>1e-5:raise ValueError("sham logit parity failed")
    if raw_rows!=m["rows"]:raise ValueError("effect roster mismatch")
    E=np.stack(effects)
    return m,a,E,dict(audit,logit_probability_max_abs=max_error,monitor_ids=ids,
                      effect_rms=float(np.sqrt(np.mean(E*E))),effect_type="native_centered_monitor_logits")

def aligned_span(Q):
    """Orthonormalize, then align visit gauges without changing their spans."""
    Q=np.asarray(Q,dtype=float)
    if Q.ndim!=3 or not np.isfinite(Q).all() or Q.shape[2]>Q.shape[1]:raise ValueError("invalid span")
    r=Q.shape[2];result=[]
    for q in Q:
        b=basis(q,r)
        for j in range(r):
            i=int(np.argmax(np.abs(b[:,j])))
            if b[i,j]<0:b[:,j]*=-1
        if result:
            u,_,vt=np.linalg.svd(b.T@result[0],full_matrices=False);b=b@u@vt
        result.append(b)
    return np.stack(result)

def validated_rosters(label_ids,monitor_ids,vocab_size):
    def normalize(ids,name):
        seq=list(ids)
        if not seq or any(isinstance(i,(bool,np.bool_)) or not isinstance(i,(int,np.integer)) for i in seq):raise ValueError(f"invalid {name} integer roster: {seq}")
        seq=[int(i) for i in seq]
        if len(set(seq))!=len(seq) or min(seq)<0 or max(seq)>=vocab_size:raise ValueError(f"invalid {name} native coordinates: ids={seq}, vocab={vocab_size}")
        return seq
    return normalize(label_ids,"label"),normalize(monitor_ids,"monitor")

def map_specs(meta,a,E,labels,*,label_ids,monitor_ids,rank=RANK,seed=51):
    if set(labels)!={r["case_id"] for r in meta["rows"]}:raise ValueError("label roster mismatch")
    # The native monitor and intermediate rosters are independent, global token
    # sets; neither is required to cover the complete head. Normalize integral
    # scalar types before fitting the compact surrogate coordinate system.
    label_ids,monitor_ids=validated_rosters(label_ids,monitor_ids,a["head_delta"].shape[-1])
    if any(isinstance(v,(bool,np.bool_)) or not isinstance(v,(int,np.integer)) or int(v) not in label_ids for v in labels.values()):raise ValueError("native intermediate label outside roster")
    labels={k:int(v) for k,v in labels.items()}
    E=np.asarray(E,dtype=float)
    if E.shape!=(len(meta["rows"]),len(monitor_ids)) or not np.isfinite(E).all() or not np.allclose(E.mean(1),0.,atol=1e-9):raise ValueError("centered effect bank required")
    if np.sqrt(np.mean(E*E))<=1e-7:raise ValueError("effects below numerical floor")
    # Compact global label/monitor roster; do not duplicate a full-vocab bank.
    M=len(monitor_ids);L=len(label_ids);local={i:M+j for j,i in enumerate(label_ids)}
    compact=np.zeros((len(E),M+L));compact[:,:M]=E
    spec,report=fit_maps(meta,dict(a,head_delta=compact),{k:local[v] for k,v in labels.items()},
        label_ids=list(range(M,M+L)),monitor_ids=list(range(M)),rank=rank,seed=seed)
    idx=unique_indices(meta["rows"]);rows=[meta["rows"][i] for i in idx];w=weights(rows)
    Y=onehot([labels[r["case_id"]] for r in rows],label_ids);Yc=Y-np.average(Y,axis=0,weights=w)
    sp=spec["clean_supervised"];q=[];c=[];zm=[];zs=[]
    for t,h in enumerate(a["clean"][idx].transpose(1,0,2).astype(float)):
        hc=h-sp["mean"][t];Q=basis(hc.T@(w[:,None]*Yc),rank)
        z=hc@Q;mu=np.average(z,axis=0,weights=w);scale=np.maximum(np.sqrt(np.average((z-mu)**2,axis=0,weights=w)),1e-5)
        C=np.concatenate([np.zeros((rank,M)),normal_columns(weighted_fit((z-mu)/scale,Y,w))],axis=1)
        q.append(Q);c.append(C);zm.append(mu);zs.append(scale)
    sp.update(Q=np.stack(q),C=np.stack(c),zmean=np.stack(zm),zstd=np.stack(zs))
    for s in spec.values():s["output_basis"]=aligned_span(s["Q"])
    for name in ("plain","joint_bpd","joint_random_source"):spec[name+"_dense"]={k:v.copy() for k,v in spec[name].items()}
    report.update(label_ids=list(label_ids),monitor_ids=list(monitor_ids),effect_type="native_centered_monitor_logits",
        output_chart="orthonormal_SVD_then_Procrustes",clean_supervised="label_cross_moment",arms=list(ARMS),rank=rank)
    return spec,report

def param_count(width,n_inputs,n_outputs,monitors):
    return width*(n_inputs+1+n_outputs+monitors)+n_outputs+monitors

def capacity(spec,monitor_count,preferred=48):
    T,D=spec["mean"].shape;r=spec["Q"].shape[-1];I=D+r+spec["C"].shape[-1]+T
    pairs=[(w,v,param_count(w,I,r,monitor_count),param_count(v,I,D,monitor_count))
           for w in range(16,97) for v in range(8,97)]
    w,v,p,q=min(pairs,key=lambda x:(abs(x[2]-x[3])/max(x[2],x[3]),abs(x[0]-preferred),x[0],x[1]))
    if abs(p-q)/max(p,q)>.02:raise ValueError("dense capacity not matched")
    return {"span_width":w,"dense_width":v,"span_parameters":p,"dense_parameters":q,
            "relative_mismatch":abs(p-q)/max(p,q),"rank":r}

class RoutedLens(SharedLens):
    """The trainable correction lives in a frozen output span at each visit."""
    def __init__(self,spec,*,monitor_count,width,dense=False,radius=2.):
        super().__init__(spec,width=width,radius=radius)
        T,D=self.mean.shape;r=self.Q.shape[-1]
        self.dense=bool(dense);self.monitor_count=int(monitor_count)
        B=self.output_basis
        if B.shape!=(T,D,r) or not torch.allclose(B.transpose(1,2)@B,torch.eye(r).expand(T,r,r),atol=2e-5,rtol=2e-5):raise ValueError("orthonormal output basis required")
        if not 0<radius<=2 or monitor_count<2:raise ValueError("invalid translation budget")
        self.translate=nn.Linear(width,D if dense else r);self.aux=nn.Linear(width,monitor_count)
        nn.init.zeros_(self.translate.weight);nn.init.zeros_(self.translate.bias)
    def forward(self,h,t):
        u=self.net(self.features(h,t));c=self.translate(u)
        d=c if self.dense else torch.einsum("bdr,br->bd",self.output_basis[t],c)
        delta=self.radius*h.norm(dim=-1,keepdim=True)*d/(1.+d.norm(dim=-1,keepdim=True))
        return h+delta,self.aux(u),delta

def fit_routed(spec,head,H,Y,B,R,E,*,monitor_count,width,dense=False,steps=240,seed=0,batch=32,
               device="cpu",head_dtype=torch.float32,radius=2.,causal_weight=.05):
    torch.manual_seed(seed)
    lens=RoutedLens(spec,monitor_count=monitor_count,width=width,dense=dense,radius=radius).to(device)
    head.eval()
    for p in head.parameters():p.requires_grad_(False)
    H,B,R,E=[torch.as_tensor(v,dtype=torch.float32) for v in (H,B,R,E)]
    Y=torch.as_tensor(Y,dtype=torch.long)
    if H.ndim!=3 or B.ndim!=3 or R.shape!=B.shape or B.shape[1:]!=H.shape[1:] or Y.shape!=(len(H),) or E.shape!=(len(B),monitor_count) or not all(torch.isfinite(v).all() for v in (H,B,R,E)):raise ValueError("invalid training arrays")
    if len(H)<1 or len(B)<1 or type(steps)is not int or steps<1 or type(batch)is not int or batch<1 or not 0<=causal_weight<=1:raise ValueError("invalid optimizer budget")
    T=H.shape[1];scale=max(float(E.square().mean().sqrt()),1e-5)
    opt=torch.optim.AdamW(lens.parameters(),lr=.003,weight_decay=.001)
    rng=torch.Generator().manual_seed(seed+919);history=[]
    for k in range(steps):
        i=torch.randint(len(H),(batch,),generator=rng);t=torch.randint(T,(batch,),generator=rng)
        h=H[i,t].to(device);tv=t.to(device);gold=Y[i].to(device)
        logits,_,delta=lens.logits(h,tv,head,head_dtype);ce=F.cross_entropy(logits,gold)
        j=torch.randint(len(B),(batch,),generator=rng);u=torch.randint(T,(batch,),generator=rng)
        b=B[j,u].to(device);r=R[j,u].to(device);uv=u.to(device)
        _,a0,_=lens(b,uv);_,a1,_=lens(b+r,uv)
        causal=F.mse_loss(a1-a0,E[j].to(device)/scale)
        loss=ce+causal_weight*causal+.001*(delta.norm(dim=-1)/h.norm(dim=-1).clamp_min(1e-6)).square().mean()
        if not torch.isfinite(loss):raise ValueError("nonfinite training objective")
        opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(lens.parameters(),2.);opt.step()
        if k in (0,steps//2-1,steps-1):history.append({"step":k+1,"token_nll":float(ce.detach()),"causal_normalized_mse":float(causal.detach())})
    return lens.eval(),{"width":width,"dense":bool(dense),"radius":radius,"steps":steps,"batch":batch,"seed":seed,
       "trainable_parameters":sum(p.numel() for p in lens.parameters()),"label_cases":len(H),
       "paired_effect_rows":len(B),"causal_scale":scale,"history":history}

def readouts(lens,head,H,*,device="cpu",head_dtype=torch.float32,batch=32):
    H=torch.as_tensor(H,dtype=torch.float32);out=[];radii=[];leak=[]
    with torch.no_grad():
        for v in range(H.shape[1]):
            L=[];R=[];S=[]
            for j in range(0,len(H),batch):
                h=H[j:j+batch,v].to(device);t=torch.full((len(h),),v,dtype=torch.long,device=device)
                logits,_,d=lens.logits(h,t,head,head_dtype)
                B=lens.output_basis[v];res=d-(d@B)@B.T
                L.append(logits.cpu().numpy());R.append((d.norm(dim=1)/h.norm(dim=1).clamp_min(1e-6)).cpu().numpy())
                S.append((res.norm(dim=1)/d.norm(dim=1).clamp_min(1e-6)).cpu().numpy())
            out.append(np.concatenate(L));radii.append(np.concatenate(R));leak.append(np.concatenate(S))
    o,r,s=[np.stack(v,axis=1) for v in (out,radii,leak)]
    if not all(np.isfinite(v).all() for v in (o,r,s)) or r.max()>lens.radius+2e-5 or (not lens.dense and s.max()>3e-5):raise ValueError("radius/span violation")
    return o,r,s

def predict_effect(lens,H,R,scale,*,device="cpu",batch=32):
    H=torch.as_tensor(H,dtype=torch.float32);R=torch.as_tensor(R,dtype=torch.float32);out=[]
    with torch.no_grad():
        for v in range(H.shape[1]):
            rows=[]
            for j in range(0,len(H),batch):
                h=H[j:j+batch,v].to(device);r=R[j:j+batch,v].to(device)
                t=torch.full((len(h),),v,dtype=torch.long,device=device)
                _,a,_=lens(h,t);_,b,_=lens(h+r,t);rows.append(((b-a)*scale).cpu().numpy())
            out.append(np.concatenate(rows))
    return np.stack(out,axis=1)
