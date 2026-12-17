"""TRN07: separate observation maps from vocabulary-facing actuation.

All trainable lenses read one current activation and a fixed visit address.
Oracle labels and native paired source effects are used only during training.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from .loop_lens import SharedLens,unique_indices
from .constrained_lens import map_specs,aligned_span,param_count
from .readout import basis
from .transport import weights,sha,dump
from .loop_lens_native import head_digest,exposure,guard

RANK=4
PRIMARY=("joint_bpd__learned","joint_random_source__learned")
ARMS=tuple(
    f"{obs}__{mode}" for obs in ("raw","joint_bpd","joint_random_source","clean_supervised","sae")
    for mode in ("head_fixed","learned")
)+tuple(f"{obs}__{mode}" for obs in ("joint_bpd","joint_random_source","pca") for mode in ("own","dense"))+(
    "raw__dense","bpd_native__learned","joint_no_descriptor__learned","joint_shuffled__learned",
    "random_0__learned","random_1__learned")
# Bounded first native flight. The full fixture runs the entire registered roster.
NATIVE_PILOT=("raw__dense","raw__learned","joint_bpd__learned","joint_random_source__learned",
              "clean_supervised__learned","sae__learned","joint_bpd__head_fixed","joint_random_source__head_fixed")
MODES=("own","head_fixed","learned","dense")

def lock():
    p=Path(__file__).parent
    return {n:sha(p/n) for n in ("lens_tournament.py","constrained_lens.py","loop_lens.py",
        "loop_lens_native.py","readout.py","response_controls.py","transport.py","transport_native.py",
        "../gym/sae.py","../gym/analyze.py")}

def token_gradients(head,H,Y,*,device="cpu",head_dtype=torch.float32,batch=8):
    """Actual full-vocabulary negative CE gradient in physical read coordinates.

    Autograd is local to a batch of detached residual vectors. The owner
    provides the frozen native norm/unembedding; no model weights are loaded.
    """
    H=np.asarray(H,dtype=np.float32);Y=np.asarray(Y,dtype=np.int64)
    if H.ndim!=3 or Y.shape!=(len(H),) or not len(H) or not np.isfinite(H).all():raise ValueError("invalid gradient bank")
    head.eval()
    for p in head.parameters():p.requires_grad_(False)
    results=[]
    for t in range(H.shape[1]):
        rows=[]
        for j in range(0,len(H),batch):
            h=torch.tensor(H[j:j+batch,t],device=device,dtype=torch.float32,requires_grad=True)
            y=torch.tensor(Y[j:j+batch],device=device,dtype=torch.long)
            with torch.enable_grad():
                logits=head(h.to(head_dtype)).float()
                if logits.ndim!=2 or logits.shape[0]!=len(h) or not torch.isfinite(logits).all():raise ValueError("native head geometry")
                g=torch.autograd.grad(-F.cross_entropy(logits,y,reduction="sum"),h)[0]
            rows.append(g.detach().cpu().numpy())
        results.append(np.concatenate(rows))
    G=np.stack(results,axis=1)
    if not np.isfinite(G).all():raise ValueError("nonfinite native token gradient")
    return G

def make_maps(head,m,a,E,labels,*,label_ids,monitor_ids,rank=RANK,arms=ARMS,
              device="cpu",head_dtype=torch.float32,batch=8):
    """Same discovery labels and same frozen gradient-output basis for all arms."""
    arms=tuple(arms)
    if len(set(arms))!=len(arms) or not set(arms)<=set(ARMS) or not set(PRIMARY)<=set(arms):raise ValueError("unregistered tournament roster")
    source,report=map_specs(m,a,E,labels,label_ids=label_ids,monitor_ids=monitor_ids,rank=rank)
    idx=unique_indices(m["rows"]);rows=[m["rows"][i] for i in idx]
    Y=np.asarray([labels[r["case_id"]] for r in rows],dtype=np.int64);w=weights(rows)
    H=a["clean"][idx]
    G=token_gradients(head,H,Y,device=device,head_dtype=head_dtype,batch=batch)
    common=aligned_span(np.stack([basis((G[:,t]*np.sqrt(w)[:,None]).T,rank) for t in range(G.shape[1])]))
    specs={}
    for arm in arms:
        obs,mode=arm.split("__")
        src="plain" if obs in ("raw","pca") else obs
        sp={k:v.copy() for k,v in source[src].items()}
        sp["output_origin"]=sp["output_basis"].copy() if mode=="own" else common.copy()
        # Raw uses no causal/PCA features. PCA and the descriptor ablation
        # omit the entire descriptor block instead of adding inert padding.
        specs[arm]=sp
    report.update(arms=list(arms),common_output="train-only root-weighted negative-CE-gradient span",
        common_gradient_rms=float(np.sqrt(np.average(np.mean(G*G,axis=(1,2)),weights=w))),
        common_output_rank=rank,gradient_case_count=len(Y))
    return specs,report

def feature_count(spec,obs):
    T,D=spec["mean"].shape;r=spec["Q"].shape[-1];M=spec["C"].shape[-1]
    return D+T if obs=="raw" else D+r+T if obs in ("pca","joint_no_descriptor") else D+r+M+T

def capacity(spec,arm,monitor_count,target):
    obs,mode=arm.split("__");T,D=spec["mean"].shape;r=spec["Q"].shape[-1]
    I=feature_count(spec,obs);O=D if mode=="dense" else r
    # The ambient tangent chart is projected into the normal complement.
    # Count every stored trainable scalar, including its redundant gauge.
    extra=T*D*r if mode=="learned" else 0
    def count(w):return param_count(w,I,O,monitor_count)+extra
    width=min(range(4,257),key=lambda w:(abs(count(w)-target),w))
    p=count(width);mismatch=abs(p-target)/target
    if mismatch>.02:raise ValueError(f"capacity mismatch: {arm} {p} vs {target}")
    return {"width":width,"parameters":p,"target":target,"relative_mismatch":mismatch,"input_width":I,
        "output_rank":None if mode=="dense" else r,"chart_parameters":extra,
        "chart_local_subspace_dof":T*(D-r)*r if mode=="learned" else 0}

class TournamentLens(SharedLens):
    """Fixed or trainable low-rank output chart, separate from the input map.

    Learned mode uses a per-visit tangent chart at a common supervised origin.
    QR retraction preserves the rank and physical radius. The chart's frozen
    origin is independent of which observation map the arm receives.
    """
    def __init__(self,spec,*,arm,monitor_count,width,radius=2.):
        if arm not in ARMS or not 0<radius<=2 or monitor_count<2:raise ValueError("invalid tournament entrant")
        super().__init__(spec,width=width,radius=radius)
        self.arm=arm;self.obs,self.mode=arm.split("__")
        T,D=self.mean.shape;r=self.Q.shape[-1];self.monitor_count=monitor_count
        B=self.output_origin
        if B.shape!=(T,D,r) or not torch.allclose(B.transpose(1,2)@B,torch.eye(r).expand(T,r,r),atol=2e-5,rtol=2e-5):raise ValueError("orthonormal origin required")
        self.net=nn.Sequential(nn.Linear(feature_count(spec,self.obs),width),nn.GELU())
        self.translate=nn.Linear(width,D if self.mode=="dense" else r)
        self.aux=nn.Linear(width,monitor_count)
        if self.mode=="learned":self.chart=nn.Parameter(torch.zeros_like(B))
        nn.init.zeros_(self.translate.weight);nn.init.zeros_(self.translate.bias)

    def features(self,h,t):
        T,D=self.mean.shape;r=self.Q.shape[-1]
        if self.obs=="raw":
            return torch.cat([(h-self.mean[t])/self.std[t],F.one_hot(t,T).float()],dim=-1)
        f=super().features(h,t)
        if self.obs in ("pca","joint_no_descriptor"):
            return torch.cat([f[:,:D+r],f[:,-T:]],dim=-1)
        return f

    def output_chart(self):
        B=self.output_origin
        if self.mode!="learned":return B
        # No [D,D] complement allocation. Only T*D*r trainable chart entries.
        A=self.chart;V=B+A-B@(B.transpose(1,2)@A)
        Q,R=torch.linalg.qr(V,mode="reduced")
        diag=R.diagonal(dim1=-2,dim2=-1)
        sign=torch.where(diag>=0,torch.ones_like(diag),-torch.ones_like(diag))
        return Q*sign[:,None,:]

    def centered_aux(self,u):
        a=self.aux(u)
        return a-a.mean(-1,keepdim=True)

    def aux_only(self,h,t):
        return self.centered_aux(self.net(self.features(h,t)))

    def forward(self,h,t):
        u=self.net(self.features(h,t));c=self.translate(u)
        d=c if self.mode=="dense" else torch.einsum("bdr,br->bd",self.output_chart()[t],c)
        delta=self.radius*h.norm(dim=-1,keepdim=True)*d/(1.+d.norm(dim=-1,keepdim=True))
        return h+delta,self.centered_aux(u),delta

def fit_arm(spec,head,H,Y,B,R,E,*,arm,monitor_count,width,steps=240,seed=0,batch=32,
            clean_weights=None,causal_weights=None,device="cpu",head_dtype=torch.float32,radius=2.,causal_weight=.05):
    torch.manual_seed(seed)
    lens=TournamentLens(spec,arm=arm,monitor_count=monitor_count,width=width,radius=radius).to(device)
    head.eval()
    for p in head.parameters():p.requires_grad_(False)
    H,B,R,E=[torch.as_tensor(v,dtype=torch.float32) for v in (H,B,R,E)];Y=torch.as_tensor(Y,dtype=torch.long)
    if H.ndim!=3 or B.ndim!=3 or R.shape!=B.shape or B.shape[1:]!=H.shape[1:] or Y.shape!=(len(H),) or E.shape!=(len(B),monitor_count) or not len(H) or not len(B) or not all(torch.isfinite(v).all() for v in (H,B,R,E)):raise ValueError("invalid training arrays")
    if not torch.allclose(E.mean(1),torch.zeros(len(E)),atol=1e-6) or type(steps)is not int or steps<1 or type(batch)is not int or batch<1 or not 0<=causal_weight<=1:raise ValueError("invalid objective/budget")
    def sampling(w,n):
        z=torch.ones(n) if w is None else torch.as_tensor(w,dtype=torch.float32)
        if z.shape!=(n,) or not torch.isfinite(z).all() or (z<=0).any():raise ValueError("invalid root weights")
        return z/z.sum()
    hw=sampling(clean_weights,len(H));bw=sampling(causal_weights,len(B))
    scale=max(float((E.square().mean(1)*bw).sum().sqrt()),1e-5)
    opt=torch.optim.AdamW(lens.parameters(),lr=.003,weight_decay=.001)
    gen=torch.Generator().manual_seed(seed+1919);T=H.shape[1];history=[]
    for step in range(steps):
        i=torch.multinomial(hw,batch,replacement=True,generator=gen);t=torch.randint(T,(batch,),generator=gen)
        h=H[i,t].to(device);tv=t.to(device);y=Y[i].to(device)
        logits,_,delta=lens.logits(h,tv,head,head_dtype)
        ce=F.cross_entropy(logits,y)
        j=torch.multinomial(bw,batch,replacement=True,generator=gen);u=torch.randint(T,(batch,),generator=gen)
        b=B[j,u].to(device);r=R[j,u].to(device);uv=u.to(device)
        causal=F.mse_loss(lens.aux_only(b+r,uv)-lens.aux_only(b,uv),E[j].to(device)/scale)
        loss=ce+causal_weight*causal+.001*(delta.norm(dim=-1)/h.norm(dim=-1).clamp_min(1e-6)).square().mean()
        if not torch.isfinite(loss):raise ValueError("nonfinite tournament objective")
        opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(lens.parameters(),2.);opt.step()
        if step in (0,steps//2-1,steps-1):history.append({"step":step+1,"token_nll":float(ce.detach()),"effect_mse":float(causal.detach())})
    with torch.no_grad():
        Q=lens.output_chart();B0=lens.output_origin
        orth=float((Q.transpose(1,2)@Q-torch.eye(Q.shape[-1],device=Q.device)).abs().max())
        drift=(1-(Q.transpose(1,2)@B0).square().sum((1,2))/Q.shape[-1]).clamp_min(0)
        if orth>3e-5 or not torch.isfinite(Q).all():raise ValueError("invalid trained output chart")
    return lens.eval(),{"arm":arm,"width":width,"steps":steps,"batch":batch,"seed":seed,"radius":radius,
        "trainable_parameters":sum(p.numel() for p in lens.parameters()),"causal_scale":scale,
        "label_cases":len(H),"paired_effect_rows":len(B),"orthogonality_max_abs":orth,
        "output_subspace_drift":drift.detach().cpu().tolist(),"history":history}

def train_suite(head,identity,specs,report,train_states,train_y,train_rows,map_rows,bank,E,out,*,
                monitor_ids,label_ids,budgets,seeds,target_params,steps=240,batch=32,device="cpu",
                head_dtype=torch.float32,provenance=None):
    """Freeze every entrant before evaluation. Incremental budgets count roots."""
    out=Path(out);out.mkdir(parents=True,exist_ok=False);(out/"maps").mkdir();(out/"lenses").mkdir()
    arms=tuple(specs);roots=sorted({r["root_id"] for r in train_rows})
    if len(train_rows)!=len(train_states) or len(train_y)!=len(train_rows) or not budgets or not seeds or len(set(budgets))!=len(budgets) or len(set(seeds))!=len(seeds) or any(type(n)is not int or not 1<=n<=len(roots) for n in budgets):raise ValueError("invalid nested root budget")
    if {r["split"] for r in map_rows}!={"train"} or {r["split"] for r in train_rows}!={"lens_train"}:raise ValueError("training split mismatch")
    guard(train_rows,exposure(map_rows))
    if not set(np.asarray(train_y).tolist())<=set(label_ids):raise ValueError("label outside fixed roster")
    if set(arms)!=set(report["arms"]) or not set(PRIMARY)<=set(arms):raise ValueError("arm roster mismatch")
    cap={arm:capacity(sp,arm,len(monitor_ids),target_params) for arm,sp in specs.items()}
    if cap[PRIMARY[0]]!=cap[PRIMARY[1]]:raise ValueError("primary capacity mismatch")
    for arm,sp in specs.items():np.savez_compressed(out/"maps"/(arm+".npz"),**sp)
    f={"schema":"bpd-sae/TRN07-frozen/v1","complete":False,"identity":identity,"source_lock":lock(),"head_sha256":head_digest(head),
        "arms":list(arms),"budgets":list(budgets),"seeds":list(seeds),"steps":steps,"batch":batch,
        "monitor_ids":list(monitor_ids),"label_ids":list(label_ids),"target_parameters":target_params,"capacity":cap,
        "map_fit":report,"exposure":exposure(map_rows+train_rows),"provenance":provenance or {},
        "maps":{p.name:sha(p) for p in (out/"maps").glob("*.npz")},"fits":{},"scientific_winner":None}
    dump(out/"fit.json",f)
    cw=weights(map_rows)
    for n in budgets:
        selected=set(roots[:n]);idx=np.array([r["root_id"] in selected for r in train_rows])
        if len({r["root_id"] for r,k in zip(train_rows,idx) if k})!=n:raise ValueError("root selection failed")
        tw=weights([r for r,k in zip(train_rows,idx) if k])
        for seed in seeds:
            for arm,sp in specs.items():
                l,receipt=fit_arm(sp,head,train_states[idx],train_y[idx],bank["clean"],bank["response"],E,
                    arm=arm,monitor_count=len(monitor_ids),width=cap[arm]["width"],steps=steps,seed=seed,batch=batch,
                    clean_weights=tw,causal_weights=cw,device=device,head_dtype=head_dtype)
                if receipt["trainable_parameters"]!=cap[arm]["parameters"]:raise ValueError("parameter budget drift")
                key=f"{n}-{seed}-{arm}";p=out/"lenses"/(key+".pt")
                torch.save(l.state_dict(),p)
                f["fits"][key]=dict(receipt,budget=n,root_ids=sorted(selected),checkpoint_sha256=sha(p))
                dump(out/"fit.json",f)
                del l
    if head_digest(head)!=f["head_sha256"]:raise ValueError("native head changed")
    f["complete"]=True;dump(out/"fit.json",f);return f

def load_suite(path,head,identity):
    path=Path(path);f=json.loads((path/"fit.json").read_text())
    if f.get("schema")!="bpd-sae/TRN07-frozen/v1" or not f["complete"] or f["source_lock"]!=lock() or f["identity"]!=identity or head_digest(head)!=f["head_sha256"]:raise ValueError("frozen tournament identity/head/source mismatch")
    expected={f"{b}-{s}-{a}" for b in f["budgets"] for s in f["seeds"] for a in f["arms"]}
    if set(f["fits"])!=expected:raise ValueError("incomplete fit roster")
    return f

def reload_lens(path,f,key,*,device="cpu"):
    path=Path(path);r=f["fits"][key];arm=r["arm"];p=path/"maps"/(arm+".npz");q=path/"lenses"/(key+".pt")
    if sha(p)!=f["maps"][p.name] or sha(q)!=r["checkpoint_sha256"]:raise ValueError("frozen bytes changed")
    with np.load(p,allow_pickle=False) as z:sp={k:z[k] for k in z.files}
    l=TournamentLens(sp,arm=arm,monitor_count=len(f["monitor_ids"]),width=r["width"],radius=r["radius"])
    l.load_state_dict(torch.load(q,map_location="cpu",weights_only=True))
    for k,v in sp.items():
        b=getattr(l,k)
        if not torch.equal(b,torch.as_tensor(v,dtype=b.dtype)):raise ValueError("frozen map buffer changed")
    if sum(p.numel() for p in l.parameters())!=r["trainable_parameters"]:raise ValueError("checkpoint capacity differs")
    return l.to(device).eval()

def readouts(lens,head,H,*,device="cpu",head_dtype=torch.float32,batch=32):
    """Full logits only for the tiny structured fixture; use streaming on Inky."""
    H=torch.as_tensor(H,dtype=torch.float32);out=[];radii=[];leaks=[]
    with torch.no_grad():
        B=lens.output_chart()
        for t in range(H.shape[1]):
            L=[];R=[];S=[]
            for j in range(0,len(H),batch):
                h=H[j:j+batch,t].to(device);v=torch.full((len(h),),t,device=device,dtype=torch.long)
                logits,_,d=lens.logits(h,v,head,head_dtype)
                rest=d-(d@B[t])@B[t].T
                L.append(logits.cpu().numpy());R.append((d.norm(dim=-1)/h.norm(dim=-1).clamp_min(1e-6)).cpu().numpy())
                S.append((rest.norm(dim=-1)/d.norm(dim=-1).clamp_min(1e-6)).cpu().numpy())
            out.append(np.concatenate(L));radii.append(np.concatenate(R));leaks.append(np.concatenate(S))
    o,r,s=[np.stack(x,axis=1) for x in (out,radii,leaks)]
    if not all(np.isfinite(v).all() for v in (o,r,s)) or r.max()>lens.radius+2e-5 or (lens.mode!="dense" and s.max()>3e-5):raise ValueError("span/radius violation")
    return o,r,s

def effects(lens,H,R,scale,*,device="cpu",batch=32):
    H=torch.as_tensor(H,dtype=torch.float32);R=torch.as_tensor(R,dtype=torch.float32);out=[]
    with torch.no_grad():
        for t in range(H.shape[1]):
            rows=[]
            for j in range(0,len(H),batch):
                h=H[j:j+batch,t].to(device);r=R[j:j+batch,t].to(device)
                v=torch.full((len(h),),t,device=device,dtype=torch.long)
                rows.append(((lens.aux_only(h+r,v)-lens.aux_only(h,v))*scale).cpu().numpy())
            out.append(np.concatenate(rows))
    return np.stack(out,axis=1)

def gradient_retention(lens,G,rows):
    """Evaluator-only first-order label-gradient retention; no fitting."""
    with torch.no_grad():Q=lens.output_chart().cpu().numpy().astype(float)
    if lens.mode=="dense":return [1.]*G.shape[1]
    w=weights(rows);G=G.astype(float)
    den=np.average(np.sum(G*G,axis=-1),weights=w,axis=0)
    z=np.einsum("ntd,tdr->ntr",G,Q)
    num=np.average(np.sum(z*z,axis=-1),weights=w,axis=0)
    return [float(n/d) if d>1e-20 else None for n,d in zip(num,den)]
