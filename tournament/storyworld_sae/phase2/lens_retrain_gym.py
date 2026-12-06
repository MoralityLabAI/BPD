"""LENS-CAT-02: exact semantic lens supervision of a shared recurrent adapter.

CI engineering/development gym, one structured permutation library. No LLM,
BPD factor fit, trained native atlas or claim of task-family generalization.
"""
from __future__ import annotations
import argparse,hashlib,itertools,json,math,random,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from .lens_adjoint import replay_adjoint,permutation_consistency,gradient_agreement
from tournament.trm_ci.vendor.evalmath_preflight import preflight

K,D,A,R=8,24,6,4
SEEDS=(71,72,73)
PRETRAIN=144;LENS_STEPS=192;ADAPTER_STEPS=64;BATCH=32
ALPHA=.25;BETA=.10;LENS_BETA=.25
ARMS=("task_only","task_repeat","forward","forward_edge","reverse","reverse_edge","reverse_aligned","reverse_shuffled")
EVAL_SPECS={"retention4":(24,4,7901),"same_depth8":(24,8,7902),"long16":(24,16,7903),"stress24":(24,24,7904)}
PRIMARY=("reverse_edge","task_only")
def dump(p,o):Path(p).write_text(json.dumps(o,indent=2,sort_keys=True,allow_nan=False)+"\n")
def sha(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def library():
    rng=np.random.default_rng(20261206);ps=[]
    while len(ps)<A:
        p=rng.permutation(K);q=np.argsort(p)
        if np.array_equal(p,q) or any(np.array_equal(p,x) or np.array_equal(q,x) for x in ps):continue
        ps.extend([p,q])
    a=np.stack(ps)
    if any(not np.array_equal(a[i^1][a[i]],np.arange(K)) for i in range(A)):raise ValueError("inverse library mismatch")
    return torch.tensor(a,dtype=torch.long)
P=library()
def words(n,depth,seed,used):
    rng=random.Random(seed);out=[]
    if n> A**depth:raise ValueError("impossible roster")
    while len(out)<n:
        w=tuple(rng.randrange(A) for _ in range(depth))
        if w in used:continue
        used.add(w);out.append(w)
    return out
def root_id(w):return hashlib.sha256(bytes(w)).hexdigest()
def data(ws):
    actions=torch.tensor(ws,dtype=torch.long).repeat_interleave(K,0)
    y=torch.arange(K).repeat(len(ws));states=[y]
    for t in range(actions.shape[1]):states.append(P[actions[:,t],states[-1]])
    Y=torch.stack(states,1)
    # Independent scalar reverse verifier: every exact terminal state
    # returns to the correct initial state, through every intermediate.
    for i,w in enumerate(ws):
        for z in range(K):
            v=int(Y[i*K+z,-1])
            for t in range(len(w)-1,-1,-1):
                v=int(P[w[t]^1,v])
                if v!=int(Y[i*K+z,t]):raise ValueError("oracle reverse mismatch")
    return actions,Y
def make_train():
    used=set()
    teacher={d:words(n,d,7000+d,used) for d,n in ((1,6),(2,36),(3,96),(4,128))}
    groups={"teacher":{str(d):w for d,w in teacher.items()},
        "lens8":words(48,8,7101,used),"lens12":words(48,12,7102,used),
        "qual4":words(16,4,7201,used),"qual8":words(24,8,7202,used),
        "cal8":words(12,8,7301,used),"adapter8":words(32,8,7401,used)}
    return groups,used
def freeze(module):
    module.eval()
    for p in module.parameters():p.requires_grad_(False)
    return module
class Teacher(nn.Module):
    def __init__(self,seed):
        super().__init__();torch.manual_seed(seed)
        self.emb=nn.Embedding(K,D);self.W=nn.Parameter(torch.randn(A,D,D)*.12)
        self.bias=nn.Parameter(torch.zeros(A,D));self.head=nn.Linear(D,K)
    def step(self,h,a,adapter=None):
        z=torch.bmm(h[:,None,:],self.W[a])[:,0]+self.bias[a]
        return torch.tanh(z if adapter is None else z+adapter(h,a))
    def run(self,a,y0,adapter=None):
        h=self.emb(y0);states=[h]
        for t in range(a.shape[1]):h=self.step(h,a[:,t],adapter);states.append(h)
        return torch.stack(states,1)
class Lens(nn.Module):
    """Shared bounded translator through the frozen actual teacher head."""
    def __init__(self,seed):
        super().__init__();torch.manual_seed(seed)
        self.net=nn.Sequential(nn.Linear(D,16),nn.GELU(),nn.Linear(16,D))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,h,head):
        d=self.net(h);d=h.norm(dim=-1,keepdim=True)*d/(1+d.norm(dim=-1,keepdim=True))
        return head(h+d)
class Adapter(nn.Module):
    """One A and action-conditioned B bank, reused at every tick."""
    def __init__(self,seed):
        super().__init__();torch.manual_seed(seed)
        self.left=nn.Parameter(torch.randn(D,R)*.08);self.right=nn.Parameter(torch.zeros(A,R,D))
    def forward(self,h,a):return torch.bmm((h@self.left)[:,None,:],self.right[a])[:,0]
def state_digest(model):
    h=hashlib.sha256()
    for k,v in sorted(model.state_dict().items()):
        h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()
def train_teacher(seed,groups):
    m=Teacher(seed);opt=torch.optim.AdamW(m.parameters(),lr=.004,weight_decay=.001)
    gen=torch.Generator().manual_seed(8000+seed)
    ds=[data(groups["teacher"][str(d)]) for d in (1,2,3,4)]
    history=[]
    for u in range(PRETRAIN):
        a,y=ds[u%4];i=torch.randint(len(a),(64,),generator=gen)
        z=m.run(a[i],y[i,0])[:,-1];loss=F.cross_entropy(m.head(z),y[i,-1])
        opt.zero_grad();loss.backward();opt.step()
        if u%24==23:history.append(float(loss.detach()))
    return freeze(m),history
def lens_fit(m,groups,seed,reverse):
    l=Lens(seed+200);opt=torch.optim.AdamW(l.parameters(),lr=.003,weight_decay=.001)
    gen=torch.Generator().manual_seed(seed+300)
    banks=[]
    with torch.no_grad():
        for k in ("lens8","lens12"):
            a,y=data(groups[k]);banks.append((m.run(a,y[:,0]),a,y))
    history=[]
    for u in range(LENS_STEPS):
        h,a,y=banks[u%2];i=torch.randint(len(h),(BATCH,),generator=gen)
        z=l(h[i],m.head);ce=F.cross_entropy(z.reshape(-1,K),y[i].reshape(-1))
        edge=permutation_consistency(z[:,:-1].reshape(-1,K),z[:,1:].reshape(-1,K),P[a[i]].reshape(-1,K))
        loss=ce+(LENS_BETA if reverse else 0)*edge
        opt.zero_grad();loss.backward();opt.step()
        if u in (0,95,191):history.append({"step":u+1,"ce":float(ce.detach()),"edge":float(edge.detach())})
    return freeze(l),history
def score(m,adapter,lenses,ws,*,retain=False):
    a,y=data(ws)
    with torch.no_grad():
        h=m.run(a,y[:,0],adapter);z=m.head(h[:,-1]);ok=z.argmax(-1)==y[:,-1]
        roots=ok.reshape(len(ws),K).float().mean(1)
        loss=F.cross_entropy(z,y[:,-1],reduction="none")
        r={"n_roots":len(ws),"n_cases":len(y),"correct":int(ok.sum()),"accuracy":float(roots.mean()),
           "nll":float(loss.mean()),"root_scores":{root_id(w):float(v) for w,v in zip(ws,roots)},
           "lens":{}}
        arrays={"actions":a.numpy(),"targets":y.numpy(),"final_logits":z.numpy()}
        for name,l in lenses.items():
            q=l(h,m.head);b=q.argmax(-1)==y
            # Exclude initial and final from the intermediate accuracy metric.
            s=b[:,1:-1]
            r["lens"][name]={"intermediate_accuracy":float(s.float().mean()) if s.numel() else None,
              "by_visit":b.float().mean(0).tolist(),"edge_skl":float(permutation_consistency(q[:,:-1].reshape(-1,K),q[:,1:].reshape(-1,K),P[a].reshape(-1,K)))}
            arrays[name+"_lens_logits"]=q.numpy()
    return (r,arrays) if retain else r
def credit(m,lenses,ws,seed):
    a,y=data(ws);ad=Adapter(seed+500);params=tuple(ad.parameters());records=[]
    for i,w in enumerate(ws):
        ar=a[i*K:(i+1)*K];yr=y[i*K:(i+1)*K]
        h=m.run(ar,yr[:,0],ad);task=F.cross_entropy(m.head(h[:,-1]),yr[:,-1])
        gt=torch.autograd.grad(task,params,retain_graph=True)
        sites=[]
        for t in range(1,ar.shape[1]):
            row={}
            for name,l in lenses.items():
                aux=F.cross_entropy(l(h[:,t],m.head),yr[:,t])
                ga=torch.autograd.grad(aux,params,retain_graph=True)
                row[name]=gradient_agreement(gt,ga)
            sites.append(row)
        records.append({"root":root_id(w),"visits":sites})
    mean={name:[float(np.mean([r["visits"][t][name]["cosine"] or 0. for r in records])) for t in range(len(records[0]["visits"]))] for name in lenses}
    v=np.maximum(mean["reverse"],0.);fallback=float(v.sum())<=1e-12
    w=np.ones_like(v)/len(v) if fallback else v/v.sum()
    return w.tolist(),{"by_root":records,"mean_cosine_by_visit":mean,"weights":w.tolist(),
        "fallback_uniform":bool(fallback),"shuffled_weights":w[::-1].tolist(),"scope":"initial shared-adapter calibration; no evaluation-driven gating"}
def objective(m,adapter,lens,a,y,arm,w):
    T=a.shape[1];h0=m.emb(y[:,0]).detach()
    def step(h,t):return m.step(h,a[:,t],adapter)
    def loss(h,t):
        if t==T:
            return F.cross_entropy(m.head(h),y[:,t])+1e-4*(adapter.right.square().mean()+adapter.left.square().mean())
        if lens is None or t==0:return h.sum()*0
        return ALPHA*w[t-1]*F.cross_entropy(lens(h,m.head),y[:,t])
    edge=None
    if arm.endswith("_edge"):
        def edge(h,n,t):return BETA/T*permutation_consistency(lens(h,m.head),lens(n,m.head),P[a[:,t]])
    return h0,step,loss,edge
def fit_adapter(m,lenses,ws,arm,seed,weights,*,steps=ADAPTER_STEPS,checkpoint=None):
    ad=Adapter(seed+500);params=tuple(ad.parameters())
    opt=torch.optim.AdamW(params,lr=.004,weight_decay=.001)
    a,y=data(ws);T=a.shape[1]
    gen=torch.Generator().manual_seed(seed+600+(10000 if arm=="task_repeat" else 0))
    lens=None if arm.startswith("task_") else lenses["forward" if arm.startswith("forward") else "reverse"]
    w=weights if arm=="reverse_aligned" else weights[::-1] if arm=="reverse_shuffled" else [1/(T-1)]*(T-1)
    history=[];parity=None;max_state=0.;max_loss=0.;max_edge=0.;calls=0;slots=0;started=time.perf_counter()
    if type(steps)is not int or steps<1:raise ValueError("invalid training budget")
    if checkpoint is not None:checkpoint(0,ad)
    for u in range(steps):
        i=torch.randint(len(a),(BATCH,),generator=gen);h0,step,loss,edge=objective(m,ad,lens,a[i],y[i],arm,w)
        r=replay_adjoint(step,loss,h0,params,depth=T,interval=3,atol=1e-6,rtol=1e-5,edge_loss=edge)
        if u==0:
            h=h0.detach().requires_grad_(True);z=h;full=loss(z,0)
            for t in range(T):
                n=step(z,t);full=full+loss(n,t+1)
                if edge is not None:full=full+edge(z,n,t)
                z=n
            gs=torch.autograd.grad(full,(h,*params))
            for got,want in zip((r.initial_grad,*r.parameter_grads),gs):torch.testing.assert_close(got,want,atol=2e-5,rtol=2e-4)
            parity={"loss_abs_error":abs(r.loss-float(full.detach())),
                "max_abs_grad_error":max(float((x-y).abs().max()) for x,y in zip((r.initial_grad,*r.parameter_grads),gs)),
                "extra_full_tape_step_calls":T}
        opt.zero_grad()
        for p,g in zip(params,r.parameter_grads):p.grad=g.clone()
        gn=float(nn.utils.clip_grad_norm_(params,1.))
        opt.step()
        if checkpoint is not None:checkpoint(u+1,ad)
        history.append({"step":u+1,"loss":r.loss,"preclip_grad_norm":gn})
        q=r.receipt;calls+=q["total_step_calls"];slots=max(slots,q["peak_retained_state_slots_upper"])
        max_state=max(max_state,q["max_state_replay_error"]);max_loss=max(max_loss,q["max_loss_replay_error"]);max_edge=max(max_edge,q["max_edge_replay_error"])
    return freeze(ad),{"arm":arm,"steps":steps,"trainable_parameters":sum(p.numel() for p in params),
        "label_weights":w,"edge_weight":BETA if edge is not None else 0.,"step_calls":calls,
        "accounted_state_slots":slots,"max_state_replay_error":max_state,"max_local_loss_replay_error":max_loss,
        "max_edge_replay_error":max_edge,"first_step_full_tape_parity":parity,
        "wall_seconds":time.perf_counter()-started,"history":history}
def run(out):
    torch.set_num_threads(1);out=Path(out);out.mkdir(parents=True,exist_ok=False);started=time.perf_counter()
    groups,used=make_train()
    reg={"schema":"LENS-CAT-02-registration/v1","scope":"structured CPU development; one library/grammar; exact semantic tick alignment",
        "library":P.tolist(),"model_seeds":list(SEEDS),"teacher_updates":PRETRAIN,"lens_steps":LENS_STEPS,
        "adapter_steps":ADAPTER_STEPS,"batch":BATCH,"rank":R,"alpha":ALPHA,"beta":BETA,"lens_beta":LENS_BETA,
        "arms":list(ARMS),"primary":{"population":"long16","arm":PRIMARY[0],"control":PRIMARY[1],"effect_floor":.05},
        "eval_specs":EVAL_SPECS,"training_rosters":groups,
        "qualification":"teacher qual4 >=.8 and each frozen lens qual8 intermediate >=.7; all failures retained; CI diagnostics still run",
        "prior_exposure":"teacher budget chosen on separate engineering trials with other seeds/word rosters; no confirmation"}
    dump(out/"registration.json",reg)
    models={};receipts={}
    for seed in SEEDS:
        sd=out/str(seed);sd.mkdir()
        m,th=train_teacher(seed,groups);md=state_digest(m)
        torch.save(m.state_dict(),sd/"teacher.pt")
        lenses={};lh={}
        for name,rev in (("forward",False),("reverse",True)):
            l,h=lens_fit(m,groups,seed,rev);lenses[name]=l;lh[name]={"history":h,"digest":state_digest(l)}
            torch.save(l.state_dict(),sd/(name+"-lens.pt"))
        q4=score(m,None,lenses,groups["qual4"]);q8=score(m,None,lenses,groups["qual8"])
        qualified=q4["accuracy"]>=.8 and all(v["intermediate_accuracy"]>=.7 for v in q8["lens"].values())
        w,cal=credit(m,lenses,groups["cal8"],seed);dump(sd/"credit.json",cal)
        adapters={};fits={}
        for arm in ARMS:
            ad,r=fit_adapter(m,lenses,groups["adapter8"],arm,seed,w)
            p=sd/(arm+".pt");torch.save(ad.state_dict(),p);r["sha256"]=sha(p);fits[arm]=r;adapters[arm]=ad
        if state_digest(m)!=md or any(state_digest(l)!=lh[n]["digest"] for n,l in lenses.items()):raise ValueError("frozen teacher/lens changed")
        receipts[str(seed)]={"teacher_history":th,"teacher_sha256":sha(sd/"teacher.pt"),"teacher_digest":md,
            "lens_fit":lh,"lens_sha256":{n:sha(sd/(n+"-lens.pt")) for n in lenses},"qual4":q4,"qual8":q8,"qualified":qualified,
            "credit":{k:v for k,v in cal.items() if k!="by_root"},"credit_sha256":sha(sd/"credit.json"),"fits":fits}
        models[seed]=(m,lenses,adapters)
    dump(out/"freeze.json",receipts)
    # All models and lenses frozen before evaluation words are generated.
    ev={name:words(n,T,seed,used) for name,(n,T,seed) in EVAL_SPECS.items()};dump(out/"evaluation-rosters.json",ev)
    scores={}
    for seed,(m,lenses,adapters) in models.items():
        ss={}
        for name,ws in ev.items():
            g={}
            for arm,ad in [("base",None),*adapters.items()]:
                r,a=score(m,ad,lenses,ws,retain=True);p=out/str(seed)/(name+"-"+arm+".npz")
                np.savez_compressed(p,**a);r["arrays_sha256"]=sha(p);g[arm]=r
            ss[name]=g
        scores[str(seed)]=ss
    avg={}
    for name,ws in ev.items():
        avg[name]={}
        for arm in ("base",*ARMS):
            v=[scores[str(s)][name][arm] for s in SEEDS]
            avg[name][arm]={"accuracy":float(np.mean([r["accuracy"] for r in v])),"nll":float(np.mean([r["nll"] for r in v])),
              "root_scores":{root_id(w):float(np.mean([r["root_scores"][root_id(w)] for r in v])) for w in ws},
              "forward_lens_accuracy":float(np.mean([r["lens"]["forward"]["intermediate_accuracy"] for r in v])),
              "reverse_lens_accuracy":float(np.mean([r["lens"]["reverse"]["intermediate_accuracy"] for r in v]))}
    g=avg["long16"];roots=sorted(g["task_only"]["root_scores"])
    effects=[g[PRIMARY[0]]["root_scores"][r]-g[PRIMARY[1]]["root_scores"][r] for r in roots]
    sham=[g["task_repeat"]["root_scores"][r]-g["task_only"]["root_scores"][r] for r in roots]
    spec={"schema_version":1,"experiment_id":"LENS-CAT-02-development","independent_unit":"word root; same library and model seeds are nested; independence unverified",
        "alpha":".05","scientific_min_effect":".05","target_effect":".10","measurement_resolution":".000001",
        "sham_quantile":".95","sham_confidence":".95","planned_comparisons":32,"confirm_units_planned":64,
        "pilot_from_development_only":True,"heldout_sealed":False,"units_independent":False,
        "pilot":[{"unit_id":r,"paired_effect":str(float(v)),"sham_effects":[str(float(s))]} for r,v,s in zip(roots,effects,sham)]}
    r={"schema":"LENS-CAT-02-results/v1","registration_sha256":sha(out/"registration.json"),"freeze_sha256":sha(out/"freeze.json"),
        "evaluation_rosters_sha256":sha(out/"evaluation-rosters.json"),"seeds":list(SEEDS),"qualification":{s:v["qualified"] for s,v in receipts.items()},
        "scores":scores,"averages":avg,"primary_difference":float(np.mean(effects)),"primary_root_signs":[sum(v>0 for v in effects),sum(v<0 for v in effects),sum(v==0 for v in effects)],
        "preflight_input":spec,"preflight":preflight(spec),"wall_seconds":time.perf_counter()-started,"scientific_winner":None}
    dump(out/"summary.json",r)
    small={k:v for k,v in r.items() if k not in ("scores","averages","preflight_input")}
    small["averages"]={g:{a:{k:v for k,v in s.items() if k!="root_scores"} for a,s in arms.items()} for g,arms in avg.items()}
    small["training"]={"fits":len(SEEDS)*len(ARMS),"adapter_updates":len(SEEDS)*len(ARMS)*ADAPTER_STEPS,
        "teacher_updates":len(SEEDS)*PRETRAIN,"lens_updates":len(SEEDS)*2*LENS_STEPS,
        "adapter_step_calls":sum(x["step_calls"] for s in receipts.values() for x in s["fits"].values()),
        "max_grad_parity_error":max(x["first_step_full_tape_parity"]["max_abs_grad_error"] for s in receipts.values() for x in s["fits"].values()),
        "max_edge_replay_error":max(x["max_edge_replay_error"] for s in receipts.values() for x in s["fits"].values()),
        "parameters":sorted({x["trainable_parameters"] for s in receipts.values() for x in s["fits"].values()})}
    small["per_seed"]={s:{"qual4":v["qual4"]["accuracy"],"qual8":v["qual8"]["accuracy"],
        "lens_qual8":v["qual8"]["lens"],"credit":v["credit"],
        "long16":{a:q["accuracy"] for a,q in scores[s]["long16"].items()}} for s,v in receipts.items()}
    print("LENS_CAT_RETRAIN "+json.dumps(small,sort_keys=True),flush=True)
    return r
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",required=True);a=p.parse_args();run(a.out)
