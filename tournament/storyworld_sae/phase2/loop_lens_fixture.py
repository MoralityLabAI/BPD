"""TRN05 structured token teacher and map-conditioned shared lens experiment."""
from __future__ import annotations
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from gym.oracle import World
from gym.atlas_native import snapshot_bpd
from gym.atlas import component_write
from mechinterp.bpd.components import TiedComponentLinear
from .planning_world import oracle,ACTIONS
from .transport_native import capture,collect_panel,rows_from_panel
from .response_controls import archive_raw,audited_bank
from .transport import save_bank,sha,dump,weights
from .loop_lens import ARMS,fit_maps,fit_arm,predict_all
from tournament.trm_ci.vendor.evalmath_preflight import preflight

D=32;POS=4;T=3;VOCAB=13;SEED=20261265
GRAPH=((0,1,2),(0,2,1),(1,0,2))
LABEL_IDS=list(range(3,13));MONITOR_IDS=list(range(3))
BUDGETS=(8,32);LENS_SEEDS=(91,92)
class Teacher(nn.Module):
    def __init__(self):
        super().__init__();torch.manual_seed(SEED)
        self.embed=nn.Linear(20,D);self.read=nn.Identity();self.norm=nn.LayerNorm(D)
        self.q=nn.Linear(D,D,bias=False);self.k=nn.Linear(D,D,bias=False);self.v=nn.Linear(D,D,bias=False);self.o=nn.Linear(D,D,bias=False)
        self.ff=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,64),nn.GELU(),nn.Linear(64,D))
        self.head=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,VOCAB))
        self.register_buffer("mask",torch.ones(5,5,dtype=torch.bool).triu(1))
    def block(self,h):
        u=self.norm(h);q=self.q(u);k=self.k(u);v=self.v(u)
        p=((q@k.transpose(-1,-2))/math.sqrt(D)).masked_fill(self.mask,float("-inf")).softmax(-1)
        h=h+self.o(p@v);return h+self.ff(h)
    def reset(self):
        if isinstance(self.q,TiedComponentLinear):self.q.reset_pass_state()
    def forward(self,x):
        self.reset();h=self.embed(x)
        for _ in range(T):h=self.block(self.read(h))
        return self.head(self.read(h)[:,POS])
    def suffix(self,h,completed):
        self.reset()
        for _ in range(completed,T):h=self.block(h)
        return self.head(h[:,POS])

def case(root,g,a,b,z,stage,permit,query,split):
    rng=np.random.default_rng(6500000+root);goal=int(rng.integers(0,2));cost=int(rng.integers(1,3))
    w=World(f"trn05/{root}",split,a,b,(a^z,z,b^z),permit,cost,2,6,-4)
    exact=oracle(w,stage,goal)
    if len(exact["actions"])!=1:raise ValueError("unique action fixture expected")
    action=ACTIONS.index(exact["actions"][0]);intermediate=3+(a^b) if stage==2 else 5+4*(a^z)+2*z+(b^z)
    # The code is in the order of the printed relay chain. Renaming the
    # variables changes the graph surface while preserving the task algebra.
    order=GRAPH[g];x=np.zeros((5,20),np.float32);x[:,:5]=np.eye(5)
    for row,ij,p in ((0,order[:2],a),(1,order[1:],b)):
        x[row,5+ij[0]]=1;x[row,5+ij[1]]=1;x[row,8]=2*p-1
    x[2,5+order[1]]=1;x[2,9]=int(stage==3)
    if stage==3:x[2,8]=2*z-1
    x[3,5+order[0]]=1;x[3,5+order[2]]=1;x[3,10]=2*int(permit)-1;x[3,11]=2*goal-1;x[3,12]=cost/2
    x[4,13]=2*int(query=="intermediate")-1
    # Position-coded structured inputs, no hidden bit before observation.
    x[:,14:]=rng.normal(size=(1,6)).astype(np.float32)*.2
    cid=f"trn05/{root}/g{g}/E{stage}/{a}{b}/{z if stage==3 else 'u'}/{int(permit)}/{query}"
    meta={"case_id":cid,"root_id":f"trn05/{root}","split":split,"graph":g,"stage":stage,"query":query,
          "action":action,"label":intermediate,"prompt_sha256":hashlib.sha256(x.tobytes()).hexdigest(),
          "token_ids_sha256":hashlib.sha256(b"structured-20-v1"+x.tobytes()).hexdigest()}
    return torch.tensor(x[None]),intermediate if query=="intermediate" else action,meta

def teacher_roster():
    for root in range(64):
        for g in range(3):
            for a in (0,1):
                for b in (0,1):
                    for stage in (2,3):
                        for z in ((0,1) if stage==3 else (0,)):
                            for permit in (False,True):
                                for query in ("action","intermediate"):yield case(root,g,a,b,z,stage,permit,query,"teacher")
def roster(start,n,split,*,held_graph=False,query="action"):
    for r in range(start,start+n):
        g=2 if held_graph else r%2;a=(r//2)%2;z=(r//4)%2;permit=bool(r%3)
        for stage in (2,3):
            for b in (0,1):yield case(r,g,a,b,z,stage,permit,query,split)
def fit_teacher(out):
    model=Teacher();rs=list(teacher_roster());x=torch.cat([t for t,_,_ in rs]);y=torch.tensor([y for _,y,_ in rs])
    opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.001);gen=torch.Generator().manual_seed(SEED+1)
    model.train();losses=[]
    for step in range(2000):
        i=torch.randint(len(x),(96,),generator=gen);opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy(model(x[i]),y[i]);loss.backward();opt.step()
        if step%250==249:losses.append(float(loss.detach()))
    model.eval();model.q=TiedComponentLinear(model.q,12).eval();model.eval()
    torch.save(model.state_dict(),out/"teacher.pt")
    return model,{"training_cases":len(rs),"training_roots":64,"updates":2000,"losses":losses,
        "parameters":sum(p.numel() for p in model.parameters()),"checkpoint_sha256":sha(out/"teacher.pt"),
        "factor_method":"original TiedComponentLinear SVD initialization; no behavioral factor fit"}

def competence(model,rs):
    with torch.no_grad():
        pred=torch.cat([model(torch.cat([x for x,_,_ in rs[j:j+128]])) for j in range(0,len(rs),128)]).argmax(1).numpy()
    y=np.array([y for _,y,_ in rs]);ok=pred==y
    groups={}
    for key in ("graph","stage","query"):
        groups[key]={str(v):{"n":int(idx.sum()),"accuracy":float(ok[idx].mean())}
          for v in sorted({m[key] for _,_,m in rs}) if (idx:=np.array([m[key]==v for _,_,m in rs])).any()}
    groups["action_class"]={str(v):{"n":int(idx.sum()),"accuracy":float(ok[idx].mean())}
          for v in range(3) if (idx:=np.array([m["query"]=="action" and yy==v for _,yy,m in rs])).any()}
    return {"n":len(rs),"correct":int(ok.sum()),"accuracy":float(ok.mean()),"groups":groups}

def clean_capture(model,rs):
    hidden=[];direct=[];suffix=[];labels=[];rows=[];max_parity=0.
    for x,_,m in rs:
        all_states=[]
        def hook(mod,args):all_states.append(args[0].detach().clone())
        handle=model.read.register_forward_pre_hook(hook)
        try:
            with torch.no_grad():end=model(x)[0]
        finally:handle.remove()
        if len(all_states)!=4:raise ValueError("unexpected loop schedule")
        seq=all_states[1:];h=torch.stack([s[0,POS] for s in seq])
        with torch.no_grad():
            c=torch.stack([model.suffix(s,j+1)[0] for j,s in enumerate(seq)])
            l=model.head(h)
        max_parity=max(max_parity,float((c-end).abs().max()))
        hidden.append(h.numpy());direct.append(l.numpy());suffix.append(c.numpy());labels.append(m["label"]);rows.append(m)
    if max_parity>1e-5:raise ValueError("native same-sequence suffix replay failed")
    return {"states":np.stack(hidden),"direct":np.stack(direct),"suffix":np.stack(suffix),"labels":np.array(labels),"rows":rows,"suffix_parity_max_abs":max_parity}

def save_clean(out,name,c):
    p=out/(name+".npz");np.savez_compressed(p,**{k:v for k,v in c.items() if isinstance(v,np.ndarray)})
    dump(out/(name+".json"),{"rows":c["rows"],"arrays_sha256":sha(p),"suffix_parity_max_abs":c["suffix_parity_max_abs"]})
def discovery(out,model,rs,identity):
    bank,_=snapshot_bpd(model.q);rows=[];data=[];reports=[];labels={}
    for x,_,m in rs:
        forward=lambda:model(x)[0]
        clean=capture(model.q,model.read,forward,position=POS,source_call=0,target_calls=[1,2,3])
        c=max(range(bank["V"].shape[1]),key=lambda i:np.linalg.norm(component_write(clean["input"],bank,i)))
        seed=int(m["prompt_sha256"][:8],16)
        p,tr=collect_panel(model.q,model.read,forward,position=POS,source_call=0,target_calls=[1,2,3],component=c,dose=.05,seed=seed,bank=bank,tangent_fraction=.1)
        md={k:m[k] for k in ("case_id","root_id","split","prompt_sha256","token_ids_sha256")};md.update(component=c,dose=.05)
        p.update(md);p.update(archive_raw(out/"raw",f"map-{len(reports):04d}.npz",tr));reports.append(p)
        labels[m["case_id"]]=m["label"]
        if p["eligible"]:
            rr,dd=rows_from_panel(p,tr,md);rows.extend(rr);data.extend(dd)
    dump(out/"map-labels.json",labels);dump(out/"map-attempts.json",reports)
    save_bank(out/"map",identity,rows,data,reports)
    m,a,audit=audited_bank(out/"map/manifest.json")
    return m,a,labels,dict(audit,forwards=len(rs)+sum(p["native_forwards"] for p in reports))

def disjoint(*groups):
    for i,g in enumerate(groups):
        for h in groups[i+1:]:
            for k in ("root_id","prompt_sha256","token_ids_sha256"):
                if {r[k] for r in g}&{r[k] for r in h}:raise ValueError("exposure overlap "+k)

def standardized(x):return (x-x.mean(-1,keepdims=True))/np.maximum(x.std(-1,keepdims=True),1e-12)
def measure(logits,c):
    pred=logits.argmax(-1);y=c["labels"];ok=(pred==y[:,None])
    z=logits-logits.max(-1,keepdims=True);nll=np.log(np.exp(z).sum(-1))-np.take_along_axis(z,np.broadcast_to(y[:,None,None],z.shape[:2]+(1,)),axis=-1)[...,0]
    rootids=sorted({r["root_id"] for r in c["rows"]})
    roots={r:float(ok[[i for i,m in enumerate(c["rows"]) if m["root_id"]==r]].mean()) for r in rootids}
    return {"n_roots":len(roots),"n_cases":len(y),"readouts":int(ok.size),"correct":int(ok.sum()),
        "accuracy":float(np.mean(list(roots.values()))),"nll":float(nll.mean()),"by_visit":ok.mean(0).tolist(),"root_accuracy":roots,
        "by_stage":{str(s):float(ok[[m["stage"]==s for m in c["rows"]]].mean()) for s in (2,3)}}

def run(out):
    torch.set_num_threads(1);out=Path(out);out.mkdir(parents=True,exist_ok=False)
    model,teacher=fit_teacher(out)
    comp=list(roster(1000,24,"competence"))+list(roster(1100,12,"competence",held_graph=True))
    comp+=list(roster(1200,24,"competence",query="intermediate"))+list(roster(1300,12,"competence",held_graph=True,query="intermediate"))
    quality=competence(model,comp);report={"schema":"bpd-sae/TRN05/v1","teacher":teacher,"competence":quality,"scientific_winner":None}
    dump(out/"summary.json",report)
    if quality["accuracy"]<.9 or any(v["accuracy"]<.9 for group in quality["groups"].values() for v in group.values()):
        report["status"]="teacher_competence_failed";dump(out/"summary.json",report);print("LOOP_LENS_FIXTURE "+json.dumps(report,sort_keys=True));return report
    _,fd=snapshot_bpd(model.q)
    identity={"model_id":"trained-structured-token-TRN05","checkpoint_sha256":teacher["checkpoint_sha256"],"tokenizer_sha256":hashlib.sha256(b"structured token coordinates v1").hexdigest(),
        "factor_digest":fd,"factor_source_sha256":sha(Path(__file__).resolve().parents[3]/"mechinterp/bpd/components.py"),"adapter_source_sha256":sha(__file__),
        "source_module":"q","source_call":0,"target_module":"read","target_calls":[1,2,3],"evidence_class":"constructed_attention_fixture"}
    m,a,labels,ma=discovery(out,model,list(roster(2000,24,"train")),identity)
    maps,md=fit_maps(m,a,labels,label_ids=LABEL_IDS,monitor_ids=MONITOR_IDS)
    md.update(audit=ma,map_manifest_sha256=sha(out/"map/manifest.json"),labels_sha256=sha(out/"map-labels.json"))
    (out/"maps").mkdir()
    for arm,sp in maps.items():np.savez_compressed(out/"maps"/(arm+".npz"),**sp)
    md["map_hashes"]={p.name:sha(p) for p in (out/"maps").glob("*.npz")}
    dump(out/"map-freeze.json",md);report["maps"]=md
    fit=clean_capture(model,list(roster(2100,32,"lens_train")));disjoint(m["rows"],fit["rows"]);save_clean(out,"lens-train",fit)
    # Nested incremental training budgets, same labeled map discovery for every
    # arm. All fit the exact same root roster and paired finite-effect bank.
    (out/"lenses").mkdir();fits={}
    for budget in BUDGETS:
        sel=np.arange(budget*4);H=fit["states"][sel];Y=fit["labels"][sel]
        for seed in LENS_SEEDS:
            for arm in ARMS:
                lens,receipt=fit_arm(maps[arm],model.head,H,Y,a["clean"],a["response"],a["head_delta"][:,MONITOR_IDS],
                    monitor_count=len(MONITOR_IDS),steps=240,seed=seed,batch=32)
                key=f"{budget}-{seed}-{arm}"
                # Freeze tensors before evaluation generation; no model/head
                # parameters in the trainable lens checkpoint.
                path=out/"lenses"/(key+".pt");torch.save(lens.state_dict(),path)
                receipt.update(checkpoint_sha256=sha(path),root_ids=sorted({fit["rows"][i]["root_id"] for i in sel}),arm=arm,budget=budget)
                fits[key]=receipt
    dump(out/"fit-freeze.json",fits);report["fit_freeze_sha256"]=sha(out/"fit-freeze.json")
    report["lens_train"]={"roots":32,"cases":len(fit["rows"]),"budgets":list(BUDGETS),"seeds":list(LENS_SEEDS),
        "map_label_roots":24,"fit_count":len(fits),"optimizer_steps":sum(v["steps"] for v in fits.values()),"trainable_parameter_counts":sorted({v["trainable_parameters"] for v in fits.values()})}
    # Fresh contexts and a held-out variable-renaming graph after all fits.
    same=clean_capture(model,list(roster(2300,24,"evaluation")));held=clean_capture(model,list(roster(2400,24,"evaluation",held_graph=True)))
    disjoint(m["rows"],fit["rows"],same["rows"],held["rows"])
    from .loop_lens import SharedLens
    results={};(out/"predictions").mkdir()
    for name,c in (("seen_graphs",same),("heldout_graph",held)):
        save_clean(out,name,c)
        group={"direct":measure(c["direct"],c),"native_suffix":measure(c["suffix"],c),
               "plain_blend":measure(.5*standardized(c["direct"])+.5*standardized(c["suffix"]),c),"trained":{}}
        for key,fr in fits.items():
            lens=SharedLens(maps[fr["arm"]]);lens.load_state_dict(torch.load(out/"lenses"/(key+".pt"),map_location="cpu",weights_only=True));lens.eval()
            logits,radius=predict_all(lens,model.head,c["states"])
            p=out/"predictions"/f"{name}-{key}.npz";np.savez_compressed(p,logits=logits,radius=radius)
            group["trained"][key]=dict(measure(logits,c),mean_radius=float(radius.mean()),max_radius=float(radius.max()),prediction_sha256=sha(p))
        group["averages"]={}
        for budget in BUDGETS:
            group["averages"][str(budget)]={}
            for arm in ARMS:
                rs=[group["trained"][f"{budget}-{seed}-{arm}"] for seed in LENS_SEEDS]
                group["averages"][str(budget)][arm]={"accuracy":float(np.mean([x["accuracy"] for x in rs])),
                    "nll":float(np.mean([x["nll"] for x in rs])),"by_visit":np.mean([x["by_visit"] for x in rs],axis=0).tolist(),
                    "root_accuracy":{r:float(np.mean([x["root_accuracy"][r] for x in rs])) for r in rs[0]["root_accuracy"]}}
        results[name]=group
    report["results"]=results
    # Prespecified primary: low incremental-label budget, heldout graph,
    # joint vs equally supervised random-source descriptor. Seeds and visits
    # are repeated measures, not independent roots. Observational readout
    # planning only, not a claim of causal necessity/sufficiency.
    g=results["heldout_graph"]["averages"]["8"]
    roots=sorted(g["joint_bpd"]["root_accuracy"])
    ef=[g["joint_bpd"]["root_accuracy"][r]-g["joint_random_source"]["root_accuracy"][r] for r in roots]
    sh=[g["random_0"]["root_accuracy"][r]-g["random_1"]["root_accuracy"][r] for r in roots]
    spec={"schema_version":1,"experiment_id":"TRN05-readout-development","independent_unit":"fresh structured context within one teacher and graph grammar",
        "alpha":".05","scientific_min_effect":".05","target_effect":".10","measurement_resolution":".000001","sham_quantile":".95","sham_confidence":".95",
        "planned_comparisons":9,"confirm_units_planned":64,"pilot_from_development_only":True,"heldout_sealed":False,"units_independent":True,
        "pilot":[{"unit_id":r,"paired_effect":str(float(e)),"sham_effects":[str(float(s))]} for r,e,s in zip(roots,ef,sh)]}
    report.update(status="development_fixture_completed",primary_difference=float(np.mean(ef)),primary_root_signs=[sum(e>0 for e in ef),sum(e<0 for e in ef),sum(e==0 for e in ef)],
                  preflight=preflight(spec),preflight_input=spec)
    dump(out/"summary.json",report)
    small={k:v for k,v in report.items() if k!="results"}
    small["results"]={name:{k:v for k,v in g.items() if k not in ("trained",)} for name,g in results.items()}
    print("LOOP_LENS_FIXTURE "+json.dumps(small,sort_keys=True),flush=True);return report

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",required=True);a=p.parse_args();run(a.out)
if __name__=="__main__":main()
