"""TRN-04: trained structured belief/planning teacher and prospective dose pilot."""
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
from .planning_world import target,oracle
from .transport_native import capture,collect_panel,rows_from_panel
from .transport import save_bank,sha,dump
from .response_controls import archive_raw
from .planning_basis import fit_planning,load_frozen,guard,ARMS,PRIMARY
from .planning_native import panel,NAMES
from tournament.trm_ci.vendor.evalmath_preflight import preflight

D=24;POS=4;SOURCE=1;TARGET=2;SEED=20261247
RADII=(.05,.10,.20,.35,.50)
class Teacher(nn.Module):
    def __init__(self):
        super().__init__();torch.manual_seed(SEED)
        self.embed=nn.Linear(16,D)
        self.read=nn.Identity();self.norm=nn.LayerNorm(D)
        self.q=nn.Linear(D,D,bias=False);self.k=nn.Linear(D,D,bias=False);self.v=nn.Linear(D,D,bias=False);self.o=nn.Linear(D,D,bias=False)
        self.ff=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,48),nn.GELU(),nn.Linear(48,D))
        self.action=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,3))
        self.belief=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,8))
        self.register_buffer("mask",torch.ones(5,5,dtype=torch.bool).triu(1))
    def forward(self,x):
        if isinstance(self.q,TiedComponentLinear):self.q.reset_pass_state()
        h=self.embed(x)
        for _ in range(3):
            h=self.read(h);u=self.norm(h);q=self.q(u);k=self.k(u);v=self.v(u)
            p=((q@k.transpose(-1,-2))/math.sqrt(D)).masked_fill(self.mask,float("-inf")).softmax(-1)
            h=h+self.o(p@v);h=h+self.ff(h)
        h=self.read(h)[:,POS];return self.action(h),self.belief(h)
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def case(root,a,b,hidden_b,stage,permit,split):
    rng=np.random.default_rng(7100000+root)
    goal=int(rng.integers(0,2));cost=int(rng.integers(1,3))
    w=World(f"trn04/{root}",split,a,b,(a^hidden_b,hidden_b,b^hidden_b),permit,cost,2,6,-4)
    y=np.asarray(target(w,stage,goal),dtype=np.float32)
    # Evidence tokens contain exactly the facts visible at that stage. Hidden B
    # appears only after observation. All public payoff variables are present.
    x=np.zeros((5,16),np.float32);x[:,:5]=np.eye(5)
    if stage>=1:x[0,5]=1;x[0,6]=2*a-1
    if stage>=2:x[1,5]=1;x[1,6]=2*b-1
    if stage==3:x[2,5]=1;x[2,6]=2*hidden_b-1
    x[3,7]=2*int(permit)-1;x[3,8]=2*goal-1;x[3,9]=cost/2
    x[3,10:13]=[2/6,1.,-4/6]
    x[:,13:]=rng.normal(size=(1,3)).astype(np.float32)*.2
    # Case IDs record metadata for evaluator only, never model input.
    cid=f"trn04/{root}/E{stage}/{int(permit)}/{a}{b}/{hidden_b if stage==3 else 'u'}"
    m={"root_id":f"trn04/{root}","case_id":cid,"split":split,"stage":stage,"permit":bool(permit),
       "prompt_sha256":hashlib.sha256(x.tobytes()).hexdigest(),"token_ids_sha256":hashlib.sha256(b"struct-vectors-v2"+x.tobytes()).hexdigest()}
    return torch.tensor(x[None]),y,m
def training_cases(n):
    for root in range(n):
        for a in (0,1):
            for b in (0,1):
                for permit in (False,True):
                    for stage in range(4):
                        for z in ((0,1) if stage==3 else (0,)):
                            yield case(root,a,b,z,stage,permit,"teacher_train")
def discovery(start,n,split):
    for root in range(start,start+n):
        a=root%2;z=(root//2)%2
        for stage in (2,3):
            for b in (0,1):yield case(root,a,b,z,stage,True,split)
def pairs(start,n,split,include_same):
    for root in range(start,start+n):
        a=root%2;z=(root//2)%2
        for stage,permit in [(2,True),(3,True)]+([(2,False)] if include_same else []):
            cs=[case(root,a,b,z,stage,permit,split) for b in (0,1)]
            for i in (0,1):yield cs[i],cs[1-i]
def fit_teacher(out):
    model=Teacher();roster=list(training_cases(128))
    x=torch.cat([x for x,_,_ in roster]);y=torch.tensor(np.stack([y for _,y,_ in roster]))
    opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.001);gen=torch.Generator().manual_seed(SEED+1);losses=[]
    model.train()
    for step in range(1400):
        i=torch.randint(len(x),(96,),generator=gen);a,b=model(x[i]);t=y[i]
        loss=-(t[:,8:]*F.log_softmax(a,dim=1)).sum(1).mean()-(t[:,:8]*F.log_softmax(b,dim=1)).sum(1).mean()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step%200==199:losses.append(float(loss.detach()))
    model.eval()
    # Retain clean weight with genuine original wrapper, no behavioral BPD fit.
    model.q=TiedComponentLinear(model.q,12).eval();model.eval()
    torch.save(model.state_dict(),out/"teacher.pt")
    r={"training_roots":128,"training_cases":len(roster),"updates":1400,"loss_log":losses,"parameters":sum(p.numel() for p in model.parameters()),
       "checkpoint_sha256":sha(out/"teacher.pt"),"factor_method":"TiedComponentLinear_SVD_initialization_only"}
    dump(out/"teacher.json",r);return model,r
def competence(model,roster):
    # Evaluate the two native heads independently; preserve action classes.
    with torch.no_grad():
        a,b=model(torch.cat([x for x,_,_ in roster]));p=a.softmax(1).numpy();q=b.softmax(1).numpy()
    y=np.stack([y for _,y,_ in roster]);ok=y[np.arange(len(y)),8+p.argmax(1)]>0
    tv=np.abs(q-y[:,:8]).sum(1)/2
    def stats(idx):
        return {"n":int(idx.sum()),"action_accuracy":float(ok[idx].mean()),"belief_mean_tv":float(tv[idx].mean())} if idx.any() else None
    return {"all":stats(np.ones(len(y),bool)),"by_stage":{str(s):stats(np.array([m["stage"]==s for _,_,m in roster])) for s in range(4)},
            "by_action":{str(j):stats(y[:,8+j]>.999) for j in range(3)}}
def qualified(r):
    return r["all"]["action_accuracy"]>=.9 and r["all"]["belief_mean_tv"]<=.15 and all(x is None or x["action_accuracy"]>=.9 for x in r["by_action"].values())
def build_discovery(out,model,bank,identity,roster,split):
    rows=[];data=[];reports=[];labels={}
    for x,y,m in roster:
        forward=lambda:model(x)[0][0]
        clean=capture(model.q,model.read,forward,position=POS,source_call=SOURCE,target_calls=[TARGET])
        c=max(range(bank["V"].shape[1]),key=lambda j:np.linalg.norm(component_write(clean["input"],bank,j)))
        seed=int.from_bytes(hashlib.sha256(m["case_id"].encode()).digest()[:4],"little")
        p,tr=collect_panel(model.q,model.read,forward,position=POS,source_call=SOURCE,target_calls=[TARGET],component=c,dose=.05,seed=seed,bank=bank,tangent_fraction=.1)
        meta={k:m[k] for k in ("case_id","root_id","split","prompt_sha256","token_ids_sha256")};meta.update(component=c,dose=.05)
        p.update(meta);p.update(archive_raw(out/"raw",f"{split}-{len(reports):04d}.npz",tr));reports.append(p);labels[m["case_id"]]=y.tolist()
        if p["eligible"]:
            rr,dd=rows_from_panel(p,tr,meta);rows.extend(rr);data.extend(dd)
    dump(out/f"{split}-attempts.json",reports);dump(out/f"{split}-labels.json",labels)
    result={"roots":len({m["root_id"] for _,_,m in roster}),"cases":len(roster),"panels":len(reports),"eligible":sum(p["eligible"] for p in reports),
            "forwards":len(roster)+sum(p["native_forwards"] for p in reports)}
    dump(out/f"{split}-coverage.json",result)
    save_bank(out/split,identity,rows,data,reports)
    return result
def summarize(panels):
    roots=sorted({p["root_id"] for p in panels});observed=[p for p in panels if p["eligible"]]
    def effect(p,a,k):return p["arms"][a][k] if p["eligible"] else 0.
    def root_gain(a,k):
        return [float(np.mean([effect(p,a,k) for p in panels if p["root_id"]==r])) for r in roots]
    gain={a:root_gain(a,"donor_action_gain") for a in NAMES}
    scores={a:{"action_gain":float(np.mean(gain[a])),
               "belief_gain":float(np.mean(root_gain(a,"donor_belief_gain"))),
               "donor_flips":sum(p["clean"]["recipient_correct"] and not p["clean"]["donor_correct"] and p["arms"][a]["donor_correct"] for p in observed),
               "recipient_corruptions":sum(p["clean"]["recipient_correct"] and not p["arms"][a]["recipient_correct"] for p in observed),
               "recipient_recoveries":sum(not p["clean"]["recipient_correct"] and p["arms"][a]["recipient_correct"] for p in observed),
               "observed":len(observed),"planned":len(panels)} for a in NAMES}
    return {"n_roots":len(roots),"n_panels":len(panels),"eligible":len(observed),"coverage":len(observed)/len(panels),
            "clean_accuracy":float(np.mean([p["clean"]["recipient_correct"] for p in panels])),
            "donor_accuracy":float(np.mean([p["donor"]["donor_correct"] for p in panels])),
            "mean_common_radius":float(np.mean([p["plan"]["common_l2"]/max(p["plan"]["state_l2"],1e-30) for p in panels])),
            "scores":scores,"root_ids":roots,"root_action_gains":gain,
            "primary_difference":float(np.mean(np.array(gain[PRIMARY[0]])-np.array(gain[PRIMARY[1]]))),
            "forwards":sum(p["native_forwards"] for p in panels)}
def dose_select(summaries):
    # Choose by coverage and full-donor reference, not BPD superiority.
    eligible=[r for r in summaries if r["coverage"]>=.8]
    if not eligible:raise ValueError("no dose meets coverage gate")
    resolved=[r for r in eligible if r["scores"]["full_donor_reference"]["action_gain"]>=.05]
    chosen=min(resolved,key=lambda r:r["radius"]) if resolved else max(eligible,key=lambda r:r["radius"])
    return {"radius":chosen["radius"],"reference_effect_resolved":bool(resolved),
            "rule":"smallest radius >=80% coverage and +.05 full donor action gain; else largest coverage-qualified radius, diagnostic only"}
def run_panels(out,model,roster,axes,radius,namespace,identity,frozen,extra=None):
    results=[]
    for xcase,dcase in roster:
        x,y,m=xcase;dx,dy,dm=dcase
        guard(frozen,m,identity,extra=extra);guard(frozen,dm,identity,extra=extra)
        def forward(t):
            a,b=model(t);return a[0],b[0]
        p,tr=panel(model.read,lambda:forward(x),lambda:forward(dx),position=POS,call=TARGET,axes=axes,radius=radius,recipient_y=y,donor_y=dy)
        p.update(m,donor_case_id=dm["case_id"],donor_prompt_sha256=dm["prompt_sha256"])
        p.update(archive_raw(out/"donor_raw",f"{namespace}-{len(results):04d}.npz",tr));results.append(p)
    dump(out/f"{namespace}-panels.json",results);return results
def run(out):
    torch.set_num_threads(1);out=Path(out);out.mkdir(parents=True,exist_ok=False)
    model,teacher=fit_teacher(out);bank,fd=snapshot_bpd(model.q)
    identity={"model_id":"trained-structured-planning-TRN04","checkpoint_sha256":teacher["checkpoint_sha256"],
        "tokenizer_sha256":digest("structured-vector-v2"),"factor_digest":fd,"factor_source_sha256":sha(Path(__file__).resolve().parents[3]/"mechinterp/bpd/components.py"),
        "adapter_source_sha256":sha(__file__),"source_module":"q","source_call":SOURCE,"target_module":"read","target_calls":[TARGET],"evidence_class":"constructed_attention_fixture"}
    train=list(discovery(2000,16,"train"));cal=list(discovery(2100,8,"calibration"))
    broad=[case(root,root%2,(root//2)%2,(root//4)%2,stage,bool(root%3), "competence") for root in range(1900,1964) for stage in range(4)]
    report={"schema":"bpd-sae/TRN04/v1","teacher":teacher,"training_site_competence":competence(model,train),"calibration_site_competence":competence(model,cal),
        "broad_competence":competence(model,broad),"scientific_winner":None}
    dump(out/"summary.json",report)
    if not all(qualified(report[k]) for k in ("training_site_competence","calibration_site_competence","broad_competence")):
        report["status"]="teacher_competence_failed";dump(out/"summary.json",report)
        print("PLANNING_FIXTURE "+json.dumps(report,sort_keys=True));return report
    report["discovery_train"]=build_discovery(out,model,bank,identity,train,"train")
    report["discovery_calibration"]=build_discovery(out,model,bank,identity,cal,"calibration")
    f=fit_planning(out/"train/manifest.json",out/"calibration/manifest.json",out/"train-labels.json",out/"calibration-labels.json",out/"frozen",target_call=TARGET)
    f,axes=load_frozen(out/"frozen")
    report["probes"]={"train":f["train_probes"],"calibration":f["calibration_probes"],"selection":f["selection"]}
    # Distinct dose-calibration population, never used for basis fitting.
    dose_pairs=list(pairs(2200,8,"dose_calibration",False));summaries=[]
    for radius in RADII:
        ps=run_panels(out,model,dose_pairs,axes,radius,f"dose-{radius:.2f}",identity,f)
        summaries.append(dict(summarize(ps),radius=radius))
    report["dose_calibration"]=summaries
    try:selection=dose_select(summaries)
    except ValueError:
        report["status"]="dose_coverage_failed";dump(out/"summary.json",report)
        print("PLANNING_FIXTURE "+json.dumps(report,sort_keys=True));return report
    extra={k:sorted({c[2][k] for pair in dose_pairs for c in pair}) for k in ("root_id","prompt_sha256","token_ids_sha256")}
    selection.update(frozen_sha256=sha(out/"frozen/frozen.json"),exposure=extra,ladder=list(RADII),source_sha256=sha(__file__))
    dump(out/"dose-freeze.json",selection);report["dose_selection"]=selection
    # Generate evaluation only after both freezes. Same-action absent-permit
    # pairs are a separate collateral-damage diagnostic, not primary roots.
    ev=list(pairs(2300,16,"evaluation",True));ps=run_panels(out,model,ev,axes,selection["radius"],"evaluation",identity,f,extra)
    main=[p for p in ps if not p["same_action"]];null=[p for p in ps if p["same_action"]]
    e=summarize(main);report["evaluation"]=e;report["same_action_control"]=summarize(null)
    report["by_stage"]={str(s):summarize([p for p in main if p["stage"]==s]) for s in (2,3)}
    g=e["root_action_gains"];effect=np.asarray(g[PRIMARY[0]])-g[PRIMARY[1]]
    sham=np.asarray(g["random_residual_0"])-g["random_residual_1"]
    # Differences share clean baseline, hence in [-1,1]. Failed panels
    # contribute zero to both arms. No confirmation population allocated.
    spec={"schema_version":1,"experiment_id":"TRN04-planning-development","independent_unit":"generator context within one trained structured checkpoint",
        "alpha":"0.05","scientific_min_effect":"0.05","target_effect":"0.10","measurement_resolution":"0.000001",
        "sham_quantile":"0.95","sham_confidence":"0.95","planned_comparisons":8,"confirm_units_planned":64,
        "pilot_from_development_only":True,"heldout_sealed":False,"units_independent":True,
        "pilot":[{"unit_id":r,"paired_effect":str(float(v)),"sham_effects":[str(float(s))]} for r,v,s in zip(e["root_ids"],effect,sham)]}
    report["preflight_input"]=spec;report["preflight"]=preflight(spec)
    report["status"]="development_fixture_completed";report["evaluation_panels_sha256"]=sha(out/"evaluation-panels.json")
    report["dose_freeze_sha256"]=sha(out/"dose-freeze.json")
    report["limitations"]="One structured trained model and grammar; SVD-initialized BPD factors. Native full action/ belief heads, not language-model vocabulary or generated endings. Donor patches are research interventions, not lens runtime."
    dump(out/"summary.json",report);print("PLANNING_FIXTURE "+json.dumps(report,sort_keys=True),flush=True);return report
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",required=True);a=p.parse_args();run(a.out)
if __name__=="__main__":main()
