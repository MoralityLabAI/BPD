"""Trained structured Relay Audit parity fixture. One checkpoint, one grammar."""
from __future__ import annotations
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from gym.oracle import World,posterior_oracle
from gym.atlas_native import snapshot_bpd
from gym.atlas import component_write
from mechinterp.bpd.components import TiedComponentLinear
from .transport_native import capture,collect_panel,rows_from_panel
from .transport import save_bank,sha,dump
from .response_controls import archive_raw
from .semantic_basis import fit_semantic,load_frozen,guard_case,ARMS,PRIMARY
from .semantic_native import donor_panel
from tournament.trm_ci.vendor.evalmath_preflight import preflight

D=16;POSITION=3;SOURCE_CALL=1;TARGET_CALL=2
SEED=20261213

class Teacher(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(SEED)
        self.embed=nn.Linear(12,D)
        self.read=nn.Identity()
        self.norm=nn.LayerNorm(D)
        self.q=nn.Linear(D,D,bias=False);self.k=nn.Linear(D,D,bias=False);self.v=nn.Linear(D,D,bias=False);self.o=nn.Linear(D,D,bias=False)
        self.ff=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,32),nn.GELU(),nn.Linear(32,D))
        self.head=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,2))
        self.register_buffer("mask",torch.ones(4,4,dtype=torch.bool).triu(1))
    def forward(self,x):
        if isinstance(self.q,TiedComponentLinear):self.q.reset_pass_state()
        h=self.embed(x)
        for _ in range(3):
            h=self.read(h);u=self.norm(h)
            q=self.q(u);k=self.k(u);v=self.v(u)
            p=((q@k.transpose(-1,-2))/math.sqrt(D)).masked_fill(self.mask,float("-inf")).softmax(-1)
            h=h+self.o(p@v)
            h=h+self.ff(h)
        return self.head(self.read(h)[:,POSITION])

def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def make_case(root,a,b,split):
    rng=np.random.default_rng(9300000+root)
    permit=bool(rng.integers(0,2));cost=int(rng.integers(1,5))
    world=World(f"sem03/{root}",split,a,b,(a,0,b),permit,cost,2,6,-4)
    y=int(posterior_oracle(world,2)["parity_ac_probability"])
    # The observation B and actual hidden code are not in model input.
    # Both visible parity facts are explicit. Root nuisance is shared between
    # counterfactual variants; independent of parity.
    x=np.zeros((4,12),np.float32);x[:,:4]=np.eye(4,dtype=np.float32)
    x[0,4]=2*a-1;x[1,4]=2*b-1;x[2,5]=2*int(permit)-1;x[2,6]=cost/4.
    x[:,7:]=rng.normal(size=(1,5)).astype(np.float32)*.25
    cid=f"sem03/{root}/{a}{b}"
    metadata={"root_id":f"sem03/{root}","case_id":cid,"split":split,
              "prompt_sha256":hashlib.sha256(x.tobytes()).hexdigest(),
              "token_ids_sha256":digest(cid+"/structured-input")}
    return torch.tensor(x[None]),y,metadata

def case_roster(start,n,split,all_four=False):
    for root in range(start,start+n):
        ab=(0,1) if all_four else (root%2,)
        for a in ab:
            for b in (0,1):yield make_case(root,a,b,split)

def fit_teacher(out):
    model=Teacher();train=list(case_roster(0,128,"train",True))
    x=torch.cat([c[0] for c in train]);y=torch.tensor([c[1] for c in train],dtype=torch.long)
    opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.001)
    rng=torch.Generator().manual_seed(SEED+1)
    loss_log=[]
    model.train()
    for step in range(600):
        i=torch.randint(len(x),(64,),generator=rng);opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy(model(x[i]),y[i],label_smoothing=.08);loss.backward();opt.step()
        if step%100==99:loss_log.append(float(loss.detach()))
    model.eval()
    with torch.no_grad():acc=float((model(x).argmax(-1)==y).float().mean())
    # Full clean target weight preserved. SVD-init factors, no behavioral fit.
    model.q=TiedComponentLinear(model.q,8).eval();model.eval()
    torch.save(model.state_dict(),out/"teacher.pt")
    report={"training_roots":128,"training_cases":len(x),"updates":600,"loss_log":loss_log,"train_accuracy":acc,
            "parameters":sum(p.numel() for p in model.parameters()),"factor_method":"TiedComponentLinear_SVD_initialization_only",
            "checkpoint_sha256":sha(out/"teacher.pt")}
    dump(out/"teacher.json",report);return model,report

def head_score(model,roster):
    with torch.no_grad():
        p=torch.cat([model(x) for x,_,_ in roster]).softmax(-1).numpy()
    y=np.array([y for _,y,_ in roster]);return {"n":len(y),"correct":int((p.argmax(1)==y).sum()),"accuracy":float((p.argmax(1)==y).mean()),"mean_gold_probability":float(np.mean(p[np.arange(len(y)),y]))}

def build_discovery(out,model,bank,identity,roster,split,dose):
    rows=[];data=[];panels=[];labels={};extra_forwards=0
    for x,y,meta in roster:
        forward=lambda:model(x)[0]
        clean=capture(model.q,model.read,forward,position=POSITION,source_call=SOURCE_CALL,target_calls=[TARGET_CALL])
        extra_forwards+=1
        # Predeclared magnitude-based support roster: two largest components
        # per context. Both matched random and component rows share this choice.
        order=sorted(range(bank["V"].shape[1]),key=lambda c:(-float(np.linalg.norm(component_write(clean["input"],bank,c))),c))[:2]
        labels[meta["case_id"]]=y
        for c in order:
            seed=int.from_bytes(hashlib.sha256((meta["case_id"]+str(c)).encode()).digest()[:4],"little")
            p,tr=collect_panel(model.q,model.read,forward,position=POSITION,source_call=SOURCE_CALL,target_calls=[TARGET_CALL],
                component=c,dose=dose,seed=seed,bank=bank,tangent_fraction=.1)
            m=dict(meta,component=c,dose=dose);p.update(m)
            p.update(archive_raw(out/"raw",f"{split}-{len(panels):04d}.npz",tr));panels.append(p)
            if p["eligible"]:
                rr,aa=rows_from_panel(p,tr,m);rows.extend(rr);data.extend(aa)
    dump(out/f"{split}-attempts.json",panels)
    dump(out/f"{split}-labels.json",labels)
    result={"roots":len({m["root_id"] for _,_,m in roster}),"cases":len(roster),"panels":len(panels),
        "eligible":sum(p["eligible"] for p in panels),"forwards":extra_forwards+sum(p["native_forwards"] for p in panels)}
    # Explicit failure report survives bank admission.
    dump(out/f"{split}-coverage.json",result)
    save_bank(out/split,identity,rows,data,panels)
    return result

def summarize(panels):
    names=(*ARMS,"full_donor_reference","sham")
    roots=sorted({p["root_id"] for p in panels})
    # All attempted panels are in the ITT denominator. Failed panels receive
    # zero improvement. Report conditional means separately, never silently
    # drop failed dose gates.
    def gain(p,arm):
        return p["arms"][arm]["donor_probability_gain"] if p["eligible"] else 0.
    def rootmeans(arm):
        return [float(np.mean([gain(p,arm) for p in panels if p["root_id"]==r])) for r in roots]
    root_gain={a:rootmeans(a) for a in names}
    scores={}
    for a in names:
        observed=[p for p in panels if p["eligible"]]
        # Count only valid effects; failures stay in planned denominator.
        donor_flips=sum(p["clean"]["answer_argmax"]==p["recipient_truth"] and p["arms"][a]["answer_argmax"]==p["donor_truth"] for p in observed)
        clean_wrong_to_donor=sum(p["clean"]["answer_argmax"]!=p["recipient_truth"] and p["arms"][a]["answer_argmax"]==p["donor_truth"] for p in observed)
        scores[a]={"itt_root_mean_donor_probability_gain":float(np.mean(root_gain[a])),
            "eligible_mean_gain":float(np.mean([gain(p,a) for p in observed])) if observed else None,
            "donor_flips_from_correct":int(donor_flips),"donor_retained_from_wrong":int(clean_wrong_to_donor),
            "observed_panels":len(observed),"planned_panels":len(panels)}
    effect=np.array(root_gain[PRIMARY[0]])-np.array(root_gain[PRIMARY[1]])
    null=np.array(root_gain["random_residual_0"])-np.array(root_gain["random_residual_1"])
    spec={"schema_version":1,"experiment_id":"TRN03-structured-parity-development",
          "independent_unit":"generator context root within one trained checkpoint",
          "alpha":"0.05","scientific_min_effect":"0.05","target_effect":"0.10",
          "measurement_resolution":"0.000001","sham_quantile":"0.95","sham_confidence":"0.95",
          "planned_comparisons":8,"confirm_units_planned":64,"pilot_from_development_only":True,
          "heldout_sealed":False,"units_independent":True,
          "pilot":[{"unit_id":r,"paired_effect":str(float(e)),"sham_effects":[str(float(s))]} for r,e,s in zip(roots,effect,null)]}
    # Values are differences of probability gains, potentially [-2,2];
    # preserve and fail preflight if an effect exceeds the planner contract.
    if any(abs(v)>1 for v in np.r_[effect,null]):raise ValueError("preflight difference outside bounded planner units")
    return {"n_roots":len(roots),"n_panels":len(panels),"eligible_panels":sum(p["eligible"] for p in panels),
        "clean_accuracy":float(np.mean([p["clean"]["answer_argmax"]==p["recipient_truth"] for p in panels])),
        "donor_accuracy":float(np.mean([p["donor"]["answer_argmax"]==p["donor_truth"] for p in panels])),
        "scores":scores,"root_gain":root_gain,
        "root_ids":roots,"primary":list(PRIMARY),"primary_difference":float(effect.mean()),
        "planned_native_forwards":sum(p["native_forwards"] for p in panels),"preflight":preflight(spec),
        "preflight_input":spec,"scientific_winner":None}

def run(out):
    torch.set_num_threads(1);out=Path(out);out.mkdir(parents=True,exist_ok=False)
    model,teacher=fit_teacher(out);bank,fd=snapshot_bpd(model.q)
    identity={"model_id":"trained-structured-parity-TRN03","checkpoint_sha256":teacher["checkpoint_sha256"],
      "tokenizer_sha256":digest("structured-observable-vectors-v1"),"factor_digest":fd,
      "factor_source_sha256":sha(Path(__file__).resolve().parents[3]/"mechinterp/bpd/components.py"),
      "adapter_source_sha256":sha(__file__),"source_module":"q","source_call":SOURCE_CALL,
      "target_module":"read","target_calls":[TARGET_CALL],"evidence_class":"constructed_attention_fixture"}
    train=list(case_roster(1000,16,"train"));cal=list(case_roster(1100,8,"calibration"))
    tc=head_score(model,train);cc=head_score(model,cal)
    report={"schema":"bpd-sae/TRN03-fixture/v1","teacher":teacher,"train_competence":tc,"calibration_competence":cc,"scientific_winner":None}
    dump(out/"summary.json",report)
    if min(tc["accuracy"],cc["accuracy"])<.9:
        report["status"]="teacher_competence_failed";dump(out/"summary.json",report)
        print("SEMANTIC_FIXTURE "+json.dumps(report,sort_keys=True));return report
    report["discovery_train"]=build_discovery(out,model,bank,identity,train,"train",.05)
    report["discovery_calibration"]=build_discovery(out,model,bank,identity,cal,"calibration",.05)
    f=fit_semantic(out/"train/manifest.json",out/"calibration/manifest.json",out/"train-labels.json",out/"calibration-labels.json",
        out/"frozen",target_call=TARGET_CALL,negative_id=0,positive_id=1,steps=250)
    f,axes=load_frozen(out/"frozen")
    report["probes"]={"train":f["train_probes"],"calibration":f["calibration_probes"],"selection":f["selection"]}
    # Fresh evaluation roots only after basis freeze. Both opposite relation
    # donor directions are evaluated at a withheld residual dose.
    panels=[]
    for root in range(1200,1216):
        cases=list(case_roster(root,1,"evaluation"))
        for i,(x,y,meta) in enumerate(cases):
            dx,dy,dm=cases[1-i]
            guard_case(f,meta,identity);guard_case(f,dm,identity)
            p,tr=donor_panel(model.read,lambda:model(x)[0],lambda:model(dx)[0],
                position=POSITION,donor_position=POSITION,call=TARGET_CALL,axes=axes,dose=.10,
                negative_id=0,positive_id=1,recipient_truth=y,donor_truth=dy)
            p.update(meta);p["donor_case_id"]=dm["case_id"]
            p.update(archive_raw(out/"evaluation_raw",f"panel-{len(panels):04d}.npz",tr));panels.append(p)
    dump(out/"evaluation-panels.json",panels)
    report["evaluation"]=summarize(panels)
    report["status"]="development_fixture_completed"
    report["frozen_sha256"]=sha(out/"frozen/frozen.json")
    report["evaluation_panels_sha256"]=sha(out/"evaluation-panels.json")
    report["limitations"]="One trained structured-input parity checkpoint; SVD-initialized factors, not behavioral BPD fit; causal donor patch is not a competition lens; no pretrained Inky."
    dump(out/"summary.json",report)
    print("SEMANTIC_FIXTURE "+json.dumps(report,sort_keys=True),flush=True)
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",required=True);a=p.parse_args();run(a.out)
if __name__=="__main__":main()
