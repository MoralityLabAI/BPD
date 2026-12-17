"""LENS-CAT-03: fixed early learning curves, immutable LENS-CAT-02 teachers.

No new lens fit or teacher selection. Old evaluation is exposed. Train on
fresh words, freeze every scheduled adapter checkpoint, then evaluate on
fresh longer words. All repeated time points/starts/seeds cluster by word.
"""
from __future__ import annotations
import argparse,json,math,time
from pathlib import Path
import numpy as np
import torch
from .lens_retrain_gym import (ARMS,SEEDS,K,P,Teacher,Lens,Adapter,freeze,state_digest,
    words,root_id,data,fit_adapter,score,sha,dump)
from tournament.trm_ci.vendor.evalmath_preflight import preflight

STEPS=(0,1,2,4,8,16)
POP={"depth8":(24,8,81201),"depth16":(24,16,81202),"depth32":(24,32,81203),"depth64":(24,64,81204)}
PRIMARY=("reverse_edge","task_only")
def flatten_words(groups):
    for name,v in groups.items():
        if name=="teacher":
            for ws in v.values():yield from ws
        else:yield from v
def run(old,out):
    torch.set_num_threads(1);old=Path(old);out=Path(out);out.mkdir(parents=True,exist_ok=False);started=time.perf_counter()
    prior=json.loads((old/"registration.json").read_text());f=json.loads((old/"freeze.json").read_text());r=json.loads((old/"summary.json").read_text())
    if sha(old/"registration.json")!=r["registration_sha256"] or sha(old/"freeze.json")!=r["freeze_sha256"] or sha(old/"evaluation-rosters.json")!=r["evaluation_rosters_sha256"]:raise ValueError("prior manifest digest differs")
    if prior["model_seeds"]!=list(SEEDS) or prior["library"]!=P.tolist() or not all(r["qualification"].values()):raise ValueError("prior qualification/library mismatch")
    used={tuple(w) for w in flatten_words(prior["training_rosters"])}
    for v in json.loads((old/"evaluation-rosters.json").read_text()).values():used.update(map(tuple,v))
    newtrain=words(16,8,81101,used)
    reg={"schema":"LENS-CAT-03-registration/v1","prior_summary_sha256":sha(old/"summary.json"),
        "old_exposed_word_count":len(used)-len(newtrain),"train_words":newtrain,"eval_spec":POP,"steps":list(STEPS),
        "primary":{"population":"depth32","metric":"mean exact root accuracy at updates 1,2,4,8,16",
        "arm":PRIMARY[0],"control":PRIMARY[1],"effect_floor":.05},"arms":list(ARMS),
        "scope":"paired short-budget structured development; same frozen teachers/lenses; no confirmation",
        "calibration":"reuse old frozen visit weights; no new selection"}
    dump(out/"registration.json",reg)
    models={};receipts={}
    for seed in SEEDS:
        sk=str(seed);sd=old/sk;q=f[sk];dest=out/sk;dest.mkdir()
        for name,digest in [("teacher.pt",q["teacher_sha256"]),*((n+"-lens.pt",v) for n,v in q["lens_sha256"].items())]:
            if sha(sd/name)!=digest:raise ValueError("frozen source tensor digest differs")
        m=Teacher(seed);m.load_state_dict(torch.load(sd/"teacher.pt",map_location="cpu",weights_only=True));freeze(m)
        if state_digest(m)!=q["teacher_digest"]:raise ValueError("teacher identity differs")
        lenses={}
        for name in ("forward","reverse"):
            l=Lens(seed+200);l.load_state_dict(torch.load(sd/(name+"-lens.pt"),map_location="cpu",weights_only=True));freeze(l)
            if state_digest(l)!=q["lens_fit"][name]["digest"]:raise ValueError("lens identity differs")
            lenses[name]=l
        if sha(sd/"credit.json")!=q["credit_sha256"]:raise ValueError("credit receipt differs")
        w=json.loads((sd/"credit.json").read_text())["weights"]
        fits={}
        for arm in ARMS:
            checkpoints={}
            def save(step,ad):
                if step in STEPS:
                    p=dest/f"{arm}-{step:02}.pt";torch.save(ad.state_dict(),p);checkpoints[str(step)]=sha(p)
            ad,rec=fit_adapter(m,lenses,newtrain,arm,seed,w,steps=STEPS[-1],checkpoint=save)
            if set(checkpoints)!=set(map(str,STEPS)):raise ValueError("incomplete checkpoint schedule")
            rec["checkpoints"]=checkpoints;fits[arm]=rec
        if state_digest(m)!=q["teacher_digest"] or any(state_digest(l)!=q["lens_fit"][n]["digest"] for n,l in lenses.items()):raise ValueError("frozen teacher/lens mutation")
        receipts[sk]=fits;models[sk]=(m,lenses)
    dump(out/"freeze.json",receipts)
    ev={name:words(n,T,seed,used) for name,(n,T,seed) in POP.items()};dump(out/"evaluation-rosters.json",ev)
    allscores={}
    for sk,(m,lenses) in models.items():
        ss={};dest=out/sk;seed=int(sk)
        for arm in ARMS:
            ss[arm]={}
            for step in STEPS:
                p=dest/f"{arm}-{step:02}.pt"
                if sha(p)!=receipts[sk][arm]["checkpoints"][str(step)]:raise ValueError("checkpoint changed")
                ad=Adapter(seed+500);ad.load_state_dict(torch.load(p,map_location="cpu",weights_only=True));freeze(ad)
                g={}
                for name,ws in ev.items():
                    # Final answer from frozen native head only. Lens readout is
                    # secondary and not used to select or stop a checkpoint.
                    v,arr=score(m,ad,lenses,ws,retain=True)
                    npz=dest/f"{arm}-{step:02}-{name}.npz"
                    np.savez_compressed(npz,actions=arr["actions"],targets=arr["targets"],final_logits=arr["final_logits"])
                    v["arrays_sha256"]=sha(npz);g[name]=v
                ss[arm][str(step)]=g
        allscores[sk]=ss
    avg={};root_auc={}
    for name,ws in ev.items():
        avg[name]={};root_auc[name]={}
        for arm in ARMS:
            avg[name][arm]=[]
            for step in STEPS:
                rr=[allscores[str(s)][arm][str(step)][name] for s in SEEDS]
                avg[name][arm].append({"step":step,"accuracy":float(np.mean([v["accuracy"] for v in rr])),
                    "nll":float(np.mean([v["nll"] for v in rr]))})
            root_auc[name][arm]={root_id(w):float(np.mean([allscores[str(s)][arm][str(t)][name]["root_scores"][root_id(w)] for s in SEEDS for t in STEPS[1:]])) for w in ws}
    g=root_auc["depth32"];roots=sorted(g[PRIMARY[0]]);effect=[g[PRIMARY[0]][k]-g[PRIMARY[1]][k] for k in roots];sham=[g["task_repeat"][k]-g["task_only"][k] for k in roots]
    spec={"schema_version":1,"experiment_id":"LENS-CAT-03-early-budget-development","independent_unit":"word root; model seeds and update checkpoints nested; independence unverified",
        "alpha":".05","scientific_min_effect":".05","target_effect":".10","measurement_resolution":".000001",
        "sham_quantile":".95","sham_confidence":".95","planned_comparisons":32,"confirm_units_planned":64,
        "pilot_from_development_only":True,"heldout_sealed":False,"units_independent":False,
        "pilot":[{"unit_id":k,"paired_effect":str(float(v)),"sham_effects":[str(float(s))]} for k,v,s in zip(roots,effect,sham)]}
    result={"schema":"LENS-CAT-03-results/v1","registration_sha256":sha(out/"registration.json"),
        "freeze_sha256":sha(out/"freeze.json"),"evaluation_rosters_sha256":sha(out/"evaluation-rosters.json"),
        "scores":allscores,"curves":avg,"root_mean_early_accuracy":root_auc,
        "primary_difference":float(np.mean(effect)),"primary_root_signs":[sum(v>0 for v in effect),sum(v<0 for v in effect),sum(v==0 for v in effect)],
        "preflight":preflight(spec),"preflight_input":spec,
        "training":{"fits":len(SEEDS)*len(ARMS),"updates":len(SEEDS)*len(ARMS)*STEPS[-1],
            "max_first_step_grad_error":max(v["first_step_full_tape_parity"]["max_abs_grad_error"] for ss in receipts.values() for v in ss.values()),
            "step_calls":sum(v["step_calls"] for ss in receipts.values() for v in ss.values())},
        "wall_seconds":time.perf_counter()-started,"scientific_winner":None}
    dump(out/"summary.json",result)
    small={k:v for k,v in result.items() if k not in ("scores","root_mean_early_accuracy","preflight_input")}
    small["early_accuracy"]={name:{arm:float(np.mean(list(q.values()))) for arm,q in a.items()} for name,a in root_auc.items()}
    print("LENS_CAT_CURVE "+json.dumps(small,sort_keys=True),flush=True);return result
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--old",required=True);p.add_argument("--out",required=True);a=p.parse_args();run(a.old,a.out)
