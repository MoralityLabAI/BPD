"""TRN07 matched development tournament on the immutable TRN05 teacher."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from gym.atlas_native import snapshot_bpd
from .constrained_fixture import load_teacher,collect,TEACHER_HASH
from .loop_lens_fixture import roster,clean_capture,save_clean,measure,disjoint,LABEL_IDS,MONITOR_IDS
from .transport import sha,dump,root_average
from .loop_lens_native import guard
from .lens_tournament import ARMS,PRIMARY,make_maps,train_suite,load_suite,reload_lens,readouts,effects,token_gradients,gradient_retention
from tournament.trm_ci.vendor.evalmath_preflight import preflight
BUDGETS=(8,32);SEEDS=(111,112);TARGET=2587

def aggregate(group,f):
    result={}
    for b in f["budgets"]:
        g={}
        for arm in f["arms"]:
            v=[group["trained"][f"{b}-{s}-{arm}"] for s in f["seeds"]]
            g[arm]={"accuracy":float(np.mean([x["accuracy"] for x in v])),"nll":float(np.mean([x["nll"] for x in v])),
              "by_visit":np.mean([x["by_visit"] for x in v],axis=0).tolist(),"mean_radius":float(np.mean([x["mean_radius"] for x in v])),
              "gradient_retention":np.mean([x["gradient_retention"] for x in v],axis=0).tolist(),
              "root_accuracy":{r:float(np.mean([x["root_accuracy"][r] for x in v])) for r in v[0]["root_accuracy"]}}
        result[str(b)]=g
    return result

def run(teacher_path,out):
    torch.set_num_threads(1);out=Path(out);out.mkdir(parents=True,exist_ok=False)
    model=load_teacher(teacher_path);_,fd=snapshot_bpd(model.q)
    identity={"model_id":"TRN05-frozen-structured-teacher","checkpoint_sha256":sha(teacher_path),
        "tokenizer_sha256":hashlib.sha256(b"structured token coordinates v1").hexdigest(),"factor_digest":fd,
        "factor_source_sha256":sha(Path(__file__).resolve().parents[3]/"mechinterp/bpd/components.py"),
        "adapter_source_sha256":sha(__file__),"source_module":"q","source_call":0,"target_module":"read","target_calls":[1,2,3],
        "evidence_class":"constructed_attention_fixture"}
    # All TRN05/TRN06 development roots are exposed; new numeric namespace.
    reg={"schema":"bpd-sae/TRN07-registration/v1","identity":identity,"arms":list(ARMS),"rank":4,"budgets":list(BUDGETS),
         "seeds":list(SEEDS),"target_parameters":TARGET,"steps":240,"batch":32,"source_dose":.05,"lens_radius":2.,
         "map_roots":[4000,4024],"label_roots":[4100,4132],"seen_roots":[4300,4324],
         "held_graph_roots":[4400,4424],"effect_roots":[4500,4512],
         "primary":{"budget":8,"population":"heldout_graph","arm":PRIMARY[0],"control":PRIMARY[1],"minimum_effect":.05},
         "scope":"within one frozen structured teacher; held graph is variable renaming, not new grammar; no confirmation"}
    dump(out/"registration.json",reg)
    m,a,E,labels,ma=collect(out,"map",model,list(roster(4000,24,"train")),identity)
    specs,md=make_maps(model.head,m,a,E,labels,label_ids=LABEL_IDS,monitor_ids=MONITOR_IDS,batch=16)
    fit=clean_capture(model,list(roster(4100,32,"lens_train")))
    disjoint(m["rows"],fit["rows"]);save_clean(out,"lens-train",fit)
    f=train_suite(model.head,identity,specs,md,fit["states"],fit["labels"],fit["rows"],m["rows"],a,E,out/"frozen",
        label_ids=LABEL_IDS,monitor_ids=MONITOR_IDS,budgets=BUDGETS,seeds=SEEDS,target_params=TARGET,steps=240,batch=32,
        provenance={"registration_sha256":sha(out/"registration.json"),"map_manifest_sha256":sha(out/"map/manifest.json"),
                    "map_labels_sha256":sha(out/"map-labels.json"),"map_effects_sha256":sha(out/"map-effects.npz"),
                    "lens_train_sha256":sha(out/"lens-train.json")})
    f=load_suite(out/"frozen",model.head,identity)
    # Generate all evaluation cohorts only after both map and optimizer freeze.
    same=clean_capture(model,list(roster(4300,24,"evaluation")))
    held=clean_capture(model,list(roster(4400,24,"evaluation",held_graph=True)))
    em,ea,EE,_,ca=collect(out,"causal-eval",model,list(roster(4500,12,"evaluation",held_graph=True)),identity)
    disjoint(m["rows"],fit["rows"],same["rows"],held["rows"],em["rows"])
    for rows in (same["rows"],held["rows"],em["rows"]):guard(rows,f["exposure"])
    results={};(out/"predictions").mkdir();(out/"effect_predictions").mkdir()
    for name,c in (("seen_graphs",same),("heldout_graph",held)):
        save_clean(out,name,c)
        G=token_gradients(model.head,c["states"],c["labels"],batch=16)
        np.savez_compressed(out/(name+"-gradient-diagnostic.npz"),gradient=G)
        group={"direct":measure(c["direct"],c),"native_suffix":measure(c["suffix"],c),
            "gradient_diagnostic_sha256":sha(out/(name+"-gradient-diagnostic.npz")),"trained":{}}
        for key,r in f["fits"].items():
            l=reload_lens(out/"frozen",f,key)
            o,rad,leak=readouts(l,model.head,c["states"])
            p=out/"predictions"/f"{name}-{key}.npz";np.savez_compressed(p,logits=o,radius=rad,span_leak=leak)
            group["trained"][key]=dict(measure(o,c),mean_radius=float(rad.mean()),max_radius=float(rad.max()),
                max_reference_leak=float(leak.max()),gradient_retention=gradient_retention(l,G,c["rows"]),prediction_sha256=sha(p))
        group["averages"]=aggregate(group,f);results[name]=group
    den=float(root_average(np.mean(EE*EE,axis=-1),em["rows"]))
    if den<=1e-16:raise ValueError("held-out native logit effects below floor")
    effect_scores={}
    for key,r in f["fits"].items():
        l=reload_lens(out/"frozen",f,key)
        pred=effects(l,ea["clean"],ea["response"],r["causal_scale"])
        p=out/"effect_predictions"/(key+".npz");np.savez_compressed(p,predicted=pred)
        mse=root_average(np.mean((pred-EE[:,None,:])**2,axis=-1),em["rows"])
        effect_scores[key]={"relative_squared_error_by_visit":(mse/den).tolist(),"prediction_sha256":sha(p)}
    # Prespecified root contrast, no winner-based retuning.
    g=results["heldout_graph"]["averages"]["8"];roots=sorted(g[PRIMARY[0]]["root_accuracy"])
    delta=np.array([g[PRIMARY[0]]["root_accuracy"][r]-g[PRIMARY[1]]["root_accuracy"][r] for r in roots])
    sham=np.array([g["random_0__learned"]["root_accuracy"][r]-g["random_1__learned"]["root_accuracy"][r] for r in roots])
    spec={"schema_version":1,"experiment_id":"TRN07-output-geometry-tournament-development",
        "independent_unit":"fresh generator context within one frozen structured checkpoint","alpha":".05","scientific_min_effect":".05","target_effect":".10",
        "measurement_resolution":".000001","sham_quantile":".95","sham_confidence":".95",
        # All non-primary table comparisons are descriptive; count all
        # possible arm-vs-reference comparisons in all four displayed strata.
        "planned_comparisons":4*(len(ARMS)-1),"confirm_units_planned":64,
        "pilot_from_development_only":True,"heldout_sealed":False,"units_independent":True,
        "pilot":[{"unit_id":r,"paired_effect":str(float(e)),"sham_effects":[str(float(s))]} for r,e,s in zip(roots,delta,sham)]}
    report={"schema":"bpd-sae/TRN07-results/v1","status":"development_fixture_completed","registration":reg,
        "teacher_reused":True,"fit_sha256":sha(out/"frozen/fit.json"),"map_audit":ma,"effect_audit":ca,
        "training":{"fits":len(f["fits"]),"updates":sum(r["steps"] for r in f["fits"].values()),"capacity":f["capacity"]},
        "results":results,"native_effects":{"n_roots":ca["roots"],"rows":len(EE),"zero_mse":den,"fits":effect_scores},
        "primary_difference":float(delta.mean()),"primary_root_signs":[int((delta>0).sum()),int((delta<0).sum()),int((delta==0).sum())],
        "preflight":preflight(spec),"preflight_input":spec,"scientific_winner":None}
    dump(out/"summary.json",report)
    small={k:v for k,v in report.items() if k not in ("results","native_effects","preflight_input")}
    small["accuracy"]={name:{b:{arm:{k:s[k] for k in ("accuracy","nll","gradient_retention","mean_radius")} for arm,s in gg.items()}
                for b,gg in group["averages"].items()} for name,group in results.items()}
    small["effect_means"]={str(b):{arm:np.mean([effect_scores[f"{b}-{s}-{arm}"]["relative_squared_error_by_visit"] for s in SEEDS],axis=0).tolist() for arm in ARMS} for b in BUDGETS}
    small["chart_drift"]={str(b):{arm:np.mean([f["fits"][f"{b}-{s}-{arm}"]["output_subspace_drift"] for s in SEEDS],axis=0).tolist() for arm in ARMS} for b in BUDGETS}
    print("TOURNAMENT_FIXTURE "+json.dumps(small,sort_keys=True),flush=True)
    return report
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--teacher",required=True);p.add_argument("--out",required=True)
    a=p.parse_args();run(a.teacher,a.out)
if __name__=="__main__":main()
