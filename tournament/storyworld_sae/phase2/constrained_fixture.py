"""TRN06: fresh roots, same frozen TRN05 teacher, new output constraint."""
from __future__ import annotations
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import torch
from mechinterp.bpd.components import TiedComponentLinear
from gym.atlas_native import snapshot_bpd
from gym.atlas import component_write
from .loop_lens_fixture import Teacher,roster,clean_capture,save_clean,measure,disjoint,POS,LABEL_IDS,MONITOR_IDS
from .transport_native import capture,collect_panel,rows_from_panel
from .response_controls import archive_raw
from .transport import save_bank,sha,dump,root_average
from .constrained_lens import ARMS,PRIMARY,map_specs,capacity,RoutedLens,fit_routed,readouts,predict_effect,centered_effect_bank
from tournament.trm_ci.vendor.evalmath_preflight import preflight

TEACHER_HASH="07ad765cba0d016b7144ab5551b30d651832ff155cf88e95ba808e6a80dcb633"
BUDGETS=(8,32);SEEDS=(101,102);MAP_ROOTS=24;EVAL_ROOTS=24
def load_teacher(path):
    if sha(path)!=TEACHER_HASH:raise ValueError("TRN05 checkpoint hash changed")
    m=Teacher();m.q=TiedComponentLinear(m.q,12).eval()
    m.load_state_dict(torch.load(path,map_location="cpu",weights_only=True));m.eval();return m

def collect(out,name,model,rs,identity):
    bank,fd=snapshot_bpd(model.q)
    if fd!=identity["factor_digest"]:raise ValueError("factor identity changed")
    rows=[];data=[];reports=[];labels={}
    for x,_,meta in rs:
        clean=capture(model.q,model.read,lambda:model(x)[0],position=POS,source_call=0,target_calls=[1,2,3])
        c=max(range(bank["V"].shape[1]),key=lambda j:float(np.linalg.norm(component_write(clean["input"],bank,j))))
        seen=[]
        def forward():
            l=model(x)[0];seen.append(l.detach().float().cpu().numpy().copy());return l
        p,tr=collect_panel(model.q,model.read,forward,position=POS,source_call=0,target_calls=[1,2,3],
            component=c,dose=.05,seed=int(meta["prompt_sha256"][:8],16),bank=bank,tangent_fraction=.1)
        md={k:meta[k] for k in ("root_id","case_id","split","prompt_sha256","token_ids_sha256")}|{"component":c,"dose":.05}
        p.update(md)
        if p["eligible"]:
            if len(seen)!=len(tr) or len(seen)!=p["native_forwards"]:raise ValueError("logit trace roster changed")
            for z,l in zip(tr.values(),seen):z["logits"]=l
            rr,dd=rows_from_panel(p,tr,md);rows.extend(rr);data.extend(dd)
        p.update(archive_raw(out/"raw",f"{name}-{len(reports):04d}.npz",tr));reports.append(p);labels[md["case_id"]]=meta["label"]
    dump(out/(name+"-attempts.json"),reports);dump(out/(name+"-labels.json"),labels)
    save_bank(out/name,identity,rows,data,reports)
    m,a,E,audit=centered_effect_bank(out/name/"manifest.json",MONITOR_IDS)
    np.savez_compressed(out/(name+"-effects.npz"),centered_logits=E)
    audit.update(forwards=len(rs)+sum(r["native_forwards"] for r in reports),roots=len({r["root_id"] for r in rows}),
        cases=len(rs),effects_sha256=sha(out/(name+"-effects.npz")))
    return m,a,E,labels,audit

def averaged(group):
    result={}
    for b in BUDGETS:
        result[str(b)]={}
        for arm in ARMS:
            ss=[group["trained"][f"{b}-{s}-{arm}"] for s in SEEDS]
            result[str(b)][arm]={"accuracy":float(np.mean([s["accuracy"] for s in ss])),
                "nll":float(np.mean([s["nll"] for s in ss])),
                "by_visit":np.mean([s["by_visit"] for s in ss],axis=0).tolist(),
                "root_accuracy":{r:float(np.mean([s["root_accuracy"][r] for s in ss])) for r in ss[0]["root_accuracy"]},
                "mean_radius":float(np.mean([s["mean_radius"] for s in ss])),
                "max_span_leak":max(s["max_span_leak"] for s in ss)}
    return result

def run(teacher_path,out):
    torch.set_num_threads(1);out=Path(out);out.mkdir(parents=True,exist_ok=False)
    model=load_teacher(teacher_path);_,fd=snapshot_bpd(model.q)
    identity={"model_id":"TRN05-frozen-structured-teacher","checkpoint_sha256":sha(teacher_path),
        "tokenizer_sha256":hashlib.sha256(b"structured token coordinates v1").hexdigest(),"factor_digest":fd,
        "factor_source_sha256":sha(Path(__file__).resolve().parents[3]/"mechinterp/bpd/components.py"),
        "adapter_source_sha256":sha(__file__),"source_module":"q","source_call":0,"target_module":"read","target_calls":[1,2,3],
        "evidence_class":"constructed_attention_fixture"}
    report={"schema":"bpd-sae/TRN06/v1","identity":identity,"teacher_reused":True,"scientific_winner":None,
        "registration":{"map_roots":[3000,3024],"lens_roots":[3100,3132],"seen_eval":[3300,3324],
            "held_graph_eval":[3400,3424],"causal_eval":[3500,3512],"budgets":list(BUDGETS),"seeds":list(SEEDS),
            "arms":list(ARMS),"rank":4,"steps":240,"batch":32,"radius":2.,"source_dose":.05,
            "primary":"heldout_graph low-budget joint_bpd vs joint_random_source",
            "evidence":"one frozen teacher; held graph is renamed chain, not new grammar; dev only"}}
    dump(out/"registration.json",report["registration"])
    m,a,E,labels,ma=collect(out,"map",model,list(roster(3000,MAP_ROOTS,"train")),identity)
    specs,md=map_specs(m,a,E,labels,label_ids=LABEL_IDS,monitor_ids=MONITOR_IDS)
    cap=capacity(specs["plain"],len(MONITOR_IDS))
    report.update(map_audit=ma,map_fit=md,capacity=cap,map_manifest_sha256=sha(out/"map/manifest.json"))
    (out/"maps").mkdir();(out/"lenses").mkdir()
    for arm,sp in specs.items():np.savez_compressed(out/"maps"/(arm+".npz"),**sp)
    report["map_hashes"]={p.name:sha(p) for p in (out/"maps").glob("*.npz")}
    fit=clean_capture(model,list(roster(3100,32,"lens_train")))
    disjoint(m["rows"],fit["rows"]);save_clean(out,"lens-train",fit)
    fits={}
    for budget in BUDGETS:
        for seed in SEEDS:
            for arm in ARMS:
                dense=arm.endswith("_dense");width=cap["dense_width" if dense else "span_width"]
                l,r=fit_routed(specs[arm],model.head,fit["states"][:budget*4],fit["labels"][:budget*4],
                    a["clean"],a["response"],E,monitor_count=len(MONITOR_IDS),width=width,dense=dense,seed=seed)
                key=f"{budget}-{seed}-{arm}";p=out/"lenses"/(key+".pt");torch.save(l.state_dict(),p)
                r.update(arm=arm,budget=budget,checkpoint_sha256=sha(p),root_ids=sorted({x["root_id"] for x in fit["rows"][:budget*4]}))
                fits[key]=r
    dump(out/"fit-freeze.json",fits);report["fit_freeze_sha256"]=sha(out/"fit-freeze.json")
    report["training"]={"fits":len(fits),"steps":sum(v["steps"] for v in fits.values()),
        "active_parameters":sorted({v["trainable_parameters"] for v in fits.values()}),
        "map_roots":MAP_ROOTS,"incremental_label_budgets":list(BUDGETS)}
    # No evaluation capture before the fit freeze.
    same=clean_capture(model,list(roster(3300,EVAL_ROOTS,"evaluation")))
    held=clean_capture(model,list(roster(3400,EVAL_ROOTS,"evaluation",held_graph=True)))
    em,ea,EE,_,ca=collect(out,"causal-eval",model,list(roster(3500,12,"evaluation",held_graph=True)),identity)
    disjoint(m["rows"],fit["rows"],same["rows"],held["rows"],em["rows"])
    report["causal_evaluation_audit"]=ca;report["causal_manifest_sha256"]=sha(out/"causal-eval/manifest.json")
    results={};(out/"predictions").mkdir()
    def reload(key,f):
        l=RoutedLens(specs[f["arm"]],monitor_count=len(MONITOR_IDS),width=f["width"],dense=f["dense"],radius=f["radius"])
        p=out/"lenses"/(key+".pt")
        if sha(p)!=f["checkpoint_sha256"]:raise ValueError("frozen lens changed")
        l.load_state_dict(torch.load(p,map_location="cpu",weights_only=True));return l.eval()
    for name,c in (("seen_graphs",same),("heldout_graph",held)):
        save_clean(out,name,c)
        group={"direct":measure(c["direct"],c),"native_suffix":measure(c["suffix"],c),"trained":{}}
        for key,f in fits.items():
            o,r,leak=readouts(reload(key,f),model.head,c["states"])
            p=out/"predictions"/f"{name}-{key}.npz";np.savez_compressed(p,logits=o,radius=r,span_leak=leak)
            group["trained"][key]=dict(measure(o,c),mean_radius=float(r.mean()),max_radius=float(r.max()),
                max_span_leak=float(leak.max()),prediction_sha256=sha(p))
        group["averages"]=averaged(group);results[name]=group
    report["results"]=results
    effects={};(out/"effect_predictions").mkdir()
    den=float(root_average(np.mean(EE*EE,axis=-1),em["rows"]))
    if den<=1e-16:raise ValueError("held-out native logit response below floor")
    for key,f in fits.items():
        pred=predict_effect(reload(key,f),ea["clean"],ea["response"],f["causal_scale"])
        p=out/"effect_predictions"/(key+".npz");np.savez_compressed(p,predicted=pred)
        mse=root_average(np.mean((pred-EE[:,None,:])**2,axis=-1),em["rows"])
        effects[key]={"relative_squared_error_by_visit":(mse/den).tolist(),"prediction_sha256":sha(p)}
    report["causal_effect_prediction"]={"n_roots":ca["roots"],"n_rows":len(EE),"zero_reference_mse":den,"fits":effects}
    g=results["heldout_graph"]["averages"]["8"];roots=sorted(g["joint_bpd"]["root_accuracy"])
    eff=np.array([g[PRIMARY[0]]["root_accuracy"][r]-g[PRIMARY[1]]["root_accuracy"][r] for r in roots])
    sham=np.array([g["random_0"]["root_accuracy"][r]-g["random_1"]["root_accuracy"][r] for r in roots])
    spec={"schema_version":1,"experiment_id":"TRN06-constrained-readout-development","independent_unit":"generator context within one frozen teacher",
        "alpha":".05","scientific_min_effect":".05","target_effect":".10","measurement_resolution":".000001","sham_quantile":".95","sham_confidence":".95",
        "planned_comparisons":12,"confirm_units_planned":64,"pilot_from_development_only":True,"heldout_sealed":False,"units_independent":True,
        "pilot":[{"unit_id":r,"paired_effect":str(float(e)),"sham_effects":[str(float(s))]} for r,e,s in zip(roots,eff,sham)]}
    report.update(status="development_fixture_completed",primary_difference=float(eff.mean()),primary_root_signs=[int((eff>0).sum()),int((eff<0).sum()),int((eff==0).sum())],
        preflight=preflight(spec),preflight_input=spec)
    dump(out/"summary.json",report)
    small={k:v for k,v in report.items() if k not in ("results","causal_effect_prediction","map_hashes","preflight_input")}
    small["results"]={n:{k:v for k,v in g.items() if k!="trained"} for n,g in results.items()}
    small["effect_means"]={str(b):{arm:np.mean([effects[f"{b}-{s}-{arm}"]["relative_squared_error_by_visit"] for s in SEEDS],axis=0).tolist() for arm in ARMS} for b in BUDGETS}
    print("CONSTRAINED_FIXTURE "+json.dumps(small,sort_keys=True),flush=True);return report
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--teacher",required=True);p.add_argument("--out",required=True);a=p.parse_args();run(a.teacher,a.out)
if __name__=="__main__":main()
