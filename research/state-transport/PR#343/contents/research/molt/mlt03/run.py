"""MLT03 matched-token suffix state transport; fixed-budget development pilot."""
from __future__ import annotations
import argparse,hashlib,importlib.util,json,os,platform,subprocess,sys,time,traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"mlt01";PREV=HERE.parent/"mlt02"
sys.path.insert(0,str(OLD))
from adapter import ARMS,cache_components,continue_fixed,graft_state,make_model,prefill_fixed,state_digest
from experiment import configure_cpu,map_cache,score,sha,write_json
from tasks import CONTINUATIONS
from evalmath_preflight import preflight
from task import rosters,audit,arrays,batch
from guided import guided_graft
spec=importlib.util.spec_from_file_location("mlt02_helpers",PREV/"run.py")
helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
REG=json.loads((HERE/"REGISTRATION.json").read_text())
SEEDS=REG["seeds"];CUTS=REG["evaluation"]["cuts"];STEPS=REG["training"]["steps"]

def plan(spec,folder,name):
    return helper.plan(spec,folder,name)

def planner_spec(arm,name,rows):
    return dict(schema_version=1,experiment_id=f"MLT03/{arm}/{name}",
        independent_unit="trained development model seed within architecture",alpha="0.05",
        scientific_min_effect="0.10",target_effect="0.25",measurement_resolution="1/256",
        sham_quantile="0.95",sham_confidence="0.95",planned_comparisons=24,
        confirm_units_planned=64,external_sham_floor=None,pilot_from_development_only=True,
        heldout_sealed=False,units_independent=True,
        pilot=[dict(unit_id=f"{arm}-{x['seed']}",paired_effect=x["effects"][name]["paired_effect"],
                    sham_effects=x["effects"][name]["sham_effects"]) for x in rows])

@torch.no_grad()
def evaluate(model,arr,seed):
    fp32=helper.clean(model,arr);model.double()
    full=helper.clean(model,arr)
    n,c=len(arr["recipient"]),len(CONTINUATIONS)
    suffix=torch.from_numpy(np.tile(arr["suffixes"],(n,1))).long()
    idx=torch.from_numpy(np.tile(arr["read_positions"],n)).long()
    states={role:prefill_fixed(model,torch.from_numpy(arr[role]).long())[1]
            for role in ("recipient","donor","same","alternate")}
    orig={k:state_digest(v) for k,v in states.items()}
    rec,donor,same,alt=(states[k] for k in ("recipient","donor","same","alternate"))
    def run(state):
        expanded=map_cache(state,lambda x:x.repeat_interleave(c,0))
        z,_=continue_fixed(model,suffix,expanded)
        return z[torch.arange(n*c),idx].cpu().numpy().reshape(n,c,-1)
    out={"clean_"+k:run(v) for k,v in states.items()}
    receipts={}
    for name,target in [("identity",rec),("full_donor",donor)]:
        st,receipts[name]=graft_state(rec,target,positions="all");out[name]=run(st)
    for cut in CUTS:
        name=f"suffix{cut}"
        for label,target,ss in [(name,donor,None),(name+"_same",same,None),(name+"_alt",alt,None)]+[
                (f"{name}_sham{i}",donor,seed*10000+cut*100+i) for i in range(4)]:
            st,receipts[label]=helper.suffix_graft(rec,target,cut,sham_seed=ss)
            out[label]=run(st)
        st,receipts[name+"_guided"]=guided_graft(rec,donor,same,cut,seed*10000+cut*100+50)
        out[name+"_guided"]=run(st)
    errors=[]
    parity={"saved_cache_hashes_unchanged":orig=={k:state_digest(v) for k,v in states.items()}}
    for side in ("recipient","donor"):
        z=out["clean_"+side]
        parity[side+"_max_abs_logit_error"]=float(np.max(np.abs(full[side]-z)))
        parity[side+"_argmax_disagreements"]=int((full[side].argmax(-1)!=z.argmax(-1)).sum())
        parity[side+"_fp32_vs_fp64_argmax_disagreements"]=int((fp32[side].argmax(-1)!=full[side].argmax(-1)).sum())
        if parity[side+"_max_abs_logit_error"]>2e-5 or parity[side+"_argmax_disagreements"]:errors.append(side+" full/cache parity")
    for name,side in [("identity","recipient"),("full_donor","donor")]:
        parity[name+"_max_abs_logit_error"]=float(np.max(np.abs(out[name]-out["clean_"+side])))
        if parity[name+"_max_abs_logit_error"]!=0:errors.append(name+" exact replay")
    if not parity["saved_cache_hashes_unchanged"]:errors.append("saved cache mutated")
    for name,r in receipts.items():
        if max(r["max_component_relative_radius_error"],r["max_component_relative_displacement_error"])>2e-6:errors.append(name+" geometry")
    if not all(np.isfinite(z).all() for z in out.values()):raise FloatingPointError("nonfinite logits")
    cr,cd=(out["clean_"+s].argmax(-1) for s in ("recipient","donor"))
    metrics={k:score(v,arr["recipient_truth"],arr["donor_truth"],arr["reset_mask"],cr,cd) for k,v in out.items()}
    effects={}
    base=metrics["clean_recipient"]["donor_exact_signatures"]
    for cut in CUTS:
        name=f"suffix{cut}"
        d=metrics[name]["donor_exact_signatures"]
        sh=[metrics[f"{name}_sham{i}"]["donor_exact_signatures"] for i in range(4)]
        g=metrics[name+"_guided"]["donor_exact_signatures"]
        common=dict(donor=d,shams=sh,guided=g,raw_same=metrics[name+"_same"]["donor_exact_signatures"],
            alt=metrics[name+"_alt"]["donor_exact_signatures"],reset_corruption=metrics[name]["reset_corruption"],
            reset_recovery=metrics[name]["reset_recovery"],selected_scalars=receipts[name]["selected_count_per_case"],
            guided_counts=receipts[name+"_guided"]["counts"],
            mean_donor_displacement=float(np.mean([v["donor_displacement"] for v in receipts[name]["per_case"]])),
            mean_raw_same_displacement=float(np.mean([v["donor_displacement"] for v in receipts[name+"_same"]["per_case"]])))
        shvar=[f"{s-base}/{n}" for s in sh]+[f"{sh[i]-sh[i+1]}/{n}" for i in (0,2)]+[f"{g-base}/{n}"]
        effects[name+"_guided"]=dict(common,paired_effect=f"{d-g}/{n}",sham_effects=shvar)
        effects[name+"_random"]=dict(common,paired_effect=f"{4*d-sum(sh)}/{4*n}",sham_effects=shvar)
    fidelity={k:int((out["clean_"+k].argmax(-1)==arr[("recipient" if k in ("recipient","same") else "donor")+"_truth"]).all(1).sum())
              for k in states}
    cache={name:dict(shape=list(t.shape),bytes_per_prefix=t.numel()*t.element_size()//n) for name,t in cache_components(rec)}
    data=dict(conditions=np.asarray(list(out)),logits=np.stack(list(out.values())),
              full_recipient=full["recipient"],full_donor=full["donor"],fp32_recipient=fp32["recipient"],
              fp32_donor=fp32["donor"],recipient_truth=arr["recipient_truth"],donor_truth=arr["donor_truth"],reset_mask=arr["reset_mask"])
    return dict(effects=effects,conditions=metrics,geometry=receipts,parity=parity,structural_errors=errors,
                fidelity=dict(counts=fidelity,passed=min(fidelity.values())>=58),cache=cache),data

def root(job):
    arm,seed,out,r=job;folder=Path(out)/f"seed{seed}";folder.mkdir(exist_ok=False)
    started=time.perf_counter();result=dict(arm=arm,seed=seed,budget=STEPS,calibration={})
    try:
        model=make_model(arm,seed,hidden=32,layers=2,loops=2)
        result["parameters"]=sum(p.numel() for p in model.parameters())
        rng=torch.Generator().manual_seed(seed+1000)
        opt=torch.optim.AdamW(model.parameters(),lr=.003,betas=(.9,.95),eps=1e-8,weight_decay=.01)
        cal=arrays(r,"calibration");losses=[]
        for step in range(1,STEPS+1):
            model.train();xs,ys=batch(r["training_heads"],rng)
            opt.zero_grad(set_to_none=True);p=model.forward_fixed_loop(xs,ys)
            if not torch.isfinite(p.loss):raise FloatingPointError("nonfinite loss")
            p.loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
            if step==1 or step%128==0:losses.append(dict(step=step,loss=float(p.loss.detach())))
            if step in REG["training"]["checkpoints"]:
                z=helper.clean(model,cal)
                counts={k:int((z[k].argmax(-1)==cal[k+"_truth"]).all(1).sum()) for k in ("recipient","donor")}
                result["calibration"][str(step)]=counts
                np.savez_compressed(folder/f"cal_{step}.npz",**z,recipient_truth=cal["recipient_truth"],donor_truth=cal["donor_truth"])
        write_json(folder/"losses.json",losses)
        np.savez_compressed(folder/"checkpoint.npz",**{k:v.detach().cpu().numpy() for k,v in model.state_dict().items()})
        details,data=evaluate(model,arrays(r,"development"),seed)
        np.savez_compressed(folder/"outputs.npz",**data);write_json(folder/"details.json",details)
        result.update(effects=details["effects"],fidelity=details["fidelity"],structural_errors=details["structural_errors"],parity=details["parity"])
    except Exception as exc:
        result["error"]=repr(exc);(folder/"traceback.txt").write_text(traceback.format_exc())
    result["wall_seconds"]=time.perf_counter()-started
    write_json(folder/"result.json",result);print(json.dumps(result),flush=True);return result

def main():
    p=argparse.ArgumentParser();p.add_argument("--arm",choices=ARMS,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=2);a=p.parse_args();out=a.output;out.mkdir(parents=True,exist_ok=False)
    r=rosters();write_json(out/"ROSTER.json",r);write_json(out/"TASK_AUDIT.json",audit(r))
    old=json.loads((PREV/"results"/f"{a.arm}.json").read_text())
    oldrows=[dict(seed=x["seed"],effects={"prior":x["effects"]["suffix4"]}) for x in old["development"]]
    prior=planner_spec(a.arm,"prior",oldrows);prior["experiment_id"]="MLT03/prior-proxy/"+a.arm
    assert sha(OLD/"evalmath_preflight.py")==json.loads((OLD/"EVALMATH_SOURCE.json").read_text())["sha256"]
    plan(prior,out,"PRIOR_PREFLIGHT")
    sources=[HERE/n for n in ("run.py","task.py","guided.py","test_mlt03.py","REGISTRATION.json","PROTOCOL.md")]+[PREV/"run.py"]+[OLD/n for n in ("adapter.py","experiment.py","tasks.py","UPSTREAM_SOURCE.json","evalmath_preflight.py")]
    write_json(out/"ENVIRONMENT.json",dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
       python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,platform=platform.platform(),
       source_sha256={str(p.relative_to(HERE.parent)):sha(p) for p in sources},confirmation_authorized=0))
    with ProcessPoolExecutor(max_workers=a.workers,mp_context=get_context("spawn"),initializer=configure_cpu) as pool:
        rows=list(pool.map(root,[(a.arm,s,str(out),r) for s in SEEDS]))
    decisions={}
    if all("effects" in x for x in rows):
        for name in rows[0]["effects"]:decisions[name]=plan(planner_spec(a.arm,name,rows),out,name+"_PREFLIGHT")
    bad=any(x.get("error") or x.get("structural_errors") for x in rows)
    summary=dict(arm=a.arm,roots=rows,planner=decisions,task_audit=audit(r),errors=bool(bad),verdict="REDESIGN_OR_PILOT_ONLY",confirmation_models=0)
    write_json(out/"SUMMARY.json",summary)
    print("MLT03_SUMMARY "+json.dumps(summary),flush=True)
    print("MLT03_MANIFEST "+str(helper.manifest(out)),flush=True)
    return int(bad)

if __name__=="__main__":raise SystemExit(main())
