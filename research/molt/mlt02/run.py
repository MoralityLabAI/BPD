"""MLT02 registered clean calibration and suffix-cut development pilot."""
from __future__ import annotations
import argparse, hashlib, itertools, json, os, platform, subprocess, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "mlt01"
sys.path.insert(0, str(OLD))
from adapter import ARMS, cache_components, clone_state, continue_fixed, graft_state, make_model, prefill_fixed, state_digest
from experiment import configure_cpu, load_roster, map_cache, score, sha, write_json
from tasks import CONTINUATIONS, SYMBOLS, execute, prefix, split_word, training_arrays, evaluation_arrays
from evalmath_preflight import preflight

REG = json.loads((HERE / "REGISTRATION.json").read_text())
BUDGETS = REG["budgets"]
CAL = REG["calibration_seeds"]
DEV = REG["development_seeds"]
N = REG["development"]["pairs"]
THRESH = 58

def key(*parts):
    return hashlib.sha256("/".join(map(str, parts)).encode()).hexdigest()

def pair_roster(words, tag):
    pools = {s: sorted([(b,w) for w in words for b in (0,1) if execute(b,w)==s],
                        key=lambda t:key("MLT02",tag,s,*t)) for s in (0,1)}
    assert min(map(len,pools.values())) >= N
    pairs=[]
    for i in range(N):
        s=i%2
        def entry(state):
            b,w=pools[state][i]
            return dict(initial=b,word=w,state=state,tokens=prefix(b,w))
        pairs.append(dict(pair_id=f"{tag}-{i:03}",recipient=entry(s),donor=entry(1-s)))
    tuples=[(p[k]["initial"],p[k]["word"]) for p in pairs for k in ("recipient","donor")]
    assert len(set(tuples))==2*N
    return pairs

def rosters():
    old=load_roster()
    seen={p[k]["word"] for p in old["development_pairs"] for k in ("recipient","donor")}
    old_train=set(old["training_words"])
    cal=sorted(old_train,key=lambda w:key("MLT02","cal",w))[:REG["calibration"]["words"]]
    train=sorted(old_train-set(cal))
    dev=sorted(w for tup in itertools.product(SYMBOLS,repeat=5)
               if split_word(w:="".join(tup))=="development" and w not in seen)
    assert len(dev)==91 and not (set(train)&set(cal) or set(train)&set(dev) or set(cal)&set(dev) or seen&set(dev))
    return dict(training_words=train,calibration_words=cal,development_words=dev,
                calibration_pairs=pair_roster(cal,"cal"),development_pairs=pair_roster(dev,"dev"),
                prior_scored_words=sorted(seen))

def eval_roster(r,stage):
    return dict(training_words=r["training_words"],development_pairs=r[stage+"_pairs"])

@torch.no_grad()
def clean(model, arr):
    model.eval()
    n,c=len(arr["recipient"]),len(CONTINUATIONS)
    suf=torch.from_numpy(np.tile(arr["suffixes"],(n,1))).long()
    idx=torch.from_numpy(np.tile(arr["read_positions"],n)).long()
    outs={}
    for side in ("recipient","donor"):
        p=torch.from_numpy(arr[side]).long()
        x=torch.cat((p.repeat_interleave(c,0),suf),1)
        ys=[]
        for start in range(0,len(x),256):
            stop=min(start+256,len(x))
            z=model.forward_fixed_loop(x[start:stop]).logits
            ys.append(z[torch.arange(stop-start),p.shape[1]+idx[start:stop]].cpu().numpy())
        outs[side]=np.concatenate(ys).reshape(n,c,-1)
    return outs

def fidelity(outs, arr):
    counts={s:int((outs[s].argmax(-1)==arr[s+"_truth"]).all(1).sum()) for s in ("recipient","donor")}
    return dict(counts=counts,passed=min(counts.values())>=THRESH)

def choose_budget(rows):
    if len(rows)!=len(CAL) or any(r.get("error") for r in rows):
        return None
    for budget in BUDGETS:
        if all(r["budgets"][str(budget)]["passed"] for r in rows):
            return budget
    return None

@torch.no_grad()
def suffix_graft(rec,donor,cut,selector="all",sham_seed=None):
    """Use MLT01 geometry on a suffix view, then copy it into the complete cache."""
    if cut<1 or cut>rec["position"] or rec["position"]!=donor["position"]:
        raise ValueError("invalid cut or mismatched prefix")
    r,d=(map_cache(s,lambda x:x[:,-cut:].clone()) for s in (rec,donor))
    graft,receipt=graft_state(r,d,positions="all",selector=selector,sham_seed=sham_seed)
    out=clone_state(rec)
    src=dict(cache_components(rec)); dst=dict(cache_components(out))
    got=dict(cache_components(graft))
    selected=set(receipt["selected_components"])
    for name,tensor in dst.items():
        if name in selected:
            tensor[:,-cut:]=got[name]
            assert torch.equal(tensor[:,:-cut],src[name][:,:-cut])
        else:
            assert torch.equal(tensor,src[name])
    receipt.update(cut=cut,recipient_sha256=state_digest(rec),donor_sha256=state_digest(donor),
                   graft_sha256=state_digest(out),untouched_exact=True)
    return out,receipt

def contrasts(arm):
    return [(f"suffix{c}",c,"all") for c in REG["evaluation"]["cuts"]]+(
        [("suffix4_encoder",4,"encoder"),("suffix4_decoder",4,"decoder")] if arm=="umolt" else [])

@torch.no_grad()
def evaluate(model,arr,seed,arm):
    fp32=clean(model,arr)
    model.double()
    full=clean(model,arr)
    n,c=len(arr["recipient"]),len(CONTINUATIONS)
    suffix=torch.from_numpy(np.tile(arr["suffixes"],(n,1))).long()
    idx=torch.from_numpy(np.tile(arr["read_positions"],n)).long()
    _,rec=prefill_fixed(model,torch.from_numpy(arr["recipient"]).long())
    _,donor=prefill_fixed(model,torch.from_numpy(arr["donor"]).long())
    orig=[state_digest(rec),state_digest(donor)]
    def run(state):
        expanded=map_cache(state,lambda x:x.repeat_interleave(c,0))
        z,_=continue_fixed(model,suffix,expanded)
        return z[torch.arange(n*c),idx].cpu().numpy().reshape(n,c,-1)
    out={"clean_recipient":run(rec),"clean_donor":run(donor)}
    receipts={}
    for name,target in [("identity",rec),("full_donor",donor)]:
        st,receipts[name]=graft_state(rec,target,positions="all")
        out[name]=run(st)
    same=map_cache(rec,lambda x:x.roll(2,dims=0))
    for j,(name,cut,selector) in enumerate(contrasts(arm)):
        for label,target,ss in [(name,donor,None),(name+"_same",same,None)]+[
            (f"{name}_sham{i}",donor,seed*10000+j*100+i) for i in range(4)]:
            st,receipts[label]=suffix_graft(rec,target,cut,selector,ss)
            out[label]=run(st)
    errors=[]
    parity={"saved_cache_hashes_unchanged":orig==[state_digest(rec),state_digest(donor)]}
    for side in ("recipient","donor"):
        z=out["clean_"+side]
        parity[side+"_max_abs_logit_error"]=float(np.max(np.abs(full[side]-z)))
        parity[side+"_argmax_disagreements"]=int((full[side].argmax(-1)!=z.argmax(-1)).sum())
        parity[side+"_fp32_vs_fp64_argmax_disagreements"]=int((fp32[side].argmax(-1)!=full[side].argmax(-1)).sum())
        if parity[side+"_max_abs_logit_error"]>2e-5 or parity[side+"_argmax_disagreements"]:
            errors.append(side+" full/cache parity")
    for name,side in [("identity","recipient"),("full_donor","donor")]:
        parity[name+"_max_abs_logit_error"]=float(np.max(np.abs(out[name]-out["clean_"+side])))
        if parity[name+"_max_abs_logit_error"]!=0: errors.append(name+" exact replay")
    if not parity["saved_cache_hashes_unchanged"]: errors.append("saved cache mutated")
    for name,r in receipts.items():
        if max(r["max_component_relative_radius_error"],r["max_component_relative_displacement_error"])>2e-6:
            errors.append(name+" geometry")
    if not all(np.isfinite(z).all() for z in out.values()): raise FloatingPointError("nonfinite output")
    cr,cd=(out["clean_"+s].argmax(-1) for s in ("recipient","donor"))
    metrics={k:score(v,arr["recipient_truth"],arr["donor_truth"],arr["reset_mask"],cr,cd) for k,v in out.items()}
    effects={}
    for name,_,_ in contrasts(arm):
        d=metrics[name]["donor_exact_signatures"]
        sh=[metrics[f"{name}_sham{i}"]["donor_exact_signatures"] for i in range(4)]
        baseline=metrics["clean_recipient"]["donor_exact_signatures"]
        effects[name]=dict(donor=d,shams=sh,paired_effect=f"{4*d-sum(sh)}/{4*n}",
            sham_effects=[f"{s-baseline}/{n}" for s in sh]+[f"{sh[i]-sh[i+1]}/{n}" for i in (0,2)],
            reset_corruption=metrics[name]["reset_corruption"],reset_recovery=metrics[name]["reset_recovery"],
            selected_scalars=receipts[name]["selected_count_per_case"])
    cache={name:{"shape":list(t.shape),"bytes_per_prefix":t.numel()*t.element_size()//n}
           for name,t in cache_components(rec)}
    arrays=dict(conditions=np.asarray(list(out)),logits=np.stack(list(out.values())),
        full_recipient=full["recipient"],full_donor=full["donor"],
        fp32_recipient=fp32["recipient"],fp32_donor=fp32["donor"],recipient_truth=arr["recipient_truth"],
        donor_truth=arr["donor_truth"],reset_mask=arr["reset_mask"])
    return dict(effects=effects,conditions=metrics,geometry=receipts,parity=parity,structural_errors=errors,
                fidelity=fidelity({"recipient":out["clean_recipient"],"donor":out["clean_donor"]},arr),
                cache=cache),arrays

def root(job):
    arm,stage,seed,budget,out,r=job
    folder=Path(out)/f"{stage}_{seed}"
    folder.mkdir(parents=True,exist_ok=False)
    started=time.perf_counter()
    result=dict(arm=arm,stage=stage,seed=seed,budget=budget,budgets={})
    try:
        model=make_model(arm,seed,hidden=32,layers=2,loops=2)
        result["parameters"]=sum(p.numel() for p in model.parameters())
        xs,ys=map(torch.from_numpy,training_arrays(r))
        arr=evaluation_arrays(eval_roster(r,stage))
        rng=torch.Generator().manual_seed(seed+1000)
        opt=torch.optim.AdamW(model.parameters(),lr=.003,betas=(.9,.95),eps=1e-8,weight_decay=.01)
        losses=[]
        for step in range(1,budget+1):
            model.train()
            ii=torch.randint(len(xs),(64,),generator=rng)
            opt.zero_grad(set_to_none=True)
            p=model.forward_fixed_loop(xs[ii],ys[ii])
            if not torch.isfinite(p.loss): raise FloatingPointError("nonfinite loss")
            p.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            if step==1 or step%128==0 or step==budget:
                losses.append(dict(step=step,loss=float(p.loss.detach())))
            if stage=="calibration" and step in BUDGETS:
                z=clean(model,arr)
                result["budgets"][str(step)]=fidelity(z,arr)
                np.savez_compressed(folder/f"clean_{step}.npz",**z,recipient_truth=arr["recipient_truth"],donor_truth=arr["donor_truth"])
                np.savez_compressed(folder/f"checkpoint_{step}.npz",**{k:v.detach().cpu().numpy() for k,v in model.state_dict().items()})
        write_json(folder/"losses.json",losses)
        if stage=="development":
            np.savez_compressed(folder/"checkpoint.npz",**{k:v.detach().cpu().numpy() for k,v in model.state_dict().items()})
            details,arrays=evaluate(model,arr,seed,arm)
            np.savez_compressed(folder/"outputs.npz",**arrays)
            write_json(folder/"details.json",details)
            result.update(effects=details["effects"],fidelity=details["fidelity"],structural_errors=details["structural_errors"],parity=details["parity"])
    except Exception as e:
        result["error"]=repr(e)
        (folder/"traceback.txt").write_text(traceback.format_exc())
    result["wall_seconds"]=time.perf_counter()-started
    write_json(folder/"result.json",result)
    print(json.dumps(result),flush=True)
    return result

def planner_spec(arm,name,rows):
    return dict(schema_version=1,experiment_id=f"MLT02/{arm}/{name}",
        independent_unit="fresh trained development model seed",alpha="0.05",scientific_min_effect="0.10",
        target_effect="0.25",measurement_resolution="1/256",sham_quantile="0.95",sham_confidence="0.95",
        planned_comparisons=14,confirm_units_planned=64,external_sham_floor=None,
        pilot_from_development_only=True,heldout_sealed=False,units_independent=True,
        pilot=[dict(unit_id=f"{arm}-{x['seed']}",paired_effect=x["effects"][name]["paired_effect"],
                    sham_effects=x["effects"][name]["sham_effects"]) for x in rows])

def plan(spec,folder,label):
    write_json(folder/f"{label}_input.json",spec)
    proc=subprocess.run([sys.executable,str(OLD/"evalmath_preflight.py"),"--pilot",str(folder/f"{label}_input.json"),"--out",str(folder/f"{label}_output.json"),"--strict"],capture_output=True,text=True)
    write_json(folder/f"{label}_exit.json",dict(strict=True,exit_code=proc.returncode,stdout=proc.stdout,stderr=proc.stderr))
    if proc.returncode not in (0,2): raise RuntimeError("EvalMath preflight execution failed")
    output=json.loads((folder/f"{label}_output.json").read_text())
    assert output==preflight(spec)
    return output

def manifest(folder):
    files={str(p.relative_to(folder)):dict(bytes=p.stat().st_size,sha256=sha(p))
           for p in sorted(folder.rglob("*")) if p.is_file() and p.name!="MANIFEST.json"}
    write_json(folder/"MANIFEST.json",dict(schema="MLT02/sha256/v1",files=files))
    for rel,expected in files.items():
        p=folder/rel
        assert p.stat().st_size==expected["bytes"] and sha(p)==expected["sha256"]
    return len(files)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--arm",choices=ARMS,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=2);args=p.parse_args()
    out=args.output;out.mkdir(parents=True,exist_ok=False)
    arm=args.arm;r=rosters()
    write_json(out/"ROSTER.json",r)
    lock=json.loads((OLD/"EVALMATH_SOURCE.json").read_text())
    assert sha(OLD/"evalmath_preflight.py")==lock["sha256"]
    spec=json.loads((OLD/"results/pilot"/f"PREFLIGHT_INPUT_{arm}.json").read_text())
    spec.update(experiment_id=f"MLT02/prior-proxy/{arm}",planned_comparisons=14,heldout_sealed=False)
    prior=plan(spec,out,"PRIOR_PREFLIGHT")
    sources=[HERE/"run.py",HERE/"REGISTRATION.json",HERE/"PROTOCOL.md",HERE/"test_mlt02.py",
             *[OLD/n for n in ("adapter.py","tasks.py","experiment.py","TASK_ROSTER.json","UPSTREAM_SOURCE.json","EVALMATH_SOURCE.json","evalmath_preflight.py")]]
    write_json(out/"ENVIRONMENT.json",dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,platform=platform.platform(),
        cpu_count=os.cpu_count(),source_sha256={str(p.relative_to(HERE.parent)):sha(p) for p in sources},
        prior_decision=prior["decision"],confirmation_authorized=0))
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=get_context("spawn"),initializer=configure_cpu) as pool:
        cal=list(pool.map(root,[(arm,"calibration",s,max(BUDGETS),str(out),r) for s in CAL]))
        budget=choose_budget(cal)
        write_json(out/"CALIBRATION.json",dict(rows=cal,selected_budget=budget,admitted=budget is not None))
        dev=list(pool.map(root,[(arm,"development",s,budget,str(out),r) for s in DEV])) if budget else []
    decisions={}
    if len(dev)==len(DEV) and all("effects" in x for x in dev):
        for name,_,_ in contrasts(arm):
            decisions[name]=plan(planner_spec(arm,name,dev),out,name+"_PREFLIGHT")["decision"]
    bad=any(x.get("error") or x.get("structural_errors") for x in cal+dev)
    summary=dict(arm=arm,calibration=cal,selected_budget=budget,development=dev,planned_development_seeds=DEV,
                 planner=decisions,errors=bool(bad),verdict="REDESIGN_OR_PILOT_ONLY",confirmation_models=0,
                 scope="new development pilot; no sealed readout")
    write_json(out/"SUMMARY.json",summary)
    print("MLT02_SUMMARY "+json.dumps(summary),flush=True)
    print("MLT02_MANIFEST "+str(manifest(out)),flush=True)
    return int(bad)

if __name__=="__main__":
    raise SystemExit(main())
