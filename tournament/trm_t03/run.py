"""BPD-T03: additive development runner reusing the native T02 references."""
import argparse,hashlib,itertools,json,resource,time
from pathlib import Path
import numpy as np
import torch
from tournament.trm_ci.collection import (ACTION_DOSES,EDIT_ACTIONS,action_directions,audit_dose,
    collect_discovery,target_effects,flat_state,seed_for)
from tournament.trm_ci.teacher import capture_boundary,fit_teacher,full_probabilities,story_episode_metrics
from tournament.trm_ci.tasks import make_cases,TASK_SPECS
from tournament.trm_ci.v1_adapter import fit_v1
from tournament.trm_ci.surrogates import fit_surrogate
from tournament.trm_ci.vendor.evalmath_preflight import preflight
from . import reduced
from .tasks import NEW,generate,train
TASKS=NEW+("sudoku4","arc_style","storyworld")
FAMILIES=("v1","v2","v2b","v2c")
ARMS=FAMILIES+("old_v2","old_v2b","old_v2c","pca","adjoint","random_basis","full_rank","zero","native_jvp")
CONFIG={"boundary_depth":2,"fit_horizons":[1,2,4],"evaluation_horizons":[2,6,14,30,62],
        "projection_dimensions":16,"projection_scale_floor":.05,"full_head_parity_tolerance":1e-6}
ROOTS=4;N_DISC=12;N_EVAL=8;DOSE=.5;MEANINGFUL=1e-6
def sha(b): return hashlib.sha256(b).hexdigest()
def write(path,obj):
    b=(json.dumps(obj,sort_keys=True,allow_nan=False,indent=2)+"\n").encode();Path(path).write_bytes(b);return sha(b)
def arr(v): return v.detach().cpu().double().numpy()
def initial_delta(h,l,d):
    dh,dl=d;return np.concatenate((arr(h+dh-h).reshape(-1),arr(l+dl-l).reshape(-1)))
def v1_predict(m,x,h,l,a,k,pos):
    if k<=32: return m.predict(x,h,l,a,k,pos)
    # Identical static masks, carried H/L, bounded physical invocation schedule.
    with torch.no_grad():
        x,h,l=m._initial(x,h,l);b=len(h);dh,dl=m.action_deltas[a]
        x=torch.cat((x,x));h=torch.cat((h,h+dh));l=torch.cat((l,l+dl))
        m.counters["prediction_requests"]+=1
        while k:
            n=min(k,32);h,l=m._rollout(x,h,l,n,phase="prediction");k-=n
        p=m._probabilities(h,m._queries(pos),phase="prediction")
        v=(p[b:]-p[:b]).reshape(b,-1).cpu().numpy()
        return v[0] if b==1 else v
def jvp_predict(m,x,h,l,deltas,positions,horizons):
    from torch.nn.attention import SDPBackend,sdpa_kernel
    pos=torch.tensor(positions)+m.puzzle_emb_len
    def future(zh,zl):
        outs=[]
        for k in range(1,max(horizons)+1):
            zh,zl=m.act_step(zh,zl,x)
            if k in horizons: outs.append(m.lm_head(zh[:,pos]).softmax(-1).reshape(len(zh),-1))
        return torch.stack(outs,dim=1)
    result={}
    with sdpa_kernel(SDPBackend.MATH):
        for a in ("component_plus","random_plus"):
            dh,dl=deltas[a]
            _,v=torch.autograd.functional.jvp(future,(h,l),(dh[None].expand_as(h),dl[None].expand_as(l)),strict=False)
            v=arr(v);result[a]=v;result[a.replace("plus","minus")]=-v
    return result
def batches(task,seed):
    if task in NEW:
        m,training=train(task,seed,updates=256)
        dis=generate(task,seed+3,N_DISC,"discovery");ev=generate(task,seed+4,N_EVAL,"eval")
    else:
        m,training=fit_teacher(task,seed,updates=128,batch_size=16)
        dis=make_cases(task,seed,N_DISC,"discovery");ev=make_cases(task,seed,N_EVAL,"eval")
    if set(dis.case_ids)&set(ev.case_ids) or set(training["training_case_ids"])&set(ev.case_ids): raise ValueError("case overlap")
    if task!="storyworld" and (set(dis.group_ids)&set(ev.group_ids) or set(training["training_group_ids"])&set(ev.group_ids)): raise ValueError("group overlap")
    return m,training,dis,ev
@torch.no_grad()
def competence(m,batch,task):
    x,h,l=capture_boundary(m,batch,0);res={}
    for depth in range(1,65):
        h,l=m.act_step(h,l,x)
        if depth not in (4,8,16,32,64): continue
        p=full_probabilities(m,h,batch)
        n=4 if task=="blc_permutation" else 8 if task in NEW else TASK_SPECS[task]["n_classes"]
        ok=p[:,:,2:2+n].argmax(-1)==batch.gold
        row={"exact":int(ok.all(-1).sum()),"n":len(batch),"token_accuracy":float(ok.float().mean()),
             "full_head_exact":int((p.argmax(-1)==batch.gold+2).all(-1).sum())}
        if task=="sudoku4":
            row["blank_accuracy"]=float(ok[batch.blank_mask].float().mean())
            row["clue_preservation"]=float(ok[~batch.blank_mask].float().mean())
        if task in NEW:
            row["by_subtask"]={}
            for i,detail in enumerate(batch.metadata["case_details"]):
                key=str(detail.get("task_depth",detail.get("cycle_length","absorb")))
                g=row["by_subtask"].setdefault(key,{"exact":0,"n":0});g["exact"]+=int(ok[i].all());g["n"]+=1
        res[str(depth)]=row
    return res
def root(task,index,out):
    started=time.monotonic();seed=seed_for("BPD-T03-20261205-r1",task,index)
    folder=out/f"root-{index}";folder.mkdir()
    m,training,dis,ev=batches(task,seed)
    torch.save(m.state_dict(),folder/"teacher.pt");write(folder/"training.json",training)
    deltas,di=action_directions(m,seed_for(seed,"actions"),DOSE,.2)
    corpus,edges,proj,discovery=collect_discovery(m,dis,deltas,f"{task}/{index}",CONFIG,seed_for(seed,"projection"))
    states=capture_boundary(m,ev,2);audit=audit_dose(m,states,deltas,ev.case_ids,1e-6)
    if not audit["all_passed"] or not discovery["dose_audit"]["all_passed"]: raise ValueError("dose or parity failure")
    d,r,acts=reduced.pair_states(edges,deltas,tuple(ACTION_DOSES),4)
    initial=[];doses=[]
    for i in range(len(dis)):
        for a in EDIT_ACTIONS:
            rec=next(q for q in corpus.regression_examples if q["case_id"]==dis.case_ids[i] and q["horizon"]==1 and tuple(q["doses"])==ACTION_DOSES[a])
            initial.append(rec["initial_features"]);doses.append(rec["doses"])
    models={};failures={};fits={};timing={}
    def fit(name,fn):
        t=time.monotonic()
        try: models[name]=fn()
        except Exception as e: failures[name]=f"{type(e).__name__}: {e}"
        timing[name]=time.monotonic()-t
    fit("v1",lambda:fit_v1(m,edges,deltas,steps=64,batch_size=8,rank=8,seed=seed_for(seed,"v1")))
    for old in ("v2","v2b","v2c"):
        fit("old_"+old,lambda old=old:fit_surrogate(old,corpus,seed_for(seed,old),steps=64))
    for name,mode in (("v2","joint"),("pca","pca"),("adjoint","adjoint"),("random_basis","random"),("full_rank","full")):
        fit(name,lambda mode=mode:reduced.Reduced(d,r,rank=8,mode=mode,seed=seed_for(seed,mode)))
    fit("v2b",lambda:reduced.ContextResponse(models["v2"],initial,doses))
    fit("v2c",lambda:reduced.PairedDictionary(models["v2"],r,f"{task}/{index}",seed_for(seed,"dict")))
    for name,mod in models.items():
        if name=="v1": fits[name]=mod.summary();torch.save(mod.export_state(),folder/"v1.pt")
        elif name.startswith("old_"): fits[name]=mod.summary;write(folder/(name+".json"),mod.export_state())
        elif isinstance(mod,reduced.Reduced):
            fits[name]=mod.summary;np.savez_compressed(folder/(name+".npz"),E=mod.E,A=mod.A,C=mod.C)
        elif name=="v2b":
            fits[name]={"first_step_parameters":int(mod.B.size),"parent":mod.red.summary};np.savez_compressed(folder/"v2b.npz",B=mod.B)
        else:
            fits[name]={"dictionary":mod.model.training_exposure(),"parameter_count":mod.model.parameter_count,
                        "initial_loss":mod.history["checkpoints"][0]["objective"],"final_loss":mod.history["checkpoints"][-1]["objective"]}
            write(folder/"v2c.json",{"scale":mod.scale,"snapshot":mod.model.snapshot()})
    x,h,l=states;hs=CONFIG["evaluation_horizons"]
    preds={name:[] for name in ARMS};errors={name:[] for name in ARMS};jvps={}
    try:
        for i in range(len(ev)): jvps[i]=jvp_predict(m,x[i:i+1],h[i:i+1],l[i:i+1],deltas,ev.query_positions,hs)
    except Exception as e: failures["native_jvp"]=f"{type(e).__name__}: {e}"
    keys=[]
    for i,cid in enumerate(ev.case_ids):
        xp,hp,lp=(v[i:i+1] for v in states);feature=proj.transform(flat_state(xp,hp,lp))
        for a in EDIT_ACTIONS:
            dd=initial_delta(hp[0],lp[0],deltas[a])
            for j,k in enumerate(hs):
                keys.append((i,cid,a,k))
                for name in ARMS:
                    try:
                        if name=="zero": val=np.zeros(len(ev.query_positions)*11)
                        elif name=="native_jvp": val=jvps[i][a][0,j]
                        elif name not in models: raise ValueError(failures.get(name,"fit failed"))
                        elif name=="v1": val=v1_predict(models[name],xp,hp,lp,a,k,ev.query_positions)
                        elif name.startswith("old_"): val=models[name].predict(feature,a,k)
                        elif name=="v2b": val=models[name].predict(feature,ACTION_DOSES[a],k)
                        else: val=models[name].predict(dd,k)
                        val=reduced.bounded(val).reshape(-1)
                        if val.size!=len(ev.query_positions)*11: raise ValueError("output shape")
                        preds[name].append(val.tolist());errors[name].append(None)
                    except Exception as e: preds[name].append(None);errors[name].append(f"{type(e).__name__}: {e}")
    commitment=write(folder/"predictions.json",{"keys":keys,"predictions":preds,"failures":errors})
    native=target_effects(m,ev,states,deltas,hs)
    targets=[native[(a,k)][0][i].reshape(-1).astype(np.float64).tolist() for i,cid,a,k in keys]
    losses={n:[4. if v is None else float(np.mean((np.asarray(v)-t)**2)) for v,t in zip(preds[n],targets)] for n in ARMS}
    result={"root":f"{task}/{index}","phase":"calibration" if index<2 else "comparison","seed":seed,
        "prediction_commitment_sha256":commitment,"teacher_sha256":sha((folder/"teacher.pt").read_bytes()),
        "mean_loss":{n:float(np.mean(v)) for n,v in losses.items()},
        "horizon_loss":{n:{str(k):float(np.mean([v[j] for j,key in enumerate(keys) if key[3]==k])) for k in hs} for n,v in losses.items()},
        "action_loss":{n:{a:float(np.mean([v[j] for j,key in enumerate(keys) if key[2]==a])) for a in EDIT_ACTIONS} for n,v in losses.items()},
        "failed_rows":{n:sum(v is None for v in preds[n]) for n in ARMS},"competence":competence(m,ev,task),
        "fit_summaries":fits,"fit_failures":failures,"fit_wall_seconds":timing,
        "discovery_outer_example_calls":discovery["native_outer_example_calls"],
        "evaluation_target_outer_example_calls":len(ev)*len(ACTION_DOSES)*max(hs),
        "native_jvp_calls_attempted_upper_bound":len(ev)*2,"native_jvp_horizon":max(hs),
        "source_data":{"train_case_ids":training["training_case_ids"],"discovery_case_ids":list(dis.case_ids),
        "evaluation_case_ids":list(ev.case_ids),"discovery_groups":list(dis.group_ids),"eval_groups":list(ev.group_ids)},
        "dose_audit":audit,"discovery_dose_audit":discovery["dose_audit"],"direction_info":di,
        "wall_seconds":time.monotonic()-started,"process_peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    if task=="storyworld": result["story_episodes"]=story_episode_metrics(m,seed,n=8,depth=16)
    if "v1" in models: result["fit_summaries"]["v1"]=models["v1"].summary()
    write(folder/"targets.json",{"keys":keys,"target_effect":targets,"losses":losses})
    np.savez_compressed(folder/"paired_discovery.npz",d=d,r=r,initial=np.stack(initial),doses=np.asarray(doses))
    np.savez_compressed(folder/"projection.npz",matrix=proj.matrix,mean=proj.mean,scale=proj.scale)
    torch.save({"inputs":ev.inputs,"gold":ev.gold,"query_positions":ev.query_positions,"deltas":deltas},folder/"evaluation.pt")
    write(folder/"summary.json",result)
    print("ROOT",json.dumps({"root":result["root"],"mean_loss":result["mean_loss"],"failed":result["failed_rows"],
        "competence":result["competence"],"seconds":result["wall_seconds"]},sort_keys=True),flush=True)
    return result
def plan(task,roots):
    result={}
    for left,right in itertools.combinations(FAMILIES,2):
        pilot=[]
        for r in roots:
            g=r["action_loss"];p=g[right]["random_plus"]-g[left]["random_plus"];m=g[right]["random_minus"]-g[left]["random_minus"]
            pilot.append({"unit_id":r["root"],"paired_effect":str((r["mean_loss"][right]-r["mean_loss"][left])/4),"sham_effects":[str((p-m)/8)]})
        spec={"schema_version":1,"experiment_id":f"BPD-T03/{task}/{left}-{right}","independent_unit":"independently trained teacher root",
            "alpha":"0.05","scientific_min_effect":str(MEANINGFUL/4),"target_effect":str(1e-5/4),"measurement_resolution":str(1e-12/4),
            "sham_quantile":"0.95","sham_confidence":"0.95","planned_comparisons":36,"confirm_units_planned":64,
            "pilot":pilot,"pilot_from_development_only":True,"heldout_sealed":False,"units_independent":True}
        result[left+"_"+right]={"input":spec,"output":preflight(spec)}
    return result
def main():
    p=argparse.ArgumentParser();p.add_argument("--task",choices=TASKS,required=True);p.add_argument("--output",required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    write(out/"registration.json",{"task":a.task,"config":CONFIG,"roots":ROOTS,"discovery_cases":N_DISC,"evaluation_cases":N_EVAL,
        "dose":DOSE,"arms":ARMS,"structural":reduced.structural(),"torch":torch.__version__,"numpy":np.__version__,
        "source_sha256":{str(p):sha(p.read_bytes()) for p in sorted(Path(__file__).parent.glob("*.py"))},
        "evidence_class":"native_development_pilot","confirmation":False})
    roots=[root(a.task,i,out) for i in range(2)]
    pre=plan(a.task,roots);write(out/"preflight.json",pre)
    roots.extend(root(a.task,i,out) for i in range(2,ROOTS));comp=roots[2:]
    result={"task":a.task,"calibration_roots":2,"comparison_roots":len(comp),
        "rows_per_arm":len(comp)*N_EVAL*len(EDIT_ACTIONS)*len(CONFIG["evaluation_horizons"]),
        "mean_loss":{n:float(np.mean([r["mean_loss"][n] for r in comp])) for n in ARMS},
        "horizon_loss":{n:{str(k):float(np.mean([r["horizon_loss"][n][str(k)] for r in comp])) for k in CONFIG["evaluation_horizons"]} for n in ARMS},
        "failed_rows":{n:sum(r["failed_rows"][n] for r in comp) for n in ARMS},
        "competence":{k:{"exact":sum(r["competence"][k]["exact"] for r in comp),"n":sum(r["competence"][k]["n"] for r in comp),
        "token_accuracy":float(np.mean([r["competence"][k]["token_accuracy"] for r in comp]))} for k in comp[0]["competence"]},
        "paired_root_contrasts":{f"{l}_{r}":[q["mean_loss"][r]-q["mean_loss"][l] for q in comp] for l,r in itertools.combinations(FAMILIES,2)},
        "preflight":{k:v["output"]["decision"] for k,v in pre.items()},"scientific_winner":None,
        "fit_seconds":{n:sum(q["fit_wall_seconds"].get(n,0.) for q in roots) for n in ARMS},"wall_seconds":sum(q["wall_seconds"] for q in roots)}
    write(out/"comparison.json",result);print("T03_SUMMARY",json.dumps(result,sort_keys=True),flush=True)
if __name__=="__main__": main()
