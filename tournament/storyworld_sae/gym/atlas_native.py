"""Local native module-output capture and finite write interventions.

The model-owning adapter supplies a deterministic forward closure, the token
position and genuine factors. This library never downloads or loads weights.
"""
from __future__ import annotations
import numpy as np
from pathlib import Path
from .atlas import factor_bank, component_write, check_geometry, write_json, SCHEMA, file_sha256
from .trace import matched_deltas, sae_ablation_delta

def snapshot_bpd(module,max_bytes=256*1024**2):
    """Export actual v1 V/U factors. W_target supplies the clean reference."""
    import torch
    from mechinterp.bpd.components import TiedComponentLinear
    if not isinstance(module,TiedComponentLinear):
        raise TypeError("snapshot_bpd needs an actual TiedComponentLinear")
    tensors=[module.W_target,module.V,module.U]
    if module.bias is not None:tensors.append(module.bias)
    if sum(t.numel()*4 for t in tensors)+module.d_out*4>max_bytes:raise ValueError("factor snapshot RAM cap")
    def arr(t):return t.detach().to(device="cpu",dtype=torch.float32).numpy().copy()
    w,v,u=map(arr,tensors[:3])
    b=arr(module.bias) if module.bias is not None else np.zeros(w.shape[0],dtype=np.float32)
    return factor_bank(w,v,u,b,max_bytes=max_bytes)

def capture_once(module,forward,position,visits,*,edit_visit=None,delta=None):
    """Return actual inputs/outputs for one token, full head and delivered write.

    Visits are zero-based calls of this one physical linear module. The forward
    closure must reset native recurrence/KV state and run the identical input.
    This uses an additive output edit, distinct from pass-mean/sphere ablation.
    """
    import torch
    if module.training or getattr(module,"mode","target")!="target" or getattr(module,"intervention",None) is not None:
        raise ValueError("requires eval target-mode module with no active intervention")
    if type(position)is not int or position<0 or not visits or sorted(set(visits))!=list(visits):
        raise ValueError("invalid position/visits")
    if (edit_visit is None)!=(delta is None) or edit_visit is not None and edit_visit not in visits:
        raise ValueError("edit requires captured invocation and delta")
    inp={};out={};before=None;after=None;calls=0
    def vec(t):return t.detach().float().cpu().numpy().copy()
    def hook(mod,args,result):
        nonlocal calls,before,after
        t=calls;calls+=1
        if t not in visits:return None
        if len(args)!=1 or args[0].ndim!=3 or result.ndim!=3 or result.shape[0]!=1 or args[0].shape[:2]!=result.shape[:2] or position>=result.shape[1]:
            raise ValueError("expected single-batch token-aligned linear module")
        inp[t]=vec(args[0][0,position])
        if t==edit_visit:
            old=result[0,position];before=vec(old)
            d=torch.as_tensor(delta,device=old.device,dtype=old.dtype)
            if d.shape!=old.shape or not torch.isfinite(d).all():raise ValueError("invalid native delta")
            result=result.clone();result[0,position]=old+d;after=vec(result[0,position])
        out[t]=vec(result[0,position])
        return result if t==edit_visit else None
    handle=module.register_forward_hook(hook)
    try:
        with torch.inference_mode():logits=forward()
    finally:handle.remove()
    if sorted(inp)!=list(visits) or logits.ndim!=1 or logits.numel()<2 or not torch.isfinite(logits).all():
        raise ValueError("incomplete trace or invalid full vocabulary head")
    p=vec(logits.float().softmax(-1))
    return {"inputs":np.stack([inp[t] for t in visits]),"outputs":np.stack([out[t] for t in visits]),
        "probabilities":p,"activation_before":before,"activation_after":after,"calls":calls,
        "edit_count":int(before is not None),"visits":list(visits),"position":position}

def save_capture(out,identity,rows,traces,bank):
    """Bind caller-supplied checkpoint identity and actual capture bytes."""
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    x=np.stack([t["inputs"] for t in traces]);h=np.stack([t["outputs"] for t in traces])
    if len(rows)!=len(traces) or any(t["visits"]!=identity["visits"] or t["edit_count"]!=0 for t in traces):
        raise ValueError("clean capture roster mismatch")
    bank,digest=factor_bank(*(bank[k] for k in ("weight","V","U","bias")))
    geometry=check_geometry(x,h,bank)
    np.savez_compressed(out/"capture.npz",inputs=x,outputs=h,**bank)
    meta=dict(identity,schema=SCHEMA,complete=True,hook="linear_output",factor_digest=digest,
              rows=rows,arrays_file="capture.npz",arrays_sha256=file_sha256(out/"capture.npz"),geometry=geometry)
    write_json(out/"manifest.json",meta)
    return meta

def panel(module,forward,position,visits,bank,sae,*,edit_visit,component,feature,dose,seed=0,atol=1e-5,expected_clean=None):
    """Matched native BPD/SAE additive removals, random control, zero sham.

    Caller must freeze visit/component/feature/dose on development and record
    the case and source IDs. No native scientific admission is implied.
    """
    baseline=capture_once(module,forward,position,visits)
    check_geometry(baseline["inputs"][None],baseline["outputs"][None],bank)
    if expected_clean is not None:
        for name in ("inputs","outputs"):
            if baseline[name].shape!=expected_clean[name].shape or not np.allclose(baseline[name],expected_clean[name],rtol=0,atol=atol):
                return {"eligible":False,"reason":"archived clean capture parity failed","native_calls":1}, {"clean":baseline}
    t=visits.index(edit_visit);h=baseline["outputs"][t];x=baseline["inputs"][t]
    bpd=-component_write(x,bank,component);sd=sae_ablation_delta(sae,h,[feature])
    rng=np.random.default_rng(seed);noise=rng.normal(size=h.shape)
    noise*=max(np.linalg.norm(bpd),np.linalg.norm(sd))/np.linalg.norm(noise)
    deltas,audit=matched_deltas({"bpd":bpd,"sae":sd,"random":noise},dose)
    if not audit["eligible"]:
        return {"dose":audit,"eligible":False,"reason":"insufficient common support","native_calls":1}, {"clean":baseline}
    deltas["sham"]=np.zeros_like(h)
    traces={"clean":baseline};report={}
    for arm,delta in deltas.items():
        try:
            tr=capture_once(module,forward,position,visits,edit_visit=edit_visit,delta=delta)
            if tr["probabilities"].shape!=baseline["probabilities"].shape:raise ValueError("full-head width changed")
        except Exception as exc:
            report[arm]={"eligible":False,"failure_type":type(exc).__name__}
            continue
        delivered=tr["activation_after"].astype(float)-tr["activation_before"].astype(float)
        expected=float(np.linalg.norm(delta));actual=float(np.linalg.norm(delivered))
        distance=float(np.linalg.norm(delivered-delta))
        base_error=float(np.max(abs(tr["activation_before"]-h)))
        eligible=tr["edit_count"]==1 and tr["calls"]==baseline["calls"] and base_error<=atol and abs(actual-expected)<=.01*max(expected,1e-12) and distance<=.02*max(expected,1e-12)
        if arm=="sham":eligible=eligible and float(np.max(abs(tr["probabilities"]-baseline["probabilities"])))<=1e-6
        tr["planned_delta"]=delta;tr["delivered_delta"]=delivered
        tr["feature_delta"]=sae.encode(tr["outputs"])-sae.encode(baseline["outputs"])
        tr["probability_delta"]=tr["probabilities"].astype(float)-baseline["probabilities"]
        report[arm]={"eligible":bool(eligible),"requested_l2":expected,"delivered_l2":actual,
            "delta_vector_error_l2":distance,"baseline_max_abs":base_error,"full_head_l1":float(abs(tr["probability_delta"]).sum()),
            "feature_delta":tr["feature_delta"].tolist(),"state_l2_by_visit":np.linalg.norm(tr["outputs"].astype(float)-baseline["outputs"],axis=-1).tolist()}
        traces[arm]=tr
    return {"dose":audit,"eligible":all(r["eligible"] for r in report.values()),"arms":report,
        "native_calls":1+len(report),"successful_calls":len(traces),"source_visit":edit_visit,"component":component,"feature":feature,
        "visits":list(visits),"scope":"invocation_scoped_additive_linear_output","scientific_status":"development_only"},traces

def save_panel(out,report,traces,*,case_id,root_id,frozen_sha256,identity):
    from .atlas import require_hash
    require_hash(frozen_sha256)
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    arrays={}
    for arm,tr in traces.items():
        for name,value in tr.items():
            if isinstance(value,np.ndarray):arrays[arm+"__"+name]=value
    np.savez_compressed(out/"panel.npz",**arrays)
    result=dict(report,case_id=case_id,root_id=root_id,identity=identity,frozen_sha256=frozen_sha256,
                arrays_sha256=file_sha256(out/"panel.npz"),scientific_winner=None)
    write_json(out/"panel.json",result);return result


def run_registered_panel(module,forward,position,token_ids,public_prompt,observed_identity,
                         capture_manifest,frozen_dir,case_id,out):
    """One frozen local panel, with native factor/identity and exposure gates.

    Model owner attests identity and the forward closure. The helper verifies
    the actual exported factors, prompt and token bytes and clean hook values.
    No self-attested checkpoint hash is an independent custody audit.
    """
    from .atlas import load_capture,load_frozen,check_evaluation,identity
    from .capture_ndif import sha256_bytes,json_sha256
    from .analyze import predict
    m,x,h,_,_=load_capture(capture_manifest);f,sae=load_frozen(frozen_dir)
    check_evaluation(m,f)
    rows=m["rows"];ids=[r["case_id"] for r in rows]
    if case_id not in ids:raise ValueError("case not in fresh capture")
    i=ids.index(case_id);row=rows[i]
    if sha256_bytes(public_prompt.encode())!=row["prompt_sha256"] or json_sha256(list(token_ids))!=row["token_ids_sha256"] or position!=len(token_ids)-1:
        raise ValueError("public prompt/token/position mismatch")
    bank,digest=snapshot_bpd(module)
    ident=dict(observed_identity,factor_digest=digest,hook="linear_output")
    if identity(ident)!=f["identity"]:raise ValueError("actual site or factor identity differs")
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    registration={"schema":"bpd-sae/native-panel-registration/v1","identity":identity(ident),
        "case_id":case_id,"root_id":row["root_id"],"prompt_sha256":row["prompt_sha256"],
        "token_ids_sha256":row["token_ids_sha256"],"read_position":position,
        "capture_manifest_sha256":file_sha256(capture_manifest),"frozen_sha256":file_sha256(Path(frozen_dir)/"frozen.json"),
        "source_visit":f["source_visit"],"component":f["components"][0],"feature":f["selected_feature"],
        "dose":f["dose"],"selection_scope":"frozen train/calibration","scientific_status":"development_only"}
    write_json(out/"registration.json",registration)
    try:
        report,traces=panel(module,forward,position,m["visits"],bank,sae,edit_visit=f["source_visit"],
                            component=f["components"][0],feature=f["selected_feature"],dose=f["dose"],seed=f["seed"],
                            expected_clean={"inputs":x[i],"outputs":h[i]})
        # Observed native states, decoded via the same frozen semantic probes.
        clean=sae.encode(traces["clean"]["outputs"])
        for arm,tr in traces.items():
            if arm=="clean":continue
            codes=sae.encode(tr["outputs"]);changes=[]
            for t in range(len(m["visits"])):
                with np.load(Path(frozen_dir)/f"probe_{t}.npz",allow_pickle=False) as p:
                    changes.append(predict(codes[t],p)-predict(clean[t],p))
            tr["decoded_semantic_delta"]=np.asarray(changes)
        report["target_names"]=f["target_names"]
        report["registration_sha256"]=file_sha256(out/"registration.json")
        return save_panel(out/"result",report,traces,case_id=case_id,root_id=row["root_id"],
                          frozen_sha256=registration["frozen_sha256"],identity=registration["identity"])
    except Exception as exc:
        write_json(out/"failure.json",{"status":"incomplete","failure_type":type(exc).__name__,"scientific_winner":None})
        raise
