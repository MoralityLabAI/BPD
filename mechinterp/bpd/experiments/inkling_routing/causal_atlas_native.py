"""INK-ATLAS-01: source-pinned native Inkling cross-loop read-edge atlas.

Offline engineering only. No downloads or confirmation access.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from pretrained_message_hook import recompute_message, UPSTREAM_TRANSFORMERS_COMMIT
from run_pretrained_dev import (checkpoint_manifest, load_development_tasks,
    verify_transformers_source, validate_loaded_model, candidate_token_id,
    evaluate_logits, sha256_path)

STEP = .02
DOSE = .08
PASSES = (1, 2)
SITES = ((1,), (2,), (1, 2))
SOURCE_TOL = .05
PARITY_TOL = .003
SHAMS = 3
MAX_ROOTS = 4
MAX_BASIS = 4


def orthobasis(rows):
    rows=np.asarray(rows,dtype=np.float64)
    if rows.ndim!=2 or not 2<=len(rows)<=MAX_BASIS or not np.isfinite(rows).all():
        raise ValueError("two to four finite row directions required")
    _,s,vh=np.linalg.svd(rows,full_matrices=False)
    if s[-1]<=1e-8*s[0]:
        raise ValueError("source directions are linearly dependent")
    return vh.T


def spherical_edit(x,d,amount,matched):
    """Linear tangent calibration or signed finite equal chord replay."""
    x64=x.detach().double()
    direction=torch.as_tensor(d,device=x.device,dtype=torch.float64)
    radius=x64.norm()
    if x64.ndim!=1 or direction.shape!=x64.shape or float(radius)<=1e-12:
        raise ValueError("invalid source state or direction")
    if not bool(torch.isfinite(x64).all() and torch.isfinite(direction).all()):
        raise ValueError("nonfinite state or direction")
    if abs(float(direction.norm())-1)>1e-7:
        raise ValueError("direction must have unit norm")
    tangent=direction-x64*(x64@direction)/radius.square()
    norm=tangent.norm()
    if float(norm)<=1e-10:
        raise ValueError("radially degenerate direction")
    angle=2*math.asin(amount/2) if matched else amount*float(norm)
    changed=(x64*math.cos(angle)+radius*tangent/norm*math.sin(angle)).to(x.dtype)
    actual=changed.double()
    fraction=float((actual-x64).norm()/radius)
    norm_ratio=float(actual.norm()/radius)
    if not math.isfinite(fraction+norm_ratio):
        raise RuntimeError("nonfinite delivered state")
    if abs(norm_ratio-1)>.005:
        raise RuntimeError("state radius after casting outside tolerance")
    if matched and abs(fraction-abs(amount))>max(.002,.02*abs(amount)):
        raise RuntimeError("delivered chord outside registered tolerance")
    return changed,{"angle":angle,"source_l2":float(radius),
        "delivered_l2":float((actual-x64).norm()),
        "delivered_l2_fraction":fraction,"delivered_norm_ratio":norm_ratio,
        "tangent_norm":float(norm),"dtype":str(x.dtype)}


class ReadEdgeHook:
    """All 12 readers of a pass receive one identical patched prior state.

    Native model geometry is enforced by validate_loaded_model in the runner.
    The configurable reader count exists solely for constructed fixtures.
    """
    def __init__(self,module,direction=None,passes=(),amount=0.,matched=False,nlayers=12):
        if set(passes)-set(PASSES) or len(set(passes))!=len(passes):
            raise ValueError("invalid pass set")
        if direction is None and (passes or amount):
            raise ValueError("zero arm cannot patch")
        if direction is not None and (not passes or not 0<abs(amount)<=.2):
            raise ValueError("nonzero patch must have finite dose and pass")
        self.module,self.direction,self.passes=module,direction,tuple(passes)
        self.amount,self.matched,self.nlayers=amount,matched,nlayers
        self.calls=0
        self.states={}
        self.edits={}
        self.doses=[]
        self.readers=[]
        self.errors=[]
        self.pending=None
        self.handles=[]

    def __enter__(self):
        if self.handles:
            raise RuntimeError("hook already active")
        self.handles.append(self.module.register_forward_pre_hook(self.pre))
        self.handles.append(self.module.register_forward_hook(self.post))
        return self

    def __exit__(self,*exc):
        for h in self.handles:
            h.remove()
        self.handles.clear()
        return False

    def pre(self,module,inputs):
        if self.pending is not None or len(inputs)!=3:
            raise RuntimeError("native reader signature/order changed")
        blocks,partial,layer=inputs
        p=self.calls//self.nlayers+1
        expected=self.calls%self.nlayers
        if type(layer) is not int or layer!=expected or p not in PASSES:
            raise RuntimeError("native reader sequence changed")
        if blocks.ndim!=4 or partial.ndim!=3 or partial.shape[0]!=1 or blocks.shape[-2]!=1:
            raise RuntimeError("native previous-block geometry changed")
        if blocks.shape[:2]!=partial.shape[:2] or blocks.shape[-1]!=partial.shape[-1]:
            raise RuntimeError("native previous-block dimensions changed")
        self.calls+=1
        b2=blocks[0,-1,0]
        old=partial[0,-1]
        if p not in self.states:
            self.states[p]=(b2.detach().clone(),old.detach().clone())
        elif not (torch.equal(self.states[p][0],b2) and torch.equal(self.states[p][1],old)):
            raise RuntimeError("previous state not immutable across readers")
        changed=partial
        if p in self.passes:
            if p not in self.edits:
                self.edits[p]=spherical_edit(old,self.direction,self.amount,self.matched)
                self.doses.append({"pass":p,**self.edits[p][1]})
            changed=partial.clone()
            changed[0,-1]=self.edits[p][0]
        reader_device=module.query.device
        if reader_device.type=="meta":
            raise RuntimeError("message reader must be materialized for the native parity hook")
        beta,msg=recompute_message(module,b2.to(reader_device),changed[0,-1].to(reader_device),layer)
        self.readers.append({"pass":p,"layer":layer,"beta3":beta.detach().cpu().tolist()})
        self.pending=msg.detach()
        return blocks,changed,layer

    def post(self,module,inputs,output):
        if self.pending is None or output.ndim!=4 or output.shape[0]!=1 or output.shape[-2:]!=self.pending.shape:
            raise RuntimeError("native message output changed")
        err=float((output[0,-1].detach().float()-self.pending.to(output.device)).abs().max())
        if not math.isfinite(err) or err>PARITY_TOL:
            raise RuntimeError(f"native full-reader parity failed: {err}")
        self.errors.append(err)
        self.pending=None

    def finish(self):
        if self.calls!=2*self.nlayers or self.pending is not None or len(self.errors)!=self.calls:
            raise RuntimeError("incomplete reader coverage")
        if len(self.doses)!=len(self.passes):
            raise RuntimeError("incomplete physical edit ledger")
        return {"calls":self.calls,"physical_edits":len(self.doses),"delivered":self.doses,
            "readers":self.readers,"max_message_parity_abs":max(self.errors)}


def center(z):
    z=np.asarray(z,dtype=np.float64).reshape(-1)
    if len(z)<2 or not np.isfinite(z).all():
        raise ValueError("finite full-head logits required")
    return z-z.mean()


def rms(z):
    return float(np.sqrt(np.mean(z*z)))


def checked_clean(run):
    plain,_=run(None,(),0.,False,False)
    zero,a=run(None,(),0.,False,True)
    plain=np.asarray(plain,dtype=np.float64)
    zero=np.asarray(zero,dtype=np.float64)
    if plain.shape!=zero.shape or not np.isfinite(plain).all() or not np.isfinite(zero).all():
        raise RuntimeError("full-head clean/zero shape or finiteness failure")
    error=float(np.max(np.abs(plain-zero)))
    if error>PARITY_TOL:
        raise RuntimeError(f"full-head identity replay failed: {error}")
    return plain,{"fullhead_zero_parity_max_abs":error,"zero_hook":a}


def scan(run,basis):
    """Calibrate both read stages and independent joint tangent derivatives."""
    clean,identity=checked_clean(run)
    scale=max(rms(center(clean)),1e-6)
    c=basis.shape[1]
    derivatives=[]
    physical=[]
    for step in (STEP,STEP/2):
        jac=[]
        for sites in SITES:
            columns=[]
            for i in range(c):
                direction=basis[:,i]
                p,pr=run(direction,sites,step,False,True)
                m,mr=run(direction,sites,-step,False,True)
                columns.append(center(np.asarray(p)-np.asarray(m))/(2*step*scale))
                physical.append({"sites":list(sites),"basis_column":i,"step":step,
                    "plus":pr,"minus":mr})
            jac.append(np.stack(columns,axis=1))
        derivatives.append(np.stack(jac))
    a,b=derivatives
    # Use per-stage sensitivity as denominator even for nearly cancelling sums.
    convergence=float(np.linalg.norm(a-b)/max(np.linalg.norm(a),np.linalg.norm(b),1e-12))
    parity=float(np.linalg.norm(b[0]+b[1]-b[2])/max(np.linalg.norm(b[:2]),1e-12))
    j1,j2,jt=b
    n=len(jt)
    full=(j1+j2).T@(j1+j2)/n
    local=(j1.T@j1+j2.T@j2)/n
    measured=jt.T@jt/n
    return {"full":full,"local":local,"independent_joint":measured,
        "cross":full-local,"convergence":convergence,"tied_sum_relative_error":parity,
        "resolved":max(convergence,parity)<=SOURCE_TOL,
        "scale":scale,"identity":identity,"physical":physical}


def select(full,local,basis,seed):
    n=len(full)
    scale=max(float(np.trace(local)/n),1e-12)
    vals,vec=np.linalg.eigh(local+.01*scale*np.eye(n))
    w=vec/np.sqrt(vals)
    eig,vec=np.linalg.eigh(w.T@full@w)
    dirs=w@vec
    dirs/=np.linalg.norm(dirs,axis=0)
    energies=np.einsum("ik,ij,jk->k",dirs,local,dirs)
    eligible=np.flatnonzero(energies>=.1*scale)
    k=int(eligible[0]) if len(eligible) else int(np.argmax(energies))
    _,quiet=np.linalg.eigh(full)
    _,loud=np.linalg.eigh(local)
    co={"cancellation":dirs[:,k],"quiet_full":quiet[:,0],"loud_local":loud[:,-1]}
    rng=np.random.default_rng(seed)
    for i in range(SHAMS):
        r=rng.normal(size=n)
        co[f"sham_{i}"]=r/np.linalg.norm(r)
    return {name:basis@d for name,d in co.items()},{"eigenvalues":eig.tolist(),
        "local_energy_gate":bool(len(eligible)),"selected_local_energy":float(energies[k]),
        "selected_coefficients":dirs[:,k].tolist(),"mean_local_energy":scale}


def replay(run,directions,correct,distractor):
    clean,identity=checked_clean(run)
    clean_score=evaluate_logits(torch.tensor(clean).reshape(1,-1),correct,distractor)
    scale=max(rms(center(clean)),1e-6)
    scores={}
    for name,direction in directions.items():
        energies=[]
        interventions=[]
        for sites in SITES:
            signed=[]
            for sign in (-1,1):
                z,a=run(direction,sites,sign*DOSE,True,True)
                change=np.asarray(z)-clean
                delta=center(change)/scale
                score=evaluate_logits(torch.tensor(z).reshape(1,-1),correct,distractor)
                signed.append({"sign":sign,"energy":float(np.mean(delta**2)),
                    "fullhead_delta_rms":rms(change),"fullhead_delta_max_abs":float(np.max(np.abs(change))),
                    "fullhead_corrupted":bool(clean_score["fullhead_correct"] and not score["fullhead_correct"]),
                    "fullhead_recovered":bool(not clean_score["fullhead_correct"] and score["fullhead_correct"]),
                    "fullhead":score,"hook":a})
            energies.append(float(np.mean([x["energy"] for x in signed])))
            interventions.append({"sites":list(sites),"signed":signed})
        local=energies[0]+energies[1]
        total=energies[2]
        scores[name]={"local_energy":local,"joint_energy":total,
            "finite_full_over_local":total/local if local>1e-12 else None,
            "interventions":interventions}
    return {"identity":identity,"clean":clean_score,"arms":scores}


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",dir=path.parent,delete=False) as stream:
        temporary=Path(stream.name)
        try:
            stream.write(json.dumps(value,default=encode,sort_keys=True,indent=2,allow_nan=False)+"\n")
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def encode(value):
    if isinstance(value,np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def task_tokens(tokenizer,task):
    ids=[candidate_token_id(tokenizer,task[k]) for k in ("correct","distractor")]
    if ids[0]==ids[1]:
        raise ValueError("distinct one-token answers required")
    encoded=tokenizer(task["prompt"],add_special_tokens=False,return_tensors="pt")
    prompt_ids=encoded.input_ids[0].tolist()
    if not 2<=len(prompt_ids)<=192:
        raise ValueError("token length outside [2,192]")
    for key,token_id in zip(("correct","distractor"),ids,strict=True):
        combined=tokenizer.encode(task["prompt"]+task[key],add_special_tokens=False)
        if combined!=prompt_ids+[token_id]:
            raise ValueError(f"{task['root_id']} {key} does not append exactly one token in context")
    return encoded,ids


def task_runner(model,core,encoded):
    device=core.embed_tokens.weight.device
    if device.type=="meta":
        raise RuntimeError("embedding device not materialized")
    inputs={k:v.to(device) for k,v in encoded.items()}
    def run(d,sites,amount,matched,hooked):
        with torch.inference_mode():
            if not hooked:
                out=model(**inputs,use_cache=False,logits_to_keep=1)
                return out.logits[0,-1].detach().float().cpu().numpy(),None
            with ReadEdgeHook(core.message_input,d,sites,amount,matched) as hook:
                out=model(**inputs,use_cache=False,logits_to_keep=1)
            return out.logits[0,-1].detach().float().cpu().numpy(),hook.finish()
    return run


def record_forwards(run,stream,report,root_id,partition,ids,limit):
    """Append completed observations and preserve the last attempted arm on failure."""
    def tracked(direction,sites,amount,matched,hooked):
        if report["forwards_attempted"]>=limit:
            raise RuntimeError("native forward budget exhausted")
        report["forwards_attempted"]+=1
        request={"forward":report["forwards_attempted"],"partition":partition,"root_id":root_id,
            "sites":list(sites),"amount":amount,"matched":matched,"hooked":hooked,
            "direction_sha256":None if direction is None else direction_digest(direction)}
        try:
            logits,hook=run(direction,sites,amount,matched,hooked)
            center(logits)  # A failed observation may not disappear inside a later root-level calculation.
            score=evaluate_logits(torch.as_tensor(logits).reshape(1,-1),*ids)
        except (Exception,KeyboardInterrupt):
            stream.write(json.dumps({**request,"status":"failed"})+"\n")
            raise
        stream.write(json.dumps({**request,"status":"complete","fullhead":score,"hook":hook},allow_nan=False)+"\n")
        report["forwards_completed"]+=1
        return logits,hook
    return tracked


def direction_digest(direction):
    return hashlib.sha256(np.asarray(direction,dtype="<f8").tobytes()).hexdigest()


def peak_process_rss():
    if sys.platform=="win32":
        import psutil
        return psutil.Process().memory_info().peak_wset
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=="darwin" else 1024)


def forward_budget(c,ncal,neval):
    return ncal*(2+12*c)+neval*(2+6*(3+SHAMS))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir",type=Path,required=True)
    p.add_argument("--calibration",type=Path,required=True)
    p.add_argument("--evaluation",type=Path,required=True)
    p.add_argument("--checkpoint-sha256",required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--basis-npy",type=Path)
    p.add_argument("--basis-sha256")
    p.add_argument("--basis-provenance",type=Path)
    p.add_argument("--max-forwards",type=int,required=True)
    p.add_argument("--plan-only",action="store_true")
    p.add_argument("--seed",type=int,default=86040801)
    a=p.parse_args()
    os.environ["HF_HUB_OFFLINE"]="1"
    os.environ["TRANSFORMERS_OFFLINE"]="1"
    cal,ch=load_development_tasks(a.calibration)
    ev,eh=load_development_tasks(a.evaluation)
    if not 1<=len(cal)<=MAX_ROOTS or not 1<=len(ev)<=MAX_ROOTS:
        p.error("explicit 1..4 roots per development partition required")
    if ({x["root_id"] for x in cal}&{x["root_id"] for x in ev} or
        {x["prompt"] for x in cal}&{x["prompt"] for x in ev}):
        p.error("calibration/evaluation root IDs or prompts overlap")
    if len({bool(a.basis_npy),bool(a.basis_sha256),bool(a.basis_provenance)})!=1:
        p.error("external basis requires file, expected SHA256 and provenance JSON")
    rows=None
    factor=None
    if a.basis_npy:
        if a.basis_npy.stat().st_size>1024*1024 or sha256_path(a.basis_npy)!=a.basis_sha256:
            p.error("external basis size or SHA256 mismatch")
        factor=json.loads(a.basis_provenance.read_text(encoding="utf-8"))
        if (factor.get("checkpoint_sha256")!=a.checkpoint_sha256
                or factor.get("basis_sha256")!=a.basis_sha256
                or factor.get("state_space")!="previous_block3_raw"
                or factor.get("frozen") is not True or not factor.get("source")):
            p.error("factor provenance must bind the frozen raw-state writer to this checkpoint and basis")
        rows=np.load(a.basis_npy,allow_pickle=False)
        basis=orthobasis(rows)
        if basis.shape[0]!=2304:
            p.error("basis width must be 2304")
    c=len(rows) if rows is not None else 4
    budget=forward_budget(c,len(cal),len(ev))
    if budget>a.max_forwards:
        p.error(f"planned {budget} forwards exceeds explicit budget")
    if len(a.checkpoint_sha256)!=64 or any(x not in "0123456789abcdef" for x in a.checkpoint_sha256):
        p.error("expected checkpoint manifest SHA256 required")
    output=a.out.resolve()
    journal=output.with_name(output.name+".forwards.jsonl")
    input_paths={path.resolve() for path in (a.calibration,a.evaluation,a.basis_npy,a.basis_provenance) if path}
    if any(path.is_relative_to(a.model_dir.resolve()) or path in input_paths for path in (output,journal)):
        p.error("output may not replace inputs or enter checkpoint directory")
    plan={"schema":"bpd/ink-atlas01-plan/v1","forwards_upper_bound":budget,
          "calibration_sha256":ch,"evaluation_sha256":eh,"calibration_roots":len(cal),
          "evaluation_roots":len(ev),"checkpoint_sha256_expected":a.checkpoint_sha256,
          "basis":"last reader Q/K/V/MoE span" if rows is None else "external writer span",
          "external_basis_sha256":a.basis_sha256,
          "factor_provenance_sha256":sha256_path(a.basis_provenance) if a.basis_provenance else None,
          "rank":c,"seed":a.seed}
    if a.plan_only:
        print(json.dumps(plan,indent=2))
        return
    report={"schema":"bpd/ink-atlas01-native-development/v1","plan":plan,
        "source_commit":UPSTREAM_TRANSFORMERS_COMMIT,"factor_provenance":factor,
        "calibration":[],"evaluation":[],"task_tokens":{},
        "runner_sha256":sha256_path(Path(__file__)),
        "status":"PREFLIGHT_IN_PROGRESS","independent_checkpoints":0,
        "training_updates":0,"paid_api_calls":0,"forwards_attempted":0,"forwards_completed":0,
        "intervention":{"state_space":"previous_block3_raw","token_index":-1,"sites":SITES,
            "calibration_steps":[STEP,STEP/2],"replay_chord":DOSE,"use_cache":False},
        "runtime":{"torch":str(torch.__version__),"numpy":np.__version__}}
    if output.exists():
        p.error("choose an unused output path to preserve the existing receipt")
    output.parent.mkdir(parents=True,exist_ok=True)
    started=time.monotonic()
    with journal.open("x",encoding="utf-8",buffering=1) as stream:
        try:
            execute(a,cal,ev,rows,report,stream)
        except (Exception,KeyboardInterrupt) as exc:
            report["failure"]={"stage":report["status"],"type":type(exc).__name__,"message":str(exc)}
            report["status"]="FAILED"
            raise
        finally:
            stream.flush()
            report["forward_receipts_sha256"]=sha256_path(journal)
            report["runtime"].update(wall_seconds=time.monotonic()-started,
                peak_process_rss_bytes=peak_process_rss(),
                cuda_peak_allocated_bytes=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())],
                cuda_peak_reserved_bytes=[torch.cuda.max_memory_reserved(i) for i in range(torch.cuda.device_count())])
            write(output,report)


def execute(args,cal,ev,rows,report,stream):
    report["source_blob"]=verify_transformers_source()
    manifest=checkpoint_manifest(args.model_dir)
    report["checkpoint_manifest"]=manifest
    if manifest["sha256"]!=args.checkpoint_sha256:
        raise ValueError("checkpoint manifest differs from expected SHA256")
    from transformers import AutoTokenizer, Inkling2LoopForConditionalGeneration, __version__
    report["runtime"]["transformers"]=__version__
    tokenizer=AutoTokenizer.from_pretrained(str(args.model_dir),local_files_only=True,trust_remote_code=False)
    tasks={}
    for task in cal+ev:
        root=task["root_id"]
        encoded,ids=task_tokens(tokenizer,task)
        tasks[root]=(encoded,ids)
        report["task_tokens"][root]={"correct_id":ids[0],"distractor_id":ids[1],
            "prompt_tokens":encoded.input_ids.shape[-1],"prompt_sha256":hashlib.sha256(task["prompt"].encode()).hexdigest()}
    report["status"]="MODEL_LOAD_IN_PROGRESS"
    write(args.out,report)
    model=Inkling2LoopForConditionalGeneration.from_pretrained(str(args.model_dir),
        local_files_only=True,trust_remote_code=False,device_map="auto",dtype="auto",
        attn_implementation="eager").eval()
    core=validate_loaded_model(model)
    report["runtime"]["device_map"]={key:str(device) for key,device in getattr(model,"hf_device_map",{}).items()}
    if rows is None:
        rows=core.message_input.query[11].detach().double().cpu().numpy()
    basis=orthobasis(rows)
    report.update(basis=basis,basis_column_sha256=[direction_digest(column) for column in basis.T],
        independent_checkpoints=1,status="CALIBRATION_IN_PROGRESS")
    write(args.out,report)

    def run_task(task,partition):
        root=task["root_id"]
        encoded,ids=tasks[root]
        run=task_runner(model,core,encoded)
        return record_forwards(run,stream,report,root,partition,ids,report["plan"]["forwards_upper_bound"]),ids

    for task in cal:
        run,_=run_task(task,"calibration")
        result=scan(run,basis)
        report["calibration"].append({"root_id":task["root_id"],"family_id":task["family_id"],**result})
        write(args.out,report)
    if not all(r["resolved"] for r in report["calibration"]):
        report["status"]="NUMERICALLY_UNRESOLVED_NO_EVALUATION"
        print(report["status"])
        return
    full=np.mean([r["full"] for r in report["calibration"]],axis=0)
    local=np.mean([r["local"] for r in report["calibration"]],axis=0)
    directions,selection=select(full,local,basis,args.seed)
    report["selection"]=selection
    report["directions"]=directions
    report["direction_sha256"]={name:direction_digest(direction) for name,direction in directions.items()}
    if not selection["local_energy_gate"]:
        report["status"]="SOURCE_ENERGY_GATE_FAILED_NO_EVALUATION"
        print(report["status"])
        return
    report["status"]="EVALUATION_IN_PROGRESS"
    write(args.out,report)
    for task in ev:
        run,ids=run_task(task,"evaluation")
        result=replay(run,directions,*ids)
        report["evaluation"].append({"root_id":task["root_id"],"family_id":task["family_id"],**result})
        write(args.out,report)
    count=sum(r["clean"]["fullhead_correct"] for r in report["evaluation"])
    report["clean_competence_fraction"]=count/len(ev)
    report["status"]="DEVELOPMENT_ENGINEERING_ONLY" if count/len(ev)>=.75 else "FAIL_CLEAN_COMPETENCE"
    print(json.dumps({"status":report["status"],"roots":len(ev),"clean_correct":count}))


if __name__=="__main__":
    main()
