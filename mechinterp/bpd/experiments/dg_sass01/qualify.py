"""Fail-closed local SM120 engineering qualification (DG-SASS-01 C–N).

No network, downloads, installs, GPU lease acquisition or confirmation.
Each stage runs in a fresh process with a bounded timeout. Results and
failures remain local in a new session directory. A pass is a smoke gate,
not a throughput claim or an EvalMath confirmation release.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time

from .checkpoint import PROJECTION_KEYS, verified_path

PACKAGE="mechinterp.bpd.experiments.dg_sass01"
STAGES=("C","D","E","F_projection","F","G","H","I","J","K","L","M","N")
ROUTING={"I":"learned_routing","J":"task_loss_routing","K":"interaction_routing",
         "L":"cross_visit_routing","M":"global_budget","N":"history_budget"}
# Exact shape coverage in the fixed-default smoke; no selected schedule search.
SHAPES=tuple(PROJECTION_KEYS)
KEYS=tuple(k for shape in SHAPES for k in PROJECTION_KEYS[shape])


FULL_CONTROLS=("dense","dense_sham","all","certified")
PARTIAL={
    "I":("random","static","sketch","learned_visit","learned_physical","learned_intercept","shuffled_visit"),
    "J":("random","static","sketch","energy_visit","energy_physical","energy_intercept",
         "loss_visit","loss_physical","loss_intercept","loss_sign_sham"),
    "K":("random","static","sketch","energy_visit","loss_visit","loss_physical","loss_intercept",
         "interaction_visit","interaction_physical","interaction_zero","interaction_sign_sham"),
    "L":("random","static","sketch","energy_visit","loss_visit","interaction_visit",
         "cross_visit","cross_pooled","cross_zero","cross_sign_sham","cross_wrong_history","cross_raw"),
    "M":("uniform_random","uniform_loss","static_loss","static_shuffled_loss","online_expected_loss",
         "online_loss","uniform_quad","static_quad","static_shuffled_quad","online_expected_quad","online_quad"),
    "N":("uniform_random","uniform_loss","uniform_quad","static_quad","online_expected_quad","online_quad",
         "history_uniform","history_static","history_online","history_online_zero",
         "history_forecast","history_forecast_zero","history_forecast_wrong","history_forecast_sign"),
}


def expected_jobs(stage,fraction):
    return [(a,1.) for a in FULL_CONTROLS]+[(a,fraction) for a in PARTIAL[stage]]


def manifest_roots(args):
    # Called only after the child has frozen its calibration policy and
    # opened development. Independent root identity check, not task verification.
    path=verified_path(args.development,args.development_sha)
    with path.open(encoding="utf-8") as f:
        rows=[json.loads(line) for line in f if line.strip()]
    roots={r["root_id"]:r["family_id"] for r in rows}
    if len(roots)!=len(rows) or not 8<=len(roots)<=args.max_roots:
        raise ValueError("invalid development manifest roots")
    return roots


@dataclass(frozen=True)
class Stage:
    name: str
    module: str
    flags: tuple
    policy: bool=False


def plan(args):
    graph=("--graph",) if args.graph else ()
    ctx=("--contexts",str(args.context),"--steps",str(args.steps),"--seeds","1")
    shapes=("--shapes",*SHAPES)
    stages=[
        Stage("C","q4_projection",("--fixed-byte-paired","--seeds","1","--repeats","5",*shapes)),
        Stage("D","q4_decode",(*ctx,"--repeats","3",*graph,
                             *(("--compare-original",) if args.compare_original else ()))),
        Stage("E","graph_decode",(*ctx,"--repeats","5",*graph)),
        Stage("F_projection","prefill",("--mode","projection","--contexts","16",
                                        "--seeds","1","--repeats","5",*shapes)),
        Stage("F","prefill",("--mode","model",*ctx,"--repeats","5")),
        Stage("G","fusion",(*ctx,"--repeats","5","--tiled-prefill",*graph)),
        Stage("H","conditional",(*ctx,"--repeats","5","--fractions",str(args.fraction),
                                 "--tiled-prefill")),
    ]
    # One exposure per stage; the default stops before task manifests are used.
    for name,module in ROUTING.items():
        extra=()
        if name!="I":
            extra=("--pairs",str(args.pairs))
        if name in ("J","K"):
            extra+=("--dev-pairs","0")
        if name=="L":
            extra+=("--dev-cross-pairs","0","--cross-pairs",str(args.cross_pairs))
        if name=="N":
            extra+=("--cross-pairs",str(args.cross_pairs))
        stages.append(Stage(name,module,("--fractions",str(args.fraction),
                    "--max-roots",str(args.max_roots),"--repeats","3",
                    "--tiled-prefill",*extra),True))
    stop=STAGES.index(args.through)
    return tuple(stages[:stop+1])


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):
            h.update(block)
    return h.hexdigest()


def json_write(path,data):
    with Path(path).open("x",encoding="utf-8") as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())


def read_receipt(path):
    def invalid(s):
        raise ValueError(f"nonfinite JSON constant {s}")
    with Path(path).open(encoding="utf-8") as f:
        data=json.load(f,parse_constant=invalid)
    if not isinstance(data,dict):
        raise ValueError("receipt must be an object")
    return data


def exact_keys(rows,fields,want,label):
    got=[tuple(row[k] for k in fields) for row in rows]
    if len(got)!=len(set(got)) or set(got)!=set(want):
        raise ValueError(f"{label} coverage mismatch: expected {len(set(want))}, observed {len(got)}")


def nonempty(r,key):
    if not isinstance(r.get(key),list) or not r[key]:
        raise ValueError(f"missing or empty {key}")
    return r[key]


def all_good(r,key,allowed):
    rows=nonempty(r,key)
    if any(row.get("status") not in allowed for row in rows):
        raise ValueError(f"unsuccessful {key}")
    return rows


def gate(stage,r,args,source_sha,roots_expected=None):
    """Verify required identities and smoke coverage, not just subprocess rc."""
    expected="DG-SASS-01-"+("F" if stage.name=="F_projection" else stage.name)
    if (r.get("experiment")!=expected or r.get("evidence") in (None,"failed_or_blocked")
            or str(r.get("checkpoint_sha256","")).lower()!=args.sha256.lower()
            or r.get("source_sha256")!=source_sha):
        raise ValueError("receipt identity or evidence mismatch")
    for key in ("failed_arms","failures"):
        if r.get(key):
            raise ValueError(f"recorded failures: {key}")
    n=args.context
    seed=0
    timing=r.get("timings")
    if stage.name=="C":
        arms=("resident_fp32","resident_fp32_sham","materialize_q4","byte_paired_r4_t256_w4")
        if not r.get("fixed_byte_paired"):
            raise ValueError("fixed-default GEMV mode absent")
        exact_keys(nonempty(r,"checks"),("shape","seed","arm"),
                   [(k,seed,a) for k in KEYS for a in arms],"GEMV")
    elif stage.name=="D":
        arms=["dense_cached","packed_eager"]+(["packed_graph"] if args.graph else [])
        want=[("packed_prefill",n,seed,0)]+[(a,n,seed,j) for a in arms for j in range(1,args.steps+1)]
        exact_keys(nonempty(r,"parity"),("arm","context","seed","step"),want,"Q4 model parity")
        if args.graph:
            exact_keys(all_good(r,"graph_receipts",{"qualified"}),("context","seed"),
                       [(n,seed)],"fixed graph")
    elif stage.name=="E":
        arms=["sliced_eager","fixed_eager"]+(["dynamic_graph"] if args.graph else [])
        exact_keys(all_good(r,"receipts",{"qualified"}),("arm","context","seed"),
                   [(a,n,seed) for a in arms],"greedy runtime")
        exact_keys(nonempty(r,"parity"),("arm","context","seed","step"),
                   [(a,n,seed,j) for a in arms for j in range(args.steps+1)],"greedy parity")
    elif stage.name=="F_projection":
        if r.get("mode")!="projection":
            raise ValueError("wrong prefill mode")
        arms=("resident_fp32","resident_fp32_sham","materialized_q4","m32n64k32w4/tf32x3")
        exact_keys(nonempty(r,"checks"),("key","tokens","seed","arm"),
                   [(k,16,seed,a) for k in KEYS for a in arms],"prefill projection")
    elif stage.name=="F":
        if r.get("mode")!="model":
            raise ValueError("wrong prefill mode")
        arms=("materialized_q4","materialized_q4_sham","m32n64k32w4/tf32x3")
        exact_keys(nonempty(r,"checks"),("context","seed","arm"),
                   [(n,seed,a) for a in arms],"prefill model")
    elif stage.name=="G":
        arms=("split","split_sham","qkv","grouped","swiglu")
        modes=("sliced_eager","fixed_eager","dynamic_graph") if args.graph else ("sliced_eager",)
        want=[(a,m,n,seed) for a in arms for m in modes]
        exact_keys(all_good(r,"receipts",{"qualified"}),("arm","execution","context","seed"),
                   want,"fusion")
        exact_keys(nonempty(r,"checks"),("arm","execution","context","seed"),want,"fusion parity")
    elif stage.name=="H":
        jobs=["all/1","certified/1"]+[f"{p}/{args.fraction:g}" for p in ("random","static","sketch")]
        exact_keys(all_good(r,"receipts",{"qualified_same_mask"}),("context","seed","job"),
                   [(n,seed,j) for j in jobs],"conditional FFN")
        if len(nonempty(r,"checks"))!=len(jobs):
            raise ValueError("missing same-mask check")
    elif stage.policy:
        if r.get("controls_complete") is not True or r.get("confirmation_authorized") is not False:
            raise ValueError("routing control or evidence boundary failure")
        if str(r.get("calibration_sha256","")).lower()!=args.calibration_sha.lower() or str(r.get("development_sha256","")).lower()!=args.development_sha.lower() or str(r.get("tokenizer_sha256","")).lower()!=args.tokenizer_sha.lower():
            raise ValueError("manifest or tokenizer identity mismatch")
        jobs=nonempty(r,"jobs")
        exact_keys(jobs,("arm","fraction"),expected_jobs(stage.name,args.fraction),"routing jobs")
        rows=nonempty(r,"rows")
        roots={x["root_id"] for x in rows}
        if len(roots)!=r.get("development_roots") or len(roots)<8:
            raise ValueError("incomplete development roots")
        if roots_expected is not None and (roots!=set(roots_expected) or any(
                x["family_id"]!=roots_expected[x["root_id"]] for x in rows)):
            raise ValueError("development manifest identity mismatch")
        expected_rows=[(root,j["arm"],j["fraction"]) for root in roots for j in jobs]
        exact_keys(rows,("root_id","arm","fraction"),expected_rows,"complete routing")
        if any(not r.get("summary",{}).get(f'{j["arm"]}/{j["fraction"]:g}') for j in jobs):
            raise ValueError("missing complete arm summary")
        for key in ("zero_audit","allocation_audit"):
            if key in r and r[key].get("passed") is not True:
                raise ValueError(f"mandatory {key} failed")
        if stage.name=="N" and r.get("complete_campaign") is not True:
            raise ValueError("incomplete history allocation campaign")
        if not r.get("policy_sha256"):
            raise ValueError("unbound policy artifact")
    else:
        raise ValueError("unknown stage")
    if not stage.policy and not timing:
        raise ValueError("missing engineering timings")


def run_command(command,cwd,log,timeout):
    with log.open("x",encoding="utf-8") as f:
        try:
            p=subprocess.run(command,cwd=cwd,stdout=f,stderr=subprocess.STDOUT,
                             timeout=timeout,check=False)
            return p.returncode
        except subprocess.TimeoutExpired:
            f.write("\nQUALIFICATION TIMEOUT\n")
            return 124


def probe(command,cwd):
    p=subprocess.run(command,cwd=cwd,capture_output=True,text=True,timeout=30,check=False)
    if p.returncode:
        raise RuntimeError(f"preflight command failed: {command[0]}: {p.stderr[-1000:]}")
    return p.stdout.strip()


def source_snapshot(root):
    folder=Path(__file__).resolve().parent
    commit=probe(["git","rev-parse","HEAD"],root)
    status=probe(["git","status","--porcelain","--untracked-files=all","--",
                  str(folder.relative_to(root))],root)
    if status:
        raise ValueError("qualification sources must be committed and clean")
    return commit,{p.name:sha(p) for p in sorted(folder.glob("*.py"))}


def gpu_probe(root):
    code=("import torch,triton,json; "
          "n=torch.cuda.device_count(); "
          "assert n==1, 'expose exactly one CUDA device'; "
          "assert torch.cuda.get_device_capability(0)==(12,0), 'SM120 required'; "
          "p=torch.cuda.get_device_properties(0); "
          "print(json.dumps(dict(torch=torch.__version__,triton=triton.__version__,"
          "cuda=torch.version.cuda,gpu=p.name,capability=[12,0],vram=p.total_memory)))")
    info=json.loads(probe([sys.executable,"-c",code],root))
    # Optional telemetry, local only. Never interpret unavailable process
    # accounting as proof of exclusivity, particularly on Windows/WSL.
    try:
        info["nvidia_smi"]=probe(["nvidia-smi","--query-gpu=index,name,driver_version,memory.total,power.limit,clocks.sm,clocks.mem,temperature.gpu","--format=csv,noheader"],root)
    except (OSError,RuntimeError,subprocess.TimeoutExpired) as exc:
        info["nvidia_smi_error"]=str(exc)
    return info


def command_for(stage,args,session):
    out=session/(stage.name+".json")
    cmd=[sys.executable,"-m",PACKAGE+"."+stage.module,"--checkpoint",str(args.checkpoint),
         "--sha256",args.sha256,"--out",str(out),*stage.flags]
    if stage.policy:
        cmd+=["--calibration",str(args.calibration),"--calibration-sha",args.calibration_sha,
              "--development",str(args.development),"--development-sha",args.development_sha,
              "--tokenizer-sha",args.tokenizer_sha,"--policy-out",str(session/(stage.name+"_policy.safetensors"))]
    return cmd


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--sha256",required=True)
    p.add_argument("--session-dir",type=Path,required=True)
    p.add_argument("--lease-id",help="operator-attested exclusive local SM120 lease; never acquired here")
    p.add_argument("--expect-commit")
    p.add_argument("--through",choices=STAGES,default="H")
    p.add_argument("--context",type=int,default=128)
    p.add_argument("--steps",type=int,default=2)
    p.add_argument("--fraction",type=float,default=.75)
    p.add_argument("--graph",action="store_true")
    p.add_argument("--compare-original",action="store_true")
    p.add_argument("--timeout-seconds",type=int,default=3600,help="per stage")
    p.add_argument("--max-roots",type=int,default=8)
    p.add_argument("--pairs",type=int,default=1)
    p.add_argument("--cross-pairs",type=int,default=1)
    for name in ("calibration","development"):
        p.add_argument("--"+name,type=Path)
    for name in ("calibration-sha","development-sha","tokenizer-sha"):
        p.add_argument("--"+name)
    p.add_argument("--plan-only",action="store_true",help="no files created or hardware touched")
    a=p.parse_args()
    valid_sha=lambda x:isinstance(x,str) and re.fullmatch(r"[0-9a-fA-F]{64}",x)
    if (not valid_sha(a.sha256) or not 16<=a.context<=2040 or not 1<=a.steps<=8
            or a.context+a.steps>2048 or not .25<=a.fraction<1
            or not 8<=a.max_roots<=32 or not 1<=a.pairs<=4 or not 1<=a.cross_pairs<=4
            or not 1<=a.timeout_seconds<=86400):
        p.error("invalid fixed qualification inputs")
    if a.through in ROUTING and (a.calibration is None or a.development is None
            or a.calibration.resolve()==a.development.resolve()
            or not all(valid_sha(x) for x in (a.calibration_sha,a.development_sha,a.tokenizer_sha))):
        p.error("routing stages require distinct SHA-locked local task manifests")
    a.checkpoint=a.checkpoint.resolve()
    a.session_dir=a.session_dir.resolve()
    if a.calibration is not None:
        a.calibration=a.calibration.resolve()
    if a.development is not None:
        a.development=a.development.resolve()
    stages=plan(a)
    commands={s.name:command_for(s,a,a.session_dir) for s in stages}
    if a.plan_only:
        print(json.dumps({"evidence":"plan_only","through":a.through,"commands":commands,
                          "confirmation_authorized":False},indent=2))
        return
    if not a.lease_id or not a.lease_id.strip():
        p.error("explicit exclusive lease attestation required")
    root=Path(__file__).resolve().parents[4]
    a.session_dir.mkdir(parents=True,exist_ok=False)
    summary={"experiment":"DG-SASS-01-QUALIFY","evidence":"failed_or_blocked",
             "confirmation_authorized":False,"lease_id":a.lease_id,
             "checkpoint_sha256":a.sha256.lower(),"through":a.through,
             "platform":platform.platform(),"stages":[],"commands":commands}
    try:
        commit,sources=source_snapshot(root)
        summary.update(commit=commit,sources=sources)
        if a.expect_commit and commit.lower()!=a.expect_commit.lower():
            raise ValueError("source commit mismatch")
        verified_path(a.checkpoint,a.sha256)
        summary["hardware"]=gpu_probe(root)
        # This lock coordinates other invocations of THIS tool on the same
        # host. It cannot replace the operator's external exclusive GPU lease.
        import fcntl
        lock=Path(os.environ.get("TMPDIR","/tmp"))/"dg-sass01-qualification.lock"
        with lock.open("a") as fh:
            fcntl.flock(fh.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            json_write(a.session_dir/"session_start.json",summary)
            for stage in stages:
                print(f"[{stage.name}] running qualification",flush=True)
                t0=time.monotonic()
                out=a.session_dir/(stage.name+".json")
                log=a.session_dir/(stage.name+".log")
                entry={"stage":stage.name,"status":"failed","log":log.name}
                try:
                    rc=run_command(commands[stage.name],root,log,a.timeout_seconds)
                    entry["returncode"]=rc
                    if out.is_file():
                        entry.update(receipt=out.name,receipt_sha256=sha(out))
                    if rc!=0:
                        raise RuntimeError(f"child exited {rc}")
                    receipt=read_receipt(out)
                    gate(stage,receipt,a,sources[stage.module+".py"],
                         manifest_roots(a) if stage.policy else None)
                    if stage.policy:
                        policy=a.session_dir/(stage.name+"_policy.safetensors")
                        if sha(policy)!=receipt["policy_sha256"]:
                            raise ValueError("policy digest mismatch")
                        entry["policy_sha256"]=receipt["policy_sha256"]
                    # Recheck the source files after each child to prevent a
                    # mixed-version run from receiving a passing session.
                    current,current_sources=source_snapshot(root)
                    if (current,current_sources)!=(commit,sources):
                        raise ValueError("source changed during qualification")
                    entry["status"]="passed_smoke"
                except Exception as exc:
                    entry["error"]=repr(exc)
                finally:
                    entry["seconds"]=time.monotonic()-t0
                    summary["stages"].append(entry)
                    json_write(a.session_dir/(stage.name+"_gate.json"),entry)
                print(f"[{stage.name}] {entry['status']}",flush=True)
                if entry["status"]!="passed_smoke":
                    raise RuntimeError(f"blocked at {stage.name}: {entry.get('error')}")
            summary["evidence"]="local_engineering_smoke_only"
    except Exception as exc:
        summary["error"]=repr(exc)
    finally:
        json_write(a.session_dir/"qualification.json",summary)
    if summary["evidence"]=="failed_or_blocked":
        print(summary.get("error","qualification blocked"),file=sys.stderr)
        raise SystemExit(2)


if __name__=="__main__":
    main()
