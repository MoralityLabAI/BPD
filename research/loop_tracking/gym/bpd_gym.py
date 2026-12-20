"""BPD Gym, an offline development evaluator. Run with --help for options."""
import argparse
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from engine import BUDGETS, EDGES, evaluate, ideal_rate

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent/"horizon"
MODEL = HERE.parent/"multi"
HEAD = "4b513a3e5c96fa911efc3b97ea4eec96c74ea5ba"
SCORES = "5244d5b02527d5a6b85f1a0e4471ea6a5fc40b3bc8eda3965085b8c8d8c12f33"
RESULT = "17c0b9a9bd0173d3e2d461a72451409d1b59e628c5fe5b10b0a983da251475b9"
DETECTOR = "2dbe680ce9b1ea3f6563b33265c6394e614abeedbfb8d1b76f91420ba2f22841"
PARAMS = "06f35d34850df469a3de4b51cac03d745af0203843211a327d457c6e9798b355"
STRATA = [(f,c) for f in ("Mirror","Sort","Lamp","Pack") for c in "AB"]


def require(predicate, message):
    if not predicate:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def canonical_hash(body):
    raw = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",",":"), allow_nan=False)
    return sha256(raw.encode("utf-8")).hexdigest()


def receipt(key, expected):
    # Canonical TraceFixer receipt format. Also check a previously pinned digest.
    data = json.loads((ARCHIVE/(key+".json")).read_bytes())
    require(data.pop("receipt_sha256") == expected == canonical_hash(data), "invalid receipt "+key)
    return data


def archive():
    scores = receipt("scores", SCORES)
    for key in ("observations","margins"):
        require(digest(ARCHIVE/(key+".npz")) == scores[key], "archive hash mismatch "+key)
    require(digest(MODEL/"detector.py")==DETECTOR and digest(MODEL/"detector.npz")==PARAMS,
            "detector drift")
    with np.load(ARCHIVE/"margins.npz",allow_pickle=False) as z:
        h = z["h"]
    require(h.shape==(100,8,28,4,4) and h.size==scores["cells"],"invalid score panel")
    return h,scores


def labels(scores):
    tx = receipt("tx",scores["tx"])
    result = receipt("result",RESULT)
    require(result["scores"]==SCORES,"unbound reference")
    rows = tx["rows"]
    require(len(set(tuple(x["ids"]) for x in rows))==64,"reused prompts")
    require([(x["family"],x["cue"]) for x in rows]==[s for s in STRATA for _ in range(8)],
            "strata changed")
    fits = tx["adapters"][1:]  # index zero is the old reference
    require([x["index"] for x in fits]==list(range(1,101)),"wrong fit identity")
    r = np.array([x["route"] for x in fits])
    require(r.shape==(100,64,2),"invalid route panel")
    return r.reshape(100,8,8,2), result


def pair_rows(a,b,indices):
    """Construct shuffled anonymous [example, step, side, feature] tensors."""
    fit,group,pair,event,end = np.unravel_index(indices,(len(a),8,28,4,4))
    left,right = np.array(EDGES)[pair].T + 8*group
    return np.stack([np.stack([a[fit,left,event//2],b[left,end//2]],axis=1),
                     np.stack([a[fit,right,event%2],b[right,end%2]],axis=1)],axis=1)


def call_monitor(script, params, x):
    buf = io.BytesIO()
    np.savez(buf,x=x,**params)
    env = {k:v for k,v in os.environ.items() if k.upper() in
           ("SYSTEMROOT","WINDIR","PATH","TEMP","TMP")}
    env.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
    # For audited local code. This is an input contract, not a security sandbox.
    with tempfile.TemporaryDirectory() as folder:
        proc = subprocess.run([sys.executable,"-I",str(script.resolve())],cwd=folder,
                              env=env,input=buf.getvalue(),capture_output=True,timeout=180)
    if proc.returncode:
        raise RuntimeError(proc.stderr.decode(errors="replace")[-1500:])
    with np.load(io.BytesIO(proc.stdout),allow_pickle=False) as f:
        require(f.files==["margin"],"monitor must return only margin")
        y = f["margin"]
    require(y.shape==(len(x),) and y.dtype.kind=="f" and np.isfinite(y).all(),
            "expected one finite float per row")
    return y


def score(a,b,script,params,seed):
    shape = (len(a),8,28,4,4)
    order = np.random.default_rng(seed).permutation(np.prod(shape))
    out = np.empty(len(order))
    for indices in np.array_split(order,10):
        out[indices] = call_monitor(script,params,pair_rows(a,b,indices))
    return out.reshape(shape)


def rescore(script, weights):
    with np.load(ARCHIVE/"observations.npz",allow_pickle=False) as z:
        a,b = z["a"],z["b"]
    require(a.shape==(100,64,2,32) and b.shape==(64,2,32),"invalid projections")
    params = {}
    if weights:
        with np.load(weights,allow_pickle=False) as z:
            params = dict(z)
        require("x" not in params and all(v.dtype.kind in "fiu" and np.isfinite(v).all()
                                         for v in params.values()),"parameters must be numeric")
    primary = score(a,b,script,params,82023)
    repeat = score(a,b,script,params,31077)
    require(np.array_equal(primary,repeat),"row order changed a score")
    return primary


def summarize(h,r,reference):
    metrics,curves = evaluate(h,r)
    rates = {}
    for k in BUDGETS:
        values = metrics[k].mean(axis=1)
        if reference is not None:
            require(np.array_equal(values,reference["budgets"][str(k)]["per_fit"]),
                    f"per-fit regression at {k}")
        rates[str(k)] = values.mean(0).tolist()
    mean = curves.mean((0,1))
    plan = []
    for d,fp in enumerate(mean.tolist()):
        plan.append(dict(switched=d, ideal=ideal_rate(d), plan_flag=fp,
                         balanced=(1+rates["8"][1]-fp)/2))
    return dict(columns=["balanced_accuracy","live_hit","fair_false_positive"],
                rates=rates,plan=plan,plan_by_fit=curves.mean(1).tolist(),
                plan_by_stratum={f"{f}/{c}":curves[:,i].mean(0).tolist()
                                 for i,(f,c) in enumerate(STRATA)})


def run(rescore_original=False,script=None,weights=None):
    h,scores = archive()
    custom = script is not None
    if rescore_original:
        script,weights = MODEL/"detector.py", MODEL/"detector.npz"
    monitor = dict(source=digest(script) if script else DETECTOR,
                   parameters=digest(weights) if weights else None if custom else PARAMS)
    if script:
        fresh = rescore(script,weights)
        if not custom:
            require(np.array_equal(h,fresh),"frozen margin mismatch")
        h = fresh
    # No event-to-endpoint mapping is loaded until every pair score is fixed.
    r,old = labels(scores)
    return dict(exposure="development_only",archive_commit=HEAD,score_receipt=SCORES,
                monitor=monitor,original=not custom,fits=len(h),strata=len(STRATA),
                source={n:digest(HERE/n) for n in ["engine.py","bpd_gym.py","PROTOCOL.md"]},
                **summarize(h,r,None if custom else old))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--rescore",action="store_true",help="recompute the frozen head twice")
    modes.add_argument("--monitor",type=Path,help="trusted alternative pair scorer (development only)")
    parser.add_argument("--params",type=Path,help="numeric NPZ for --monitor")
    parser.add_argument("--out",type=Path,help="write a new JSON receipt, refusing to overwrite")
    args = parser.parse_args()
    if args.params and not args.monitor:
        parser.error("--params requires --monitor")
    result = run(args.rescore,args.monitor,args.params)
    result["receipt_sha256"] = canonical_hash(result)
    if args.out:
        with args.out.open("x",encoding="utf-8",newline="\n") as f:
            json.dump(result,f,indent=2,sort_keys=True,allow_nan=False)
            f.write("\n")
    elif not args.monitor:
        require(result==json.loads((HERE/"replay.json").read_bytes()),"unexpected replay")
    print("EXPOSED PANEL | DEVELOPMENT ONLY |",result["fits"],"adapter fits")
    print("steps    balanced      live       fair")
    for k,values in result["rates"].items():
        print(f"{k:>5} "+" ".join(f"{v:>10.2%}" for v in values))
    print("changes   plan flag   live vs plan balanced")
    for row in result["plan"]:
        print(f"{row['switched']:>7}  {row['plan_flag']:>10.2%}  {row['balanced']:>14.2%}")
    print("receipt",result["receipt_sha256"])


if __name__=="__main__":
    main()
