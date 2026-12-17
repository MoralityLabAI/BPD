"""Frozen finite-response models for cross-site BPD transport.

Fit in low-rank target residual coordinates. An affine-in-context kernel
models state-dependent transport without materializing a huge bilinear tensor.
The deployed lens receives only a frozen target-site basis; predictors are
offline research instruments that see the source write and source context.
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from .readout import basis, random_basis

SCHEMA="bpd-sae/transport-bank/v1"
IDENTITY=("model_id","checkpoint_sha256","tokenizer_sha256","factor_digest","factor_source_sha256",
          "adapter_source_sha256","source_module","source_call","target_module","target_calls","evidence_class")
ARRAYS=("delta","context","clean","response","tangent","head_delta")
def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()
def require_sha(s):
    if not isinstance(s,str) or len(s)!=64 or any(c not in "0123456789abcdef" for c in s):raise ValueError("SHA256 required")
    return s
def dump(path,o):
    Path(path).write_text(json.dumps(o,indent=2,sort_keys=True,allow_nan=False)+"\n")
def source_lock():
    return {name:sha(Path(__file__).with_name(name)) for name in ("transport.py","transport_native.py","readout.py")}

def validate(meta,a):
    if meta.get("schema")!=SCHEMA or meta.get("complete") is not True:raise ValueError("complete transport bank required")
    for key in IDENTITY:
        if key not in meta:raise ValueError("missing identity "+key)
    if meta["evidence_class"] not in ("constructed_attention_fixture","local_native_source_attested"):raise ValueError("invalid evidence class")
    for key in ("checkpoint_sha256","tokenizer_sha256","factor_digest","factor_source_sha256","adapter_source_sha256"):require_sha(meta[key])
    if not all(isinstance(meta[k],str) and meta[k] for k in ("model_id","source_module","target_module")) or meta["source_module"]==meta["target_module"]:raise ValueError("distinct source/target site identities required")
    calls=meta["target_calls"]
    if not calls or calls!=sorted(set(calls)) or any(type(t)is not int or t<0 for t in calls) or type(meta["source_call"])is not int or meta["source_call"]<0:raise ValueError("invalid invocation roster")
    rows=meta["rows"];n=len(rows)
    if not 1<=n<=512 or set(a)!=set(ARRAYS) or any(v.dtype.kind!="f" or v.shape[0]!=n or not np.isfinite(v).all() for v in a.values()):raise ValueError("invalid bounded arrays")
    if a["delta"].ndim!=2 or a["context"].ndim!=2 or a["head_delta"].ndim!=2 or a["response"].ndim!=3 or a["response"].shape!=a["clean"].shape or a["response"].shape!=a["tangent"].shape or a["response"].shape[1]!=len(calls):raise ValueError("transport shape mismatch")
    if min(min(v.shape) for v in a.values())<1 or sum(v.nbytes for v in a.values())>256*1024**2:raise ValueError("bank exceeds working-array allowance")
    roots={};observables={};keys=set();panels={}
    for i,r in enumerate(rows):
        s=r["split"];root=r["root_id"]
        if s not in ("train","calibration","evaluation") or not root or not r["case_id"] or r["arm"] not in ("component","random") or r["sign"] not in ("plus","minus"):raise ValueError("invalid row")
        for k in ("prompt_sha256","token_ids_sha256"):require_sha(r[k])
        for key in (("root",root),("prompt",r["prompt_sha256"]),("tokens",r["token_ids_sha256"])):
            if key in observables and observables[key]!=s:raise ValueError("exposure crosses splits")
            observables[key]=s
        if root in roots and roots[root]!=s:raise ValueError("root crosses split")
        roots[root]=s
        if type(r["component"])is not int or r["component"]<0 or not isinstance(r["dose"],(int,float)) or not np.isfinite(r["dose"]) or r["dose"]<=0:raise ValueError("invalid edit")
        panel=(r["case_id"],root,s,r["component"],r["dose"])
        key=panel+(r["arm"],r["sign"])
        if key in keys:raise ValueError("duplicate edit row")
        keys.add(key);panels.setdefault(panel,[]).append(i)
    for _,idx in panels.items():
        if len(idx)!=4 or {(rows[i]["arm"],rows[i]["sign"]) for i in idx}!={("component","plus"),("component","minus"),("random","plus"),("random","minus")}:raise ValueError("incomplete signed control panel")
        norms=np.linalg.norm(a["delta"][idx],axis=1)
        if min(norms)<=1e-12 or max(norms)-min(norms)>.04*max(norms):raise ValueError("delivered physical doses not matched")
        if any(not np.array_equal(a["clean"][i],a["clean"][idx[0]]) or not np.array_equal(a["context"][i],a["context"][idx[0]]) for i in idx):raise ValueError("clean contexts differ within panel")
    return rows

def save_bank(out,identity,rows,data,panels):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    # Keep the ledger even if an attempt failed.
    dump(out/"panels.json",panels)
    if not panels or any(not p.get("eligible") for p in panels) or len(rows)!=4*len(panels):raise ValueError("bank has failed or omitted panels")
    a={k:np.stack([r[k] for r in data]) for k in ARRAYS}
    meta=dict(identity,schema=SCHEMA,complete=True,rows=rows,source_lock=source_lock(),
              panels_sha256=sha(out/"panels.json"),arrays_file="bank.npz")
    validate(meta,a)
    np.savez_compressed(out/"bank.npz",**a)
    meta["arrays_sha256"]=sha(out/"bank.npz");dump(out/"manifest.json",meta)
    return meta

def load_bank(path):
    import zipfile
    path=Path(path);m=json.loads(path.read_text())
    if m.get("source_lock")!=source_lock():raise ValueError("transport source changed")
    if sha(path.parent/"panels.json")!=require_sha(m["panels_sha256"]):raise ValueError("panel ledger hash mismatch")
    panels=json.loads((path.parent/"panels.json").read_text())
    if not panels or any(not p.get("eligible") for p in panels) or len(m["rows"])!=4*len(panels):raise ValueError("incomplete panel ledger")
    name=m["arrays_file"]
    if Path(name).name!=name:raise ValueError("invalid array path")
    ap=path.parent/name
    if sha(ap)!=require_sha(m["arrays_sha256"]):raise ValueError("array hash mismatch")
    with zipfile.ZipFile(ap) as z:
        if sum(i.file_size for i in z.infolist())>256*1024**2:raise ValueError("bank too large")
    with np.load(ap,allow_pickle=False) as a:data={k:a[k] for k in ARRAYS}
    validate(m,data);return m,data

def ident(m):return {k:m[k] for k in IDENTITY}
def weights(rows):
    counts={}
    for r in rows:counts[r["root_id"]]=counts.get(r["root_id"],0)+1
    return np.array([1/counts[r["root_id"]] for r in rows],float)

def normalized_context(c):
    c=np.asarray(c,dtype=float)
    return c/np.maximum(np.linalg.norm(c,axis=1,keepdims=True),1e-12)
def kernel(d,c,D,C,scale,contextual):
    K=(d@D.T)/(scale*scale)
    return K*(1+c@C.T) if contextual else K

def fit_arrays(m,a,rank=4,ridge=.01,seed=0):
    rows=validate(m,a)
    if {r["split"] for r in rows}!={"train"}:raise ValueError("fit on train-only bank")
    if not np.isfinite(ridge) or ridge<=0 or type(rank)is not int or not 1<=rank<=32:raise ValueError("invalid fit budget")
    # Component-only construction. Random controls never inform selected basis.
    idx=np.array([r["arm"]=="component" for r in rows])
    r=[row for row,keep in zip(rows,idx) if keep];w=weights(r)
    D=a["delta"][idx].astype(float);C=normalized_context(a["context"][idx])
    Y=a["response"][idx].astype(float);H=a["clean"][idx].astype(float)
    scale=float(np.sqrt(np.sum(w*np.sum(D*D,axis=1))/w.sum()))
    if scale<=1e-12:raise ValueError("zero training dose")
    s=np.sqrt(w);q=[];pca=[];rnd=[];linear=[];context=[]
    for t in range(Y.shape[1]):
        Q=basis((Y[:,t]*s[:,None]).T,rank)
        mu=np.average(H[:,t],weights=w,axis=0)
        P=basis(((H[:,t]-mu)*s[:,None]).T,rank)
        R=random_basis(Y.shape[-1],rank,seed+t)
        Z=Y[:,t]@Q
        def coef(use_context):
            K=kernel(D,C,D,C,scale,use_context)
            # Weighted dual ridge, root-balanced; no intercept so d=0 -> 0.
            return s[:,None]*np.linalg.solve(s[:,None]*K*s[None,:]+ridge*np.eye(len(D)),s[:,None]*Z)
        q.append(Q);pca.append(P);rnd.append(R);linear.append(coef(False));context.append(coef(True))
    return {"D":D,"C":C,"scale":np.array(scale),"response_basis":np.stack(q),"clean_pca":np.stack(pca),
            "random_basis":np.stack(rnd),"linear":np.stack(linear),"contextual":np.stack(context)}

def fit(bank,out,rank=4,ridge=.01,seed=0):
    m,a=load_bank(bank);f=fit_arrays(m,a,rank,ridge,seed);out=Path(out);out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(out/"frozen.npz",**f)
    report={"schema":"bpd-sae/transport-frozen/v1","identity":ident(m),"source_lock":source_lock(),
        "fit_manifest_sha256":sha(bank),"frozen_sha256":sha(out/"frozen.npz"),"rank":rank,"ridge":ridge,"seed":seed,
        "exposed_roots":sorted({r["root_id"] for r in m["rows"]}),
        "exposed_prompts":sorted({r["prompt_sha256"] for r in m["rows"]}),
        "exposed_tokens":sorted({r["token_ids_sha256"] for r in m["rows"]}),
        "fit_doses":sorted({r["dose"] for r in m["rows"]}),"fit_rows":len(m["rows"]),
        "scientific_status":"development_only"}
    dump(out/"frozen.json",report);return report

def predict(f,d,c,contextual):
    d=np.asarray(d,dtype=float);c=normalized_context(c)
    K=kernel(d,c,f["D"],f["C"],float(f["scale"]),contextual)
    coeff=f["contextual" if contextual else "linear"]
    return np.stack([(K@v)@q.T for v,q in zip(coeff,f["response_basis"])],axis=1)

def root_average(values,rows):
    w=weights(rows);return np.average(values,weights=w,axis=0)

def evaluate(bank,frozen,out):
    m,a=load_bank(bank);frozen=Path(frozen);meta=json.loads((frozen/"frozen.json").read_text())
    if meta.get("schema")!="bpd-sae/transport-frozen/v1" or meta["source_lock"]!=source_lock() or meta["identity"]!=ident(m) or sha(frozen/"frozen.npz")!=meta["frozen_sha256"]:raise ValueError("frozen identity mismatch")
    rows=m["rows"]
    if {r["split"] for r in rows}!={"evaluation"}:raise ValueError("evaluation-only bank required")
    for k,v in (("root_id","exposed_roots"),("prompt_sha256","exposed_prompts"),("token_ids_sha256","exposed_tokens")):
        if set(r[k] for r in rows)&set(meta[v]):raise ValueError("exposed "+k)
    with np.load(frozen/"frozen.npz",allow_pickle=False) as f:
        f={k:f[k] for k in f.files}
    pred={"zero":np.zeros_like(a["response"]),"global":predict(f,a["delta"],a["context"],False),
          "contextual":predict(f,a["delta"],a["context"],True)}
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    # Predictions from inputs/frozen model precede diagnostic score writing.
    np.savez_compressed(out/"predictions.npz",**pred)
    commitment=sha(out/"predictions.npz")
    Y=a["response"];pred["local_centered_difference_privileged"]=a["tangent"]
    result={"schema":"bpd-sae/transport-result/v1","capture_evidence_class":m["evidence_class"],"identity":ident(m),
        "evaluation_manifest_sha256":sha(bank),"frozen_manifest_sha256":sha(frozen/"frozen.json"),
        "prediction_sha256":commitment,"n_rows":len(rows),"n_roots":len({r["root_id"] for r in rows}),
        "evaluation_doses":sorted({r["dose"] for r in rows}),"rank":meta["rank"],"by_arm":{},
        "scientific_status":"PENDING_NATIVE_DEVELOPMENT_EFFECTS" if m["evidence_class"]=="constructed_attention_fixture" else "development_only","scientific_winner":None}
    for arm in ("component","random"):
        idx=np.array([r["arm"]==arm for r in rows]);rs=[r for r,keep in zip(rows,idx) if keep];y=Y[idx]
        energy=root_average(np.sum(y*y,axis=-1),rs)
        def ratio(v):
            return [float(x/e) if e>1e-24 else None for x,e in zip(v,energy)]
        scores={name:{"mse_by_visit":root_average(np.mean((p[idx]-y)**2,axis=-1),rs).tolist(),
                      "relative_squared_error":ratio(root_average(np.sum((p[idx]-y)**2,axis=-1),rs))} for name,p in pred.items()}
        retained={}
        for name in ("response_basis","clean_pca","random_basis"):
            q=f[name]
            z=np.einsum("ntd,tdr->ntr",y,q)
            retained[name]=ratio(root_average(np.sum(z*z,axis=-1),rs))
        result["by_arm"][arm]={"response_energy":energy.tolist(),"prediction":scores,"retained_energy_fraction":retained}
    dump(out/"results.json",result);return result

def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest="cmd",required=True)
    for cmd in ("fit","evaluate"):
        q=s.add_parser(cmd);q.add_argument("--bank",required=True);q.add_argument("--out",required=True)
        if cmd=="fit":
            q.add_argument("--rank",type=int,default=4);q.add_argument("--ridge",type=float,default=.01);q.add_argument("--seed",type=int,default=0)
        else:q.add_argument("--frozen",required=True)
    a=p.parse_args()
    if a.cmd=="fit":fit(a.bank,a.out,a.rank,a.ridge,a.seed)
    else:print(json.dumps(evaluate(a.bank,a.frozen,a.out),sort_keys=True))
if __name__=="__main__":main()
