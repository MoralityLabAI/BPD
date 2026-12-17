"""Equal-access response bases and calibration-only ridge selection.

Additive follow-up to transport.py. The first fixture remains unchanged.
"""
from __future__ import annotations
import json, zipfile
from pathlib import Path
import numpy as np
from .transport import (ARRAYS,load_bank,ident,weights,normalized_context,kernel,
                        root_average,sha,dump,source_lock)
from .readout import basis,random_basis
from .transport_native import rows_from_panel

RIDGES=(.01,.1,1.,10.,100.)
def query_effect(q,keys,values,delta,out_weight,*,gain=1.,scale=None):
    """Exact single-head softmax query-write response at the next residual.

    q and keys are effective attention coordinates AFTER any position
    transforms. No other query/key/value changes and no dropout. The output
    projection is [out,value_width]. Bias cancels. Multi-head/GQA and RoPE
    require the actual architecture's pre/post transforms from its adapter.
    """
    q,k,v,d,W=map(lambda a:np.asarray(a,dtype=np.float64),(q,keys,values,delta,out_weight))
    if q.ndim!=1 or d.shape!=q.shape or k.ndim!=2 or k.shape[1]!=q.size or v.ndim!=2 or len(v)!=len(k) or W.ndim!=2 or W.shape[1]!=v.shape[1] or not len(k) or any(not np.isfinite(a).all() for a in (q,k,v,d,W)):
        raise ValueError("invalid effective attention coordinates")
    scale=1/np.sqrt(q.size) if scale is None else float(scale)
    if not np.isfinite([gain,scale]).all():raise ValueError("invalid scale/gain")
    def softmax(x):
        e=np.exp(x-x.max());return e/e.sum()
    a=scale*(k@q);b=scale*(k@d)
    p=softmax(a);pp=softmax(a+b)
    exact=gain*(W@((pp-p)@v))
    tangent=gain*(W@((p*(b-p@b))@v))
    return exact,tangent

def archive_raw(directory,name,traces):
    """Store numerical native traces without pickle."""
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    if Path(name).name!=name or not name.endswith(".npz"):raise ValueError("invalid trace name")
    path=directory/name
    if path.exists():raise FileExistsError(path)
    arrays={f"{arm}__{key}":v for arm,tr in traces.items() for key,v in tr.items() if isinstance(v,np.ndarray)}
    np.savez_compressed(path,**arrays)
    return {"raw_file":name,"raw_sha256":sha(path)}

def audited_bank(path):
    """Recompute derived rows from raw trace archives and verify ledger linkage."""
    path=Path(path);m,a=load_bank(path)
    reports=json.loads((path.parent/"panels.json").read_text())
    rows=[];data=[];max_sham=0.;max_vec_error=0.
    for p in reports:
        if p["source_call"]!=m["source_call"] or p["target_calls"]!=m["target_calls"]:raise ValueError("panel address mismatch")
        name=p["raw_file"]
        if Path(name).name!=name:raise ValueError("invalid raw trace path")
        ap=path.parent.parent/"raw"/name
        if sha(ap)!=p["raw_sha256"]:raise ValueError("raw trace hash mismatch")
        with zipfile.ZipFile(ap) as z:
            if sum(i.file_size for i in z.infolist())>64*1024**2:raise ValueError("raw panel too large")
        traces={}
        with np.load(ap,allow_pickle=False) as f:
            for key in f.files:
                arm,field=key.split("__",1);traces.setdefault(arm,{})[field]=f[key]
        expected={"clean","sham",*[f"{arm}_{s}{sign}" for arm in ("component","random") for s in ("","small_") for sign in ("plus","minus")]}
        if set(traces)!=expected:raise ValueError("raw arm coverage mismatch")
        clean=traces["clean"]
        for arm,tr in traces.items():
            if any(not np.isfinite(v).all() for v in tr.values()):raise ValueError("nonfinite raw trace")
            for k in ("target","input","before","after","probabilities"):
                if tr[k].shape!=clean[k].shape:raise ValueError("raw geometry mismatch")
            probs=tr["probabilities"]
            if np.any(probs<0) or abs(float(probs.sum())-1)>1e-5:raise ValueError("invalid probability head")
            if arm=="clean":continue
            d=tr["after"].astype(float)-tr["before"].astype(float)
            r=tr["target"].astype(float)-clean["target"]
            pd=probs.astype(float)-clean["probabilities"]
            if not np.array_equal(d,tr["delivered_delta"]) or not np.array_equal(r,tr["response"]) or not np.array_equal(pd,tr["probability_delta"]):raise ValueError("derived native response mismatch")
            if abs(float(np.linalg.norm(d))-p["arms"][arm]["delivered_l2"])>1e-12:raise ValueError("dose replay mismatch")
            if arm=="sham":max_sham=max(max_sham,float(np.max(abs(r))),float(np.max(abs(pd))))
            max_vec_error=max(max_vec_error,p["arms"][arm]["vector_error_l2"])
        meta={k:p[k] for k in ("root_id","case_id","split","component","dose","prompt_sha256","token_ids_sha256")}
        rr,dd=rows_from_panel(p,traces,meta);rows.extend(rr);data.extend(dd)
    if rows!=m["rows"]:raise ValueError("ledger and bank row roster differ")
    for k in ARRAYS:
        if not np.array_equal(np.stack([r[k] for r in data]),a[k]):raise ValueError("bank arrays differ from raw replay")
    return m,a,{"replayed_panels":len(reports),"replayed_rows":len(rows),"max_sham":max_sham,"max_vector_error":max_vec_error}

def split_guard(train,cal,ev=None):
    others=[cal]+([ev] if ev is not None else [])
    for m in others:
        if ident(m)!=ident(train):raise ValueError("transport identity differs")
    banks=[train]+others
    for i,m in enumerate(banks):
        for n in banks[i+1:]:
            for field in ("root_id","prompt_sha256","token_ids_sha256"):
                if {r[field] for r in m["rows"]}&{r[field] for r in n["rows"]}:raise ValueError("exposed "+field)
    for m,s in zip(banks,("train","calibration","evaluation")):
        if {r["split"] for r in m["rows"]}!={s}:raise ValueError("unexpected split")

def fit_control(train_bank,calibration_bank,out,*,rank=4,seed=22):
    tm,a,ta=audited_bank(train_bank);cm,b,ca=audited_bank(calibration_bank);split_guard(tm,cm)
    if type(rank)is not int or not 1<=rank<=32:raise ValueError("invalid fixed rank")
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    arrays={};cal_report={};selections={}
    # Identical number of roots, signs and nominal doses in both arms.
    for arm in ("component","random"):
        i=np.array([r["arm"]==arm for r in tm["rows"]]);rr=[r for r,keep in zip(tm["rows"],i) if keep]
        D=a["delta"][i].astype(float);C=normalized_context(a["context"][i]);Y=a["response"][i].astype(float)
        w=weights(rr);s=np.sqrt(w)
        scale=float(np.sqrt(np.average(np.sum(D*D,axis=1),weights=w)))
        Q=np.stack([basis((Y[:,t]*s[:,None]).T,rank) for t in range(Y.shape[1])])
        arrays[f"{arm}_basis"]=Q;arrays[f"{arm}_D"]=D;arrays[f"{arm}_C"]=C;arrays[f"{arm}_scale"]=np.array(scale)
        # Calibration of both transport classes on the same arm's fresh roots.
        j=np.array([r["arm"]==arm for r in cm["rows"]]);rs=[r for r,keep in zip(cm["rows"],j) if keep]
        y=b["response"][j];dc=b["delta"][j].astype(float);cc=normalized_context(b["context"][j])
        for mode in ("global","contextual"):
            ctx=mode=="contextual";K=kernel(D,C,D,C,scale,ctx)
            Kc=kernel(dc,cc,D,C,scale,ctx)
            Z=np.einsum("ntd,tdr->ntr",Y,Q)
            candidates=[]
            for lam in RIDGES:
                coeff=np.stack([s[:,None]*np.linalg.solve(s[:,None]*K*s[None,:]+lam*np.eye(len(D)),s[:,None]*Z[:,t]) for t in range(Y.shape[1])])
                pred=np.stack([(Kc@coef)@q.T for coef,q in zip(coeff,Q)],axis=1)
                mse=float(np.mean(root_average(np.mean((pred-y)**2,axis=-1),rs)))
                candidates.append((mse,lam,coeff))
            best=min(candidates,key=lambda x:(x[0],x[1]))
            key=f"{arm}_{mode}";arrays[key]=best[2];selections[key]=best[1]
            cal_report[key]=[{"ridge":v[1],"root_mse":v[0]} for v in candidates]
    idx=np.array([r["arm"]=="component" for r in tm["rows"]])
    rows=[r for r,k in zip(tm["rows"],idx) if k];w=weights(rows);H=a["clean"][idx].astype(float)
    arrays["clean_pca"]=np.stack([basis(((H[:,t]-np.average(H[:,t],weights=w,axis=0))*np.sqrt(w)[:,None]).T,rank) for t in range(H.shape[1])])
    arrays["random_residual"]=np.stack([random_basis(H.shape[-1],rank,seed+t) for t in range(H.shape[1])])
    np.savez_compressed(out/"frozen.npz",**arrays)
    meta={"schema":"bpd-sae/response-control-frozen/v1","identity":ident(tm),
          "source_lock":source_lock(),"control_source_sha256":sha(__file__),
          "train_manifest_sha256":sha(train_bank),"calibration_manifest_sha256":sha(calibration_bank),
          "arrays_sha256":sha(out/"frozen.npz"),"rank":rank,"seed":seed,"ridge_candidates":list(RIDGES),
          "chosen_ridge":selections,"calibration_scores":cal_report,"train_audit":ta,"calibration_audit":ca,
          "exposure":{k:sorted({r[k] for m in (tm,cm) for r in m["rows"]}) for k in ("root_id","prompt_sha256","token_ids_sha256")},
          "scientific_winner":None}
    dump(out/"frozen.json",meta);return meta

def evaluate_control(evaluation_bank,frozen,out):
    m,a,audit=audited_bank(evaluation_bank);frozen=Path(frozen);f=json.loads((frozen/"frozen.json").read_text())
    if f["schema"]!="bpd-sae/response-control-frozen/v1" or f["identity"]!=ident(m) or f["control_source_sha256"]!=sha(__file__) or f["source_lock"]!=source_lock() or f["arrays_sha256"]!=sha(frozen/"frozen.npz"):raise ValueError("frozen source/identity mismatch")
    if {r["split"] for r in m["rows"]}!={"evaluation"}:raise ValueError("evaluation-only")
    for k,v in f["exposure"].items():
        if set(v)&{r[k] for r in m["rows"]}:raise ValueError("exposed "+k)
    with np.load(frozen/"frozen.npz",allow_pickle=False) as z:arrays={k:z[k] for k in z.files}
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    D=a["delta"].astype(float);C=normalized_context(a["context"])
    pred={"zero":np.zeros_like(a["response"])}
    for arm in ("component","random"):
        for mode in ("global","contextual"):
            K=kernel(D,C,arrays[f"{arm}_D"],arrays[f"{arm}_C"],float(arrays[f"{arm}_scale"]),mode=="contextual")
            Q=arrays[f"{arm}_basis"]
            pred[f"{arm}_{mode}"]=np.stack([(K@coef)@q.T for coef,q in zip(arrays[f"{arm}_{mode}"],Q)],axis=1)
    np.savez_compressed(out/"predictions.npz",**pred)
    # Privileged diagnostic is scored separately, not a trained prediction.
    pred["local_centered_difference_privileged"]=a["tangent"]
    report={"schema":"bpd-sae/response-control-results/v1","identity":ident(m),"rank":f["rank"],
            "n_roots":len({r["root_id"] for r in m["rows"]}),"n_rows":len(m["rows"]),
            "chosen_ridge":f["chosen_ridge"],"audit":audit,
            "frozen_manifest_sha256":sha(frozen/"frozen.json"),"evaluation_manifest_sha256":sha(evaluation_bank),
            "prediction_sha256":sha(out/"predictions.npz"),"by_arm":{},"scientific_winner":None}
    for arm in ("component","random"):
        idx=np.array([r["arm"]==arm for r in m["rows"]]);rs=[r for r,k in zip(m["rows"],idx) if k];y=a["response"][idx]
        energy=root_average(np.sum(y*y,axis=-1),rs)
        def ratio(v):return [float(x/e) if e>1e-24 else None for x,e in zip(v,energy)]
        ret={}
        for name in ("component_basis","random_basis","clean_pca","random_residual"):
            # Random_basis here is a learned response span from matched
            # random source edits; random_residual is the untrained control.
            z=np.einsum("ntd,tdr->ntr",y,arrays[name])
            ret[name]=ratio(root_average(np.sum(z*z,axis=-1),rs))
        report["by_arm"][arm]={"retained_energy_fraction":ret,"prediction_relative_squared_error":{
            name:ratio(root_average(np.sum((p[idx]-y)**2,axis=-1),rs)) for name,p in pred.items()}}
    dump(out/"results.json",report);return report
