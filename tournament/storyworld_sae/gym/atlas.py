"""BPD-SAE atlas v1: site-aligned finite component-to-feature maps.

The local re-encoding maps are algebraic/observational. Native continuation
effects have their own receipts (atlas_native.py). No protected cohort access.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from .sae import TopKSAE, fit_sae
from .analyze import fit_probe, predict, load_targets
from .trace import select_sae_features

def file_sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

SCHEMA = "bpd-sae/atlas-capture/v1"
IDENTITY = ("model_id", "checkpoint_sha256", "factor_source_sha256",
            "adapter_source_sha256", "tokenizer_sha256", "module_path",
            "physical_layer", "hook", "visits", "factor_digest", "evidence_class")
HEX = set("0123456789abcdef")

def require_hash(value):
    if not isinstance(value, str) or len(value) != 64 or set(value)-HEX:
        raise ValueError("expected SHA256")
    return value

def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False)+"\n")

def digest_arrays(arrays):
    h=hashlib.sha256()
    for name in sorted(arrays):
        a=np.ascontiguousarray(arrays[name])
        if a.dtype.kind!="f" or not np.isfinite(a).all():
            raise ValueError("nonfinite or nonfloating factor")
        h.update(json.dumps([name,str(a.dtype),list(a.shape)],separators=(",",":")).encode())
        h.update(memoryview(a).cast("B"))
    return h.hexdigest()

def factor_bank(weight,V,U,bias,max_bytes=256*1024**2):
    """Use original TiedComponentLinear convention W=(V U)^T+E.

    Do not materialize E or every rank-one matrix. Float32 snapshots of native
    tensors are sufficient to identify this exported bank, not checkpoint bytes.
    """
    values={"weight":np.asarray(weight),"V":np.asarray(V),"U":np.asarray(U),"bias":np.asarray(bias)}
    if sum(a.nbytes for a in values.values())>max_bytes: raise ValueError("factor bank exceeds RAM allowance")
    w,v,u,b=(values[k] for k in ("weight","V","U","bias"))
    if w.ndim!=2 or v.ndim!=2 or u.ndim!=2 or min(w.shape)<1 or v.shape[0]!=w.shape[1] or u.shape!=(v.shape[1],w.shape[0]) or v.shape[1]<1 or b.shape!=(w.shape[0],):
        raise ValueError("factor dimensions disagree")
    return values,digest_arrays(values)

def component_write(x,bank,c):
    v,u=bank["V"],bank["U"]
    if type(c) is not int or not 0<=c<v.shape[1]: raise ValueError("invalid component id")
    x=np.asarray(x,dtype=np.float64)
    return (x@v[:,c].astype(np.float64))[...,None]*u[c].astype(np.float64)

def check_geometry(x,h,bank,atol=1e-5,rtol=5e-3):
    """Check actual linear module output including bias, one vector at a time."""
    x,h=np.asarray(x),np.asarray(h)
    if x.ndim!=3 or h.ndim!=3 or x.shape[:2]!=h.shape[:2] or x.shape[-1]!=bank["weight"].shape[1] or h.shape[-1]!=bank["weight"].shape[0] or min(x.shape)<1 or not np.isfinite(x).all() or not np.isfinite(h).all():
        raise ValueError("capture shape/finiteness mismatch")
    max_rel=0.;max_abs=0.;res=[];norm=[]
    # No [cases,visits,components,width] allocation.
    for i in range(len(x)):
        for t in range(x.shape[1]):
            xi=x[i,t].astype(np.float64)
            target=np.concatenate([block.astype(np.float64)@xi for block in (bank["weight"][j:j+128] for j in range(0,bank["weight"].shape[0],128))])
            reconstructed=(xi@bank["V"])@bank["U"]
            expected=target+bank["bias"]
            err=float(np.linalg.norm(h[i,t].astype(np.float64)-expected))
            denom=float(np.linalg.norm(expected))
            max_rel=max(max_rel,err/max(denom,1e-12))
            max_abs=max(max_abs,float(np.max(np.abs(h[i,t]-expected))))
            if err>atol+rtol*denom: raise ValueError("capture is not the declared affine output")
            res.append(float(np.linalg.norm(target-reconstructed)**2))
            norm.append(float(np.linalg.norm(target)**2))
    return {"max_relative_l2":max_rel,"max_abs":max_abs,
            "residual_write_energy_fraction":sum(res)/max(sum(norm),1e-30),
            "absolute_l2_tolerance":atol,"relative_l2_tolerance":rtol}

def load_capture(path,max_bytes=512*1024**2):
    path=Path(path);m=json.loads(path.read_text())
    if max_bytes<1:raise ValueError("invalid RAM allowance")
    if m.get("schema")!=SCHEMA or m.get("complete") is not True or m.get("hook")!="linear_output":
        raise ValueError("requires complete linear-output capture")
    if m.get("evidence_class") not in ("fixture","local_native_source_attested"): raise ValueError("invalid evidence class")
    for key in ("model_id","module_path"):
        if not isinstance(m.get(key),str) or not m[key]:raise ValueError("missing identity")
    for key in ("checkpoint_sha256","factor_source_sha256","adapter_source_sha256","tokenizer_sha256","factor_digest"):require_hash(m.get(key))
    if type(m.get("physical_layer")) is not int or m["physical_layer"]<0:raise ValueError("invalid layer")
    visits=m["visits"]
    if not visits or visits!=sorted(set(visits)) or any(type(v)is not int or v<0 for v in visits):raise ValueError("invalid invocation roster")
    # Restrict archive to a sibling filename; check uncompressed member sizes.
    import zipfile
    name=m["arrays_file"]
    if Path(name).name!=name:raise ValueError("invalid array filename")
    ap=path.parent/name
    if file_sha256(ap)!=require_hash(m["arrays_sha256"]):raise ValueError("capture byte lock failed")
    with zipfile.ZipFile(ap) as z:
        if sum(i.file_size for i in z.infolist())>max_bytes:raise ValueError("capture exceeds RAM allowance")
    with np.load(ap,allow_pickle=False) as a:
        bank,fd=factor_bank(*(a[k] for k in ("weight","V","U","bias")),max_bytes=max_bytes)
        x,h=a["inputs"],a["outputs"]
    if fd!=m["factor_digest"]:raise ValueError("factor bank digest mismatch")
    rows=m["rows"]
    if x.ndim!=3 or h.ndim!=3 or len(rows)!=len(x) or x.shape[1]!=len(visits) or len({r["case_id"] for r in rows})!=len(rows):
        raise ValueError("capture roster mismatch")
    roots={};hashes={}
    for r in rows:
        if r["split"] not in ("train","calibration","evaluation") or not r["root_id"]:raise ValueError("invalid split/root")
        root=r["root_id"];s=r["split"]
        if root in roots and roots[root]!=s:raise ValueError("root crosses splits")
        roots[root]=s
        for key in ("prompt_sha256","token_ids_sha256"):
            k=(key,require_hash(r[key]))
            if k in hashes and hashes[k]!=s:raise ValueError("observable crosses splits")
            hashes[k]=s
    return m,x,h,bank,check_geometry(x,h,bank)

def identity(meta):
    return {k:meta[k] for k in IDENTITY}

def fit(capture,targets,out,*,components,visit,n_features=64,k=4,steps=100,seed=0,dose=.1):
    m,x,h,bank,geometry=load_capture(capture)
    rows=m["rows"]; train=np.array([r["split"]=="train" for r in rows])
    if {r["split"] for r in rows}!={"train","calibration"}:raise ValueError("fit requires train and calibration only")
    if not components or len(set(components))!=len(components) or len(components)>32:raise ValueError("select 1..32 components before fit")
    for c in components:component_write(x[0,0],bank,c)
    if visit not in m["visits"] or not np.isfinite(dose) or dose<=0:raise ValueError("invalid registered visit/dose")
    if n_features<1 or n_features>512 or steps<1 or steps>1000 or h.nbytes*4+n_features*h.shape[-1]*8*10>256*1024**2:
        raise ValueError("shared SAE fit exceeds pilot working-array allowance")
    y,names=load_targets(targets,rows)
    if "p_A_xor_C" not in names:raise ValueError("missing primary semantic target")
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    # Same dictionary and feature IDs across calls of one physical module.
    sae,log=fit_sae(h[train].reshape(-1,h.shape[-1]),n_features=n_features,k=k,steps=steps,seed=seed)
    sae.save(out/"shared_sae.npz")
    z=sae.encode(h);probes=[]
    for t in range(h.shape[1]):
        p=fit_probe(z[train,t],y[train],1.)
        np.savez_compressed(out/f"probe_{t}.npz",**p);probes.append(p)
    t=m["visits"].index(visit)
    f,selection=select_sae_features(sae,h[:,t],y[:,names.index("p_A_xor_C")],rows,1)
    frozen={"schema":"bpd-sae/frozen/v1","identity":identity(m),
        "fit_capture_sha256":file_sha256(capture),"fit_targets_sha256":file_sha256(targets),
        "source_sha256":file_sha256(__file__),"components":components,"source_visit":visit,"selected_feature":f[0],
        "feature_selection":selection,"dose":dose,"seed":seed,"target_names":names,"fit":log,"geometry":geometry,
        "exposed_roots":sorted({r["root_id"] for r in rows}),
        "exposed_prompts":sorted({r["prompt_sha256"] for r in rows}),
        "exposed_tokens":sorted({r["token_ids_sha256"] for r in rows}),
        "calibration_sae":sae.metrics(h[~train].reshape(-1,h.shape[-1])),
        "artifacts":{p.name:file_sha256(p) for p in out.glob("*.npz")},
        "scientific_status":"PENDING_NATIVE_DEVELOPMENT_EFFECTS"}
    frozen["adapter_code_sha256"]={name:file_sha256(Path(__file__).with_name(name)) for name in ("sae.py","trace.py","analyze.py","atlas_native.py")}
    write_json(out/"frozen.json",frozen);return frozen

def load_frozen(directory):
    directory=Path(directory);f=json.loads((directory/"frozen.json").read_text())
    if f.get("schema")!="bpd-sae/frozen/v1" or f["source_sha256"]!=file_sha256(__file__):raise ValueError("frozen source identity changed")
    for name,digest in f["adapter_code_sha256"].items():
        if Path(name).name!=name or file_sha256(Path(__file__).with_name(name))!=digest:raise ValueError("frozen dependency changed")
    for name,digest in f["artifacts"].items():
        if Path(name).name!=name or file_sha256(directory/name)!=digest:raise ValueError("frozen artifact changed")
    return f,TopKSAE.load(directory/"shared_sae.npz")

def check_evaluation(m,f):
    if identity(m)!=f["identity"]:raise ValueError("site/model/factor identity differs")
    rows=m["rows"]
    if {r["split"] for r in rows}!={"evaluation"}:raise ValueError("evaluation-only capture required")
    for a,b in (("root_id","exposed_roots"),("prompt_sha256","exposed_prompts"),("token_ids_sha256","exposed_tokens")):
        if set(r[a] for r in rows)&set(f[b]):raise ValueError("exposed "+a)

def root_mean(values,rows):
    roots=sorted({r["root_id"] for r in rows})
    return np.mean([values[[i for i,r in enumerate(rows) if r["root_id"]==root]].mean(axis=0) for root in roots],axis=0)

def evaluate(capture,targets,frozen,out):
    m,x,h,bank,geometry=load_capture(capture);f,sae=load_frozen(frozen)
    check_evaluation(m,f);rows=m["rows"];y,names=load_targets(targets,rows)
    if names!=f["target_names"]:raise ValueError("semantic coordinates changed")
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    z=sae.encode(h);signed=[];absolute=[];writes=[];semantic=[];rmse=[]
    for t in range(h.shape[1]):
        with np.load(Path(frozen)/f"probe_{t}.npz",allow_pickle=False) as p:probe={a:p[a] for a in p.files}
        pred=predict(z[:,t],probe)
        rmse.append(np.sqrt(root_mean((pred-y)**2,rows)))
        ss=[];aa=[];ww=[];pp=[]
        for c in f["components"]:
            w=component_write(x[:,t],bank,c)
            # Finite re-encode, including TopK active-set changes.
            edited=sae.encode(h[:,t].astype(float)-w)
            dz=edited-z[:,t]
            ss.append(root_mean(dz,rows));aa.append(root_mean(abs(dz),rows))
            ww.append(root_mean(np.linalg.norm(w,axis=-1),rows))
            pp.append(root_mean(predict(edited,probe)-pred,rows))
        signed.append(ss);absolute.append(aa);writes.append(ww);semantic.append(pp)
    np.savez_compressed(out/"atlas.npz",signed_feature_delta=signed,absolute_feature_delta=absolute,
        write_l2=writes,decoded_semantic_delta=semantic,semantic_rmse=rmse)
    report={"schema":"bpd-sae/atlas/v1","evidence_class":"finite_local_reencoding",
        "capture_evidence_class":m["evidence_class"],"identity":identity(m),"geometry":geometry,
        "n_roots":len({r["root_id"] for r in rows}),"n_cases":len(rows),"components":f["components"],
        "visits":m["visits"],"feature_count":len(sae.decoder),"target_names":names,
        "frozen_sha256":file_sha256(Path(frozen)/"frozen.json"),"capture_sha256":file_sha256(capture),
        "targets_sha256":file_sha256(targets),"atlas_sha256":file_sha256(out/"atlas.npz"),
        "semantic_rmse":np.asarray(rmse).tolist(),"native_causal_edges":0,"scientific_winner":None}
    write_json(out/"atlas.json",report);return report

def plot(directory,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    directory=Path(directory);r=json.loads((directory/"atlas.json").read_text())
    if r["atlas_sha256"]!=file_sha256(directory/"atlas.npz"):raise ValueError("atlas byte lock failed")
    with np.load(directory/"atlas.npz",allow_pickle=False) as a:
        data=a["absolute_feature_delta"].reshape(-1,r["feature_count"])
    fig,ax=plt.subplots(figsize=(max(8,r["feature_count"]*.12),max(4,len(data)*.23)))
    im=ax.imshow(data,aspect="auto",interpolation="nearest",vmin=0)
    ax.set_yticks(range(len(data)),[f"call {t} / c{c}" for t in r["visits"] for c in r["components"]])
    ax.set_xlabel("Shared SAE feature ID");ax.set_title("BPD component removal: finite local re-encoding\n"+r["capture_evidence_class"])
    fig.colorbar(im,ax=ax,label="root-weighted mean |change in feature code|")
    fig.tight_layout();fig.savefig(out,dpi=150);plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="cmd",required=True)
    for cmd in ("fit","evaluate"):
        q=sub.add_parser(cmd)
        for k in ("capture","targets","out"):q.add_argument("--"+k,required=True)
        if cmd=="fit":
            q.add_argument("--components",required=True);q.add_argument("--visit",type=int,required=True)
            q.add_argument("--features",type=int,default=64);q.add_argument("--k",type=int,default=4)
            q.add_argument("--steps",type=int,default=100);q.add_argument("--dose",type=float,required=True)
        else:q.add_argument("--frozen",required=True)
    q=sub.add_parser("plot");q.add_argument("directory");q.add_argument("output")
    a=p.parse_args()
    if a.cmd=="fit":fit(a.capture,a.targets,a.out,components=list(map(int,a.components.split(","))),visit=a.visit,n_features=a.features,k=a.k,steps=a.steps,dose=a.dose)
    elif a.cmd=="evaluate":evaluate(a.capture,a.targets,a.frozen,a.out)
    else:plot(a.directory,a.output)
if __name__=="__main__":main()
