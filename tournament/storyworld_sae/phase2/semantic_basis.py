"""TRN-03: semantic response directions at an actual residual read site.

Rank-one scalar-relation pilot. Fit only on audited training transport banks.
The native readout margin and an SAE semantic probe weight finite responses.
Random-source responses receive the identical semantic supervision.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from gym.sae import fit_sae,TopKSAE
from gym.analyze import fit_probe,predict
from .transport import ident,weights,root_average,sha,dump,source_lock
from .response_controls import audited_bank,split_guard
from .readout import basis,random_basis

ARMS=("joint_component","joint_random_source","native_component",
      "component_energy","random_source_energy","raw_probe","sae_probe",
      "random_residual_0","random_residual_1")
PRIMARY=("joint_component","joint_random_source")

def unit(v):
    v=np.asarray(v,dtype=float)
    if v.ndim!=1 or not np.isfinite(v).all():raise ValueError("finite direction required")
    n=float(np.linalg.norm(v))
    if n<=1e-12:raise ValueError("unresolved direction")
    return v/n

def labels_for(path,rows):
    labels=json.loads(Path(path).read_text())
    if not isinstance(labels,dict) or set(labels)!={r["case_id"] for r in rows}:raise ValueError("label roster mismatch")
    if any(type(v) is not int or v not in (0,1) for v in labels.values()):raise ValueError("binary semantic targets required")
    return np.array([labels[r["case_id"]] for r in rows],float)[:,None]

def unique_clean(rows,h,y):
    seen={};indices=[]
    for i,r in enumerate(rows):
        key=r["case_id"]
        if key in seen:
            j=seen[key]
            if not np.array_equal(h[i],h[j]) or not np.array_equal(y[i],y[j]) or r["root_id"]!=rows[j]["root_id"]:raise ValueError("clean case identity changed")
        else:seen[key]=i;indices.append(i)
    return h[indices],y[indices],[rows[i] for i in indices]

def oriented_response(response,native,decoded,w):
    """Root-balanced signed cross-moments; zero-support fails closed.

    Unit-normalized physical responses avoid ranking by their raw magnitude.
    Joint weights keep only signed agreement between native head change and
    the frozen clean-trained SAE probe's finite change.
    """
    R=np.asarray(response,dtype=float);n=np.asarray(native,dtype=float);s=np.asarray(decoded,dtype=float);w=np.asarray(w,dtype=float)
    if R.ndim!=2 or n.shape!=(len(R),) or s.shape!=n.shape or w.shape!=n.shape or np.any(w<=0) or not all(np.isfinite(a).all() for a in (R,n,s,w)):raise ValueError("invalid semantic response arrays")
    norms=np.linalg.norm(R,axis=1)
    U=R/np.maximum(norms[:,None],1e-12)
    ns=max(float(np.sqrt(np.average(n*n,weights=w))),1e-12)
    ss=max(float(np.sqrt(np.average(s*s,weights=w))),1e-12)
    joint=np.where(n*s>0,np.sign(n)*np.sqrt(np.abs(n*s)/(ns*ss)),0.)
    return unit(np.sum(w[:,None]*U*joint[:,None],axis=0)),unit(np.sum(w[:,None]*U*n[:,None],axis=0)),{
        "native_rms":ns,"decoded_rms":ss,"sign_agreement":float(np.average(n*s>0,weights=w)),
        "nonzero_response_fraction":float(np.average(norms>1e-12,weights=w))}

def score_probe(h,y,rows,sae,raw,sparse):
    def score(p):
        e=(p-y).reshape(-1)
        return {"root_rmse":float(np.sqrt(root_average(e*e,rows))),
                "root_accuracy":float(root_average(((p[:,0]>=.5)==y[:,0]).astype(float),rows))}
    return {"raw":score(predict(h,raw)),"sae":score(predict(sae.encode(h),sparse)),"reconstruction":sae.metrics(h)}

def fit_semantic(train_bank,calibration_bank,train_labels,calibration_labels,out,*,target_call,negative_id,positive_id,seed=93,n_features=32,k=4,steps=250):
    tm,a,ta=audited_bank(train_bank);cm,b,ca=audited_bank(calibration_bank);split_guard(tm,cm)
    if target_call not in tm["target_calls"]:raise ValueError("target site not captured")
    if type(negative_id)is not int or type(positive_id)is not int or not 0<=negative_id<a["head_delta"].shape[-1] or not 0<=positive_id<a["head_delta"].shape[-1] or negative_id==positive_id or b["head_delta"].shape[-1]!=a["head_delta"].shape[-1]:raise ValueError("answer token coordinates invalid")
    t=tm["target_calls"].index(target_call)
    yt=labels_for(train_labels,tm["rows"]);yc=labels_for(calibration_labels,cm["rows"])
    H,Y,R=unique_clean(tm["rows"],a["clean"][:,t].astype(float),yt)
    HC,YC,RC=unique_clean(cm["rows"],b["clean"][:,t].astype(float),yc)
    if len(H)<4 or len(HC)<2 or len(set(Y[:,0]))<2:raise ValueError("insufficient semantic training support")
    if n_features>512 or steps>1000 or H.nbytes*4+n_features*H.shape[-1]*8*10>256*1024**2:raise ValueError("SAE fit budget exceeded")
    sae,fit_log=fit_sae(H,n_features=n_features,k=k,steps=steps,seed=seed)
    raw=fit_probe(H,Y,1.);sparse=fit_probe(sae.encode(H),Y,1.)
    axes={};stats={}
    for arm,prefix in (("component","component"),("random","random_source")):
        idx=np.array([r["arm"]==arm for r in tm["rows"]]);rows=[r for r,z in zip(tm["rows"],idx) if z]
        h=a["clean"][idx,t].astype(float);response=a["response"][idx,t].astype(float)
        # The actual probability-margin change is a native behavioral signal.
        # The SAE target is an observational decoding of relation probability.
        native=a["head_delta"][idx,positive_id]-a["head_delta"][idx,negative_id]
        decoded=(predict(sae.encode(h+response),sparse)-predict(sae.encode(h),sparse))[:,0]
        w=weights(rows)
        joint,v,st=oriented_response(response,native,decoded,w)
        axes["joint_"+prefix]=joint[:,None]
        axes[prefix+"_energy"]=basis((np.sqrt(w)[:,None]*response).T,1)
        if arm=="component":axes["native_component"]=v[:,None]
        stats[arm]=st
    # Clean supervised controls have no transport data access.
    axes["raw_probe"]=unit((raw["beta"]/raw["scale"][:,None])[:,0])[:,None]
    axes["sae_probe"]=unit(((sparse["beta"]/sparse["scale"][:,None])[:,0])@sae.physical_decoder)[:,None]
    axes["random_residual_0"]=random_basis(H.shape[1],1,seed+1)
    axes["random_residual_1"]=random_basis(H.shape[1],1,seed+2)
    if set(axes)!=set(ARMS):raise ValueError("semantic arm roster changed")
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    sae.save(out/"sae.npz")
    np.savez_compressed(out/"raw_probe.npz",**raw)
    np.savez_compressed(out/"sae_probe.npz",**sparse)
    np.savez_compressed(out/"bases.npz",**axes)
    f={"schema":"bpd-sae/semantic-frozen/v1","identity":ident(tm),"source_lock":source_lock(),
       "semantic_source_sha256":sha(__file__),"target_call":target_call,"rank":1,
       "answer_ids":[negative_id,positive_id],"seed":seed,"arms":list(ARMS),"primary":list(PRIMARY),
       "train_manifest_sha256":sha(train_bank),"calibration_manifest_sha256":sha(calibration_bank),
       "train_labels_sha256":sha(train_labels),"calibration_labels_sha256":sha(calibration_labels),
       "fit_roots":len({r["root_id"] for r in R}),"calibration_roots":len({r["root_id"] for r in RC}),
       "train_audit":ta,"calibration_audit":ca,"fit_log":fit_log,"selection":stats,
       "train_probes":score_probe(H,Y,R,sae,raw,sparse),"calibration_probes":score_probe(HC,YC,RC,sae,raw,sparse),
       "exposure":{field:sorted({r[field] for m in (tm,cm) for r in m["rows"]}) for field in ("root_id","prompt_sha256","token_ids_sha256")},
       "artifacts":{p.name:sha(p) for p in out.glob("*.npz")},"scientific_winner":None}
    dump(out/"frozen.json",f);return f

def load_frozen(directory):
    d=Path(directory);f=json.loads((d/"frozen.json").read_text())
    if f.get("schema")!="bpd-sae/semantic-frozen/v1" or f["source_lock"]!=source_lock() or f["semantic_source_sha256"]!=sha(__file__) or f["arms"]!=list(ARMS):raise ValueError("frozen semantic source/roster changed")
    for name,digest in f["artifacts"].items():
        if Path(name).name!=name or sha(d/name)!=digest:raise ValueError("frozen artifact changed")
    with np.load(d/"bases.npz",allow_pickle=False) as z:axes={k:z[k] for k in z.files}
    for k in ARMS:
        if axes[k].ndim!=2 or axes[k].shape[1]!=1 or not np.isfinite(axes[k]).all() or not np.allclose(axes[k].T@axes[k],1.,atol=1e-6):raise ValueError("invalid rank-one basis")
    return f,axes

def guard_case(f,row,identity):
    if f["identity"]!=identity or row["split"]!="evaluation":raise ValueError("fresh matching native identity required")
    for k,vs in f["exposure"].items():
        if row[k] in vs:raise ValueError("exposed "+k)

def project_panel(recipient,donor,axes,dose,minimum_retained_fraction=.25):
    h=np.asarray(recipient,dtype=float);g=np.asarray(donor,dtype=float)
    if h.ndim!=1 or h.shape!=g.shape or not np.isfinite(h).all() or not np.isfinite(g).all() or not np.isfinite(dose) or dose<=0 or not 0<minimum_retained_fraction<=1:raise ValueError("invalid donor panel")
    if set(axes)!=set(ARMS):raise ValueError("all frozen arms required")
    diff=g-h;raw={"full_donor_reference":diff}
    for name,q in axes.items():
        q=np.asarray(q,dtype=float)
        if q.shape!=(h.size,1) or not np.isfinite(q).all() or not np.allclose(q.T@q,1.,atol=1e-6):raise ValueError("site/rank mismatch")
        raw[name]=q@(q.T@diff)
    supports={k:float(np.linalg.norm(v)) for k,v in raw.items()}
    common=min(dose,min(supports.values()))
    report={"requested_l2":dose,"common_l2":common,"support_l2":supports,
            "eligible":bool(common>1e-12 and common>=minimum_retained_fraction*dose)}
    if not report["eligible"]:return {},report
    edits={name:v*(common/supports[name]) for name,v in raw.items()}
    edits["sham"]=np.zeros_like(h)
    return edits,report
