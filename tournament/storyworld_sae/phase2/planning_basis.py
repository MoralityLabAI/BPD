"""Frozen rank-two semantic spans with equal-supervision random-source control."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from gym.sae import fit_sae,TopKSAE
from gym.analyze import fit_probe,predict
from .transport import ident,weights,root_average,sha,dump,source_lock
from .response_controls import audited_bank,split_guard
from .semantic_basis import unique_clean
from .readout import basis,random_basis

ARMS=("joint_component","joint_random_source","native_component","component_energy",
      "random_source_energy","raw_probe","sae_probe","random_residual_0","random_residual_1")
PRIMARY=("joint_component","joint_random_source")
RANK=2

def load_labels(path,rows):
    y=json.loads(Path(path).read_text())
    if set(y)!={r["case_id"] for r in rows}:raise ValueError("label roster mismatch")
    a=np.asarray([y[r["case_id"]] for r in rows],dtype=float)
    if a.shape!=(len(rows),11) or not np.isfinite(a).all() or np.any(a<0) or not np.allclose(a[:,:8].sum(1),1) or not np.allclose(a[:,8:].sum(1),1):
        raise ValueError("exact belief/action probability targets required")
    return a
def rms(x,w):
    return max(float(np.sqrt(np.average(np.sum(x*x,axis=1),weights=w))),1e-12)
def semantic_span(R,N,S,w,rank=RANK):
    """Use finite native action delta and decoded belief/action delta.

    Gate by positive cosine agreement on the action coordinates; use block
    RMS normalization to give posterior and action blocks comparable scale.
    A zero/rank-deficient moment fails closed, never pads a selected basis.
    """
    R,N,S,w=map(lambda x:np.asarray(x,dtype=float),(R,N,S,w))
    if R.ndim!=2 or N.shape!=(len(R),3) or S.shape!=(len(R),11) or w.shape!=(len(R),) or np.any(w<=0) or not all(np.isfinite(x).all() for x in (R,N,S,w)):raise ValueError("invalid semantic moment")
    U=R/np.maximum(np.linalg.norm(R,axis=1,keepdims=True),1e-12)
    A=S[:,8:];B=S[:,:8]
    denom=np.linalg.norm(N,axis=1)*np.linalg.norm(A,axis=1)
    cos=np.divide(np.sum(N*A,axis=1),denom,out=np.zeros(len(R)),where=denom>1e-20)
    gate=np.maximum(cos,0.)
    semantic=np.concatenate([N/rms(N,w),A/rms(A,w),B/rms(B,w)],axis=1)
    moment=U.T@(w[:,None]*gate[:,None]*semantic)
    native=U.T@(w[:,None]*N)
    return basis(moment,rank),basis(native,rank),{
        "positive_action_agreement":float(np.average(cos>0,weights=w)),
        "mean_positive_cosine":float(np.average(gate,weights=w)),
        "native_action_rms":rms(N,w),"decoded_action_rms":rms(A,w),"decoded_belief_rms":rms(B,w)}
def probe_matrix(probe):
    return (probe["beta"]/probe["scale"][:,None])*probe["target_scale"][None,:]
def balanced_columns(x):
    # Equal total Frobenius weight for belief and action blocks.
    return np.concatenate([x[:,:8]/max(np.linalg.norm(x[:,:8]),1e-12),x[:,8:]/max(np.linalg.norm(x[:,8:]),1e-12)],axis=1)
def clean_scores(h,y,rows,sae,raw,sparse):
    def one(p):
        return {"belief_rmse":float(np.sqrt(root_average(np.mean((p[:,:8]-y[:,:8])**2,axis=1),rows))),
                "action_accuracy":float(root_average((y[np.arange(len(y)),8+p[:,8:].argmax(1)]>0).astype(float),rows))}
    return {"raw":one(predict(h,raw)),"sae":one(predict(sae.encode(h),sparse)),
            "sae_reconstruction":sae.metrics(h)}
def fit_planning(train_bank,cal_bank,train_labels,cal_labels,out,*,target_call,seed=194):
    tm,a,ta=audited_bank(train_bank);cm,b,ca=audited_bank(cal_bank);split_guard(tm,cm)
    if target_call not in tm["target_calls"] or a["head_delta"].shape[1]!=3 or b["head_delta"].shape[1]!=3:raise ValueError("three-action head and matching residual site required")
    t=tm["target_calls"].index(target_call)
    yt=load_labels(train_labels,tm["rows"]);yc=load_labels(cal_labels,cm["rows"])
    H,Y,R=unique_clean(tm["rows"],a["clean"][:,t].astype(float),yt)
    HC,YC,RC=unique_clean(cm["rows"],b["clean"][:,t].astype(float),yc)
    if len(H)<8 or len(HC)<4:raise ValueError("insufficient clean semantic cases")
    sae,log=fit_sae(H,n_features=48,k=6,steps=300,seed=seed)
    raw=fit_probe(H,Y,1.);sp=fit_probe(sae.encode(H),Y,1.)
    axes={};diagnostics={}
    for arm,name in (("component","component"),("random","random_source")):
        i=np.array([r["arm"]==arm for r in tm["rows"]]);rr=[r for r,k in zip(tm["rows"],i) if k]
        h=a["clean"][i,t].astype(float);response=a["response"][i,t].astype(float)
        decoded=predict(sae.encode(h+response),sp)-predict(sae.encode(h),sp)
        joint,native,stats=semantic_span(response,a["head_delta"][i],decoded,weights(rr))
        axes["joint_"+name]=joint
        axes[name+"_energy"]=basis((np.sqrt(weights(rr))[:,None]*response).T,RANK)
        if arm=="component":axes["native_component"]=native
        diagnostics[arm]=stats
    axes["raw_probe"]=basis(balanced_columns(probe_matrix(raw)),RANK)
    axes["sae_probe"]=basis(balanced_columns(sae.physical_decoder.T@probe_matrix(sp)),RANK)
    axes["random_residual_0"]=random_basis(H.shape[1],RANK,seed+1)
    axes["random_residual_1"]=random_basis(H.shape[1],RANK,seed+2)
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    sae.save(out/"sae.npz");np.savez_compressed(out/"raw_probe.npz",**raw);np.savez_compressed(out/"sae_probe.npz",**sp)
    np.savez_compressed(out/"bases.npz",**axes)
    f={"schema":"bpd-sae/planning-frozen/v1","identity":ident(tm),"rank":RANK,"arms":list(ARMS),"primary":list(PRIMARY),
       "target_call":target_call,"seed":seed,"source_lock":source_lock(),"selector_sha256":sha(__file__),
       "train_manifest_sha256":sha(train_bank),"calibration_manifest_sha256":sha(cal_bank),
       "train_labels_sha256":sha(train_labels),"calibration_labels_sha256":sha(cal_labels),
       "train_audit":ta,"calibration_audit":ca,"fit_log":log,"selection":diagnostics,
       "train_probes":clean_scores(H,Y,R,sae,raw,sp),"calibration_probes":clean_scores(HC,YC,RC,sae,raw,sp),
       "exposure":{k:sorted({r[k] for m in (tm,cm) for r in m["rows"]}) for k in ("root_id","prompt_sha256","token_ids_sha256")},
       "artifacts":{p.name:sha(p) for p in out.glob("*.npz")},"scientific_winner":None}
    dump(out/"frozen.json",f);return f
def load_frozen(path):
    p=Path(path);f=json.loads((p/"frozen.json").read_text())
    if f.get("schema")!="bpd-sae/planning-frozen/v1" or f["selector_sha256"]!=sha(__file__) or f["source_lock"]!=source_lock() or f["arms"]!=list(ARMS):raise ValueError("source/roster mismatch")
    for name,digest in f["artifacts"].items():
        if Path(name).name!=name or sha(p/name)!=digest:raise ValueError("frozen artifact mismatch")
    with np.load(p/"bases.npz",allow_pickle=False) as z:axes={k:z[k] for k in z.files}
    if set(axes)!=set(ARMS) or any(q.ndim!=2 or q.shape[1]!=RANK or not np.isfinite(q).all() or not np.allclose(q.T@q,np.eye(RANK),atol=1e-6) for q in axes.values()):raise ValueError("invalid frozen rank")
    return f,axes
def guard(f,row,identity,*,extra=None):
    if f["identity"]!=identity:raise ValueError("checkpoint/site mismatch")
    for k,v in f["exposure"].items():
        if row[k] in v or (extra is not None and row[k] in extra[k]):raise ValueError("exposed "+k)
def plan(recipient,donor,axes,radius,minimum_retained=.5):
    h,g=np.asarray(recipient,dtype=float),np.asarray(donor,dtype=float)
    if h.ndim!=1 or h.shape!=g.shape or not np.isfinite(h).all() or not np.isfinite(g).all() or not 0<radius<=.5 or set(axes)!=set(ARMS):raise ValueError("invalid registered residual panel")
    norm=float(np.linalg.norm(h));requested=radius*norm
    diff=g-h;raw={"full_donor_reference":diff}
    for name,q in axes.items():
        if q.shape!=(len(h),RANK) or not np.allclose(q.T@q,np.eye(RANK),atol=1e-6):raise ValueError("site/rank mismatch")
        raw[name]=q@(q.T@diff)
    support={k:float(np.linalg.norm(v)) for k,v in raw.items()}
    common=min(requested,min(support.values()))
    r={"radius":radius,"state_l2":norm,"requested_l2":requested,"common_l2":common,"support_l2":support,
       "retained_fraction":common/max(requested,1e-30),"eligible":bool(common>1e-12 and common>=minimum_retained*requested)}
    if not r["eligible"]:return {},r
    edits={k:v*common/support[k] for k,v in raw.items()};edits["sham"]=np.zeros_like(h)
    return edits,r
