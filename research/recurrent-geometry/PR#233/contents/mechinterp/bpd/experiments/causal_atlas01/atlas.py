"""Physical-dose recurrent interference atlas over frozen BPD component directions."""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
import numpy as np


def physical_gram(v,u):
    """V [in,C], U [C,out]. Avoid constructing C dense matrices."""
    v,u=np.asarray(v,dtype=np.float64),np.asarray(u,dtype=np.float64)
    if v.ndim!=2 or u.ndim!=2 or v.shape[1]!=u.shape[0]:
        raise ValueError("factor dimensions")
    if not np.isfinite(v).all() or not np.isfinite(u).all():
        raise ValueError("nonfinite factors")
    norms=np.linalg.norm(v,axis=0)*np.linalg.norm(u,axis=1)
    if np.any(norms<=1e-15):
        raise ValueError("zero physical component")
    vv=v/np.linalg.norm(v,axis=0)
    uu=u/np.linalg.norm(u,axis=1)[:,None]
    gram=(vv.T@vv)*(uu@uu.T)
    return norms,(gram+gram.T)/2


def analyze(visit,tied,half_visit,half_tied,gram,*,rank_tol=1e-8,signal_floor=1e-8,
            relative_tol=.05):
    """All Jacobians refer to the SAME fixed vector readout and sample order.

    visit [T,D,C], tied [D,C]. Derivatives per unit Frobenius component.
    The tied derivative is independently measured, not defined as the sum.
    """
    visit,tied,half_visit,half_tied,gram=map(
        lambda x:np.asarray(x,dtype=np.float64),(visit,tied,half_visit,half_tied,gram))
    if visit.ndim!=3:
        raise ValueError("visit must be [T,D,C]")
    t,d,c=visit.shape
    if min(t,d,c)<1 or tied.shape!=(d,c) or half_visit.shape!=visit.shape or half_tied.shape!=tied.shape or gram.shape!=(c,c):
        raise ValueError("shape mismatch")
    if not all(np.isfinite(x).all() for x in (visit,tied,half_visit,half_tied,gram)):
        raise ValueError("nonfinite derivative")
    if not np.allclose(gram,gram.T,atol=1e-10,rtol=0) or not np.allclose(np.diag(gram),1,atol=1e-10):
        raise ValueError("invalid normalized physical Gram")
    ev,basis=np.linalg.eigh((gram+gram.T)/2)
    if ev[0]<-rank_tol*ev[-1]:
        raise ValueError("indefinite physical Gram")
    keep=ev>rank_tol*ev[-1]
    if not keep.any():
        raise ValueError("empty physical span")
    white=basis[:,keep]/np.sqrt(ev[keep])
    a=half_visit
    sum_a=a.sum(axis=0)
    h_local=np.einsum("tdc,tde->ce",a,a)/d
    h_full=sum_a.T@sum_a/d
    h_tied=half_tied.T@half_tied/d
    h_cross=h_full-h_local
    def error(x,y,scale=None):
        diff=float(np.linalg.norm(x-y))
        denom=max(float(np.linalg.norm(x)),float(np.linalg.norm(y)),signal_floor) if scale is None else max(scale,signal_floor)
        return {"absolute":diff,"relative":diff/denom}
    parity=error(sum_a,half_tied,float(np.linalg.norm(a)))
    convergence=error(visit,half_visit)
    tied_convergence=error(tied,half_tied,float(np.linalg.norm(a)))
    discarded=basis[:,~keep]
    null_signal=float(np.linalg.norm(a@discarded)) if discarded.size else 0.
    null_relative=null_signal/max(float(np.linalg.norm(a)),signal_floor)
    valid=bool(max(parity["relative"],convergence["relative"],tied_convergence["relative"],null_relative)<=relative_tol)
    modes={}
    for name,m in (("full",h_full),("local",h_local),("cross",h_cross),("independent_tied",h_tied)):
        vals,vec=np.linalg.eigh(white.T@m@white)
        coeff=white@vec
        modes[name]={"eigenvalues":vals.tolist(),"coefficients_by_column":coeff.tolist()}
    per=[]
    for k in range(c):
        effects=a[:,:,k]
        pair=effects@effects.T/d
        local=float(np.trace(pair))
        total=float(pair.sum())
        per.append({"component_column":k,"visit_readout_rms":np.sqrt(np.maximum(0,np.diag(pair))).tolist(),
            "visit_pair_gram":pair.tolist(),"local_energy":local,"tied_predicted_energy":max(0.,total),
            "tied_measured_energy":float(h_tied[k,k]),
            "full_over_local":max(0.,total)/local if local>signal_floor**2 else None,
            "signed_cross_energy":float(h_cross[k,k])})
    return {"schema":"bpd-causal-atlas/v1","status":"numerical_diagnostic_pass" if valid else "numerically_unresolved",
        "readout_dimension":d,"visits":t,"components":c,"physical_rank":int(keep.sum()),
        "physical_gram":gram.tolist(),"physical_gram_eigenvalues":ev.tolist(),
        "rank_tolerance":rank_tol,"signal_floor":signal_floor,"relative_tolerance":relative_tol,
        "tied_sum_parity":parity,"dose_convergence":convergence,"tied_dose_convergence":tied_convergence,
        "discarded_coordinate_signal_relative":null_relative,"local_matrix":h_local.tolist(),
        "full_matrix":h_full.tolist(),"cross_matrix":h_cross.tolist(),"independent_tied_matrix":h_tied.tolist(),
        "components_detail":per,"physical_spectral_modes":modes,
        "scope":"Local first-order parameter sensitivity in supplied component span and fixed readout; no semantic identification or task-generalization claim."}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_receipt(path,receipt):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(receipt,sort_keys=True,indent=2,allow_nan=False)+"\n")
