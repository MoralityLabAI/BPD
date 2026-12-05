"""Offline, single-visit readout experiment.

Inputs are one actual visit's hidden vector, fixed fitted directions at that
same read site, and the model's own local readout/coda functions. No question
text, IDs, answer options, other activations or external models in this API.
This is research code, not an approved NDIF submission implementation.
"""
from __future__ import annotations
import numpy as np
def basis(w,rank):
    w=np.asarray(w,dtype=np.float64)
    if w.ndim!=2 or not np.isfinite(w).all() or not 1<=rank<=min(w.shape):raise ValueError("invalid basis")
    u,s,_=np.linalg.svd(w,full_matrices=False)
    if s[rank-1]<=max(1e-12,s[0]*1e-9):raise ValueError("insufficient supported rank")
    return u[:,:rank]
def transport_basis(writes,responses,rank):
    """Fit a map from measured SAME-SITE residual responses, not query vectors.

    Responses are columns of actual delivered paired residual differences
    at the chosen read site from a prospectively selected upstream BPD edit.
    Keep all original effect/transport receipts outside this numeric helper.
    """
    x,y=np.asarray(writes,dtype=np.float64),np.asarray(responses,dtype=np.float64)
    if x.ndim!=2 or y.ndim!=2 or x.shape[1]!=y.shape[1] or not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError("paired transport arrays required")
    # The response span is the physical direction bank. Write magnitudes
    # are not evidence of task utility and do not rank candidate columns.
    return basis(y,rank)
def random_basis(width,rank,seed):
    if not 1<=rank<=width:raise ValueError("rank exceeds width")
    return np.linalg.qr(np.random.default_rng(seed).normal(size=(width,rank)))[0]
def standardized(logits):
    v=np.asarray(logits,dtype=np.float64)
    if v.ndim!=1 or v.size<2 or not np.isfinite(v).all():raise ValueError("finite full-vocabulary logits required")
    return (v-v.mean())/max(v.std(),1e-12)
def blend(coda_logits,logit_logits,alpha=.5):
    """Explicitly defined candidate normalization; recovered Astra code may differ."""
    if not np.isfinite(alpha) or not 0<=alpha<=1:raise ValueError("alpha out of range")
    a,b=standardized(coda_logits),standardized(logit_logits)
    if a.shape!=b.shape:raise ValueError("head shape mismatch")
    return (1-alpha)*a+alpha*b
def projected_candidate(h,Q,*,logit,coda,alpha=.5,beta=.05,dose=None):
    """Read one hidden vector. Scale its projection with a bounded physical dose."""
    h,Q=np.asarray(h,dtype=np.float64),np.asarray(Q,dtype=np.float64)
    if h.ndim!=1 or Q.ndim!=2 or Q.shape[0]!=h.size or not np.isfinite(h).all() or not np.isfinite(Q).all() or not np.allclose(Q.T@Q,np.eye(Q.shape[1]),atol=1e-6):raise ValueError("same-site orthonormal basis required")
    if not np.isfinite(beta) or beta<0 or dose is None or not np.isfinite(dose) or dose<=0:raise ValueError("registered beta and dose required")
    # Additive change is clipped down to the dose; never amplify weak support.
    d=beta*(Q@(Q.T@h));n=float(np.linalg.norm(d));d*=min(1.,dose/max(n,1e-30))
    ordinary=blend(coda(h),logit(h),alpha)
    candidate=blend(coda(h),logit(h+d),alpha)
    return candidate,{"requested_dose":dose,"delivered_numpy_l2":float(np.linalg.norm(d)),"plain_blend":ordinary,"edit":d}
