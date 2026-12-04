"""Exact-arithmetic fixed-gain suboptimality bound; numeric diagnostic only."""
import numpy as np


def residual_bound(g, h, d, rho, lam=0.):
    """Upper bound for f(d)-min f on g^T x=g^T d, ||x||<=rho.

    General nonnegative multiplier, including inactive radius. The
    complementary-slackness penalty handles interior points. Assumes SPD h.
    Ordinary floating-point evaluation is not an interval-certified bound.
    """
    g,h,d = map(lambda x: np.asarray(x,dtype=np.float64),(g,h,d))
    assert g.ndim==d.ndim==1 and g.shape==d.shape
    assert h.shape==(len(g),len(g))
    assert np.isfinite(h).all() and np.isfinite(g).all() and np.isfinite(d).all()
    assert np.allclose(h,h.T,atol=1e-12,rtol=0)
    assert g@g>0 and rho>0 and lam>=0
    assert np.linalg.norm(d)<=rho+1e-12
    h=(h+h.T)/2
    assert np.linalg.eigvalsh(h)[0]>0
    b=h+lam*np.eye(len(g))
    m=float(np.linalg.eigvalsh(b)[0])
    v=b@d
    r=v-g*(g@v)/(g@g)
    slack=max(0.,rho*rho-float(d@d))
    gap=float(r@r)/m+lam*slack
    cost=float(d@h@d)
    return {"upper_gap":gap,"relative_upper_gap":min(gap,cost)/cost if cost>0 else 0.,
            "cost":cost,"residual_norm":float(np.linalg.norm(r)),
            "curvature_floor":m,"radius_slack":slack,"lambda":lam}


def multiplier_candidate(g,h,d):
    """Least-squares tangential KKT multiplier, projected to [0,infinity)."""
    p=lambda x:x-g*(g@x)/(g@g)
    a,b=p(h@d),p(d)
    return max(0.,-float(a@b)/float(b@b)) if b@b>1e-24 else 0.


def best_bound(g,h,d,rho):
    # Both candidates are valid in exact arithmetic; choosing tighter
    # upper bound does not alter the proposed update or its gain.
    return min((residual_bound(g,h,d,rho,lam) for lam in
                (0.,multiplier_candidate(g,h,d))),key=lambda x:x["upper_gap"])
