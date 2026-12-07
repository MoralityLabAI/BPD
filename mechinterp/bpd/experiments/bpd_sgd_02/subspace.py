"""Matrix-free subspace enrichment and matched-dose direction selection.

Inputs use column-oriented orthonormal bases in physical Frobenius coordinates.
Hessian actions are externally computed and averaged over fit roots only.
No model or dataset is loaded by this module.
"""
import numpy as np


def oriented_qr(columns):
    """Orthonormalize in float64 while preserving the input column signs."""
    q, r = np.linalg.qr(columns.astype(np.float64), mode="reduced")
    return q * np.where(np.diag(r) < 0, -1.0, 1.0)


def _check(P, A):
    P, A = np.asarray(P, dtype=np.float64), np.asarray(A, dtype=np.float64)
    if P.ndim != 2 or A.shape != P.shape or not np.isfinite(P).all() or not np.isfinite(A).all():
        raise ValueError("invalid basis/action shapes or nonfinite data")
    if not np.allclose(P.T @ P, np.eye(P.shape[1]), atol=1e-6, rtol=0):
        raise ValueError("basis must be orthonormal")
    return P, A


def leakage(P, A):
    """Relative Frobenius norm outside span(P); undefined for zero action."""
    P = np.asarray(P, dtype=np.float64)
    if P.ndim != 2:
        raise ValueError("basis must be a matrix")
    P, _ = _check(P, np.zeros_like(P))
    A = np.asarray(A, dtype=np.float64)
    if A.ndim != 2 or A.shape[0] != P.shape[0] or not np.isfinite(A).all():
        raise ValueError("invalid Hessian action")
    norm = np.linalg.norm(A)
    return None if norm == 0 else float(np.linalg.norm(A-P@(P.T@A))/norm)


def enrich(P, HP, add=4, rtol=1e-8):
    P, HP = _check(P, HP)
    if not isinstance(add, int) or add < 0 or not 0 < rtol < 1:
        raise ValueError("invalid expansion settings")
    R = HP-P@(P.T@HP)
    U, s, _ = np.linalg.svd(R, full_matrices=False)
    # Compare with the full action, not just tiny numerical residuals.
    k = min(add, int(np.sum(s > rtol*np.linalg.norm(HP))))
    if k == 0:
        return P.copy(), s
    W = U[:, :k] - P@(P.T@U[:, :k])
    W, _ = np.linalg.qr(W, mode="reduced")
    return np.column_stack([P,W]), s


def signed_descent(P, g, dose):
    """First-order loss-minimizing physical edit within span(P)."""
    P = np.asarray(P, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64)
    if P.ndim != 2 or g.shape != (P.shape[0],) or not np.isfinite(g).all():
        raise ValueError("invalid gradient")
    _check(P, np.zeros_like(P))
    if not np.isfinite(dose) or dose <= 0:
        raise ValueError("invalid dose")
    coeff = P.T@g
    norm = np.linalg.norm(coeff)
    if norm <= 1e-12*np.linalg.norm(g) or norm == 0:
        return None
    return -dose*(P@coeff)/norm


def fit_enrichment(P, actions, gradients):
    """Fit from exactly two construction roots, with no audit inputs."""
    actions, gradients = np.asarray(actions), np.asarray(gradients)
    if actions.shape != (2, *P.shape) or gradients.shape != (2, P.shape[0]):
        raise ValueError("expected two fit roots at the same physical site")
    if not np.isfinite(actions).all() or not np.isfinite(gradients).all():
        raise ValueError("nonfinite fit data")
    average_action = actions.mean(axis=0, dtype=np.float64)
    average_gradient = gradients.mean(axis=0, dtype=np.float64)
    E, singular_values = enrich(P, average_action)
    return E, singular_values, average_action, average_gradient


def delivered_edit(weight, delta, dose):
    """Measure the norm of the actual FP32 weight change after rounding."""
    if weight.dtype != np.float32 or weight.shape != delta.shape:
        raise ValueError("physical edit requires matching FP32 weight shape")
    if not np.isfinite(weight).all() or not np.isfinite(delta).all() or not np.isfinite(dose) or dose < 0:
        raise ValueError("invalid physical edit")
    edited = weight + delta.astype(np.float32)
    actual = float(np.linalg.norm(edited.astype(np.float64) - weight.astype(np.float64)))
    within_tolerance = actual == 0 if dose == 0 else abs(actual / dose - 1) <= 0.002
    return edited, actual, within_tolerance


def response_descent(P, g, J, dose, ridge=1e-3):
    """Optional sensitivity-regularized direction, normalized to physical dose.

    J maps edit coordinates to protected output changes on fit roots.
    This solves a regularized linear system then normalizes the result;
    it is a candidate heuristic, not the exact fixed-radius trust-region optimum.
    """
    P = np.asarray(P, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64)
    J = np.asarray(J, dtype=np.float64)
    _check(P,np.zeros_like(P))
    if g.shape != (P.shape[0],) or J.ndim != 2 or J.shape[1] != P.shape[1] or not np.isfinite(g).all() or not np.isfinite(J).all():
        raise ValueError("invalid gradient or response")
    if not np.isfinite(dose) or dose <= 0 or not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("invalid dose or ridge")
    c = P.T@g
    if np.linalg.norm(c) <= 1e-12*np.linalg.norm(g):
        return None
    M = J.T@J/max(1,J.shape[0])
    scale = max(float(np.trace(M))/len(c), 1e-12)
    v = -np.linalg.solve(M+ridge*scale*np.eye(len(c)),c)
    return dose*(P@v)/np.linalg.norm(v)


def selftest():
    rng = np.random.default_rng(20261207)
    P = np.eye(12)[:,:4]
    # Chain coupling: fit seed capture is perfect after one step, yet full
    # expanded-subspace closure can still fail because of the next block.
    H = np.eye(12)
    H[:4,4:8] = H[4:8,:4] = 2*np.eye(4)
    H[4:8,8:] = H[8:,4:8] = 3*np.eye(4)
    E,s = enrich(P,H@P)
    assert E.shape == (12,8)
    assert np.allclose(E.T@E,np.eye(8),atol=1e-10)
    assert np.linalg.norm(H@P-E@(E.T@H@P)) < 1e-10
    assert leakage(E,H@E) > .5
    assert enrich(P,P)[0].shape == P.shape
    assert leakage(P,np.zeros_like(P)) is None
    g = rng.normal(size=12)
    d = signed_descent(E,g,.005)
    assert abs(np.linalg.norm(d)-.005)<1e-12 and g@d<0
    assert np.isclose(g@d,-.005*np.linalg.norm(E.T@g))
    assert signed_descent(P,np.eye(12)[:,9],.005) is None
    J = rng.normal(size=(40,8))
    d = response_descent(E,g,J,.005)
    assert abs(np.linalg.norm(d)-.005)<1e-12 and g@d<0
    print("synthetic self-test passed; no native evidence")


if __name__ == "__main__":
    selftest()
