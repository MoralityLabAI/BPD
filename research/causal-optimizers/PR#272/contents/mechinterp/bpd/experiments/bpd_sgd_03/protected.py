"""Fit-only, fixed-dose physical directions with first-order margin protection."""
import numpy as np


def directions(g, margins, dose, rtol=1e-7):
    """Return descent and nullspace-projected descent, with a diagnostic receipt.

    g: mean loss gradient (flat physical weight); margins: one row per clean-fit
    margin gradient. A direction in their nullspace preserves these selected
    margins to first order only. No nonlinear safety guarantee.
    """
    g = np.asarray(g, dtype=np.float64)
    M = np.asarray(margins, dtype=np.float64)
    if g.ndim != 1 or M.ndim != 2 or M.shape[1] != len(g):
        raise ValueError("invalid shapes")
    if not np.isfinite(g).all() or not np.isfinite(M).all():
        raise ValueError("nonfinite inputs")
    if not np.isfinite(dose) or dose <= 0 or not 0 < rtol < 1:
        raise ValueError("invalid dose or tolerance")
    gn = np.linalg.norm(g)
    norms = np.linalg.norm(M, axis=1)
    valid = norms > 0
    N = M[valid] / norms[valid, None]
    if len(N):
        _, s, V = np.linalg.svd(N, full_matrices=False)
        rank = int((s > rtol*s[0]).sum())
        Q = V[:rank]
        residual = g - Q.T @ (Q @ g)
    else:
        s = np.empty(0)
        rank = 0
        residual = g.copy()
    rn = np.linalg.norm(residual)
    base = -dose*g/gn if gn > 0 else None
    protected = -dose*residual/rn if gn > 0 and rn > rtol*gn and valid.all() and len(M) else None
    def diagnostics(d):
        return None if d is None else {
            "physical_norm": float(np.linalg.norm(d)),
            "loss_derivative": float(g@d),
            "margin_derivatives": (M@d).tolist(),
            "normalized_margin_derivatives": (N@d/dose).tolist(),
        }
    return base, protected, {
        "margin_rank": rank, "margin_norms": norms.tolist(),
        "singular_values": s.tolist(), "relative_gradient_retained": float(rn/gn) if gn else None,
        "base": diagnostics(base), "protected": diagnostics(protected),
    }


def selftest():
    g = np.array([1., 2., 3., 4.])
    M = np.array([[1., 0., 0., 0.], [2., 0., 0., 0.], [0., 3., 0., 0.]])
    a, b, info = directions(g, M, .005)
    assert info["margin_rank"] == 2
    assert np.isclose(np.linalg.norm(a), .005)
    assert np.isclose(np.linalg.norm(b), .005)
    assert np.linalg.norm(M@b) < 1e-12
    assert np.isclose(g@b, -.005*5)
    assert info["relative_gradient_retained"] < 1
    assert directions(M[0], M, .005)[1] is None
    assert directions(g, np.zeros((1,4)), .005)[1] is None
    assert directions(np.zeros(4), M, .005)[0] is None
    print("SGD-03 synthetic protection controls passed")


if __name__ == "__main__":
    selftest()
