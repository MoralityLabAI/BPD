"""Small projected covariance models for controlled AdamW continuations."""

import numpy as np


def linearize(hessian, step, lr, betas, eps, decay, gradient, second, momentum, variance,
              *, frozen_denominator=None):
    """Return A, B for x'=A x+B u in (weight, first moment[, second moment]).

    For changing moments, u=(g-Eg, g²-Eg²). Here squares, moments and AdamW
    preconditioning act in the optimized coordinates. For a physical projected
    optimizer the caller must assess closure or project the fixed preconditioner.
    """
    h = np.asarray(hessian, dtype=np.float64)
    n = len(h)
    eye = np.eye(n)
    z = np.zeros_like(eye)
    b1, b2 = betas
    if step < 1 or not 0 <= b1 < 1 or not 0 <= b2 < 1 or eps <= 0 or lr <= 0:
        raise ValueError("invalid AdamW settings")
    c1, c2 = 1 - b1**step, 1 - b2**step
    mt = b1 * momentum + (1 - b1) * gradient
    vt = b2 * variance + (1 - b2) * second
    m_w, m_m, m_g = (1 - b1) * h, b1 * eye, (1 - b1) * eye
    dw = (1 - lr * decay) * eye
    if frozen_denominator is not None:
        d = np.asarray(frozen_denominator, dtype=np.float64)
        if d.shape == (n,):
            d = np.diag(1 / d)
        # A matrix represents the already-projected inverse denominator.
        dm = -lr * d / c1
        return np.block([[dw + dm @ m_w, dm @ m_m], [m_w, m_m]]), np.vstack((dm @ m_g, m_g))
    if np.any(vt <= 0):
        raise ValueError("changing-moment linearization needs positive nominal second moment")
    sqrt = np.sqrt(vt / c2)
    denom = sqrt + eps
    dm = np.diag(-lr / (c1 * denom))
    dv = np.diag(lr * mt / (2 * c1 * c2 * sqrt * denom**2))
    v_w, v_v, v_g2 = (1 - b2) * (2 * gradient[:, None] * h), b2 * eye, (1 - b2) * eye
    a = np.block([
        [dw + dm @ m_w + dv @ v_w, dm @ m_m, dv @ v_v],
        [m_w, m_m, z],
        [v_w, z, v_v],
    ])
    b = np.block([[dm @ m_g, dv @ v_g2], [m_g, z], [z, v_g2]])
    return a, b


def propagate(cov, a, b, innovation_cov):
    result = a @ cov @ a.T + b @ innovation_cov @ b.T
    return (result + result.T) / 2


def stationary(a, driving_cov):
    """Solve the discrete Lyapunov sum by doubling, only for stable A."""
    rho = float(np.max(np.abs(np.linalg.eigvals(a))))
    if rho >= 1:
        raise ValueError(f"stationary covariance undefined at spectral radius {rho:.8g}")
    q, transition = driving_cov.copy(), a.copy()
    for _ in range(60):
        delta = transition @ q @ transition.T
        q += delta
        transition = transition @ transition
        if np.linalg.norm(delta) <= 1e-13 * max(np.linalg.norm(q), np.finfo(float).tiny):
            return (q + q.T) / 2
    raise RuntimeError("stationary covariance did not converge")


def predict(gradients, hessian, steps, lr, *, betas=(0.9, 0.95), eps=1e-8, decay=1.0):
    """Finite-time comparison from fresh zero moments, using the mean path."""
    g = np.asarray(gradients, dtype=np.float64)
    if g.ndim != 2 or g.shape[0] < 2 or g.shape[1] == 0 or steps < 1:
        raise ValueError("need at least two gradient rows, one coordinate and one step")
    n = g.shape[1]
    augmented = np.column_stack((g, g**2))
    frozen = np.atleast_2d(np.cov(g, rowvar=False, ddof=1))
    joint_cov = np.cov(augmented, rowvar=False, ddof=1)
    v_cov = np.zeros((3 * n, 3 * n))
    m_cov = np.zeros((2 * n, 2 * n))
    m, v = np.zeros(n), np.zeros(n)
    w = np.zeros(n)
    b1, b2 = betas
    base_mean = g.mean(0)
    fixed = np.sqrt(np.mean(g**2, axis=0)) + eps
    rows = []
    for step in range(1, steps + 1):
        shift = hessian @ w
        gs = g + shift
        mean, second = gs.mean(0), np.mean(gs**2, axis=0)
        # Cov(g + a, (g + a)^2) includes the g/g² cross block.
        transform = np.eye(2 * n)
        transform[n:, :n] = np.diag(2 * shift)
        q = transform @ joint_cov @ transform.T
        a, b = linearize(hessian, step, lr, betas, eps, decay, mean, second, m, v)
        v_cov = propagate(v_cov, a, b, q)
        m_a, m_b = linearize(hessian, step, lr, betas, eps, decay, base_mean, second, m, v,
                             frozen_denominator=fixed)
        m_cov = propagate(m_cov, m_a, m_b, frozen)
        m = b1 * m + (1 - b1) * mean
        v = b2 * v + (1 - b2) * second
        w = (1 - lr * decay) * w - lr * (m / (1 - b1**step)) / (np.sqrt(v / (1 - b2**step)) + eps)
        rows.append({
            "step": step, "mean_m": m.tolist(), "mean_v": v.tolist(),
            "frozen_bias_corrected_rho": float(max(abs(np.linalg.eigvals(m_a)))),
            "changing_local_rho": float(max(abs(np.linalg.eigvals(a)))),
            "frozen_covariance": m_cov[:n, :n].tolist(),
            "changing_covariance": v_cov[:n, :n].tolist(),
        })
    # Stationarity applies to a time-invariant transition with limiting bias
    # correction, never to the fresh, changing-moment trajectory.
    limit_a, limit_b = linearize(hessian, 10000, lr, betas, eps, decay, base_mean,
                                np.mean(g**2, axis=0), m, v, frozen_denominator=fixed)
    rho = float(max(abs(np.linalg.eigvals(limit_a))))
    stationary_cov = stationary(limit_a, limit_b @ frozen @ limit_b.T)[:n, :n] if rho < 1 else None
    return {
        "lr": lr, "beta1": b1, "beta2": b2, "eps": eps, "weight_decay": decay,
        "initial_m": [0.] * n, "initial_v": [0.] * n, "step_index_start": 0,
        "limiting_frozen_rho": rho,
        "stationary_frozen_covariance": None if stationary_cov is None else stationary_cov.tolist(),
        "rows": rows, "clock": lr * steps,
    }
