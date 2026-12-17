"""CM-01: development-only recurrent factor-space optimizer calibration."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

DOSE = 0.04
DAMPING = 0.05
ROOTS = 64
SHAMS = 8
DIM = 8
RANK = 3
DEPTH = 4
N = 64


def polar(g):
    u, s, vh = np.linalg.svd(g, full_matrices=False)
    keep = s > max(1e-15, s[0] * 1e-12)
    return u[:, keep] @ vh[keep]


def invsqrt(metric):
    d = metric.shape[0]
    h = metric / max(np.trace(metric) / d, 1e-15)
    vals, vec = np.linalg.eigh((h + h.T) / 2 + DAMPING * np.eye(d))
    return (vec * (1 / np.sqrt(vals))) @ vec.T


def orth(rng, n, k=None):
    q, _ = np.linalg.qr(rng.normal(size=(n, n if k is None else k)))
    return q


def forward(w, x, c, depth):
    h = np.zeros_like(x)
    for _ in range(depth):
        h = np.tanh(h @ w.T + x)
    return h @ c.T


def geometry(w, x, c, u, v, depth):
    """Exact transported Jacobian of final readout wrt a tied factor matrix."""
    h = np.zeros_like(x)
    traj = []
    for _ in range(depth):
        z = h @ v
        h = np.tanh(h @ w.T + x)
        traj.append((z, 1 - h * h))
    p, d = c.shape
    k = u.shape[1]
    jh = np.broadcast_to(c, (len(x), p, d)).copy()
    j = np.zeros((len(x), p, k, k))
    a = np.zeros((k, k))
    b = np.zeros((k, k))
    per_visit = []
    for z, slope in reversed(traj):
        pre = jh * slope[:, None, :]
        read = pre @ u
        jr = np.einsum("npi,nj->npij", read, z)
        j += jr
        per_visit.append(jr)
        a += np.einsum("npi,npj->ij", read, read)
        b += z.T @ z
        jh = pre @ w
    jflat = j.reshape(-1, k * k)
    full = jflat.T @ jflat / len(jflat)
    local = sum(r.reshape(-1, k*k).T @ r.reshape(-1, k*k)
                for r in per_visit) / len(jflat)
    return h @ c.T, j, a, b, full, local


def full_direction(g, metric):
    s = invsqrt(metric)
    whitened = (s @ g.ravel()).reshape(g.shape)
    return (s @ polar(whitened).ravel()).reshape(g.shape)


def matched(d):
    norm = np.linalg.norm(d)
    if not np.isfinite(norm) or norm <= 1e-15:
        raise ValueError("degenerate direction")
    return DOSE * d / norm


def root(seed):
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(DIM, DIM))
    w *= 0.8 / np.linalg.norm(w, 2)
    u, v = orth(rng, DIM, RANK), orth(rng, DIM, RANK)
    c_old, c_new = rng.normal(size=(2, DIM)), rng.normal(size=(2, DIM))
    c_old /= np.linalg.norm(c_old, axis=1, keepdims=True)
    c_new /= np.linalg.norm(c_new, axis=1, keepdims=True)
    cov_basis = orth(rng, DIM)
    def sample(old):
        scale = np.array([1., .7, .35, .2, .15, .1, .08, .05])
        if not old:
            scale = scale[::-1]
        return (rng.normal(size=(N, DIM)) * scale) @ cov_basis.T
    old_cal, old_eval = sample(True), sample(True)
    new_cal, new_eval = sample(False), sample(False)
    target = rng.normal(size=(RANK, RANK))
    target *= .20 / np.linalg.norm(target)
    teacher = w + u @ target @ v.T
    new_target = forward(teacher, new_cal, c_new, DEPTH)
    old_target = forward(w, old_eval, c_old, DEPTH)
    new_gold = forward(teacher, new_eval, c_new, DEPTH)
    _, _, a, b, h, local = geometry(w, old_cal, c_old, u, v, DEPTH)
    pred, jac, _, _, _, _ = geometry(w, new_cal, c_new, u, v, DEPTH)
    g = np.einsum("np,npij->ij", pred - new_target, jac) / pred.size
    baseline = float(np.mean((forward(w, new_eval, c_new, DEPTH) - new_gold)**2))
    if baseline <= 1e-15:
        raise ValueError("degenerate new task")
    a_inv, b_inv = invsqrt(a), invsqrt(b)
    directions = {
        "gradient": g,
        "muon": polar(g),
        "activation_only": polar(g @ b_inv) @ b_inv,
        "separable_causal": a_inv @ polar(a_inv @ g @ b_inv) @ b_inv,
        "visit_local_metric": full_direction(g, local),
        "transport_causal": full_direction(g, h),
    }
    for i in range(SHAMS):
        q = orth(rng, RANK * RANK)
        directions[f"rotated_{i}"] = full_direction(g, q @ h @ q.T)
    scores = {}
    scale = DOSE**2 * float(np.mean(old_target**2)) + 1e-8
    for name, direction in directions.items():
        delta = -matched(direction)
        physical = u @ delta @ v.T
        new_w = w + physical
        drift = float(np.mean((forward(new_w, old_eval, c_old, DEPTH) - old_target)**2))
        loss = float(np.mean((forward(new_w, new_eval, c_new, DEPTH) - new_gold)**2))
        progress = 1 - loss / baseline
        retention = float(np.exp(-drift / scale))
        scores[name] = {
            "old_drift": drift, "new_loss": loss, "new_progress": progress,
            "retention": retention, "joint": retention * float(np.clip(progress, 0, 1)),
            "physical_frobenius": float(np.linalg.norm(physical)),
            "physical_spectral": float(np.linalg.norm(physical, 2)),
            "predicted_calibration_drift": float(delta.ravel() @ h @ delta.ravel()),
        }
        assert abs(scores[name]["physical_frobenius"] - DOSE) < 1e-10
    # Numerical derivative check in every independent root, including the tied
    # parameter's effect at all visits. No separate-loop gradients are discarded.
    eps = 1e-6
    t = rng.normal(size=(RANK, RANK))
    diff = (forward(w + eps*u@t@v.T, new_cal, c_new, DEPTH)
            - forward(w - eps*u@t@v.T, new_cal, c_new, DEPTH)) / (2*eps)
    analytic = np.einsum("npij,ij->np", jac, t)
    err = float(np.max(np.abs(diff - analytic)))
    assert err < 2e-8
    return {"unit_id": f"CM01-dev-{seed}", "seed": seed, "arms": scores,
            "jacobian_max_error": err, "new_initial_loss": baseline,
            "retention_scale": scale}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    # Development-only roots; no confirmation partition or generator exposed.
    rows = [root(86040100 + i) for i in range(ROOTS)]
    armnames = rows[0]["arms"]
    metrics = ["old_drift", "new_progress", "retention", "joint", "physical_frobenius"]
    means = {name: {m: float(np.mean([r["arms"][name][m] for r in rows]))
                    for m in metrics} for name in armnames}
    pilot = []
    for r in rows:
        a = r["arms"]
        shams = [a[f"rotated_{i}"]["joint"] for i in range(SHAMS)]
        # Primary: true transported metric minus designated first rotated
        # placebo. Independent sham pairs exclude that primary comparator.
        effect = a["transport_causal"]["joint"] - shams[0]
        sham = [shams[i] - shams[i+1] for i in (1, 3, 5)]
        pilot.append({"unit_id": r["unit_id"], "paired_effect": str(effect),
                      "sham_effects": [str(s) for s in sham]})
    spec = {"schema_version": 1, "experiment_id": "CM-01",
            "independent_unit": "independent synthetic recurrent model and data root",
            "alpha": "0.05", "scientific_min_effect": "0.05",
            "target_effect": "0.10", "measurement_resolution": "0.000001",
            "sham_quantile": "0.95", "sham_confidence": "0.95",
            "planned_comparisons": 1, "confirm_units_planned": 128,
            "pilot_from_development_only": True, "heldout_sealed": False,
            "units_independent": True, "pilot": pilot}
    args.out.mkdir(parents=True, exist_ok=True)
    def write(name, obj):
        (args.out / name).write_text(json.dumps(obj, sort_keys=True, indent=2)+"\n")
    write("pilot.json", spec)
    write("receipt.json", {"experiment": "CM-01", "evidence_class": "development synthetic pilot",
           "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           "numpy_version": np.__version__, "independent_roots": ROOTS,
           "evaluation_cases_per_root_per_arm": 2*N, "physical_dose": DOSE,
           "depth": DEPTH, "rank": RANK, "damping": DAMPING,
           "means": means, "rows": rows,
           "primary_mean": float(np.mean([float(r["paired_effect"]) for r in pilot])),
           "max_jacobian_error": max(r["jacobian_max_error"] for r in rows)})
    print(json.dumps({"means": means, "primary_mean": float(np.mean(
          [float(r["paired_effect"]) for r in pilot]))}, indent=2))


if __name__ == "__main__":
    main()
