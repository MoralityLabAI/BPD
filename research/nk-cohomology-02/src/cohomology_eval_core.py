"""Core cochain, discrete Hodge, bootstrap uncertainty, EvalMath preflight & MAM-02 engine for NK-COHOMOLOGY-02."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy import stats


# ---------------------------------------------------------------------------
# Graph & Prism Topology
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OrientedSquare:
    name: str
    kind: str  # "quad", "wall", or "clock_wall"
    v0: int
    v1: int
    v2: int
    v3: int
    e1: int
    e2: int
    e3: int
    e4: int


@dataclass
class CentipedeGraph:
    name: str
    n_vertices: int
    vertex_names: list[str]
    edges: list[tuple[int, int]]
    edge_names: list[str]
    edge_kinds: list[str]
    squares: list[OrientedSquare]
    n_slices: int = 0

    def betti1_and_components(
        self,
        active_vertices: Sequence[int] | None = None,
        active_edges: Sequence[int] | None = None,
    ) -> dict[str, int]:
        vset = set(range(self.n_vertices) if active_vertices is None else active_vertices)
        eset = [
            ei for ei in (range(len(self.edges)) if active_edges is None else active_edges)
            if self.edges[ei][0] in vset and self.edges[ei][1] in vset
        ]
        adj: dict[int, list[int]] = {v: [] for v in vset}
        for ei in eset:
            u, w = self.edges[ei]
            adj[u].append(w)
            adj[w].append(u)
        seen: set[int] = set()
        comps = 0
        for v in vset:
            if v not in seen:
                comps += 1
                stack = [v]
                seen.add(v)
                while stack:
                    cur = stack.pop()
                    for nb in adj[cur]:
                        if nb not in seen:
                            seen.add(nb)
                            stack.append(nb)
        nv, ne = len(vset), len(eset)
        return {"n_vertices": nv, "n_edges": ne, "b0": comps, "beta1": (ne - nv + comps) if nv > 0 else 0}


def build_quad_prism(n_visits: int) -> CentipedeGraph:
    """Build Centipede Quad Prism P_{n_visits} x C_4 (plays: 0=orig_sat, 1=orig_unsat, 2=rew_unsat, 3=rew_sat)."""
    assert n_visits >= 2
    n_slices = n_visits - 1
    plays = ["orig_sat", "orig_unsat", "rew_unsat", "rew_sat"]
    q_pairs = [(0, 1, "flip"), (1, 2, "rew"), (3, 2, "flip"), (0, 3, "rew")]
    vnames = [f"v{r}_{plays[i]}" for r in range(n_visits) for i in range(4)]
    edges: list[tuple[int, int]] = []
    enames: list[str] = []
    ekinds: list[str] = []
    q_idx: dict[tuple[int, int], int] = {}
    v_idx: dict[tuple[int, int], int] = {}

    for r in range(n_visits):
        for k, (i0, i1, kind) in enumerate(q_pairs):
            q_idx[(r, k)] = len(edges)
            edges.append((4 * r + i0, 4 * r + i1))
            enames.append(f"q_v{r}_e{k}_{kind}")
            ekinds.append(kind)
    for r in range(n_slices):
        for i in range(4):
            v_idx[(r, i)] = len(edges)
            edges.append((4 * r + i, 4 * (r + 1) + i))
            enames.append(f"vis_r{r}_p{i}")
            ekinds.append("visit")

    squares: list[OrientedSquare] = []
    for r in range(n_visits):
        squares.append(OrientedSquare(
            name=f"Q_{r}", kind="quad",
            v0=4 * r + 0, v1=4 * r + 1, v2=4 * r + 2, v3=4 * r + 3,
            e1=q_idx[(r, 0)], e2=q_idx[(r, 1)], e3=q_idx[(r, 2)], e4=q_idx[(r, 3)],
        ))
    for r in range(n_slices):
        for k, (i0, i1, kind) in enumerate(q_pairs):
            squares.append(OrientedSquare(
                name=f"W_{r}_{k}_{kind}", kind="wall",
                v0=4 * r + i0, v1=4 * r + i1, v2=4 * (r + 1) + i1, v3=4 * (r + 1) + i0,
                e1=q_idx[(r, k)], e2=v_idx[(r, i1)], e3=q_idx[(r + 1, k)], e4=v_idx[(r, i0)],
            ))
    return CentipedeGraph(f"P_{n_visits}_x_C_4", 4 * n_visits, vnames, edges, enames, ekinds, squares, n_slices)


def build_two_clock_ladder(n_visits: int = 4) -> CentipedeGraph:
    """Build Two-Clock Centipede Ladder P_{n_visits} x P_2 for Basil-1B (clocks: 0=prefill, 1=diff_t31)."""
    clocks = ["prefill", "diff_t31"]
    vnames = [f"v{r}_{clocks[c]}" for r in range(n_visits) for c in range(2)]
    edges: list[tuple[int, int]] = []
    enames: list[str] = []
    ekinds: list[str] = []
    c_idx: dict[int, int] = {}
    v_idx: dict[tuple[int, int], int] = {}
    for r in range(n_visits):
        c_idx[r] = len(edges)
        edges.append((2 * r + 0, 2 * r + 1))
        enames.append(f"clk_v{r}")
        ekinds.append("clock")
    for r in range(n_visits - 1):
        for c in range(2):
            v_idx[(r, c)] = len(edges)
            edges.append((2 * r + c, 2 * (r + 1) + c))
            enames.append(f"vis_r{r}_c{c}")
            ekinds.append("visit")
    squares: list[OrientedSquare] = []
    for r in range(n_visits - 1):
        squares.append(OrientedSquare(
            name=f"CW_{r}", kind="clock_wall",
            v0=2 * r + 0, v1=2 * r + 1, v2=2 * (r + 1) + 1, v3=2 * (r + 1) + 0,
            e1=c_idx[r], e2=v_idx[(r, 1)], e3=c_idx[r + 1], e4=v_idx[(r, 0)],
        ))
    return CentipedeGraph(f"P_{n_visits}_x_P_2", 2 * n_visits, vnames, edges, enames, ekinds, squares, n_visits - 1)


def build_single_chain(n_visits: int) -> CentipedeGraph:
    return CentipedeGraph(
        name=f"P_{n_visits}",
        n_vertices=n_visits,
        vertex_names=[f"v{r}" for r in range(n_visits)],
        edges=[(r, r + 1) for r in range(n_visits - 1)],
        edge_names=[f"vis_{r}_to_{r+1}" for r in range(n_visits - 1)],
        edge_kinds=["visit"] * (n_visits - 1),
        squares=[],
        n_slices=n_visits - 1,
    )


# ---------------------------------------------------------------------------
# Cochain Matrices, Weighted Hodge Decomposition & Partial Support
# ---------------------------------------------------------------------------

def assemble_delta0(g: CentipedeGraph, T_scalars: Sequence[float]) -> np.ndarray:
    D0 = np.zeros((len(g.edges), g.n_vertices), dtype=np.float64)
    for ei, (u, w) in enumerate(g.edges):
        D0[ei, w] += 1.0
        D0[ei, u] -= float(T_scalars[ei])
    return D0


def assemble_delta1(
    g: CentipedeGraph,
    T_scalars: Sequence[float],
    squares: Sequence[OrientedSquare] | None = None,
) -> np.ndarray:
    sqs = g.squares if squares is None else list(squares)
    D1 = np.zeros((len(sqs), len(g.edges)), dtype=np.float64)
    for fi, sq in enumerate(sqs):
        D1[fi, sq.e2] += 1.0
        D1[fi, sq.e1] += float(T_scalars[sq.e2])
        D1[fi, sq.e3] -= 1.0
        D1[fi, sq.e4] -= float(T_scalars[sq.e3])
    return D1


def weighted_hodge_1skel(
    D0: np.ndarray,
    omega: np.ndarray,
    W1: np.ndarray | None = None,
) -> dict[str, Any]:
    """SPD-weighted 1-skeleton Hodge split: omega = D0 b* + omega_harm (W1-orthogonal)."""
    m, n = D0.shape
    if W1 is None:
        W1 = np.eye(m, dtype=np.float64)
    L1 = np.linalg.cholesky(W1)
    D0_hat = L1.T @ D0
    om_hat = L1.T @ omega
    b_star, *_ = np.linalg.lstsq(D0_hat, om_hat, rcond=1e-12)
    exact_part = D0 @ b_star
    harm_part = omega - exact_part
    w2 = float(omega @ (W1 @ omega))
    e2 = float(exact_part @ (W1 @ exact_part))
    h2 = float(harm_part @ (W1 @ harm_part))
    return {
        "b_star": b_star,
        "exact_part": exact_part,
        "harm_part": harm_part,
        "omega_norm": float(np.sqrt(max(0.0, w2))),
        "exact_norm": float(np.sqrt(max(0.0, e2))),
        "harm_norm": float(np.sqrt(max(0.0, h2))),
        "eta_obs": (h2 / w2) if w2 > 1e-24 else 0.0,
        "pyth_err": abs(w2 - (e2 + h2)),
    }


def solve_anchored_1d(
    D0: np.ndarray,
    omega: np.ndarray,
    anchor_vertices: Sequence[int],
    y_anc: np.ndarray,
    W1: np.ndarray | None = None,
    lam_anc: float = 1.0,
) -> dict[str, Any]:
    m, n = D0.shape
    if W1 is None:
        W1 = np.eye(m, dtype=np.float64)
    L1 = np.linalg.cholesky(W1)
    R_anc = np.zeros((len(anchor_vertices), n), dtype=np.float64)
    for k, vi in enumerate(anchor_vertices):
        R_anc[k, vi] = 1.0
    A_hat = np.vstack([L1.T @ D0, np.sqrt(lam_anc) * R_anc])
    rhs_hat = np.concatenate([L1.T @ omega, np.sqrt(lam_anc) * y_anc])
    svals = np.linalg.svd(A_hat, compute_uv=False)
    sig_min = float(svals[-1]) if len(svals) > 0 else 0.0
    s_star, *_ = np.linalg.lstsq(A_hat, rhs_hat, rcond=1e-12)
    e_res = D0 @ s_star - omega
    a_res = R_anc @ s_star - y_anc
    e_norm = float(np.sqrt(max(0.0, float(e_res @ (W1 @ e_res)))))
    a_norm = float(np.sqrt(max(0.0, float(lam_anc * (a_res @ a_res)))))
    return {
        "s_star": s_star,
        "sigma_min_anc": sig_min,
        "edge_res_norm": e_norm,
        "anc_res_norm": a_norm,
        "tot_res_norm": float(np.sqrt(e_norm ** 2 + a_norm ** 2)),
    }


def restrict_to_supported_subcomplex(
    g: CentipedeGraph,
    T_scalars: Sequence[float],
    omega: np.ndarray,
    supported_mask: Sequence[bool],
    W1_full: np.ndarray | None = None,
) -> dict[str, Any]:
    active_v = [v for v, ok in enumerate(supported_mask) if ok]
    v_map = {v: i for i, v in enumerate(active_v)}
    active_e = [ei for ei, (u, w) in enumerate(g.edges) if supported_mask[u] and supported_mask[w]]
    topo = g.betti1_and_components(active_v, active_e)
    if len(active_e) == 0:
        return {"status": "ABSTAIN_NO_SUPPORTED_EDGES", "beta1": 0, "n_edges": 0, "harm_norm": None, "eta_obs": None}
    sub_g = CentipedeGraph(
        name=g.name + "_supp",
        n_vertices=len(active_v),
        vertex_names=[g.vertex_names[v] for v in active_v],
        edges=[(v_map[g.edges[ei][0]], v_map[g.edges[ei][1]]) for ei in active_e],
        edge_names=[g.edge_names[ei] for ei in active_e],
        edge_kinds=[g.edge_kinds[ei] for ei in active_e],
        squares=[],
    )
    sub_T = [T_scalars[ei] for ei in active_e]
    sub_om = omega[active_e]
    sub_W1 = None if W1_full is None else W1_full[np.ix_(active_e, active_e)]
    D0_sub = assemble_delta0(sub_g, sub_T)
    h = weighted_hodge_1skel(D0_sub, sub_om, W1=sub_W1)
    all_inv = all(abs(t) > 1e-9 for t in sub_T)
    if topo["beta1"] == 0 and all_inv:
        status = "UNDECIDABLE_ACYCLIC"
    elif h["harm_norm"] <= 1e-10:
        status = "COHOMOLOGICALLY_GLUABLE_ON_XSUPP"
    else:
        status = "OBSTRUCTED_ON_XSUPP"
    return {
        "status": status,
        "beta1": topo["beta1"],
        "n_edges": len(active_e),
        "harm_norm": h["harm_norm"],
        "omega_norm": h["omega_norm"],
        "eta_obs": h["eta_obs"],
    }


# ---------------------------------------------------------------------------
# Calibrated Local Charts, Partial Observers & Ridge Transitions (Fit ONLY on cal/train!)
# ---------------------------------------------------------------------------

def fit_pca_chart(X_fit: np.ndarray, k_max: int = 16, reg_cov: float = 1e-2) -> dict[str, Any]:
    """Fit PCA subspace + regularized Mahalanobis precision strictly on fit/cal rows."""
    X = X_fit.astype(np.float64)
    mu = X.mean(axis=0)
    Xc = X - mu
    _, svals, Vt = np.linalg.svd(Xc, full_matrices=False)
    k = int(min(k_max, Vt.shape[0], max(1, X.shape[0] - 2)))
    basis = Vt[:k]  # (k, d)
    Z = Xc @ basis.T  # (n, k)
    cov = np.cov(Z.T) if Z.shape[0] > 1 else np.eye(k)
    if cov.ndim == 0:
        cov = np.array([[float(cov)]])
    tr_scale = float(np.trace(cov)) / max(1, k)
    cov_reg = cov + max(reg_cov * tr_scale, 1e-5) * np.eye(k)
    prec = np.linalg.inv(cov_reg)
    # Leave-one-out / in-cal Mahalanobis distances for OOD threshold
    d2 = np.einsum("ij,jk,ik->i", Z, prec, Z)
    tau_95 = float(np.quantile(d2, 0.95))
    return {"mu": mu, "basis": basis, "prec": prec, "k": k, "tau_95": tau_95}


def project_chart(X: np.ndarray, chart: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    Z = (X.astype(np.float64) - chart["mu"]) @ chart["basis"].T
    d2 = np.einsum("ij,jk,ik->i", Z, chart["prec"], Z)
    return Z, d2


def fit_ridge_map(Z_src: np.ndarray, Z_tgt: np.ndarray, alpha: float = 1.0) -> dict[str, np.ndarray]:
    """Fit affine ridge transition Z_tgt ~= Z_src @ W + b strictly on fit/cal."""
    n, k_in = Z_src.shape
    X_aug = np.hstack([Z_src, np.ones((n, 1), dtype=np.float64)])
    reg = alpha * np.eye(k_in + 1, dtype=np.float64)
    reg[-1, -1] = 1e-6  # unpenalized intercept
    theta = np.linalg.solve(X_aug.T @ X_aug + reg, X_aug.T @ Z_tgt)
    return {"W": theta[:-1], "b": theta[-1]}


def apply_ridge_map(Z_src: np.ndarray, rmap: dict[str, np.ndarray]) -> np.ndarray:
    return Z_src @ rmap["W"] + rmap["b"]


def fit_ridge_scalar(Z: np.ndarray, y: np.ndarray, alpha: float = 1.0) -> dict[str, Any]:
    """Fit ridge linear observer pi(z) = w^T z + b strictly on fit/cal."""
    n, k = Z.shape
    X_aug = np.hstack([Z, np.ones((n, 1), dtype=np.float64)])
    reg = alpha * np.eye(k + 1, dtype=np.float64)
    reg[-1, -1] = 1e-6
    theta = np.linalg.solve(X_aug.T @ X_aug + reg, X_aug.T @ y.astype(np.float64))
    return {"w": theta[:-1], "b": float(theta[-1])}


def apply_ridge_scalar(Z: np.ndarray, obs: dict[str, Any]) -> np.ndarray:
    return Z @ obs["w"] + obs["b"]


def fit_logistic_platt(X_fit: np.ndarray, y_fit: np.ndarray, l2: float = 1.0) -> dict[str, np.ndarray]:
    """Deterministic L2-regularized Newton logistic regression (zero sklearn dependency)."""
    X = np.atleast_2d(X_fit.astype(np.float64))
    if X.shape[0] != len(y_fit):
        X = X.T
    mu = X.mean(axis=0)
    sd = X.std(axis=0) + 1e-8
    Xs = (X - mu) / sd
    n, p = Xs.shape
    Xa = np.hstack([Xs, np.ones((n, 1), dtype=np.float64)])
    w = np.zeros(p + 1, dtype=np.float64)
    reg = l2 * np.eye(p + 1, dtype=np.float64)
    reg[-1, -1] = 1e-4
    y = y_fit.astype(np.float64)
    for _ in range(30):
        z = np.clip(Xa @ w, -25.0, 25.0)
        pr = 1.0 / (1.0 + np.exp(-z))
        grad = Xa.T @ (pr - y) + reg @ w
        W_diag = np.maximum(pr * (1.0 - pr), 1e-6)
        H = (Xa.T * W_diag) @ Xa + reg
        step = np.linalg.solve(H, grad)
        w -= step
        if float(np.linalg.norm(step)) < 1e-8:
            break
    return {"w": w, "mu": mu, "sd": sd}


def predict_logistic_platt(X_eval: np.ndarray, model: dict[str, np.ndarray]) -> np.ndarray:
    X = np.atleast_2d(X_eval.astype(np.float64))
    if X.shape[1] != len(model["mu"]):
        X = X.T
    Xs = (X - model["mu"]) / model["sd"]
    Xa = np.hstack([Xs, np.ones((Xs.shape[0], 1), dtype=np.float64)])
    z = np.clip(Xa @ model["w"], -25.0, 25.0)
    return 1.0 / (1.0 + np.exp(-z))


# ---------------------------------------------------------------------------
# Statistical Metrics, Paired Bootstrap, EvalMath & MAM-02 Frontier
# ---------------------------------------------------------------------------

def compute_auroc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0).astype(float) + 0.5 * (diff == 0).astype(float)))


def bootstrap_auroc_ci(
    y_true: np.ndarray,
    scores: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = 2000,
) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    pt = compute_auroc(y, s)
    if pt is None:
        return {"auroc": None, "ci95": None, "n": int(len(y)), "n_pos": int(y.sum())}
    vals = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        a = compute_auroc(y[idx], s[idx])
        if a is not None:
            vals.append(a)
    lo, hi = (float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))) if vals else (None, None)
    return {"auroc": pt, "ci95": [lo, hi], "n": int(n), "n_pos": int(y.sum())}


def paired_auroc_diff_ci(
    y_true: np.ndarray,
    s_a: np.ndarray,
    s_b: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = 2000,
) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=int)
    a = compute_auroc(y, s_a)
    b = compute_auroc(y, s_b)
    if a is None or b is None:
        return {"auroc_a": a, "auroc_b": b, "delta": None, "ci95": None}
    diffs = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        aa = compute_auroc(y[idx], s_a[idx])
        bb = compute_auroc(y[idx], s_b[idx])
        if aa is not None and bb is not None:
            diffs.append(aa - bb)
    lo, hi = (float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))) if diffs else (None, None)
    return {"auroc_a": a, "auroc_b": b, "delta": float(a - b), "ci95": [lo, hi]}


def paired_diff_stats(
    a_vals: np.ndarray,
    b_vals: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = 2000,
) -> dict[str, Any]:
    diff = np.asarray(a_vals, dtype=float) - np.asarray(b_vals, dtype=float)
    n = len(diff)
    mean_d = float(np.mean(diff))
    std_d = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    boots = [float(np.mean(diff[rng.integers(0, n, size=n)])) for _ in range(n_boot)]
    ci = [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]
    wins = int(np.sum(diff > 1e-12))
    losses = int(np.sum(diff < -1e-12))
    ties = int(n - wins - losses)
    n_nz = wins + losses
    sign_p = float(stats.binomtest(wins, n_nz, 0.5, alternative="two-sided").pvalue) if n_nz > 0 else 1.0
    return {
        "n_roots": n,
        "treatment_mean": float(np.mean(a_vals)),
        "control_mean": float(np.mean(b_vals)),
        "mean_diff": mean_d,
        "std_diff": std_d,
        "bootstrap_95_ci": ci,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "two_sided_sign_p": sign_p,
    }


def compute_ece_10bin(y_true: np.ndarray, probs: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    n = len(y)
    for i in range(10):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == 9 else p < hi)
        if np.any(m):
            ece += (float(np.sum(m)) / n) * abs(float(np.mean(p[m])) - float(np.mean(y[m])))
    return float(ece)


EXPECTED_EVALMATH_PREFLIGHT_BLOB_SHA1 = "bc45006d675378ab963aae42dd3270939e25e150"


def git_blob_sha1_lf(path: Path) -> str:
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    hdr = f"blob {len(raw)}\0".encode("ascii")
    return hashlib.sha1(hdr + raw).hexdigest()


def to_rational_str(x: float, denom: int = 10000) -> str:
    clamped = max(-1.0, min(1.0, float(x)))
    num = int(round(clamped * denom))
    f = Fraction(num, denom)
    return f"{f.numerator}/{f.denominator}" if f.denominator != 1 else str(f.numerator)


def run_evalmath_preflight(
    preflight_script: Path,
    experiment_id: str,
    unit_ids: Sequence[str],
    pilot_diffs: np.ndarray,
    sham_matrix_draws_by_root: np.ndarray,
    out_input_path: Path,
    out_report_path: Path,
    independent_unit: str = "procedural_task_root",
    target_effect: str = "0.05",
    min_effect: str = "0.02",
    n_future: int = 72,
) -> dict[str, Any]:
    """Run exact unmodified frozen EvalMath preflight.py --strict --report (bc45006d...)."""
    blob_sha1 = git_blob_sha1_lf(preflight_script)
    assert blob_sha1 == EXPECTED_EVALMATH_PREFLIGHT_BLOB_SHA1, f"Unexpected preflight.py SHA-1: {blob_sha1}"
    n_roots = len(unit_ids)
    assert len(pilot_diffs) == n_roots
    sh_mat = np.asarray(sham_matrix_draws_by_root, dtype=np.float64)
    assert sh_mat.ndim == 2 and sh_mat.shape[1] == n_roots
    pilot_rows = []
    for i in range(n_roots):
        pilot_rows.append({
            "unit_id": str(unit_ids[i]),
            "paired_effect": to_rational_str(float(pilot_diffs[i])),
            "sham_effects": [to_rational_str(float(sh_mat[d, i])) for d in range(sh_mat.shape[0])],
        })
    payload = {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "independent_unit": independent_unit,
        "alpha": "0.05",
        "scientific_min_effect": str(min_effect),
        "target_effect": str(target_effect),
        "measurement_resolution": "1/1000",
        "sham_quantile": "0.95",
        "sham_confidence": "0.95",
        "planned_comparisons": 4,
        "confirm_units_planned": int(n_future),
        "pilot_from_development_only": True,
        "heldout_sealed": True,
        "units_independent": True,
        "pilot": pilot_rows,
    }
    out_input_path.parent.mkdir(parents=True, exist_ok=True)
    out_input_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    proc = subprocess.run(
        [
            sys.executable,
            str(preflight_script),
            "--pilot", str(out_input_path),
            "--out", str(out_report_path),
            "--strict",
            "--report",
        ],
        capture_output=True, text=True, check=False,
    )
    if proc.returncode not in (0, 2) or not out_report_path.is_file():
        raise RuntimeError(f"EvalMath preflight.py failed (rc={proc.returncode}): {proc.stderr}\n{proc.stdout}")
    rep = json.loads(out_report_path.read_text(encoding="utf-8"))
    rep["_strict_exit_code"] = int(proc.returncode)
    rep["_evalmath_preflight_blob_sha1"] = blob_sha1
    out_report_path.write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return {
        "evalmath_preflight_blob_sha1": blob_sha1,
        "strict_exit_code": int(proc.returncode),
        "statistical_gate": rep.get("statistical_gate"),
        "verdict": rep.get("verdict"),
        "compute_allocation_verdict": rep.get("compute_allocation_verdict"),
        "mean_pilot_effect": rep.get("mean_pilot_effect"),
        "mechanistic_variation_floor": rep.get("mechanistic_variation_floor"),
        "observed_worst_sham": rep.get("observed_worst_sham"),
        "upper_sham_quantile": rep.get("upper_sham_quantile"),
        "reasons": rep.get("reasons"),
        "confirmation_authorized": bool(proc.returncode == 0 and rep.get("statistical_gate") == "READY_FOR_REVIEW"),
    }


def compute_mam02_frontier(
    arm_root_metrics: dict[str, np.ndarray],
    rng: np.random.Generator,
    n_boot: int = 2000,
    alpha_family: float = 0.05,
) -> dict[str, Any]:
    """Compute MAM-02 3D simultaneous Pareto frontier over (one_minus_brier, one_minus_fcr, neg_cpu_ms)."""
    arms = sorted(arm_root_metrics.keys())
    n_arms = len(arms)
    n_roots = arm_root_metrics[arms[0]].shape[0]
    q_coord = alpha_family / max(1, 2 * 3)
    means = {
        a: {
            "one_minus_brier": float(np.mean(arm_root_metrics[a][:, 0])),
            "one_minus_false_consistency": float(np.mean(arm_root_metrics[a][:, 1])),
            "neg_cpu_ms": float(np.mean(arm_root_metrics[a][:, 2])),
        }
        for a in arms
    }
    boot_idx = rng.integers(0, n_roots, size=(n_boot, n_roots))
    dominated: set[str] = set()
    pairwise: dict[str, str] = {}
    for a in arms:
        for b in arms:
            if a == b:
                continue
            diff = arm_root_metrics[a] - arm_root_metrics[b]  # (n_roots, 3)
            bmeans = diff[boot_idx].mean(axis=1)  # (n_boot, 3)
            lo = np.quantile(bmeans, q_coord, axis=0)
            hi = np.quantile(bmeans, 1.0 - q_coord, axis=0)
            if bool(np.all(lo >= -1e-12) and np.any(lo > 1e-12)):
                pairwise[f"{a}__vs__{b}"] = "DOMINATES"
                dominated.add(b)
            elif bool(np.any(hi < -1e-12)):
                pairwise[f"{a}__vs__{b}"] = "CANNOT_DOMINATE"
            else:
                pairwise[f"{a}__vs__{b}"] = "UNRESOLVED"
    cert_frontier = [a for a in arms if a not in dominated]
    return {
        "schema": "EvalMath-MAM-02-Frontier/v1",
        "n_roots": int(n_roots),
        "n_boot": int(n_boot),
        "alpha_family": alpha_family,
        "candidate_means": means,
        "certified_global_frontier": cert_frontier,
        "dominated_arms": sorted(dominated),
        "pairwise_dominance": pairwise,
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
