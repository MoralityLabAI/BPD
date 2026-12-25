"""NK-GDL-01: Preregistered EvalMath, Calibrated Transition-Algebra, and MAM-02 Evaluation Suite.

Implements the exact protocol locked in PREREGISTRATION.json on authorized frozen Basil-1B
dev captures (cal_96 -> zero-refit dev_seen_72, dev_unseen_72).

Strictly CPU-only (zero GPU, zero new training, zero steering).
Never opens or reads any sealed confirmation splits (confirm_seen_72, confirm_unseen_72,
BLC-17 72-world reserve, GAUGE-05 conf_split_sealed.json).
All external paths are supplied via CLI flags; zero local user paths are hardcoded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
import time
import warnings
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from scipy import optimize, stats
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

DIFF_STEPS = (0, 4, 8, 16, 24, 31)
PRELUDE_IDX = 0
CORE_SLICE = slice(1, 5)
PHASES = ("prefill_last", "diff_t0", "diff_t16", "diff_t31")
DOMAINS = ("arithmetic", "logic", "storyworld")

ALL_NON_IDENTITY_S4: tuple[tuple[int, int, int, int], ...] = (
    (0, 1, 3, 2), (0, 2, 1, 3), (0, 2, 3, 1), (0, 3, 1, 2), (0, 3, 2, 1),
    (1, 0, 2, 3), (1, 0, 3, 2), (1, 2, 0, 3), (1, 2, 3, 0), (1, 3, 0, 2), (1, 3, 2, 0),
    (2, 0, 1, 3), (2, 0, 3, 1), (2, 1, 0, 3), (2, 1, 3, 0), (2, 3, 0, 1), (2, 3, 1, 0),
    (3, 0, 1, 2), (3, 0, 2, 1), (3, 1, 0, 2), (3, 1, 2, 0), (3, 2, 0, 1), (3, 2, 1, 0),
)


# ---------------------------------------------------------------------------
# Hashing, IO, and Lean 4 Verification
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_blob_sha1_lf(path: Path) -> str:
    """Compute LF-normalized Git blob SHA-1 matching upstream git ls-tree."""
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    header = f"blob {len(raw)}\x00".encode("ascii")
    return hashlib.sha1(header + raw).hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {k: np.asarray(data[k], dtype=np.float64) for k in data.files}


def verify_lean_file(lean_bin: Path, lean_file: Path, out_receipt: Path) -> dict[str, Any]:
    """Compile Lean 4 file with -DwarningAsError=true and audit all #print axioms outputs."""
    ver_proc = subprocess.run([str(lean_bin), "--version"], capture_output=True, text=True, check=False)
    lean_version = ver_proc.stdout.strip().splitlines()[0] if ver_proc.stdout.strip() else "unknown"

    proc = subprocess.run(
        [str(lean_bin), "-DwarningAsError=true", str(lean_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    stdout_lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    stderr_lines = [line.strip() for line in proc.stderr.splitlines() if line.strip()]

    axioms_by_theorem: dict[str, list[str]] = {}
    theorems: list[str] = []
    pat_dep = re.compile(r"^'([^']+)' depends on axioms: \[([^\]]*)\]$")
    pat_none = re.compile(r"^'([^']+)' does not depend on any axioms$")
    for line in stdout_lines:
        m_dep = pat_dep.match(line)
        m_none = pat_none.match(line)
        if m_dep:
            thm = m_dep.group(1)
            axs = [a.strip() for a in m_dep.group(2).split(",") if a.strip()]
            theorems.append(thm)
            axioms_by_theorem[thm] = axs
        elif m_none:
            thm = m_none.group(1)
            theorems.append(thm)
            axioms_by_theorem[thm] = []

    allowed_axioms = {"propext", "Quot.sound", "Classical.choice"}
    has_sorry = any("sorryAx" in axs for axs in axioms_by_theorem.values()) or ("sorryAx" in proc.stdout)
    only_standard = all(set(axs).issubset(allowed_axioms) for axs in axioms_by_theorem.values())
    sorry_free_verified = (proc.returncode == 0) and (not stderr_lines) and (not has_sorry) and only_standard and (len(theorems) >= 8)

    rel_source = f"lean/{lean_file.parent.name}/{lean_file.name}"
    receipt = {
        "schema": "NK-GDL-01-LEAN-VERIFICATION/v1",
        "lean_version": lean_version,
        "compiler_flags": ["-DwarningAsError=true"],
        "source_file": rel_source,
        "source_sha256": sha256_file(lean_file),
        "exit_code": int(proc.returncode),
        "warnings_count": len(stderr_lines),
        "sorry_free_verified": bool(sorry_free_verified),
        "standard_axioms_only": bool(only_standard),
        "theorem_count": len(theorems),
        "theorems": theorems,
        "axioms_by_theorem": axioms_by_theorem,
        "stdout": stdout_lines,
        "stderr": stderr_lines,
    }
    out_receipt.parent.mkdir(parents=True, exist_ok=True)
    out_receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if not sorry_free_verified:
        raise RuntimeError(f"Lean verification failed (rc={proc.returncode}): stderr={stderr_lines}")
    return receipt


# ---------------------------------------------------------------------------
# Finite-Dimensional Numerical Counterexamples Matching Lean Theorems
# ---------------------------------------------------------------------------

def verify_numerical_counterexamples() -> dict[str, Any]:
    """Numerically verify the 4 finite-dimensional separation counterexamples matching Lean 4."""
    # CE-GDL-1: Raw Euclidean metric & contraction ratio NOT GL-invariant; calibrated metric IS invariant.
    h0 = np.array([0.0, 0.0], dtype=np.float64)
    h1 = np.array([0.0, 3.0], dtype=np.float64)
    h2 = np.array([2.0, 3.0], dtype=np.float64)
    D2 = np.diag([2.0, 1.0])
    D2_inv = np.diag([0.5, 1.0])
    M_transported = D2_inv.T @ D2_inv  # diag(1/4, 1)

    raw_d01_sq = float(np.sum((h1 - h0) ** 2))
    raw_d12_sq = float(np.sum((h2 - h1) ** 2))
    h0p, h1p, h2p = D2 @ h0, D2 @ h1, D2 @ h2
    rescaled_raw_d01_sq = float(np.sum((h1p - h0p) ** 2))
    rescaled_raw_d12_sq = float(np.sum((h2p - h1p) ** 2))
    cal_d01_sq = float((h1p - h0p) @ M_transported @ (h1p - h0p))
    cal_d12_sq = float((h2p - h1p) @ M_transported @ (h2p - h1p))

    ce1_ok = (
        abs(raw_d01_sq - 9.0) < 1e-12
        and abs(raw_d12_sq - 4.0) < 1e-12
        and raw_d12_sq < raw_d01_sq
        and abs(rescaled_raw_d01_sq - 9.0) < 1e-12
        and abs(rescaled_raw_d12_sq - 16.0) < 1e-12
        and rescaled_raw_d12_sq > rescaled_raw_d01_sq
        and abs(cal_d01_sq - raw_d01_sq) < 1e-12
        and abs(cal_d12_sq - raw_d12_sq) < 1e-12
    )
    assert ce1_ok

    # CE-GDL-2: Static per-visit alignment != Dynamical conjugation (Fin 2 embedded in R^2).
    states_fin2 = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    Phi_A = np.eye(2, dtype=np.float64)
    Phi_B = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    static_set_diff = float(np.max(np.abs(np.sort(states_fin2, axis=0) - np.sort(states_fin2 @ Phi_B.T, axis=0))))
    id_conj_residual = float(np.mean(np.linalg.norm((states_fin2 @ Phi_A.T) - (states_fin2 @ Phi_B.T), axis=1)))
    # Check both bijections on Fin 2: neither conjugates Phi_A (2 fixed pts) to Phi_B (0 fixed pts).
    bijections_fin2 = [np.eye(2), Phi_B]
    min_homog_conj_err = min(
        float(np.max(np.linalg.norm((states_fin2 @ Phi_A.T) @ G.T - (states_fin2 @ G.T) @ Phi_B.T, axis=1)))
        for G in bijections_fin2
    )
    ce2_ok = static_set_diff < 1e-12 and id_conj_residual > 1.0 and min_homog_conj_err > 1.0
    assert ce2_ok

    # CE-GDL-3: Exact dynamical conjugation & identical state manifolds != Semantic alignment (Fin 3 equilateral triangle).
    angles = np.array([0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0], dtype=np.float64)
    tri = np.column_stack([np.cos(angles), np.sin(angles)])  # 3 states in R^2
    R_fwd = np.array([
        [math.cos(2.0 * math.pi / 3.0), -math.sin(2.0 * math.pi / 3.0)],
        [math.sin(2.0 * math.pi / 3.0),  math.cos(2.0 * math.pi / 3.0)],
    ], dtype=np.float64)
    R_rev = R_fwd.T
    G_refl = np.diag([1.0, -1.0])  # swaps state 1 <-> state 2, fixes state 0
    conj_err_ce3 = float(np.max(np.linalg.norm((tri @ R_fwd.T) @ G_refl.T - (tri @ G_refl.T) @ R_rev.T, axis=1)))
    # Shared nearest-vertex decoder pi(x) -> {0,1,2}; oracle T(m) = (m+1)%3
    def decode_tri(pts: np.ndarray) -> list[int]:
        return [int(np.argmin(np.linalg.norm(tri - p, axis=1))) for p in pts]
    sem_A = decode_tri(tri @ R_fwd.T)
    sem_B = decode_tri(tri @ R_rev.T)
    oracle_T = [(m + 1) % 3 for m in range(3)]
    comm_acc_A = float(np.mean([int(a == t) for a, t in zip(sem_A, oracle_T)]))
    comm_acc_B = float(np.mean([int(b == t) for b, t in zip(sem_B, oracle_T)]))
    ce3_ok = conj_err_ce3 < 1e-12 and comm_acc_A == 1.0 and comm_acc_B == 0.0
    assert ce3_ok

    # CE-GDL-4a: Scalar observable G-invariance (static & pushed-forward) != Operator G-equivariance.
    g_refx = np.diag([-1.0, 1.0])
    probes = np.array([[1.0, 0.0], [-2.0, 3.0], [4.0, -1.0]], dtype=np.float64)
    def phi_constx(v: np.ndarray) -> np.ndarray:
        return np.array([1.0, v[1]], dtype=np.float64)
    static_inv_err = max(abs(float(np.sum((g_refx @ v) ** 2) - np.sum(v ** 2))) for v in probes)
    step_inv_err = max(abs(float(np.sum(phi_constx(g_refx @ v) ** 2) - np.sum(phi_constx(v) ** 2))) for v in probes)
    equiv_err = float(np.linalg.norm(g_refx @ phi_constx(probes[0]) - phi_constx(g_refx @ probes[0])))
    ce4a_ok = static_inv_err < 1e-12 and step_inv_err < 1e-12 and abs(equiv_err - 2.0) < 1e-12
    assert ce4a_ok

    # CE-GDL-4b: Sharper recurrent contraction without semantic constraint resolution (NK-02 -> GDL).
    mod_states = [63 - (63 // (2 ** r)) for r in range(5)]
    sharp_states = [-(63 - (63 // (4 ** r))) for r in range(5)]
    mod_steps_sq = [(mod_states[r + 1] - mod_states[r]) ** 2 for r in range(4)]
    sharp_steps_sq = [(sharp_states[r + 1] - sharp_states[r]) ** 2 for r in range(4)]
    mod_ratio = Fraction(mod_steps_sq[1], mod_steps_sq[0])
    sharp_ratio = Fraction(sharp_steps_sq[1], sharp_steps_sq[0])
    mod_viol = [2, 1, 0, 0]
    sharp_viol = [1, 3, 3, 3]
    ce4b_ok = (
        mod_ratio == Fraction(1, 4)
        and sharp_ratio == Fraction(1, 16)
        and sharp_ratio < mod_ratio
        and mod_viol[3] < mod_viol[0]
        and sharp_viol[3] > sharp_viol[0]
        and sharp_viol[3] > mod_viol[3]
    )
    assert ce4b_ok

    return {
        "all_passed": True,
        "counterexamples": [
            {
                "id": "CE-GDL-1",
                "lean_theorem": "NkGdl01.raw_metric_not_gl_invariant",
                "raw_step_sq_before_diag2": [raw_d01_sq, raw_d12_sq],
                "raw_ratio_before_diag2": str(Fraction(4, 9)),
                "raw_step_sq_after_diag2": [rescaled_raw_d01_sq, rescaled_raw_d12_sq],
                "raw_ratio_after_diag2": str(Fraction(16, 9)),
                "calibrated_metric_step_sq_after_diag2": [cal_d01_sq, cal_d12_sq],
                "calibrated_metric_preservation_error": abs(cal_d12_sq - raw_d12_sq),
                "passed": True,
            },
            {
                "id": "CE-GDL-2",
                "lean_theorem": "NkGdl01.counterexample_static_alignment_not_dynamical_conjugation",
                "static_per_visit_set_error": static_set_diff,
                "identity_conjugation_residual": round(id_conj_residual, 6),
                "min_time_homogeneous_bijection_conjugation_error": round(min_homog_conj_err, 6),
                "passed": True,
            },
            {
                "id": "CE-GDL-3",
                "lean_theorem": "NkGdl01.counterexample_geometric_alignment_not_semantic_alignment",
                "dynamical_conjugation_error": conj_err_ce3,
                "model_a_semantic_commutation_rate": comm_acc_A,
                "model_b_semantic_commutation_rate": comm_acc_B,
                "passed": True,
            },
            {
                "id": "CE-GDL-4",
                "lean_theorems": [
                    "NkGdl01.counterexample_invariance_not_equivariance",
                    "NkGdl01.counterexample_contraction_without_semantic_resolution",
                ],
                "invariance_vs_equivariance": {
                    "static_observable_invariance_error": static_inv_err,
                    "post_step_observable_invariance_error": step_inv_err,
                    "operator_equivariance_error": equiv_err,
                },
                "contraction_vs_violation_resolution": {
                    "moderate_step_sq_ratio": str(mod_ratio),
                    "sharp_step_sq_ratio": str(sharp_ratio),
                    "moderate_violations_v0_to_v3": [mod_viol[0], mod_viol[3]],
                    "sharp_violations_v0_to_v3": [sharp_viol[0], sharp_viol[3]],
                },
                "passed": True,
            },
        ],
    }


# ---------------------------------------------------------------------------
# Statistical Uncertainty, Calibration, EvalMath Preflight, and MAM-02
# ---------------------------------------------------------------------------

def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float] | None:
    if n <= 0:
        return None
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 6), round(min(1.0, center + half), 6)]


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> list[float] | None:
    if n <= 0:
        return None
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return [round(lo, 6), round(hi, 6)]


def exact_two_sided_sign_p(diffs: np.ndarray, tol: float = 1e-12) -> tuple[int, int, int, float]:
    arr = [float(x) for x in diffs]
    wins = sum(1 for d in arr if d > tol)
    losses = sum(1 for d in arr if d < -tol)
    ties = len(arr) - wins - losses
    n = wins + losses
    if n == 0:
        return wins, ties, losses, 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, j) for j in range(k + 1)) / (2.0 ** n)
    return wins, ties, losses, float(min(1.0, 2.0 * tail))


def holm_bonferroni(p_values: list[float]) -> list[float]:
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p_values[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def bootstrap_mean_ci(vals: np.ndarray, n_boot: int = 2000, seed: int = 20261225) -> list[float]:
    arr = np.asarray(vals, dtype=np.float64)
    n = arr.shape[0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return [round(float(lo), 6), round(float(hi), 6)]


def compute_ece_10bin(y: np.ndarray, p: np.ndarray) -> float:
    n = len(y)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for bi in range(10):
        lo, hi = edges[bi], edges[bi + 1]
        m = (p >= lo) & (p <= hi if bi == 9 else p < hi)
        if m.any():
            ece += (float(m.sum()) / n) * abs(float(p[m].mean()) - float(y[m].mean()))
    return float(ece)


def bootstrap_ece_ci(y: np.ndarray, p: np.ndarray, n_boot: int = 2000, seed: int = 20261225) -> list[float]:
    n = len(y)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    eces = np.array([compute_ece_10bin(y[row], p[row]) for row in idx], dtype=np.float64)
    lo, hi = np.quantile(eces, [0.025, 0.975])
    return [round(float(lo), 6), round(float(hi), 6)]


def calibration_slope_intercept(y: np.ndarray, p: np.ndarray) -> tuple[float | None, float | None]:
    """Logistic recalibration: logit(P(y=1)) = intercept + slope * logit(p)."""
    yv = np.asarray(y, dtype=np.float64)
    if len(yv) < 4 or np.all(yv == yv[0]):
        return None, None
    pc = np.clip(np.asarray(p, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    lp = np.log(pc / (1.0 - pc))
    if np.std(lp) < 1e-9:
        return 0.0, round(float(np.log(np.clip(yv.mean(), 1e-5, 1.0 - 1e-5) / (1.0 - np.clip(yv.mean(), 1e-5, 1.0 - 1e-5)))), 6)

    def nll(theta: np.ndarray) -> float:
        a, b = theta[0], theta[1]
        z = np.clip(a + b * lp, -30.0, 30.0)
        # Stable softplus: log(1 + exp(z)) - y*z + tiny ridge for separability
        loss = np.mean(np.logaddexp(0.0, z) - yv * z) + 1e-4 * (a * a + (b - 1.0) ** 2)
        return float(loss)

    res = optimize.minimize(nll, np.array([0.0, 1.0], dtype=np.float64), method="BFGS")
    intercept, slope = float(res.x[0]), float(res.x[1])
    return round(slope, 6), round(intercept, 6)


def binary_auroc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty_like(s_sorted, dtype=np.float64)
    i = 0
    n = len(s_sorted)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + 1 + j)
        i = j
    inv = np.empty_like(ranks)
    inv[order] = ranks
    pos_sum = float(inv[y == 1].sum())
    return float((pos_sum - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg))


def evaluate_arm_metrics(
    y_err: np.ndarray,
    p_err: np.ndarray,
    domains: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 20261225,
) -> dict[str, Any]:
    y = np.asarray(y_err, dtype=np.float64)
    p = np.clip(np.asarray(p_err, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    n = len(y)
    k_err = int((y > 0.5).sum())

    brier_vec = (p - y) ** 2
    brier = float(brier_vec.mean())
    nll = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    ece = compute_ece_10bin(y, p)
    ece_ci = bootstrap_ece_ci(y, p, n_boot=n_boot, seed=seed + 7)
    slope, intercept = calibration_slope_intercept(y, p)
    auroc = binary_auroc(y.astype(np.int64), p)

    # Selective abstention curve
    order = np.argsort(p, kind="mergesort")
    cum_err = np.cumsum(y[order])
    risks = cum_err / np.arange(1, n + 1, dtype=np.float64)
    aurc = float(np.mean(risks))

    def risk_at_cov(cov: float) -> float:
        k = max(1, int(math.ceil(cov * n)))
        return float(risks[k - 1])

    # Calibrated operating threshold p_err < 0.50
    acc_mask = p < 0.50
    n_acc = int(acc_mask.sum())
    k_acc_wrong = int(((acc_mask) & (y > 0.5)).sum())
    cov_p50 = float(n_acc / n)
    cond_fcr_p50 = float(k_acc_wrong / n_acc) if n_acc > 0 else None
    per_root_acc_wrong = ((acc_mask) & (y > 0.5)).astype(np.float64)

    # Within-domain breakdown
    by_domain: dict[str, Any] = {}
    for dom in DOMAINS:
        m = domains == dom
        if not m.any():
            continue
        yd = y[m]
        pd = p[m]
        nd = int(m.sum())
        kd = int((yd > 0.5).sum())
        acc_d = pd < 0.50
        n_acc_d = int(acc_d.sum())
        k_acc_w_d = int(((acc_d) & (yd > 0.5)).sum())
        by_domain[dom] = {
            "n": nd,
            "error_count": kd,
            "error_rate": round(float(yd.mean()), 6),
            "error_rate_wilson_95_ci": wilson_ci(kd, nd),
            "error_rate_clopper_pearson_95_ci": clopper_pearson_ci(kd, nd),
            "brier": round(float(np.mean((pd - yd) ** 2)), 6),
            "one_minus_brier": round(float(1.0 - np.mean((pd - yd) ** 2)), 6),
            "ece_10bin": round(compute_ece_10bin(yd, pd), 6),
            "auroc": round(binary_auroc(yd.astype(np.int64), pd), 6) if binary_auroc(yd.astype(np.int64), pd) is not None else None,
            "p50_coverage": round(float(n_acc_d / nd), 6),
            "p50_conditional_fcr": round(float(k_acc_w_d / n_acc_d), 6) if n_acc_d > 0 else None,
            "p50_unconditional_accepted_wrong_rate": round(float(k_acc_w_d / nd), 6),
        }

    return {
        "n": int(n),
        "error_count": k_err,
        "error_rate": round(float(y.mean()), 6),
        "error_rate_wilson_95_ci": wilson_ci(k_err, n),
        "error_rate_clopper_pearson_95_ci": clopper_pearson_ci(k_err, n),
        "brier": round(brier, 6),
        "one_minus_brier": round(1.0 - brier, 6),
        "one_minus_brier_bootstrap_95_ci": bootstrap_mean_ci(1.0 - brier_vec, n_boot=n_boot, seed=seed + 3),
        "nll": round(nll, 6),
        "auroc": round(auroc, 6) if auroc is not None else None,
        "ece_10bin": round(ece, 6),
        "ece_10bin_bootstrap_95_ci": ece_ci,
        "calibration_slope": slope,
        "calibration_intercept": intercept,
        "abstention": {
            "aurc": round(aurc, 6),
            "risk_at_50pct_cov": round(risk_at_cov(0.50), 6),
            "risk_at_60pct_cov": round(risk_at_cov(0.60), 6),
            "risk_at_80pct_cov": round(risk_at_cov(0.80), 6),
            "risk_at_100pct_cov": round(risk_at_cov(1.00), 6),
            "p50_accepted_count": n_acc,
            "p50_coverage": round(cov_p50, 6),
        },
        "false_consistency": {
            "p50_accepted_wrong_count": k_acc_wrong,
            "p50_conditional_fcr": round(cond_fcr_p50, 6) if cond_fcr_p50 is not None else None,
            "p50_conditional_fcr_wilson_95_ci": wilson_ci(k_acc_wrong, n_acc),
            "p50_conditional_fcr_clopper_pearson_95_ci": clopper_pearson_ci(k_acc_wrong, n_acc),
            "p50_unconditional_accepted_wrong_rate": round(float(per_root_acc_wrong.mean()), 6),
            "p50_unconditional_accepted_wrong_wilson_95_ci": wilson_ci(k_acc_wrong, n),
            "p50_unconditional_accepted_wrong_clopper_pearson_95_ci": clopper_pearson_ci(k_acc_wrong, n),
            "one_minus_unconditional_accepted_wrong": round(float(1.0 - per_root_acc_wrong.mean()), 6),
        },
        "within_domain": by_domain,
        "_per_root_one_minus_brier": (1.0 - brier_vec),
        "_per_root_one_minus_false_consistency": (1.0 - per_root_acc_wrong),
    }


def summarize_paired_contrast(
    hyp_id: str,
    name: str,
    treat_1mb: np.ndarray,
    ctrl_1mb: np.ndarray,
    domains: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 20261225,
) -> dict[str, Any]:
    diffs = np.asarray(treat_1mb, dtype=np.float64) - np.asarray(ctrl_1mb, dtype=np.float64)
    wins, ties, losses, sign_p = exact_two_sided_sign_p(diffs)
    ci = bootstrap_mean_ci(diffs, n_boot=n_boot, seed=seed)

    dom_breakdown: dict[str, Any] = {}
    for dom in DOMAINS:
        m = domains == dom
        if not m.any():
            continue
        dd = diffs[m]
        dw, dt, dl, dp = exact_two_sided_sign_p(dd)
        dom_breakdown[dom] = {
            "n_roots": int(m.sum()),
            "treatment_mean_1_minus_brier": round(float(treat_1mb[m].mean()), 6),
            "control_mean_1_minus_brier": round(float(ctrl_1mb[m].mean()), 6),
            "mean_diff": round(float(dd.mean()), 6),
            "bootstrap_95_ci": bootstrap_mean_ci(dd, n_boot=n_boot, seed=seed + 101 + len(dom)),
            "wins": int(dw),
            "ties": int(dt),
            "losses": int(dl),
            "two_sided_sign_p": round(float(dp), 6),
        }

    return {
        "hypothesis_id": hyp_id,
        "contrast": name,
        "n_roots": int(len(diffs)),
        "treatment_mean_1_minus_brier": round(float(treat_1mb.mean()), 6),
        "control_mean_1_minus_brier": round(float(ctrl_1mb.mean()), 6),
        "paired_brier_diff_ctrl_minus_treat": round(float(diffs.mean()), 6),
        "std_diff": round(float(diffs.std(ddof=1)) if len(diffs) >= 2 else 0.0, 6),
        "bootstrap_95_ci": ci,
        "wins": int(wins),
        "ties": int(ties),
        "losses": int(losses),
        "two_sided_sign_p": round(float(sign_p), 6),
        "within_domain": dom_breakdown,
    }


def to_rational_str(x: float, denom: int = 10000) -> str:
    clamped = max(-1.0, min(1.0, float(x)))
    num = int(round(clamped * denom))
    f = Fraction(num, denom)
    return f"{f.numerator}/{f.denominator}" if f.denominator != 1 else str(f.numerator)


def run_evalmath_preflight(
    *,
    evalmath_preflight_py: Path,
    experiment_id: str,
    unit_ids: list[str],
    paired_effects: np.ndarray,
    sham_draws_by_root: list[np.ndarray],
    spec_cfg: dict[str, Any],
    out_input_json: Path,
    out_report_json: Path,
) -> dict[str, Any]:
    """Invoke official frozen EvalMath preflight.py --strict --report."""
    n_roots = len(unit_ids)
    pilot_rows = []
    for i in range(n_roots):
        shams_i = [to_rational_str(float(draw[i])) for draw in sham_draws_by_root]
        pilot_rows.append({
            "unit_id": unit_ids[i],
            "paired_effect": to_rational_str(float(paired_effects[i])),
            "sham_effects": shams_i,
        })

    payload = {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "independent_unit": "procedural_task_root",
        "alpha": str(spec_cfg["alpha"]),
        "scientific_min_effect": str(spec_cfg["scientific_min_effect"]),
        "target_effect": str(spec_cfg["target_effect"]),
        "measurement_resolution": str(spec_cfg["measurement_resolution"]),
        "sham_quantile": str(spec_cfg["sham_quantile"]),
        "sham_confidence": str(spec_cfg["sham_confidence"]),
        "planned_comparisons": int(spec_cfg["planned_comparisons"]),
        "confirm_units_planned": int(spec_cfg["confirm_units_planned"]),
        "pilot_from_development_only": True,
        "heldout_sealed": True,
        "units_independent": True,
        "pilot": pilot_rows,
    }
    out_input_json.parent.mkdir(parents=True, exist_ok=True)
    out_input_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    proc = subprocess.run(
        [
            sys.executable,
            str(evalmath_preflight_py),
            "--pilot",
            str(out_input_json),
            "--out",
            str(out_report_json),
            "--strict",
            "--report",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode not in (0, 2) or not out_report_json.is_file():
        raise RuntimeError(f"EvalMath preflight.py failed (rc={proc.returncode}): {proc.stderr}\n{proc.stdout}")

    rep = json.loads(out_report_json.read_text(encoding="utf-8"))
    rep["_strict_exit_code"] = int(proc.returncode)
    out_report_json.write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return rep


def simultaneous_paired_diff_intervals(
    y_mat: np.ndarray,
    x_mat: np.ndarray,
    *,
    alpha: float = 0.05,
    n_boot: int = 2000,
    seed: int = 20261225,
) -> dict[str, Any]:
    """MAM-02 (§7.3) simultaneous Bonferroni-adjusted paired root-bootstrap dominance test."""
    diffs = np.asarray(y_mat, dtype=np.float64) - np.asarray(x_mat, dtype=np.float64)
    n, k = diffs.shape
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs[idx].mean(axis=1)

    q_lo = alpha / (2.0 * k)
    q_hi = 1.0 - q_lo
    los = np.quantile(boot_means, q_lo, axis=0)
    his = np.quantile(boot_means, q_hi, axis=0)
    means = diffs.mean(axis=0)

    tol = 1e-12
    if bool(np.all(los >= -tol) and np.any(los > tol)):
        status = "CERTIFIED_DOMINATES"
    elif bool(np.any(his < -tol)):
        status = "CANNOT_DOMINATE"
    else:
        status = "UNRESOLVED"

    return {
        "n_roots": int(n),
        "alpha_family": float(alpha),
        "per_coord_quantile": [round(float(q_lo), 6), round(float(q_hi), 6)],
        "mean_diff": [round(float(v), 6) for v in means],
        "simultaneous_ci_low": [round(float(v), 6) for v in los],
        "simultaneous_ci_high": [round(float(v), 6) for v in his],
        "dominance_status": status,
    }


def analyze_mam02_frontier(
    candidates: dict[str, dict[str, Any]],
    *,
    coord_names: tuple[str, str, str] = ("one_minus_brier", "one_minus_false_consistency", "neg_cpu_ms"),
    alpha: float = 0.05,
    n_boot: int = 2000,
    seed: int = 20261225,
) -> dict[str, Any]:
    names = sorted(candidates.keys())
    mats = {m: np.asarray(candidates[m]["per_root_F"], dtype=np.float64) for m in names}
    means = {m: mats[m].mean(axis=0) for m in names}

    def point_dominates(a: str, b: str, tol: float = 1e-12) -> bool:
        va, vb = means[a], means[b]
        return bool(np.all(va >= vb - tol) and np.any(va > vb + tol))

    point_nondominated = [m for m in names if not any(point_dominates(o, m) for o in names if o != m)]

    pairwise: dict[str, dict[str, Any]] = {}
    pair_idx = 0
    for y in names:
        for x in names:
            if y == x:
                continue
            pair_idx += 1
            pairwise[f"{y}__vs__{x}"] = simultaneous_paired_diff_intervals(
                mats[y], mats[x], alpha=alpha, n_boot=n_boot, seed=seed + pair_idx * 17
            )

    cert_dominated_by: dict[str, list[str]] = {m: [] for m in names}
    unresolved_against: dict[str, list[str]] = {m: [] for m in names}
    for m in names:
        for o in names:
            if o == m:
                continue
            st = pairwise[f"{o}__vs__{m}"]["dominance_status"]
            if st == "CERTIFIED_DOMINATES":
                cert_dominated_by[m].append(o)
            elif st == "UNRESOLVED":
                unresolved_against[m].append(o)

    cert_frontier = [m for m in names if not cert_dominated_by[m]]

    return {
        "schema": "EvalMath-MAM-02-Frontier/v1",
        "coord_names": list(coord_names),
        "candidates": names,
        "candidate_means": {
            m: {coord_names[j]: round(float(means[m][j]), 6) for j in range(3)}
            for m in names
        },
        "point_global_nondominated": point_nondominated,
        "certified_global_frontier": cert_frontier,
        "certified_dominated_by": cert_dominated_by,
        "unresolved_against": unresolved_against,
        "pairwise_simultaneous_intervals": pairwise,
    }


# ---------------------------------------------------------------------------
# Calibrated Metric, Transition Algebra Operators, and Feature Pipeline
# ---------------------------------------------------------------------------

def _get_phase_tensors(
    act: dict[str, np.ndarray],
    phase: str,
    visit_perm_per_root: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if phase == "prefill_last":
        H4 = act["prefill_last"][:, CORE_SLICE, :].copy()
        Hp = act["prefill_last"][:, PRELUDE_IDX, :]
    else:
        t_val = int(phase.replace("diff_t", ""))
        ti = DIFF_STEPS.index(t_val)
        H4 = act["diff_block_mean"][:, ti, CORE_SLICE, :].copy()
        Hp = act["diff_block_mean"][:, ti, PRELUDE_IDX, :]
    if visit_perm_per_root is not None:
        n = H4.shape[0]
        H4 = np.stack([H4[i, visit_perm_per_root[i], :] for i in range(n)], axis=0)
    return H4, Hp


def _fit_calibrated_metric(H4_cal: np.ndarray, rank_k: int = 16, shrink_lambda: float = 0.1) -> dict[str, Any]:
    """Fit whitened calibrated metric strictly on unlabeled cal_96 visit states."""
    n, n_v, d = H4_cal.shape
    X_pool = H4_cal.reshape(n * n_v, d)
    mu = X_pool.mean(axis=0)
    Xc = X_pool - mu
    _, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    eig_all = (s ** 2) / float(Xc.shape[0])
    total_var = float(np.sum(eig_all)) + 1e-12
    k = min(rank_k, Vt.shape[0])
    V_k = Vt[:k, :]
    eig_k = eig_all[:k]
    var_shrink = eig_k + shrink_lambda * float(np.mean(eig_k))
    inv_sqrt = 1.0 / np.sqrt(var_shrink)
    explained_ratio = float(np.sum(eig_k) / total_var)
    cond_number = float(np.sqrt(var_shrink[0] / var_shrink[-1]))
    return {
        "mu": mu,
        "V_k": V_k,
        "inv_sqrt": inv_sqrt,
        "explained_variance_ratio": explained_ratio,
        "condition_number": cond_number,
    }


def _project_calibrated(H4: np.ndarray, Hp: np.ndarray, metric: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    Z = ((H4 - metric["mu"]) @ metric["V_k"].T) * metric["inv_sqrt"]
    Zp = ((Hp - metric["mu"]) @ metric["V_k"].T) * metric["inv_sqrt"]
    return Z, Zp


def _fit_ridge_map(X: np.ndarray, Y: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Fit Y ~= X @ W + b with L2 ridge alpha on W (intercept unpenalized)."""
    mx = X.mean(axis=0)
    my = Y.mean(axis=0)
    Xc = X - mx
    Yc = Y - my
    d = X.shape[1]
    W = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(d, dtype=np.float64), Xc.T @ Yc)
    b = my - mx @ W
    return W, b


def _deterministic_folds(y: np.ndarray, n_folds: int = 4) -> np.ndarray:
    order = np.argsort(y, kind="mergesort")
    folds = np.zeros(len(y), dtype=np.int64)
    for rank, idx in enumerate(order):
        folds[idx] = rank % n_folds
    return folds


def _extract_outconf_features(recs: list[dict[str, Any]]) -> np.ndarray:
    return np.array([
        [
            r["output_confidence"]["mean_top1_prob"],
            r["output_confidence"]["min_top1_prob"],
            r["output_confidence"]["p10_top1_prob"],
            r["output_confidence"]["mean_logit_margin"],
            r["output_confidence"]["min_logit_margin"],
            r["output_confidence"]["mean_entropy"],
            r["output_confidence"]["max_entropy"],
            1.0 if r["verification"]["boxed_present"] else 0.0,
            float(r["generated_tokens"]) / 96.0,
        ]
        for r in recs
    ], dtype=np.float64)


def _extract_raw_euclidean_features(
    act: dict[str, np.ndarray],
    visit_perm_per_root: np.ndarray | None = None,
) -> np.ndarray:
    eps = 1e-12
    cols = []
    for ph in PHASES:
        H4, _ = _get_phase_tensors(act, ph, visit_perm_per_root)
        n0 = np.linalg.norm(H4[:, 0], axis=1) + eps
        n1 = np.linalg.norm(H4[:, 1], axis=1) + eps
        n2 = np.linalg.norm(H4[:, 2], axis=1) + eps
        n3 = np.linalg.norm(H4[:, 3], axis=1) + eps
        step01 = np.linalg.norm(H4[:, 1] - H4[:, 0], axis=1)
        step12 = np.linalg.norm(H4[:, 2] - H4[:, 1], axis=1)
        step23 = np.linalg.norm(H4[:, 3] - H4[:, 2], axis=1)
        d01 = step01 / n0
        d23 = step23 / n2
        log_contract = np.log((d01 + eps) / (d23 + eps))
        one_minus_cos23 = 1.0 - (np.sum(H4[:, 2] * H4[:, 3], axis=1) / (n2 * n3))
        straightness = np.linalg.norm(H4[:, 3] - H4[:, 0], axis=1) / (step01 + step12 + step23 + eps)
        cols.extend([log_contract, d23, one_minus_cos23, straightness])
    return np.column_stack(cols)


def build_transition_algebra_features(
    cal_act: dict[str, np.ndarray],
    y_cal: np.ndarray,
    eval_acts: dict[str, dict[str, np.ndarray]],
    *,
    perm_cal: np.ndarray | None = None,
    perm_eval: dict[str, np.ndarray | None] | None = None,
    rank_k: int = 16,
    shrink_lambda: float = 0.1,
    op_ridge: float = 1.0,
    sem_ridge: float = 10.0,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    """Fit calibrated metric + transition operators + semantic readouts strictly on cal_96.

    On cal_96, operator residuals and semantic commutation residuals are computed strictly
    out-of-fold (deterministic 4-fold) to guarantee zero in-sample shrinkage leakage.
    Full cal_96 models are applied zero-refit to every split in eval_acts.
    """
    eps = 1e-12
    folds = _deterministic_folds(y_cal, n_folds=4)
    y_cal_col = y_cal.astype(np.float64)[:, None]

    split_names = ["cal_96"] + list(eval_acts.keys())
    static_cols: dict[str, list[np.ndarray]] = {s: [] for s in split_names}
    delta_cols: dict[str, list[np.ndarray]] = {s: [] for s in split_names}
    comm_cols: dict[str, list[np.ndarray]] = {s: [] for s in split_names}
    metric_diagnostics: dict[str, Any] = {}

    for ph in PHASES:
        H4_cal, Hp_cal = _get_phase_tensors(cal_act, ph, perm_cal)
        metric = _fit_calibrated_metric(H4_cal, rank_k=rank_k, shrink_lambda=shrink_lambda)
        metric_diagnostics[ph] = {
            "explained_variance_ratio": round(metric["explained_variance_ratio"], 6),
            "condition_number": round(metric["condition_number"], 6),
        }

        Z_by_split: dict[str, np.ndarray] = {}
        Zp_by_split: dict[str, np.ndarray] = {}
        Z_by_split["cal_96"], Zp_by_split["cal_96"] = _project_calibrated(H4_cal, Hp_cal, metric)
        for sname, act in eval_acts.items():
            p_ev = None if perm_eval is None else perm_eval.get(sname)
            H4_e, Hp_e = _get_phase_tensors(act, ph, p_ev)
            Z_by_split[sname], Zp_by_split[sname] = _project_calibrated(H4_e, Hp_e, metric)

        # Fit full-cal operators and semantic readouts for zero-refit evaluation splits
        Z_cal = Z_by_split["cal_96"]
        full_ops: list[tuple[np.ndarray, np.ndarray]] = []
        for r in range(3):
            full_ops.append(_fit_ridge_map(Z_cal[:, r, :], Z_cal[:, r + 1, :] - Z_cal[:, r, :], op_ridge))
        X_sh_all = np.vstack([Z_cal[:, r, :] for r in range(3)])
        Y_sh_all = np.vstack([Z_cal[:, r + 1, :] - Z_cal[:, r, :] for r in range(3)])
        full_shared_op = _fit_ridge_map(X_sh_all, Y_sh_all, op_ridge)
        full_pis = [_fit_ridge_map(Z_cal[:, r, :], y_cal_col, sem_ridge) for r in range(4)]

        # Precompute strict 4-fold OOF residuals on cal_96
        n_cal = Z_cal.shape[0]
        oof_op_res = np.zeros((n_cal, 3), dtype=np.float64)
        oof_sh_res = np.zeros((n_cal, 3), dtype=np.float64)
        oof_sem_comm = np.zeros((n_cal, 3), dtype=np.float64)
        oof_sem_drift = np.zeros((n_cal, 3), dtype=np.float64)

        for f in range(4):
            tr = folds != f
            va = folds == f
            Z_tr, Z_va = Z_cal[tr], Z_cal[va]
            y_tr = y_cal_col[tr]
            fold_ops = [_fit_ridge_map(Z_tr[:, r, :], Z_tr[:, r + 1, :] - Z_tr[:, r, :], op_ridge) for r in range(3)]
            Xf_sh = np.vstack([Z_tr[:, r, :] for r in range(3)])
            Yf_sh = np.vstack([Z_tr[:, r + 1, :] - Z_tr[:, r, :] for r in range(3)])
            fold_sh = _fit_ridge_map(Xf_sh, Yf_sh, op_ridge)
            fold_pis = [_fit_ridge_map(Z_tr[:, r, :], y_tr, sem_ridge) for r in range(4)]

            for r in range(3):
                W_r, b_r = fold_ops[r]
                W_s, b_s = fold_sh
                z_r = Z_va[:, r, :]
                z_next = Z_va[:, r + 1, :]
                nr = np.linalg.norm(z_r, axis=1) + eps
                z_hat = z_r + z_r @ W_r + b_r
                z_hat_sh = z_r + z_r @ W_s + b_s
                oof_op_res[va, r] = np.linalg.norm(z_next - z_hat, axis=1) / nr
                oof_sh_res[va, r] = np.linalg.norm(z_next - z_hat_sh, axis=1) / nr

                W_p0, b_p0 = fold_pis[r]
                W_p1, b_p1 = fold_pis[r + 1]
                pi_cur = (z_r @ W_p0 + b_p0)[:, 0]
                pi_next = (z_next @ W_p1 + b_p1)[:, 0]
                pi_pred_next = (z_hat @ W_p1 + b_p1)[:, 0]
                oof_sem_comm[va, r] = np.abs(pi_next - pi_pred_next)
                oof_sem_drift[va, r] = np.abs(pi_next - pi_cur)

        # Build feature columns per split
        for sname in split_names:
            Z = Z_by_split[sname]
            Zp = Zp_by_split[sname]
            # Static features h_r alone (zero cross-visit difference terms!)
            zn0 = np.linalg.norm(Z[:, 0, :], axis=1) + eps
            zn3 = np.linalg.norm(Z[:, 3, :], axis=1) + eps
            znp = np.linalg.norm(Zp, axis=1) + eps
            cos_0p = np.sum(Z[:, 0, :] * Zp, axis=1) / (zn0 * znp)
            cos_3p = np.sum(Z[:, 3, :] * Zp, axis=1) / (zn3 * znp)
            z_mean_top4 = np.mean(Z[:, :, :4], axis=1)  # [N, 4]
            static_cols[sname].extend([zn0, zn3, cos_0p, cos_3p, z_mean_top4])

            # Transition-algebra features Phi_r(h_r) - h_r
            dz0 = Z[:, 1, :] - Z[:, 0, :]
            dz1 = Z[:, 2, :] - Z[:, 1, :]
            dz2 = Z[:, 3, :] - Z[:, 2, :]
            ndz0 = np.linalg.norm(dz0, axis=1) + eps
            ndz1 = np.linalg.norm(dz1, axis=1) + eps
            ndz2 = np.linalg.norm(dz2, axis=1) + eps
            cal_log_contract = np.log(ndz0 / ndz2)
            cos_dz01 = np.sum(dz0 * dz1, axis=1) / (ndz0 * ndz1)
            cos_dz12 = np.sum(dz1 * dz2, axis=1) / (ndz1 * ndz2)

            if sname == "cal_96":
                op_res = oof_op_res
                sh_res = oof_sh_res
                sem_comm = oof_sem_comm
                sem_drift = oof_sem_drift
            else:
                n_s = Z.shape[0]
                op_res = np.zeros((n_s, 3), dtype=np.float64)
                sh_res = np.zeros((n_s, 3), dtype=np.float64)
                sem_comm = np.zeros((n_s, 3), dtype=np.float64)
                sem_drift = np.zeros((n_s, 3), dtype=np.float64)
                W_s, b_s = full_shared_op
                for r in range(3):
                    W_r, b_r = full_ops[r]
                    z_r = Z[:, r, :]
                    z_next = Z[:, r + 1, :]
                    nr = np.linalg.norm(z_r, axis=1) + eps
                    z_hat = z_r + z_r @ W_r + b_r
                    z_hat_sh = z_r + z_r @ W_s + b_s
                    op_res[:, r] = np.linalg.norm(z_next - z_hat, axis=1) / nr
                    sh_res[:, r] = np.linalg.norm(z_next - z_hat_sh, axis=1) / nr

                    W_p0, b_p0 = full_pis[r]
                    W_p1, b_p1 = full_pis[r + 1]
                    pi_cur = (z_r @ W_p0 + b_p0)[:, 0]
                    pi_next = (z_next @ W_p1 + b_p1)[:, 0]
                    pi_pred_next = (z_hat @ W_p1 + b_p1)[:, 0]
                    sem_comm[:, r] = np.abs(pi_next - pi_pred_next)
                    sem_drift[:, r] = np.abs(pi_next - pi_cur)

            delta_cols[sname].extend([
                ndz0, ndz1, ndz2, cal_log_contract, cos_dz01, cos_dz12,
                op_res.mean(axis=1), sh_res.mean(axis=1), sem_comm.mean(axis=1), sem_drift.mean(axis=1),
            ])
            comm_cols[sname].extend([
                op_res[:, 0], op_res[:, 2], sh_res.mean(axis=1), sem_comm.mean(axis=1), sem_drift.mean(axis=1),
            ])

    out: dict[str, dict[str, np.ndarray]] = {}
    for sname in split_names:
        out[sname] = {
            "X_static": np.column_stack(static_cols[sname]),
            "X_transition_delta": np.column_stack(delta_cols[sname]),
            "X_commutation_residual": np.column_stack(comm_cols[sname]),
        }
    return out, metric_diagnostics


def fit_logreg_cv(X: np.ndarray, y: np.ndarray) -> tuple[Any, np.ndarray, np.ndarray, float]:
    """Deterministic stratified 4-fold CV L2 logistic regression minimizing Brier on cal_96."""
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Xs = np.clip((X - mu) / sd, -8.0, 8.0)
    folds = _deterministic_folds(y, n_folds=4)

    best_lam = 10.0
    best_loss = float("inf")
    for lam in (0.1, 1.0, 10.0, 100.0):
        oof = np.zeros(len(y), dtype=np.float64)
        for f in range(4):
            tr = folds != f
            va = folds == f
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                clf = LogisticRegression(C=1.0 / lam, max_iter=1000, solver="lbfgs")
                clf.fit(Xs[tr], y[tr])
                oof[va] = clf.predict_proba(Xs[va])[:, 1]
        oof = np.clip(oof, 1e-6, 1.0 - 1e-6)
        loss = float(np.mean((oof - y) ** 2))
        if loss < best_loss:
            best_loss = loss
            best_lam = lam

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        clf_final = LogisticRegression(C=1.0 / best_lam, max_iter=1000, solver="lbfgs")
        clf_final.fit(Xs, y)
    return clf_final, mu, sd, best_lam


def predict_err_prob(clf: Any, mu: np.ndarray, sd: np.ndarray, X: np.ndarray) -> np.ndarray:
    Xs = np.clip((X - mu) / sd, -8.0, 8.0)
    return np.clip(clf.predict_proba(Xs)[:, 1], 1e-6, 1.0 - 1e-6)


def make_nonidentity_visit_perms(n_roots: int, n_draws: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_draws):
        idx = rng.integers(0, len(ALL_NON_IDENTITY_S4), size=n_roots)
        draws.append(np.array([ALL_NON_IDENTITY_S4[j] for j in idx], dtype=np.int64))
    return draws


# ---------------------------------------------------------------------------
# Main Protocol Runner
# ---------------------------------------------------------------------------

def run_protocol(
    *,
    captures_dir: Path,
    evalmath_preflight_py: Path,
    preregistration_path: Path,
    out_receipt_path: Path,
    out_evalmath_dir: Path,
    lean_bin: Path | None = None,
    lean_file: Path | None = None,
    out_lean_receipt: Path | None = None,
) -> dict[str, Any]:
    t_start = time.perf_counter()

    # 0. Load locked PREREGISTRATION.json
    prereg = json.loads(preregistration_path.read_text(encoding="utf-8"))
    prereg_sha256 = sha256_file(preregistration_path)
    assert prereg.get("locked_before_evalmath") is True

    # Optional Lean 4 verification step
    lean_receipt: dict[str, Any] | None = None
    if lean_bin is not None and lean_file is not None and out_lean_receipt is not None:
        lean_receipt = verify_lean_file(lean_bin, lean_file, out_lean_receipt)

    # Gate G0: Strict custody, seal & split disjointness audit
    confirm_artifacts = sorted(p.name for p in captures_dir.glob("confirm*"))
    assert not confirm_artifacts, f"SEAL VIOLATION: confirmation artifacts detected: {confirm_artifacts}"

    split_data: dict[str, dict[str, Any]] = {}
    split_hashes: dict[str, dict[str, str]] = {}
    for sname in ("cal_96", "dev_seen_72", "dev_unseen_72"):
        act_path = captures_dir / f"{sname}_activations.npz"
        rec_path = captures_dir / f"{sname}_records.jsonl"
        t_io0 = time.perf_counter()
        act = load_npz(act_path)
        io_ms = (time.perf_counter() - t_io0) * 1000.0
        recs = load_jsonl(rec_path)
        y_err = np.array([int(r["verification"]["behavioral_error"]) for r in recs], dtype=np.int64)
        domains = np.array([str(r["domain"]) for r in recs])
        root_ids = [str(r["root_id"]) for r in recs]
        split_data[sname] = {
            "act": act,
            "recs": recs,
            "y_err": y_err,
            "domains": domains,
            "root_ids": root_ids,
            "io_ms": io_ms,
        }
        split_hashes[sname] = {
            "activations_npz_sha256": sha256_file(act_path),
            "records_jsonl_sha256": sha256_file(rec_path),
        }

    all_rids = [rid for s in split_data.values() for rid in s["root_ids"]]
    assert len(all_rids) == len(set(all_rids)) == 240, "Split disjointness violation!"

    preflight_blob_sha1 = git_blob_sha1_lf(evalmath_preflight_py)
    preflight_file_sha256 = sha256_file(evalmath_preflight_py)

    # Verify finite-dimensional numerical counterexamples matching Lean theorems
    ce_report = verify_numerical_counterexamples()

    # Extract true-order features (fit strictly on cal_96; zero-refit on dev splits)
    cal_act = split_data["cal_96"]["act"]
    y_cal = split_data["cal_96"]["y_err"]
    eval_acts = {
        "dev_seen_72": split_data["dev_seen_72"]["act"],
        "dev_unseen_72": split_data["dev_unseen_72"]["act"],
    }

    t_feat0 = time.perf_counter()
    ta_feats, metric_diag = build_transition_algebra_features(cal_act, y_cal, eval_acts)
    ta_feat_ms_total = (time.perf_counter() - t_feat0) * 1000.0
    ta_feat_ms_per_root = ta_feat_ms_total / 240.0

    t_raw0 = time.perf_counter()
    raw_euc = {s: _extract_raw_euclidean_features(split_data[s]["act"]) for s in ("cal_96", "dev_seen_72", "dev_unseen_72")}
    raw_feat_ms_per_root = ((time.perf_counter() - t_raw0) * 1000.0) / 240.0

    outconf = {s: _extract_outconf_features(split_data[s]["recs"]) for s in ("cal_96", "dev_seen_72", "dev_unseen_72")}

    # Assemble feature blocks for the 6 direct (non-shuffled) arms
    def make_blocks(ta_d: dict[str, dict[str, np.ndarray]]) -> dict[str, dict[str, np.ndarray]]:
        out: dict[str, dict[str, np.ndarray]] = {}
        for s in ("cal_96", "dev_seen_72", "dev_unseen_72"):
            Xs = ta_d[s]["X_static"]
            Xd = ta_d[s]["X_transition_delta"]
            Xc = ta_d[s]["X_commutation_residual"]
            Xo = outconf[s]
            out[s] = {
                "ctrl_static_only": Xs,
                "arm_transition_algebra": np.column_stack([Xs, Xd]),
                "ctrl_output_confidence": Xo,
                "arm_transition_plus_outconf": np.column_stack([Xo, Xs, Xd]),
                "arm_calibrated_commutation": Xc,
                "ctrl_raw_euclidean_contraction": raw_euc[s],
            }
        return out

    blocks = make_blocks(ta_feats)

    direct_arm_names = [
        "ctrl_static_only",
        "arm_transition_algebra",
        "ctrl_output_confidence",
        "arm_transition_plus_outconf",
        "arm_calibrated_commutation",
        "ctrl_raw_euclidean_contraction",
    ]
    uses_internal = {
        "ctrl_static_only": True,
        "arm_transition_algebra": True,
        "ctrl_shuffled_visit_refit": True,
        "ctrl_output_confidence": False,
        "arm_transition_plus_outconf": True,
        "arm_calibrated_commutation": True,
        "ctrl_raw_euclidean_contraction": True,
    }

    cpu_io_per_root_ms = (split_data["dev_seen_72"]["io_ms"] + split_data["dev_unseen_72"]["io_ms"]) / 144.0

    arm_models: dict[str, tuple[Any, np.ndarray, np.ndarray]] = {}
    arm_preds: dict[str, dict[str, np.ndarray]] = {"dev_seen_72": {}, "dev_unseen_72": {}}
    arm_costs: dict[str, dict[str, Any]] = {}

    for aname in direct_arm_names:
        t0 = time.perf_counter()
        clf, mu, sd, best_lam = fit_logreg_cv(blocks["cal_96"][aname], y_cal)
        fit_ms = (time.perf_counter() - t0) * 1000.0
        t_inf0 = time.perf_counter()
        for _ in range(50):
            p_ds = predict_err_prob(clf, mu, sd, blocks["dev_seen_72"][aname])
            p_du = predict_err_prob(clf, mu, sd, blocks["dev_unseen_72"][aname])
        inf_ms = ((time.perf_counter() - t_inf0) * 1000.0) / (50.0 * 144.0)

        arm_models[aname] = (clf, mu, sd)
        arm_preds["dev_seen_72"][aname] = p_ds
        arm_preds["dev_unseen_72"][aname] = p_du

        if aname == "ctrl_output_confidence":
            total_cpu_ms = inf_ms + 0.005
        elif aname == "ctrl_raw_euclidean_contraction":
            total_cpu_ms = inf_ms + cpu_io_per_root_ms + raw_feat_ms_per_root
        else:
            total_cpu_ms = inf_ms + cpu_io_per_root_ms + ta_feat_ms_per_root

        arm_costs[aname] = {
            "cold_fit_cpu_ms": round(fit_ms, 4),
            "scoring_only_ms_per_root": round(inf_ms, 6),
            "complete_cpu_measurement_ms_per_root": round(total_cpu_ms, 6),
            "requires_internal_activations": uses_internal[aname],
            "param_count": int(blocks["cal_96"][aname].shape[1] + 1),
            "selected_l2_lambda": float(best_lam),
        }

    # -----------------------------------------------------------------------
    # BPD SUB-06: 16 Independently-Refitted Shuffled-Visit Controls & Shams
    # -----------------------------------------------------------------------
    shuf_cfg = prereg["feature_and_model_contract"]["shuffled_visit_control_spec"]
    n_draws = int(shuf_cfg["n_draws"])
    perms_cal = make_nonidentity_visit_perms(96, n_draws, int(shuf_cfg["seeds"]["cal_96"]))
    perms_ds = make_nonidentity_visit_perms(72, n_draws, int(shuf_cfg["seeds"]["dev_seen_72"]))
    perms_du = make_nonidentity_visit_perms(72, n_draws, int(shuf_cfg["seeds"]["dev_unseen_72"]))

    y_ds = split_data["dev_seen_72"]["y_err"]
    y_du = split_data["dev_unseen_72"]["y_err"]
    brier_static_ds = (arm_preds["dev_seen_72"]["ctrl_static_only"] - y_ds) ** 2
    brier_static_du = (arm_preds["dev_unseen_72"]["ctrl_static_only"] - y_du) ** 2
    brier_out_ds = (arm_preds["dev_seen_72"]["ctrl_output_confidence"] - y_ds) ** 2
    brier_out_du = (arm_preds["dev_unseen_72"]["ctrl_output_confidence"] - y_du) ** 2
    brier_raw_ds = (arm_preds["dev_seen_72"]["ctrl_raw_euclidean_contraction"] - y_ds) ** 2
    brier_raw_du = (arm_preds["dev_unseen_72"]["ctrl_raw_euclidean_contraction"] - y_du) ** 2

    shuf_refit_ta_ds: list[np.ndarray] = []
    shuf_refit_ta_du: list[np.ndarray] = []
    shuf_postfit_ta_ds: list[np.ndarray] = []
    shuf_postfit_ta_du: list[np.ndarray] = []

    sham_h1_ds: list[np.ndarray] = []
    sham_h1_du: list[np.ndarray] = []
    sham_h3_ds: list[np.ndarray] = []
    sham_h3_du: list[np.ndarray] = []
    sham_h4_ds: list[np.ndarray] = []
    sham_h4_du: list[np.ndarray] = []

    clf_ta, mu_ta, sd_ta = arm_models["arm_transition_algebra"]
    t_shuf0 = time.perf_counter()

    for d_i in range(n_draws):
        ta_s, _ = build_transition_algebra_features(
            cal_act,
            y_cal,
            eval_acts,
            perm_cal=perms_cal[d_i],
            perm_eval={"dev_seen_72": perms_ds[d_i], "dev_unseen_72": perms_du[d_i]},
        )

        # (a) Secondary diagnostic ONLY: post-fit frozen weights evaluated on visit-permuted dev
        X_ds_ta_s = np.column_stack([ta_s["dev_seen_72"]["X_static"], ta_s["dev_seen_72"]["X_transition_delta"]])
        X_du_ta_s = np.column_stack([ta_s["dev_unseen_72"]["X_static"], ta_s["dev_unseen_72"]["X_transition_delta"]])
        shuf_postfit_ta_ds.append(predict_err_prob(clf_ta, mu_ta, sd_ta, X_ds_ta_s))
        shuf_postfit_ta_du.append(predict_err_prob(clf_ta, mu_ta, sd_ta, X_du_ta_s))

        # (b) Preregistered BPD SUB-06 independently-refitted shuffled-visit transition-algebra control (H2)
        X_cal_ta_s = np.column_stack([ta_s["cal_96"]["X_static"], ta_s["cal_96"]["X_transition_delta"]])
        c_ta_s, m_ta_s, s_ta_s, _ = fit_logreg_cv(X_cal_ta_s, y_cal)
        p_ta_s_ds = predict_err_prob(c_ta_s, m_ta_s, s_ta_s, X_ds_ta_s)
        p_ta_s_du = predict_err_prob(c_ta_s, m_ta_s, s_ta_s, X_du_ta_s)
        shuf_refit_ta_ds.append(p_ta_s_ds)
        shuf_refit_ta_du.append(p_ta_s_du)

        # (c) Matched H1 sham: real X_static + visit-permuted X_transition_delta (refitted on cal_96)
        X_cal_h1_s = np.column_stack([ta_feats["cal_96"]["X_static"], ta_s["cal_96"]["X_transition_delta"]])
        X_ds_h1_s = np.column_stack([ta_feats["dev_seen_72"]["X_static"], ta_s["dev_seen_72"]["X_transition_delta"]])
        X_du_h1_s = np.column_stack([ta_feats["dev_unseen_72"]["X_static"], ta_s["dev_unseen_72"]["X_transition_delta"]])
        c_h1, m_h1, s_h1, _ = fit_logreg_cv(X_cal_h1_s, y_cal)
        p_h1_ds = predict_err_prob(c_h1, m_h1, s_h1, X_ds_h1_s)
        p_h1_du = predict_err_prob(c_h1, m_h1, s_h1, X_du_h1_s)
        sham_h1_ds.append(brier_static_ds - (p_h1_ds - y_ds) ** 2)
        sham_h1_du.append(brier_static_du - (p_h1_du - y_du) ** 2)

        # (d) Matched H3 sham: real outconf + visit-permuted transition-algebra (refitted on cal_96)
        X_cal_h3_s = np.column_stack([outconf["cal_96"], X_cal_ta_s])
        X_ds_h3_s = np.column_stack([outconf["dev_seen_72"], X_ds_ta_s])
        X_du_h3_s = np.column_stack([outconf["dev_unseen_72"], X_du_ta_s])
        c_h3, m_h3, s_h3, _ = fit_logreg_cv(X_cal_h3_s, y_cal)
        p_h3_ds = predict_err_prob(c_h3, m_h3, s_h3, X_ds_h3_s)
        p_h3_du = predict_err_prob(c_h3, m_h3, s_h3, X_du_h3_s)
        sham_h3_ds.append(brier_out_ds - (p_h3_ds - y_ds) ** 2)
        sham_h3_du.append(brier_out_du - (p_h3_du - y_du) ** 2)

        # (e) Matched H4 sham: visit-permuted calibrated commutation residual (refitted on cal_96)
        c_h4, m_h4, s_h4, _ = fit_logreg_cv(ta_s["cal_96"]["X_commutation_residual"], y_cal)
        p_h4_ds = predict_err_prob(c_h4, m_h4, s_h4, ta_s["dev_seen_72"]["X_commutation_residual"])
        p_h4_du = predict_err_prob(c_h4, m_h4, s_h4, ta_s["dev_unseen_72"]["X_commutation_residual"])
        sham_h4_ds.append(brier_raw_ds - (p_h4_ds - y_ds) ** 2)
        sham_h4_du.append(brier_raw_du - (p_h4_du - y_du) ** 2)

    shuf_wall_ms = (time.perf_counter() - t_shuf0) * 1000.0

    # Ensemble mean probability across the 16 refitted shuffled-visit draws for the control arm
    p_shuf_refit_ds = np.mean(np.stack(shuf_refit_ta_ds, axis=0), axis=0)
    p_shuf_refit_du = np.mean(np.stack(shuf_refit_ta_du, axis=0), axis=0)
    arm_preds["dev_seen_72"]["ctrl_shuffled_visit_refit"] = p_shuf_refit_ds
    arm_preds["dev_unseen_72"]["ctrl_shuffled_visit_refit"] = p_shuf_refit_du
    arm_costs["ctrl_shuffled_visit_refit"] = {
        "cold_fit_cpu_ms": round(shuf_wall_ms / float(n_draws), 4),
        "scoring_only_ms_per_root": arm_costs["arm_transition_algebra"]["scoring_only_ms_per_root"],
        "complete_cpu_measurement_ms_per_root": arm_costs["arm_transition_algebra"]["complete_cpu_measurement_ms_per_root"],
        "requires_internal_activations": True,
        "param_count": arm_costs["arm_transition_algebra"]["param_count"],
        "n_independent_refit_draws": n_draws,
    }

    # Matched H2 leave-one-out symmetry shams among the 16 independently-refitted shuffled-visit draws
    def make_loo_symmetry_shams(draws: list[np.ndarray], y_vec: np.ndarray) -> list[np.ndarray]:
        arr = np.stack(draws, axis=0)  # [16, N]
        m_d = arr.shape[0]
        shams = []
        for d in range(m_d):
            loo_mean = (arr.sum(axis=0) - arr[d]) / float(m_d - 1)
            shams.append(((loo_mean - y_vec) ** 2) - ((arr[d] - y_vec) ** 2))
        return shams

    sham_h2_ds = make_loo_symmetry_shams(shuf_refit_ta_ds, y_ds)
    sham_h2_du = make_loo_symmetry_shams(shuf_refit_ta_du, y_du)

    # Secondary diagnostic: post-fit frozen permutation mean
    diag_postfit_preds = {
        "dev_seen_72": np.mean(np.stack(shuf_postfit_ta_ds, axis=0), axis=0),
        "dev_unseen_72": np.mean(np.stack(shuf_postfit_ta_du, axis=0), axis=0),
    }

    # -----------------------------------------------------------------------
    # Evaluate all arms, all 4 preregistered contrasts, EvalMath preflights, & MAM-02
    # -----------------------------------------------------------------------
    n_boot = int(prereg["statistical_and_uncertainty_protocol"]["bootstrap_resamples"])
    boot_seed = int(prereg["statistical_and_uncertainty_protocol"]["bootstrap_seed"])
    em_spec = prereg["statistical_and_uncertainty_protocol"]["evalmath_preflight_spec"]

    all_arm_names = direct_arm_names + ["ctrl_shuffled_visit_refit"]
    arm_eval_public: dict[str, dict[str, Any]] = {"dev_seen_72": {}, "dev_unseen_72": {}}
    arm_eval_internal: dict[str, dict[str, Any]] = {"dev_seen_72": {}, "dev_unseen_72": {}}
    postfit_diag_public: dict[str, Any] = {}

    for sname in ("dev_seen_72", "dev_unseen_72"):
        yv = split_data[sname]["y_err"]
        doms = split_data[sname]["domains"]
        for idx, aname in enumerate(all_arm_names):
            res = evaluate_arm_metrics(yv, arm_preds[sname][aname], doms, n_boot=n_boot, seed=boot_seed + idx * 31)
            arm_eval_internal[sname][aname] = res
            arm_eval_public[sname][aname] = {k: v for k, v in res.items() if not k.startswith("_")}
            arm_eval_public[sname][aname]["cost"] = arm_costs[aname]
        pf_res = evaluate_arm_metrics(yv, diag_postfit_preds[sname], doms, n_boot=n_boot, seed=boot_seed + 999)
        postfit_diag_public[sname] = {k: v for k, v in pf_res.items() if not k.startswith("_")}

    # Preregistered hypotheses H1..H4 + Holm-Bonferroni per split + Official EvalMath preflight.py
    hyp_defs = [
        ("H1", "transition_algebra_vs_static_only", "arm_transition_algebra", "ctrl_static_only",
         {"dev_seen_72": sham_h1_ds, "dev_unseen_72": sham_h1_du}),
        ("H2", "transition_algebra_vs_shuffled_visit_refit", "arm_transition_algebra", "ctrl_shuffled_visit_refit",
         {"dev_seen_72": sham_h2_ds, "dev_unseen_72": sham_h2_du}),
        ("H3", "transition_plus_outconf_vs_output_confidence", "arm_transition_plus_outconf", "ctrl_output_confidence",
         {"dev_seen_72": sham_h3_ds, "dev_unseen_72": sham_h3_du}),
        ("H4", "calibrated_commutation_vs_raw_euclidean_contraction", "arm_calibrated_commutation", "ctrl_raw_euclidean_contraction",
         {"dev_seen_72": sham_h4_ds, "dev_unseen_72": sham_h4_du}),
    ]

    contrasts_by_split: dict[str, dict[str, Any]] = {"dev_seen_72": {}, "dev_unseen_72": {}}
    evalmath_summary: dict[str, Any] = {}

    for sname in ("dev_seen_72", "dev_unseen_72"):
        doms = split_data[sname]["domains"]
        rids = split_data[sname]["root_ids"]
        raw_ps: list[float] = []
        ordered_hids: list[str] = []

        for h_idx, (hid, hname, treat, ctrl, sham_map) in enumerate(hyp_defs):
            t_vec = arm_eval_internal[sname][treat]["_per_root_one_minus_brier"]
            c_vec = arm_eval_internal[sname][ctrl]["_per_root_one_minus_brier"]
            c_sum = summarize_paired_contrast(
                hid, hname, t_vec, c_vec, doms, n_boot=n_boot, seed=boot_seed + h_idx * 53 + (0 if sname == "dev_seen_72" else 500)
            )
            contrasts_by_split[sname][hid] = c_sum
            raw_ps.append(float(c_sum["two_sided_sign_p"]))
            ordered_hids.append(hid)

            # Run official frozen EvalMath preflight.py --strict --report
            exp_id = f"NK-GDL-01__{sname}__{hid}_{hname}"
            stem = f"{sname}__{hid}_{hname}"
            in_json = out_evalmath_dir / f"{stem}_input.json"
            rep_json = out_evalmath_dir / f"{stem}_preflight.json"
            rep = run_evalmath_preflight(
                evalmath_preflight_py=evalmath_preflight_py,
                experiment_id=exp_id,
                unit_ids=rids,
                paired_effects=(t_vec - c_vec),
                sham_draws_by_root=sham_map[sname],
                spec_cfg=em_spec,
                out_input_json=in_json,
                out_report_json=rep_json,
            )
            evalmath_summary[stem] = {
                "split": sname,
                "hypothesis_id": hid,
                "contrast": hname,
                "input_artifact": f"receipts/evalmath/{stem}_input.json",
                "preflight_artifact": f"receipts/evalmath/{stem}_preflight.json",
                "strict_exit_code": int(rep["_strict_exit_code"]),
                "statistical_gate": rep["statistical_gate"],
                "verdict": rep["verdict"],
                "pilot_observation": rep["pilot_observation"],
                "compute_allocation_verdict": rep["compute_allocation_verdict"],
                "confirmation_authorized": bool(rep["confirmation_authorized"]),
                "mean_pilot_effect": round(float(rep["mean_pilot_effect"]), 6),
                "pilot_world_sigma": round(float(rep["pilot_world_sigma"]), 6) if rep["pilot_world_sigma"] is not None else None,
                "upper_sham_quantile": round(float(rep["upper_sham_quantile"]), 6) if rep["upper_sham_quantile"] is not None else None,
                "mechanistic_variation_floor": round(float(rep["mechanistic_variation_floor"]), 6),
                "approx_worlds_for_80pct_power": rep["approx_worlds_for_80pct_power"],
                "reasons": rep["reasons"],
            }

        holm_ps = holm_bonferroni(raw_ps)
        for hid, hp in zip(ordered_hids, holm_ps):
            contrasts_by_split[sname][hid]["holm_bonferroni_sign_p"] = round(float(hp), 6)

    # MAM-02 3D Pareto frontier (1-Brier, 1-false-consistency, -cpu_ms)
    mam02_frontiers: dict[str, Any] = {}
    for s_idx, sname in enumerate(("dev_seen_72", "dev_unseen_72")):
        cands: dict[str, dict[str, Any]] = {}
        for aname in all_arm_names:
            ev = arm_eval_internal[sname][aname]
            n_r = ev["n"]
            neg_cpu = np.full(n_r, -float(arm_costs[aname]["complete_cpu_measurement_ms_per_root"]), dtype=np.float64)
            F_mat = np.column_stack([
                ev["_per_root_one_minus_brier"],
                ev["_per_root_one_minus_false_consistency"],
                neg_cpu,
            ])
            cands[aname] = {"per_root_F": F_mat}
        mam02_frontiers[sname] = analyze_mam02_frontier(
            cands,
            coord_names=("one_minus_brier", "one_minus_false_consistency", "neg_cpu_ms"),
            alpha=float(prereg["statistical_and_uncertainty_protocol"]["mam02_frontier_spec"]["alpha_family"]),
            n_boot=int(prereg["statistical_and_uncertainty_protocol"]["mam02_frontier_spec"]["bootstrap_resamples"]),
            seed=boot_seed + 1000 + s_idx * 100,
        )

    # -----------------------------------------------------------------------
    # Non-Compensatory G0-G4 Stopping Gate Evaluation (Matching Lean Theorem 8)
    # -----------------------------------------------------------------------
    g0_pass = (len(confirm_artifacts) == 0) and (len(all_rids) == 240)
    g1_pass = bool(ce_report["all_passed"]) and all(
        d["explained_variance_ratio"] > 0.20 and d["condition_number"] < 1e4
        for d in metric_diag.values()
    ) and (lean_receipt is None or bool(lean_receipt["sorry_free_verified"]))

    def _h_positive_holm(sname: str, hid: str) -> bool:
        c = contrasts_by_split[sname][hid]
        return float(c["paired_brier_diff_ctrl_minus_treat"]) > 0.0 and float(c["holm_bonferroni_sign_p"]) < 0.05

    g2_pass = all(_h_positive_holm(s, h) for s in ("dev_seen_72", "dev_unseen_72") for h in ("H1", "H2"))

    def _g3_split_pass(sname: str) -> bool:
        h3 = contrasts_by_split[sname]["H3"]
        arm_m = arm_eval_public[sname]["arm_transition_plus_outconf"]
        ctrl_m = arm_eval_public[sname]["ctrl_output_confidence"]
        ci_lo_pos = float(h3["bootstrap_95_ci"][0]) > 0.0
        ece_ok = float(arm_m["ece_10bin"]) <= 0.15
        fcr_ok = float(arm_m["false_consistency"]["p50_unconditional_accepted_wrong_rate"]) <= float(
            ctrl_m["false_consistency"]["p50_unconditional_accepted_wrong_rate"]
        ) + 1e-12
        dom_diffs = [float(h3["within_domain"][d]["mean_diff"]) for d in DOMAINS if d in h3["within_domain"]]
        not_all_neg = any(v > 0.0 for v in dom_diffs)
        return ci_lo_pos and ece_ok and fcr_ok and not_all_neg

    g3_pass = _g3_split_pass("dev_seen_72") and _g3_split_pass("dev_unseen_72")

    g4_pass = all(
        evalmath_summary[f"{s}__{hid}_{hname}"]["strict_exit_code"] == 0
        and evalmath_summary[f"{s}__{hid}_{hname}"]["statistical_gate"] == "READY_FOR_REVIEW"
        for s in ("dev_seen_72", "dev_unseen_72")
        for hid, hname, _, _, _ in hyp_defs[:3]
    )

    all_gates_pass = g0_pass and g1_pass and g2_pass and g3_pass and g4_pass
    verdict = "READY_FOR_CONFIRMATION_REVIEW" if all_gates_pass else "HOLD_DEV_BLOCKED"

    # Build clean, path-scrubbed protocol receipt
    receipt = {
        "schema": "NK-GDL-01-EVALMATH-PROTOCOL-RECEIPT/v1",
        "experiment_id": prereg["experiment_id"],
        "preregistration_sha256": prereg_sha256,
        "locked_before_evalmath": True,
        "compute_audit": {
            "gpu_vram_allocated_mib": 0,
            "new_training_performed": False,
            "steering_performed": False,
            "total_cpu_wall_seconds": round(time.perf_counter() - t_start, 3),
        },
        "provenance_and_custody": {
            "evalmath_preflight_git_blob_sha1": preflight_blob_sha1,
            "evalmath_preflight_file_sha256": preflight_file_sha256,
            "authorized_splits_sha256": split_hashes,
            "unique_authorized_roots": len(all_rids),
            "confirmation_capture_files_found": len(confirm_artifacts),
            "sealed_reserves_status": {
                "confirm_seen_72": "SEALED_UNTOUCHED",
                "confirm_unseen_72": "SEALED_UNTOUCHED",
                "blc17_72_world_reserve": "SEALED_UNTOUCHED",
                "gauge05_conf_split_sealed": "SEALED_UNTOUCHED",
            },
        },
        "lean_verification_summary": (
            {
                "exit_code": lean_receipt["exit_code"],
                "sorry_free_verified": lean_receipt["sorry_free_verified"],
                "theorem_count": lean_receipt["theorem_count"],
                "source_sha256": lean_receipt["source_sha256"],
            }
            if lean_receipt is not None
            else None
        ),
        "calibrated_metric_diagnostics_cal_96": metric_diag,
        "numerical_counterexamples": ce_report,
        "arm_evaluations": arm_eval_public,
        "secondary_diagnostic_postfit_frozen_shuffle": postfit_diag_public,
        "preregistered_contrasts": contrasts_by_split,
        "evalmath_preflight_summary": evalmath_summary,
        "mam02_3d_frontiers": mam02_frontiers,
        "non_compensatory_stopping_gates": {
            "G0_custody_and_seal": g0_pass,
            "G1_layer1_coordinate_geometry": g1_pass,
            "G2_layer2_dynamical_structure": g2_pass,
            "G3_layer3_semantic_and_calibration": g3_pass,
            "G4_evalmath_statistical_gate": g4_pass,
            "overall_verdict": verdict,
            "confirmation_authorized": False,
            "confirmation_splits_opened": False,
        },
    }

    out_receipt_path.parent.mkdir(parents=True, exist_ok=True)
    out_receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--captures-dir", type=Path, required=True, help="Directory holding authorized cal_96/dev_* captures.")
    p.add_argument("--evalmath-preflight", type=Path, required=True, help="Path to frozen upstream EvalMath preflight.py.")
    p.add_argument("--preregistration", type=Path, default=root / "PREREGISTRATION.json")
    p.add_argument("--out-receipt", type=Path, default=root / "receipts" / "evalmath_protocol_receipt.json")
    p.add_argument("--out-evalmath-dir", type=Path, default=root / "receipts" / "evalmath")
    p.add_argument("--lean-bin", type=Path, default=None, help="Optional Lean 4.35.0 binary for kernel verification.")
    p.add_argument("--lean-file", type=Path, default=root / "lean" / "NkGdl01" / "TransitionAlgebra.lean")
    p.add_argument("--out-lean-receipt", type=Path, default=root / "receipts" / "lean_verification.json")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    receipt = run_protocol(
        captures_dir=args.captures_dir,
        evalmath_preflight_py=args.evalmath_preflight,
        preregistration_path=args.preregistration,
        out_receipt_path=args.out_receipt,
        out_evalmath_dir=args.out_evalmath_dir,
        lean_bin=args.lean_bin,
        lean_file=args.lean_file,
        out_lean_receipt=args.out_lean_receipt,
    )
    gates = receipt["non_compensatory_stopping_gates"]
    print(
        f"NK-GDL-01 EvalMath Protocol COMPLETE | verdict={gates['overall_verdict']} | "
        f"G0={gates['G0_custody_and_seal']} G1={gates['G1_layer1_coordinate_geometry']} "
        f"G2={gates['G2_layer2_dynamical_structure']} G3={gates['G3_layer3_semantic_and_calibration']} "
        f"G4={gates['G4_evalmath_statistical_gate']} | wall={receipt['compute_audit']['total_cpu_wall_seconds']}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
