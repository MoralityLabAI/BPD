"""NK-GDL-02 Shared Core: 5-Level Lattice Cross-Tabulation, Partial Context-Indexed
Semantic Charts, Common-Outcome 2x2 Stratification, 4-Valued Atlas Classifier,
EvalMath Preflight Wrapper (bc45006d...), and MAM-02 3D Pareto Frontier.

Reusable CPU-only library imported by both Suite 1 (multi-arch NPU BLC-21)
and Suite 2 (Basil-1B BF16 authorized dev atlas + numerical counterexamples).
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import subprocess
import sys
import warnings
from fractions import Fraction
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy import stats
from scipy.stats._stats import _kendall_dis
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

EXPECTED_EVALMATH_PREFLIGHT_BLOB_SHA1 = "bc45006d675378ab963aae42dd3270939e25e150"
DEFAULT_BOOTSTRAP_RESAMPLES = 2000
DEFAULT_BOOTSTRAP_SEED = 20261226
DEFAULT_PERM_DRAWS = 1000
DEFAULT_REG_GRID = (0.1, 1.0, 10.0, 100.0)

NON_IDENTITY_S4_PERMS: tuple[tuple[int, int, int, int], ...] = tuple(
    p for p in itertools.permutations((0, 1, 2, 3)) if p != (0, 1, 2, 3)
)


# ---------------------------------------------------------------------------
# Integrity & Canonical LF I/O Helpers
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_blob_sha1_lf(path: Path) -> str:
    """Compute canonical LF-normalized git blob SHA-1."""
    raw = path.read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    header = f"blob {len(lf)}\0".encode("ascii")
    return hashlib.sha1(header + lf).hexdigest()


def write_json_lf(path: Path, payload: Any) -> None:
    """Write deterministic sorted JSON with canonical LF line endings."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    path.write_bytes(text.encode("utf-8"))


def make_nonidentity_visit_perms(n_roots: int, n_draws: int, seed: int) -> np.ndarray:
    """Return array of shape (n_draws, n_roots, 4) of non-identity S_4 permutations."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(NON_IDENTITY_S4_PERMS), size=(n_draws, n_roots))
    table = np.asarray(NON_IDENTITY_S4_PERMS, dtype=np.int64)
    return table[idx]


def _round_or_none(x: float | None, ndigits: int = 6) -> float | None:
    if x is None or not math.isfinite(float(x)):
        return None
    return round(float(x), ndigits)


# ---------------------------------------------------------------------------
# Statistical, Calibration & Uncertainty Helpers
# ---------------------------------------------------------------------------


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score 95% confidence interval for binomial proportion k / n."""
    if n <= 0:
        return (0.0, 1.0)
    p = float(k) / float(n)
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt(max(0.0, (p * (1.0 - p) + z2 / (4.0 * n)) / n))
    return (max(0.0, center - half), min(1.0, center + half))


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided Clopper-Pearson confidence interval for binomial proportion k / n."""
    if n <= 0:
        return (0.0, 1.0)
    lo = 0.0 if k <= 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k >= n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return (max(0.0, lo), min(1.0, hi))


def binary_auroc(y_true: Sequence[int] | np.ndarray, scores: Sequence[float] | np.ndarray) -> float | None:
    """Exact tie-aware Mann-Whitney binary AUROC; returns None if single-class."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = stats.rankdata(s, method="average")
    pos_sum = float(ranks[y == 1].sum())
    return float((pos_sum - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg))


def ece_10bin(
    y_true: Sequence[int] | np.ndarray,
    probs: Sequence[float] | np.ndarray,
    n_bins: int = 10,
) -> float:
    """Equal-width 10-bin Expected Calibration Error on [0, 1]."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    n = len(y)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for bi in range(n_bins):
        lo, hi = edges[bi], edges[bi + 1]
        mask = (p >= lo) & (p <= hi if bi == n_bins - 1 else p < hi)
        if mask.any():
            ece += (float(mask.sum()) / float(n)) * abs(float(p[mask].mean()) - float(y[mask].mean()))
    return float(ece)


def ece_10bin_with_bootstrap_ci(
    y_true: Sequence[int] | np.ndarray,
    probs: Sequence[float] | np.ndarray,
    *,
    n_boot: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    obs = ece_10bin(y, p)
    n = len(y)
    if n < 2:
        return {"ece_10bin": round(obs, 6), "bootstrap_95_ci": [round(obs, 6), round(obs, 6)]}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    # Vectorized 10-bin ECE across all bootstrap resamples
    y_b = y[idx]
    p_b = p[idx]
    edges = np.linspace(0.0, 1.0, 11)
    ece_b = np.zeros(n_boot, dtype=np.float64)
    for bi in range(10):
        lo, hi = edges[bi], edges[bi + 1]
        m = (p_b >= lo) & (p_b <= hi if bi == 9 else p_b < hi)
        cnt = m.sum(axis=1)
        nz = cnt > 0
        if np.any(nz):
            p_sum = (p_b * m).sum(axis=1)
            y_sum = (y_b * m).sum(axis=1)
            ece_b[nz] += np.abs(p_sum[nz] - y_sum[nz]) / float(n)
    lo_ci, hi_ci = np.quantile(ece_b, [0.025, 0.975])
    return {
        "ece_10bin": round(obs, 6),
        "bootstrap_95_ci": [round(float(lo_ci), 6), round(float(hi_ci), 6)],
    }


def calibration_slope_intercept(
    y_true: Sequence[int] | np.ndarray,
    probs: Sequence[float] | np.ndarray,
) -> tuple[float | None, float | None]:
    """Logistic calibration slope & intercept regressing y_true on logit(probs)."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    if len(y) < 3 or len(np.unique(y)) < 2:
        return (None, None)
    logits = np.log(p / (1.0 - p)).reshape(-1, 1)
    if float(np.std(logits)) < 1e-10:
        return (None, None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        clf = LogisticRegression(C=1e4, solver="lbfgs", max_iter=1000)
        clf.fit(logits, y)
    return (float(clf.coef_[0, 0]), float(clf.intercept_[0]))


def paired_bootstrap_ci(
    diffs: Sequence[float] | np.ndarray,
    *,
    n_boot: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    ci_level: float = 0.95,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> tuple[float, float]:
    """Deterministic paired root-bootstrap percentile confidence interval."""
    arr = np.asarray(diffs, dtype=np.float64)
    n = arr.shape[0]
    if n == 0:
        return (0.0, 0.0)
    if n == 1:
        v = float(arr[0])
        return (v, v)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    alpha = 1.0 - ci_level
    lo, hi = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return (float(lo), float(hi))


def two_sided_sign_p(
    diffs: Sequence[float] | np.ndarray,
    tol: float = 1e-12,
) -> tuple[int, int, int, float]:
    """Exact two-sided binomial sign test returning (wins, ties, losses, p_value)."""
    arr = [float(x) for x in diffs]
    wins = sum(1 for d in arr if d > tol)
    losses = sum(1 for d in arr if d < -tol)
    ties = len(arr) - wins - losses
    n = wins + losses
    if n == 0:
        return (wins, ties, losses, 1.0)
    k = min(wins, losses)
    tail = sum(math.comb(n, j) for j in range(k + 1)) / (2.0 ** n)
    return (wins, ties, losses, float(min(1.0, 2.0 * tail)))


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Step-down Holm-Bonferroni family-wise adjusted p-values."""
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: float(p_values[i]))
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(p_values[idx]) * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def summarize_paired_contrast(
    name: str,
    treatment_per_root: Sequence[float] | np.ndarray,
    control_per_root: Sequence[float] | np.ndarray,
    *,
    n_boot: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    a = np.asarray(treatment_per_root, dtype=np.float64)
    b = np.asarray(control_per_root, dtype=np.float64)
    diffs = a - b
    wins, ties, losses, sign_p = two_sided_sign_p(diffs)
    ci_lo, ci_hi = paired_bootstrap_ci(diffs, n_boot=n_boot, seed=seed)
    return {
        "contrast": name,
        "n_roots": int(len(diffs)),
        "treatment_mean": round(float(a.mean()), 6) if len(a) else 0.0,
        "control_mean": round(float(b.mean()), 6) if len(b) else 0.0,
        "mean_diff": round(float(diffs.mean()), 6) if len(diffs) else 0.0,
        "std_diff": round(float(diffs.std(ddof=1)) if len(diffs) >= 2 else 0.0, 6),
        "bootstrap_95_ci": [round(ci_lo, 6), round(ci_hi, 6)],
        "wins": int(wins),
        "ties": int(ties),
        "losses": int(losses),
        "two_sided_sign_p": round(float(sign_p), 6),
    }


# ---------------------------------------------------------------------------
# Deterministic Stratified CV L2 Logistic Regression
# ---------------------------------------------------------------------------


def _deterministic_stratified_folds(y: np.ndarray, n_folds: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic index-ordered stratified K-fold split (zero randomness)."""
    n = len(y)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    k_eff = min(n_folds, len(pos_idx), len(neg_idx))
    if k_eff < 2:
        # Fallback to interleaved non-stratified folds if one class has < 2 samples
        k_eff = min(n_folds, max(2, n))
        folds: list[list[int]] = [[] for _ in range(k_eff)]
        for i in range(n):
            folds[i % k_eff].append(i)
    else:
        folds = [[] for _ in range(k_eff)]
        for r, idx in enumerate(pos_idx):
            folds[r % k_eff].append(int(idx))
        for r, idx in enumerate(neg_idx):
            folds[r % k_eff].append(int(idx))
    all_idx = np.arange(n, dtype=np.int64)
    out: list[tuple[np.ndarray, np.ndarray]] = []
    for f in folds:
        va = np.asarray(sorted(f), dtype=np.int64)
        mask = np.ones(n, dtype=bool)
        mask[va] = False
        tr = all_idx[mask]
        out.append((tr, va))
    return out


def _standardize_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return mu, sd


def _standardize_apply(X: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return np.clip((X - mu) / sd, -8.0, 8.0)


def fit_l2_logreg_cv(
    X_cal: np.ndarray,
    y_cal: Sequence[int] | np.ndarray,
    *,
    reg_grid: Sequence[float] = DEFAULT_REG_GRID,
    n_folds: int = 4,
) -> dict[str, Any]:
    """Fit L2 LogisticRegression strictly on cal via deterministic stratified CV Brier."""
    X = np.asarray(X_cal, dtype=np.float64)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    y = np.asarray(y_cal, dtype=np.int64)
    n = len(y)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())

    if n == 0 or n_pos == 0 or n_neg == 0:
        const_p = float(np.clip(n_pos / max(n, 1), 1e-6, 1.0 - 1e-6)) if n > 0 else 0.5
        return {
            "degenerate_single_class": True,
            "const_prob": const_p,
            "best_lambda": None,
            "oof_probs": np.full(n, const_p, dtype=np.float64),
            "oof_brier": float(np.mean((const_p - y) ** 2)) if n > 0 else 0.25,
            "n_cal": int(n),
            "n_pos_cal": int(n_pos),
            "n_neg_cal": int(n_neg),
        }

    folds = _deterministic_stratified_folds(y, n_folds=n_folds)
    best_lam = float(reg_grid[0])
    best_loss = float("inf")
    best_oof = np.full(n, 0.5, dtype=np.float64)
    cv_briers: dict[str, float] = {}

    for lam in reg_grid:
        oof = np.full(n, 0.5, dtype=np.float64)
        for tr, va in folds:
            if len(np.unique(y[tr])) < 2:
                oof[va] = float(np.clip(y[tr].mean(), 1e-6, 1.0 - 1e-6))
                continue
            mu_f, sd_f = _standardize_fit(X[tr])
            X_tr_s = _standardize_apply(X[tr], mu_f, sd_f)
            X_va_s = _standardize_apply(X[va], mu_f, sd_f)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                clf = LogisticRegression(C=1.0 / float(lam), solver="lbfgs", max_iter=1000)
                clf.fit(X_tr_s, y[tr])
                oof[va] = clf.predict_proba(X_va_s)[:, 1]
        oof = np.clip(oof, 1e-6, 1.0 - 1e-6)
        brier = float(np.mean((oof - y) ** 2))
        cv_briers[str(lam)] = round(brier, 6)
        if brier < best_loss - 1e-12:
            best_loss = brier
            best_lam = float(lam)
            best_oof = oof.copy()

    mu_all, sd_all = _standardize_fit(X)
    X_all_s = _standardize_apply(X, mu_all, sd_all)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        clf_final = LogisticRegression(C=1.0 / best_lam, solver="lbfgs", max_iter=1000)
        clf_final.fit(X_all_s, y)

    return {
        "degenerate_single_class": False,
        "clf": clf_final,
        "mu": mu_all,
        "sd": sd_all,
        "best_lambda": best_lam,
        "cv_briers": cv_briers,
        "oof_probs": best_oof,
        "oof_brier": round(best_loss, 6),
        "n_cal": int(n),
        "n_pos_cal": int(n_pos),
        "n_neg_cal": int(n_neg),
        "n_folds_used": int(len(folds)),
    }


def predict_l2_logreg(model: dict[str, Any], X: np.ndarray) -> np.ndarray:
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim == 1:
        X_arr = X_arr.reshape(-1, 1)
    if model.get("degenerate_single_class", False):
        return np.full(X_arr.shape[0], float(model["const_prob"]), dtype=np.float64)
    Xs = _standardize_apply(X_arr, model["mu"], model["sd"])
    return np.clip(model["clf"].predict_proba(Xs)[:, 1], 1e-6, 1.0 - 1e-6)


# ---------------------------------------------------------------------------
# Level 1 & Level 2: Relational Geometry (Local k-NN & Global RDM)
# ---------------------------------------------------------------------------


def pairwise_euclidean_distances(Z: np.ndarray) -> np.ndarray:
    """Exact symmetric Euclidean pairwise distance matrix with zero diagonal."""
    X = np.asarray(Z, dtype=np.float64)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    sq = np.sum(X * X, axis=1, keepdims=True)
    d2 = np.maximum(sq + sq.T - 2.0 * (X @ X.T), 0.0)
    D = np.sqrt(d2)
    np.fill_diagonal(D, 0.0)
    return 0.5 * (D + D.T)


def _knn_adjacency(D: np.ndarray, k: int) -> tuple[np.ndarray, int]:
    """Deterministic k-nearest-neighbor boolean adjacency matrix (excluding self)."""
    n = D.shape[0]
    k_eff = min(int(k), max(0, n - 1))
    A = np.zeros((n, n), dtype=np.bool_)
    if k_eff <= 0:
        return A, 0
    Dm = np.asarray(D, dtype=np.float64).copy()
    np.fill_diagonal(Dm, np.inf)
    order = np.argsort(Dm, axis=1, kind="mergesort")
    nbrs = order[:, :k_eff]
    rows = np.arange(n)[:, None]
    A[rows, nbrs] = True
    return A, k_eff


def mutual_knn_overlap(D1: np.ndarray, D2: np.ndarray, k: int) -> float | None:
    """Mean per-point fractional overlap of k-nearest neighbors between D1 and D2."""
    D1a = np.asarray(D1, dtype=np.float64)
    D2a = np.asarray(D2, dtype=np.float64)
    n = D1a.shape[0]
    if n < 2 or D2a.shape != (n, n):
        return None
    k_eff = min(int(k), n - 1)
    if k_eff <= 0:
        return None
    A1, _ = _knn_adjacency(D1a, k_eff)
    A2, _ = _knn_adjacency(D2a, k_eff)
    return float((A1 & A2).sum() / float(n * k_eff))


def mutual_knn_with_perm_null(
    D1: np.ndarray,
    D2: np.ndarray,
    k: int,
    *,
    n_perm: int = DEFAULT_PERM_DRAWS,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Mutual k-NN overlap with aligned-root permutation null p-value & 95th percentile."""
    D1a = np.asarray(D1, dtype=np.float64)
    D2a = np.asarray(D2, dtype=np.float64)
    n = D1a.shape[0]
    if n < 3 or D2a.shape != (n, n):
        return {
            "k_requested": int(k),
            "k_effective": 0,
            "n": int(n),
            "overlap": None,
            "null_mean": None,
            "null_p95": None,
            "perm_p_value": None,
        }
    k_eff = min(int(k), n - 1)
    A1, _ = _knn_adjacency(D1a, k_eff)
    A2, _ = _knn_adjacency(D2a, k_eff)
    denom = float(n * k_eff)
    obs = float((A1 & A2).sum() / denom)

    rng = np.random.default_rng(seed)
    null_vals = np.empty(n_perm, dtype=np.float64)
    for t in range(n_perm):
        p = rng.permutation(n)
        # Equivalent to recomputing k-NN on D2[p][:, p] (exact for tie-free distances)
        A2_p = A2[p][:, p]
        null_vals[t] = float((A1 & A2_p).sum() / denom)

    p95 = float(np.quantile(null_vals, 0.95))
    pval = float((1 + int((null_vals >= obs - 1e-12).sum())) / float(n_perm + 1))
    return {
        "k_requested": int(k),
        "k_effective": int(k_eff),
        "n": int(n),
        "overlap": round(obs, 6),
        "null_mean": round(float(null_vals.mean()), 6),
        "null_p95": round(p95, 6),
        "perm_p_value": round(pval, 6),
    }


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    xc = x - x.mean()
    yc = y - y.mean()
    nx = float(np.linalg.norm(xc))
    ny = float(np.linalg.norm(yc))
    if nx < 1e-12 or ny < 1e-12:
        return 0.0
    return float(np.clip(np.dot(xc, yc) / (nx * ny), -1.0, 1.0))


def rdm_spearman_kendall(D1: np.ndarray, D2: np.ndarray) -> dict[str, Any]:
    """Upper-triangle RDM Spearman rho and Kendall tau between D1 and D2."""
    D1a = np.asarray(D1, dtype=np.float64)
    D2a = np.asarray(D2, dtype=np.float64)
    n = D1a.shape[0]
    if n < 3 or D2a.shape != (n, n):
        return {"n": int(n), "n_pairs": 0, "spearman_rho": None, "kendall_tau": None}
    iu = np.triu_indices(n, k=1)
    v1 = D1a[iu]
    v2 = D2a[iu]
    if float(np.std(v1)) < 1e-12 or float(np.std(v2)) < 1e-12:
        rho, tau = 0.0, 0.0
    else:
        r_res = stats.spearmanr(v1, v2)
        t_res = stats.kendalltau(v1, v2)
        rho = float(r_res.statistic) if math.isfinite(float(r_res.statistic)) else 0.0
        tau = float(t_res.statistic) if math.isfinite(float(t_res.statistic)) else 0.0
    return {
        "n": int(n),
        "n_pairs": int(len(v1)),
        "spearman_rho": round(rho, 6),
        "kendall_tau": round(tau, 6),
    }


def _fast_kendall_tau_b_int(
    x: np.ndarray,
    y: np.ndarray,
    *,
    y_stride: int,
    already_lexsorted: bool = False,
    xt_pre: int | None = None,
    yt_pre: int | None = None,
) -> float:
    """Safe exact Kendall tau-b via SciPy's C-level implementation (zero raw _kendall_dis UB)."""
    if int(x.size) < 2:
        return 0.0
    val = stats.kendalltau(x, y, variant="b", nan_policy="omit").statistic
    return 0.0 if (val is None or np.isnan(val)) else float(val)


def rdm_spearman_kendall_with_ci_and_perm(
    D1: np.ndarray,
    D2: np.ndarray,
    *,
    n_boot: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    n_perm: int = DEFAULT_PERM_DRAWS,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """RDM Spearman rho & Kendall tau with root-cluster bootstrap 95% CI & Mantel perm p-value."""
    D1a = np.asarray(D1, dtype=np.float64)
    D2a = np.asarray(D2, dtype=np.float64)
    n = D1a.shape[0]
    base = rdm_spearman_kendall(D1a, D2a)
    if base["spearman_rho"] is None or n < 4:
        return {
            **base,
            "spearman_rho_ci_95": [None, None],
            "kendall_tau_ci_95": [None, None],
            "perm_p_spearman": None,
            "perm_p_kendall": None,
        }

    iu = np.triu_indices(n, k=1)
    v1 = D1a[iu]
    v2 = D2a[iu]
    m_pairs = len(v1)
    obs_rho = float(base["spearman_rho"])
    obs_tau = float(base["kendall_tau"])

    # Precompute average ranks for fast exact Mantel Spearman & dense integer ranks for Kendall tau-b
    r1 = stats.rankdata(v1, method="average")
    r2 = stats.rankdata(v2, method="average")
    r1c = r1 - r1.mean()
    r1n = float(np.linalg.norm(r1c))
    r2c = r2 - r2.mean()
    r2n = float(np.linalg.norm(r2c))
    denom_r = r1n * r2n

    _, r1_dense = np.unique(v1, return_inverse=True)
    _, r2_dense = np.unique(v2, return_inverse=True)
    r1_dense = r1_dense.astype(np.intp)
    r2_dense = r2_dense.astype(np.intp)
    y_stride = int(r2_dense.max()) + 1 if m_pairs > 0 else 1

    # Symmetric rank matrices for O(1) permutation/bootstrap indexing
    R2_avg = np.zeros((n, n), dtype=np.float64)
    R2_avg[iu] = r2c
    R2_avg[(iu[1], iu[0])] = r2c

    R1_int = np.zeros((n, n), dtype=np.intp)
    R1_int[iu] = r1_dense
    R1_int[(iu[1], iu[0])] = r1_dense

    R2_int = np.zeros((n, n), dtype=np.intp)
    R2_int[iu] = r2_dense
    R2_int[(iu[1], iu[0])] = r2_dense

    # Fixed ordering of v1 for Mantel permutations (xt & yt are invariant under permuting D2!)
    o1 = np.argsort(r1_dense, kind="mergesort")
    x1_sorted = np.ascontiguousarray(r1_dense[o1], dtype=np.intp)
    cx1 = np.bincount(x1_sorted)
    xt_perm = int((cx1 * (cx1 - 1) // 2).sum())
    cy2 = np.bincount(r2_dense)
    yt_perm = int((cy2 * (cy2 - 1) // 2).sum())
    x1_strict = (xt_perm == 0)

    rng_p = np.random.default_rng(seed + 101)
    null_rho = np.empty(n_perm, dtype=np.float64)
    n_perm_tau = min(int(n_perm), 400)
    null_tau = np.empty(n_perm_tau, dtype=np.float64)
    for t in range(n_perm):
        p = rng_p.permutation(n)
        r2p = R2_avg[p][:, p][iu]
        null_rho[t] = float(np.dot(r1c, r2p) / denom_r) if denom_r > 1e-12 else 0.0
        if t < n_perm_tau:
            y2p_ord = R2_int[p][:, p][iu][o1]
            null_tau[t] = _fast_kendall_tau_b_int(
                x1_sorted,
                y2p_ord,
                y_stride=y_stride,
                already_lexsorted=x1_strict,
                xt_pre=xt_perm,
                yt_pre=yt_perm,
            )

    perm_p_rho = float((1 + int((null_rho >= obs_rho - 1e-12).sum())) / float(n_perm + 1))
    perm_p_tau = float((1 + int((null_tau >= obs_tau - 1e-12).sum())) / float(n_perm_tau + 1))

    # Root-cluster bootstrap 95% CI excluding duplicate-root self-pairs (idx[a] != idx[b])
    rng_b = np.random.default_rng(seed + 202)
    boot_rho = np.empty(n_boot, dtype=np.float64)
    n_boot_tau = min(int(n_boot), 400)
    boot_tau = np.empty(n_boot_tau, dtype=np.float64)
    ia, ib = iu
    for b in range(n_boot):
        idx = rng_b.integers(0, n, size=n)
        u = idx[ia]
        v = idx[ib]
        keep = u != v
        if int(keep.sum()) < 3:
            boot_rho[b] = obs_rho
            if b < n_boot_tau:
                boot_tau[b] = obs_tau
            continue
        x1i = R1_int[u[keep], v[keep]]
        x2i = R2_int[u[keep], v[keep]]
        if x1i.min() == x1i.max() or x2i.min() == x2i.max():
            boot_rho[b] = 0.0
            if b < n_boot_tau:
                boot_tau[b] = 0.0
        else:
            rx1 = stats.rankdata(x1i, method="average")
            rx2 = stats.rankdata(x2i, method="average")
            boot_rho[b] = _safe_pearson(rx1, rx2)
            if b < n_boot_tau:
                boot_tau[b] = _fast_kendall_tau_b_int(x1i, x2i, y_stride=y_stride, already_lexsorted=False)

    rho_lo, rho_hi = np.quantile(boot_rho, [0.025, 0.975])
    tau_lo, tau_hi = np.quantile(boot_tau, [0.025, 0.975])

    return {
        **base,
        "spearman_rho_ci_95": [round(float(rho_lo), 6), round(float(rho_hi), 6)],
        "kendall_tau_ci_95": [round(float(tau_lo), 6), round(float(tau_hi), 6)],
        "perm_p_spearman": round(perm_p_rho, 6),
        "perm_p_kendall": round(perm_p_tau, 6),
    }


# ---------------------------------------------------------------------------
# Level 3: Calibrated Metric Subspace, CKA & Chart Transition Maps
# ---------------------------------------------------------------------------


def fit_cal_whitening(X_cal: np.ndarray, rank_k: int, lam: float = 0.1) -> dict[str, Any]:
    """Fit cal-only regularized Mahalanobis whitening: Sigma_shrink^(-1/2) U_k^T (h - mu_cal).

    Uses scale-equivariant convex covariance shrinkage:
        Sigma_shrink = (1 - lam) * Sigma_k + lam * (trace(Sigma_k) / k) * I_k
    guaranteeing strict positive-definiteness and bounded conditioning across arbitrary scales.
    """
    X = np.asarray(X_cal, dtype=np.float64)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    n_cal, d = X.shape
    mu = X.mean(axis=0)
    Xc = X - mu
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    k_eff = max(1, min(int(rank_k), max(1, n_cal - 1), d, Vt.shape[0]))
    U_k = Vt[:k_eff].T  # (d, k_eff)
    eigs_all = (S ** 2) / float(max(n_cal - 1, 1))
    eigs = eigs_all[:k_eff]
    total_var = float(eigs_all.sum())
    expl_var = float(eigs.sum() / total_var) if total_var > 1e-15 else 1.0
    mean_var = max(float(eigs.mean()), 1e-8)
    eigs_shrink = (1.0 - float(lam)) * eigs + float(lam) * mean_var
    eigs_shrink = np.maximum(eigs_shrink, 1e-12)
    inv_sqrt = 1.0 / np.sqrt(eigs_shrink)
    W = U_k * inv_sqrt[None, :]  # (d, k_eff)
    cond = float(eigs_shrink.max() / eigs_shrink.min())
    return {
        "mu": mu,
        "U_k": U_k,
        "W": W,
        "eigs_raw": eigs,
        "eigs_shrink": eigs_shrink,
        "rank_k_requested": int(rank_k),
        "rank_k_effective": int(k_eff),
        "shrinkage_lambda": float(lam),
        "condition_number": round(cond, 6),
        "explained_variance_ratio": round(expl_var, 6),
        "n_cal": int(n_cal),
        "input_dim": int(d),
    }


def transform_whitened(X: np.ndarray, model: dict[str, Any]) -> np.ndarray:
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim == 1:
        X_arr = X_arr.reshape(-1, 1)
    return (X_arr - model["mu"]) @ model["W"]


def linear_cka(Z1: np.ndarray, Z2: np.ndarray) -> float:
    """Centered linear CKA between representations Z1 (n, d1) and Z2 (n, d2)."""
    X = np.asarray(Z1, dtype=np.float64)
    Y = np.asarray(Z2, dtype=np.float64)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if Y.ndim == 1:
        Y = Y.reshape(-1, 1)
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    hsic_xy = float(np.sum((Xc.T @ Yc) ** 2))
    hsic_xx = float(np.sum((Xc.T @ Xc) ** 2))
    hsic_yy = float(np.sum((Yc.T @ Yc) ** 2))
    denom = math.sqrt(max(hsic_xx * hsic_yy, 0.0))
    if denom < 1e-15:
        return 0.0
    return float(np.clip(hsic_xy / denom, 0.0, 1.0))


def linear_cka_with_bootstrap_ci(
    Z1: np.ndarray,
    Z2: np.ndarray,
    *,
    n_boot: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    obs = linear_cka(Z1, Z2)
    n = Z1.shape[0]
    if n < 3:
        return {"linear_cka": round(obs, 6), "bootstrap_95_ci": [round(obs, 6), round(obs, 6)]}
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals[b] = linear_cka(Z1[idx], Z2[idx])
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return {"linear_cka": round(obs, 6), "bootstrap_95_ci": [round(float(lo), 6), round(float(hi), 6)]}


def fit_chart_transition_map(
    Z1_cal: np.ndarray,
    Z2_cal: np.ndarray,
    *,
    ridge_alpha: float = 1.0,
) -> dict[str, Any]:
    """Fit visit-indexed orthogonal Procrustes AND ridge linear map psi : Z1 -> Z2 strictly on cal."""
    X = np.asarray(Z1_cal, dtype=np.float64)
    Y = np.asarray(Z2_cal, dtype=np.float64)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if Y.ndim == 1:
        Y = Y.reshape(-1, 1)
    mu1 = X.mean(axis=0)
    mu2 = Y.mean(axis=0)
    Xc = X - mu1
    Yc = Y - mu2

    # Orthogonal Procrustes: minimize ||Xc @ R - Yc||_F s.t. R^T R = I (or semi-orthogonal)
    U, _S, Vt = np.linalg.svd(Xc.T @ Yc, full_matrices=False)
    R_proc = U @ Vt  # (d1, d2)

    # Ridge-regularized linear transition: (Xc^T Xc + alpha I)^(-1) Xc^T Yc
    d1 = Xc.shape[1]
    gram = Xc.T @ Xc + float(ridge_alpha) * np.eye(d1, dtype=np.float64)
    W_ridge = np.linalg.solve(gram, Xc.T @ Yc)

    return {
        "mu1": mu1,
        "mu2": mu2,
        "R_procrustes": R_proc,
        "W_ridge": W_ridge,
        "ridge_alpha": float(ridge_alpha),
        "n_cal": int(X.shape[0]),
    }


def apply_chart_transition(
    Z1: np.ndarray,
    map_model: dict[str, Any],
    *,
    method: str = "procrustes",
) -> np.ndarray:
    X = np.asarray(Z1, dtype=np.float64)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    Xc = X - map_model["mu1"]
    W = map_model["R_procrustes"] if method == "procrustes" else map_model["W_ridge"]
    return Xc @ W + map_model["mu2"]


def fit_linear_transition_operator(
    Z_r_cal: np.ndarray,
    Z_next_cal: np.ndarray,
    *,
    ridge_alpha: float = 1.0,
) -> dict[str, Any]:
    """Fit ridge linear recurrent transition operator Phi_r : Z_r -> Z_{r+1} strictly on cal."""
    X = np.asarray(Z_r_cal, dtype=np.float64)
    Y = np.asarray(Z_next_cal, dtype=np.float64)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if Y.ndim == 1:
        Y = Y.reshape(-1, 1)
    mu_in = X.mean(axis=0)
    mu_out = Y.mean(axis=0)
    Xc = X - mu_in
    Yc = Y - mu_out
    d = Xc.shape[1]
    A = np.linalg.solve(Xc.T @ Xc + float(ridge_alpha) * np.eye(d, dtype=np.float64), Xc.T @ Yc)
    return {
        "mu_in": mu_in,
        "mu_out": mu_out,
        "A": A,
        "ridge_alpha": float(ridge_alpha),
        "n_cal": int(X.shape[0]),
    }


def apply_linear_transition_operator(Z_r: np.ndarray, op_model: dict[str, Any]) -> np.ndarray:
    X = np.asarray(Z_r, dtype=np.float64)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    return (X - op_model["mu_in"]) @ op_model["A"] + op_model["mu_out"]


def _row_cosine(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    num = np.sum(A * B, axis=1)
    den = np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1)
    return np.where(den > 1e-12, np.clip(num / np.maximum(den, 1e-12), -1.0, 1.0), 0.0)


def _r2_matrix(Y_true: np.ndarray, Y_pred: np.ndarray) -> float:
    Yc = Y_true - Y_true.mean(axis=0, keepdims=True)
    ss_tot = float(np.sum(Yc * Yc))
    if ss_tot < 1e-15:
        return 0.0
    ss_res = float(np.sum((Y_true - Y_pred) ** 2))
    return float(1.0 - ss_res / ss_tot)


# ---------------------------------------------------------------------------
# 5-Level Lattice Cross-Tabulation Driver (Levels 1-4)
# ---------------------------------------------------------------------------


def compute_lattice_pair_metrics(
    Z1: np.ndarray,
    Z2: np.ndarray,
    dZ1: np.ndarray | None = None,
    dZ2: np.ndarray | None = None,
    *,
    Z1_cal: np.ndarray | None = None,
    Z2_cal: np.ndarray | None = None,
    Z1_next: np.ndarray | None = None,
    Z2_next: np.ndarray | None = None,
    Z1_cal_next: np.ndarray | None = None,
    Z2_cal_next: np.ndarray | None = None,
    flip_dZ1: np.ndarray | None = None,
    flip_dZ2: np.ndarray | None = None,
    flip_dZ1_cal: np.ndarray | None = None,
    flip_dZ2_cal: np.ndarray | None = None,
    shuffled_visit_conj_null_per_root: np.ndarray | None = None,
    ridge_alpha: float = 1.0,
    n_perm: int = DEFAULT_PERM_DRAWS,
    n_boot: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    n_null_draws: int = 16,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Compute Levels 1-4 of the NK-GDL-02 similarity-to-dynamics lattice for a paired cell.

    All alignment maps (Procrustes, ridge, Phi_1, Phi_2, psi_delta) are fitted STRICTLY
    on cal arrays when supplied and evaluated strictly ZERO-REFIT on (Z1, Z2).
    """
    X1 = np.asarray(Z1, dtype=np.float64)
    X2 = np.asarray(Z2, dtype=np.float64)
    n = X1.shape[0]
    assert X2.shape[0] == n, f"Aligned root count mismatch: {X1.shape[0]} vs {X2.shape[0]}"

    D1 = pairwise_euclidean_distances(X1)
    D2 = pairwise_euclidean_distances(X2)

    # --- Level 1: Local Relational ---
    l1_k5_st = mutual_knn_with_perm_null(D1, D2, k=5, n_perm=n_perm, seed=seed + 1)
    l1_k10_st = mutual_knn_with_perm_null(D1, D2, k=10, n_perm=n_perm, seed=seed + 2)

    l1_k5_tr = None
    l1_k10_tr = None
    if dZ1 is not None and dZ2 is not None:
        Dd1 = pairwise_euclidean_distances(dZ1)
        Dd2 = pairwise_euclidean_distances(dZ2)
        l1_k5_tr = mutual_knn_with_perm_null(Dd1, Dd2, k=5, n_perm=n_perm, seed=seed + 3)
        l1_k10_tr = mutual_knn_with_perm_null(Dd1, Dd2, k=10, n_perm=n_perm, seed=seed + 4)

    pass_k10 = (
        l1_k10_st["overlap"] is not None
        and l1_k10_st["overlap"] >= 0.25
        and l1_k10_st["overlap"] > l1_k10_st["null_p95"]
        and l1_k10_st["perm_p_value"] < 0.05
    )
    pass_k5 = (
        l1_k5_st["overlap"] is not None
        and l1_k5_st["overlap"] >= 0.20
        and l1_k5_st["overlap"] > l1_k5_st["null_p95"]
        and l1_k5_st["perm_p_value"] < 0.05
    )
    local_relational_pass = bool(pass_k10 or pass_k5)

    # --- Level 2: Global Relational ---
    l2_st = rdm_spearman_kendall_with_ci_and_perm(D1, D2, n_boot=n_boot, n_perm=n_perm, seed=seed + 10)
    l2_tr = None
    if dZ1 is not None and dZ2 is not None:
        l2_tr = rdm_spearman_kendall_with_ci_and_perm(Dd1, Dd2, n_boot=n_boot, n_perm=n_perm, seed=seed + 20)

    global_relational_pass = bool(
        l2_st["spearman_rho"] is not None
        and l2_st["kendall_tau"] is not None
        and l2_st["spearman_rho"] >= 0.30
        and l2_st["kendall_tau"] >= 0.20
        and l2_st["spearman_rho_ci_95"][0] is not None
        and l2_st["spearman_rho_ci_95"][0] > 0.0
        and l2_st["kendall_tau_ci_95"][0] is not None
        and l2_st["kendall_tau_ci_95"][0] > 0.0
        and l2_st["perm_p_spearman"] is not None
        and l2_st["perm_p_spearman"] < 0.05
    )

    # --- Level 3: Calibrated Metric ---
    iu = np.triu_indices(n, k=1)
    v1_d = D1[iu]
    v2_d = D2[iu]
    dist_corr = _safe_pearson(v1_d, v2_d) if len(v1_d) >= 2 else 0.0
    # Root-cluster bootstrap 95% CI for calibrated Mahalanobis distance Pearson r
    rng_m = np.random.default_rng(seed + 30)
    if n >= 4:
        ia, ib = iu
        boot_r = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            idx = rng_m.integers(0, n, size=n)
            u, v = idx[ia], idx[ib]
            keep = u != v
            boot_r[b] = _safe_pearson(D1[u[keep], v[keep]], D2[u[keep], v[keep]]) if int(keep.sum()) >= 3 else dist_corr
        dc_lo, dc_hi = [float(x) for x in np.quantile(boot_r, [0.025, 0.975])]
    else:
        dc_lo, dc_hi = dist_corr, dist_corr

    cka_res = linear_cka_with_bootstrap_ci(X1, X2, n_boot=n_boot, seed=seed + 40)

    # Cal-fitted visit-indexed Procrustes & Ridge transition map (zero-refit on dev!)
    cal_x1 = np.asarray(Z1_cal, dtype=np.float64) if Z1_cal is not None else X1
    cal_x2 = np.asarray(Z2_cal, dtype=np.float64) if Z2_cal is not None else X2
    psi_r = fit_chart_transition_map(cal_x1, cal_x2, ridge_alpha=ridge_alpha)

    pred_proc = apply_chart_transition(X1, psi_r, method="procrustes")
    pred_ridge = apply_chart_transition(X1, psi_r, method="ridge")

    y2_ref = X2 - psi_r["mu2"]
    denom_y2 = max(float(np.linalg.norm(y2_ref)), 1e-8)
    proc_err = float(np.linalg.norm(pred_proc - X2) / denom_y2)
    ridge_err = float(np.linalg.norm(pred_ridge - X2) / denom_y2)
    ridge_r2 = _r2_matrix(X2, pred_ridge)

    rms_y2 = max(float(np.sqrt(np.mean(np.sum(y2_ref ** 2, axis=1)))), 1e-8)
    per_root_proc_err = np.linalg.norm(pred_proc - X2, axis=1) / rms_y2

    # Shuffled-root null for Procrustes alignment error (fit on shuffled-root cal, eval zero-refit on dev!)
    rng_sn = np.random.default_rng(seed + 50)
    null_proc_errs_per_root = np.zeros((n_null_draws, n), dtype=np.float64)
    n_cal_m = cal_x1.shape[0]
    for nd in range(n_null_draws):
        p_cal = rng_sn.permutation(n_cal_m)
        p_dev = rng_sn.permutation(n)
        psi_null = fit_chart_transition_map(cal_x1, cal_x2[p_cal], ridge_alpha=ridge_alpha)
        pred_null = apply_chart_transition(X1, psi_null, method="procrustes")
        null_proc_errs_per_root[nd] = np.linalg.norm(pred_null - X2[p_dev], axis=1) / rms_y2

    mean_null_proc_per_root = null_proc_errs_per_root.mean(axis=0)
    proc_null_gap = mean_null_proc_per_root - per_root_proc_err  # positive = real error < null error
    proc_gap_lo, proc_gap_hi = paired_bootstrap_ci(proc_null_gap, n_boot=n_boot, seed=seed + 55)

    calibrated_metric_pass = bool(
        dist_corr >= 0.30
        and cka_res["linear_cka"] >= 0.30
        and proc_gap_lo > 0.0
    )

    # --- Level 4: Transition Dynamics ---
    conj_rel = None
    conj_per_root = None
    conj_null_mean = None
    conj_null_gap_ci = [None, None]
    conj_beats_null = False
    step_r2 = None
    step_cos = None
    step_cos_ci = [None, None]
    flip_cos = None
    flip_cos_ci = [None, None]
    dynamics_vector_cosine_source = "none"

    # Operator conjugation residual: psi_next(Phi_1(Z1_r)) vs Phi_2(psi_r(Z1_r))
    if (
        Z1_next is not None
        and Z2_next is not None
        and Z1_cal is not None
        and Z2_cal is not None
        and Z1_cal_next is not None
        and Z2_cal_next is not None
    ):
        Phi_1 = fit_linear_transition_operator(Z1_cal, Z1_cal_next, ridge_alpha=ridge_alpha)
        Phi_2 = fit_linear_transition_operator(Z2_cal, Z2_cal_next, ridge_alpha=ridge_alpha)
        psi_next = fit_chart_transition_map(Z1_cal_next, Z2_cal_next, ridge_alpha=ridge_alpha)

        lhs = apply_chart_transition(apply_linear_transition_operator(X1, Phi_1), psi_next, method="ridge")
        rhs = apply_linear_transition_operator(apply_chart_transition(X1, psi_r, method="ridge"), Phi_2)
        rhs_norm = max(float(np.linalg.norm(rhs)), 1e-8)
        conj_rel = float(np.linalg.norm(lhs - rhs) / rhs_norm)
        rms_rhs = max(float(np.sqrt(np.mean(np.sum(rhs ** 2, axis=1)))), 1e-8)
        conj_per_root = np.linalg.norm(lhs - rhs, axis=1) / rms_rhs

        if shuffled_visit_conj_null_per_root is not None:
            null_conj_vec = np.asarray(shuffled_visit_conj_null_per_root, dtype=np.float64)
        else:
            # Shuffled-root transition null refitted strictly on cal
            rng_cn = np.random.default_rng(seed + 60)
            null_c_draws = np.zeros((n_null_draws, n), dtype=np.float64)
            n_c = Z1_cal.shape[0]
            for nd in range(n_null_draws):
                pc = rng_cn.permutation(n_c)
                Phi1_n = fit_linear_transition_operator(Z1_cal, Z1_cal_next[pc], ridge_alpha=ridge_alpha)
                Phi2_n = fit_linear_transition_operator(Z2_cal, Z2_cal_next[pc], ridge_alpha=ridge_alpha)
                lhs_n = apply_chart_transition(apply_linear_transition_operator(X1, Phi1_n), psi_next, method="ridge")
                rhs_n = apply_linear_transition_operator(apply_chart_transition(X1, psi_r, method="ridge"), Phi2_n)
                rms_n = max(float(np.sqrt(np.mean(np.sum(rhs_n ** 2, axis=1)))), 1e-8)
                null_c_draws[nd] = np.linalg.norm(lhs_n - rhs_n, axis=1) / rms_n
            null_conj_vec = null_c_draws.mean(axis=0)

        conj_null_mean = float(null_conj_vec.mean())
        conj_gap = null_conj_vec - conj_per_root  # positive = real residual < null residual
        cg_lo, cg_hi = paired_bootstrap_ci(conj_gap, n_boot=n_boot, seed=seed + 65)
        conj_null_gap_ci = [round(cg_lo, 6), round(cg_hi, 6)]
        conj_beats_null = bool(cg_lo > 0.0)

    # Step displacement alignment R^2 and cosine
    if dZ1 is not None and dZ2 is not None:
        if Z1_cal is not None and Z2_cal is not None and Z1_cal_next is not None and Z2_cal_next is not None:
            dZ1_c = np.asarray(Z1_cal_next, dtype=np.float64) - np.asarray(Z1_cal, dtype=np.float64)
            dZ2_c = np.asarray(Z2_cal_next, dtype=np.float64) - np.asarray(Z2_cal, dtype=np.float64)
        else:
            dZ1_c = np.asarray(dZ1, dtype=np.float64)
            dZ2_c = np.asarray(dZ2, dtype=np.float64)
        psi_delta = fit_chart_transition_map(dZ1_c, dZ2_c, ridge_alpha=ridge_alpha)
        dZ2_pred = apply_chart_transition(dZ1, psi_delta, method="ridge")
        step_r2 = _r2_matrix(np.asarray(dZ2, dtype=np.float64), dZ2_pred)
        sc_vec = _row_cosine(dZ2_pred, np.asarray(dZ2, dtype=np.float64))
        step_cos = float(sc_vec.mean())
        sc_lo, sc_hi = paired_bootstrap_ci(sc_vec, n_boot=n_boot, seed=seed + 70)
        step_cos_ci = [round(sc_lo, 6), round(sc_hi, 6)]

    # Counterfactual flip vector cosine (when paired flips are provided, e.g., Suite 1 BLC-21)
    if flip_dZ1 is not None and flip_dZ2 is not None:
        fd1 = np.asarray(flip_dZ1, dtype=np.float64)
        fd2 = np.asarray(flip_dZ2, dtype=np.float64)
        if flip_dZ1_cal is not None and flip_dZ2_cal is not None:
            psi_flip = fit_chart_transition_map(flip_dZ1_cal, flip_dZ2_cal, ridge_alpha=ridge_alpha)
            fd1_mapped = apply_chart_transition(fd1, psi_flip, method="ridge")
        else:
            fd1_mapped = fd1 @ psi_r["W_ridge"]
        fc_vec = _row_cosine(fd1_mapped, fd2)
        flip_cos = float(fc_vec.mean())
        fc_lo, fc_hi = paired_bootstrap_ci(fc_vec, n_boot=n_boot, seed=seed + 75)
        flip_cos_ci = [round(fc_lo, 6), round(fc_hi, 6)]
        dynamics_vector_cosine_source = "counterfactual_flip_vector_cosine"
        vec_cos_pass = bool(flip_cos >= 0.30 and fc_lo > 0.0)
    elif step_cos is not None and step_cos_ci[0] is not None:
        dynamics_vector_cosine_source = "step_displacement_cosine"
        vec_cos_pass = bool(step_cos >= 0.30 and step_cos_ci[0] > 0.0)
    else:
        vec_cos_pass = False

    transition_dynamics_pass = bool(conj_beats_null and vec_cos_pass)

    return {
        "n_roots": int(n),
        "level_1_local_relational": {
            "states_k5": l1_k5_st,
            "states_k10": l1_k10_st,
            "transitions_k5": l1_k5_tr,
            "transitions_k10": l1_k10_tr,
            "pass": local_relational_pass,
        },
        "level_2_global_relational": {
            "states": l2_st,
            "transitions": l2_tr,
            "pass": global_relational_pass,
        },
        "level_3_calibrated_metric": {
            "cal_whitened_mahalanobis_dist_corr": round(dist_corr, 6),
            "cal_whitened_mahalanobis_dist_corr_ci_95": [round(dc_lo, 6), round(dc_hi, 6)],
            "cal_whitened_linear_cka": cka_res["linear_cka"],
            "cal_whitened_linear_cka_ci_95": cka_res["bootstrap_95_ci"],
            "visit_indexed_procrustes_error": round(proc_err, 6),
            "visit_indexed_procrustes_null_error": round(float(mean_null_proc_per_root.mean()), 6),
            "procrustes_null_minus_real_ci_95": [round(proc_gap_lo, 6), round(proc_gap_hi, 6)],
            "visit_indexed_ridge_error": round(ridge_err, 6),
            "visit_indexed_ridge_r2": round(ridge_r2, 6),
            "pass": calibrated_metric_pass,
        },
        "level_4_transition_dynamics": {
            "operator_conjugation_residual_rel": _round_or_none(conj_rel),
            "operator_conjugation_per_root_mean": _round_or_none(float(conj_per_root.mean())) if conj_per_root is not None else None,
            "operator_conjugation_null_mean": _round_or_none(conj_null_mean),
            "conjugation_null_minus_real_ci_95": conj_null_gap_ci,
            "conjugation_beats_null": conj_beats_null,
            "step_displacement_alignment_r2": _round_or_none(step_r2),
            "step_displacement_cosine": _round_or_none(step_cos),
            "step_displacement_cosine_ci_95": step_cos_ci,
            "counterfactual_flip_vector_cosine": _round_or_none(flip_cos),
            "counterfactual_flip_vector_cosine_ci_95": flip_cos_ci,
            "dynamics_vector_cosine_source": dynamics_vector_cosine_source,
            "pass": transition_dynamics_pass,
        },
        "_per_root_conj_residual": conj_per_root.tolist() if conj_per_root is not None else None,
    }


# ---------------------------------------------------------------------------
# Level 5: Partial Context-Indexed Semantic Projections
# ---------------------------------------------------------------------------


def fit_partial_chart(
    Z_cal: np.ndarray,
    y_cal: Sequence[int] | np.ndarray,
    *,
    reg_grid: Sequence[float] = DEFAULT_REG_GRID,
    ood_quantile: float = 0.95,
    min_cal_coverage: float = 0.70,
    min_margin_floor: float = 0.05,
    n_folds: int = 4,
    is_whitened: bool = True,
) -> dict[str, Any]:
    """Fit partial context-indexed semantic projection pi_{m,d,r} : V -> Option {0, 1} strictly on cal.

    Support envelope:
      1. Mahalanobis OOD radius threshold tau_ood at `ood_quantile` (0.95) on cal.
      2. Confidence margin |p - 0.5| >= tau_margin calibrated strictly on cal OOF predictions
         to maximize selective reliability (1 - Brier) subject to cal coverage >= 0.70,
         enforcing minimum floor tau_margin >= 0.05.
    """
    Z = np.asarray(Z_cal, dtype=np.float64)
    if Z.ndim == 1:
        Z = Z.reshape(-1, 1)
    y = np.asarray(y_cal, dtype=np.int64)
    n = len(y)

    if is_whitened:
        mahal_mu = np.zeros(Z.shape[1], dtype=np.float64)
        mahal_inv_sqrt = None
        mahal_d_cal = np.linalg.norm(Z, axis=1)
    else:
        w_tmp = fit_cal_whitening(Z, rank_k=Z.shape[1], lam=0.1)
        mahal_mu = w_tmp["mu"]
        mahal_inv_sqrt = w_tmp["W"]
        mahal_d_cal = np.linalg.norm((Z - mahal_mu) @ mahal_inv_sqrt, axis=1)

    tau_ood = float(np.quantile(mahal_d_cal, ood_quantile)) if n > 0 else 0.0
    in_ood_cal = mahal_d_cal <= tau_ood + 1e-12

    clf_model = fit_l2_logreg_cv(Z, y, reg_grid=reg_grid, n_folds=n_folds)
    oof_p = clf_model["oof_probs"]
    oof_margin = np.abs(oof_p - 0.5)

    # Calibrate tau_margin strictly on cal OOF predictions
    if clf_model["degenerate_single_class"]:
        tau_margin = float(min_margin_floor)
        cal_cov = 0.0
        cal_sel_rel = 0.0
    else:
        grid = sorted(
            set(
                [float(min_margin_floor)]
                + [round(float(x), 6) for x in np.linspace(min_margin_floor, 0.45, 41)]
                + [float(m) for m in oof_margin[in_ood_cal] if float(m) >= min_margin_floor]
            )
        )
        best_tau = float(min_margin_floor)
        best_key = (-1.0, -1.0, -1.0)  # (selective 1-Brier, selective acc, coverage)
        found_feasible = False
        for t in grid:
            supp = in_ood_cal & (oof_margin >= t - 1e-12)
            cov = float(supp.mean()) if n > 0 else 0.0
            if cov + 1e-12 >= min_cal_coverage and int(supp.sum()) >= 1:
                found_feasible = True
                sel_brier = float(np.mean((oof_p[supp] - y[supp]) ** 2))
                sel_acc = float(np.mean((oof_p[supp] >= 0.5).astype(np.int64) == y[supp]))
                key = (round(1.0 - sel_brier, 8), round(sel_acc, 8), round(cov, 8))
                if key > best_key:
                    best_key = key
                    best_tau = float(t)
        if not found_feasible:
            best_tau = float(min_margin_floor)
        tau_margin = max(float(min_margin_floor), best_tau)
        supp_final = in_ood_cal & (oof_margin >= tau_margin - 1e-12)
        cal_cov = float(supp_final.mean()) if n > 0 else 0.0
        cal_sel_rel = (
            float(1.0 - np.mean((oof_p[supp_final] - y[supp_final]) ** 2))
            if int(supp_final.sum()) > 0
            else 0.0
        )

    return {
        "clf_model": clf_model,
        "is_whitened": bool(is_whitened),
        "mahal_mu": mahal_mu,
        "mahal_W": mahal_inv_sqrt,
        "ood_quantile": float(ood_quantile),
        "tau_ood": float(tau_ood),
        "tau_margin": float(tau_margin),
        "min_cal_coverage": float(min_cal_coverage),
        "min_margin_floor": float(min_margin_floor),
        "cal_oof_coverage": round(cal_cov, 6),
        "cal_oof_selective_one_minus_brier": round(cal_sel_rel, 6),
        "cal_oof_brier": clf_model["oof_brier"],
        "best_lambda": clf_model["best_lambda"],
        "degenerate_single_class": bool(clf_model["degenerate_single_class"]),
    }


def apply_partial_chart(
    Z: np.ndarray,
    chart_model: dict[str, Any],
    y_true: Sequence[int] | np.ndarray | None = None,
    *,
    positive_is_error: bool = True,
    n_boot: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Zero-refit application of a cal-fitted partial chart pi : V -> Option {0, 1}.

    Emits explicit Python `None` (ABSTAIN) outside cal Mahalanobis support OR below tau_margin.
    NEVER coerces unsupported states to a default label.
    """
    X = np.asarray(Z, dtype=np.float64)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    n = X.shape[0]

    if chart_model["is_whitened"]:
        mahal_d = np.linalg.norm(X, axis=1)
    else:
        mahal_d = np.linalg.norm((X - chart_model["mahal_mu"]) @ chart_model["mahal_W"], axis=1)

    probs = predict_l2_logreg(chart_model["clf_model"], X)
    margins = np.abs(probs - 0.5)

    if chart_model["degenerate_single_class"]:
        in_ood = np.zeros(n, dtype=bool)
        in_margin = np.zeros(n, dtype=bool)
        supported = np.zeros(n, dtype=bool)
    else:
        in_ood = mahal_d <= float(chart_model["tau_ood"]) + 1e-12
        in_margin = margins >= float(chart_model["tau_margin"]) - 1e-12
        supported = in_ood & in_margin

    raw_preds = (probs >= 0.5).astype(np.int64)
    predictions: list[int | None] = [int(raw_preds[i]) if supported[i] else None for i in range(n)]

    n_supp = int(supported.sum())
    n_abst = n - n_supp
    n_ood_rej = int((~in_ood).sum())
    n_margin_rej = int((in_ood & (~in_margin)).sum())
    cov = float(n_supp / n) if n > 0 else 0.0
    abst = float(n_abst / n) if n > 0 else 0.0
    cov_w = wilson_ci(n_supp, n)
    cov_cp = clopper_pearson_ci(n_supp, n)

    out: dict[str, Any] = {
        "n": int(n),
        "n_supported": n_supp,
        "n_abstained": n_abst,
        "n_ood_rejected": n_ood_rej,
        "n_margin_rejected": n_margin_rej,
        "coverage": round(cov, 6),
        "abstain_rate": round(abst, 6),
        "coverage_wilson_95_ci": [round(cov_w[0], 6), round(cov_w[1], 6)],
        "coverage_clopper_pearson_95_ci": [round(cov_cp[0], 6), round(cov_cp[1], 6)],
        "tau_ood": round(float(chart_model["tau_ood"]), 6),
        "tau_margin": round(float(chart_model["tau_margin"]), 6),
        "best_lambda": chart_model["best_lambda"],
        "predictions": predictions,
        "probs": [round(float(p), 6) for p in probs],
        "mahal_distances": [round(float(d), 6) for d in mahal_d],
        "supported_mask": [bool(s) for s in supported],
    }

    if y_true is not None:
        y = np.asarray(y_true, dtype=np.int64)
        uncond_brier = float(np.mean((probs - y) ** 2)) if n > 0 else 0.25
        uncond_ece = ece_10bin(y, probs)
        uncond_auroc = binary_auroc(y, probs)

        if n_supp > 0:
            y_s = y[supported]
            p_s = probs[supported]
            pred_s = raw_preds[supported]
            supp_brier = float(np.mean((p_s - y_s) ** 2))
            supp_ece_info = ece_10bin_with_bootstrap_ci(y_s, p_s, n_boot=n_boot, seed=seed)
            supp_acc = float(np.mean(pred_s == y_s))
            supp_auroc = binary_auroc(y_s, p_s)
            cal_slope, cal_int = calibration_slope_intercept(y_s, p_s)
            n_supp_wrong = int((pred_s != y_s).sum())
            supp_misclass = float(n_supp_wrong / n_supp)
            supp_misclass_w = wilson_ci(n_supp_wrong, n_supp)
            supp_misclass_cp = clopper_pearson_ci(n_supp_wrong, n_supp)
        else:
            supp_brier = None
            supp_ece_info = {"ece_10bin": None, "bootstrap_95_ci": [None, None]}
            supp_acc = None
            supp_auroc = None
            cal_slope, cal_int = (None, None)
            n_supp_wrong = 0
            supp_misclass = None
            supp_misclass_w = (0.0, 1.0)
            supp_misclass_cp = (0.0, 1.0)

        if positive_is_error:
            # Accepted as reliable = supported AND predicted correct (p_err < 0.5)
            acc_mask = supported & (probs < 0.5)
            n_acc = int(acc_mask.sum())
            n_acc_wrong = int((acc_mask & (y == 1)).sum())
            cond_fcr = float(n_acc_wrong / n_acc) if n_acc > 0 else 0.0
            cond_fcr_w = wilson_ci(n_acc_wrong, n_acc)
            cond_fcr_cp = clopper_pearson_ci(n_acc_wrong, n_acc)
            uncond_acc_wrong = float(n_acc_wrong / n) if n > 0 else 0.0
            uaw_w = wilson_ci(n_acc_wrong, n)
            uaw_cp = clopper_pearson_ci(n_acc_wrong, n)
        else:
            # Semantic state prediction: any supported wrong label is a false consistency error
            n_acc = n_supp
            n_acc_wrong = n_supp_wrong
            cond_fcr = float(n_acc_wrong / n_acc) if n_acc > 0 else 0.0
            cond_fcr_w = wilson_ci(n_acc_wrong, n_acc)
            cond_fcr_cp = clopper_pearson_ci(n_acc_wrong, n_acc)
            uncond_acc_wrong = float(n_acc_wrong / n) if n > 0 else 0.0
            uaw_w = wilson_ci(n_acc_wrong, n)
            uaw_cp = clopper_pearson_ci(n_acc_wrong, n)

        out.update({
            "unconditional_brier": round(uncond_brier, 6),
            "unconditional_one_minus_brier": round(1.0 - uncond_brier, 6),
            "unconditional_ece_10bin": round(uncond_ece, 6),
            "unconditional_auroc": _round_or_none(uncond_auroc),
            "supported_brier": _round_or_none(supp_brier),
            "supported_one_minus_brier": _round_or_none(1.0 - supp_brier) if supp_brier is not None else None,
            "supported_ece_10bin": supp_ece_info["ece_10bin"],
            "supported_ece_10bin_ci_95": supp_ece_info["bootstrap_95_ci"],
            "supported_accuracy": _round_or_none(supp_acc),
            "supported_auroc": _round_or_none(supp_auroc),
            "supported_misclassification_rate": _round_or_none(supp_misclass),
            "supported_misclassification_wilson_95_ci": [round(supp_misclass_w[0], 6), round(supp_misclass_w[1], 6)],
            "supported_misclassification_clopper_pearson_95_ci": [round(supp_misclass_cp[0], 6), round(supp_misclass_cp[1], 6)],
            "calibration_slope": _round_or_none(cal_slope),
            "calibration_intercept": _round_or_none(cal_int),
            "n_accepted": int(n_acc),
            "n_accepted_wrong": int(n_acc_wrong),
            "conditional_fcr": round(cond_fcr, 6),
            "conditional_fcr_wilson_95_ci": [round(cond_fcr_w[0], 6), round(cond_fcr_w[1], 6)],
            "conditional_fcr_clopper_pearson_95_ci": [round(cond_fcr_cp[0], 6), round(cond_fcr_cp[1], 6)],
            "unconditional_accepted_wrong_rate": round(uncond_acc_wrong, 6),
            "unconditional_accepted_wrong_wilson_95_ci": [round(uaw_w[0], 6), round(uaw_w[1], 6)],
            "unconditional_accepted_wrong_clopper_pearson_95_ci": [round(uaw_cp[0], 6), round(uaw_cp[1], 6)],
        })

    return out


def evaluate_partial_commutation(
    Z_r: np.ndarray,
    Z_next: np.ndarray,
    chart_r: dict[str, Any],
    chart_next: dict[str, Any],
    transition_op: dict[str, Any],
    *,
    T_o_flip: bool = False,
) -> dict[str, Any]:
    """Evaluate partial commutation pi_{r+1}(Phi_r(z_r)) vs Option.map T_o (pi_r(z_r)).

    Returns per-root defects and supported-overlap summary without coercing abstentions.
    """
    Z_pred_next = apply_linear_transition_operator(Z_r, transition_op)
    out_r = apply_partial_chart(Z_r, chart_r)
    out_pred_next = apply_partial_chart(Z_pred_next, chart_next)
    out_true_next = apply_partial_chart(Z_next, chart_next)

    n = len(out_r["probs"])
    p_r = np.asarray(out_r["probs"], dtype=np.float64)
    p_target = (1.0 - p_r) if T_o_flip else p_r
    p_pred_next = np.asarray(out_pred_next["probs"], dtype=np.float64)
    p_true_next = np.asarray(out_true_next["probs"], dtype=np.float64)

    supp_r = np.asarray(out_r["supported_mask"], dtype=bool)
    supp_pred_next = np.asarray(out_pred_next["supported_mask"], dtype=bool)
    supp_true_next = np.asarray(out_true_next["supported_mask"], dtype=bool)

    joint_supp = supp_r & supp_pred_next
    per_root_prob_defect = np.abs(p_pred_next - p_target)
    per_root_actual_defect = np.abs(p_true_next - p_pred_next)

    n_joint = int(joint_supp.sum())
    if n_joint > 0:
        pred_r = (p_target[joint_supp] >= 0.5).astype(np.int64)
        pred_n = (p_pred_next[joint_supp] >= 0.5).astype(np.int64)
        label_agree = float(np.mean(pred_r == pred_n))
        supp_defect = float(per_root_prob_defect[joint_supp].mean())
        supp_actual_defect = float(per_root_actual_defect[joint_supp].mean())
    else:
        label_agree = None
        supp_defect = None
        supp_actual_defect = None

    return {
        "n": int(n),
        "n_joint_supported": n_joint,
        "joint_coverage": round(float(n_joint / n) if n > 0 else 0.0, 6),
        "abstain_rate": round(float((n - n_joint) / n) if n > 0 else 0.0, 6),
        "supported_partial_commutation_defect": _round_or_none(supp_defect),
        "supported_actual_transition_chart_defect": _round_or_none(supp_actual_defect),
        "supported_commutation_label_agreement": _round_or_none(label_agree),
        "unconditional_prob_defect_mean": round(float(per_root_prob_defect.mean()) if n > 0 else 0.0, 6),
        "per_root_prob_defect": per_root_prob_defect.tolist(),
        "per_root_actual_defect": per_root_actual_defect.tolist(),
        "joint_supported_mask": [bool(x) for x in joint_supp],
    }


# ---------------------------------------------------------------------------
# Common-Outcome 2x2 Stratification (H4)
# ---------------------------------------------------------------------------


def per_root_relational_metric_similarity(
    Z1: np.ndarray,
    Z2: np.ndarray,
    *,
    Z1_ref: np.ndarray | None = None,
    Z2_ref: np.ndarray | None = None,
    k: int = 10,
) -> dict[str, np.ndarray]:
    """Compute per-root local k-NN, global Spearman, and calibrated metric similarity.

    When Z1_ref / Z2_ref (e.g. cal bank) are provided, distances for root i are measured
    strictly against the fixed reference bank so every dev root is 100% independent.
    """
    X1 = np.asarray(Z1, dtype=np.float64)
    X2 = np.asarray(Z2, dtype=np.float64)
    n = X1.shape[0]
    use_ref = Z1_ref is not None and Z2_ref is not None
    if use_ref:
        R1 = np.asarray(Z1_ref, dtype=np.float64)
        R2 = np.asarray(Z2_ref, dtype=np.float64)
        # Distance from each X[i] to each R[j]
        D1 = np.sqrt(np.maximum(
            np.sum(X1 * X1, axis=1, keepdims=True)
            + np.sum(R1 * R1, axis=1, keepdims=True).T
            - 2.0 * (X1 @ R1.T),
            0.0,
        ))
        D2 = np.sqrt(np.maximum(
            np.sum(X2 * X2, axis=1, keepdims=True)
            + np.sum(R2 * R2, axis=1, keepdims=True).T
            - 2.0 * (X2 @ R2.T),
            0.0,
        ))
        m = R1.shape[0]
        k_eff = min(int(k), m)
    else:
        D1 = pairwise_euclidean_distances(X1)
        D2 = pairwise_euclidean_distances(X2)
        m = n - 1
        k_eff = min(int(k), max(1, m))

    local_sim = np.zeros(n, dtype=np.float64)
    global_sim = np.zeros(n, dtype=np.float64)
    metric_sim = np.zeros(n, dtype=np.float64)

    for i in range(n):
        if use_ref:
            d1_i = D1[i]
            d2_i = D2[i]
        else:
            mask = np.ones(n, dtype=bool)
            mask[i] = False
            d1_i = D1[i, mask]
            d2_i = D2[i, mask]
        if len(d1_i) >= 2:
            nb1 = set(np.argsort(d1_i, kind="mergesort")[:k_eff].tolist())
            nb2 = set(np.argsort(d2_i, kind="mergesort")[:k_eff].tolist())
            local_sim[i] = float(len(nb1 & nb2) / float(max(k_eff, 1)))
            r1 = stats.rankdata(d1_i, method="average")
            r2 = stats.rankdata(d2_i, method="average")
            global_sim[i] = _safe_pearson(r1, r2)
            metric_sim[i] = _safe_pearson(d1_i, d2_i)

    # Composite in [0, 1] combining local relational, global rank, and calibrated metric distance profile
    composite = (local_sim + 0.5 * (global_sim + 1.0) + 0.5 * (metric_sim + 1.0)) / 3.0
    return {
        "local_knn_sim": local_sim,
        "global_spearman_sim": global_sim,
        "metric_pearson_sim": metric_sim,
        "composite_sim": composite,
    }


def stratify_common_outcomes(
    y1_ok: Sequence[bool | int] | np.ndarray,
    y2_ok: Sequence[bool | int] | np.ndarray,
    Z1: np.ndarray,
    Z2: np.ndarray,
    *,
    dZ1: np.ndarray | None = None,
    dZ2: np.ndarray | None = None,
    pred1: Sequence[int | None] | None = None,
    pred2: Sequence[int | None] | None = None,
    Z1_ref: np.ndarray | None = None,
    Z2_ref: np.ndarray | None = None,
    flip_cos_per_root: Sequence[float] | np.ndarray | None = None,
    conj_res_per_root: Sequence[float] | np.ndarray | None = None,
    n_boot: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    n_shams: int = 16,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """2x2 external-outcome stratification (Both-Correct, Both-Wrong, M1-Only, M2-Only) + H4 gap."""
    ok1 = np.asarray(y1_ok, dtype=bool)
    ok2 = np.asarray(y2_ok, dtype=bool)
    X1 = np.asarray(Z1, dtype=np.float64)
    X2 = np.asarray(Z2, dtype=np.float64)
    n = len(ok1)

    per_root = per_root_relational_metric_similarity(X1, X2, Z1_ref=Z1_ref, Z2_ref=Z2_ref, k=10)
    sim_vec = per_root["composite_sim"]

    strata_masks = {
        "Both-Correct": ok1 & ok2,
        "Both-Wrong": (~ok1) & (~ok2),
        "M1-Only": ok1 & (~ok2),
        "M2-Only": (~ok1) & ok2,
    }

    strata_out: dict[str, Any] = {}
    for sname, mask in strata_masks.items():
        idx = np.where(mask)[0]
        cnt = int(len(idx))
        rate = float(cnt / n) if n > 0 else 0.0
        w_ci = wilson_ci(cnt, n)
        cp_ci = clopper_pearson_ci(cnt, n)

        knn5 = knn10 = rho = tau = dist_r = cka_v = None
        if cnt >= 3:
            D1_s = pairwise_euclidean_distances(X1[idx])
            D2_s = pairwise_euclidean_distances(X2[idx])
            knn5 = mutual_knn_overlap(D1_s, D2_s, k=5)
            knn10 = mutual_knn_overlap(D1_s, D2_s, k=10)
            rdm_s = rdm_spearman_kendall(D1_s, D2_s)
            rho = rdm_s["spearman_rho"]
            tau = rdm_s["kendall_tau"]
            iu_s = np.triu_indices(cnt, k=1)
            dist_r = _safe_pearson(D1_s[iu_s], D2_s[iu_s]) if len(iu_s[0]) >= 2 else None
            cka_v = linear_cka(X1[idx], X2[idx])

        chart_agree = None
        if pred1 is not None and pred2 is not None and cnt > 0:
            both_supp = [i for i in idx if pred1[i] is not None and pred2[i] is not None]
            if both_supp:
                chart_agree = float(np.mean([pred1[i] == pred2[i] for i in both_supp]))

        fc_mean = (
            float(np.mean(np.asarray(flip_cos_per_root, dtype=np.float64)[idx]))
            if flip_cos_per_root is not None and cnt > 0
            else None
        )
        cr_mean = (
            float(np.mean(np.asarray(conj_res_per_root, dtype=np.float64)[idx]))
            if conj_res_per_root is not None and cnt > 0
            else None
        )

        strata_out[sname] = {
            "count": cnt,
            "rate": round(rate, 6),
            "rate_wilson_95_ci": [round(w_ci[0], 6), round(w_ci[1], 6)],
            "rate_clopper_pearson_95_ci": [round(cp_ci[0], 6), round(cp_ci[1], 6)],
            "mean_per_root_composite_sim": round(float(sim_vec[idx].mean()), 6) if cnt > 0 else None,
            "mean_per_root_local_knn_sim": round(float(per_root["local_knn_sim"][idx].mean()), 6) if cnt > 0 else None,
            "mean_per_root_global_spearman_sim": round(float(per_root["global_spearman_sim"][idx].mean()), 6) if cnt > 0 else None,
            "mean_per_root_metric_pearson_sim": round(float(per_root["metric_pearson_sim"][idx].mean()), 6) if cnt > 0 else None,
            "within_stratum_mutual_knn_k5": _round_or_none(knn5),
            "within_stratum_mutual_knn_k10": _round_or_none(knn10),
            "within_stratum_rdm_spearman_rho": _round_or_none(rho),
            "within_stratum_rdm_kendall_tau": _round_or_none(tau),
            "within_stratum_cal_whitened_dist_corr": _round_or_none(dist_r),
            "within_stratum_linear_cka": _round_or_none(cka_v),
            "within_stratum_chart_agreement": _round_or_none(chart_agree),
            "within_stratum_flip_cosine_mean": _round_or_none(fc_mean),
            "within_stratum_conj_residual_mean": _round_or_none(cr_mean),
        }

    # --- H4: Both-Correct minus Both-Wrong similarity gap + bootstrap 95% CI + 16 label-permuted shams ---
    bc_idx = np.where(strata_masks["Both-Correct"])[0]
    bw_idx = np.where(strata_masks["Both-Wrong"])[0]
    n_bc = len(bc_idx)
    n_bw = len(bw_idx)

    if n_bc > 0 and n_bw > 0:
        bc_mean = float(sim_vec[bc_idx].mean())
        bw_mean = float(sim_vec[bw_idx].mean())
        gap_obs = bc_mean - bw_mean

        # Bootstrap 95% CI resampling roots within Both-Correct and Both-Wrong
        rng_b = np.random.default_rng(seed + 301)
        boot_gaps = np.empty(n_boot, dtype=np.float64)
        s_bc = sim_vec[bc_idx]
        s_bw = sim_vec[bw_idx]
        for b in range(n_boot):
            i_bc = rng_b.integers(0, n_bc, size=n_bc)
            i_bw = rng_b.integers(0, n_bw, size=n_bw)
            boot_gaps[b] = float(s_bc[i_bc].mean() - s_bw[i_bw].mean())
        gap_lo, gap_hi = [float(x) for x in np.quantile(boot_gaps, [0.025, 0.975])]

        # Exact permutation p-value (1000 draws preserving n_bc and n_bw among BC U BW)
        pool_idx = np.concatenate([bc_idx, bw_idx])
        pool_sim = sim_vec[pool_idx]
        rng_p = np.random.default_rng(seed + 302)
        n_perm_h4 = 1000
        perm_gaps = np.empty(n_perm_h4, dtype=np.float64)
        for t in range(n_perm_h4):
            perm = rng_p.permutation(len(pool_sim))
            perm_gaps[t] = float(pool_sim[perm[:n_bc]].mean() - pool_sim[perm[n_bc:]].mean())
        perm_p_two_sided = float((1 + int((np.abs(perm_gaps) >= abs(gap_obs) - 1e-12).sum())) / float(n_perm_h4 + 1))
        perm_p_one_sided = float((1 + int((perm_gaps >= gap_obs - 1e-12).sum())) / float(n_perm_h4 + 1))

        # Per-root exact centered Horvitz-Thompson contrast e_i across all n roots:
        #   mean(e_i) == bc_mean - bw_mean EXACTLY!
        # And 16 deterministic label-permuted outcome-stratum shams preserving (n_bc, n_bw).
        s_bar = float(pool_sim.mean())
        per_root_h4 = np.zeros(n, dtype=np.float64)
        per_root_h4[bc_idx] = (float(n) / float(n_bc)) * (sim_vec[bc_idx] - s_bar)
        per_root_h4[bw_idx] = -(float(n) / float(n_bw)) * (sim_vec[bw_idx] - s_bar)

        rng_s = np.random.default_rng(seed + 303)
        sham_gaps: list[float] = []
        sham_matrix_draws_by_root: list[list[float]] = []
        for _ in range(n_shams):
            perm_all = rng_s.permutation(pool_idx)
            s_bc_idx = perm_all[:n_bc]
            s_bw_idx = perm_all[n_bc:]
            sham_gaps.append(float(sim_vec[s_bc_idx].mean() - sim_vec[s_bw_idx].mean()))
            e_sham = np.zeros(n, dtype=np.float64)
            e_sham[s_bc_idx] = (float(n) / float(n_bc)) * (sim_vec[s_bc_idx] - s_bar)
            e_sham[s_bw_idx] = -(float(n) / float(n_bw)) * (sim_vec[s_bw_idx] - s_bar)
            sham_matrix_draws_by_root.append(e_sham.tolist())

        # Check whether within-stratum CKA/dist_corr gap agrees
        bc_cka = strata_out["Both-Correct"]["within_stratum_linear_cka"]
        bw_cka = strata_out["Both-Wrong"]["within_stratum_linear_cka"]
        cka_gap = (bc_cka - bw_cka) if (bc_cka is not None and bw_cka is not None) else None

        mirage_flag = bool(
            bw_mean >= 0.50 and gap_lo <= 0.0
        )
    else:
        bc_mean = float(sim_vec[bc_idx].mean()) if n_bc > 0 else None
        bw_mean = float(sim_vec[bw_idx].mean()) if n_bw > 0 else None
        gap_obs = 0.0
        gap_lo, gap_hi = (0.0, 0.0)
        perm_p_two_sided = 1.0
        perm_p_one_sided = 1.0
        per_root_h4 = np.zeros(n, dtype=np.float64)
        sham_gaps = [0.0] * n_shams
        sham_matrix_draws_by_root = [[0.0] * n for _ in range(n_shams)]
        cka_gap = None
        mirage_flag = False

    return {
        "n_roots": int(n),
        "strata": strata_out,
        "h4_both_correct_minus_both_wrong": {
            "n_both_correct": int(n_bc),
            "n_both_wrong": int(n_bw),
            "both_correct_mean_sim": _round_or_none(bc_mean),
            "both_wrong_mean_sim": _round_or_none(bw_mean),
            "similarity_gap": round(float(gap_obs), 6),
            "bootstrap_95_ci": [round(float(gap_lo), 6), round(float(gap_hi), 6)],
            "perm_p_two_sided": round(float(perm_p_two_sided), 6),
            "perm_p_one_sided": round(float(perm_p_one_sided), 6),
            "within_stratum_cka_gap": _round_or_none(cka_gap),
            "n_shams": int(n_shams),
            "sham_gap_mean": round(float(np.mean(sham_gaps)), 6),
            "sham_gap_max_abs": round(float(np.max(np.abs(sham_gaps))), 6),
            "common_error_mirage_detected": mirage_flag,
        },
        "_per_root_h4_effects": per_root_h4.tolist(),
        "_per_root_h4_sham_matrix": sham_matrix_draws_by_root,
        "_per_root_composite_sim": sim_vec.tolist(),
    }


# ---------------------------------------------------------------------------
# 4-Valued Perspectival Atlas Cell Classifier (Exact Lean 4 Mirror)
# ---------------------------------------------------------------------------


def classify_atlas_cell(
    *,
    local_relational_pass: bool,
    global_relational_pass: bool,
    calibrated_metric_pass: bool,
    transition_dynamics_pass: bool,
    charts_supported: bool,
    charts_agree: bool,
    external_truth_pass: bool,
) -> str:
    """Exact Python mirror of Lean 4 NkGdl02.classifyAtlasCell.

    Non-compensatory 4-valued cell classification:
      1. charts_supported == False -> 'ABSTAIN_UNSUPPORTED'
      2. charts_agree == False -> 'CHART_DISAGREE'
      3. external_truth_pass == False -> 'COMMON_ERROR_MIRAGE'
      4. all 4 lattice levels pass -> 'RELIABLE_SHARED', else 'CHART_DISAGREE'
    """
    if not bool(charts_supported):
        return "ABSTAIN_UNSUPPORTED"
    if not bool(charts_agree):
        return "CHART_DISAGREE"
    if not bool(external_truth_pass):
        return "COMMON_ERROR_MIRAGE"
    if (
        bool(local_relational_pass)
        and bool(global_relational_pass)
        and bool(calibrated_metric_pass)
        and bool(transition_dynamics_pass)
    ):
        return "RELIABLE_SHARED"
    return "CHART_DISAGREE"


# ---------------------------------------------------------------------------
# Official Frozen EvalMath Preflight Wrapper (bc45006d...)
# ---------------------------------------------------------------------------


def to_rational_str(x: float, denom: int = 10000) -> str:
    clamped = max(-1.0, min(1.0, float(x)))
    num = int(round(clamped * denom))
    f = Fraction(num, denom)
    return f"{f.numerator}/{f.denominator}" if f.denominator != 1 else str(f.numerator)


def run_evalmath_preflight(
    *,
    evalmath_preflight_py: Path,
    experiment_id: str,
    unit_ids: Sequence[str],
    paired_effects: Sequence[float],
    sham_matrix_draws_by_root: Sequence[Sequence[float]],
    out_input_json: Path,
    out_report_json: Path,
    independent_unit: str = "procedural_task_root",
    alpha: str = "0.05",
    scientific_min_effect: str = "0.02",
    target_effect: str = "0.05",
    measurement_resolution: str = "1/1000",
    sham_quantile: str = "0.95",
    sham_confidence: str = "0.95",
    planned_comparisons: int = 4,
    confirm_units_planned: int = 72,
    expected_blob_sha1: str = EXPECTED_EVALMATH_PREFLIGHT_BLOB_SHA1,
) -> dict[str, Any]:
    """Verify exact LF git blob SHA-1 and invoke frozen upstream EvalMath preflight.py --strict --report."""
    preflight_path = Path(evalmath_preflight_py)
    if not preflight_path.is_file():
        raise FileNotFoundError(f"EvalMath preflight.py not found: {preflight_path}")

    actual_blob_sha1 = git_blob_sha1_lf(preflight_path)
    if actual_blob_sha1 != expected_blob_sha1:
        raise ValueError(
            f"EvalMath preflight.py LF git blob SHA-1 mismatch: "
            f"got {actual_blob_sha1}, expected {expected_blob_sha1}"
        )

    n_roots = len(unit_ids)
    pilot_rows = []
    for i in range(n_roots):
        shams_i = [to_rational_str(draw[i]) for draw in sham_matrix_draws_by_root]
        pilot_rows.append({
            "unit_id": str(unit_ids[i]),
            "paired_effect": to_rational_str(paired_effects[i]),
            "sham_effects": shams_i,
        })

    payload = {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "independent_unit": independent_unit,
        "alpha": alpha,
        "scientific_min_effect": scientific_min_effect,
        "target_effect": target_effect,
        "measurement_resolution": measurement_resolution,
        "sham_quantile": sham_quantile,
        "sham_confidence": sham_confidence,
        "planned_comparisons": int(planned_comparisons),
        "confirm_units_planned": int(confirm_units_planned),
        "pilot_from_development_only": True,
        "heldout_sealed": True,
        "units_independent": True,
        "pilot": pilot_rows,
    }
    write_json_lf(out_input_json, payload)

    proc = subprocess.run(
        [
            sys.executable,
            str(preflight_path),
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
        raise RuntimeError(
            f"EvalMath preflight.py failed (rc={proc.returncode}): {proc.stderr}\n{proc.stdout}"
        )
    rep = json.loads(out_report_json.read_text(encoding="utf-8"))
    rep["_strict_exit_code"] = int(proc.returncode)
    rep["_evalmath_preflight_blob_sha1"] = actual_blob_sha1
    write_json_lf(out_report_json, rep)
    return rep


# ---------------------------------------------------------------------------
# EvalMath MAM-02 (§7.2-7.3) 3D Simultaneous Paired-Difference Pareto Frontier
# ---------------------------------------------------------------------------


def simultaneous_paired_diff_intervals(
    y_mat: np.ndarray,
    x_mat: np.ndarray,
    *,
    alpha: float = 0.05,
    n_boot: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Simultaneous Bonferroni-adjusted paired root-bootstrap intervals alpha / (2 * k)."""
    diffs = np.asarray(y_mat, dtype=np.float64) - np.asarray(x_mat, dtype=np.float64)
    n, k = diffs.shape
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs[idx].mean(axis=1)

    q_lo = float(alpha) / (2.0 * float(k))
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
        "n_boot": int(n_boot),
        "per_coord_quantile": [round(float(q_lo), 6), round(float(q_hi), 6)],
        "mean_diff": [round(float(v), 6) for v in means],
        "simultaneous_ci_low": [round(float(v), 6) for v in los],
        "simultaneous_ci_high": [round(float(v), 6) for v in his],
        "dominance_status": status,
    }


def analyze_mam02_frontier(
    candidates: dict[str, dict[str, Any]],
    neighborhood: dict[str, list[str]],
    *,
    coord_names: tuple[str, str, str] = (
        "one_minus_brier",
        "one_minus_false_consistency",
        "neg_cpu_ms",
    ),
    alpha: float = 0.05,
    n_boot: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Compute MAM-02 point Pareto frontier + simultaneous paired finite-sample certified frontier."""
    names = sorted(candidates.keys())
    feasible_names = [m for m in names if candidates[m].get("feasible", True)]
    infeasible_names = [m for m in names if not candidates[m].get("feasible", True)]
    mats = {m: np.asarray(candidates[m]["per_root_F"], dtype=np.float64) for m in names}
    means = {m: mats[m].mean(axis=0) for m in names}

    def _point_dominates(a: str, b: str, tol: float = 1e-12) -> bool:
        va, vb = means[a], means[b]
        return bool(np.all(va >= vb - tol) and np.any(va > vb + tol))

    point_global_nondominated = [
        m for m in feasible_names if not any(_point_dominates(o, m) for o in feasible_names if o != m)
    ]

    pairwise: dict[str, dict[str, Any]] = {}
    pair_idx = 0
    for y in feasible_names:
        for x in feasible_names:
            if y == x:
                continue
            pair_idx += 1
            pairwise[f"{y}__vs__{x}"] = simultaneous_paired_diff_intervals(
                mats[y], mats[x], alpha=alpha, n_boot=n_boot, seed=seed + pair_idx * 17
            )

    cert_dominated_by: dict[str, list[str]] = {m: [] for m in feasible_names}
    unresolved_against: dict[str, list[str]] = {m: [] for m in feasible_names}
    for m in feasible_names:
        for o in feasible_names:
            if o == m:
                continue
            st = pairwise[f"{o}__vs__{m}"]["dominance_status"]
            if st == "CERTIFIED_DOMINATES":
                cert_dominated_by[m].append(o)
            elif st == "UNRESOLVED":
                unresolved_against[m].append(o)

    cert_global_frontier = [m for m in feasible_names if not cert_dominated_by[m]]

    local_status: dict[str, dict[str, Any]] = {}
    for m in feasible_names:
        nbrs = [n for n in neighborhood.get(m, []) if n in feasible_names and n != m]
        dom_by_nbr = [o for o in nbrs if pairwise[f"{o}__vs__{m}"]["dominance_status"] == "CERTIFIED_DOMINATES"]
        unres_nbr = [o for o in nbrs if pairwise[f"{o}__vs__{m}"]["dominance_status"] == "UNRESOLVED"]
        local_status[m] = {
            "neighbors_examined": nbrs,
            "locally_nondominated_certified": len(dom_by_nbr) == 0,
            "local_dominators": dom_by_nbr,
            "local_unresolved": unres_nbr,
            "globally_nondominated_certified": len(cert_dominated_by[m]) == 0,
            "global_dominators": cert_dominated_by[m],
        }

    return {
        "schema": "EvalMath-MAM-02-Frontier/v1",
        "coord_names": list(coord_names),
        "alpha_family": float(alpha),
        "bootstrap_resamples": int(n_boot),
        "feasible_candidates": feasible_names,
        "infeasible_candidates": infeasible_names,
        "candidate_means": {
            m: {coord_names[j]: round(float(means[m][j]), 6) for j in range(len(coord_names))}
            for m in names
        },
        "point_global_nondominated": point_global_nondominated,
        "certified_global_frontier": cert_global_frontier,
        "certified_dominated_by": cert_dominated_by,
        "unresolved_against": unresolved_against,
        "local_neighborhood_status": local_status,
        "pairwise_simultaneous_intervals": pairwise,
    }
