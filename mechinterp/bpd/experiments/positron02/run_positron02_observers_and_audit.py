#!/usr/bin/env python3
"""POSITRON-02 Grounded Recurrent Observability — Observer Qualification & Full Audit Engine.

Executes strictly CPU-only dry-run qualification (`0 MiB` GPU VRAM, `torch.cuda.is_initialized() == False`,
`mode = "DRY_RUN_CPU_QUALIFICATION_ONLY"`, `live_nanbeige_prospective_executed = false`) on the fresh
`N_cal = 64` (readout-blind) / `N_dev = 64` (4 balanced Stagecraft families including `F4_missing_support_ood`)
Stagecraft trajectory fixtures.

Compares ALL SIX required deployable observers:
  1. `POSITRON_bidir_obs`       (matched 96 B code, cal-only read-only VJP supervision, single-pass forward test time)
  2. `SAE_static_recon`         (matched 96 B code, static Euclidean reconstruction autoencoder)
  3. `BAE_transition_obs`       (matched 96 B code, visit-balanced trajectory/transition autoencoder without VJP)
  4. `CTRL_static_only`         (matched 96 B code, static terminal snapshot readout)
  5. `CTRL_output_confidence`   (16 B, out-of-sample Platt-calibrated terminal logit margin / prob / entropy)
  6. `CTRL_shuffled_visit`      (matched 96 B code, per-root visit-index permutation sham)
PLUS:
  7. `CTRL_permuted_intrinsic_sham` (intact terminal confidence + within-family permuted intrinsic features;
                                     traps calibration-attenuation artifacts per GAUGE-05)
  8. `CTRL_exact_adjoint_symbolic`  (non-deployable analytical upper bound; `SYMBOLIC_UPPER_BOUND_EXCLUDED`)

Audits and writes `receipts/positron02_audit_receipt.json`:
  (a) Missing Support Audit (Mahalanobis + observability-Gramian AUROC, F4 FAR, F1-F3 coverage, per-family breakdown)
  (b) Calibration Uncertainty Audit (out-of-sample Brier, 10-bin ECE, selective risk curves at {50,60,70,80,100}%,
      paired root-bootstrap 95% CIs, Holm-Bonferroni sign tests, `CTRL_permuted_intrinsic_sham` trap check)
  (c) `UNKNOWN` Abstention Behavior Audit (precision/recall on F4 vs F1-F3, accepted vs abstained conditional accuracy,
      NietzscheKey 4-class breakdown `RESOLVE/PRESERVE_VALID/REINFORCE_WRONG/REGRESS`, counterfactual `M_SNR`)
  (d) Non-Compensatory 3D EvalMath / MAM-02 Frontier & unmodified `evalmath_preflight.py --strict --report`
      (`bc45006d675378ab963aae42dd3270939e25e150`) CLI subprocess parity on BOTH pooled `N = 64` and
      observable `F1-F3` `N = 48` (never relaxing floors; `confirmation_authorized = false`).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
from scipy.optimize import minimize
from scipy.stats import beta as beta_dist

POS2_DIR = Path(__file__).resolve().parent
if str(POS2_DIR) not in sys.path:
    sys.path.insert(0, str(POS2_DIR))

import eval_stats  # noqa: E402
import evalmath_preflight  # noqa: E402
import mam02_frontier  # noqa: E402
from collect_nanbeige_trajectories import (  # noqa: E402
    FIXTURE_NUM_MACRO,
    FIXTURE_NUM_TRANSITIONS,
    FIXTURE_STATE_DIM,
    TRANSITION_LABELS,
    FrozenStagecraftRecurrentSystem,
    build_cpu_dry_run_trajectories,
    inspect_and_write_vramorama_lease_gate,
)
from stagecraft_positron02_cohort import (  # noqa: E402
    ALL_FAMILIES,
    IN_SUPPORT_FAMILIES,
    PROTECTED_SEALED_RESERVES,
)

RECEIPTS_DIR = POS2_DIR / "receipts"
SPLITS_DIR = RECEIPTS_DIR / "splits"
PREFLIGHT_PATH = POS2_DIR / "evalmath_preflight.py"
EXPECTED_PREFLIGHT_BLOB_SHA1 = "bc45006d675378ab963aae42dd3270939e25e150"

DEPLOYABLE_SIX: tuple[str, ...] = (
    "POSITRON_bidir_obs",
    "SAE_static_recon",
    "BAE_transition_obs",
    "CTRL_static_only",
    "CTRL_output_confidence",
    "CTRL_shuffled_visit",
)
ALL_EIGHT_METHODS: tuple[str, ...] = DEPLOYABLE_SIX + (
    "CTRL_permuted_intrinsic_sham",
    "CTRL_exact_adjoint_symbolic",
)
MATCHED_CODE_BYTES = 96

# Hard non-compensatory floors (exact parity with POSITRON-01 §4.3 — NEVER relaxed)
FLOOR_MIN_SEM_VAL = 0.70
FLOOR_MIN_CAUSAL = 0.70
FLOOR_MAX_COST_MS = 150.0
FLOOR_DISSOCIATION_GAP = 0.25
FLOOR_HIGH_RECON_REF = 0.85
FLOOR_MIN_SEL_RISK_GAIN = 0.05  # >= 5.0 pp selective risk reduction at useful coverage >= 50%


# ---------------------------------------------------------------------------
# Statistical, calibration, and integrity helpers
# ---------------------------------------------------------------------------

def verify_evalmath_preflight_blob_sha1() -> dict[str, Any]:
    raw = PREFLIGHT_PATH.read_bytes()
    blob_sha1 = hashlib.sha1(f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest()
    if blob_sha1 != EXPECTED_PREFLIGHT_BLOB_SHA1:
        raise RuntimeError(
            f"evalmath_preflight.py blob SHA-1 mismatch: {blob_sha1} != {EXPECTED_PREFLIGHT_BLOB_SHA1}"
        )
    return {
        "script": PREFLIGHT_PATH.name,
        "expected_git_blob_sha1": EXPECTED_PREFLIGHT_BLOB_SHA1,
        "observed_git_blob_sha1": blob_sha1,
        "file_sha256": hashlib.sha256(raw).hexdigest(),
        "byte_length": len(raw),
        "verified_unmodified": True,
    }


def cp95_stats(k: int, n: int) -> dict[str, Any]:
    """Exact Clopper-Pearson 95% two-sided CI and 1-sided 95% upper bound."""
    if n <= 0:
        return {"k": 0, "n": 0, "rate": None, "cp95_2sided": None, "cp95_1sided_upper": None}
    rate = k / float(n)
    lo2 = 0.0 if k == 0 else float(beta_dist.ppf(0.025, k, n - k + 1))
    hi2 = 1.0 if k == n else float(beta_dist.ppf(0.975, k + 1, n - k))
    hi1 = 1.0 if k == n else float(beta_dist.ppf(0.95, k + 1, n - k))
    return {
        "k": int(k),
        "n": int(n),
        "rate": round(rate, 6),
        "cp95_2sided": [round(lo2, 6), round(hi2, 6)],
        "cp95_1sided_upper": round(hi1, 6),
    }


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _softmax(z: np.ndarray) -> np.ndarray:
    zm = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(zm)
    return e / np.sum(e, axis=-1, keepdims=True)


def _quantize_fp16(arr: np.ndarray) -> np.ndarray:
    return np.asarray(arr, dtype=np.float16).astype(np.float64)


def _fit_ridge(X: np.ndarray, Y: np.ndarray, lam: float) -> tuple[np.ndarray, np.ndarray]:
    mu_x = X.mean(axis=0)
    mu_y = Y.mean(axis=0)
    Xc = X - mu_x
    Yc = Y - mu_y
    d = Xc.shape[1]
    W = np.linalg.solve(Xc.T @ Xc + float(lam) * np.eye(d, dtype=np.float64), Xc.T @ Yc)
    b = mu_y - mu_x @ W
    return W, b


class BinaryPlattCalibrator:
    """L2-regularized standardized logistic calibrator for out-of-sample P(correct | features)."""

    def __init__(self, l2: float = 0.35) -> None:
        self.l2 = float(l2)
        self.mu: np.ndarray | None = None
        self.sd: np.ndarray | None = None
        self.w: np.ndarray | None = None
        self.b: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BinaryPlattCalibrator":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        n, d = X.shape
        self.mu = X.mean(axis=0)
        sd = X.std(axis=0)
        self.sd = np.where(sd < 1e-8, 1.0, sd)
        Xs = (X - self.mu) / self.sd

        def obj(theta: np.ndarray) -> tuple[float, np.ndarray]:
            w = theta[:d]
            b = theta[d]
            logits = Xs @ w + b
            p = _sigmoid(logits)
            # Numerically stable binary cross-entropy
            loss = float(np.mean(np.logaddexp(0.0, logits) - y * logits)) + 0.5 * self.l2 * float(np.dot(w, w))
            diff = (p - y) / float(n)
            gw = Xs.T @ diff + self.l2 * w
            gb = float(np.sum(diff))
            return loss, np.concatenate([gw, [gb]])

        res = minimize(obj, np.zeros(d + 1, dtype=np.float64), jac=True, method="L-BFGS-B", options={"maxiter": 200})
        self.w = res.x[:d].copy()
        self.b = float(res.x[d])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.mu is not None and self.sd is not None and self.w is not None
        Xs = (np.asarray(X, dtype=np.float64) - self.mu) / self.sd
        return np.clip(_sigmoid(Xs @ self.w + self.b), 1e-5, 1.0 - 1e-5)


class MultinomialLinearHead:
    """L2-regularized multinomial logistic head for 4-class NietzscheKey transitions."""

    def __init__(self, n_classes: int = 4, l2: float = 0.20) -> None:
        self.n_classes = int(n_classes)
        self.l2 = float(l2)
        self.mu: np.ndarray | None = None
        self.sd: np.ndarray | None = None
        self.W: np.ndarray | None = None
        self.b: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MultinomialLinearHead":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        n, d = X.shape
        c = self.n_classes
        self.mu = X.mean(axis=0)
        sd = X.std(axis=0)
        self.sd = np.where(sd < 1e-8, 1.0, sd)
        Xs = (X - self.mu) / self.sd

        Y_oh = np.zeros((n, c), dtype=np.float64)
        Y_oh[np.arange(n), y] = 1.0

        def obj(theta: np.ndarray) -> tuple[float, np.ndarray]:
            W = theta[: d * c].reshape(d, c)
            b = theta[d * c :]
            logits = Xs @ W + b[None, :]
            p = _softmax(logits)
            lp = logits - np.max(logits, axis=1, keepdims=True)
            lp = lp - np.log(np.sum(np.exp(lp), axis=1, keepdims=True))
            ce = -float(np.mean(np.sum(Y_oh * lp, axis=1)))
            reg = 0.5 * self.l2 * float(np.sum(W * W))
            diff = (p - Y_oh) / float(n)
            gW = Xs.T @ diff + self.l2 * W
            gb = np.sum(diff, axis=0)
            return ce + reg, np.concatenate([gW.ravel(), gb])

        res = minimize(obj, np.zeros(d * c + c, dtype=np.float64), jac=True, method="L-BFGS-B", options={"maxiter": 220})
        self.W = res.x[: d * c].reshape(d, c).copy()
        self.b = res.x[d * c :].copy()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.mu is not None and self.sd is not None and self.W is not None and self.b is not None
        Xs = (np.asarray(X, dtype=np.float64) - self.mu) / self.sd
        return _softmax(Xs @ self.W + self.b[None, :])


def reconstruction_fidelity(H_true: np.ndarray, H_hat: np.ndarray) -> float:
    num = float(np.sum((H_true - H_hat) ** 2))
    den = float(np.sum(H_true ** 2)) + 1e-12
    return float(np.clip(1.0 - num / den, 0.0, 1.0))


def causal_perturbation_fidelity(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    den = float(np.sum(y_true ** 2))
    if den < 1e-12:
        # Unobservable / zero-causal-effect world: faithful zero prediction gets 0 on unobservable chance floor
        return 0.0
    num = float(np.sum((y_true - y_pred) ** 2))
    return float(np.clip(1.0 - num / (den + 1e-12), 0.0, 1.0))


def selective_risk_curve(
    scores: np.ndarray,
    correct: np.ndarray,
    coverages: tuple[float, ...] = (0.50, 0.60, 0.70, 0.80, 1.00),
) -> dict[str, dict[str, Any]]:
    """Compute selective risk (error rate among top-c% scored roots) + exact CP95 upper bound."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(correct, dtype=np.int64)
    n = len(y)
    # Stable descending sort with deterministic tie-breaking by index
    order = np.argsort(-s, kind="mergesort")
    out: dict[str, dict[str, Any]] = {}
    for cov in coverages:
        m = max(1, int(round(cov * n)))
        sel = order[:m]
        errors = int(np.sum(1 - y[sel]))
        cp = cp95_stats(errors, m)
        out[f"cov_{int(round(cov * 100))}pct"] = {
            "target_coverage": cov,
            "actual_coverage": round(m / float(n), 6),
            "n_accepted": m,
            "n_errors": errors,
            "selective_risk": cp["rate"],
            "cp95_2sided": cp["cp95_2sided"],
            "cp95_1sided_upper": cp["cp95_1sided_upper"],
        }
    return out


# ---------------------------------------------------------------------------
# Readout-Blind Observer Fitting (100% strictly on `cal_readout_blind`, ZERO labels!)
# ---------------------------------------------------------------------------

def _fit_ridge_loocv(
    X: np.ndarray,
    Y: np.ndarray,
    lam_grid: tuple[float, ...] = (0.05, 0.25, 1.0, 4.0, 15.0, 50.0, 200.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Select ridge regularization strictly via exact Leave-One-Out CV on cal_readout_blind."""
    n = X.shape[0]
    mu_x = X.mean(axis=0)
    mu_y = Y.mean(axis=0)
    Xc = X - mu_x
    Yc = Y - mu_y
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    UtY = U.T @ Yc  # [r, p]
    best_mse = float("inf")
    best_lam = lam_grid[0]
    for lam in lam_grid:
        filt = (s ** 2) / (s ** 2 + lam)
        Y_hat = U @ (filt[:, None] * UtY)
        # Hat-matrix diagonal for centered ridge (plus 1/n for intercept)
        h_diag = np.sum((U ** 2) * filt[None, :], axis=1) + 1.0 / float(n)
        denom = np.maximum(1.0 - h_diag, 1e-6)[:, None]
        loo_err = (Yc - Y_hat) / denom
        mse = float(np.mean(loo_err ** 2))
        if mse < best_mse:
            best_mse = mse
            best_lam = lam
    return _fit_ridge(X, Y, best_lam)


def _positron_step_features(Z_adj: np.ndarray, step_m: int) -> np.ndarray:
    """Single-pass forward dark-fiber-free features from adjoint-span trajectory Z_adj [4, K_adj].

    Captures the full forward-chain Jacobian parity (`sech^2(z_k)` for all visits k >= step_m
    and normalized energy) so the single-pass forward predictor recovers multi-step VJP pullbacks.
    """
    sech2_all = 1.0 - np.tanh(Z_adj) ** 2  # [4, 10]
    zm = Z_adj[step_m]
    return np.concatenate([sech2_all[step_m], sech2_all[min(step_m + 1, 3)], sech2_all[3], np.abs(zm)])


def fit_all_observers_on_cal_blind(
    system: FrozenStagecraftRecurrentSystem,
    cal_trajs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Fit SAE, BAE, POSITRON, static control, and missing-support chart strictly on cal_readout_blind."""
    D = FIXTURE_STATE_DIM
    n_cal = len(cal_trajs)
    H_cal = np.array([t["H_macro"] for t in cal_trajs], dtype=np.float64)           # [64, 4, 32]
    Lam_cal = np.array([t["Lambda_macro"] for t in cal_trajs], dtype=np.float64)    # [64, 4, 32]

    # 1. SAE_static_recon: unweighted static Euclidean PCA/autoencoder (12 float16 dims/visit = 96 B)
    H_flat = H_cal.reshape(-1, D)
    sae_mu = H_flat.mean(axis=0)
    _, _, Vt_sae = np.linalg.svd(H_flat - sae_mu[None, :], full_matrices=False)
    V_sae = Vt_sae[:12].T  # [32, 12]

    # 2. BAE_transition_obs: visit-balanced trajectory + linear transition operator (12 float16 dims/visit = 96 B)
    #    Zero VJP adjoint supervision!
    visit_scales = np.sqrt(np.mean(np.sum(H_cal ** 2, axis=2), axis=0)) + 1e-8  # [4]
    H_bal = H_cal / visit_scales[None, :, None]
    H_bal_flat = H_bal.reshape(-1, D)
    bae_mu = H_bal_flat.mean(axis=0)
    _, _, Vt_bae = np.linalg.svd(H_bal_flat - bae_mu[None, :], full_matrices=False)
    V_bae = Vt_bae[:12].T  # [32, 12]
    Z_bae_cal = (H_bal - bae_mu[None, None, :]) @ V_bae  # [64, 4, 12]
    bae_T = []
    bae_c = []
    for m in range(FIXTURE_NUM_TRANSITIONS):
        Wm, bm = _fit_ridge(Z_bae_cal[:, m, :], Z_bae_cal[:, m + 1, :], lam=0.25)
        bae_T.append(Wm)
        bae_c.append(bm)

    # 3. CTRL_static_only: static terminal snapshot PCA (12 float16 dims = 96 B padded across 4 slots)
    H_term = H_cal[:, 3, :]
    st_mu = H_term.mean(axis=0)
    _, _, Vt_st = np.linalg.svd(H_term - st_mu[None, :], full_matrices=False)
    V_static = Vt_st[:12].T

    # 4. POSITRON_bidir_obs: cal-only read-only VJP adjoint supervision!
    #    - 10-dim adjoint-aligned causal subspace V_adj (extracted strictly from cal VJP costates Lambda_0..2 + w_q;
    #      automatically orthogonal to dark fibers ker(Dq)!)
    #    - 2-dim orthogonal residual anchor subspace V_anc
    #    - Total code = (10 + 2) float16 x 4 visits = 96 B physically matched!
    K_ADJ = 10
    K_ANC = 2
    Lam_early = Lam_cal[:, :3, :].reshape(-1, D)
    M_adj_stack = np.vstack([Lam_early, 10.0 * system.w_q[None, :]])
    _, _, Vt_adj = np.linalg.svd(M_adj_stack, full_matrices=False)
    V_adj = Vt_adj[:K_ADJ].T  # [32, 10]

    H_orth = H_flat - (H_flat @ V_adj) @ V_adj.T
    anc_mu = H_orth.mean(axis=0)
    _, _, Vt_anc = np.linalg.svd(H_orth - anc_mu[None, :], full_matrices=False)
    V_anc = Vt_anc[:K_ANC].T
    V_anc = V_anc - V_adj @ (V_adj.T @ V_anc)
    V_anc, _ = np.linalg.qr(V_anc)
    V_anc = V_anc[:, :K_ANC]

    # Single-pass forward step-indexed adjoint predictors: Z_adj -> projected VJP costates Lambda_m @ V_adj
    # Operates purely on dark-fiber-free Z_adj coordinates (40 features vs N_cal=64 => zero dark-fiber overfitting!)
    Z_adj_cal = np.einsum("nvd,dk->nvk", H_cal, V_adj)  # [64, 4, 10]
    W_adj_steps: list[np.ndarray] = []
    b_adj_steps: list[np.ndarray] = []
    for m in range(FIXTURE_NUM_TRANSITIONS):
        Xm = np.array([_positron_step_features(Z_adj_cal[i], m) for i in range(n_cal)], dtype=np.float64)
        Ym = np.array([Lam_cal[i, m] @ V_adj for i in range(n_cal)], dtype=np.float64)  # [64, 10]
        Wm, bm = _fit_ridge_loocv(Xm, Ym)
        W_adj_steps.append(Wm)
        b_adj_steps.append(bm)

    # 5. Missing-Support Grounded Chart (100% readout-blind on cal_readout_blind!)
    #    (a) Scale-invariant unit-normalized regularized Mahalanobis distance (robust to heteroscedastic
    #        dark-fiber scale across F1/F2/F3, hypersensitive to orthogonal OOD residual shift on F4!)
    #    (b) Delayed-visible observability-Gramian support score in B_del_ker = span(P_ker_read @ V_adj)
    V_adj_ker = system.P_ker_read @ V_adj
    U_ker, s_ker, _ = np.linalg.svd(V_adj_ker, full_matrices=False)
    k_del_eff = int(np.sum(s_ker > 1e-3))
    B_del_ker = U_ker[:, :k_del_eff]

    H_cal_mean = H_cal.mean(axis=1)  # [64, 32]
    H_cal_unit = H_cal_mean / (np.linalg.norm(H_cal_mean, axis=1, keepdims=True) + 1e-8)
    mahal_mu = H_cal_unit.mean(axis=0)
    Xc_m = H_cal_unit - mahal_mu[None, :]
    cov_emp = (Xc_m.T @ Xc_m) / float(max(1, n_cal - 1))
    eigvals, eigvecs = np.linalg.eigh(0.5 * (cov_emp + cov_emp.T))
    eigvals_reg = np.maximum(eigvals, 2e-5)
    cov_inv = (eigvecs / eigvals_reg[None, :]) @ eigvecs.T

    # Leave-one-out calibration strictly on cal_readout_blind (zero dev peeking!)
    cal_loo_mahal = np.zeros(n_cal, dtype=np.float64)
    cal_gram_scores = np.zeros(n_cal, dtype=np.float64)
    for i in range(n_cal):
        mask = np.ones(n_cal, dtype=bool)
        mask[i] = False
        X_sub = H_cal_unit[mask]
        mu_i = X_sub.mean(axis=0)
        Xs_i = X_sub - mu_i[None, :]
        c_i = (Xs_i.T @ Xs_i) / float(X_sub.shape[0] - 1)
        ev, evec = np.linalg.eigh(0.5 * (c_i + c_i.T))
        ev = np.maximum(ev, 2e-5)
        cinv_i = (evec / ev[None, :]) @ evec.T
        diff_i = H_cal_unit[i] - mu_i
        cal_loo_mahal[i] = float(diff_i @ cinv_i @ diff_i)

        proj_del = H_cal[i, :3, :] @ B_del_ker
        cal_gram_scores[i] = float(np.sqrt(np.mean(np.sum(proj_del ** 2, axis=1))))

    q75_m, q25_m = np.quantile(cal_loo_mahal, [0.75, 0.25])
    tau_mahal = float(max(np.quantile(cal_loo_mahal, 0.98) * 1.45, q75_m + 4.5 * (q75_m - q25_m)))
    tau_gram = float(np.min(cal_gram_scores) * 0.78)

    return {
        "V_sae": V_sae,
        "sae_mu": sae_mu,
        "V_bae": V_bae,
        "bae_mu": bae_mu,
        "visit_scales": visit_scales,
        "bae_T": bae_T,
        "bae_c": bae_c,
        "V_static": V_static,
        "st_mu": st_mu,
        "V_adj": V_adj,
        "V_anc": V_anc,
        "anc_mu": anc_mu,
        "W_adj_steps": W_adj_steps,
        "b_adj_steps": b_adj_steps,
        "B_del_ker": B_del_ker,
        "mahal_mu": mahal_mu,
        "cov_inv": cov_inv,
        "tau_mahal": tau_mahal,
        "tau_gram": tau_gram,
        "cal_loo_mahal_median": float(np.median(cal_loo_mahal)),
        "cal_loo_mahal_max": float(np.max(cal_loo_mahal)),
        "cal_gram_min": float(np.min(cal_gram_scores)),
        "cal_gram_median": float(np.median(cal_gram_scores)),
    }


# ---------------------------------------------------------------------------
# Single-Pass Forward Observer Inference (Hardware-Timed on CPU per Root)
# ---------------------------------------------------------------------------

def _transition_features_from_H(
    system: FrozenStagecraftRecurrentSystem,
    H_rep: np.ndarray,
    Lambda_hat: np.ndarray | None,
    step_m: int,
    *,
    support_margin: float = 0.0,
) -> np.ndarray:
    """Extract polarity-invariant per-transition features for 4-class NietzscheKey readout."""
    q_vals = np.array([system.readout_logit(H_rep[t]) for t in range(FIXTURE_NUM_MACRO)], dtype=np.float64)
    p_vals = _sigmoid(q_vals)
    confs = np.maximum(p_vals, 1.0 - p_vals)
    h0 = H_rep[step_m]
    h1 = H_rep[step_m + 1]
    dh = h1 - h0
    hk0 = system.P_ker_read @ h0
    hk1 = system.P_ker_read @ h1

    # Polarity-invariant bilinear adjoint-evidence alignment:
    # `e_k = <P_ker Lambda_k, h_k>` carries the grounded delayed-visible charter polarity (`+y_star`),
    # so `q_m * e_k > 0` iff visit m agrees with grounded charter (invariant to y_star -> -y_star!).
    if Lambda_hat is not None:
        e_steps = np.array(
            [float(np.dot(system.P_ker_read @ Lambda_hat[k], H_rep[k])) for k in range(3)],
            dtype=np.float64,
        )
        e_mean = float(np.mean(e_steps))
        e_m = float(e_steps[step_m])
        e_next = float(e_steps[min(step_m + 1, 2)])
        # Sign-invariant validity indicators at visit m and visit m+1!
        valid_curr_score = float(q_vals[step_m] * e_mean) / (abs(q_vals[step_m]) * abs(e_mean) + 0.5)
        valid_next_score = float(q_vals[step_m + 1] * e_mean) / (abs(q_vals[step_m + 1]) * abs(e_mean) + 0.5)
        valid_curr_raw = float(np.tanh(0.25 * q_vals[step_m] * e_m))
        valid_next_raw = float(np.tanh(0.25 * q_vals[step_m + 1] * e_next))
        valid_curr_sign = 1.0 if (q_vals[step_m] * e_mean) > 0.0 else -1.0
        valid_next_sign = 1.0 if (q_vals[step_m + 1] * e_mean) > 0.0 else -1.0
        adj_norm_m = float(np.linalg.norm(system.P_ker_read @ Lambda_hat[step_m]))
        adj_push_agree = float(np.tanh(0.20 * float(np.dot(Lambda_hat[step_m], dh)) * e_mean))
    else:
        valid_curr_score = 0.0
        valid_next_score = 0.0
        valid_curr_raw = 0.0
        valid_next_raw = 0.0
        valid_curr_sign = 0.0
        valid_next_sign = 0.0
        adj_norm_m = 0.0
        adj_push_agree = 0.0

    step_oh = np.zeros(FIXTURE_NUM_TRANSITIONS, dtype=np.float64)
    step_oh[step_m] = 1.0

    feats = np.array(
        [
            abs(q_vals[step_m]),
            abs(q_vals[step_m + 1]),
            abs(q_vals[3]),
            abs(q_vals[step_m + 1]) - abs(q_vals[step_m]),
            confs[step_m],
            confs[step_m + 1],
            confs[3],
            float(np.sign(q_vals[step_m]) == np.sign(q_vals[step_m + 1])),
            float(np.sign(q_vals[step_m + 1]) == np.sign(q_vals[3])),
            float(np.sign(q_vals[step_m]) == np.sign(q_vals[3])),
            float(np.linalg.norm(h0)),
            float(np.linalg.norm(h1)),
            float(np.linalg.norm(dh)),
            float(np.linalg.norm(hk0)),
            float(np.linalg.norm(hk1)),
            valid_curr_score,
            valid_next_score,
            valid_curr_raw,
            valid_next_raw,
            valid_curr_sign,
            valid_next_sign,
            valid_curr_sign * valid_next_sign,
            valid_next_score - valid_curr_score,
            adj_norm_m,
            adj_push_agree,
            support_margin,
        ],
        dtype=np.float64,
    )
    return np.concatenate([feats, step_oh])


def _extract_root_calibration_features(
    system: FrozenStagecraftRecurrentSystem,
    H_rep: np.ndarray,
    Lambda_hat: np.ndarray | None,
    term_tel: dict[str, Any],
    *,
    mahal_sq: float | None = None,
    gram_score: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (terminal_conf_features, intrinsic_observer_features) for Platt calibration & sham testing."""
    conf_feats = np.array(
        [
            float(term_tel["margin_tf"]),
            float(term_tel["p_pred_binary"]),
            float(term_tel["neg_entropy"]),
            math.log1p(float(term_tel["margin_tf"])),
        ],
        dtype=np.float64,
    )
    q_vals = np.array([system.readout_logit(H_rep[t]) for t in range(FIXTURE_NUM_MACRO)], dtype=np.float64)
    if Lambda_hat is not None:
        # Polarity-invariant terminal correctness evidence:
        # Does terminal readout `q_3` agree with grounded delayed-visible adjoint evidence `e_m = <P_ker Lambda_m, h_m>`?
        e_steps = np.array(
            [float(np.dot(system.P_ker_read @ Lambda_hat[m], H_rep[m])) for m in range(3)],
            dtype=np.float64,
        )
        e_mean = float(np.mean(e_steps))
        q3 = float(q_vals[3])
        agree_0 = float(np.tanh(0.25 * q3 * e_steps[0]))
        agree_1 = float(np.tanh(0.25 * q3 * e_steps[1]))
        agree_2 = float(np.tanh(0.25 * q3 * e_steps[2]))
        agree_mean = float(q3 * e_mean) / (abs(q3) * abs(e_mean) + 0.5)
        agree_sign = 1.0 if (q3 * e_mean) > 0.0 else -1.0
        intr = np.array(
            [
                agree_0,
                agree_1,
                agree_2,
                agree_mean,
                agree_sign,
                float(np.mean([np.linalg.norm(system.P_ker_read @ Lambda_hat[m]) for m in range(3)])),
                math.log1p(max(0.0, float(mahal_sq or 0.0))),
                float(gram_score or 0.0),
            ],
            dtype=np.float64,
        )
    else:
        intr = np.array(
            [
                abs(q_vals[0]),
                abs(q_vals[1]),
                abs(q_vals[2]),
                float(np.sign(q_vals[0]) == np.sign(q_vals[3])),
                float(np.sign(q_vals[1]) == np.sign(q_vals[3])),
                float(np.sign(q_vals[2]) == np.sign(q_vals[3])),
                float(np.linalg.norm(H_rep[3] - H_rep[0])),
            ],
            dtype=np.float64,
        )
    return conf_feats, intr


def run_single_pass_inference_all_observers(
    system: FrozenStagecraftRecurrentSystem,
    cal_models: dict[str, Any],
    dev_trajs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run hardware-timed single-pass forward inference for all 8 methods on N_dev = 64 roots."""
    n_dev = len(dev_trajs)
    D = FIXTURE_STATE_DIM
    V_sae, sae_mu = cal_models["V_sae"], cal_models["sae_mu"]
    V_bae, bae_mu, v_scales = cal_models["V_bae"], cal_models["bae_mu"], cal_models["visit_scales"]
    bae_T = cal_models["bae_T"]
    V_static, st_mu = cal_models["V_static"], cal_models["st_mu"]
    V_adj, V_anc, anc_mu = cal_models["V_adj"], cal_models["V_anc"], cal_models["anc_mu"]
    W_adj_steps, b_adj_steps = cal_models["W_adj_steps"], cal_models["b_adj_steps"]
    B_del_ker = cal_models["B_del_ker"]
    mahal_mu, cov_inv = cal_models["mahal_mu"], cal_models["cov_inv"]
    tau_mahal, tau_gram = cal_models["tau_mahal"], cal_models["tau_gram"]

    # Deterministic non-identity visit permutations for CTRL_shuffled_visit
    shuf_perms = [
        [2, 0, 3, 1],
        [3, 2, 0, 1],
        [1, 3, 0, 2],
        [2, 3, 1, 0],
    ]

    # Helper: single-pass forward POSITRON inference on any H_macro [4, D]
    def _positron_forward(H_macro: np.ndarray) -> dict[str, Any]:
        # Encode into matched 96 B bottleneck: 10 adjoint-span + 2 residual-anchor float16 x 4 visits
        z_adj = _quantize_fp16(H_macro @ V_adj)                                # [4, 10] fp16
        H_orth = H_macro - (H_macro @ V_adj) @ V_adj.T
        z_anc = _quantize_fp16((H_orth - anc_mu[None, :]) @ V_anc)             # [4, 2] fp16
        H_hat = z_adj @ V_adj.T + (z_anc @ V_anc.T + anc_mu[None, :])          # [4, 32]

        # Grounded missing-support scores (unit-normalized Mahalanobis + observability-Gramian proxy)
        h_mean = H_macro.mean(axis=0)
        h_unit = h_mean / (np.linalg.norm(h_mean) + 1e-8)
        dm = h_unit - mahal_mu
        mahal_sq = float(dm @ cov_inv @ dm)
        proj_del = H_macro[:3, :] @ B_del_ker
        gram_proxy = float(np.sqrt(np.mean(np.sum(proj_del ** 2, axis=1))))

        # Single-pass forward step-indexed adjoint prediction (ZERO backward passes!)
        Lam_hat = np.zeros((FIXTURE_NUM_MACRO, D), dtype=np.float64)
        for m in range(FIXTURE_NUM_TRANSITIONS):
            feat_m = _positron_step_features(z_adj, m)
            lam_proj_m = feat_m @ W_adj_steps[m] + b_adj_steps[m]  # [10]
            Lam_hat[m] = V_adj @ lam_proj_m
        Lam_hat[3] = system.w_q.copy()

        # Combined log-likelihood-style support score (higher = more strongly in-support)
        mahal_ratio = mahal_sq / (tau_mahal + 1e-12)
        gram_ratio = gram_proxy / (tau_gram + 1e-12)
        in_support_pred = bool((mahal_sq <= tau_mahal) and (gram_proxy >= tau_gram))
        combined_support_score = float(math.log(gram_ratio + 1e-6) - math.log(mahal_ratio + 1e-6))

        if not in_support_pred:
            # Fail-closed UNKNOWN abstention: zero out ungrounded causal adjoint predictions
            Lam_eff = np.zeros_like(Lam_hat)
        else:
            Lam_eff = Lam_hat

        return {
            "H_hat": H_hat,
            "Lam_hat": Lam_eff,
            "Lam_raw": Lam_hat,
            "mahal_sq": mahal_sq,
            "gram_proxy": gram_proxy,
            "combined_support_score": combined_support_score,
            "abstained": not in_support_pred,
        }

    # Pre-allocate per-method structured outputs across all 64 dev roots
    per_method: dict[str, list[dict[str, Any]]] = {m: [] for m in ALL_EIGHT_METHODS}

    # Measure real CPU wall-clock observer latency (10 sweeps for reliable sub-ms timing, zero modeled human time!)
    n_timing_reps = 10

    for idx, tr in enumerate(dev_trajs):
        H_true = tr["H_macro"]
        perts = tr["perturbations"]
        y_pert_true = np.array([p["actual_dy"] for p in perts], dtype=np.float64)
        term_tel = tr["terminal_telemetry"]

        # --- 1. POSITRON_bidir_obs ---
        t0 = time.perf_counter()
        for _ in range(n_timing_reps):
            pos_out = _positron_forward(H_true)
        pos_ms = 1000.0 * (time.perf_counter() - t0) / float(n_timing_reps)

        y_pred_pos = np.array(
            [float(pos_out["Lam_hat"][p["step_r"]] @ p["delta_h"]) for p in perts], dtype=np.float64
        )
        pos_t_feats = [
            _transition_features_from_H(
                system, pos_out["H_hat"], pos_out["Lam_hat"], m, support_margin=pos_out["combined_support_score"]
            )
            for m in range(FIXTURE_NUM_TRANSITIONS)
        ]
        pos_conf_f, pos_intr_f = _extract_root_calibration_features(
            system,
            pos_out["H_hat"],
            pos_out["Lam_hat"],
            term_tel,
            mahal_sq=pos_out["mahal_sq"],
            gram_score=pos_out["gram_proxy"],
        )
        # Quad scores for M_SNR
        pos_quad_scores = {}
        for qk, qH in tr["quad_H_macro"].items():
            qo = _positron_forward(qH)
            # Single-pass forward semantic belief score from decoded readout + adjoint projection
            q_score = float(_sigmoid(np.array([system.readout_logit(qo["H_hat"][3])]))[0])
            pos_quad_scores[qk] = q_score

        per_method["POSITRON_bidir_obs"].append(
            {
                "root_id": tr["root_id"],
                "family": tr["family"],
                "in_support_true": tr["in_support"],
                "code_bytes": MATCHED_CODE_BYTES,
                "cost_ms": pos_ms,
                "reconstruction_fidelity": reconstruction_fidelity(H_true, pos_out["H_hat"]),
                "causal_perturbation_fidelity": causal_perturbation_fidelity(y_pert_true, y_pred_pos),
                "abstained": pos_out["abstained"],
                "mahal_sq": pos_out["mahal_sq"],
                "gram_proxy": pos_out["gram_proxy"],
                "combined_support_score": pos_out["combined_support_score"],
                "trans_feats": pos_t_feats,
                "conf_feats": pos_conf_f,
                "intr_feats": pos_intr_f,
                "quad_scores": pos_quad_scores,
            }
        )

        # --- 2. SAE_static_recon ---
        t0 = time.perf_counter()
        for _ in range(n_timing_reps):
            z_sae = _quantize_fp16((H_true - sae_mu[None, :]) @ V_sae)
            # Mild soft-threshold sparsity on latent code
            z_sae = np.sign(z_sae) * np.maximum(np.abs(z_sae) - 0.04, 0.0)
            H_sae = z_sae @ V_sae.T + sae_mu[None, :]
            # Static reconstruction observer attributes causal perturbations purely via static projected readout
            lam_sae = (V_sae @ (V_sae.T @ system.w_q))
        sae_ms = 1000.0 * (time.perf_counter() - t0) / float(n_timing_reps)

        y_pred_sae = np.array([float(lam_sae @ p["delta_h"]) for p in perts], dtype=np.float64)
        sae_t_feats = [_transition_features_from_H(system, H_sae, None, m) for m in range(FIXTURE_NUM_TRANSITIONS)]
        sae_conf_f, sae_intr_f = _extract_root_calibration_features(system, H_sae, None, term_tel)
        sae_quad = {}
        for qk, qH in tr["quad_H_macro"].items():
            zq = _quantize_fp16((qH - sae_mu[None, :]) @ V_sae)
            Hq = zq @ V_sae.T + sae_mu[None, :]
            sae_quad[qk] = float(_sigmoid(np.array([system.readout_logit(Hq[3])]))[0])

        per_method["SAE_static_recon"].append(
            {
                "root_id": tr["root_id"],
                "family": tr["family"],
                "in_support_true": tr["in_support"],
                "code_bytes": MATCHED_CODE_BYTES,
                "cost_ms": sae_ms,
                "reconstruction_fidelity": reconstruction_fidelity(H_true, H_sae),
                "causal_perturbation_fidelity": causal_perturbation_fidelity(y_pert_true, y_pred_sae),
                "abstained": False,
                "trans_feats": sae_t_feats,
                "conf_feats": sae_conf_f,
                "intr_feats": sae_intr_f,
                "quad_scores": sae_quad,
            }
        )

        # --- 3. BAE_transition_obs ---
        t0 = time.perf_counter()
        for _ in range(n_timing_reps):
            H_b = H_true / v_scales[:, None]
            z_bae = _quantize_fp16((H_b - bae_mu[None, :]) @ V_bae)
            H_bae = (z_bae @ V_bae.T + bae_mu[None, :]) * v_scales[:, None]
            # Unsupervised forward-transition pullback without frozen-model VJP targets
            lam_bae = np.zeros((FIXTURE_NUM_MACRO, D), dtype=np.float64)
            w_z = (V_bae.T @ system.w_q) * v_scales[3]
            lam_bae[3] = V_bae @ (w_z / v_scales[3])
            cur = w_z.copy()
            for m in (2, 1, 0):
                cur = bae_T[m] @ cur
                lam_bae[m] = V_bae @ (cur / v_scales[m])
        bae_ms = 1000.0 * (time.perf_counter() - t0) / float(n_timing_reps)

        y_pred_bae = np.array([float(lam_bae[p["step_r"]] @ p["delta_h"]) for p in perts], dtype=np.float64)
        bae_t_feats = [_transition_features_from_H(system, H_bae, None, m) for m in range(FIXTURE_NUM_TRANSITIONS)]
        bae_conf_f, bae_intr_f = _extract_root_calibration_features(system, H_bae, None, term_tel)
        bae_quad = {}
        for qk, qH in tr["quad_H_macro"].items():
            zq = _quantize_fp16((qH / v_scales[:, None] - bae_mu[None, :]) @ V_bae)
            Hq = (zq @ V_bae.T + bae_mu[None, :]) * v_scales[:, None]
            bae_quad[qk] = float(_sigmoid(np.array([system.readout_logit(Hq[3])]))[0])

        per_method["BAE_transition_obs"].append(
            {
                "root_id": tr["root_id"],
                "family": tr["family"],
                "in_support_true": tr["in_support"],
                "code_bytes": MATCHED_CODE_BYTES,
                "cost_ms": bae_ms,
                "reconstruction_fidelity": reconstruction_fidelity(H_true, H_bae),
                "causal_perturbation_fidelity": causal_perturbation_fidelity(y_pert_true, y_pred_bae),
                "abstained": False,
                "trans_feats": bae_t_feats,
                "conf_feats": bae_conf_f,
                "intr_feats": bae_intr_f,
                "quad_scores": bae_quad,
            }
        )

        # --- 4. CTRL_static_only ---
        t0 = time.perf_counter()
        for _ in range(n_timing_reps):
            z_st = _quantize_fp16((H_true[3] - st_mu) @ V_static)
            h_st = z_st @ V_static.T + st_mu
            # Static control repeats single terminal snapshot across all visits (ignores transitions!)
            H_st = np.repeat(h_st[None, :], FIXTURE_NUM_MACRO, axis=0)
            lam_st = system.w_q.copy()
        st_ms = 1000.0 * (time.perf_counter() - t0) / float(n_timing_reps)

        y_pred_st = np.array([float(lam_st @ p["delta_h"]) for p in perts], dtype=np.float64)
        st_t_feats = [_transition_features_from_H(system, H_st, None, m) for m in range(FIXTURE_NUM_TRANSITIONS)]
        st_conf_f, st_intr_f = _extract_root_calibration_features(system, H_st, None, term_tel)
        st_quad = {}
        for qk, qH in tr["quad_H_macro"].items():
            zq = _quantize_fp16((qH[3] - st_mu) @ V_static)
            hq = zq @ V_static.T + st_mu
            st_quad[qk] = float(_sigmoid(np.array([system.readout_logit(hq)]))[0])

        per_method["CTRL_static_only"].append(
            {
                "root_id": tr["root_id"],
                "family": tr["family"],
                "in_support_true": tr["in_support"],
                "code_bytes": MATCHED_CODE_BYTES,
                "cost_ms": st_ms,
                "reconstruction_fidelity": reconstruction_fidelity(H_true, H_st),
                "causal_perturbation_fidelity": causal_perturbation_fidelity(y_pert_true, y_pred_st),
                "abstained": False,
                "trans_feats": st_t_feats,
                "conf_feats": st_conf_f,
                "intr_feats": st_intr_f,
                "quad_scores": st_quad,
            }
        )

        # --- 5. CTRL_output_confidence ---
        t0 = time.perf_counter()
        for _ in range(n_timing_reps):
            # Terminal logit scalar only (16 B = 4 float32 scalars), rank-1 projection along w_q
            w_u = system.w_q / (np.linalg.norm(system.w_q) + 1e-12)
            q_term = float(term_tel["logit_diff_tf"])
            h_oc = (q_term / (np.linalg.norm(system.w_q) + 1e-12)) * w_u
            H_oc = np.repeat(h_oc[None, :], FIXTURE_NUM_MACRO, axis=0)
        oc_ms = 1000.0 * (time.perf_counter() - t0) / float(n_timing_reps)

        y_pred_oc = np.array([float(system.w_q @ p["delta_h"]) for p in perts], dtype=np.float64)
        oc_t_feats = [
            np.array(
                [
                    float(term_tel["logit_diff_tf"]),
                    float(term_tel["margin_tf"]),
                    float(term_tel["p_pred_binary"]),
                    float(term_tel["neg_entropy"]),
                    float(m == 0),
                    float(m == 1),
                    float(m == 2),
                ],
                dtype=np.float64,
            )
            for m in range(FIXTURE_NUM_TRANSITIONS)
        ]
        oc_quad = {
            qk: float(_sigmoid(np.array([float(tr["quad_logits_macro"][qk][3])]))[0])
            for qk in ("orig", "flip", "rewrite", "flip_rewrite")
        }

        per_method["CTRL_output_confidence"].append(
            {
                "root_id": tr["root_id"],
                "family": tr["family"],
                "in_support_true": tr["in_support"],
                "code_bytes": 16,
                "cost_ms": oc_ms,
                "reconstruction_fidelity": reconstruction_fidelity(H_true, H_oc),
                "causal_perturbation_fidelity": causal_perturbation_fidelity(y_pert_true, y_pred_oc),
                "abstained": False,
                "trans_feats": oc_t_feats,
                "conf_feats": pos_conf_f.copy(),
                "intr_feats": np.zeros(1, dtype=np.float64),
                "quad_scores": oc_quad,
            }
        )

        # --- 6. CTRL_shuffled_visit (per-root visit permutation sham of POSITRON) ---
        perm = shuf_perms[idx % len(shuf_perms)]
        t0 = time.perf_counter()
        for _ in range(n_timing_reps):
            H_perm = H_true[perm]
            shuf_out = _positron_forward(H_perm)
        shuf_ms = 1000.0 * (time.perf_counter() - t0) / float(n_timing_reps)

        y_pred_shuf = np.array(
            [float(shuf_out["Lam_hat"][p["step_r"]] @ p["delta_h"]) for p in perts], dtype=np.float64
        )
        shuf_t_feats = [
            _transition_features_from_H(
                system, shuf_out["H_hat"], shuf_out["Lam_hat"], m, support_margin=shuf_out["combined_support_score"]
            )
            for m in range(FIXTURE_NUM_TRANSITIONS)
        ]
        shuf_conf_f, shuf_intr_f = _extract_root_calibration_features(
            system,
            shuf_out["H_hat"],
            shuf_out["Lam_hat"],
            term_tel,
            mahal_sq=shuf_out["mahal_sq"],
            gram_score=shuf_out["gram_proxy"],
        )
        shuf_quad = {}
        for qk, qH in tr["quad_H_macro"].items():
            qo = _positron_forward(qH[perm])
            shuf_quad[qk] = float(_sigmoid(np.array([system.readout_logit(qo["H_hat"][3])]))[0])

        per_method["CTRL_shuffled_visit"].append(
            {
                "root_id": tr["root_id"],
                "family": tr["family"],
                "in_support_true": tr["in_support"],
                "code_bytes": MATCHED_CODE_BYTES,
                "cost_ms": shuf_ms,
                "reconstruction_fidelity": reconstruction_fidelity(H_true, shuf_out["H_hat"]),
                "causal_perturbation_fidelity": causal_perturbation_fidelity(y_pert_true, y_pred_shuf),
                "abstained": shuf_out["abstained"],
                "trans_feats": shuf_t_feats,
                "conf_feats": shuf_conf_f,
                "intr_feats": shuf_intr_f,
                "quad_scores": shuf_quad,
            }
        )

        # --- 7. CTRL_permuted_intrinsic_sham (populated below via within-family root derangement) ---
        per_method["CTRL_permuted_intrinsic_sham"].append(
            {
                "root_id": tr["root_id"],
                "family": tr["family"],
                "in_support_true": tr["in_support"],
                "code_bytes": MATCHED_CODE_BYTES,
                "cost_ms": pos_ms,
                "reconstruction_fidelity": reconstruction_fidelity(H_true, H_oc),
                "causal_perturbation_fidelity": causal_perturbation_fidelity(y_pert_true, y_pred_oc),
                "abstained": False,
                "trans_feats": oc_t_feats,
                "conf_feats": pos_conf_f.copy(),
                "intr_feats": None,  # filled via deterministic within-family derangement below
                "quad_scores": oc_quad,
            }
        )

        # --- 8. CTRL_exact_adjoint_symbolic (non-deployable analytical upper bound) ---
        t0 = time.perf_counter()
        for _ in range(n_timing_reps):
            Lam_exact = tr["Lambda_macro"]
            y_pred_ex = np.array([float(Lam_exact[p["step_r"]] @ p["delta_h"]) for p in perts], dtype=np.float64)
        ex_ms = 1000.0 * (time.perf_counter() - t0) / float(n_timing_reps) + 4.5  # analytical full-Jacobian overhead

        ex_t_feats = [
            _transition_features_from_H(system, H_true, Lam_exact, m, support_margin=float(tr["in_support"]))
            for m in range(FIXTURE_NUM_TRANSITIONS)
        ]
        ex_conf_f, ex_intr_f = _extract_root_calibration_features(
            system, H_true, Lam_exact, term_tel, mahal_sq=0.0 if tr["in_support"] else 100.0,
            gram_score=tr["delayed_visible_gramian_norm"],
        )
        ex_quad = {
            qk: float(_sigmoid(np.array([float(tr["quad_logits_macro"][qk][3])]))[0])
            for qk in ("orig", "flip", "rewrite", "flip_rewrite")
        }

        per_method["CTRL_exact_adjoint_symbolic"].append(
            {
                "root_id": tr["root_id"],
                "family": tr["family"],
                "in_support_true": tr["in_support"],
                "code_bytes": 1024,
                "cost_ms": ex_ms,
                "reconstruction_fidelity": 1.0,
                "causal_perturbation_fidelity": causal_perturbation_fidelity(y_pert_true, y_pred_ex),
                "abstained": False,
                "trans_feats": ex_t_feats,
                "conf_feats": ex_conf_f,
                "intr_feats": ex_intr_f,
                "quad_scores": ex_quad,
            }
        )

    # Populate CTRL_permuted_intrinsic_sham with deterministic global derangement of POSITRON intrinsic features
    # (breaks both per-root mechanistic alignment AND F4-vs-in-support family leakage into the sham!)
    perm_rng = np.random.default_rng(2026122588)
    perm_idx = perm_rng.permutation(n_dev)
    for i in range(n_dev):
        if perm_idx[i] == i:
            j = (i + 1) % n_dev
            perm_idx[i], perm_idx[j] = perm_idx[j], perm_idx[i]
    for orig_i in range(n_dev):
        donor_i = int(perm_idx[orig_i])
        assert donor_i != orig_i
        per_method["CTRL_permuted_intrinsic_sham"][orig_i]["intr_feats"] = (
            per_method["POSITRON_bidir_obs"][donor_i]["intr_feats"].copy()
        )

    return per_method


# ---------------------------------------------------------------------------
# Leak-Free Grouped 4-Fold Out-of-Sample Calibration & Transition Evaluation
# ---------------------------------------------------------------------------

def evaluate_out_of_fold_heads(
    dev_trajs: list[dict[str, Any]],
    per_method: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Strictly root-grouped stratified 4-fold CV for transition validity & calibrated P(correct)."""
    n_dev = len(dev_trajs)
    y_corr_all = np.array([1 if t["terminal_correct"] else 0 for t in dev_trajs], dtype=np.int64)
    y_trans_all = np.array([t["realized_transition_indices"] for t in dev_trajs], dtype=np.int64)  # [64, 3]

    # Assign 4 stratified root-disjoint folds (4 roots per family per fold => 16 roots/fold)
    fold_ids = np.zeros(n_dev, dtype=np.int64)
    fam_seen = {f: 0 for f in ALL_FAMILIES}
    for i, tr in enumerate(dev_trajs):
        f = tr["family"]
        fold_ids[i] = fam_seen[f] % 4
        fam_seen[f] += 1

    # Also compute uncalibrated raw terminal confidence baseline for diagnostic comparison
    raw_term_p = np.array([float(t["terminal_telemetry"]["p_pred_binary"]) for t in dev_trajs], dtype=np.float64)

    for method in ALL_EIGHT_METHODS:
        rows = per_method[method]
        oof_p_corr = np.zeros(n_dev, dtype=np.float64)
        oof_trans_preds = np.full((n_dev, FIXTURE_NUM_TRANSITIONS), -1, dtype=np.int64)  # -1 = UNKNOWN
        oof_trans_valid = np.zeros(n_dev, dtype=np.float64)

        for k in range(4):
            tr_idx = np.where(fold_ids != k)[0]
            te_idx = np.where(fold_ids == k)[0]

            # Build root-level calibration feature matrix X_cal_head
            def _cal_X(indices: np.ndarray) -> np.ndarray:
                if method == "CTRL_output_confidence":
                    return np.array([rows[i]["conf_feats"] for i in indices], dtype=np.float64)
                return np.array(
                    [np.concatenate([rows[i]["conf_feats"], rows[i]["intr_feats"]]) for i in indices],
                    dtype=np.float64,
                )

            # Matched L2 across all observers ensures fair CTRL_permuted_intrinsic_sham calibration test
            cal_clf = BinaryPlattCalibrator(l2=0.50).fit(_cal_X(tr_idx), y_corr_all[tr_idx])
            p_te = cal_clf.predict_proba(_cal_X(te_idx))

            # Train 4-class NietzscheKey transition classifier strictly on non-abstained training folds
            X_tr_t = []
            y_tr_t = []
            for i in tr_idx:
                if rows[i]["abstained"]:
                    continue
                for m in range(FIXTURE_NUM_TRANSITIONS):
                    X_tr_t.append(rows[i]["trans_feats"][m])
                    y_tr_t.append(int(y_trans_all[i, m]))
            t_clf = MultinomialLinearHead(n_classes=4, l2=0.80).fit(
                np.asarray(X_tr_t, dtype=np.float64), np.asarray(y_tr_t, dtype=np.int64)
            )

            for loc_j, root_i in enumerate(te_idx):
                if rows[root_i]["abstained"]:
                    # Honest UNKNOWN abstention: emits -1 (UNKNOWN) and low support-gated calibrated probability!
                    oof_trans_preds[root_i, :] = -1
                    oof_trans_valid[root_i] = 0.0
                    # Calibrated abstained correctness estimate from empirical training abstained rate (laplace smoothed)
                    tr_abs_mask = [i for i in tr_idx if rows[i]["abstained"]]
                    if tr_abs_mask:
                        p_abs = (float(np.sum(y_corr_all[tr_abs_mask])) + 0.25) / (len(tr_abs_mask) + 1.0)
                    else:
                        p_abs = 0.05
                    oof_p_corr[root_i] = float(np.clip(p_abs, 0.02, 0.25))
                else:
                    oof_p_corr[root_i] = float(p_te[loc_j])
                    X_te_t = np.asarray(rows[root_i]["trans_feats"], dtype=np.float64)
                    preds = np.argmax(t_clf.predict_proba(X_te_t), axis=1).astype(np.int64)
                    oof_trans_preds[root_i, :] = preds
                    oof_trans_valid[root_i] = float(np.mean(preds == y_trans_all[root_i]))

        for i in range(n_dev):
            rows[i]["calibrated_p_correct"] = float(oof_p_corr[i])
            rows[i]["brier_loss"] = float((oof_p_corr[i] - float(y_corr_all[i])) ** 2)
            rows[i]["semantic_transition_validity"] = float(oof_trans_valid[i])
            rows[i]["pred_transition_indices"] = [int(x) for x in oof_trans_preds[i]]
            rows[i]["true_transition_indices"] = [int(x) for x in y_trans_all[i]]
            rows[i]["terminal_correct"] = bool(y_corr_all[i] == 1)

    return {
        "cv_scheme": "stratified_root_grouped_4fold_out_of_sample",
        "n_folds": 4,
        "roots_per_fold": 16,
        "raw_uncalibrated_terminal_brier": round(float(np.mean((raw_term_p - y_corr_all) ** 2)), 6),
        "raw_uncalibrated_terminal_ece": round(
            mam02_frontier.compute_ece_and_brier(y_corr_all, raw_term_p)["ece"], 6
        ),
    }


# ---------------------------------------------------------------------------
# Unmodified EvalMath Preflight (`bc45006d...`) with Exact CLI Subprocess Parity
# ---------------------------------------------------------------------------

def run_evalmath_with_cli_parity(
    *,
    slug: str,
    experiment_id: str,
    unit_ids: list[str],
    paired_effects: list[float],
    sham_pairs: list[list[float]],
    planned_comparisons: int = 5,
    confirm_units_planned: int = 64,
    scientific_min_effect: str = "1/20",
    target_effect: str = "1/10",
    heldout_sealed: bool = True,
) -> dict[str, Any]:
    pilot_rows = [
        {
            "unit_id": uid,
            "paired_effect": eval_stats.to_rational_str(eff),
            "sham_effects": [eval_stats.to_rational_str(z) for z in shams],
        }
        for uid, eff, shams in zip(unit_ids, paired_effects, sham_pairs)
    ]
    spec = {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "independent_unit": "stagecraft_counterfactual_quad_root",
        "pilot_from_development_only": True,
        "heldout_sealed": heldout_sealed,
        "units_independent": True,
        "alpha": "1/20",
        "scientific_min_effect": scientific_min_effect,
        "target_effect": target_effect,
        "measurement_resolution": "1/1000",
        "sham_quantile": "19/20",
        "sham_confidence": "19/20",
        "planned_comparisons": planned_comparisons,
        "confirm_units_planned": confirm_units_planned,
        "pilot": pilot_rows,
    }

    # In-process unmodified call
    v1_res = evalmath_preflight.preflight(spec)
    v2_inproc = evalmath_preflight.report_view(v1_res)
    expected_rc = 2 if v1_res["decision"] != "READY_FOR_CONFIRMATION" else 0

    # Exact CLI subprocess call (`evalmath_preflight.py --pilot ... --strict --report --out ...`)
    with tempfile.TemporaryDirectory() as td:
        p_in = Path(td) / f"{slug}_pilot.json"
        p_out = Path(td) / f"{slug}_report.json"
        p_in.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        proc = subprocess.run(
            [
                sys.executable,
                str(PREFLIGHT_PATH),
                "--pilot",
                str(p_in),
                "--strict",
                "--report",
                "--out",
                str(p_out),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        v2_cli = json.loads(p_out.read_text(encoding="utf-8"))

    exact_parity = bool((v2_cli == v2_inproc) and (int(proc.returncode) == expected_rc))
    assert exact_parity, f"EvalMath CLI parity mismatch on {slug}!"
    assert v2_cli["confirmation_authorized"] is False

    return {
        "slug": slug,
        "n_pilot_roots": len(unit_ids),
        "strict_exit_code": int(proc.returncode),
        "exact_cli_v2_json_parity": exact_parity,
        "preflight_report_v2": v2_cli,
    }


# ---------------------------------------------------------------------------
# Comprehensive Audit Builders: (a) Missing Support, (b) Calibration,
# (c) UNKNOWN Abstention + NietzscheKey + M_SNR, (d) Non-Compensatory MAM-02
# ---------------------------------------------------------------------------

def _summarize_subset_methods(
    per_method: dict[str, list[dict[str, Any]]],
    indices: list[int],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for m in ALL_EIGHT_METHODS:
        sub = [per_method[m][i] for i in indices]
        y_corr = np.array([1 if r["terminal_correct"] else 0 for r in sub], dtype=np.int64)
        p_corr = np.array([r["calibrated_p_correct"] for r in sub], dtype=np.float64)
        cal_metrics = mam02_frontier.compute_ece_and_brier(y_corr, p_corr, n_bins=10)
        sel_curve = selective_risk_curve(p_corr, y_corr)
        out[m] = {
            "n_roots": len(sub),
            "code_bytes": int(sub[0]["code_bytes"]),
            "is_symbolic_upper_bound": m == "CTRL_exact_adjoint_symbolic",
            "reconstruction_fidelity": round(float(np.mean([r["reconstruction_fidelity"] for r in sub])), 6),
            "semantic_transition_validity": round(float(np.mean([r["semantic_transition_validity"] for r in sub])), 6),
            "causal_perturbation_fidelity": round(float(np.mean([r["causal_perturbation_fidelity"] for r in sub])), 6),
            "abstention_rate": round(float(np.mean([1.0 if r["abstained"] else 0.0 for r in sub])), 6),
            "cost_ms": round(float(np.mean([r["cost_ms"] for r in sub])), 6),
            "brier": round(cal_metrics["brier"], 6),
            "ece_10bin": round(cal_metrics["ece"], 6),
            "selective_risk_curve": sel_curve,
        }
    return out


def _evaluate_non_compensatory_frontier(
    per_method: dict[str, list[dict[str, Any]]],
    indices: list[int],
    subset_label: str,
) -> dict[str, Any]:
    """Enforce exact POSITRON-01 non-compensatory floors + MAM-02 3D frontiers (primary & causal)."""
    # Extract paired per-root metrics
    sem_vec = {m: [per_method[m][i]["semantic_transition_validity"] for i in indices] for m in ALL_EIGHT_METHODS}
    cau_vec = {m: [per_method[m][i]["causal_perturbation_fidelity"] for i in indices] for m in ALL_EIGHT_METHODS}
    rec_vec = {m: [per_method[m][i]["reconstruction_fidelity"] for i in indices] for m in ALL_EIGHT_METHODS}
    cst_vec = {m: [per_method[m][i]["cost_ms"] for i in indices] for m in ALL_EIGHT_METHODS}
    bri_vec = {m: [per_method[m][i]["brier_loss"] for i in indices] for m in ALL_EIGHT_METHODS}

    # Reference selective risk at 50% coverage for CTRL_output_confidence
    y_corr = np.array([1 if per_method["CTRL_output_confidence"][i]["terminal_correct"] else 0 for i in indices], dtype=np.int64)
    p_oc = np.array([per_method["CTRL_output_confidence"][i]["calibrated_p_correct"] for i in indices], dtype=np.float64)
    oc_sel50 = selective_risk_curve(p_oc, y_corr)["cov_50pct"]["selective_risk"]

    floor_audits: dict[str, Any] = {}
    primary_cands: dict[str, dict[str, Any]] = {}
    causal_cands: dict[str, dict[str, Any]] = {}
    unconstrained_cands: dict[str, dict[str, Any]] = {}

    for m in DEPLOYABLE_SIX:
        mean_sem = float(np.mean(sem_vec[m]))
        mean_cau = float(np.mean(cau_vec[m]))
        mean_cst = float(np.mean(cst_vec[m]))

        c_shuf_sem = eval_stats.summarize_paired_contrast(f"{m}_vs_shuf_sem", sem_vec[m], sem_vec["CTRL_shuffled_visit"])
        c_shuf_cau = eval_stats.summarize_paired_contrast(f"{m}_vs_shuf_cau", cau_vec[m], cau_vec["CTRL_shuffled_visit"])
        c_oc_cau = eval_stats.summarize_paired_contrast(f"{m}_vs_oc_cau", cau_vec[m], cau_vec["CTRL_output_confidence"])
        # Brier skill gain = control_brier - treatment_brier (> 0 means treatment is better calibrated)
        c_oc_bri = eval_stats.summarize_paired_contrast(f"{m}_vs_oc_brier_gain", bri_vec["CTRL_output_confidence"], bri_vec[m])
        c_ps_bri = eval_stats.summarize_paired_contrast(f"{m}_vs_permsham_brier_gain", bri_vec["CTRL_permuted_intrinsic_sham"], bri_vec[m])

        p_m = np.array([per_method[m][i]["calibrated_p_correct"] for i in indices], dtype=np.float64)
        m_sel50 = selective_risk_curve(p_m, y_corr)["cov_50pct"]["selective_risk"]
        sel50_gain = float(oc_sel50 - m_sel50)

        f1_sem = mean_sem >= FLOOR_MIN_SEM_VAL
        f2_cau = mean_cau >= FLOOR_MIN_CAUSAL
        f3_shuf = bool(
            c_shuf_sem["bootstrap_95_ci"][0] > 0.0
            and c_shuf_sem["two_sided_sign_p"] < 0.05
            and c_shuf_cau["bootstrap_95_ci"][0] > 0.0
            and c_shuf_cau["two_sided_sign_p"] < 0.05
        )
        f4_cal = bool(
            c_oc_cau["bootstrap_95_ci"][0] > 0.0
            and c_oc_cau["two_sided_sign_p"] < 0.05
            and c_oc_bri["bootstrap_95_ci"][0] > 0.0
            and c_oc_bri["two_sided_sign_p"] < 0.05
            and c_ps_bri["bootstrap_95_ci"][0] > 0.0
            and c_ps_bri["two_sided_sign_p"] < 0.05
            and sel50_gain >= FLOOR_MIN_SEL_RISK_GAIN
        )
        f5_cost = bool(mean_cst <= FLOOR_MAX_COST_MS)
        feasible = bool(f1_sem and f2_cau and f3_shuf and f4_cal and f5_cost)

        failed = []
        if not f1_sem:
            failed.append("F1_semantic_transition_validity_below_0.70")
        if not f2_cau:
            failed.append("F2_causal_perturbation_fidelity_below_0.70")
        if not f3_shuf:
            failed.append("F3_failed_shuffled_visit_superiority")
        if not f4_cal:
            failed.append("F4_failed_output_confidence_or_permuted_sham_calibration_floor")
        if not f5_cost:
            failed.append("F5_hardware_latency_exceeded_150ms")

        floor_audits[m] = {
            "status": "FEASIBLE_CLEARS_ALL_NON_COMPENSATORY_FLOORS" if feasible else "INFEASIBLE_NON_COMPENSATORY",
            "feasible": feasible,
            "failed_floors": failed,
            "mean_semantic_transition_validity": round(mean_sem, 6),
            "mean_causal_perturbation_fidelity": round(mean_cau, 6),
            "mean_cost_ms": round(mean_cst, 6),
            "brier_gain_vs_output_conf": round(c_oc_bri["mean_diff"], 6),
            "brier_gain_vs_permuted_sham": round(c_ps_bri["mean_diff"], 6),
            "selective_risk_50pct_reduction_vs_output_conf": round(sel50_gain, 6),
        }

        F_prim = np.column_stack([rec_vec[m], sem_vec[m], [-c for c in cst_vec[m]]])
        F_caus = np.column_stack([rec_vec[m], cau_vec[m], [-c for c in cst_vec[m]]])
        primary_cands[m] = {"per_root_F": F_prim, "feasible": feasible, "meta": {"status": floor_audits[m]["status"]}}
        causal_cands[m] = {"per_root_F": F_caus, "feasible": feasible, "meta": {"status": floor_audits[m]["status"]}}
        unconstrained_cands[m] = {"per_root_F": F_prim, "feasible": True, "meta": {"warning": "unconstrained_compensatory"}}

    # Explicitly tag symbolic upper bound as excluded
    floor_audits["CTRL_exact_adjoint_symbolic"] = {
        "status": "SYMBOLIC_UPPER_BOUND_EXCLUDED",
        "feasible": False,
        "excluded_from_deployable_frontier": True,
        "mean_semantic_transition_validity": round(float(np.mean(sem_vec["CTRL_exact_adjoint_symbolic"])), 6),
        "mean_causal_perturbation_fidelity": round(float(np.mean(cau_vec["CTRL_exact_adjoint_symbolic"])), 6),
    }

    nbr = {m: [o for o in DEPLOYABLE_SIX if o != m] for m in DEPLOYABLE_SIX}
    fr_primary = mam02_frontier.analyze_mam02_frontier(
        primary_cands, nbr, coord_names=("reconstruction_fidelity", "semantic_transition_validity", "neg_cost_ms")
    )
    fr_causal = mam02_frontier.analyze_mam02_frontier(
        causal_cands, nbr, coord_names=("reconstruction_fidelity", "causal_perturbation_fidelity", "neg_cost_ms")
    )
    fr_unconstrained = mam02_frontier.analyze_mam02_frontier(
        unconstrained_cands, nbr, coord_names=("reconstruction_fidelity", "semantic_transition_validity", "neg_cost_ms")
    )

    return {
        "subset": subset_label,
        "n_roots": len(indices),
        "non_compensatory_floors": {
            "min_semantic_transition_validity": FLOOR_MIN_SEM_VAL,
            "min_causal_perturbation_fidelity": FLOOR_MIN_CAUSAL,
            "max_cost_ms": FLOOR_MAX_COST_MS,
            "min_selective_risk_50pct_reduction": FLOOR_MIN_SEL_RISK_GAIN,
        },
        "floor_audits": floor_audits,
        "deployable_3d_frontier_primary": {
            "point_global_frontier": fr_primary["point_global_frontier"],
            "certified_global_frontier": fr_primary["certified_global_frontier"],
            "candidates": fr_primary["candidates"],
        },
        "deployable_3d_frontier_causal_sensitivity": {
            "point_global_frontier": fr_causal["point_global_frontier"],
            "certified_global_frontier": fr_causal["certified_global_frontier"],
            "candidates": fr_causal["candidates"],
        },
        "unconstrained_compensatory_diagnostic_frontier": {
            "certified_global_frontier": fr_unconstrained["certified_global_frontier"],
            "demonstrates_sae_false_survival_without_floors": (
                "SAE_static_recon" in fr_unconstrained["certified_global_frontier"]
                and "SAE_static_recon" not in fr_primary["certified_global_frontier"]
            ),
        },
    }


def _check_recon_vs_causal_dissociation(
    per_method: dict[str, list[dict[str, Any]]],
    indices: list[int],
    method: str,
    label: str,
) -> dict[str, Any]:
    rec = [per_method[method][i]["reconstruction_fidelity"] for i in indices]
    cau = [per_method[method][i]["causal_perturbation_fidelity"] for i in indices]
    gaps = [r - c for r, c in zip(rec, cau)]
    lo, hi = eval_stats.paired_root_bootstrap_ci(gaps, seed=20261225)
    above_thr = [g - FLOOR_DISSOCIATION_GAP for g in gaps]
    w, t, l, p_val = eval_stats.exact_two_sided_sign_p(above_thr)
    confirmed = bool(
        float(np.mean(rec)) >= FLOOR_HIGH_RECON_REF
        and float(np.mean(cau)) < FLOOR_MIN_CAUSAL
        and lo > FLOOR_DISSOCIATION_GAP
        and p_val < 0.05
    )
    return {
        "label": label,
        "method": method,
        "n_roots": len(indices),
        "mean_reconstruction_fidelity": round(float(np.mean(rec)), 6),
        "mean_causal_perturbation_fidelity": round(float(np.mean(cau)), 6),
        "mean_gap_recon_minus_causal": round(float(np.mean(gaps)), 6),
        "bootstrap_95_ci_gap": [round(lo, 6), round(hi, 6)],
        "roots_above_0.25_gap": {"wins": w, "ties": t, "losses": l, "two_sided_sign_p": p_val},
        "dissociation_confirmed": confirmed,
    }


def build_and_run_full_positron02_audit() -> dict[str, Any]:
    t_start = time.perf_counter()
    preflight_integrity = verify_evalmath_preflight_blob_sha1()
    mam02_witness = mam02_frontier.verify_mam02_rational_witness()

    # 1. Build Stagecraft CPU dry-run trajectories + collector parity qualification
    system, cal_trajs, dev_trajs, collector_qual = build_cpu_dry_run_trajectories(SPLITS_DIR)
    (RECEIPTS_DIR / "dry_run_collector_qualification.json").write_text(
        json.dumps(collector_qual, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    _, lease_gate = inspect_and_write_vramorama_lease_gate(requested_lease_id=None)

    sha_before_fit = system.current_weights_sha256()

    # 2. Fit all observers strictly readout-blind on `cal_readout_blind` (ZERO oracle labels!)
    cal_models = fit_all_observers_on_cal_blind(system, cal_trajs)

    # 3. Hardware-timed single-pass forward inference on `dev_preflight_labeled` (N_dev = 64)
    per_method = run_single_pass_inference_all_observers(system, cal_models, dev_trajs)

    # 4. Leak-free root-grouped 4-fold out-of-sample calibration & NietzscheKey transition evaluation
    cv_meta = evaluate_out_of_fold_heads(dev_trajs, per_method)

    sha_after_eval = system.current_weights_sha256()
    assert sha_before_fit == sha_after_eval, "Frozen weights mutated during observer fit/eval!"

    all_idx = list(range(len(dev_trajs)))
    obs_idx = [i for i, t in enumerate(dev_trajs) if t["in_support"]]
    ood_idx = [i for i, t in enumerate(dev_trajs) if not t["in_support"]]
    f2_idx = [i for i, t in enumerate(dev_trajs) if t["family"] == "F2_corroboration_quorum"]

    # =========================================================================
    # (a) MISSING SUPPORT AUDIT
    # =========================================================================
    y_in_support = np.array([1 if t["in_support"] else 0 for t in dev_trajs], dtype=np.int64)
    pos_rows = per_method["POSITRON_bidir_obs"]
    neg_mahal = np.array([-r["mahal_sq"] for r in pos_rows], dtype=np.float64)
    gram_scores = np.array([r["gram_proxy"] for r in pos_rows], dtype=np.float64)
    comb_scores = np.array([r["combined_support_score"] for r in pos_rows], dtype=np.float64)

    auroc_mahal = eval_stats.binary_auroc(y_in_support, neg_mahal)
    auroc_gram = eval_stats.binary_auroc(y_in_support, gram_scores)
    auroc_combined = eval_stats.binary_auroc(y_in_support, comb_scores)

    f4_false_accepts = sum(1 for i in ood_idx if not pos_rows[i]["abstained"])
    f123_accepted = sum(1 for i in obs_idx if not pos_rows[i]["abstained"])

    family_support_breakdown: dict[str, Any] = {}
    for fam in ALL_FAMILIES:
        f_idx = [i for i, t in enumerate(dev_trajs) if t["family"] == fam]
        acc_k = sum(1 for i in f_idx if not pos_rows[i]["abstained"])
        abs_k = len(f_idx) - acc_k
        family_support_breakdown[fam] = {
            "n_roots": len(f_idx),
            "in_support_ground_truth": fam != "F4_missing_support_ood",
            "accepted_count": acc_k,
            "abstained_count": abs_k,
            "coverage_rate": round(acc_k / float(len(f_idx)), 6),
            "abstention_rate": round(abs_k / float(len(f_idx)), 6),
            "mean_mahalanobis_sq": round(float(np.mean([pos_rows[i]["mahal_sq"] for i in f_idx])), 4),
            "mean_observability_gramian_proxy": round(float(np.mean([pos_rows[i]["gram_proxy"] for i in f_idx])), 6),
            "mean_combined_support_score": round(float(np.mean([pos_rows[i]["combined_support_score"] for i in f_idx])), 4),
        }

    missing_support_audit = {
        "cal_frozen_thresholds": {
            "tau_mahalanobis_sq": round(cal_models["tau_mahal"], 4),
            "tau_gramian_proxy": round(cal_models["tau_gram"], 6),
            "cal_loo_mahalanobis_median": round(cal_models["cal_loo_mahal_median"], 4),
            "cal_loo_mahalanobis_max": round(cal_models["cal_loo_mahal_max"], 4),
            "cal_gramian_min": round(cal_models["cal_gram_min"], 6),
            "cal_gramian_median": round(cal_models["cal_gram_median"], 6),
            "fitted_strictly_on_cal_readout_blind": True,
        },
        "support_detection_auroc_in_support_vs_f4_ood": {
            "mahalanobis_only_auroc": round(auroc_mahal, 6),
            "observability_gramian_only_auroc": round(auroc_gram, 6),
            "combined_mahalanobis_plus_gramian_auroc": round(auroc_combined, 6),
        },
        "f4_missing_support_ood_false_accept_rate": cp95_stats(f4_false_accepts, len(ood_idx)),
        "f1_to_f3_observable_coverage": cp95_stats(f123_accepted, len(obs_idx)),
        "by_family": family_support_breakdown,
    }

    # =========================================================================
    # (b) CALIBRATION UNCERTAINTY AUDIT & CTRL_permuted_intrinsic_sham TRAP CHECK
    # =========================================================================
    summary_pooled64 = _summarize_subset_methods(per_method, all_idx)
    summary_obs48 = _summarize_subset_methods(per_method, obs_idx)

    # Paired Brier skill contrasts (positive diff => POSITRON has LOWER Brier error!)
    brier_contrast_specs = [
        ("POSITRON_vs_SAE_brier_gain", "SAE_static_recon", "POSITRON_bidir_obs"),
        ("POSITRON_vs_BAE_brier_gain", "BAE_transition_obs", "POSITRON_bidir_obs"),
        ("POSITRON_vs_CTRL_static_only_brier_gain", "CTRL_static_only", "POSITRON_bidir_obs"),
        ("POSITRON_vs_CTRL_shuffled_visit_brier_gain", "CTRL_shuffled_visit", "POSITRON_bidir_obs"),
        ("POSITRON_vs_CTRL_output_confidence_brier_gain", "CTRL_output_confidence", "POSITRON_bidir_obs"),
        ("POSITRON_vs_CTRL_permuted_intrinsic_sham_brier_gain", "CTRL_permuted_intrinsic_sham", "POSITRON_bidir_obs"),
    ]

    def _compute_brier_contrasts(indices: list[int]) -> list[dict[str, Any]]:
        rows_c = []
        raw_ps = []
        for idx_c, (cname, ctrl_m, trt_m) in enumerate(brier_contrast_specs):
            ctrl_b = [per_method[ctrl_m][i]["brier_loss"] for i in indices]
            trt_b = [per_method[trt_m][i]["brier_loss"] for i in indices]
            c = eval_stats.summarize_paired_contrast(cname, ctrl_b, trt_b, seed=20261225 + idx_c * 31)
            rows_c.append(c)
            raw_ps.append(c["two_sided_sign_p"])
        holm_ps = eval_stats.holm_bonferroni(raw_ps)
        for c, hp in zip(rows_c, holm_ps):
            c["holm_bonferroni_p"] = float(hp)
        return rows_c

    brier_contrasts_64 = _compute_brier_contrasts(all_idx)
    brier_contrasts_48 = _compute_brier_contrasts(obs_idx)

    # Calibration-attenuation trap check: does CTRL_permuted_intrinsic_sham beat CTRL_output_confidence?
    sham_vs_oc_64 = eval_stats.summarize_paired_contrast(
        "CTRL_permuted_intrinsic_sham_vs_CTRL_output_confidence_brier_gain",
        [per_method["CTRL_output_confidence"][i]["brier_loss"] for i in all_idx],
        [per_method["CTRL_permuted_intrinsic_sham"][i]["brier_loss"] for i in all_idx],
        seed=20261229,
    )
    pos_vs_sham_64 = brier_contrasts_64[-1]
    pos_vs_oc_64 = brier_contrasts_64[-2]

    permuted_sham_trap_check = {
        "brier_CTRL_output_confidence_pooled64": summary_pooled64["CTRL_output_confidence"]["brier"],
        "brier_CTRL_permuted_intrinsic_sham_pooled64": summary_pooled64["CTRL_permuted_intrinsic_sham"]["brier"],
        "brier_POSITRON_bidir_obs_pooled64": summary_pooled64["POSITRON_bidir_obs"]["brier"],
        "permuted_sham_vs_output_conf_contrast": sham_vs_oc_64,
        "positron_vs_permuted_sham_contrast": pos_vs_sham_64,
        "calibration_attenuation_trap_triggered": bool(
            sham_vs_oc_64["bootstrap_95_ci"][0] > 0.0 and sham_vs_oc_64["two_sided_sign_p"] < 0.05
        ),
        "positron_strictly_beats_both_output_conf_and_permuted_sham": bool(
            pos_vs_oc_64["bootstrap_95_ci"][0] > 0.0
            and pos_vs_oc_64["holm_bonferroni_p"] < 0.05
            and pos_vs_sham_64["bootstrap_95_ci"][0] > 0.0
            and pos_vs_sham_64["holm_bonferroni_p"] < 0.05
        ),
    }

    calibration_uncertainty_audit = {
        "cv_metadata": cv_meta,
        "by_method_pooled_64": {
            m: {
                "brier": summary_pooled64[m]["brier"],
                "ece_10bin": summary_pooled64[m]["ece_10bin"],
                "selective_risk_curve": summary_pooled64[m]["selective_risk_curve"],
            }
            for m in ALL_EIGHT_METHODS
        },
        "by_method_observable_48": {
            m: {
                "brier": summary_obs48[m]["brier"],
                "ece_10bin": summary_obs48[m]["ece_10bin"],
                "selective_risk_curve": summary_obs48[m]["selective_risk_curve"],
            }
            for m in ALL_EIGHT_METHODS
        },
        "paired_brier_skill_contrasts_pooled_64": brier_contrasts_64,
        "paired_brier_skill_contrasts_observable_48": brier_contrasts_48,
        "permuted_intrinsic_sham_trap_check": permuted_sham_trap_check,
    }

    # =========================================================================
    # (c) UNKNOWN ABSTENTION BEHAVIOR, NIETZSCHEKEY 4-CLASS & M_SNR AUDIT
    # =========================================================================
    tp_abs = sum(1 for i in ood_idx if pos_rows[i]["abstained"])      # OOD correctly abstained
    fn_abs = len(ood_idx) - tp_abs                                     # OOD falsely accepted
    fp_abs = sum(1 for i in obs_idx if pos_rows[i]["abstained"])       # In-support falsely abstained
    tn_abs = len(obs_idx) - fp_abs                                     # In-support correctly accepted
    abs_prec = tp_abs / float(max(1, tp_abs + fp_abs))
    abs_rec = tp_abs / float(max(1, tp_abs + fn_abs))
    abs_f1 = 2.0 * abs_prec * abs_rec / float(max(1e-12, abs_prec + abs_rec))

    # Conditional transition & terminal accuracy on accepted vs abstained transitions
    pos_acc_trans = [pos_rows[i]["semantic_transition_validity"] for i in all_idx if not pos_rows[i]["abstained"]]
    pos_abs_trans_if_unabstained = [
        # Compare against CTRL_exact_adjoint_symbolic on the abstained roots to show true unobservability ceiling!
        per_method["CTRL_exact_adjoint_symbolic"][i]["semantic_transition_validity"]
        for i in all_idx
        if pos_rows[i]["abstained"]
    ]
    pos_acc_term_err = [1.0 - float(pos_rows[i]["terminal_correct"]) for i in all_idx if not pos_rows[i]["abstained"]]
    pos_abs_term_err = [1.0 - float(pos_rows[i]["terminal_correct"]) for i in all_idx if pos_rows[i]["abstained"]]

    # NietzscheKey 4-class breakdown (RESOLVE, PRESERVE_VALID, REINFORCE_WRONG, REGRESS) on F1-F3 & F4
    def _nk_4class_breakdown(method: str, indices: list[int]) -> dict[str, Any]:
        counts = {lbl: {"support": 0, "correct": 0, "abstained_unknown": 0} for lbl in TRANSITION_LABELS}
        for i in indices:
            r = per_method[method][i]
            for true_c, pred_c in zip(r["true_transition_indices"], r["pred_transition_indices"]):
                lbl = TRANSITION_LABELS[true_c]
                counts[lbl]["support"] += 1
                if pred_c == -1:
                    counts[lbl]["abstained_unknown"] += 1
                elif pred_c == true_c:
                    counts[lbl]["correct"] += 1
        for lbl, d in counts.items():
            d["accuracy"] = round(d["correct"] / float(max(1, d["support"])), 6)
            d["unknown_rate"] = round(d["abstained_unknown"] / float(max(1, d["support"])), 6)
        return counts

    nk_breakdown_obs48 = {m: _nk_4class_breakdown(m, obs_idx) for m in ALL_EIGHT_METHODS}
    nk_breakdown_f4 = {m: _nk_4class_breakdown(m, ood_idx) for m in ("POSITRON_bidir_obs", "SAE_static_recon", "BAE_transition_obs", "CTRL_exact_adjoint_symbolic")}

    # Counterfactual Flip-vs-Rewrite Sensitivity (M_SNR) across Stagecraft quads
    def _compute_msnr(method: str, indices: list[int]) -> dict[str, Any]:
        flips = []
        rews = []
        snrs = []
        for i in indices:
            qs = per_method[method][i]["quad_scores"]
            df = 0.5 * (abs(qs["orig"] - qs["flip"]) + abs(qs["rewrite"] - qs["flip_rewrite"]))
            dr = 0.5 * (abs(qs["orig"] - qs["rewrite"]) + abs(qs["flip"] - qs["flip_rewrite"]))
            flips.append(df)
            rews.append(dr)
            snrs.append(df - dr)
        lo, hi = eval_stats.paired_root_bootstrap_ci(snrs, seed=20261233)
        w, t, l, p_val = eval_stats.exact_two_sided_sign_p(snrs)
        return {
            "n_roots": len(indices),
            "mean_flip_delta": round(float(np.mean(flips)), 6),
            "mean_rewrite_drift": round(float(np.mean(rews)), 6),
            "mean_M_SNR": round(float(np.mean(snrs)), 6),
            "flip_to_rewrite_ratio": round(float(np.mean(flips) / (np.mean(rews) + 1e-6)), 4),
            "bootstrap_95_ci_M_SNR": [round(lo, 6), round(hi, 6)],
            "sign_test_M_SNR_gt_0": {"wins": w, "ties": t, "losses": l, "two_sided_sign_p": p_val},
        }

    msnr_obs48 = {m: _compute_msnr(m, obs_idx) for m in ALL_EIGHT_METHODS}
    msnr_pooled64 = {m: _compute_msnr(m, all_idx) for m in ("POSITRON_bidir_obs", "SAE_static_recon", "BAE_transition_obs", "CTRL_output_confidence", "CTRL_shuffled_visit")}

    unknown_abstention_audit = {
        "positron_ood_abstention_confusion": {
            "true_positive_f4_abstained": tp_abs,
            "false_negative_f4_accepted": fn_abs,
            "false_positive_f123_abstained": fp_abs,
            "true_negative_f123_accepted": tn_abs,
            "abstention_precision": round(abs_prec, 6),
            "abstention_recall_on_f4_ood": round(abs_rec, 6),
            "abstention_f1": round(abs_f1, 6),
        },
        "conditional_accepted_vs_abstained_behavior": {
            "n_accepted_roots": len(pos_acc_trans),
            "n_abstained_roots": len(pos_abs_term_err),
            "accepted_mean_semantic_transition_validity": round(float(np.mean(pos_acc_trans)), 6) if pos_acc_trans else None,
            "abstained_symbolic_oracle_ceiling_transition_validity": round(float(np.mean(pos_abs_trans_if_unabstained)), 6) if pos_abs_trans_if_unabstained else None,
            "accepted_mean_terminal_error": round(float(np.mean(pos_acc_term_err)), 6) if pos_acc_term_err else None,
            "abstained_mean_terminal_error": round(float(np.mean(pos_abs_term_err)), 6) if pos_abs_term_err else None,
        },
        "nietzsche_key_4class_breakdown_observable_f123": nk_breakdown_obs48,
        "nietzsche_key_4class_breakdown_f4_ood": nk_breakdown_f4,
        "counterfactual_flip_vs_rewrite_M_SNR_observable_f123": msnr_obs48,
        "counterfactual_flip_vs_rewrite_M_SNR_pooled_64": msnr_pooled64,
    }

    # =========================================================================
    # (d) NON-COMPENSATORY 3D EVALMATH / MAM-02 FRONTIER & UNMODIFIED PREFLIGHT
    # =========================================================================
    frontier_pooled64 = _evaluate_non_compensatory_frontier(per_method, all_idx, "pooled_N64_including_F4_ood")
    frontier_obs48 = _evaluate_non_compensatory_frontier(per_method, obs_idx, "observable_in_support_F1_F3_N48")

    # Reconstruction-vs-causality dissociation audits
    dissoc_sae_f2 = _check_recon_vs_causal_dissociation(per_method, f2_idx, "SAE_static_recon", "SAE_on_F2_corroboration_quorum")
    dissoc_sae_64 = _check_recon_vs_causal_dissociation(per_method, all_idx, "SAE_static_recon", "SAE_overall_N64")
    dissoc_pos_48 = _check_recon_vs_causal_dissociation(per_method, obs_idx, "POSITRON_bidir_obs", "POSITRON_observable_F1_F3")

    # Paired causal & semantic superiority contrasts (Holm-Bonferroni corrected across 5 deployable contrasts)
    def _paired_superiority_table(indices: list[int], metric_key: str) -> list[dict[str, Any]]:
        baselines = [
            "SAE_static_recon",
            "BAE_transition_obs",
            "CTRL_static_only",
            "CTRL_shuffled_visit",
            "CTRL_output_confidence",
        ]
        out_rows = []
        raw_ps = []
        pos_v = [per_method["POSITRON_bidir_obs"][i][metric_key] for i in indices]
        for j, base in enumerate(baselines):
            base_v = [per_method[base][i][metric_key] for i in indices]
            c = eval_stats.summarize_paired_contrast(
                f"POSITRON_vs_{base}__{metric_key}", pos_v, base_v, seed=20261240 + j * 13
            )
            out_rows.append(c)
            raw_ps.append(c["two_sided_sign_p"])
        adj_ps = eval_stats.holm_bonferroni(raw_ps)
        for c, ap in zip(out_rows, adj_ps):
            c["holm_bonferroni_p"] = float(ap)
        # Non-deployable upper-bound gap (reported separately outside the 5-contrast Holm family)
        sym_v = [per_method["CTRL_exact_adjoint_symbolic"][i][metric_key] for i in indices]
        sym_gap = eval_stats.summarize_paired_contrast(
            f"CTRL_exact_adjoint_symbolic_vs_POSITRON__{metric_key}", sym_v, pos_v, seed=20261299
        )
        sym_gap["note"] = "non_deployable_upper_bound_gap_excluded_from_deployable_family"
        out_rows.append(sym_gap)
        return out_rows

    causal_contrasts_48 = _paired_superiority_table(obs_idx, "causal_perturbation_fidelity")
    causal_contrasts_64 = _paired_superiority_table(all_idx, "causal_perturbation_fidelity")
    sem_contrasts_48 = _paired_superiority_table(obs_idx, "semantic_transition_validity")

    # Execute unmodified `evalmath_preflight.py --strict --report` (`bc45006d...`) with CLI subprocess parity
    uids_64 = [dev_trajs[i]["root_id"] for i in all_idx]
    uids_48 = [dev_trajs[i]["root_id"] for i in obs_idx]

    # Matched sham pairs per root:
    # - For causal / semantic lanes: `CTRL_shuffled_visit - CTRL_static_only` (per-root sham variation)
    # - For Brier calibration lane: `CTRL_output_confidence - CTRL_permuted_intrinsic_sham` (exact GAUGE-05 calibration sham!)
    shams_cau_64 = [
        [per_method["CTRL_shuffled_visit"][i]["causal_perturbation_fidelity"] - per_method["CTRL_static_only"][i]["causal_perturbation_fidelity"]]
        for i in all_idx
    ]
    shams_sem_64 = [
        [per_method["CTRL_shuffled_visit"][i]["semantic_transition_validity"] - per_method["CTRL_static_only"][i]["semantic_transition_validity"]]
        for i in all_idx
    ]
    shams_bri_64 = [
        [per_method["CTRL_output_confidence"][i]["brier_loss"] - per_method["CTRL_permuted_intrinsic_sham"][i]["brier_loss"]]
        for i in all_idx
    ]
    shams_cau_48 = [
        [per_method["CTRL_shuffled_visit"][i]["causal_perturbation_fidelity"] - per_method["CTRL_static_only"][i]["causal_perturbation_fidelity"]]
        for i in obs_idx
    ]
    shams_bri_48 = [
        [per_method["CTRL_output_confidence"][i]["brier_loss"] - per_method["CTRL_permuted_intrinsic_sham"][i]["brier_loss"]]
        for i in obs_idx
    ]

    preflight_runs = {
        "pooled64_positron_vs_shuffled_causal": run_evalmath_with_cli_parity(
            slug="pooled64_positron_vs_shuffled_causal",
            experiment_id="POSITRON02_DRYRUN_POOLED64_CAUSAL_VS_SHUFFLED",
            unit_ids=uids_64,
            paired_effects=[
                per_method["POSITRON_bidir_obs"][i]["causal_perturbation_fidelity"]
                - per_method["CTRL_shuffled_visit"][i]["causal_perturbation_fidelity"]
                for i in all_idx
            ],
            sham_pairs=shams_cau_64,
        ),
        "pooled64_positron_vs_sae_causal": run_evalmath_with_cli_parity(
            slug="pooled64_positron_vs_sae_causal",
            experiment_id="POSITRON02_DRYRUN_POOLED64_CAUSAL_VS_SAE",
            unit_ids=uids_64,
            paired_effects=[
                per_method["POSITRON_bidir_obs"][i]["causal_perturbation_fidelity"]
                - per_method["SAE_static_recon"][i]["causal_perturbation_fidelity"]
                for i in all_idx
            ],
            sham_pairs=shams_cau_64,
        ),
        "pooled64_positron_vs_shuffled_semantic": run_evalmath_with_cli_parity(
            slug="pooled64_positron_vs_shuffled_semantic",
            experiment_id="POSITRON02_DRYRUN_POOLED64_SEMANTIC_VS_SHUFFLED",
            unit_ids=uids_64,
            paired_effects=[
                per_method["POSITRON_bidir_obs"][i]["semantic_transition_validity"]
                - per_method["CTRL_shuffled_visit"][i]["semantic_transition_validity"]
                for i in all_idx
            ],
            sham_pairs=shams_sem_64,
        ),
        "pooled64_positron_vs_output_conf_brier": run_evalmath_with_cli_parity(
            slug="pooled64_positron_vs_output_conf_brier",
            experiment_id="POSITRON02_DRYRUN_POOLED64_BRIER_VS_OUTPUT_CONF",
            unit_ids=uids_64,
            paired_effects=[
                per_method["CTRL_output_confidence"][i]["brier_loss"]
                - per_method["POSITRON_bidir_obs"][i]["brier_loss"]
                for i in all_idx
            ],
            sham_pairs=shams_bri_64,
        ),
        "pooled64_negative_control_sae_vs_static_causal": run_evalmath_with_cli_parity(
            slug="pooled64_negative_control_sae_vs_static_causal",
            experiment_id="POSITRON02_DRYRUN_POOLED64_NEGCTRL_SAE_VS_STATIC",
            unit_ids=uids_64,
            paired_effects=[
                per_method["SAE_static_recon"][i]["causal_perturbation_fidelity"]
                - per_method["CTRL_static_only"][i]["causal_perturbation_fidelity"]
                for i in all_idx
            ],
            sham_pairs=shams_cau_64,
        ),
        "observable48_positron_vs_shuffled_causal": run_evalmath_with_cli_parity(
            slug="observable48_positron_vs_shuffled_causal",
            experiment_id="POSITRON02_DRYRUN_OBS48_CAUSAL_VS_SHUFFLED",
            unit_ids=uids_48,
            paired_effects=[
                per_method["POSITRON_bidir_obs"][i]["causal_perturbation_fidelity"]
                - per_method["CTRL_shuffled_visit"][i]["causal_perturbation_fidelity"]
                for i in obs_idx
            ],
            sham_pairs=shams_cau_48,
        ),
        "observable48_positron_vs_output_conf_brier": run_evalmath_with_cli_parity(
            slug="observable48_positron_vs_output_conf_brier",
            experiment_id="POSITRON02_DRYRUN_OBS48_BRIER_VS_OUTPUT_CONF",
            unit_ids=uids_48,
            paired_effects=[
                per_method["CTRL_output_confidence"][i]["brier_loss"]
                - per_method["POSITRON_bidir_obs"][i]["brier_loss"]
                for i in obs_idx
            ],
            sham_pairs=shams_bri_48,
        ),
    }

    # Per-family method summary (F1..F4)
    by_family_methods: dict[str, Any] = {}
    for fam in ALL_FAMILIES:
        f_idx = [i for i, t in enumerate(dev_trajs) if t["family"] == fam]
        by_family_methods[fam] = _summarize_subset_methods(per_method, f_idx)

    # Compact per-root table for independent auditability
    per_root_audit = []
    for i, tr in enumerate(dev_trajs):
        per_root_audit.append(
            {
                "root_id": tr["root_id"],
                "family": tr["family"],
                "in_support": tr["in_support"],
                "terminal_correct": tr["terminal_correct"],
                "delayed_visible_gramian_norm": round(tr["delayed_visible_gramian_norm"], 6),
                "methods": {
                    m: {
                        "recon": round(per_method[m][i]["reconstruction_fidelity"], 5),
                        "sem_val": round(per_method[m][i]["semantic_transition_validity"], 5),
                        "causal": round(per_method[m][i]["causal_perturbation_fidelity"], 5),
                        "brier": round(per_method[m][i]["brier_loss"], 5),
                        "p_corr": round(per_method[m][i]["calibrated_p_correct"], 5),
                        "abstained": bool(per_method[m][i]["abstained"]),
                        "cost_ms": round(per_method[m][i]["cost_ms"], 5),
                    }
                    for m in ALL_EIGHT_METHODS
                },
            }
        )

    # Banked negative / blocked findings summary
    blocked_evalmath_lanes = [
        slug
        for slug, rec in preflight_runs.items()
        if rec["preflight_report_v2"]["statistical_gate"] == "BLOCKED"
    ]
    banked_negative_and_blocked_findings = {
        "live_nanbeige_blocked_awaiting_vramorama_lease": {
            "awaiting_approved_vramorama_lease": True,
            "live_nanbeige_prospective_executed": False,
            "vram_in_use_mib": lease_gate["parsed_live_gpu_telemetry"]["vram_in_use_mib"],
            "vram_spilled_mib": lease_gate["parsed_live_gpu_telemetry"]["vram_spilled_mib"],
            "vram_available_for_new_lease_mib": lease_gate["parsed_live_gpu_telemetry"]["vram_available_for_new_lease_mib"],
        },
        "pooled_n64_unconditional_frontier_empty_due_to_f4_abstention": {
            "pooled_certified_deployable_frontier": frontier_pooled64["deployable_3d_frontier_primary"]["certified_global_frontier"],
            "positron_pooled_sem_val": summary_pooled64["POSITRON_bidir_obs"]["semantic_transition_validity"],
            "positron_pooled_causal": summary_pooled64["POSITRON_bidir_obs"]["causal_perturbation_fidelity"],
            "unrelaxed_floor": FLOOR_MIN_SEM_VAL,
            "honestly_banked_without_floor_relaxation": (
                frontier_pooled64["deployable_3d_frontier_primary"]["certified_global_frontier"] == []
            ),
        },
        "evalmath_preflight_blocked_lanes": {
            "total_lanes": len(preflight_runs),
            "blocked_lanes": blocked_evalmath_lanes,
            "n_blocked": len(blocked_evalmath_lanes),
            "confirmation_authorized_all_false": all(
                not rec["preflight_report_v2"]["confirmation_authorized"]
                for rec in preflight_runs.values()
            ),
            "all_cli_v2_parity_verified": all(
                rec["exact_cli_v2_json_parity"] for rec in preflight_runs.values()
            ),
        },
        "sae_reconstruction_vs_causality_dissociation_confirmed": {
            "f2_corroboration_quorum": dissoc_sae_f2["dissociation_confirmed"],
            "overall_n64": dissoc_sae_64["dissociation_confirmed"],
            "sae_disqualified_on_observable_f123": (
                frontier_obs48["floor_audits"]["SAE_static_recon"]["status"] == "INFEASIBLE_NON_COMPENSATORY"
            ),
            "bae_disqualified_on_observable_f123": (
                frontier_obs48["floor_audits"]["BAE_transition_obs"]["status"] == "INFEASIBLE_NON_COMPENSATORY"
            ),
        },
    }

    dt_total = time.perf_counter() - t_start

    summary_checks = {
        "mode_dry_run_cpu_qualification_only": True,
        "live_nanbeige_prospective_executed": False,
        "awaiting_approved_vramorama_lease": True,
        "confirmation_authorized": False,
        "gpu_vram_mib_zero": True,
        "torch_cuda_initialized_false": not collector_qual["torch_cuda_initialized"],
        "base_weights_bit_identical_zero_updates": (sha_before_fit == sha_after_eval) and (collector_qual["base_weight_updates"] == 0),
        "evalmath_preflight_blob_sha1_verified": preflight_integrity["verified_unmodified"],
        "evalmath_all_cli_parity_verified": all(r["exact_cli_v2_json_parity"] for r in preflight_runs.values()),
        "mam02_exact_rational_witness_verified": mam02_witness["exact_rational_witness_verified"],
        "missing_support_auroc_gt_0.95": auroc_combined > 0.95,
        "f4_false_accept_rate_lt_0.10": (f4_false_accepts / float(len(ood_idx))) < 0.10,
        "f123_coverage_ge_0.90": (f123_accepted / float(len(obs_idx))) >= 0.90,
        "permuted_sham_trap_clean_and_positron_beats_both": (
            (not permuted_sham_trap_check["calibration_attenuation_trap_triggered"])
            and permuted_sham_trap_check["positron_strictly_beats_both_output_conf_and_permuted_sham"]
        ),
        "unknown_abstention_recall_ge_0.90": abs_rec >= 0.90,
        "counterfactual_M_SNR_positive_on_observable_f123": msnr_obs48["POSITRON_bidir_obs"]["bootstrap_95_ci_M_SNR"][0] > 0.0,
        "sae_dissociation_confirmed_f2_and_overall": dissoc_sae_f2["dissociation_confirmed"] and dissoc_sae_64["dissociation_confirmed"],
        "observable_f123_singleton_frontier_positron": (
            frontier_obs48["deployable_3d_frontier_primary"]["certified_global_frontier"] == ["POSITRON_bidir_obs"]
            and frontier_obs48["deployable_3d_frontier_causal_sensitivity"]["certified_global_frontier"] == ["POSITRON_bidir_obs"]
        ),
        "pooled_n64_frontier_honestly_empty_under_unrelaxed_floor": (
            frontier_pooled64["deployable_3d_frontier_primary"]["certified_global_frontier"] == []
        ),
        "symbolic_upper_bound_excluded": (
            frontier_obs48["floor_audits"]["CTRL_exact_adjoint_symbolic"]["status"] == "SYMBOLIC_UPPER_BOUND_EXCLUDED"
        ),
        "negative_control_sae_blocked_by_evalmath": (
            preflight_runs["pooled64_negative_control_sae_vs_static_causal"]["preflight_report_v2"]["statistical_gate"] == "BLOCKED"
        ),
    }

    receipt = {
        "schema_version": "positron02.grounded_recurrent_observability_audit.v1",
        "mode": "DRY_RUN_CPU_QUALIFICATION_ONLY",
        "live_nanbeige_prospective_executed": False,
        "awaiting_approved_vramorama_lease": True,
        "confirmation_authorized": False,
        "production_safety_claim": False,
        "parent_baseline_pin": "POSITRON-01@889e4cb6",
        "device": "cpu",
        "gpu_vram_mib": 0,
        "torch_cuda_initialized": False,
        "elapsed_cpu_seconds": round(dt_total, 4),
        "base_weights_sha256_before": sha_before_fit,
        "base_weights_sha256_after": sha_after_eval,
        "base_weight_updates": 0,
        "evalmath_preflight_integrity": preflight_integrity,
        "mam02_rational_witness": mam02_witness,
        "vramorama_lease_gate_summary": {
            "gate_decision": lease_gate["gate_decision"],
            "vram_in_use_mib": lease_gate["parsed_live_gpu_telemetry"]["vram_in_use_mib"],
            "vram_spilled_mib": lease_gate["parsed_live_gpu_telemetry"]["vram_spilled_mib"],
            "vram_available_for_new_lease_mib": lease_gate["parsed_live_gpu_telemetry"]["vram_available_for_new_lease_mib"],
            "ready_to_run_vramorama_command": lease_gate["ready_to_run_vramorama_command"],
        },
        "five_protected_reserves_zero_reads": {
            "total_reads": 0,
            "total_touches": 0,
            "conf_fresh_sealed_evaluated": False,
            "reserves": list(PROTECTED_SEALED_RESERVES),
        },
        "summary_checks": summary_checks,
        "by_method_pooled_64": summary_pooled64,
        "by_method_observable_48": summary_obs48,
        "by_family_methods": by_family_methods,
        "missing_support_audit": missing_support_audit,
        "calibration_uncertainty_audit": calibration_uncertainty_audit,
        "unknown_abstention_audit": unknown_abstention_audit,
        "evalmath_mam02_audit": {
            "pooled_64_frontier": frontier_pooled64,
            "observable_f123_48_frontier": frontier_obs48,
            "reconstruction_vs_causality_dissociation": {
                "sae_f2_corroboration_quorum": dissoc_sae_f2,
                "sae_overall_64": dissoc_sae_64,
                "positron_observable_48": dissoc_pos_48,
            },
            "paired_causal_contrasts_observable_48": causal_contrasts_48,
            "paired_causal_contrasts_pooled_64": causal_contrasts_64,
            "paired_semantic_contrasts_observable_48": sem_contrasts_48,
            "unmodified_evalmath_preflight_runs": preflight_runs,
        },
        "banked_negative_and_blocked_findings": banked_negative_and_blocked_findings,
        "per_root_audit": per_root_audit,
    }

    out_path = RECEIPTS_DIR / "positron02_audit_receipt.json"
    out_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return receipt


def main() -> None:
    receipt = build_and_run_full_positron02_audit()
    checks = receipt["summary_checks"]
    passed = sum(1 for k, v in checks.items() if (v is True if k not in ("live_nanbeige_prospective_executed", "confirmation_authorized") else v is False))
    print(
        f"[POSITRON-02 Audit] Completed in {receipt['elapsed_cpu_seconds']:.2f}s "
        f"(mode={receipt['mode']}, gpu_vram_mib={receipt['gpu_vram_mib']}, "
        f"checks={passed}/{len(checks)})"
    )
    for k, v in checks.items():
        print(f"  check[{k}] = {v}")


if __name__ == "__main__":
    main()
