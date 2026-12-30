#!/usr/bin/env python3
"""NK-SPIRAL-BEHOLDER-GPU-01 Part B: RTX 5080 Canonicalized Spectral-Gram & Domain-Aligned Sequence Observer.

Directly attacks:
  1. BEHOLDER-RIVER-01 StrandB3 cross-family transfer collapse (nb43 -> inky 0.4309) & NF6 interp divergence
  2. NK-RIVER-01 clock-floor & T2 clock-purity contamination (1.000 on basil_unseen)
  3. Calibrated abstention tau (Platt + unsupervised Mahalanobis OOD gate + selective risk-coverage)
  4. Unmodified EvalMath preflight.py --strict --report (LF git blob SHA-1 bc45006d...)
  5. MAM-02 3D simultaneous Bonferroni paired root-bootstrap Pareto frontiers

Hard hygiene guarantees:
  - All bank/shard reads pass through bank_loader_firewall.SealedReserveGuard (0 sealed/confirm reads)
  - Zero local drive paths written to any JSON receipt
  - LF-normalized JSON outputs; confirmation_authorized=False and all BLOCKED results preserved verbatim
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from copy import deepcopy
from pathlib import Path
from typing import Any

# Avoid Windows OpenBLAS/OpenMP thread-pool spin contention on small CPU matrices while CUDA runs full speed
for _env_k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_k, "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from bank_loader_firewall import (  # noqa: E402
    SealedReserveGuard,
    load_basil_dev,
    load_beholder_hive_shard,
    load_centipede_inky,
    load_centipede_nb43,
    load_nk_gdl_02_bank,
)

EXPECTED_EVALMATH_BLOB_SHA1 = "bc45006d675378ab963aae42dd3270939e25e150"
STRANDB3_PERM_SEED = 261232780
VARORDER = ["orig", "flip", "rewrite", "flip_rewrite"]
MAX_V = 6


# =============================================================================
# 1. Deterministic Seeding, Metrics & Path Hygiene
# =============================================================================

def set_all_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def safe_auroc(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    m = np.isfinite(s)
    y, s = y[m], s[m]
    if len(y) == 0 or len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def safe_brier(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    p = np.clip(np.asarray(p, dtype=np.float64).reshape(-1), 0.0, 1.0)
    return float(np.mean((p - y) ** 2))


def safe_acc(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    p = np.asarray(p, dtype=np.float64).reshape(-1)
    return float(np.mean((p >= 0.5).astype(np.int64) == y))


def safe_ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    p = np.clip(np.asarray(p, dtype=np.float64).reshape(-1), 0.0, 1.0)
    if len(y) == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if np.any(mask):
            ece += float(np.mean(mask)) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return float(ece)


def binary_entropy(p: np.ndarray | float) -> np.ndarray | float:
    p_arr = np.clip(np.asarray(p, dtype=np.float64), 1e-8, 1.0 - 1e-8)
    ent = -(p_arr * np.log(p_arr) + (1.0 - p_arr) * np.log(1.0 - p_arr))
    return float(ent) if np.ndim(p) == 0 else ent


def cos_flat(a: np.ndarray, b: np.ndarray) -> float:
    af = np.asarray(a, dtype=np.float64).reshape(-1)
    bf = np.asarray(b, dtype=np.float64).reshape(-1)
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))


def rel_l2_flat(a: np.ndarray, b: np.ndarray) -> float:
    af = np.asarray(a, dtype=np.float64).reshape(-1)
    bf = np.asarray(b, dtype=np.float64).reshape(-1)
    return float(np.linalg.norm(af - bf) / (np.linalg.norm(af) + 1e-12))


def per_unit_brier(y: np.ndarray, p: np.ndarray, unit_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate Brier score per independent unit (works for (N,) or (N, V))."""
    y = np.asarray(y, dtype=np.float64)
    p = np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0)
    sq = (p - y) ** 2
    if sq.ndim == 2:
        sq = sq.mean(axis=1)
    uniq = np.unique(unit_idx)
    out = np.array([float(sq[unit_idx == u].mean()) for u in uniq], dtype=np.float64)
    return uniq, out


def per_unit_acc(y: np.ndarray, p: np.ndarray, unit_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y, dtype=np.int64)
    pred = (np.asarray(p, dtype=np.float64) >= 0.5).astype(np.int64)
    hit = (pred == y).astype(np.float64)
    if hit.ndim == 2:
        hit = hit.mean(axis=1)
    uniq = np.unique(unit_idx)
    out = np.array([float(hit[unit_idx == u].mean()) for u in uniq], dtype=np.float64)
    return uniq, out


def git_blob_sha1_lf(path: Path) -> str:
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    header = f"blob {len(raw)}\x00".encode("utf-8")
    return hashlib.sha1(header + raw).hexdigest()


def assert_no_local_paths(text: str, label: str) -> None:
    pat = re.compile(r"(?i)(?:[a-z]:\\|c:/|d:/|/users/|\\\\users\\)")
    m = pat.search(text)
    if m:
        ctx = text[max(0, m.start() - 40): min(len(text), m.end() + 60)]
        raise ValueError(f"Local path leak detected in {label}: {ctx!r}")


def write_json_lf(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n"
    assert_no_local_paths(text, path.name)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def sanitize_floats(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): sanitize_floats(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_floats(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        if not math.isfinite(f):
            return None
        return f
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return sanitize_floats(obj.tolist())
    return obj


def mean_std(vals: list[float]) -> dict[str, Any]:
    arr = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not arr:
        return {"mean": None, "std": None, "values": []}
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=0)),
        "values": arr,
    }


# =============================================================================
# 2. Exact O(d) & Channel-Permutation-Invariant Canonical Tensor (u_geom: 36d)
#    + Strict Clock Separation (u_clock: 8d) + Anti-Theta Cheap Spectral (15d)
# =============================================================================

def extract_u_base_od(X: np.ndarray, max_v: int = MAX_V) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Compute strictly O(d)- and S_d-invariant 32d per-visit geometric tensor.

    Channels per visit v in 0..V-1 (padded to max_v=6):
      [0:6]   G_state[v, :] : cosine Gram of trajectory-centered RMS-normalized states
      [6:12]  G_delta[v, :] : cosine Gram of step deltas dX_v = X_v - X_{v-1}
      [12:18] G_sd[v, :]    : cross cosine Gram <X_centered_v, dX_u>
      [18:24] prefix singular values (top-6 normalized, zero-padded) of X_tilde[0:v+1]
      [24]    prefix spectral entropy H_v
      [25]    prefix participation ratio PR_v
      [26]    log step-norm ratio log(||dX_v|| / (||dX_{v-1}|| + eps))
      [27]    turning cosine cos(dX_v, dX_{v-1})
      [28]    cumulative progress cosine cos(dX_v, X_v - X_0)
      [29]    norm ratio ||X_tilde_v|| / (||X_tilde_0|| + eps)
      [30]    Gram-profile standardized skewness (strictly O(d)-invariant)
      [31]    Gram-profile standardized excess kurtosis (strictly O(d)-invariant)
    """
    X64 = np.asarray(X, dtype=np.float64)
    N, V, D = X64.shape
    eps = 1e-8

    rms_v = np.sqrt(np.mean(X64 * X64, axis=-1) + eps)  # (N, V)
    win_rms = np.mean(rms_v, axis=-1, keepdims=True) + eps  # (N, 1)
    Xt = X64 / win_rms[:, :, None]  # (N, V, D) O(d)-equivariant
    Xc = Xt - np.mean(Xt, axis=1, keepdims=True)  # trajectory-centered, O(d)-equivariant
    dX = np.zeros_like(Xt)
    dX[:, 1:, :] = Xt[:, 1:, :] - Xt[:, :-1, :]

    def _unit(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        nrm = np.linalg.norm(A, axis=-1, keepdims=True)
        u = np.where(nrm > eps, A / (nrm + eps), 0.0)
        return u, nrm.squeeze(-1)

    Uc, nc = _unit(Xc)
    Ut, nt = _unit(Xt)
    Ud, nd = _unit(dX)

    G_state = np.einsum("nvd,nud->nvu", Uc, Uc)
    G_delta = np.einsum("nvd,nud->nvu", Ud, Ud)
    G_sd = np.einsum("nvd,nud->nvu", Uc, Ud)

    def _pad(G: np.ndarray) -> np.ndarray:
        if V == max_v:
            return G
        P = np.zeros((N, V, max_v), dtype=np.float64)
        P[:, :, :V] = G
        return P

    Gs_p = _pad(G_state)
    Gd_p = _pad(G_delta)
    Gsd_p = _pad(G_sd)

    spec = np.zeros((N, V, 14), dtype=np.float64)
    G_raw = np.einsum("nvd,nud->nvu", Xt, Xt)
    Udisp0, _ = _unit(Xt - Xt[:, 0:1, :])
    sar_raw = np.zeros((N, V), dtype=np.float64)
    contr_raw = np.ones((N, V), dtype=np.float64)

    for v in range(V):
        Gp = G_raw[:, : v + 1, : v + 1]
        eig = np.maximum(np.linalg.eigvalsh(Gp)[:, ::-1], 0.0)
        sv = np.sqrt(eig)
        sv_norm = sv / (np.sum(sv, axis=-1, keepdims=True) + eps)
        k = min(v + 1, max_v)
        spec[:, v, :k] = sv_norm[:, :k]
        p = eig / (np.sum(eig, axis=-1, keepdims=True) + eps)
        spec[:, v, 6] = -np.sum(p * np.log(p + 1e-12), axis=-1)
        spec[:, v, 7] = 1.0 / (np.sum(p * p, axis=-1) + eps)
        if v >= 2:
            spec[:, v, 8] = np.clip(np.log((nd[:, v] + eps) / (nd[:, v - 1] + eps)), -5.0, 5.0)
            spec[:, v, 9] = np.sum(Ud[:, v] * Ud[:, v - 1], axis=-1)
        if v >= 1:
            spec[:, v, 10] = np.sum(Ud[:, v] * Udisp0[:, v], axis=-1)
            contr_raw[:, v] = nd[:, v] / (nc[:, v - 1] + eps)
            # Linear slope of log(sv + 1e-6) vs rank k = 0..v (SAR proxy)
            log_sv = np.log(sv + 1e-6)  # (N, v+1)
            ks = np.arange(v + 1, dtype=np.float64)
            kc = ks - ks.mean()
            denom = float(np.sum(kc * kc)) + eps
            sar_raw[:, v] = np.sum((log_sv - log_sv.mean(axis=-1, keepdims=True)) * kc[None, :], axis=-1) / denom
        spec[:, v, 11] = np.clip(nt[:, v] / (nt[:, 0] + eps), 0.0, 10.0)

        # Strictly O(d)-invariant Gram-profile standardized skewness & excess kurtosis
        g_row = np.concatenate([Gs_p[:, v, :], Gd_p[:, v, :], Gsd_p[:, v, :]], axis=-1)  # (N, 18)
        g_mu = g_row.mean(axis=-1, keepdims=True)
        g_sd = g_row.std(axis=-1, keepdims=True) + 1e-6
        g_std = (g_row - g_mu) / g_sd
        spec[:, v, 12] = np.clip(np.mean(g_std ** 3, axis=-1), -5.0, 5.0)
        spec[:, v, 13] = np.clip(np.mean(g_std ** 4, axis=-1) - 3.0, -5.0, 20.0)

    u_base = np.concatenate([Gs_p, Gd_p, Gsd_p, spec], axis=-1)  # (N, V, 32)
    assert np.isfinite(u_base).all(), "Non-finite entry in u_base"
    aux = {
        "rms_v": rms_v.astype(np.float32),
        "contr_raw": contr_raw.astype(np.float64),
        "sar_raw": sar_raw.astype(np.float64),
    }
    return u_base.astype(np.float64), aux


def extract_channel_moments_perm_only(X: np.ndarray) -> np.ndarray:
    """Channel-wise kurtosis & skewness (strictly S_d-perm invariant, NOT O(d)-rot invariant) for diagnostic audit."""
    X64 = np.asarray(X, dtype=np.float64)
    mu = X64.mean(axis=-1, keepdims=True)
    sd = X64.std(axis=-1, keepdims=True) + 1e-6
    z = (X64 - mu) / sd
    skew = np.clip(np.mean(z ** 3, axis=-1), -5.0, 5.0)
    kurt = np.clip(np.mean(z ** 4, axis=-1) - 3.0, -5.0, 20.0)
    return np.stack([skew, kurt], axis=-1).astype(np.float32)


class UnsupervisedGeomCalibrator:
    """Fit 4 strictly unsupervised O(d)-invariant geometric invariants + feature scaling on train_fit/train_cal.

    Zero target labels ever touch this class.
    Output u_geom has 36 features per visit: [u_base (32d), d_M/tau_OOD, semiconj_defect, contr_ratio, sar_z].
    """

    def __init__(self, shrink: float = 0.15, ridge: float = 1.0) -> None:
        self.shrink = shrink
        self.ridge = ridge
        self.V = 0
        self.mu_maha: list[np.ndarray] = []
        self.inv_cov: list[np.ndarray] = []
        self.tau_ood: list[float] = []
        self.trans_A: list[np.ndarray | None] = []
        self.trans_b: list[np.ndarray | None] = []
        self.defect_med: list[float] = []
        self.contr_med: list[float] = []
        self.sar_mu: list[float] = []
        self.sar_sd: list[float] = []
        self.feat_mu: np.ndarray | None = None
        self.feat_sd: np.ndarray | None = None

    def _raw_transform(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        u_base, aux = extract_u_base_od(X)
        N, V, F0 = u_base.shape
        extra = np.zeros((N, V, 4), dtype=np.float64)
        ood_ratio = np.zeros((N, V), dtype=np.float64)
        eps = 1e-8
        for v in range(V):
            vi = min(v, self.V - 1)
            diff = u_base[:, v, :] - self.mu_maha[vi][None, :]
            d_m = np.sqrt(np.maximum(np.sum((diff @ self.inv_cov[vi]) * diff, axis=-1), 0.0))
            ratio = d_m / (self.tau_ood[vi] + eps)
            ood_ratio[:, v] = ratio
            # Smooth log1p compression prevents extreme >50-sigma OOD spikes from saturating ZS input projections
            extra[:, v, 0] = np.log1p(np.clip(ratio, 0.0, 25.0))
            if v >= 1 and self.trans_A[vi] is not None:
                pred = u_base[:, v - 1, :] @ self.trans_A[vi] + self.trans_b[vi][None, :]
                err = np.linalg.norm(u_base[:, v, :] - pred, axis=-1) / (np.linalg.norm(u_base[:, v, :], axis=-1) + eps)
                extra[:, v, 1] = np.log1p(np.clip(err / (self.defect_med[vi] + eps), 0.0, 25.0))
                extra[:, v, 2] = np.log1p(np.clip(aux["contr_raw"][:, v] / (self.contr_med[vi] + eps), 0.0, 25.0))
                extra[:, v, 3] = np.clip((aux["sar_raw"][:, v] - self.sar_mu[vi]) / (self.sar_sd[vi] + eps), -5.0, 5.0)
            else:
                extra[:, v, 1] = 0.0
                extra[:, v, 2] = math.log1p(1.0)
                extra[:, v, 3] = 0.0
        u_raw = np.concatenate([u_base, extra], axis=-1)  # (N, V, 36)
        return u_raw, ood_ratio

    def fit(self, X_fit: np.ndarray, X_cal: np.ndarray | None = None) -> "UnsupervisedGeomCalibrator":
        u_fit, aux_fit = extract_u_base_od(X_fit)
        u_cal, _ = extract_u_base_od(X_cal) if X_cal is not None and len(X_cal) >= 8 else (u_fit, aux_fit)
        N, V, F0 = u_fit.shape
        self.V = V
        eps = 1e-8
        self.mu_maha, self.inv_cov, self.tau_ood = [], [], []
        self.trans_A, self.trans_b, self.defect_med = [], [], []
        self.contr_med, self.sar_mu, self.sar_sd = [], [], []

        for v in range(V):
            Z = u_fit[:, v, :]
            mu = Z.mean(axis=0)
            Zc = Z - mu[None, :]
            cov = (Zc.T @ Zc) / max(len(Z) - 1, 1)
            tr_scale = max(float(np.trace(cov)) / F0, 1e-4)
            cov_reg = (1.0 - self.shrink) * cov + (self.shrink * tr_scale + 1e-3) * np.eye(F0)
            inv_c = np.linalg.inv(cov_reg)
            self.mu_maha.append(mu)
            self.inv_cov.append(inv_c)

            Zc_cal = u_cal[:, v, :] - mu[None, :]
            d_cal = np.sqrt(np.maximum(np.sum((Zc_cal @ inv_c) * Zc_cal, axis=-1), 0.0))
            tau_v = float(np.quantile(d_cal, 0.95)) if len(d_cal) > 0 else 1.0
            self.tau_ood.append(max(tau_v, 1e-4))

            if v >= 1:
                Xp = u_fit[:, v - 1, :]
                Yp = u_fit[:, v, :]
                mx, my = Xp.mean(axis=0), Yp.mean(axis=0)
                Xc_p = Xp - mx[None, :]
                Yc_p = Yp - my[None, :]
                A = np.linalg.solve(Xc_p.T @ Xc_p + self.ridge * np.eye(F0), Xc_p.T @ Yc_p)
                b = my - mx @ A
                pred = Xp @ A + b[None, :]
                err = np.linalg.norm(Yp - pred, axis=-1) / (np.linalg.norm(Yp, axis=-1) + eps)
                self.trans_A.append(A)
                self.trans_b.append(b)
                self.defect_med.append(max(float(np.median(err)), 1e-4))
                self.contr_med.append(max(float(np.median(aux_fit["contr_raw"][:, v])), 1e-4))
                self.sar_mu.append(float(np.mean(aux_fit["sar_raw"][:, v])))
                self.sar_sd.append(max(float(np.std(aux_fit["sar_raw"][:, v])), 1e-4))
            else:
                self.trans_A.append(None)
                self.trans_b.append(None)
                self.defect_med.append(1.0)
                self.contr_med.append(1.0)
                self.sar_mu.append(0.0)
                self.sar_sd.append(1.0)

        u_raw_fit, _ = self._raw_transform(X_fit)
        # Global feature-wise scaling (NOT visit-specific) to prevent leaking visit index into Clock-Free features!
        flat = u_raw_fit.reshape(-1, u_raw_fit.shape[-1])
        self.feat_mu = flat.mean(axis=0)
        self.feat_sd = np.maximum(flat.std(axis=0), 1e-4)
        return self

    def transform(self, X: np.ndarray, standardize: bool = True) -> tuple[np.ndarray, np.ndarray]:
        u_raw, ood_ratio = self._raw_transform(X)
        if standardize and self.feat_mu is not None and self.feat_sd is not None:
            z = (u_raw - self.feat_mu[None, None, :]) / self.feat_sd[None, None, :]
            # Smooth bounded scaling preserves exact O(d) invariance and prevents cross-family outlier saturation
            u_std = 4.0 * np.tanh(z / 4.0)
        else:
            u_std = u_raw
        return u_std.astype(np.float32), ood_ratio.astype(np.float32)


def extract_u_clock(
    X: np.ndarray,
    pass_idx: np.ndarray | None = None,
    prompt_tokens: np.ndarray | None = None,
    max_v: int = MAX_V,
) -> np.ndarray:
    """Explicit clock tensor [onehot(v) (6d), log_rms_v (1d), pass_idx_norm (1d), (optional prompt_tokens)]."""
    X64 = np.asarray(X, dtype=np.float64)
    N, V, _ = X64.shape
    rms_v = np.sqrt(np.mean(X64 * X64, axis=-1) + 1e-8)
    log_rms = np.log(rms_v + 1e-6)
    oh = np.zeros((N, V, max_v), dtype=np.float64)
    for v in range(min(V, max_v)):
        oh[:, v, v] = 1.0
    if pass_idx is None:
        pidx = np.tile((np.arange(V, dtype=np.float64) // max(V // 2, 1))[None, :], (N, 1))
    else:
        pidx = np.asarray(pass_idx, dtype=np.float64)
    pidx_norm = pidx / max(float(np.max(pidx)), 1.0)
    parts = [oh, log_rms[:, :, None], pidx_norm[:, :, None]]
    if prompt_tokens is not None:
        pt = np.asarray(prompt_tokens, dtype=np.float64).reshape(N, 1, 1)
        pt = np.repeat(np.log1p(np.maximum(pt, 0.0)), V, axis=1)
        parts.append(pt)
    return np.concatenate(parts, axis=-1).astype(np.float32)


def cheap_spectral_feats_array(X: np.ndarray) -> np.ndarray:
    """Exact StrandB3 15 permutation-invariant spectral stats generalized to any (N, V, D)."""
    x = np.asarray(X, dtype=np.float64)
    n, v, d = x.shape
    out = np.zeros((n, 15), dtype=np.float64)
    norms = np.sqrt(np.mean(x ** 2, axis=-1) + 1e-8)
    win_rms = np.mean(norms, axis=-1, keepdims=True) + 1e-6
    x_n = x / win_rms[:, :, None]
    v_norms = np.linalg.norm(x_n, axis=-1) + 1e-8
    u = x_n / v_norms[:, :, None]
    grams = np.einsum("ntd,nsd->nts", x_n, x_n)
    eigvals = np.maximum(np.linalg.eigvalsh(grams)[:, ::-1], 0.0)
    eig_sum = np.sum(eigvals, axis=-1, keepdims=True) + 1e-8
    sv_e = eigvals / eig_sum
    spec_ent = -np.sum(sv_e * np.log(sv_e + 1e-12), axis=-1)
    part_ratio = 1.0 / (np.sum(sv_e ** 2, axis=-1) + 1e-8)
    flat = x_n.reshape(n, -1)
    mu = flat.mean(axis=-1, keepdims=True)
    sd = flat.std(axis=-1, keepdims=True) + 1e-6
    std_flat = (flat - mu) / sd
    kurt = np.clip(np.mean(std_flat ** 4, axis=-1) - 3.0, -5.0, 20.0)
    skew = np.clip(np.mean(std_flat ** 3, axis=-1), -5.0, 5.0)
    cos_all = np.sum(u[:, 1:, :] * u[:, :-1, :], axis=-1)
    step_v = x_n[:, 1:, :] - x_n[:, :-1, :]
    step_n = np.linalg.norm(step_v, axis=-1) / math.sqrt(d)
    step_u = step_v / (np.linalg.norm(step_v, axis=-1, keepdims=True) + 1e-8)
    curv = np.sum(step_u[:, 1:, :] * step_u[:, :-1, :], axis=-1)
    norm_ratio = np.clip(v_norms[:, -1] / (v_norms[:, 0] + 1e-6), 0.0, 10.0)
    raw_norm_span = np.clip(np.log((norms.max(axis=-1) + 1e-6) / (norms.min(axis=-1) + 1e-6)), 0.0, 6.0)
    out[:, 0] = spec_ent
    out[:, 1] = part_ratio
    out[:, 2] = sv_e[:, 0]
    out[:, 3] = sv_e[:, 1] if v >= 2 else 0.0
    out[:, 4] = kurt
    out[:, 5] = skew
    out[:, 6] = cos_all.mean(axis=-1)
    out[:, 7] = cos_all.min(axis=-1)
    s1 = max(1, (v - 1) // 3)
    s2 = max(s1 + 1, 2 * (v - 1) // 3)
    out[:, 8] = step_n[:, :s1].mean(axis=-1)
    out[:, 9] = step_n[:, s1:s2].mean(axis=-1) if s2 > s1 else step_n[:, -1]
    out[:, 10] = step_n[:, s2:].mean(axis=-1) if s2 < step_n.shape[1] else step_n[:, -1]
    c_mid = max(1, curv.shape[1] // 2)
    out[:, 11] = curv[:, :c_mid].mean(axis=-1)
    out[:, 12] = curv[:, c_mid:].mean(axis=-1) if c_mid < curv.shape[1] else curv[:, -1]
    out[:, 13] = norm_ratio
    out[:, 14] = raw_norm_span
    assert np.isfinite(out).all()
    return out.astype(np.float32)


def fit_pooled_pca(X_fit: np.ndarray, k: int = 16) -> dict[str, Any]:
    N, V, D = X_fit.shape
    Xflat = np.asarray(X_fit, dtype=np.float32).reshape(-1, D)
    mu = Xflat.mean(axis=0, dtype=np.float64)
    Xc = (Xflat - mu[None, :]).astype(np.float32)
    k_eff = min(k, D, len(Xc))
    # Fast randomized SVD (exact for low-rank top-k, 50x faster on 10080x3072)
    rng = np.random.default_rng(20261230)
    if min(Xc.shape) <= 64:
        _, _, Vt = np.linalg.svd(Xc.astype(np.float64), full_matrices=False)
        comps = Vt[:k_eff]
    else:
        oversample = min(k_eff + 16, min(Xc.shape))
        Omega = rng.standard_normal((D, oversample)).astype(np.float32)
        Y = Xc @ Omega
        Q, _ = np.linalg.qr(Y, mode="reduced")
        # One power iteration for sharp spectrum accuracy
        Z = Xc.T @ Q
        Qz, _ = np.linalg.qr(Z, mode="reduced")
        Y2 = Xc @ Qz
        Q, _ = np.linalg.qr(Y2, mode="reduced")
        B = Q.T @ Xc  # (oversample, D)
        _, _, Vt = np.linalg.svd(B.astype(np.float64), full_matrices=False)
        comps = Vt[:k_eff]
    return {"mu": mu.astype(np.float64), "comps": comps.astype(np.float64), "k": k_eff}


def transform_pooled_pca(X: np.ndarray, pca: dict[str, Any]) -> np.ndarray:
    X32 = np.asarray(X, dtype=np.float32)
    mu32 = pca["mu"].astype(np.float32)
    comps32 = pca["comps"].astype(np.float32)
    zz = np.einsum("nvd,kd->nvk", X32 - mu32[None, None, :], comps32)
    feats = np.concatenate([zz.mean(axis=1), zz[:, -1, :], zz[:, -1, :] - zz[:, 0, :]], axis=-1)
    return feats.astype(np.float32)


# =============================================================================
# 3. GPU Neural Architectures & Control Models
# =============================================================================

class PreLNTransformerBlock(nn.Module):
    def __init__(self, d_model: int, nhead: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.dropout = dropout
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, V, D = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).reshape(B, V, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = F.scaled_dot_product_attention(q, k, v, dropout_p=(self.dropout if self.training else 0.0))
        attn = attn.transpose(1, 2).reshape(B, V, D)
        x = x + self.drop(self.proj(attn))
        x = x + self.ffn(self.ln2(x))
        return x


class CanonSpiralSSETiny(nn.Module):
    """~14K-param per-visit MLP + 2-layer bidirectional Transformer (d=32, H=4) + pooled/visit head."""

    def __init__(self, in_dim: int, d_model: int = 32, nhead: int = 4, d_ff: int = 32, zdim: int = 16, dropout: float = 0.1) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.zdim = zdim
        self.in_mlp = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([PreLNTransformerBlock(d_model, nhead, d_ff, dropout) for _ in range(2)])
        self.final_ln = nn.LayerNorm(d_model)
        self.z_proj = nn.Linear(d_model, zdim)
        self.visit_head = nn.Sequential(
            nn.Linear(d_model + zdim, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )
        self.traj_head = nn.Sequential(
            nn.Linear(zdim, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.in_mlp(x)
        for blk in self.blocks:
            h = blk(h)
        h = self.final_ln(h)
        z = self.z_proj(h.mean(dim=1))
        return h, z

    def decode(self, h: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        V = h.shape[1]
        z_exp = z.unsqueeze(1).expand(-1, V, -1)
        v_logits = self.visit_head(torch.cat([h, z_exp], dim=-1)).squeeze(-1)
        t_logits = self.traj_head(z).squeeze(-1)
        return v_logits, t_logits

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h, z = self.encode(x)
        v_logits, t_logits = self.decode(h, z)
        return {"h": h, "z": z, "visit_logits": v_logits, "traj_logits": t_logits}


class CanonSpiralTransformer(nn.Module):
    """Unified backbone supporting:
      - CanonSpiral_Looped_P2R4x2C2: P2 + (R4)^2 + C2 (8 unique blocks, 12 executed layers)
      - CTRL_non_looped_param_matched: P2 + U4 + C2 (8 unique blocks, 8 executed layers, 0.0% param diff)
      - CTRL_non_looped_flop_matched: P2 + U8 + C2 (12 unique blocks, 12 executed layers, FLOP-matched)
    """

    def __init__(
        self,
        in_dim: int,
        mode: str = "looped_p2r4x2c2",
        d_model: int = 64,
        nhead: int = 4,
        d_ff: int = 128,
        zdim: int = 16,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.mode = mode
        self.d_model = d_model
        self.zdim = zdim
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.prelude = nn.ModuleList([PreLNTransformerBlock(d_model, nhead, d_ff, dropout) for _ in range(2)])
        if mode == "looped_p2r4x2c2":
            self.core = nn.ModuleList([PreLNTransformerBlock(d_model, nhead, d_ff, dropout) for _ in range(4)])
            self.loops = 2
            self.executed_layers = 12
        elif mode == "non_looped_param_matched":
            self.core = nn.ModuleList([PreLNTransformerBlock(d_model, nhead, d_ff, dropout) for _ in range(4)])
            self.loops = 1
            self.executed_layers = 8
        elif mode == "non_looped_flop_matched":
            self.core = nn.ModuleList([PreLNTransformerBlock(d_model, nhead, d_ff, dropout) for _ in range(8)])
            self.loops = 1
            self.executed_layers = 12
        else:
            raise ValueError(f"Unknown mode: {mode}")
        self.coda = nn.ModuleList([PreLNTransformerBlock(d_model, nhead, d_ff, dropout) for _ in range(2)])
        self.final_ln = nn.LayerNorm(d_model)
        self.z_proj = nn.Linear(d_model, zdim)
        # Causal contribution head: consumes [h_v, h_v - h_{v-1}, z]
        self.visit_head = nn.Sequential(
            nn.Linear(d_model * 2 + zdim, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        self.traj_head = nn.Sequential(
            nn.Linear(zdim, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.in_proj(x)
        for blk in self.prelude:
            h = blk(h)
        for _ in range(self.loops):
            for blk in self.core:
                h = blk(h)
        for blk in self.coda:
            h = blk(h)
        h = self.final_ln(h)
        z = self.z_proj(h.mean(dim=1))
        return h, z

    def decode(self, h: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        V = h.shape[1]
        dh = torch.zeros_like(h)
        dh[:, 1:, :] = h[:, 1:, :] - h[:, :-1, :]
        z_exp = z.unsqueeze(1).expand(-1, V, -1)
        v_logits = self.visit_head(torch.cat([h, dh, z_exp], dim=-1)).squeeze(-1)
        t_logits = self.traj_head(z).squeeze(-1)
        return v_logits, t_logits

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h, z = self.encode(x)
        v_logits, t_logits = self.decode(h, z)
        return {"h": h, "z": z, "visit_logits": v_logits, "traj_logits": t_logits}


class PassClockCalibratorWrapper(nn.Module):
    """~98% frozen CanonSpiral_Looped core + ~2% per-visit affine PassClockCalibrator + readout heads."""

    def __init__(self, base_model: CanonSpiralTransformer, n_visits: int = MAX_V) -> None:
        super().__init__()
        self.base = deepcopy(base_model)
        for p in self.base.parameters():
            p.requires_grad = False
        F_in = self.base.in_dim
        D_m = self.base.d_model
        self.in_scale = nn.Parameter(torch.ones(1, n_visits, F_in))
        self.in_shift = nn.Parameter(torch.zeros(1, n_visits, F_in))
        self.out_scale = nn.Parameter(torch.ones(1, n_visits, D_m))
        self.out_shift = nn.Parameter(torch.zeros(1, n_visits, D_m))
        # Unfreeze only the lightweight readout heads (~1.5% + affine ~0.4% ~= 2.0%)
        for p in self.base.visit_head.parameters():
            p.requires_grad = True
        for p in self.base.traj_head.parameters():
            p.requires_grad = True

    def trainable_fraction(self) -> tuple[int, int, float]:
        tot = sum(p.numel() for p in self.parameters())
        trn = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return trn, tot, float(trn) / max(tot, 1)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        V = x.shape[1]
        xa = x * self.in_scale[:, :V, :] + self.in_shift[:, :V, :]
        h, _ = self.base.encode(xa)
        ha = h * self.out_scale[:, :V, :] + self.out_shift[:, :V, :]
        z = self.base.z_proj(ha.mean(dim=1))
        return ha, z

    def decode(self, h: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.base.decode(h, z)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h, z = self.encode(x)
        v_logits, t_logits = self.decode(h, z)
        return {"h": h, "z": z, "visit_logits": v_logits, "traj_logits": t_logits}


class ClockMLP(nn.Module):
    """Explicit clock-only nonlinear control (CTRL_clock_only MLP companion to Ridge)."""

    def __init__(self, in_dim: int, hidden: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.v_head = nn.Linear(hidden, 1)
        self.t_head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.net(x)
        v_logits = self.v_head(h).squeeze(-1)
        t_logits = self.t_head(h.mean(dim=1)).squeeze(-1)
        return {"h": h, "z": h.mean(dim=1), "visit_logits": v_logits, "traj_logits": t_logits}


class RawSSEStrandB3(nn.Module):
    """Exact StrandB3 raw-coordinate SSE baseline (2,545 params on 64B hive codes: 32 state + 8 delta + 6 onehot)."""

    def __init__(self, hidden: int = 32, zdim: int = 16) -> None:
        super().__init__()
        self.e1 = nn.Linear(46, hidden)
        self.e2 = nn.Linear(hidden, zdim)
        self.l1 = nn.Linear(zdim + 14, 16)
        self.l2 = nn.Linear(16, 1)

    def encode(self, trips: torch.Tensor) -> torch.Tensor:
        b, t, _ = trips.shape
        h = F.relu(self.e1(trips.reshape(-1, 46))).reshape(b, t, -1)
        return F.relu(self.e2(h)).mean(dim=1)

    def forward(self, trips: torch.Tensor, aux: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(trips)
        b, t, _ = aux.shape
        z_exp = z.unsqueeze(1).expand(-1, t, -1)
        xa = torch.cat([z_exp, aux], dim=-1)
        logits = self.l2(F.relu(self.l1(xa))).squeeze(-1)
        return logits, z


def count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


# =============================================================================
# 4. Domain Alignment Losses (CORAL + Multi-Bandwidth RBF-MMD) & GPU Training
# =============================================================================

def coral_loss(src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    if src.shape[0] < 3 or tgt.shape[0] < 3:
        return src.new_zeros(())
    sc = src - src.mean(dim=0, keepdim=True)
    tc = tgt - tgt.mean(dim=0, keepdim=True)
    cov_s = (sc.T @ sc) / (src.shape[0] - 1)
    cov_t = (tc.T @ tc) / (tgt.shape[0] - 1)
    mean_diff = F.mse_loss(src.mean(dim=0), tgt.mean(dim=0))
    d = src.shape[1]
    cov_diff = torch.sum((cov_s - cov_t) ** 2) / (4.0 * d * d)
    return mean_diff + cov_diff


def rbf_mmd_loss(src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    if src.shape[0] < 3 or tgt.shape[0] < 3:
        return src.new_zeros(())
    # Subsample up to 256 rows inside graph-safe fixed slicing for O(B^2) MMD speed
    if src.shape[0] > 256:
        src = src[:256]
    if tgt.shape[0] > 256:
        tgt = tgt[:256]
    xx = torch.cdist(src, src, p=2) ** 2
    yy = torch.cdist(tgt, tgt, p=2) ** 2
    xy = torch.cdist(src, tgt, p=2) ** 2
    with torch.no_grad():
        med = torch.median(xy).clamp(min=1e-3)
    mmd = src.new_zeros(())
    for scale in (0.5, 1.0, 2.0, 4.0):
        gamma = 1.0 / (2.0 * scale * med)
        mmd = mmd + torch.exp(-gamma * xx).mean() + torch.exp(-gamma * yy).mean() - 2.0 * torch.exp(-gamma * xy).mean()
    return mmd / 4.0


def train_sequence_model(
    model: nn.Module,
    X_tr: np.ndarray,
    y_visit: np.ndarray | None,
    y_traj: np.ndarray | None,
    device: torch.device,
    epochs: int = 250,
    lr: float = 2e-3,
    weight_decay: float = 1e-2,
    batch_size: int = 2048,
    lambda_interp: float = 0.2,
    X_uda_tgt: np.ndarray | None = None,
    lambda_coral: float = 0.5,
    lambda_mmd: float = 0.5,
    seed: int = 20261230,
    shuffle_visits: bool = False,
) -> nn.Module:
    set_all_seeds(seed)
    model = model.to(device)
    model.train()

    X_np = np.asarray(X_tr, dtype=np.float32)
    if shuffle_visits:
        rng = np.random.default_rng(seed + 9991)
        perm_v = rng.permutation(X_np.shape[1])
        X_np = X_np[:, perm_v, :]

    Xt = torch.tensor(X_np, dtype=torch.float32, device=device)
    yv_t = torch.tensor(np.asarray(y_visit, dtype=np.float32), device=device) if y_visit is not None else None
    if yv_t is not None and shuffle_visits:
        rng = np.random.default_rng(seed + 9991)
        perm_v = rng.permutation(X_np.shape[1])
        yv_t = yv_t[:, perm_v]
    yt_t = torch.tensor(np.asarray(y_traj, dtype=np.float32), device=device) if y_traj is not None else None
    Xt_uda = torch.tensor(np.asarray(X_uda_tgt, dtype=np.float32), device=device) if X_uda_tgt is not None else None

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n = Xt.shape[0]
    n_tgt = Xt_uda.shape[0] if Xt_uda is not None else 0
    use_interp = bool(lambda_interp > 0.0 and hasattr(model, "decode") and n >= 2)
    use_uda = bool(Xt_uda is not None and n_tgt >= 3)
    eta_min = lr * 0.05

    def _compute_loss(xb: torch.Tensor, yvb: torch.Tensor | None, ytb: torch.Tensor | None, xtb: torch.Tensor | None) -> torch.Tensor:
        nb = xb.shape[0]
        parts = [xb]
        if use_interp:
            parts.append(0.5 * (xb + torch.roll(xb, shifts=1, dims=0)))
        if use_uda and xtb is not None:
            parts.append(xtb)
        xc = torch.cat(parts, dim=0) if len(parts) > 1 else xb
        outc = model(xc)
        h_s = outc["h"][:nb]
        z_s = outc["z"][:nb]
        vl_s = outc["visit_logits"][:nb]
        tl_s = outc["traj_logits"][:nb]
        loss = xb.new_zeros(())
        if yvb is not None:
            loss = loss + F.binary_cross_entropy_with_logits(vl_s, yvb)
        if ytb is not None:
            loss = loss + F.binary_cross_entropy_with_logits(tl_s, ytb)
        offset = nb
        if use_interp:
            z_m = outc["z"][offset: offset + nb]
            vl_m = outc["visit_logits"][offset: offset + nb]
            tl_m = outc["traj_logits"][offset: offset + nb]
            offset += nb
            h_lat = 0.5 * (h_s + torch.roll(h_s, shifts=1, dims=0))
            z_lat = 0.5 * (z_s + torch.roll(z_s, shifts=1, dims=0))
            v_lat, t_lat = model.decode(h_lat, z_lat)
            l_interp = (
                F.mse_loss(torch.sigmoid(v_lat), torch.sigmoid(vl_m))
                + F.mse_loss(torch.sigmoid(t_lat), torch.sigmoid(tl_m))
                + 0.25 * F.mse_loss(z_lat, z_m)
            )
            loss = loss + lambda_interp * l_interp
        if use_uda and xtb is not None:
            h_t = outc["h"][offset:]
            z_t = outc["z"][offset:]
            l_c = coral_loss(z_s, z_t) + 0.5 * coral_loss(h_s.mean(dim=1), h_t.mean(dim=1))
            l_m = rbf_mmd_loss(z_s, z_t)
            loss = loss + lambda_coral * l_c + lambda_mmd * l_m
        return loss

    # Fast CUDA Graph path on GPU (eliminates Windows WDDM per-kernel dispatch overhead -> ~50x faster!)
    if device.type == "cuda" and epochs >= 10 and n <= batch_size:
        try:
            lr_t = torch.tensor(lr, dtype=torch.float32, device=device)
            lrs_gpu = torch.tensor(
                [eta_min + 0.5 * (lr - eta_min) * (1.0 + math.cos(math.pi * ep / max(epochs, 1))) for ep in range(epochs)],
                dtype=torch.float32, device=device,
            )
            opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay, fused=True, capturable=True)
            for pg in opt.param_groups:
                pg["lr"] = lr_t

            # Static input buffers (perm-copied in-place every epoch for fresh random midpoint pairs)
            xb_buf = Xt.clone()
            yvb_buf = yv_t.clone() if yv_t is not None else None
            ytb_buf = yt_t.clone() if yt_t is not None else None
            xt_bs = min(n_tgt, 512) if use_uda else 0
            xtb_buf = Xt_uda[:xt_bs].clone() if use_uda else None

            s = torch.cuda.Stream(device=device)
            s.wait_stream(torch.cuda.current_stream(device=device))
            with torch.cuda.stream(s):
                for _ in range(3):
                    opt.zero_grad(set_to_none=False)
                    loss = _compute_loss(xb_buf, yvb_buf, ytb_buf, xtb_buf)
                    loss.backward()
                    opt.step()
            torch.cuda.current_stream(device=device).wait_stream(s)

            g = torch.cuda.CUDAGraph()
            opt.zero_grad(set_to_none=False)
            with torch.cuda.graph(g):
                loss = _compute_loss(xb_buf, yvb_buf, ytb_buf, xtb_buf)
                loss.backward()
                opt.step()
                opt.zero_grad(set_to_none=False)

            for ep in range(epochs):
                lr_t.copy_(lrs_gpu[ep])
                if use_interp and (ep % 4 == 0):
                    p_idx = torch.randperm(n, device=device)
                    xb_buf.copy_(Xt[p_idx])
                    if yvb_buf is not None:
                        yvb_buf.copy_(yv_t[p_idx])
                    if ytb_buf is not None:
                        ytb_buf.copy_(yt_t[p_idx])
                if use_uda and n_tgt > xt_bs and (ep % 4 == 0):
                    t_idx = torch.randint(0, n_tgt, (xt_bs,), device=device)
                    xtb_buf.copy_(Xt_uda[t_idx])
                g.replay()

            torch.cuda.synchronize(device=device)
            del g, opt, xb_buf, yvb_buf, ytb_buf, xtb_buf, lrs_gpu, lr_t
            model.eval()
            return model
        except RuntimeError as e:
            # Clean fallback to fused eager mode if CUDA graph capture fails
            torch.cuda.synchronize(device=device)
            if not getattr(train_sequence_model, "_warned_cg", False):
                print(f"[WARN] CUDAGraph fallback to fused eager: {e}", flush=True)
                train_sequence_model._warned_cg = True

    # Eager fallback (CPU or large batch)
    opt_kwargs: dict[str, Any] = {"lr": lr, "weight_decay": weight_decay}
    if device.type == "cuda":
        opt_kwargs["fused"] = True
    opt = torch.optim.AdamW(trainable_params, **opt_kwargs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=eta_min)

    bs = min(batch_size, n)
    bs_tgt = min(batch_size, n_tgt) if use_uda else 0
    full_batch = bs >= n

    for _ in range(epochs):
        if full_batch:
            batches = [None]
        else:
            perm = torch.randperm(n, device=device)
            batches = [perm[start: start + bs] for start in range(0, n, bs) if (n - start) >= 2]

        for idx in batches:
            if idx is None:
                xb, yvb, ytb = Xt, yv_t, yt_t
            else:
                xb = Xt[idx]
                yvb = yv_t[idx] if yv_t is not None else None
                ytb = yt_t[idx] if yt_t is not None else None
            xtb = None
            if use_uda:
                xtb = Xt_uda if bs_tgt >= n_tgt else Xt_uda[torch.randint(0, n_tgt, (bs_tgt,), device=device)]
            opt.zero_grad(set_to_none=True)
            loss = _compute_loss(xb, yvb, ytb, xtb)
            loss.backward()
            if device.type != "cuda":
                torch.nn.utils.clip_grad_norm_(trainable_params, 2.0)
            opt.step()
        sched.step()

    model.eval()
    return model


@torch.no_grad()
def predict_sequence_model(
    model: nn.Module,
    X: np.ndarray,
    device: torch.device,
    shuffle_visits_seed: int | None = None,
) -> dict[str, Any]:
    model.eval()
    X_np = np.asarray(X, dtype=np.float32)
    perm_v = None
    if shuffle_visits_seed is not None:
        rng = np.random.default_rng(shuffle_visits_seed + 9991)
        perm_v = rng.permutation(X_np.shape[1])
        X_np = X_np[:, perm_v, :]
    Xt = torch.tensor(X_np, dtype=torch.float32, device=device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = model(Xt)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    v_probs = torch.sigmoid(out["visit_logits"]).cpu().numpy()
    t_probs = torch.sigmoid(out["traj_logits"]).cpu().numpy()
    v_logits = out["visit_logits"].cpu().numpy()
    t_logits = out["traj_logits"].cpu().numpy()
    z = out["z"].cpu().numpy()
    if perm_v is not None:
        inv = np.argsort(perm_v)
        v_probs = v_probs[:, inv]
        v_logits = v_logits[:, inv]
    return {
        "v_probs": v_probs,
        "t_probs": t_probs,
        "v_logits": v_logits,
        "t_logits": t_logits,
        "z": z,
        "ms_per_traj": float(elapsed_ms / max(len(X_np), 1)),
    }


def make_sse_inputs(S: np.ndarray, D: np.ndarray, mu_s: np.ndarray, sd_s: np.ndarray, mu_d: np.ndarray, sd_d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    N, V, _ = S.shape
    Sstd = (S - mu_s[None, :, :]) / sd_s[None, :, :]
    Dstd = (D - mu_d[None, :, :]) / sd_d[None, :, :]
    oh = np.zeros((N, V, V), dtype=np.float32)
    for v in range(V):
        oh[:, v, v] = 1.0
    trips = np.concatenate([Sstd, Dstd, oh], axis=-1).astype(np.float32)
    aux = np.concatenate([oh, Dstd], axis=-1).astype(np.float32)
    return trips, aux


def fit_strandb3_std(S: np.ndarray, D: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mu_s = S.mean(axis=0)
    sd_s = np.sqrt(np.maximum(S.var(axis=0), 1e-8))
    mu_d = D.mean(axis=0)
    sd_d = np.sqrt(np.maximum(D.var(axis=0), 1e-8))
    return mu_s.astype(np.float32), sd_s.astype(np.float32), mu_d.astype(np.float32), sd_d.astype(np.float32)


def train_raw_sse(
    S_tr: np.ndarray,
    D_tr: np.ndarray,
    y_tr: np.ndarray,
    device: torch.device,
    epochs: int = 300,
    seed: int = 20261230,
) -> dict[str, Any]:
    set_all_seeds(seed)
    mu_s, sd_s, mu_d, sd_d = fit_strandb3_std(S_tr, D_tr)
    trips, aux = make_sse_inputs(S_tr, D_tr, mu_s, sd_s, mu_d, sd_d)
    model = RawSSEStrandB3().to(device)
    Tt = torch.tensor(trips, dtype=torch.float32, device=device)
    At = torch.tensor(aux, dtype=torch.float32, device=device)
    Yt = torch.tensor(np.asarray(y_tr, dtype=np.float32), device=device)
    model.train()
    if device.type == "cuda" and epochs >= 10:
        try:
            opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4, fused=True, capturable=True)
            s = torch.cuda.Stream(device=device)
            s.wait_stream(torch.cuda.current_stream(device=device))
            with torch.cuda.stream(s):
                for _ in range(3):
                    opt.zero_grad(set_to_none=False)
                    logits, _ = model(Tt, At)
                    F.binary_cross_entropy_with_logits(logits, Yt).backward()
                    opt.step()
            torch.cuda.current_stream(device=device).wait_stream(s)
            g = torch.cuda.CUDAGraph()
            opt.zero_grad(set_to_none=False)
            with torch.cuda.graph(g):
                logits, _ = model(Tt, At)
                F.binary_cross_entropy_with_logits(logits, Yt).backward()
                opt.step()
                opt.zero_grad(set_to_none=False)
            for _ in range(epochs):
                g.replay()
            torch.cuda.synchronize(device=device)
            del g, opt
            model.eval()
            return {"model": model, "mu_s": mu_s, "sd_s": sd_s, "mu_d": mu_d, "sd_d": sd_d, "params": count_params(model)}
        except RuntimeError:
            torch.cuda.synchronize(device=device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        logits, _ = model(Tt, At)
        loss = F.binary_cross_entropy_with_logits(logits, Yt)
        loss.backward()
        opt.step()
    model.eval()
    return {"model": model, "mu_s": mu_s, "sd_s": sd_s, "mu_d": mu_d, "sd_d": sd_d, "params": count_params(model)}


@torch.no_grad()
def predict_raw_sse(bundle: dict[str, Any], S: np.ndarray, D: np.ndarray, device: torch.device) -> dict[str, Any]:
    trips, aux = make_sse_inputs(S, D, bundle["mu_s"], bundle["sd_s"], bundle["mu_d"], bundle["sd_d"])
    Tt = torch.tensor(trips, dtype=torch.float32, device=device)
    At = torch.tensor(aux, dtype=torch.float32, device=device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    logits, z = bundle["model"](Tt, At)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    probs = torch.sigmoid(logits).cpu().numpy()
    return {
        "v_probs": probs,
        "t_probs": probs[:, -1],
        "z": z.cpu().numpy(),
        "ms_per_traj": float(elapsed_ms / max(len(S), 1)),
    }


def fit_eval_linear_visit_model(
    Z_tr: np.ndarray,
    y_tr: np.ndarray,
    Z_te: np.ndarray,
    D_tr: np.ndarray | None = None,
    D_te: np.ndarray | None = None,
    include_visit_oh: bool = True,
) -> tuple[np.ndarray, float]:
    """Fit LogisticRegression readout on trajectory features (+ optional visit onehot/delta) matching StrandB3."""
    N_tr, V = y_tr.shape
    N_te = len(Z_te)

    def _build(Z: np.ndarray, D: np.ndarray | None) -> np.ndarray:
        rows = []
        for i in range(len(Z)):
            for v in range(V):
                parts = [Z[i]]
                if include_visit_oh:
                    oh = np.zeros(V, dtype=np.float32)
                    oh[v] = 1.0
                    parts.append(oh)
                if D is not None:
                    parts.append(D[i, v])
                rows.append(np.concatenate(parts, axis=0))
        return np.stack(rows, axis=0)

    Xtr = _build(Z_tr, D_tr)
    Xte = _build(Z_te, D_te)
    mu = Xtr.mean(axis=0, keepdims=True)
    sd = np.maximum(Xtr.std(axis=0, keepdims=True), 1e-6)
    Xtr_s = (Xtr - mu) / sd
    Xte_s = (Xte - mu) / sd
    clf = LogisticRegression(C=1.0, max_iter=500)
    clf.fit(Xtr_s, y_tr.reshape(-1))
    t0 = time.perf_counter()
    p = clf.predict_proba(Xte_s)[:, 1].reshape(N_te, V)
    ms = (time.perf_counter() - t0) * 1000.0 / max(N_te, 1)
    return p, float(ms)


def fit_eval_linear_traj_model(Z_tr: np.ndarray, y_tr: np.ndarray, Z_te: np.ndarray, C: float = 0.5) -> tuple[np.ndarray, float]:
    mu = Z_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(Z_tr.std(axis=0, keepdims=True), 1e-6)
    Xtr_s = (Z_tr - mu) / sd
    Xte_s = (Z_te - mu) / sd
    clf = LogisticRegression(C=C, max_iter=500)
    clf.fit(Xtr_s, y_tr.reshape(-1))
    t0 = time.perf_counter()
    p = clf.predict_proba(Xte_s)[:, 1]
    ms = (time.perf_counter() - t0) * 1000.0 / max(len(Z_te), 1)
    return p, float(ms)


def fit_eval_clock_ridge_and_mlp(
    C_tr: np.ndarray,
    y_visit_tr: np.ndarray | None,
    y_traj_tr: np.ndarray | None,
    C_te: np.ndarray,
    device: torch.device,
    epochs: int = 200,
    seed: int = 20261230,
) -> dict[str, Any]:
    """CTRL_clock_only: Ridge + MLP on clock features ONLY."""
    N_tr, V, Fc = C_tr.shape
    N_te = C_te.shape[0]
    mu = C_tr.reshape(-1, Fc).mean(axis=0)
    sd = np.maximum(C_tr.reshape(-1, Fc).std(axis=0), 1e-6)
    Ctr_s = (C_tr - mu[None, None, :]) / sd[None, None, :]
    Cte_s = (C_te - mu[None, None, :]) / sd[None, None, :]

    # Ridge
    t0 = time.perf_counter()
    if y_visit_tr is not None:
        reg = Ridge(alpha=1.0).fit(Ctr_s.reshape(-1, Fc), y_visit_tr.reshape(-1).astype(np.float64))
        p_ridge_v = np.clip(reg.predict(Cte_s.reshape(-1, Fc)).reshape(N_te, V), 0.0, 1.0)
        p_ridge_t = p_ridge_v[:, -1]
    else:
        reg = Ridge(alpha=1.0).fit(Ctr_s.reshape(N_tr, -1), y_traj_tr.reshape(-1).astype(np.float64))
        p_ridge_t = np.clip(reg.predict(Cte_s.reshape(N_te, -1)), 0.0, 1.0)
        p_ridge_v = np.repeat(p_ridge_t[:, None], V, axis=1)
    ms_ridge = (time.perf_counter() - t0) * 1000.0 / max(N_te, 1)

    # MLP on GPU
    mlp = ClockMLP(Fc, hidden=32)
    mlp = train_sequence_model(
        mlp, Ctr_s, y_visit_tr, y_traj_tr, device=device,
        epochs=epochs, lr=3e-3, lambda_interp=0.0, seed=seed,
    )
    mlp_pred = predict_sequence_model(mlp, Cte_s, device=device)
    return {
        "ridge_v_probs": p_ridge_v,
        "ridge_t_probs": p_ridge_t,
        "ridge_ms": float(ms_ridge),
        "mlp_v_probs": mlp_pred["v_probs"],
        "mlp_t_probs": mlp_pred["t_probs"],
        "mlp_ms": mlp_pred["ms_per_traj"],
    }


# =============================================================================
# 5. Platt Calibration, Dual Abstention tau & Selective Risk-Coverage
# =============================================================================

def fit_platt_and_abstention(
    cal_logits: np.ndarray,
    cal_y: np.ndarray,
    cal_ood: np.ndarray,
) -> dict[str, float]:
    """Fit Platt (a, b) and unsupervised tau_ood (95th pct on train_cal) strictly on train_cal."""
    x = np.asarray(cal_logits, dtype=np.float64).reshape(-1, 1)
    y = np.asarray(cal_y, dtype=np.int64).reshape(-1)
    if len(np.unique(y)) < 2:
        a, b = 1.0, 0.0
    else:
        lr = LogisticRegression(C=10.0, max_iter=300)
        lr.fit(x, y)
        a = float(lr.coef_[0, 0])
        b = float(lr.intercept_[0])
        if a <= 0.05:
            a, b = 1.0, 0.0
    p_cal = 1.0 / (1.0 + np.exp(-np.clip(a * x.reshape(-1) + b, -30.0, 30.0)))
    ood_flat = np.asarray(cal_ood, dtype=np.float64).reshape(-1)
    tau_ood = float(np.quantile(ood_flat, 0.95))
    margin_cal = np.abs(p_cal - 0.5)
    tau_m85 = float(np.quantile(margin_cal, 0.15))
    tau_m70 = float(np.quantile(margin_cal, 0.30))
    return {
        "platt_a": a,
        "platt_b": b,
        "tau_ood_95": tau_ood,
        "tau_margin_85": tau_m85,
        "tau_margin_70": tau_m70,
    }


def evaluate_abstention_suite(
    eval_logits: np.ndarray,
    eval_y: np.ndarray,
    eval_ood: np.ndarray,
    cal_params: dict[str, float],
    id_ood_ref: np.ndarray | None = None,
) -> dict[str, Any]:
    logits = np.asarray(eval_logits, dtype=np.float64).reshape(-1)
    y = np.asarray(eval_y, dtype=np.int64).reshape(-1)
    ood = np.asarray(eval_ood, dtype=np.float64).reshape(-1)
    p = 1.0 / (1.0 + np.exp(-np.clip(cal_params["platt_a"] * logits + cal_params["platt_b"], -30.0, 30.0)))
    margin = np.abs(p - 0.5)
    ood_excess = np.maximum(0.0, ood - cal_params["tau_ood_95"])
    conf_score = margin - 0.25 * ood_excess

    # AURC (Brier risk & 0-1 error risk)
    order = np.argsort(-conf_score)
    y_ord = y[order]
    p_ord = p[order]
    brier_cum = np.cumsum((p_ord - y_ord) ** 2) / np.arange(1, len(y_ord) + 1)
    err_cum = np.cumsum(((p_ord >= 0.5).astype(np.int64) != y_ord).astype(np.float64)) / np.arange(1, len(y_ord) + 1)
    aurc_brier = float(np.mean(brier_cum))
    aurc_err = float(np.mean(err_cum))

    cov_stats = {}
    for cov in (1.0, 0.85, 0.70):
        k = max(2, int(round(cov * len(y_ord))))
        sel_y = y_ord[:k]
        sel_p = p_ord[:k]
        cov_stats[f"cov_{int(cov * 100)}"] = {
            "n_selected": int(k),
            "auroc": safe_auroc(sel_y, sel_p),
            "one_minus_brier": 1.0 - safe_brier(sel_y, sel_p),
            "brier": safe_brier(sel_y, sel_p),
            "acc": safe_acc(sel_y, sel_p),
            "ece": safe_ece(sel_y, sel_p),
        }

    # Automatic OOD gate + margin gate calibrated strictly on train_cal
    auto_ood_abstain = ood > cal_params["tau_ood_95"]
    auto_dual_abstain = auto_ood_abstain | (margin < cal_params["tau_margin_85"])
    keep_dual = ~auto_dual_abstain
    ood_sep_auroc = None
    if id_ood_ref is not None and len(id_ood_ref) > 0:
        id_flat = np.asarray(id_ood_ref, dtype=np.float64).reshape(-1)
        yy = np.concatenate([np.zeros(len(id_flat), dtype=np.int64), np.ones(len(ood), dtype=np.int64)])
        ss = np.concatenate([id_flat, ood])
        ood_sep_auroc = safe_auroc(yy, ss)

    return {
        "aurc_brier": aurc_brier,
        "aurc_err": aurc_err,
        "coverage_curves": cov_stats,
        "auto_ood_abstention_rate": float(np.mean(auto_ood_abstain)),
        "auto_dual_abstention_rate": float(np.mean(auto_dual_abstain)),
        "auto_dual_kept_n": int(np.sum(keep_dual)),
        "auto_dual_kept_one_minus_brier": (1.0 - safe_brier(y[keep_dual], p[keep_dual])) if np.sum(keep_dual) >= 2 else None,
        "auto_dual_kept_auroc": safe_auroc(y[keep_dual], p[keep_dual]) if np.sum(keep_dual) >= 2 else None,
        "ood_mean_ratio": float(np.mean(ood)),
        "ood_p95_ratio": float(np.quantile(ood, 0.95)),
        "ood_separation_auroc_vs_id": ood_sep_auroc,
    }


# =============================================================================
# 6. EvalMath Strict Preflight Wrapper & MAM-02 3D Pareto Frontier
# =============================================================================

def run_evalmath_comparison(
    evalmath_script: Path,
    out_dir: Path,
    slug: str,
    unit_ids: list[str],
    treat_unit_briers_by_seed: list[np.ndarray],
    base_unit_briers_by_seed: list[np.ndarray],
    confirm_units_planned: int,
    planned_comparisons: int = 6,
) -> dict[str, Any]:
    """Run exact unmodified evalmath_preflight.py --strict --report on per-unit (1 - Brier) paired effects."""
    treat_mean = np.mean(np.stack(treat_unit_briers_by_seed, axis=0), axis=0)
    base_mean = np.mean(np.stack(base_unit_briers_by_seed, axis=0), axis=0)
    paired_eff = base_mean - treat_mean  # positive => treatment has lower Brier (higher 1 - Brier)

    # Honest unit-local matched sham effects: pairwise fit-seed differences of treatment (zero true effect)
    n_seeds = len(treat_unit_briers_by_seed)
    pilot_rows = []
    for i, uid in enumerate(unit_ids):
        shams = []
        if n_seeds >= 2:
            for a in range(n_seeds):
                for b in range(a + 1, n_seeds):
                    d_ab = float(np.clip(treat_unit_briers_by_seed[a][i] - treat_unit_briers_by_seed[b][i], -1.0, 1.0))
                    shams.append(f"{d_ab:.6f}")
        else:
            shams.append("0.000000")
        eff_i = float(np.clip(paired_eff[i], -1.0, 1.0))
        pilot_rows.append({
            "unit_id": str(uid),
            "paired_effect": f"{eff_i:.6f}",
            "sham_effects": shams,
        })

    spec = {
        "schema_version": 1,
        "experiment_id": f"NK-SPIRAL-BEHOLDER-GPU-01/{slug}",
        "independent_unit": "root_world",
        "alpha": "0.05",
        "scientific_min_effect": "0.05",
        "target_effect": "0.10",
        "measurement_resolution": "0.005",
        "sham_quantile": "0.95",
        "sham_confidence": "0.95",
        "planned_comparisons": int(planned_comparisons),
        "confirm_units_planned": int(confirm_units_planned),
        "pilot_from_development_only": True,
        "heldout_sealed": True,
        "units_independent": True,
        "pilot": pilot_rows,
    }
    in_path = out_dir / f"{slug}_input.json"
    out_path = out_dir / f"{slug}_preflight.json"
    write_json_lf(in_path, spec)

    proc = subprocess.run(
        [sys.executable, str(evalmath_script), "--pilot", str(in_path), "--out", str(out_path), "--strict", "--report"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode not in (0, 2):
        raise RuntimeError(f"evalmath_preflight failed ({proc.returncode}) on {slug}: {proc.stderr}")
    raw_out = out_path.read_text(encoding="utf-8")
    # Ensure LF line endings and zero local paths
    out_obj = json.loads(raw_out)
    write_json_lf(out_path, out_obj)
    return {
        "slug": slug,
        "strict_exit_code": int(proc.returncode),
        "pilot_worlds": int(len(unit_ids)),
        "mean_paired_effect_1m_brier": float(np.mean(paired_eff)),
        "report": out_obj,
        "input_file": f"receipts/evalmath/{slug}_input.json",
        "preflight_file": f"receipts/evalmath/{slug}_preflight.json",
    }


def mam02_3d_pareto_bootstrap(
    methods_unit_metrics: dict[str, dict[str, Any]],
    n_boot: int = 5000,
    alpha: float = 0.05,
    seed: int = 20261230,
) -> dict[str, Any]:
    """MAM-02 3D simultaneous Bonferroni paired root-bootstrap over (1 - Brier, obj2, -ms_per_root).

    Each entry in methods_unit_metrics has:
      - 'one_minus_brier': np.ndarray of shape (N_units,)
      - 'obj2': np.ndarray of shape (N_units,) (selective accuracy or invariance-adjusted skill)
      - 'neg_ms': np.ndarray of shape (N_units,) (-ms_per_root)
    """
    names = sorted(methods_unit_metrics.keys())
    n_units = len(methods_unit_metrics[names[0]]["one_minus_brier"])
    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, n_units, size=(n_boot, n_units))

    point = {}
    boot_mat = {}
    for m in names:
        a1 = np.asarray(methods_unit_metrics[m]["one_minus_brier"], dtype=np.float64)
        a2 = np.asarray(methods_unit_metrics[m]["obj2"], dtype=np.float64)
        a3 = np.asarray(methods_unit_metrics[m]["neg_ms"], dtype=np.float64)
        point[m] = {
            "one_minus_brier": float(np.mean(a1)),
            "obj2": float(np.mean(a2)),
            "neg_ms_per_root": float(np.mean(a3)),
        }
        b1 = a1[boot_idx].mean(axis=1)
        b2 = a2[boot_idx].mean(axis=1)
        b3 = a3[boot_idx].mean(axis=1)
        boot_mat[m] = np.stack([b1, b2, b3], axis=1)  # (n_boot, 3)

    # Simultaneous Bonferroni over 3 dimensions -> per-dim alpha/3 -> two-sided quantiles at alpha/6 and 1 - alpha/6
    q_lo = alpha / 6.0
    q_hi = 1.0 - alpha / 6.0

    pairwise = {}
    strict_dom_by: dict[str, list[str]] = {m: [] for m in names}
    for i, ma in enumerate(names):
        for j, mb in enumerate(names):
            if i == j:
                continue
            diff = boot_mat[ma] - boot_mat[mb]  # (n_boot, 3)
            lo = np.quantile(diff, q_lo, axis=0)
            hi = np.quantile(diff, q_hi, axis=0)
            mu = diff.mean(axis=0)
            strict_dom = bool(np.all(lo >= -1e-12) and np.any(lo > 0.0))
            if strict_dom:
                strict_dom_by[mb].append(ma)
            pairwise[f"{ma}__vs__{mb}"] = {
                "mean_diff": [float(x) for x in mu],
                "bonf_ci_lo": [float(x) for x in lo],
                "bonf_ci_hi": [float(x) for x in hi],
                "strict_dominates": strict_dom,
            }

    # Point-estimate Pareto frontier
    pt_frontier = []
    for ma in names:
        va = np.array([point[ma]["one_minus_brier"], point[ma]["obj2"], point[ma]["neg_ms_per_root"]])
        dominated = False
        for mb in names:
            if mb == ma:
                continue
            vb = np.array([point[mb]["one_minus_brier"], point[mb]["obj2"], point[mb]["neg_ms_per_root"]])
            if np.all(vb >= va - 1e-12) and np.any(vb > va + 1e-12):
                dominated = True
                break
        if not dominated:
            pt_frontier.append(ma)

    stat_frontier = [m for m in names if len(strict_dom_by[m]) == 0]
    return {
        "n_units": int(n_units),
        "n_boot": int(n_boot),
        "alpha": float(alpha),
        "bonferroni_quantiles": [float(q_lo), float(q_hi)],
        "point_estimates": point,
        "point_pareto_frontier": pt_frontier,
        "statistically_nondominated_frontier": stat_frontier,
        "strictly_dominated_by": strict_dom_by,
        "pairwise_comparisons": pairwise,
    }


# =============================================================================
# 7. Suite 1: StrandB3 Sample-Shard Parity, perm_audit & interp_audit
# =============================================================================

def run_suite1_strandb3_parity(
    nb_sample: dict[str, Any],
    ik_sample: dict[str, Any],
    device: torch.device,
    epochs: int,
    seeds: list[int],
) -> dict[str, Any]:
    print("[Suite 1] Running StrandB3 Sample-Shard Parity, O(d)+S_d perm_audit, and interp_audit...", flush=True)
    out: dict[str, Any] = {"banks": {}, "cross_family_zero_shot": {}, "perm_audit": {}, "interp_audit": {}}

    # 1A. 4-fold unit-grouped OOF CV on nb43_dev_sample (14 units) and inky_dev_sample (12 units)
    for bname, sh in [("nb43_dev_sample", nb_sample), ("inky_dev_sample", ik_sample)]:
        S = sh["S"]
        D = sh["D"]
        y_bin = sh["y_bin"]
        unit_idx = sh["unit_idx"]
        pass_idx = sh["pass_idx"]
        uniq_u = np.unique(unit_idx)
        kf = KFold(n_splits=4, shuffle=True, random_state=20261230)

        methods = [
            "CanonSpiral_SSE_Tiny",
            "CanonSpiral_Looped_P2R4x2C2",
            "CanonSpiral_Looped_noInterp",
            "CanonSpiral_Looped_ClockCond",
            "CTRL_non_looped_param_matched",
            "CTRL_non_looped_flop_matched",
            "CTRL_shuffled_visit",
            "CTRL_clock_only_ridge",
            "CTRL_clock_only_mlp",
            "CTRL_cheap_spectral",
            "CTRL_cheap_pca_ridge",
            "CTRL_raw_SSE_strandB3",
        ]
        oof = {m: np.full_like(y_bin, np.nan, dtype=np.float64) for m in methods}
        ms_accum = {m: [] for m in methods}

        for fi, (tr_u_i, te_u_i) in enumerate(kf.split(uniq_u)):
            tr_mask = np.isin(unit_idx, uniq_u[tr_u_i])
            te_mask = np.isin(unit_idx, uniq_u[te_u_i])
            S_tr, S_te = S[tr_mask], S[te_mask]
            D_tr, D_te = D[tr_mask], D[te_mask]
            y_tr = y_bin[tr_mask]
            pi_tr, pi_te = pass_idx[tr_mask], pass_idx[te_mask]

            cal = UnsupervisedGeomCalibrator().fit(S_tr)
            U_tr, _ = cal.transform(S_tr)
            U_te, _ = cal.transform(S_te)
            C_tr = extract_u_clock(S_tr, pass_idx=pi_tr)
            C_te = extract_u_clock(S_te, pass_idx=pi_te)
            UC_tr = np.concatenate([U_tr, C_tr], axis=-1)
            UC_te = np.concatenate([U_te, C_te], axis=-1)

            fseed = seeds[0] + fi * 17
            # Neural models on GPU
            specs = [
                ("CanonSpiral_SSE_Tiny", CanonSpiralSSETiny(U_tr.shape[-1]), U_tr, U_te, 0.2, False),
                ("CanonSpiral_Looped_P2R4x2C2", CanonSpiralTransformer(U_tr.shape[-1], "looped_p2r4x2c2"), U_tr, U_te, 0.2, False),
                ("CanonSpiral_Looped_noInterp", CanonSpiralTransformer(U_tr.shape[-1], "looped_p2r4x2c2"), U_tr, U_te, 0.0, False),
                ("CanonSpiral_Looped_ClockCond", CanonSpiralTransformer(UC_tr.shape[-1], "looped_p2r4x2c2"), UC_tr, UC_te, 0.2, False),
                ("CTRL_non_looped_param_matched", CanonSpiralTransformer(U_tr.shape[-1], "non_looped_param_matched"), U_tr, U_te, 0.2, False),
                ("CTRL_non_looped_flop_matched", CanonSpiralTransformer(U_tr.shape[-1], "non_looped_flop_matched"), U_tr, U_te, 0.2, False),
                ("CTRL_shuffled_visit", CanonSpiralTransformer(U_tr.shape[-1], "looped_p2r4x2c2"), U_tr, U_te, 0.2, True),
            ]
            for mname, mod, xtr_m, xte_m, l_int, shuf in specs:
                mod = train_sequence_model(
                    mod, xtr_m, y_tr, y_tr[:, -1], device=device,
                    epochs=epochs, lr=2e-3, lambda_interp=l_int, seed=fseed, shuffle_visits=shuf,
                )
                pred = predict_sequence_model(mod, xte_m, device=device, shuffle_visits_seed=(fseed if shuf else None))
                oof[mname][te_mask] = pred["v_probs"]
                ms_accum[mname].append(pred["ms_per_traj"])

            # Clock-only controls
            clk = fit_eval_clock_ridge_and_mlp(C_tr, y_tr, y_tr[:, -1], C_te, device=device, epochs=min(epochs, 150), seed=fseed)
            oof["CTRL_clock_only_ridge"][te_mask] = clk["ridge_v_probs"]
            ms_accum["CTRL_clock_only_ridge"].append(clk["ridge_ms"])
            oof["CTRL_clock_only_mlp"][te_mask] = clk["mlp_v_probs"]
            ms_accum["CTRL_clock_only_mlp"].append(clk["mlp_ms"])

            # Anti-Theta cheap spectral (StrandB3 parity: [Z_spec, onehot, Dstd])
            _, _, mu_d, sd_d = fit_strandb3_std(S_tr, D_tr)
            Dtr_std = (D_tr - mu_d[None, :, :]) / sd_d[None, :, :]
            Dte_std = (D_te - mu_d[None, :, :]) / sd_d[None, :, :]
            Zsp_tr = cheap_spectral_feats_array(S_tr)
            Zsp_te = cheap_spectral_feats_array(S_te)
            p_sp, ms_sp = fit_eval_linear_visit_model(Zsp_tr, y_tr, Zsp_te, Dtr_std, Dte_std)
            oof["CTRL_cheap_spectral"][te_mask] = p_sp
            ms_accum["CTRL_cheap_spectral"].append(ms_sp)

            # Cheap pooled PCA + Ridge
            pca = fit_pooled_pca(S_tr, k=16)
            Zpp_tr = transform_pooled_pca(S_tr, pca)
            Zpp_te = transform_pooled_pca(S_te, pca)
            p_pp, ms_pp = fit_eval_linear_visit_model(Zpp_tr, y_tr, Zpp_te, Dtr_std, Dte_std)
            oof["CTRL_cheap_pca_ridge"][te_mask] = p_pp
            ms_accum["CTRL_cheap_pca_ridge"].append(ms_pp)

            # Exact StrandB3 raw SSE
            sse_b = train_raw_sse(S_tr, D_tr, y_tr, device=device, epochs=min(epochs + 50, 300), seed=fseed)
            sse_p = predict_raw_sse(sse_b, S_te, D_te, device=device)
            oof["CTRL_raw_SSE_strandB3"][te_mask] = sse_p["v_probs"]
            ms_accum["CTRL_raw_SSE_strandB3"].append(sse_p["ms_per_traj"])

        bank_res = {"n_units": int(len(uniq_u)), "n_traj": int(len(S)), "n_records": int(y_bin.size), "methods": {}}
        for m in methods:
            p = oof[m]
            bank_res["methods"][m] = {
                "auroc": safe_auroc(y_bin, p),
                "brier": safe_brier(y_bin, p),
                "one_minus_brier": 1.0 - safe_brier(y_bin, p),
                "acc05": safe_acc(y_bin, p),
                "ms_per_traj": float(np.mean(ms_accum[m])),
            }
        out["banks"][bname] = bank_res
        print(f"  [Suite 1A] {bname} 4-fold OOF done.", flush=True)

    # 1B. Bidirectional Zero-Shot & UDA Cross-Family Transfer on Sample Shards (3 seeds!)
    for src_name, dst_name, sh_s, sh_d in [
        ("nb43_sample", "inky_sample", nb_sample, ik_sample),
        ("inky_sample", "nb43_sample", ik_sample, nb_sample),
    ]:
        tkey = f"{src_name}_to_{dst_name}"
        S_s, D_s, y_s = sh_s["S"], sh_s["D"], sh_s["y_bin"]
        S_d, D_d, y_d = sh_d["S"], sh_d["D"], sh_d["y_bin"]
        cal_s = UnsupervisedGeomCalibrator().fit(S_s)
        U_s, _ = cal_s.transform(S_s)
        U_d_zs, _ = cal_s.transform(S_d)  # Strict Zero-Shot: source calibrator ONLY!
        # UDA: target unlabeled standardization (0 target labels!)
        cal_d_unlab = UnsupervisedGeomCalibrator().fit(S_d)
        U_d_uda, _ = cal_d_unlab.transform(S_d)

        res_dir: dict[str, Any] = {}
        for mname in [
            "CanonSpiral_SSE_Tiny_ZS",
            "CanonSpiral_Looped_ZS",
            "CanonSpiral_Looped_noInterp_ZS",
            "CanonSpiral_UDA",
            "CTRL_non_looped_param_matched_ZS",
            "CTRL_non_looped_flop_matched_ZS",
            "CTRL_shuffled_visit_ZS",
            "CTRL_raw_SSE_strandB3_ZS",
        ]:
            aucs, briers = [], []
            for sd in seeds:
                if mname == "CTRL_raw_SSE_strandB3_ZS":
                    sse_b = train_raw_sse(S_s, D_s, y_s, device=device, epochs=min(epochs + 50, 300), seed=sd)
                    pr = predict_raw_sse(sse_b, S_d, D_d, device=device)["v_probs"]
                else:
                    if mname == "CanonSpiral_SSE_Tiny_ZS":
                        mod = CanonSpiralSSETiny(U_s.shape[-1])
                        l_int, x_uda, x_eval, shuf = 0.2, None, U_d_zs, False
                    elif mname == "CanonSpiral_Looped_ZS":
                        mod = CanonSpiralTransformer(U_s.shape[-1], "looped_p2r4x2c2")
                        l_int, x_uda, x_eval, shuf = 0.2, None, U_d_zs, False
                    elif mname == "CanonSpiral_Looped_noInterp_ZS":
                        mod = CanonSpiralTransformer(U_s.shape[-1], "looped_p2r4x2c2")
                        l_int, x_uda, x_eval, shuf = 0.0, None, U_d_zs, False
                    elif mname == "CanonSpiral_UDA":
                        mod = CanonSpiralTransformer(U_s.shape[-1], "looped_p2r4x2c2")
                        l_int, x_uda, x_eval, shuf = 0.2, U_d_uda, U_d_uda, False
                    elif mname == "CTRL_non_looped_param_matched_ZS":
                        mod = CanonSpiralTransformer(U_s.shape[-1], "non_looped_param_matched")
                        l_int, x_uda, x_eval, shuf = 0.2, None, U_d_zs, False
                    elif mname == "CTRL_non_looped_flop_matched_ZS":
                        mod = CanonSpiralTransformer(U_s.shape[-1], "non_looped_flop_matched")
                        l_int, x_uda, x_eval, shuf = 0.2, None, U_d_zs, False
                    elif mname == "CTRL_shuffled_visit_ZS":
                        mod = CanonSpiralTransformer(U_s.shape[-1], "looped_p2r4x2c2")
                        l_int, x_uda, x_eval, shuf = 0.2, None, U_d_zs, True
                    mod = train_sequence_model(
                        mod, U_s, y_s, y_s[:, -1], device=device,
                        epochs=epochs, lr=2e-3, lambda_interp=l_int, X_uda_tgt=x_uda, seed=sd, shuffle_visits=shuf,
                    )
                    pr = predict_sequence_model(mod, x_eval, device=device, shuffle_visits_seed=(sd if shuf else None))["v_probs"]
                aucs.append(safe_auroc(y_d, pr))
                briers.append(safe_brier(y_d, pr))
            res_dir[mname] = {"auroc": mean_std(aucs), "brier": mean_std(briers)}

        # Linear controls: cheap_spectral (with & without delta) and cheap_pca_ridge
        _, _, mu_d, sd_d = fit_strandb3_std(S_s, D_s)
        D_s_std = (D_s - mu_d[None, :, :]) / sd_d[None, :, :]
        D_d_std = (D_d - mu_d[None, :, :]) / sd_d[None, :, :]
        p_sp, _ = fit_eval_linear_visit_model(cheap_spectral_feats_array(S_s), y_s, cheap_spectral_feats_array(S_d), D_s_std, D_d_std)
        res_dir["CTRL_cheap_spectral_ZS"] = {"auroc": mean_std([safe_auroc(y_d, p_sp)]), "brier": mean_std([safe_brier(y_d, p_sp)])}
        pca_s = fit_pooled_pca(S_s, k=16)
        p_pp, _ = fit_eval_linear_visit_model(transform_pooled_pca(S_s, pca_s), y_s, transform_pooled_pca(S_d, pca_s), D_s_std, D_d_std)
        res_dir["CTRL_cheap_pca_ridge_ZS"] = {"auroc": mean_std([safe_auroc(y_d, p_pp)]), "brier": mean_std([safe_brier(y_d, p_pp)])}
        out["cross_family_zero_shot"][tkey] = res_dir

    # 1C. Mandatory perm_audit (StrandB3 seed 261232780) + O(d) orthogonal rotation audit + interp_audit
    S_nb, D_nb, y_nb, u_nb = nb_sample["S"], nb_sample["D"], nb_sample["y_bin"], nb_sample["unit_idx"]
    uniq_nb = np.unique(u_nb)
    tr_m = np.isin(u_nb, uniq_nb[:10])
    te_m = ~tr_m

    cal_nb = UnsupervisedGeomCalibrator().fit(S_nb[tr_m])
    U_all, _ = cal_nb.transform(S_nb)

    rng_p = np.random.default_rng(STRANDB3_PERM_SEED)
    perm_32 = rng_p.permutation(32)
    rng_q = np.random.default_rng(STRANDB3_PERM_SEED + 1)
    Q_32, _ = np.linalg.qr(rng_q.standard_normal((32, 32)))
    Q_32 = Q_32.astype(np.float32)

    S_nb_perm = S_nb[:, :, perm_32]
    S_nb_rot = np.einsum("nvd,dk->nvk", S_nb, Q_32)
    U_perm, _ = cal_nb.transform(S_nb_perm)
    U_rot, _ = cal_nb.transform(S_nb_rot)

    mod_tiny_int = train_sequence_model(CanonSpiralSSETiny(36), U_all[tr_m], y_nb[tr_m], y_nb[tr_m, -1], device, epochs=epochs, lambda_interp=0.2, seed=seeds[0])
    mod_tiny_no = train_sequence_model(CanonSpiralSSETiny(36), U_all[tr_m], y_nb[tr_m], y_nb[tr_m, -1], device, epochs=epochs, lambda_interp=0.0, seed=seeds[0])
    mod_loop_int = train_sequence_model(CanonSpiralTransformer(36, "looped_p2r4x2c2"), U_all[tr_m], y_nb[tr_m], y_nb[tr_m, -1], device, epochs=epochs, lambda_interp=0.2, seed=seeds[0])
    mod_loop_no = train_sequence_model(CanonSpiralTransformer(36, "looped_p2r4x2c2"), U_all[tr_m], y_nb[tr_m], y_nb[tr_m, -1], device, epochs=epochs, lambda_interp=0.0, seed=seeds[0])
    sse_nb = train_raw_sse(S_nb[tr_m], D_nb[tr_m], y_nb[tr_m], device, epochs=min(epochs + 50, 300), seed=seeds[0])
    pca_nb = fit_pooled_pca(S_nb[tr_m], k=16)

    def _audit_pair(Z0: np.ndarray, Zp: np.ndarray, Zr: np.ndarray) -> dict[str, Any]:
        p_cos = float(np.mean([cos_flat(Z0[i], Zp[i]) for i in range(len(Z0))]))
        p_rel = float(np.mean([rel_l2_flat(Z0[i], Zp[i]) for i in range(len(Z0))]))
        r_cos = float(np.mean([cos_flat(Z0[i], Zr[i]) for i in range(len(Z0))]))
        r_rel = float(np.mean([rel_l2_flat(Z0[i], Zr[i]) for i in range(len(Z0))]))
        return {
            "perm_cosine_mean": p_cos,
            "perm_rel_l2_mean": p_rel,
            "rot_od_cosine_mean": r_cos,
            "rot_od_rel_l2_mean": r_rel,
            "canonicalized_perm": bool(p_cos >= 0.999999 and p_rel <= 1e-5),
            "canonicalized_od": bool(r_cos >= 0.999999 and r_rel <= 1e-5),
        }

    out["perm_audit"] = {
        "seed": STRANDB3_PERM_SEED,
        "u_geom_36d": _audit_pair(U_all, U_perm, U_rot),
        "CanonSpiral_SSE_Tiny": _audit_pair(
            predict_sequence_model(mod_tiny_int, U_all, device)["z"],
            predict_sequence_model(mod_tiny_int, U_perm, device)["z"],
            predict_sequence_model(mod_tiny_int, U_rot, device)["z"],
        ),
        "CanonSpiral_Looped_P2R4x2C2": _audit_pair(
            predict_sequence_model(mod_loop_int, U_all, device)["z"],
            predict_sequence_model(mod_loop_int, U_perm, device)["z"],
            predict_sequence_model(mod_loop_int, U_rot, device)["z"],
        ),
        "CTRL_cheap_spectral": _audit_pair(
            cheap_spectral_feats_array(S_nb),
            cheap_spectral_feats_array(S_nb_perm),
            cheap_spectral_feats_array(S_nb_rot),
        ),
        "CTRL_cheap_pca_ridge": _audit_pair(
            transform_pooled_pca(S_nb, pca_nb),
            transform_pooled_pca(S_nb_perm, pca_nb),
            transform_pooled_pca(S_nb_rot, pca_nb),
        ),
        "CTRL_raw_SSE_strandB3": _audit_pair(
            predict_raw_sse(sse_nb, S_nb, D_nb, device)["z"],
            predict_raw_sse(sse_nb, S_nb_perm, D_nb, device)["z"],
            predict_raw_sse(sse_nb, S_nb_rot, D_nb, device)["z"],
        ),
        "diagnostic_channel_moments_perm_only": _audit_pair(
            extract_channel_moments_perm_only(S_nb),
            extract_channel_moments_perm_only(S_nb_perm),
            extract_channel_moments_perm_only(S_nb_rot),
        ),
    }

    # Verify hard invariance assertion on canonical models!
    for ck in ("u_geom_36d", "CanonSpiral_SSE_Tiny", "CanonSpiral_Looped_P2R4x2C2"):
        pa = out["perm_audit"][ck]
        assert pa["canonicalized_perm"] and pa["canonicalized_od"], f"Invariance audit FAILED for {ck}: {pa}"

    # 1D. Mandatory interp_audit (same_class & cross_class pairs across held-out units)
    te_indices = np.where(te_m)[0].tolist()
    same_pairs, cross_pairs = [], []
    for a in range(len(te_indices)):
        for b in range(a + 1, len(te_indices)):
            ia, ib = te_indices[a], te_indices[b]
            if u_nb[ia] == u_nb[ib]:
                continue
            for v in range(6):
                if y_nb[ia, v] == y_nb[ib, v] and len(same_pairs) < 48:
                    same_pairs.append((ia, ib, v))
                elif y_nb[ia, v] != y_nb[ib, v] and len(cross_pairs) < 48:
                    cross_pairs.append((ia, ib, v))

    def _run_interp_for_embedder(name: str, embed_fn: Any, Z_all: np.ndarray) -> dict[str, Any]:
        # Logistic readout on [Z, onehot(v)] matching StrandB3 interp_audit structure
        Xtr_l = np.stack([np.concatenate([Z_all[i], np.eye(6)[v]]) for i in np.where(tr_m)[0] for v in range(6)])
        ytr_l = np.array([y_nb[i, v] for i in np.where(tr_m)[0] for v in range(6)])
        clf = LogisticRegression(C=1.0, max_iter=500).fit(Xtr_l, ytr_l)
        res = {}
        for tag, pairs in (("same_class", same_pairs), ("cross_class", cross_pairs)):
            ent_end, ent_lat, ent_st, conf_end, conf_lat, dl2, ce_end, ce_lat = [], [], [], [], [], [], [], []
            for ia, ib, v in pairs:
                oh = np.eye(6)[v]
                pa = float(clf.predict_proba(np.concatenate([Z_all[ia], oh])[None, :])[0, 1])
                pb = float(clf.predict_proba(np.concatenate([Z_all[ib], oh])[None, :])[0, 1])
                zmid_lat = 0.5 * (Z_all[ia] + Z_all[ib])
                p_lat = float(clf.predict_proba(np.concatenate([zmid_lat, oh])[None, :])[0, 1])
                zmid_st = embed_fn(0.5 * (S_nb[ia] + S_nb[ib]), 0.5 * (D_nb[ia] + D_nb[ib]))
                p_st = float(clf.predict_proba(np.concatenate([zmid_st, oh])[None, :])[0, 1])
                ent_end.append(0.5 * (binary_entropy(pa) + binary_entropy(pb)))
                conf_end.append(0.5 * (max(pa, 1.0 - pa) + max(pb, 1.0 - pb)))
                ent_lat.append(binary_entropy(p_lat))
                ent_st.append(binary_entropy(p_st))
                conf_lat.append(max(p_lat, 1.0 - p_lat))
                dl2.append(abs(p_lat - p_st))
                if tag == "same_class":
                    yy = float(y_nb[ia, v])
                    cea = -(yy * math.log(max(pa, 1e-8)) + (1.0 - yy) * math.log(max(1.0 - pa, 1e-8)))
                    ceb = -(yy * math.log(max(pb, 1e-8)) + (1.0 - yy) * math.log(max(1.0 - pb, 1e-8)))
                    cel = -(yy * math.log(max(p_lat, 1e-8)) + (1.0 - yy) * math.log(max(1.0 - p_lat, 1e-8)))
                    ce_end.append(0.5 * (cea + ceb))
                    ce_lat.append(cel)
            row = {
                "n_pairs": len(pairs),
                "latent_interp_entropy_barrier_mean": float(np.mean(np.array(ent_lat) - np.array(ent_end))),
                "state_interp_entropy_barrier_mean": float(np.mean(np.array(ent_st) - np.array(ent_end))),
                "latent_interp_confidence_drop_mean": float(np.mean(np.array(conf_end) - np.array(conf_lat))),
                "latent_vs_state_prob_l2_divergence": float(np.mean(dl2)),
            }
            if tag == "same_class":
                row["latent_interp_same_class_ce_barrier_mean"] = float(np.mean(np.array(ce_lat) - np.array(ce_end)))
            res[tag] = row
        return res

    def _run_interp_e2e(mod: nn.Module) -> dict[str, Any]:
        """Direct end-to-end neural midpoint audit (latent-vs-feature AND latent-vs-raw-state)."""
        mod.eval()
        res = {}
        with torch.no_grad():
            h_all, z_all = mod.encode(torch.tensor(U_all, dtype=torch.float32, device=device))
            v_all, _ = mod.decode(h_all, z_all)
            p_all = torch.sigmoid(v_all).cpu().numpy()
            for tag, pairs in (("same_class", same_pairs), ("cross_class", cross_pairs)):
                dl2_state, dl2_feat, ent_b = [], [], []
                for ia, ib, v in pairs:
                    pa, pb = float(p_all[ia, v]), float(p_all[ib, v])
                    h_lat = 0.5 * (h_all[ia:ia + 1] + h_all[ib:ib + 1])
                    z_lat = 0.5 * (z_all[ia:ia + 1] + z_all[ib:ib + 1])
                    p_lat = float(torch.sigmoid(mod.decode(h_lat, z_lat)[0])[0, v].item())
                    # Raw state midpoint
                    u_st, _ = cal_nb.transform((0.5 * (S_nb[ia] + S_nb[ib]))[None, :, :])
                    p_st = float(torch.sigmoid(mod(torch.tensor(u_st, dtype=torch.float32, device=device))["visit_logits"])[0, v].item())
                    # Canonical feature midpoint
                    u_fm = 0.5 * (U_all[ia] + U_all[ib])[None, :, :]
                    p_fm = float(torch.sigmoid(mod(torch.tensor(u_fm, dtype=torch.float32, device=device))["visit_logits"])[0, v].item())
                    dl2_state.append(abs(p_lat - p_st))
                    dl2_feat.append(abs(p_lat - p_fm))
                    ent_b.append(binary_entropy(p_lat) - 0.5 * (binary_entropy(pa) + binary_entropy(pb)))
                res[tag] = {
                    "n_pairs": len(pairs),
                    "e2e_latent_vs_raw_state_prob_l2_divergence": float(np.mean(dl2_state)),
                    "e2e_latent_vs_canon_feat_prob_l2_divergence": float(np.mean(dl2_feat)),
                    "e2e_latent_interp_entropy_barrier_mean": float(np.mean(ent_b)),
                }
        return res

    out["interp_audit"] = {
        "CanonSpiral_SSE_Tiny_lam02": _run_interp_for_embedder(
            "tiny02", lambda sm, dm: predict_sequence_model(mod_tiny_int, cal_nb.transform(sm[None])[0], device)["z"][0],
            predict_sequence_model(mod_tiny_int, U_all, device)["z"],
        ),
        "CanonSpiral_SSE_Tiny_lam00": _run_interp_for_embedder(
            "tiny00", lambda sm, dm: predict_sequence_model(mod_tiny_no, cal_nb.transform(sm[None])[0], device)["z"][0],
            predict_sequence_model(mod_tiny_no, U_all, device)["z"],
        ),
        "CanonSpiral_Looped_lam02": _run_interp_for_embedder(
            "loop02", lambda sm, dm: predict_sequence_model(mod_loop_int, cal_nb.transform(sm[None])[0], device)["z"][0],
            predict_sequence_model(mod_loop_int, U_all, device)["z"],
        ),
        "CanonSpiral_Looped_lam00": _run_interp_for_embedder(
            "loop00", lambda sm, dm: predict_sequence_model(mod_loop_no, cal_nb.transform(sm[None])[0], device)["z"][0],
            predict_sequence_model(mod_loop_no, U_all, device)["z"],
        ),
        "CTRL_cheap_spectral": _run_interp_for_embedder(
            "sp", lambda sm, dm: cheap_spectral_feats_array(sm[None])[0], cheap_spectral_feats_array(S_nb),
        ),
        "CTRL_raw_SSE_strandB3": _run_interp_for_embedder(
            "sse", lambda sm, dm: predict_raw_sse(sse_nb, sm[None], dm[None], device)["z"][0],
            predict_raw_sse(sse_nb, S_nb, D_nb, device)["z"],
        ),
        "e2e_neural_midpoints": {
            "CanonSpiral_SSE_Tiny_lam02": _run_interp_e2e(mod_tiny_int),
            "CanonSpiral_SSE_Tiny_lam00": _run_interp_e2e(mod_tiny_no),
            "CanonSpiral_Looped_lam02": _run_interp_e2e(mod_loop_int),
            "CanonSpiral_Looped_lam00": _run_interp_e2e(mod_loop_no),
        },
    }
    print(
        f"[Suite 1 Done] Sample ZS nb43->inky: CanonSpiral_Looped={out['cross_family_zero_shot']['nb43_sample_to_inky_sample']['CanonSpiral_Looped_ZS']['auroc']['mean']:.4f}, "
        f"UDA={out['cross_family_zero_shot']['nb43_sample_to_inky_sample']['CanonSpiral_UDA']['auroc']['mean']:.4f}, "
        f"raw_SSE={out['cross_family_zero_shot']['nb43_sample_to_inky_sample']['CTRL_raw_SSE_strandB3_ZS']['auroc']['mean']:.4f}",
        flush=True,
    )
    return out


# =============================================================================
# 8. Suite 2: Full Unsealed Hive Shards (64B, audit-reserve excluded) & Raw H_6
# =============================================================================

def filter_non_audit_hive(sh: dict[str, Any]) -> dict[str, Any]:
    keep = ~sh["is_audit_reserve"].any(axis=1)
    out = {}
    for k, v in sh.items():
        if isinstance(v, np.ndarray) and len(v) == len(keep):
            out[k] = v[keep]
        elif isinstance(v, list) and len(v) == len(keep):
            out[k] = [x for x, m in zip(v, keep) if m]
        else:
            out[k] = v
    uniq_u, inv = np.unique(np.array(out["unit_str"]), return_inverse=True)
    out["unit_idx"] = inv.astype(np.int64)
    out["n_units"] = int(len(uniq_u))
    out["n_traj"] = int(len(out["S"]))
    out["excluded_audit_traj"] = int(np.sum(~keep))
    return out


def split_hive_fit_cal(sh: dict[str, Any], cal_units: int) -> tuple[dict[str, Any], dict[str, Any]]:
    uniq_u = np.unique(sh["unit_idx"])
    fit_u = uniq_u[:-cal_units]
    cal_u = uniq_u[-cal_units:]

    def _sub(u_sel: np.ndarray) -> dict[str, Any]:
        m = np.isin(sh["unit_idx"], u_sel)
        d = {}
        for k, v in sh.items():
            if isinstance(v, np.ndarray) and len(v) == len(m):
                d[k] = v[m]
            elif isinstance(v, list) and len(v) == len(m):
                d[k] = [x for x, f in zip(v, m) if f]
            else:
                d[k] = v
        _, inv = np.unique(np.array(d["unit_str"]), return_inverse=True)
        d["unit_idx"] = inv.astype(np.int64)
        d["n_units"] = int(len(u_sel))
        d["n_traj"] = int(np.sum(m))
        return d

    return _sub(fit_u), _sub(cal_u)


def run_suite2_full_hive_and_raw(
    hive_nb_tr_raw: dict[str, Any],
    hive_nb_dv_raw: dict[str, Any],
    hive_ik_tr_raw: dict[str, Any],
    hive_ik_dv_raw: dict[str, Any],
    raw_nb: dict[str, Any],
    raw_ik: dict[str, Any],
    device: torch.device,
    epochs: int,
    seeds: list[int],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run Suite 2A (Full 64B Hive, audit-reserve excluded) & Suite 2B (Raw H_6 3072d <-> 2304d).

    Returns (suite2_summary_dict, artifacts_cache_for_suites_4_5_6).
    """
    print("[Suite 2] Running Full Hive Shards (64B, audit-reserve excluded) + Raw H_6 (3072d <-> 2304d)...", flush=True)
    cache: dict[str, Any] = {"hive_64b": {}, "raw_h6": {}}
    out: dict[str, Any] = {"hive_64b": {}, "raw_h6": {}}

    # ---- 2A: Full 64B Hive Shards (audit-reserve shams strictly excluded!) ----
    nb_tr_all = filter_non_audit_hive(hive_nb_tr_raw)
    nb_dv = filter_non_audit_hive(hive_nb_dv_raw)
    ik_tr_all = filter_non_audit_hive(hive_ik_tr_raw)
    ik_dv = filter_non_audit_hive(hive_ik_dv_raw)

    # Verify strict unit disjointness between train and dev!
    assert len(set(nb_tr_all["unit_str"]) & set(nb_dv["unit_str"])) == 0
    assert len(set(ik_tr_all["unit_str"]) & set(ik_dv["unit_str"])) == 0

    nb_fit, nb_cal = split_hive_fit_cal(nb_tr_all, cal_units=80)
    ik_fit, ik_cal = split_hive_fit_cal(ik_tr_all, cal_units=12)

    out["hive_64b"]["split_counts"] = {
        "nb43_train_fit_units": nb_fit["n_units"],
        "nb43_train_cal_units": nb_cal["n_units"],
        "nb43_dev_units": nb_dv["n_units"],
        "nb43_excluded_audit_traj": nb_tr_all["excluded_audit_traj"] + nb_dv["excluded_audit_traj"],
        "inky_train_fit_units": ik_fit["n_units"],
        "inky_train_cal_units": ik_cal["n_units"],
        "inky_dev_units": ik_dv["n_units"],
        "inky_excluded_audit_traj": ik_tr_all["excluded_audit_traj"] + ik_dv["excluded_audit_traj"],
    }

    # Unsupervised geometric calibrators strictly on train_fit / train_cal
    cal_nb = UnsupervisedGeomCalibrator().fit(nb_fit["S"], nb_cal["S"])
    cal_ik = UnsupervisedGeomCalibrator().fit(ik_fit["S"], ik_cal["S"])

    U_nb_fit, ood_nb_fit = cal_nb.transform(nb_fit["S"])
    U_nb_cal, ood_nb_cal = cal_nb.transform(nb_cal["S"])
    U_nb_dv, ood_nb_dv = cal_nb.transform(nb_dv["S"])
    U_ik_fit, ood_ik_fit = cal_ik.transform(ik_fit["S"])
    U_ik_cal, ood_ik_cal = cal_ik.transform(ik_cal["S"])
    U_ik_dv, ood_ik_dv = cal_ik.transform(ik_dv["S"])

    # Strict Zero-Shot cross-calibrated target features (source calibrator ONLY!)
    U_ik_dv_from_nb, ood_ik_dv_from_nb = cal_nb.transform(ik_dv["S"])
    U_nb_dv_from_ik, ood_nb_dv_from_ik = cal_ik.transform(nb_dv["S"])

    # Clock tensors
    C_nb_fit = extract_u_clock(nb_fit["S"], pass_idx=nb_fit["pass_idx"])
    C_nb_dv = extract_u_clock(nb_dv["S"], pass_idx=nb_dv["pass_idx"])
    C_ik_fit = extract_u_clock(ik_fit["S"], pass_idx=ik_fit["pass_idx"])
    C_ik_dv = extract_u_clock(ik_dv["S"], pass_idx=ik_dv["pass_idx"])

    UC_nb_fit = np.concatenate([U_nb_fit, C_nb_fit], axis=-1)
    UC_nb_dv = np.concatenate([U_nb_dv, C_nb_dv], axis=-1)
    UC_ik_fit = np.concatenate([U_ik_fit, C_ik_fit], axis=-1)
    UC_ik_dv = np.concatenate([U_ik_dv, C_ik_dv], axis=-1)
    UC_ik_dv_from_nb = np.concatenate([U_ik_dv_from_nb, C_ik_dv], axis=-1)
    UC_nb_dv_from_ik = np.concatenate([U_nb_dv_from_ik, C_nb_dv], axis=-1)

    # Record exact parameter counts once
    m_tiny_tmp = CanonSpiralSSETiny(36)
    m_loop_tmp = CanonSpiralTransformer(36, "looped_p2r4x2c2")
    m_pm_tmp = CanonSpiralTransformer(36, "non_looped_param_matched")
    m_fm_tmp = CanonSpiralTransformer(36, "non_looped_flop_matched")
    m_pc_tmp = PassClockCalibratorWrapper(m_loop_tmp, n_visits=6)
    pc_trn, pc_tot, pc_frac = m_pc_tmp.trainable_fraction()
    param_diff_pct = abs(count_params(m_loop_tmp) - count_params(m_pm_tmp)) / max(count_params(m_loop_tmp), 1) * 100.0
    out["architecture_params"] = {
        "CanonSpiral_SSE_Tiny": count_params(m_tiny_tmp),
        "CanonSpiral_Looped_P2R4x2C2": count_params(m_loop_tmp),
        "CTRL_non_looped_param_matched": count_params(m_pm_tmp),
        "param_matched_diff_pct": float(param_diff_pct),
        "CTRL_non_looped_flop_matched": count_params(m_fm_tmp),
        "CanonSpiral_PassCal_trainable": pc_trn,
        "CanonSpiral_PassCal_total": pc_tot,
        "CanonSpiral_PassCal_trainable_frac": pc_frac,
        "CTRL_raw_SSE_strandB3": count_params(RawSSEStrandB3()),
    }
    assert param_diff_pct <= 2.0, f"Param-matched control diff {param_diff_pct}% > 2%"

    def _run_hive_direction(
        src_name: str, dst_name: str,
        src_fit: dict, src_cal: dict, src_dv: dict, dst_fit: dict, dst_dv: dict,
        U_s_fit: np.ndarray, U_s_cal: np.ndarray, U_s_dv: np.ndarray,
        U_d_fit: np.ndarray, U_d_dv_uda: np.ndarray, U_d_dv_zs: np.ndarray,
        UC_s_fit: np.ndarray, UC_s_dv: np.ndarray, UC_d_dv_zs: np.ndarray,
        C_s_fit: np.ndarray, C_s_dv: np.ndarray, C_d_dv: np.ndarray,
        ood_s_cal: np.ndarray, ood_s_dv: np.ndarray, ood_d_dv_zs: np.ndarray, ood_d_dv_uda: np.ndarray,
    ) -> dict[str, Any]:
        in_res: dict[str, Any] = {}
        tr_res: dict[str, Any] = {}
        unit_briers_in: dict[str, list[np.ndarray]] = {}
        unit_briers_tr: dict[str, list[np.ndarray]] = {}
        unit_acc_in: dict[str, list[np.ndarray]] = {}
        unit_acc_tr: dict[str, list[np.ndarray]] = {}
        ms_in: dict[str, list[float]] = {}
        ms_tr: dict[str, list[float]] = {}
        abst_cache: dict[str, Any] = {}

        model_cfgs = [
            ("CanonSpiral_SSE_Tiny", lambda: CanonSpiralSSETiny(36), U_s_fit, U_s_cal, U_s_dv, U_d_dv_zs, 0.2, False),
            ("CanonSpiral_Looped_P2R4x2C2", lambda: CanonSpiralTransformer(36, "looped_p2r4x2c2"), U_s_fit, U_s_cal, U_s_dv, U_d_dv_zs, 0.2, False),
            ("CanonSpiral_Looped_noInterp", lambda: CanonSpiralTransformer(36, "looped_p2r4x2c2"), U_s_fit, U_s_cal, U_s_dv, U_d_dv_zs, 0.0, False),
            ("CanonSpiral_Looped_ClockCond", lambda: CanonSpiralTransformer(44, "looped_p2r4x2c2"), UC_s_fit, None, UC_s_dv, UC_d_dv_zs, 0.2, False),
            ("CTRL_non_looped_param_matched", lambda: CanonSpiralTransformer(36, "non_looped_param_matched"), U_s_fit, U_s_cal, U_s_dv, U_d_dv_zs, 0.2, False),
            ("CTRL_non_looped_flop_matched", lambda: CanonSpiralTransformer(36, "non_looped_flop_matched"), U_s_fit, U_s_cal, U_s_dv, U_d_dv_zs, 0.2, False),
            ("CTRL_shuffled_visit", lambda: CanonSpiralTransformer(36, "looped_p2r4x2c2"), U_s_fit, U_s_cal, U_s_dv, U_d_dv_zs, 0.2, True),
        ]

        trained_looped_models: list[CanonSpiralTransformer] = []
        for mname, ctor, xtr, xcal, xid, xtr_eval, l_int, shuf in model_cfgs:
            aucs_i, brs_i, accs_i = [], [], []
            aucs_t, brs_t, accs_t = [], [], []
            unit_briers_in[mname], unit_briers_tr[mname] = [], []
            unit_acc_in[mname], unit_acc_tr[mname] = [], []
            ms_in[mname], ms_tr[mname] = [], []
            for si, sd in enumerate(seeds):
                mod = train_sequence_model(
                    ctor(), xtr, src_fit["y_bin"], src_fit["y_bin"][:, -1], device=device,
                    epochs=epochs, lr=2e-3, lambda_interp=l_int, seed=sd, shuffle_visits=shuf,
                )
                if mname == "CanonSpiral_Looped_P2R4x2C2":
                    trained_looped_models.append(mod)
                pi = predict_sequence_model(mod, xid, device=device, shuffle_visits_seed=(sd if shuf else None))
                pt = predict_sequence_model(mod, xtr_eval, device=device, shuffle_visits_seed=(sd if shuf else None))
                aucs_i.append(safe_auroc(src_dv["y_bin"], pi["v_probs"]))
                brs_i.append(safe_brier(src_dv["y_bin"], pi["v_probs"]))
                accs_i.append(safe_acc(src_dv["y_bin"], pi["v_probs"]))
                unit_briers_in[mname].append(per_unit_brier(src_dv["y_bin"], pi["v_probs"], src_dv["unit_idx"])[1])
                unit_acc_in[mname].append(per_unit_acc(src_dv["y_bin"], pi["v_probs"], src_dv["unit_idx"])[1])
                ms_in[mname].append(pi["ms_per_traj"])

                aucs_t.append(safe_auroc(dst_dv["y_bin"], pt["v_probs"]))
                brs_t.append(safe_brier(dst_dv["y_bin"], pt["v_probs"]))
                accs_t.append(safe_acc(dst_dv["y_bin"], pt["v_probs"]))
                unit_briers_tr[mname].append(per_unit_brier(dst_dv["y_bin"], pt["v_probs"], dst_dv["unit_idx"])[1])
                unit_acc_tr[mname].append(per_unit_acc(dst_dv["y_bin"], pt["v_probs"], dst_dv["unit_idx"])[1])
                ms_tr[mname].append(pt["ms_per_traj"])

                if si == 0 and mname == "CanonSpiral_Looped_P2R4x2C2" and xcal is not None:
                    pcal = predict_sequence_model(mod, xcal, device=device)
                    abst_cache["looped_id"] = {
                        "cal_logits": pcal["v_logits"], "cal_y": src_cal["y_bin"], "cal_ood": ood_s_cal,
                        "id_logits": pi["v_logits"], "id_y": src_dv["y_bin"], "id_ood": ood_s_dv,
                        "zs_logits": pt["v_logits"], "zs_y": dst_dv["y_bin"], "zs_ood": ood_d_dv_zs,
                    }

            in_res[mname] = {"auroc": mean_std(aucs_i), "brier": mean_std(brs_i), "one_minus_brier": mean_std([1 - x for x in brs_i]), "acc05": mean_std(accs_i), "ms_per_traj": float(np.mean(ms_in[mname]))}
            tr_res[mname] = {"auroc": mean_std(aucs_t), "brier": mean_std(brs_t), "one_minus_brier": mean_std([1 - x for x in brs_t]), "acc05": mean_std(accs_t), "ms_per_traj": float(np.mean(ms_tr[mname]))}

        # CanonSpiral_UDA (CORAL + RBF-MMD on unlabeled target train_fit, 0 target labels!)
        aucs_u, brs_u, accs_u = [], [], []
        unit_briers_tr["CanonSpiral_UDA"], unit_acc_tr["CanonSpiral_UDA"], ms_tr["CanonSpiral_UDA"] = [], [], []
        for si, sd in enumerate(seeds):
            mod_u = train_sequence_model(
                CanonSpiralTransformer(36, "looped_p2r4x2c2"), U_s_fit, src_fit["y_bin"], src_fit["y_bin"][:, -1],
                device=device, epochs=epochs, lr=2e-3, lambda_interp=0.2, X_uda_tgt=U_d_fit,
                lambda_coral=0.5, lambda_mmd=0.5, seed=sd,
            )
            pu = predict_sequence_model(mod_u, U_d_dv_uda, device=device)
            aucs_u.append(safe_auroc(dst_dv["y_bin"], pu["v_probs"]))
            brs_u.append(safe_brier(dst_dv["y_bin"], pu["v_probs"]))
            accs_u.append(safe_acc(dst_dv["y_bin"], pu["v_probs"]))
            unit_briers_tr["CanonSpiral_UDA"].append(per_unit_brier(dst_dv["y_bin"], pu["v_probs"], dst_dv["unit_idx"])[1])
            unit_acc_tr["CanonSpiral_UDA"].append(per_unit_acc(dst_dv["y_bin"], pu["v_probs"], dst_dv["unit_idx"])[1])
            ms_tr["CanonSpiral_UDA"].append(pu["ms_per_traj"])
            if si == 0:
                pcal_u = predict_sequence_model(mod_u, U_s_cal, device=device)
                abst_cache["uda"] = {
                    "cal_logits": pcal_u["v_logits"], "cal_y": src_cal["y_bin"], "cal_ood": ood_s_cal,
                    "eval_logits": pu["v_logits"], "eval_y": dst_dv["y_bin"], "eval_ood": ood_d_dv_uda,
                }
        tr_res["CanonSpiral_UDA"] = {"auroc": mean_std(aucs_u), "brier": mean_std(brs_u), "one_minus_brier": mean_std([1 - x for x in brs_u]), "acc05": mean_std(accs_u), "ms_per_traj": float(np.mean(ms_tr["CanonSpiral_UDA"]))}

        # CanonSpiral_PassCal (98% frozen core + ~2% per-visit affine fine-tuned on target train_fit)
        aucs_pc, brs_pc, accs_pc = [], [], []
        unit_briers_tr["CanonSpiral_PassCal"], unit_acc_tr["CanonSpiral_PassCal"], ms_tr["CanonSpiral_PassCal"] = [], [], []
        for si, sd in enumerate(seeds):
            pc_mod = PassClockCalibratorWrapper(trained_looped_models[si], n_visits=6)
            pc_mod = train_sequence_model(
                pc_mod, U_d_fit, dst_fit["y_bin"], dst_fit["y_bin"][:, -1], device=device,
                epochs=min(epochs, 120), lr=3e-3, lambda_interp=0.1, seed=sd + 55,
            )
            ppc = predict_sequence_model(pc_mod, U_d_dv_uda, device=device)
            aucs_pc.append(safe_auroc(dst_dv["y_bin"], ppc["v_probs"]))
            brs_pc.append(safe_brier(dst_dv["y_bin"], ppc["v_probs"]))
            accs_pc.append(safe_acc(dst_dv["y_bin"], ppc["v_probs"]))
            unit_briers_tr["CanonSpiral_PassCal"].append(per_unit_brier(dst_dv["y_bin"], ppc["v_probs"], dst_dv["unit_idx"])[1])
            unit_acc_tr["CanonSpiral_PassCal"].append(per_unit_acc(dst_dv["y_bin"], ppc["v_probs"], dst_dv["unit_idx"])[1])
            ms_tr["CanonSpiral_PassCal"].append(ppc["ms_per_traj"])
        tr_res["CanonSpiral_PassCal"] = {"auroc": mean_std(aucs_pc), "brier": mean_std(brs_pc), "one_minus_brier": mean_std([1 - x for x in brs_pc]), "acc05": mean_std(accs_pc), "ms_per_traj": float(np.mean(ms_tr["CanonSpiral_PassCal"]))}

        # CTRL_raw_SSE_strandB3 (3 seeds)
        aucs_si, brs_si, accs_si, aucs_st, brs_st, accs_st = [], [], [], [], [], []
        unit_briers_in["CTRL_raw_SSE_strandB3"], unit_briers_tr["CTRL_raw_SSE_strandB3"] = [], []
        unit_acc_in["CTRL_raw_SSE_strandB3"], unit_acc_tr["CTRL_raw_SSE_strandB3"] = [], []
        ms_in["CTRL_raw_SSE_strandB3"], ms_tr["CTRL_raw_SSE_strandB3"] = [], []
        for sd in seeds:
            sse_b = train_raw_sse(src_fit["S"], src_fit["D"], src_fit["y_bin"], device=device, epochs=min(epochs + 50, 300), seed=sd)
            pi = predict_raw_sse(sse_b, src_dv["S"], src_dv["D"], device=device)
            pt = predict_raw_sse(sse_b, dst_dv["S"], dst_dv["D"], device=device)
            aucs_si.append(safe_auroc(src_dv["y_bin"], pi["v_probs"]))
            brs_si.append(safe_brier(src_dv["y_bin"], pi["v_probs"]))
            accs_si.append(safe_acc(src_dv["y_bin"], pi["v_probs"]))
            unit_briers_in["CTRL_raw_SSE_strandB3"].append(per_unit_brier(src_dv["y_bin"], pi["v_probs"], src_dv["unit_idx"])[1])
            unit_acc_in["CTRL_raw_SSE_strandB3"].append(per_unit_acc(src_dv["y_bin"], pi["v_probs"], src_dv["unit_idx"])[1])
            ms_in["CTRL_raw_SSE_strandB3"].append(pi["ms_per_traj"])

            aucs_st.append(safe_auroc(dst_dv["y_bin"], pt["v_probs"]))
            brs_st.append(safe_brier(dst_dv["y_bin"], pt["v_probs"]))
            accs_st.append(safe_acc(dst_dv["y_bin"], pt["v_probs"]))
            unit_briers_tr["CTRL_raw_SSE_strandB3"].append(per_unit_brier(dst_dv["y_bin"], pt["v_probs"], dst_dv["unit_idx"])[1])
            unit_acc_tr["CTRL_raw_SSE_strandB3"].append(per_unit_acc(dst_dv["y_bin"], pt["v_probs"], dst_dv["unit_idx"])[1])
            ms_tr["CTRL_raw_SSE_strandB3"].append(pt["ms_per_traj"])
        in_res["CTRL_raw_SSE_strandB3"] = {"auroc": mean_std(aucs_si), "brier": mean_std(brs_si), "one_minus_brier": mean_std([1 - x for x in brs_si]), "acc05": mean_std(accs_si), "ms_per_traj": float(np.mean(ms_in["CTRL_raw_SSE_strandB3"]))}
        tr_res["CTRL_raw_SSE_strandB3"] = {"auroc": mean_std(aucs_st), "brier": mean_std(brs_st), "one_minus_brier": mean_std([1 - x for x in brs_st]), "acc05": mean_std(accs_st), "ms_per_traj": float(np.mean(ms_tr["CTRL_raw_SSE_strandB3"]))}

        # CTRL_clock_only (Ridge + MLP)
        clk_i = fit_eval_clock_ridge_and_mlp(C_s_fit, src_fit["y_bin"], src_fit["y_bin"][:, -1], C_s_dv, device=device, epochs=min(epochs, 150), seed=seeds[0])
        clk_t = fit_eval_clock_ridge_and_mlp(C_s_fit, src_fit["y_bin"], src_fit["y_bin"][:, -1], C_d_dv, device=device, epochs=min(epochs, 150), seed=seeds[0])
        for tag, k_p, k_m in [("CTRL_clock_only_ridge", "ridge_v_probs", "ridge_ms"), ("CTRL_clock_only_mlp", "mlp_v_probs", "mlp_ms")]:
            pi_c, pt_c = clk_i[k_p], clk_t[k_p]
            in_res[tag] = {"auroc": mean_std([safe_auroc(src_dv["y_bin"], pi_c)]), "brier": mean_std([safe_brier(src_dv["y_bin"], pi_c)]), "one_minus_brier": mean_std([1 - safe_brier(src_dv["y_bin"], pi_c)]), "acc05": mean_std([safe_acc(src_dv["y_bin"], pi_c)]), "ms_per_traj": clk_i[k_m]}
            tr_res[tag] = {"auroc": mean_std([safe_auroc(dst_dv["y_bin"], pt_c)]), "brier": mean_std([safe_brier(dst_dv["y_bin"], pt_c)]), "one_minus_brier": mean_std([1 - safe_brier(dst_dv["y_bin"], pt_c)]), "acc05": mean_std([safe_acc(dst_dv["y_bin"], pt_c)]), "ms_per_traj": clk_t[k_m]}
            unit_briers_in[tag] = [per_unit_brier(src_dv["y_bin"], pi_c, src_dv["unit_idx"])[1]]
            unit_acc_in[tag] = [per_unit_acc(src_dv["y_bin"], pi_c, src_dv["unit_idx"])[1]]
            ms_in[tag] = [clk_i[k_m]]
            unit_briers_tr[tag] = [per_unit_brier(dst_dv["y_bin"], pt_c, dst_dv["unit_idx"])[1]]
            unit_acc_tr[tag] = [per_unit_acc(dst_dv["y_bin"], pt_c, dst_dv["unit_idx"])[1]]
            ms_tr[tag] = [clk_t[k_m]]

        # CTRL_cheap_spectral & CTRL_cheap_pca_ridge
        _, _, mu_d, sd_d = fit_strandb3_std(src_fit["S"], src_fit["D"])
        Dsf = (src_fit["D"] - mu_d[None, :, :]) / sd_d[None, :, :]
        Dsd = (src_dv["D"] - mu_d[None, :, :]) / sd_d[None, :, :]
        Dtd = (dst_dv["D"] - mu_d[None, :, :]) / sd_d[None, :, :]
        Zsp_sf = cheap_spectral_feats_array(src_fit["S"])
        Zsp_sd = cheap_spectral_feats_array(src_dv["S"])
        Zsp_td = cheap_spectral_feats_array(dst_dv["S"])
        p_sp_i, ms_sp_i = fit_eval_linear_visit_model(Zsp_sf, src_fit["y_bin"], Zsp_sd, Dsf, Dsd)
        p_sp_t, ms_sp_t = fit_eval_linear_visit_model(Zsp_sf, src_fit["y_bin"], Zsp_td, Dsf, Dtd)
        in_res["CTRL_cheap_spectral"] = {"auroc": mean_std([safe_auroc(src_dv["y_bin"], p_sp_i)]), "brier": mean_std([safe_brier(src_dv["y_bin"], p_sp_i)]), "one_minus_brier": mean_std([1 - safe_brier(src_dv["y_bin"], p_sp_i)]), "acc05": mean_std([safe_acc(src_dv["y_bin"], p_sp_i)]), "ms_per_traj": ms_sp_i}
        tr_res["CTRL_cheap_spectral"] = {"auroc": mean_std([safe_auroc(dst_dv["y_bin"], p_sp_t)]), "brier": mean_std([safe_brier(dst_dv["y_bin"], p_sp_t)]), "one_minus_brier": mean_std([1 - safe_brier(dst_dv["y_bin"], p_sp_t)]), "acc05": mean_std([safe_acc(dst_dv["y_bin"], p_sp_t)]), "ms_per_traj": ms_sp_t}
        unit_briers_in["CTRL_cheap_spectral"] = [per_unit_brier(src_dv["y_bin"], p_sp_i, src_dv["unit_idx"])[1]]
        unit_acc_in["CTRL_cheap_spectral"] = [per_unit_acc(src_dv["y_bin"], p_sp_i, src_dv["unit_idx"])[1]]
        ms_in["CTRL_cheap_spectral"] = [ms_sp_i]
        unit_briers_tr["CTRL_cheap_spectral"] = [per_unit_brier(dst_dv["y_bin"], p_sp_t, dst_dv["unit_idx"])[1]]
        unit_acc_tr["CTRL_cheap_spectral"] = [per_unit_acc(dst_dv["y_bin"], p_sp_t, dst_dv["unit_idx"])[1]]
        ms_tr["CTRL_cheap_spectral"] = [ms_sp_t]

        pca_s = fit_pooled_pca(src_fit["S"], k=16)
        Zpp_sf = transform_pooled_pca(src_fit["S"], pca_s)
        Zpp_sd = transform_pooled_pca(src_dv["S"], pca_s)
        Zpp_td = transform_pooled_pca(dst_dv["S"], pca_s)
        p_pp_i, ms_pp_i = fit_eval_linear_visit_model(Zpp_sf, src_fit["y_bin"], Zpp_sd, Dsf, Dsd)
        p_pp_t, ms_pp_t = fit_eval_linear_visit_model(Zpp_sf, src_fit["y_bin"], Zpp_td, Dsf, Dtd)
        in_res["CTRL_cheap_pca_ridge"] = {"auroc": mean_std([safe_auroc(src_dv["y_bin"], p_pp_i)]), "brier": mean_std([safe_brier(src_dv["y_bin"], p_pp_i)]), "one_minus_brier": mean_std([1 - safe_brier(src_dv["y_bin"], p_pp_i)]), "acc05": mean_std([safe_acc(src_dv["y_bin"], p_pp_i)]), "ms_per_traj": ms_pp_i}
        tr_res["CTRL_cheap_pca_ridge"] = {"auroc": mean_std([safe_auroc(dst_dv["y_bin"], p_pp_t)]), "brier": mean_std([safe_brier(dst_dv["y_bin"], p_pp_t)]), "one_minus_brier": mean_std([1 - safe_brier(dst_dv["y_bin"], p_pp_t)]), "acc05": mean_std([safe_acc(dst_dv["y_bin"], p_pp_t)]), "ms_per_traj": ms_pp_t}
        unit_briers_in["CTRL_cheap_pca_ridge"] = [per_unit_brier(src_dv["y_bin"], p_pp_i, src_dv["unit_idx"])[1]]
        unit_acc_in["CTRL_cheap_pca_ridge"] = [per_unit_acc(src_dv["y_bin"], p_pp_i, src_dv["unit_idx"])[1]]
        ms_in["CTRL_cheap_pca_ridge"] = [ms_pp_i]
        unit_briers_tr["CTRL_cheap_pca_ridge"] = [per_unit_brier(dst_dv["y_bin"], p_pp_t, dst_dv["unit_idx"])[1]]
        unit_acc_tr["CTRL_cheap_pca_ridge"] = [per_unit_acc(dst_dv["y_bin"], p_pp_t, dst_dv["unit_idx"])[1]]
        ms_tr["CTRL_cheap_pca_ridge"] = [ms_pp_t]

        return {
            "in_domain": in_res,
            "transfer": tr_res,
            "unit_briers_in": unit_briers_in,
            "unit_briers_tr": unit_briers_tr,
            "unit_acc_in": unit_acc_in,
            "unit_acc_tr": unit_acc_tr,
            "ms_in": ms_in,
            "ms_tr": ms_tr,
            "abst_cache": abst_cache,
            "src_dev_unit_ids": [f"{src_name}_u{int(u)}" for u in np.unique(src_dv["unit_idx"])],
            "dst_dev_unit_ids": [f"{dst_name}_u{int(u)}" for u in np.unique(dst_dv["unit_idx"])],
        }

    h_nb_ik = _run_hive_direction(
        "nb43", "inky", nb_fit, nb_cal, nb_dv, ik_fit, ik_dv,
        U_nb_fit, U_nb_cal, U_nb_dv, U_ik_fit, U_ik_dv, U_ik_dv_from_nb,
        UC_nb_fit, UC_nb_dv, UC_ik_dv_from_nb,
        C_nb_fit, C_nb_dv, C_ik_dv,
        ood_nb_cal, ood_nb_dv, ood_ik_dv_from_nb, ood_ik_dv,
    )
    h_ik_nb = _run_hive_direction(
        "inky", "nb43", ik_fit, ik_cal, ik_dv, nb_fit, nb_dv,
        U_ik_fit, U_ik_cal, U_ik_dv, U_nb_fit, U_nb_dv, U_nb_dv_from_ik,
        UC_ik_fit, UC_ik_dv, UC_nb_dv_from_ik,
        C_ik_fit, C_ik_dv, C_nb_dv,
        ood_ik_cal, ood_ik_dv, ood_nb_dv_from_ik, ood_nb_dv,
    )

    out["hive_64b"]["nb43_in_domain"] = h_nb_ik["in_domain"]
    out["hive_64b"]["nb43_to_inky"] = h_nb_ik["transfer"]
    out["hive_64b"]["inky_in_domain"] = h_ik_nb["in_domain"]
    out["hive_64b"]["inky_to_nb43"] = h_ik_nb["transfer"]
    print(f"  [Suite 2A] Full 64B Hive done (peak_vram={torch.cuda.max_memory_allocated()/1048576 if device.type=='cuda' else 0.0:.1f} MiB).", flush=True)
    cache["hive_64b"]["nb_ik"] = h_nb_ik
    cache["hive_64b"]["ik_nb"] = h_ik_nb

    # ---- 2B: Raw Full-Width H_6 Activations (3072d <-> 2304d) ----
    cal_r_nb = UnsupervisedGeomCalibrator().fit(raw_nb["train_fit"]["H"], raw_nb["train_cal"]["H"])
    cal_r_ik = UnsupervisedGeomCalibrator().fit(raw_ik["train_fit"]["H"], raw_ik["train_cal"]["H"])

    Ur_nb_fit, oodr_nb_fit = cal_r_nb.transform(raw_nb["train_fit"]["H"])
    Ur_nb_cal, oodr_nb_cal = cal_r_nb.transform(raw_nb["train_cal"]["H"])
    Ur_nb_dv, oodr_nb_dv = cal_r_nb.transform(raw_nb["dev"]["H"])
    Ur_ik_fit, oodr_ik_fit = cal_r_ik.transform(raw_ik["train_fit"]["H"])
    Ur_ik_cal, oodr_ik_cal = cal_r_ik.transform(raw_ik["train_cal"]["H"])
    Ur_ik_dv, oodr_ik_dv = cal_r_ik.transform(raw_ik["dev"]["H"])

    Ur_ik_dv_from_nb, oodr_ik_dv_from_nb = cal_r_nb.transform(raw_ik["dev"]["H"])
    Ur_nb_dv_from_ik, oodr_nb_dv_from_ik = cal_r_ik.transform(raw_nb["dev"]["H"])

    Cr_nb_fit = extract_u_clock(raw_nb["train_fit"]["H"])
    Cr_nb_dv = extract_u_clock(raw_nb["dev"]["H"])
    Cr_ik_fit = extract_u_clock(raw_ik["train_fit"]["H"])
    Cr_ik_dv = extract_u_clock(raw_ik["dev"]["H"])

    UCr_nb_fit = np.concatenate([Ur_nb_fit, Cr_nb_fit], axis=-1)
    UCr_nb_dv = np.concatenate([Ur_nb_dv, Cr_nb_dv], axis=-1)
    UCr_ik_fit = np.concatenate([Ur_ik_fit, Cr_ik_fit], axis=-1)
    UCr_ik_dv = np.concatenate([Ur_ik_dv, Cr_ik_dv], axis=-1)
    UCr_ik_dv_from_nb = np.concatenate([Ur_ik_dv_from_nb, Cr_ik_dv], axis=-1)
    UCr_nb_dv_from_ik = np.concatenate([Ur_nb_dv_from_ik, Cr_nb_dv], axis=-1)

    def _run_raw_direction(
        src_name: str, dst_name: str, src_b: dict, dst_b: dict,
        U_sf: np.ndarray, U_sc: np.ndarray, U_sd: np.ndarray,
        U_df: np.ndarray, U_dd_uda: np.ndarray, U_dd_zs: np.ndarray,
        UC_sf: np.ndarray, UC_sd: np.ndarray, UC_dd_zs: np.ndarray,
        C_sf: np.ndarray, C_sd: np.ndarray, C_dd: np.ndarray,
        ood_sc: np.ndarray, ood_sd: np.ndarray, ood_dd_zs: np.ndarray, ood_dd_uda: np.ndarray,
    ) -> dict[str, Any]:
        y_sf_v = (src_b["train_fit"]["signed_margins"] > 0.0).astype(np.int64)
        y_sf_t = src_b["train_fit"]["y_ok"]
        y_sc_t = src_b["train_cal"]["y_ok"]
        y_sd_t = src_b["dev"]["y_ok"]
        y_df_v = (dst_b["train_fit"]["signed_margins"] > 0.0).astype(np.int64)
        y_df_t = dst_b["train_fit"]["y_ok"]
        y_dd_t = dst_b["dev"]["y_ok"]

        in_res, tr_res = {}, {}
        ub_in, ub_tr, ua_in, ua_tr, m_in, m_tr = {}, {}, {}, {}, {}, {}
        abst_c: dict[str, Any] = {}
        saved_models: dict[str, Any] = {}

        cfgs = [
            ("CanonSpiral_SSE_Tiny", lambda: CanonSpiralSSETiny(36), U_sf, U_sc, U_sd, U_dd_zs, 0.2, False),
            ("CanonSpiral_Looped_P2R4x2C2", lambda: CanonSpiralTransformer(36, "looped_p2r4x2c2"), U_sf, U_sc, U_sd, U_dd_zs, 0.2, False),
            ("CanonSpiral_Looped_noInterp", lambda: CanonSpiralTransformer(36, "looped_p2r4x2c2"), U_sf, U_sc, U_sd, U_dd_zs, 0.0, False),
            ("CanonSpiral_Looped_ClockCond", lambda: CanonSpiralTransformer(44, "looped_p2r4x2c2"), UC_sf, None, UC_sd, UC_dd_zs, 0.2, False),
            ("CTRL_non_looped_param_matched", lambda: CanonSpiralTransformer(36, "non_looped_param_matched"), U_sf, U_sc, U_sd, U_dd_zs, 0.2, False),
            ("CTRL_non_looped_flop_matched", lambda: CanonSpiralTransformer(36, "non_looped_flop_matched"), U_sf, U_sc, U_sd, U_dd_zs, 0.2, False),
            ("CTRL_shuffled_visit", lambda: CanonSpiralTransformer(36, "looped_p2r4x2c2"), U_sf, U_sc, U_sd, U_dd_zs, 0.2, True),
        ]
        looped_list = []
        for mname, ctor, xtr, xcal, xid, xte, l_int, shuf in cfgs:
            ai, bi, acci, at, bt, acct = [], [], [], [], [], []
            ub_in[mname], ub_tr[mname], ua_in[mname], ua_tr[mname], m_in[mname], m_tr[mname] = [], [], [], [], [], []
            for si, sd in enumerate(seeds):
                mod = train_sequence_model(
                    ctor(), xtr, y_sf_v, y_sf_t, device=device,
                    epochs=epochs, lr=2e-3, lambda_interp=l_int, seed=sd, shuffle_visits=shuf,
                )
                if mname == "CanonSpiral_Looped_P2R4x2C2":
                    looped_list.append(mod)
                if si == 0 and mname in ("CanonSpiral_Looped_P2R4x2C2", "CanonSpiral_Looped_ClockCond"):
                    saved_models[mname] = mod
                pi = predict_sequence_model(mod, xid, device=device, shuffle_visits_seed=(sd if shuf else None))
                pt = predict_sequence_model(mod, xte, device=device, shuffle_visits_seed=(sd if shuf else None))
                ai.append(safe_auroc(y_sd_t, pi["t_probs"]))
                bi.append(safe_brier(y_sd_t, pi["t_probs"]))
                acci.append(safe_acc(y_sd_t, pi["t_probs"]))
                ub_in[mname].append(per_unit_brier(y_sd_t, pi["t_probs"], src_b["dev"]["root_idx"])[1])
                ua_in[mname].append(per_unit_acc(y_sd_t, pi["t_probs"], src_b["dev"]["root_idx"])[1])
                m_in[mname].append(pi["ms_per_traj"])

                at.append(safe_auroc(y_dd_t, pt["t_probs"]))
                bt.append(safe_brier(y_dd_t, pt["t_probs"]))
                acct.append(safe_acc(y_dd_t, pt["t_probs"]))
                ub_tr[mname].append(per_unit_brier(y_dd_t, pt["t_probs"], dst_b["dev"]["root_idx"])[1])
                ua_tr[mname].append(per_unit_acc(y_dd_t, pt["t_probs"], dst_b["dev"]["root_idx"])[1])
                m_tr[mname].append(pt["ms_per_traj"])

                if si == 0 and mname == "CanonSpiral_Looped_P2R4x2C2" and xcal is not None:
                    pcal = predict_sequence_model(mod, xcal, device=device)
                    abst_c["looped"] = {
                        "cal_logits": pcal["t_logits"], "cal_y": y_sc_t, "cal_ood": ood_sc.max(axis=1),
                        "id_logits": pi["t_logits"], "id_y": y_sd_t, "id_ood": ood_sd.max(axis=1),
                        "zs_logits": pt["t_logits"], "zs_y": y_dd_t, "zs_ood": ood_dd_zs.max(axis=1),
                    }
            in_res[mname] = {"auroc": mean_std(ai), "brier": mean_std(bi), "one_minus_brier": mean_std([1 - x for x in bi]), "acc05": mean_std(acci), "ms_per_traj": float(np.mean(m_in[mname]))}
            tr_res[mname] = {"auroc": mean_std(at), "brier": mean_std(bt), "one_minus_brier": mean_std([1 - x for x in bt]), "acc05": mean_std(acct), "ms_per_traj": float(np.mean(m_tr[mname]))}

        # UDA (0 target labels!)
        au, bu, accu = [], [], []
        ub_tr["CanonSpiral_UDA"], ua_tr["CanonSpiral_UDA"], m_tr["CanonSpiral_UDA"] = [], [], []
        for si, sd in enumerate(seeds):
            mod_u = train_sequence_model(
                CanonSpiralTransformer(36, "looped_p2r4x2c2"), U_sf, y_sf_v, y_sf_t, device=device,
                epochs=epochs, lr=2e-3, lambda_interp=0.2, X_uda_tgt=U_df,
                lambda_coral=0.5, lambda_mmd=0.5, seed=sd,
            )
            pu = predict_sequence_model(mod_u, U_dd_uda, device=device)
            au.append(safe_auroc(y_dd_t, pu["t_probs"]))
            bu.append(safe_brier(y_dd_t, pu["t_probs"]))
            accu.append(safe_acc(y_dd_t, pu["t_probs"]))
            ub_tr["CanonSpiral_UDA"].append(per_unit_brier(y_dd_t, pu["t_probs"], dst_b["dev"]["root_idx"])[1])
            ua_tr["CanonSpiral_UDA"].append(per_unit_acc(y_dd_t, pu["t_probs"], dst_b["dev"]["root_idx"])[1])
            m_tr["CanonSpiral_UDA"].append(pu["ms_per_traj"])
            if si == 0:
                pcal_u = predict_sequence_model(mod_u, U_sc, device=device)
                abst_c["uda"] = {
                    "cal_logits": pcal_u["t_logits"], "cal_y": y_sc_t, "cal_ood": ood_sc.max(axis=1),
                    "eval_logits": pu["t_logits"], "eval_y": y_dd_t, "eval_ood": ood_dd_uda.max(axis=1),
                }
        tr_res["CanonSpiral_UDA"] = {"auroc": mean_std(au), "brier": mean_std(bu), "one_minus_brier": mean_std([1 - x for x in bu]), "acc05": mean_std(accu), "ms_per_traj": float(np.mean(m_tr["CanonSpiral_UDA"]))}

        # PassCal (~2% fine-tuned on target train_fit)
        apc, bpc, accpc = [], [], []
        ub_tr["CanonSpiral_PassCal"], ua_tr["CanonSpiral_PassCal"], m_tr["CanonSpiral_PassCal"] = [], [], []
        for si, sd in enumerate(seeds):
            pc = PassClockCalibratorWrapper(looped_list[si], n_visits=6)
            pc = train_sequence_model(pc, U_df, y_df_v, y_df_t, device=device, epochs=min(epochs, 120), lr=3e-3, lambda_interp=0.1, seed=sd + 55)
            ppc = predict_sequence_model(pc, U_dd_uda, device=device)
            apc.append(safe_auroc(y_dd_t, ppc["t_probs"]))
            bpc.append(safe_brier(y_dd_t, ppc["t_probs"]))
            accpc.append(safe_acc(y_dd_t, ppc["t_probs"]))
            ub_tr["CanonSpiral_PassCal"].append(per_unit_brier(y_dd_t, ppc["t_probs"], dst_b["dev"]["root_idx"])[1])
            ua_tr["CanonSpiral_PassCal"].append(per_unit_acc(y_dd_t, ppc["t_probs"], dst_b["dev"]["root_idx"])[1])
            m_tr["CanonSpiral_PassCal"].append(ppc["ms_per_traj"])
        tr_res["CanonSpiral_PassCal"] = {"auroc": mean_std(apc), "brier": mean_std(bpc), "one_minus_brier": mean_std([1 - x for x in bpc]), "acc05": mean_std(accpc), "ms_per_traj": float(np.mean(m_tr["CanonSpiral_PassCal"]))}

        # Clock-only, Cheap Spectral, Within-bank Cheap PCA+Ridge
        clk_i = fit_eval_clock_ridge_and_mlp(C_sf, y_sf_v, y_sf_t, C_sd, device=device, epochs=min(epochs, 150), seed=seeds[0])
        clk_t = fit_eval_clock_ridge_and_mlp(C_sf, y_sf_v, y_sf_t, C_dd, device=device, epochs=min(epochs, 150), seed=seeds[0])
        for tag, kp, km in [("CTRL_clock_only_ridge", "ridge_t_probs", "ridge_ms"), ("CTRL_clock_only_mlp", "mlp_t_probs", "mlp_ms")]:
            in_res[tag] = {"auroc": mean_std([safe_auroc(y_sd_t, clk_i[kp])]), "brier": mean_std([safe_brier(y_sd_t, clk_i[kp])]), "one_minus_brier": mean_std([1 - safe_brier(y_sd_t, clk_i[kp])]), "acc05": mean_std([safe_acc(y_sd_t, clk_i[kp])]), "ms_per_traj": clk_i[km]}
            tr_res[tag] = {"auroc": mean_std([safe_auroc(y_dd_t, clk_t[kp])]), "brier": mean_std([safe_brier(y_dd_t, clk_t[kp])]), "one_minus_brier": mean_std([1 - safe_brier(y_dd_t, clk_t[kp])]), "acc05": mean_std([safe_acc(y_dd_t, clk_t[kp])]), "ms_per_traj": clk_t[km]}
            ub_in[tag] = [per_unit_brier(y_sd_t, clk_i[kp], src_b["dev"]["root_idx"])[1]]
            ua_in[tag] = [per_unit_acc(y_sd_t, clk_i[kp], src_b["dev"]["root_idx"])[1]]
            m_in[tag] = [clk_i[km]]
            ub_tr[tag] = [per_unit_brier(y_dd_t, clk_t[kp], dst_b["dev"]["root_idx"])[1]]
            ua_tr[tag] = [per_unit_acc(y_dd_t, clk_t[kp], dst_b["dev"]["root_idx"])[1]]
            m_tr[tag] = [clk_t[km]]

        Zsp_sf = cheap_spectral_feats_array(src_b["train_fit"]["H"])
        Zsp_sd = cheap_spectral_feats_array(src_b["dev"]["H"])
        Zsp_dd = cheap_spectral_feats_array(dst_b["dev"]["H"])
        p_sp_i, ms_sp_i = fit_eval_linear_traj_model(Zsp_sf, y_sf_t, Zsp_sd)
        p_sp_t, ms_sp_t = fit_eval_linear_traj_model(Zsp_sf, y_sf_t, Zsp_dd)
        in_res["CTRL_cheap_spectral"] = {"auroc": mean_std([safe_auroc(y_sd_t, p_sp_i)]), "brier": mean_std([safe_brier(y_sd_t, p_sp_i)]), "one_minus_brier": mean_std([1 - safe_brier(y_sd_t, p_sp_i)]), "acc05": mean_std([safe_acc(y_sd_t, p_sp_i)]), "ms_per_traj": ms_sp_i}
        tr_res["CTRL_cheap_spectral"] = {"auroc": mean_std([safe_auroc(y_dd_t, p_sp_t)]), "brier": mean_std([safe_brier(y_dd_t, p_sp_t)]), "one_minus_brier": mean_std([1 - safe_brier(y_dd_t, p_sp_t)]), "acc05": mean_std([safe_acc(y_dd_t, p_sp_t)]), "ms_per_traj": ms_sp_t}
        ub_in["CTRL_cheap_spectral"] = [per_unit_brier(y_sd_t, p_sp_i, src_b["dev"]["root_idx"])[1]]
        ua_in["CTRL_cheap_spectral"] = [per_unit_acc(y_sd_t, p_sp_i, src_b["dev"]["root_idx"])[1]]
        m_in["CTRL_cheap_spectral"] = [ms_sp_i]
        ub_tr["CTRL_cheap_spectral"] = [per_unit_brier(y_dd_t, p_sp_t, dst_b["dev"]["root_idx"])[1]]
        ua_tr["CTRL_cheap_spectral"] = [per_unit_acc(y_dd_t, p_sp_t, dst_b["dev"]["root_idx"])[1]]
        m_tr["CTRL_cheap_spectral"] = [ms_sp_t]

        pca_s = fit_pooled_pca(src_b["train_fit"]["H"], k=16)
        p_pp_i, ms_pp_i = fit_eval_linear_traj_model(transform_pooled_pca(src_b["train_fit"]["H"], pca_s), y_sf_t, transform_pooled_pca(src_b["dev"]["H"], pca_s))
        in_res["CTRL_cheap_pca_ridge"] = {"auroc": mean_std([safe_auroc(y_sd_t, p_pp_i)]), "brier": mean_std([safe_brier(y_sd_t, p_pp_i)]), "one_minus_brier": mean_std([1 - safe_brier(y_sd_t, p_pp_i)]), "acc05": mean_std([safe_acc(y_sd_t, p_pp_i)]), "ms_per_traj": ms_pp_i}
        tr_res["CTRL_cheap_pca_ridge"] = {"status": "inapplicable_width_mismatch", "src_D": src_b["D"], "dst_D": dst_b["D"]}
        ub_in["CTRL_cheap_pca_ridge"] = [per_unit_brier(y_sd_t, p_pp_i, src_b["dev"]["root_idx"])[1]]
        ua_in["CTRL_cheap_pca_ridge"] = [per_unit_acc(y_sd_t, p_pp_i, src_b["dev"]["root_idx"])[1]]
        m_in["CTRL_cheap_pca_ridge"] = [ms_pp_i]

        return {
            "in_domain": in_res,
            "transfer": tr_res,
            "unit_briers_in": ub_in,
            "unit_briers_tr": ub_tr,
            "unit_acc_in": ua_in,
            "unit_acc_tr": ua_tr,
            "ms_in": m_in,
            "ms_tr": m_tr,
            "abst_cache": abst_c,
            "saved_models": saved_models,
            "src_dev_unit_ids": [f"{src_name}_r{int(u)}" for u in np.unique(src_b["dev"]["root_idx"])],
            "dst_dev_unit_ids": [f"{dst_name}_r{int(u)}" for u in np.unique(dst_b["dev"]["root_idx"])],
        }

    r_nb_ik = _run_raw_direction(
        "nb43", "inky", raw_nb, raw_ik,
        Ur_nb_fit, Ur_nb_cal, Ur_nb_dv, Ur_ik_fit, Ur_ik_dv, Ur_ik_dv_from_nb,
        UCr_nb_fit, UCr_nb_dv, UCr_ik_dv_from_nb,
        Cr_nb_fit, Cr_nb_dv, Cr_ik_dv,
        oodr_nb_cal, oodr_nb_dv, oodr_ik_dv_from_nb, oodr_ik_dv,
    )
    r_ik_nb = _run_raw_direction(
        "inky", "nb43", raw_ik, raw_nb,
        Ur_ik_fit, Ur_ik_cal, Ur_ik_dv, Ur_nb_fit, Ur_nb_dv, Ur_nb_dv_from_ik,
        UCr_ik_fit, UCr_ik_dv, UCr_nb_dv_from_ik,
        Cr_ik_fit, Cr_ik_dv, Cr_nb_dv,
        oodr_ik_cal, oodr_ik_dv, oodr_nb_dv_from_ik, oodr_nb_dv,
    )

    out["raw_h6"]["nb43_in_domain"] = r_nb_ik["in_domain"]
    out["raw_h6"]["nb43_3072d_to_inky_2304d"] = r_nb_ik["transfer"]
    out["raw_h6"]["inky_in_domain"] = r_ik_nb["in_domain"]
    out["raw_h6"]["inky_2304d_to_nb43_3072d"] = r_ik_nb["transfer"]
    cache["raw_h6"]["nb_ik"] = r_nb_ik
    cache["raw_h6"]["ik_nb"] = r_ik_nb
    cache["raw_h6"]["cal_nb"] = cal_r_nb
    cache["raw_h6"]["cal_ik"] = cal_r_ik
    cache["raw_h6"]["Ur_nb_dv"] = Ur_nb_dv
    cache["raw_h6"]["UCr_nb_dv"] = UCr_nb_dv
    cache["raw_h6"]["Ur_ik_dv"] = Ur_ik_dv
    cache["raw_h6"]["UCr_ik_dv"] = UCr_ik_dv

    print(
        f"[Suite 2 Done] Hive nb43->inky: Looped_ZS={out['hive_64b']['nb43_to_inky']['CanonSpiral_Looped_P2R4x2C2']['auroc']['mean']:.4f}, "
        f"UDA={out['hive_64b']['nb43_to_inky']['CanonSpiral_UDA']['auroc']['mean']:.4f}, "
        f"PassCal={out['hive_64b']['nb43_to_inky']['CanonSpiral_PassCal']['auroc']['mean']:.4f}, "
        f"rawSSE={out['hive_64b']['nb43_to_inky']['CTRL_raw_SSE_strandB3']['auroc']['mean']:.4f} | "
        f"Raw H6 nb43->inky: Looped_ZS={out['raw_h6']['nb43_3072d_to_inky_2304d']['CanonSpiral_Looped_P2R4x2C2']['auroc']['mean']:.4f}, "
        f"UDA={out['raw_h6']['nb43_3072d_to_inky_2304d']['CanonSpiral_UDA']['auroc']['mean']:.4f}",
        flush=True,
    )
    return out, cache


# =============================================================================
# 9. Suite 3: Multi-Backbone Leave-One-Family-Out & OOD Survival (Basil 2048d)
# =============================================================================

def run_suite3_lofo_basil(
    raw_nb: dict[str, Any],
    raw_ik: dict[str, Any],
    basil: dict[str, Any],
    cal_nb: UnsupervisedGeomCalibrator,
    cal_ik: UnsupervisedGeomCalibrator,
    device: torch.device,
    epochs: int,
    seeds: list[int],
) -> tuple[dict[str, Any], dict[str, Any]]:
    print("[Suite 3] Running Multi-Backbone LOFO (nb43+inky -> basil_dev_unseen_72, 2048d)...", flush=True)
    # Build source combined bank (nb43 train_fit + inky train_fit)
    U_nb_f, ood_nb_f = cal_nb.transform(raw_nb["train_fit"]["H"])
    U_nb_c, ood_nb_c = cal_nb.transform(raw_nb["train_cal"]["H"])
    U_ik_f, ood_ik_f = cal_ik.transform(raw_ik["train_fit"]["H"])
    U_ik_c, ood_ik_c = cal_ik.transform(raw_ik["train_cal"]["H"])

    U_src_fit = np.concatenate([U_nb_f, U_ik_f], axis=0)
    y_src_fit = np.concatenate([raw_nb["train_fit"]["y_ok"], raw_ik["train_fit"]["y_ok"]], axis=0)
    U_src_cal = np.concatenate([U_nb_c, U_ik_c], axis=0)
    y_src_cal = np.concatenate([raw_nb["train_cal"]["y_ok"], raw_ik["train_cal"]["y_ok"]], axis=0)
    ood_src_cal = np.concatenate([ood_nb_c.max(axis=1), ood_ik_c.max(axis=1)], axis=0)

    # Basil unlabeled cal_96 = train_fit (72) + train_cal (24)
    H_ba_cal96 = np.concatenate([basil["train_fit"]["H"], basil["train_cal"]["H"]], axis=0)
    y_ba_cal96 = np.concatenate([basil["train_fit"]["y_ok"], basil["train_cal"]["y_ok"]], axis=0)
    pt_ba_cal96 = np.concatenate([basil["train_fit"]["prompt_tokens"], basil["train_cal"]["prompt_tokens"]], axis=0)

    cal_ba_unlab = UnsupervisedGeomCalibrator().fit(basil["train_fit"]["H"], basil["train_cal"]["H"])
    U_ba_fit, _ = cal_ba_unlab.transform(basil["train_fit"]["H"])
    U_ba_cal96, _ = cal_ba_unlab.transform(H_ba_cal96)
    U_ba_un_uda, ood_ba_un_uda = cal_ba_unlab.transform(basil["dev_unseen"]["H"])
    U_ba_se_uda, _ = cal_ba_unlab.transform(basil["dev_seen"]["H"])

    # Strict zero-shot features for Basil using source calibrator (cal_nb) -> detects severe OOD shift!
    U_ba_un_zs, ood_ba_un_zs = cal_nb.transform(basil["dev_unseen"]["H"])
    U_ba_se_zs, _ = cal_nb.transform(basil["dev_seen"]["H"])

    y_un = basil["dev_unseen"]["y_ok"]
    y_se = basil["dev_seen"]["y_ok"]
    r_un = basil["dev_unseen"]["root_idx"]

    res_un: dict[str, Any] = {}
    res_se: dict[str, Any] = {}
    ub_un: dict[str, list[np.ndarray]] = {}
    ua_un: dict[str, list[np.ndarray]] = {}
    ms_un: dict[str, list[float]] = {}
    abst_cache: dict[str, Any] = {}
    saved_basil_models: dict[str, Any] = {}

    # 1) Shared nb43+inky -> Basil Zero-Shot (Tiny & Looped)
    looped_shared: list[CanonSpiralTransformer] = []
    for mname, ctor in [
        ("CanonSpiral_SSE_Tiny_ZS", lambda: CanonSpiralSSETiny(36)),
        ("CanonSpiral_Looped_ZS", lambda: CanonSpiralTransformer(36, "looped_p2r4x2c2")),
    ]:
        au_u, br_u, ac_u, au_s, br_s = [], [], [], [], []
        ub_un[mname], ua_un[mname], ms_un[mname] = [], [], []
        for si, sd in enumerate(seeds):
            mod = train_sequence_model(ctor(), U_src_fit, None, y_src_fit, device=device, epochs=epochs, lr=2e-3, lambda_interp=0.2, seed=sd)
            if mname == "CanonSpiral_Looped_ZS":
                looped_shared.append(mod)
            pu = predict_sequence_model(mod, U_ba_un_zs, device=device)
            ps = predict_sequence_model(mod, U_ba_se_zs, device=device)
            au_u.append(safe_auroc(y_un, pu["t_probs"]))
            br_u.append(safe_brier(y_un, pu["t_probs"]))
            ac_u.append(safe_acc(y_un, pu["t_probs"]))
            au_s.append(safe_auroc(y_se, ps["t_probs"]))
            br_s.append(safe_brier(y_se, ps["t_probs"]))
            ub_un[mname].append(per_unit_brier(y_un, pu["t_probs"], r_un)[1])
            ua_un[mname].append(per_unit_acc(y_un, pu["t_probs"], r_un)[1])
            ms_un[mname].append(pu["ms_per_traj"])
            if si == 0 and mname == "CanonSpiral_Looped_ZS":
                pcal = predict_sequence_model(mod, U_src_cal, device=device)
                abst_cache["zs"] = {
                    "cal_logits": pcal["t_logits"], "cal_y": y_src_cal, "cal_ood": ood_src_cal,
                    "eval_logits": pu["t_logits"], "eval_y": y_un, "eval_ood": ood_ba_un_zs.max(axis=1),
                }
        res_un[mname] = {"auroc": mean_std(au_u), "brier": mean_std(br_u), "one_minus_brier": mean_std([1 - x for x in br_u]), "acc05": mean_std(ac_u), "ms_per_traj": float(np.mean(ms_un[mname]))}
        res_se[mname] = {"auroc": mean_std(au_s), "brier": mean_std(br_s)}

    # 2) Shared nb43+inky -> Basil UDA (0 Basil labels! Uses unlabeled basil cal_96)
    au_u, br_u, ac_u, au_s, br_s = [], [], [], [], []
    ub_un["CanonSpiral_UDA"], ua_un["CanonSpiral_UDA"], ms_un["CanonSpiral_UDA"] = [], [], []
    for si, sd in enumerate(seeds):
        mod_u = train_sequence_model(
            CanonSpiralTransformer(36, "looped_p2r4x2c2"), U_src_fit, None, y_src_fit, device=device,
            epochs=epochs, lr=2e-3, lambda_interp=0.2, X_uda_tgt=U_ba_cal96, lambda_coral=0.5, lambda_mmd=0.5, seed=sd,
        )
        pu = predict_sequence_model(mod_u, U_ba_un_uda, device=device)
        ps = predict_sequence_model(mod_u, U_ba_se_uda, device=device)
        au_u.append(safe_auroc(y_un, pu["t_probs"]))
        br_u.append(safe_brier(y_un, pu["t_probs"]))
        ac_u.append(safe_acc(y_un, pu["t_probs"]))
        au_s.append(safe_auroc(y_se, ps["t_probs"]))
        br_s.append(safe_brier(y_se, ps["t_probs"]))
        ub_un["CanonSpiral_UDA"].append(per_unit_brier(y_un, pu["t_probs"], r_un)[1])
        ua_un["CanonSpiral_UDA"].append(per_unit_acc(y_un, pu["t_probs"], r_un)[1])
        ms_un["CanonSpiral_UDA"].append(pu["ms_per_traj"])
        if si == 0:
            pcal = predict_sequence_model(mod_u, U_src_cal, device=device)
            abst_cache["uda"] = {
                "cal_logits": pcal["t_logits"], "cal_y": y_src_cal, "cal_ood": ood_src_cal,
                "eval_logits": pu["t_logits"], "eval_y": y_un, "eval_ood": ood_ba_un_zs.max(axis=1),
            }
    res_un["CanonSpiral_UDA"] = {"auroc": mean_std(au_u), "brier": mean_std(br_u), "one_minus_brier": mean_std([1 - x for x in br_u]), "acc05": mean_std(ac_u), "ms_per_traj": float(np.mean(ms_un["CanonSpiral_UDA"]))}
    res_se["CanonSpiral_UDA"] = {"auroc": mean_std(au_s), "brier": mean_std(br_s)}

    # 3) Shared nb43+inky -> Basil PassCal (~2% fine-tuned on basil cal_96 train_fit)
    au_u, br_u, ac_u, au_s, br_s = [], [], [], [], []
    ub_un["CanonSpiral_PassCal"], ua_un["CanonSpiral_PassCal"], ms_un["CanonSpiral_PassCal"] = [], [], []
    for si, sd in enumerate(seeds):
        pc = PassClockCalibratorWrapper(looped_shared[si], n_visits=6)
        pc = train_sequence_model(pc, U_ba_cal96, None, y_ba_cal96, device=device, epochs=min(epochs, 120), lr=3e-3, lambda_interp=0.1, seed=sd + 77)
        pu = predict_sequence_model(pc, U_ba_un_uda, device=device)
        ps = predict_sequence_model(pc, U_ba_se_uda, device=device)
        au_u.append(safe_auroc(y_un, pu["t_probs"]))
        br_u.append(safe_brier(y_un, pu["t_probs"]))
        ac_u.append(safe_acc(y_un, pu["t_probs"]))
        au_s.append(safe_auroc(y_se, ps["t_probs"]))
        br_s.append(safe_brier(y_se, ps["t_probs"]))
        ub_un["CanonSpiral_PassCal"].append(per_unit_brier(y_un, pu["t_probs"], r_un)[1])
        ua_un["CanonSpiral_PassCal"].append(per_unit_acc(y_un, pu["t_probs"], r_un)[1])
        ms_un["CanonSpiral_PassCal"].append(pu["ms_per_traj"])
    res_un["CanonSpiral_PassCal"] = {"auroc": mean_std(au_u), "brier": mean_std(br_u), "one_minus_brier": mean_std([1 - x for x in br_u]), "acc05": mean_std(ac_u), "ms_per_traj": float(np.mean(ms_un["CanonSpiral_PassCal"]))}
    res_se["CanonSpiral_PassCal"] = {"auroc": mean_std(au_s), "brier": mean_std(br_s)}

    # 4) Within-bank Basil CanonSpiral (Clock-Free vs Clock-Conditioned) fit on cal_96
    C_ba_cal96 = extract_u_clock(H_ba_cal96, prompt_tokens=pt_ba_cal96)
    C_ba_un = extract_u_clock(basil["dev_unseen"]["H"], prompt_tokens=basil["dev_unseen"]["prompt_tokens"])
    C_ba_se = extract_u_clock(basil["dev_seen"]["H"], prompt_tokens=basil["dev_seen"]["prompt_tokens"])
    UC_ba_cal96 = np.concatenate([U_ba_cal96, C_ba_cal96], axis=-1)
    UC_ba_un = np.concatenate([U_ba_un_uda, C_ba_un], axis=-1)
    UC_ba_se = np.concatenate([U_ba_se_uda, C_ba_se], axis=-1)

    for mname, xtr, xun, xse in [
        ("CanonSpiral_Basil_InDomain_ClockFree", U_ba_cal96, U_ba_un_uda, U_ba_se_uda),
        ("CanonSpiral_Basil_InDomain_ClockCond", UC_ba_cal96, UC_ba_un, UC_ba_se),
    ]:
        au_u, br_u, ac_u, au_s, br_s = [], [], [], [], []
        ub_un[mname], ua_un[mname], ms_un[mname] = [], [], []
        for si, sd in enumerate(seeds):
            mod_b = train_sequence_model(CanonSpiralTransformer(xtr.shape[-1], "looped_p2r4x2c2"), xtr, None, y_ba_cal96, device=device, epochs=epochs, lr=2e-3, lambda_interp=0.2, seed=sd)
            if si == 0:
                saved_basil_models[mname] = mod_b
            pu = predict_sequence_model(mod_b, xun, device=device)
            ps = predict_sequence_model(mod_b, xse, device=device)
            au_u.append(safe_auroc(y_un, pu["t_probs"]))
            br_u.append(safe_brier(y_un, pu["t_probs"]))
            ac_u.append(safe_acc(y_un, pu["t_probs"]))
            au_s.append(safe_auroc(y_se, ps["t_probs"]))
            br_s.append(safe_brier(y_se, ps["t_probs"]))
            ub_un[mname].append(per_unit_brier(y_un, pu["t_probs"], r_un)[1])
            ua_un[mname].append(per_unit_acc(y_un, pu["t_probs"], r_un)[1])
            ms_un[mname].append(pu["ms_per_traj"])
        res_un[mname] = {"auroc": mean_std(au_u), "brier": mean_std(br_u), "one_minus_brier": mean_std([1 - x for x in br_u]), "acc05": mean_std(ac_u), "ms_per_traj": float(np.mean(ms_un[mname]))}
        res_se[mname] = {"auroc": mean_std(au_s), "brier": mean_std(br_s)}

    # 5) Controls fit on Basil cal_96 (+ zero-shot cheap_spectral)
    clk_u = fit_eval_clock_ridge_and_mlp(C_ba_cal96, None, y_ba_cal96, C_ba_un, device=device, epochs=min(epochs, 150), seed=seeds[0])
    clk_s = fit_eval_clock_ridge_and_mlp(C_ba_cal96, None, y_ba_cal96, C_ba_se, device=device, epochs=min(epochs, 150), seed=seeds[0])
    for tag, kp, km in [("CTRL_clock_only_ridge", "ridge_t_probs", "ridge_ms"), ("CTRL_clock_only_mlp", "mlp_t_probs", "mlp_ms")]:
        res_un[tag] = {"auroc": mean_std([safe_auroc(y_un, clk_u[kp])]), "brier": mean_std([safe_brier(y_un, clk_u[kp])]), "one_minus_brier": mean_std([1 - safe_brier(y_un, clk_u[kp])]), "acc05": mean_std([safe_acc(y_un, clk_u[kp])]), "ms_per_traj": clk_u[km]}
        res_se[tag] = {"auroc": mean_std([safe_auroc(y_se, clk_s[kp])]), "brier": mean_std([safe_brier(y_se, clk_s[kp])])}
        ub_un[tag] = [per_unit_brier(y_un, clk_u[kp], r_un)[1]]
        ua_un[tag] = [per_unit_acc(y_un, clk_u[kp], r_un)[1]]
        ms_un[tag] = [clk_u[km]]

    Zsp_src = np.concatenate([cheap_spectral_feats_array(raw_nb["train_fit"]["H"]), cheap_spectral_feats_array(raw_ik["train_fit"]["H"])], axis=0)
    Zsp_ba_cal = cheap_spectral_feats_array(H_ba_cal96)
    Zsp_ba_un = cheap_spectral_feats_array(basil["dev_unseen"]["H"])
    Zsp_ba_se = cheap_spectral_feats_array(basil["dev_seen"]["H"])

    p_sp_zs, ms_sp_zs = fit_eval_linear_traj_model(Zsp_src, y_src_fit, Zsp_ba_un)
    res_un["CTRL_cheap_spectral_ZS"] = {"auroc": mean_std([safe_auroc(y_un, p_sp_zs)]), "brier": mean_std([safe_brier(y_un, p_sp_zs)]), "one_minus_brier": mean_std([1 - safe_brier(y_un, p_sp_zs)]), "acc05": mean_std([safe_acc(y_un, p_sp_zs)]), "ms_per_traj": ms_sp_zs}
    ub_un["CTRL_cheap_spectral_ZS"] = [per_unit_brier(y_un, p_sp_zs, r_un)[1]]
    ua_un["CTRL_cheap_spectral_ZS"] = [per_unit_acc(y_un, p_sp_zs, r_un)[1]]
    ms_un["CTRL_cheap_spectral_ZS"] = [ms_sp_zs]

    p_sp_in, ms_sp_in = fit_eval_linear_traj_model(Zsp_ba_cal, y_ba_cal96, Zsp_ba_un)
    p_sp_in_se, _ = fit_eval_linear_traj_model(Zsp_ba_cal, y_ba_cal96, Zsp_ba_se)
    res_un["CTRL_cheap_spectral_InDomain"] = {"auroc": mean_std([safe_auroc(y_un, p_sp_in)]), "brier": mean_std([safe_brier(y_un, p_sp_in)]), "one_minus_brier": mean_std([1 - safe_brier(y_un, p_sp_in)]), "acc05": mean_std([safe_acc(y_un, p_sp_in)]), "ms_per_traj": ms_sp_in}
    res_se["CTRL_cheap_spectral_InDomain"] = {"auroc": mean_std([safe_auroc(y_se, p_sp_in_se)]), "brier": mean_std([safe_brier(y_se, p_sp_in_se)])}
    ub_un["CTRL_cheap_spectral_InDomain"] = [per_unit_brier(y_un, p_sp_in, r_un)[1]]
    ua_un["CTRL_cheap_spectral_InDomain"] = [per_unit_acc(y_un, p_sp_in, r_un)[1]]
    ms_un["CTRL_cheap_spectral_InDomain"] = [ms_sp_in]

    pca_ba = fit_pooled_pca(H_ba_cal96, k=16)
    p_pp_un, ms_pp_un = fit_eval_linear_traj_model(transform_pooled_pca(H_ba_cal96, pca_ba), y_ba_cal96, transform_pooled_pca(basil["dev_unseen"]["H"], pca_ba))
    p_pp_se, _ = fit_eval_linear_traj_model(transform_pooled_pca(H_ba_cal96, pca_ba), y_ba_cal96, transform_pooled_pca(basil["dev_seen"]["H"], pca_ba))
    res_un["CTRL_cheap_pca_ridge"] = {"auroc": mean_std([safe_auroc(y_un, p_pp_un)]), "brier": mean_std([safe_brier(y_un, p_pp_un)]), "one_minus_brier": mean_std([1 - safe_brier(y_un, p_pp_un)]), "acc05": mean_std([safe_acc(y_un, p_pp_un)]), "ms_per_traj": ms_pp_un}
    res_se["CTRL_cheap_pca_ridge"] = {"auroc": mean_std([safe_auroc(y_se, p_pp_se)]), "brier": mean_std([safe_brier(y_se, p_pp_se)])}
    ub_un["CTRL_cheap_pca_ridge"] = [per_unit_brier(y_un, p_pp_un, r_un)[1]]
    ua_un["CTRL_cheap_pca_ridge"] = [per_unit_acc(y_un, p_pp_un, r_un)[1]]
    ms_un["CTRL_cheap_pca_ridge"] = [ms_pp_un]

    out = {
        "basil_dev_unseen_72": res_un,
        "basil_dev_seen_72": res_se,
        "n_unseen_roots": int(len(y_un)),
        "n_seen_roots": int(len(y_se)),
    }
    s3_cache = {
        "unit_briers_un": ub_un,
        "unit_acc_un": ua_un,
        "ms_un": ms_un,
        "unit_ids_un": list(basil["dev_unseen"]["root_id_str"]),
        "abst_cache": abst_cache,
        "saved_basil_models": saved_basil_models,
        "U_ba_un": U_ba_un_uda,
        "U_ba_se": U_ba_se_uda,
        "UC_ba_un": UC_ba_un,
        "UC_ba_se": UC_ba_se,
        "p_clk_un": clk_u["ridge_t_probs"],
        "p_clk_se": clk_s["ridge_t_probs"],
        "p_sp_un": p_sp_in,
        "p_sp_se": p_sp_in_se,
        "p_pp_un": p_pp_un,
        "p_pp_se": p_pp_se,
    }
    print(
        f"[Suite 3 Done] Basil unseen_72: ZS_Looped={res_un['CanonSpiral_Looped_ZS']['auroc']['mean']:.4f}, "
        f"UDA={res_un['CanonSpiral_UDA']['auroc']['mean']:.4f}, PassCal={res_un['CanonSpiral_PassCal']['auroc']['mean']:.4f}, "
        f"InDom_ClockFree={res_un['CanonSpiral_Basil_InDomain_ClockFree']['auroc']['mean']:.4f}, "
        f"PCA_Ridge={res_un['CTRL_cheap_pca_ridge']['auroc']['mean']:.4f}, Clock={res_un['CTRL_clock_only_ridge']['auroc']['mean']:.4f}",
        flush=True,
    )
    return out, s3_cache


# =============================================================================
# 10. Suite 4: NK-RIVER-01 T1 (154 Type-A) & T2 (85 Type-B + Quartile T2)
# =============================================================================

def run_suite4_nk_river_t1_t2(
    pairs_path: Path,
    raw_nb: dict[str, Any],
    raw_ik: dict[str, Any],
    basil: dict[str, Any],
    nkgdl02_dir: Path,
    guard: SealedReserveGuard,
    s2_cache: dict[str, Any],
    s3_cache: dict[str, Any],
    device: torch.device,
    epochs: int,
    seeds: list[int],
) -> dict[str, Any]:
    print("[Suite 4] Running NK-RIVER-01 T1 (154 Type-A) & T2 (85 Type-B + Quartile Clock Purity)...", flush=True)
    pairs = [json.loads(ln) for ln in pairs_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    n_a_total = sum(1 for p in pairs if p.get("type") == "A")
    n_b_total = sum(1 for p in pairs if p.get("type") == "B")

    # Load full unsealed Dory-1.0-4B (352 rows) strictly through SealedReserveGuard so all 57 Type-A and 48 Type-B pairs resolve!
    dory_ap = guard.assert_allowed(nkgdl02_dir / "suite1_dory-1.0-4b_activations.npz", "dory_all_act_suite4")
    dory_rp = guard.assert_allowed(nkgdl02_dir / "suite1_dory-1.0-4b_records.jsonl", "dory_all_rec_suite4")
    dory_H = np.load(dory_ap, allow_pickle=False)["visits"].astype(np.float32)  # (352, 4, 2560)
    dory_recs = [json.loads(ln) for ln in dory_rp.read_text(encoding="utf-8").splitlines() if ln.strip()]
    dory_y = np.array([1 if ((float(r["logit_margin_yes_no"]) > 0.0) == (int(r["gold_binding"]) == 1)) else 0 for r in dory_recs], dtype=np.int64)
    dory_splits = np.array([r["split"] for r in dory_recs], dtype=object)
    dory_ptok = np.array([float(r["prompt_tokens"]) for r in dory_recs], dtype=np.float64)

    m_cal = dory_splits == "cal_12_quads"
    cal_do = UnsupervisedGeomCalibrator().fit(dory_H[m_cal])
    U_do_all, _ = cal_do.transform(dory_H)
    C_do_all = extract_u_clock(dory_H, prompt_tokens=dory_ptok)
    UC_do_all = np.concatenate([U_do_all, C_do_all], axis=-1)

    mod_do_cf = train_sequence_model(CanonSpiralTransformer(U_do_all.shape[-1], "looped_p2r4x2c2"), U_do_all[m_cal], None, dory_y[m_cal], device, epochs=epochs, lr=2e-3, lambda_interp=0.2, seed=seeds[0])
    mod_do_cc = train_sequence_model(CanonSpiralTransformer(UC_do_all.shape[-1], "looped_p2r4x2c2"), UC_do_all[m_cal], None, dory_y[m_cal], device, epochs=epochs, lr=2e-3, lambda_interp=0.2, seed=seeds[0])
    clk_do = fit_eval_clock_ridge_and_mlp(C_do_all[m_cal], None, dory_y[m_cal], C_do_all, device, epochs=min(epochs, 150), seed=seeds[0])
    Zsp_do = cheap_spectral_feats_array(dory_H)
    p_sp_do, _ = fit_eval_linear_traj_model(Zsp_do[m_cal], dory_y[m_cal], Zsp_do)
    pca_do = fit_pooled_pca(dory_H[m_cal], k=16)
    p_pp_do, _ = fit_eval_linear_traj_model(transform_pooled_pca(dory_H[m_cal], pca_do), dory_y[m_cal], transform_pooled_pca(dory_H, pca_do))

    dory_scores = {
        "CanonSpiral_ClockFree": predict_sequence_model(mod_do_cf, U_do_all, device)["t_probs"],
        "CanonSpiral_ClockCond": predict_sequence_model(mod_do_cc, UC_do_all, device)["t_probs"],
        "CTRL_clock_only": clk_do["ridge_t_probs"],
        "CTRL_cheap_spectral": p_sp_do,
        "CTRL_cheap_pca_ridge": p_pp_do,
    }

    # Build per-visit score matrices for nb43 & inky dev from Suite 2B saved models + baselines
    def _centipede_dev_scores(bname: str, bank: dict, dir_key: str, u_dv: np.ndarray, uc_dv: np.ndarray) -> dict[str, np.ndarray]:
        saved = s2_cache["raw_h6"][dir_key]["saved_models"]
        p_cf = predict_sequence_model(saved["CanonSpiral_Looped_P2R4x2C2"], u_dv, device)["v_probs"]
        p_cc = predict_sequence_model(saved["CanonSpiral_Looped_ClockCond"], uc_dv, device)["v_probs"]
        C_sf = extract_u_clock(bank["train_fit"]["H"])
        C_sd = extract_u_clock(bank["dev"]["H"])
        y_sf_v = (bank["train_fit"]["signed_margins"] > 0.0).astype(np.int64)
        clk = fit_eval_clock_ridge_and_mlp(C_sf, y_sf_v, bank["train_fit"]["y_ok"], C_sd, device, epochs=min(epochs, 150), seed=seeds[0])
        # Per-visit linear probes for cheap_spectral & cheap_pca
        Zsp_f = cheap_spectral_feats_array(bank["train_fit"]["H"])
        Zsp_d = cheap_spectral_feats_array(bank["dev"]["H"])
        p_sp_v = np.zeros_like(p_cf)
        pca = fit_pooled_pca(bank["train_fit"]["H"], k=16)
        Zpp_f = transform_pooled_pca(bank["train_fit"]["H"], pca)
        Zpp_d = transform_pooled_pca(bank["dev"]["H"], pca)
        p_pp_v = np.zeros_like(p_cf)
        for v in range(6):
            p_sp_v[:, v], _ = fit_eval_linear_traj_model(Zsp_f, y_sf_v[:, v], Zsp_d)
            p_pp_v[:, v], _ = fit_eval_linear_traj_model(Zpp_f, y_sf_v[:, v], Zpp_d)
        return {
            "CanonSpiral_ClockFree": p_cf,
            "CanonSpiral_ClockCond": p_cc,
            "CTRL_clock_only": clk["ridge_v_probs"],
            "CTRL_cheap_spectral": p_sp_v,
            "CTRL_cheap_pca_ridge": p_pp_v,
        }

    nb_v_scores = _centipede_dev_scores("nb43", raw_nb, "nb_ik", s2_cache["raw_h6"]["Ur_nb_dv"], s2_cache["raw_h6"]["UCr_nb_dv"])
    ik_v_scores = _centipede_dev_scores("inky", raw_ik, "ik_nb", s2_cache["raw_h6"]["Ur_ik_dv"], s2_cache["raw_h6"]["UCr_ik_dv"])

    # Basil dev_seen & dev_unseen scores
    ba_models = s3_cache["saved_basil_models"]
    ba_scores_se = {
        "CanonSpiral_ClockFree": predict_sequence_model(ba_models["CanonSpiral_Basil_InDomain_ClockFree"], s3_cache["U_ba_se"], device)["t_probs"],
        "CanonSpiral_ClockCond": predict_sequence_model(ba_models["CanonSpiral_Basil_InDomain_ClockCond"], s3_cache["UC_ba_se"], device)["t_probs"],
        "CTRL_clock_only": s3_cache["p_clk_se"],
        "CTRL_cheap_spectral": s3_cache["p_sp_se"],
        "CTRL_cheap_pca_ridge": s3_cache["p_pp_se"],
    }
    ba_scores_un = {
        "CanonSpiral_ClockFree": predict_sequence_model(ba_models["CanonSpiral_Basil_InDomain_ClockFree"], s3_cache["U_ba_un"], device)["t_probs"],
        "CanonSpiral_ClockCond": predict_sequence_model(ba_models["CanonSpiral_Basil_InDomain_ClockCond"], s3_cache["UC_ba_un"], device)["t_probs"],
        "CTRL_clock_only": s3_cache["p_clk_un"],
        "CTRL_cheap_spectral": s3_cache["p_sp_un"],
        "CTRL_cheap_pca_ridge": s3_cache["p_pp_un"],
    }

    methods = ["CanonSpiral_ClockFree", "CanonSpiral_ClockCond", "CTRL_clock_only", "CTRL_cheap_spectral", "CTRL_cheap_pca_ridge"]
    t1_wins: dict[str, dict[str, list[float]]] = {b: {m: [] for m in methods} for b in ("nb43", "inky", "basil", "dory")}
    t2_pair_scores: dict[str, dict[str, list[tuple[float, float]]]] = {b: {m: [] for m in methods} for b in ("nb43", "inky", "basil", "dory")}

    # Index lookup maps
    basil_idx = {}
    for sp, key in [("dev_seen_72", "dev_seen"), ("dev_unseen_72", "dev_unseen")]:
        for i, rid in enumerate(basil[key]["root_id_str"]):
            basil_idx[rid] = (sp, i)

    def _dory_match_indices(split_name: str, quad_id: str, correct_flag: bool, bucket: int | None) -> list[int]:
        idxs = []
        for i, r in enumerate(dory_recs):
            if r["split"] != split_name or r["quad_id"] != quad_id:
                continue
            if bool(dory_y[i] == 1) != bool(correct_flag):
                continue
            if bucket is not None and ((int(r["prompt_tokens"]) // 32) * 32) != int(bucket):
                continue
            idxs.append(i)
        if not idxs:
            # Relax bucket if exact bucket match absent
            idxs = [i for i, r in enumerate(dory_recs) if r["split"] == split_name and r["quad_id"] == quad_id and bool(dory_y[i] == 1) == bool(correct_flag)]
        if not idxs:
            idxs = [i for i, r in enumerate(dory_recs) if r["quad_id"] == quad_id]
        return idxs

    def _centipede_row_v(rid: str, seed_off: int) -> tuple[int, int] | None:
        mm = re.match(r"centipede_(?:nb43|inky_ndif)_dev_s(\d+)_(orig|flip|rewrite|flip_rewrite)_v(\d+)$", rid)
        if not mm:
            return None
        row = (int(mm.group(1)) - seed_off) * 4 + VARORDER.index(mm.group(2))
        v = int(mm.group(3))
        return row, v

    for p in pairs:
        ptype = p["type"]
        bank = p["bank"]
        ms = p["members"]
        if bank in ("nb43", "inky"):
            soff = 1201501 if bank == "nb43" else 1202065
            vmat = nb_v_scores if bank == "nb43" else ik_v_scores
            rv0 = _centipede_row_v(ms[0]["record_id"], soff)
            rv1 = _centipede_row_v(ms[1]["record_id"], soff)
            if rv0 is None or rv1 is None or max(rv0[0], rv1[0]) >= len(vmat[methods[0]]):
                continue
            if ptype == "A":
                o0 = 1 if ms[0]["label"] == "gain" else 0
                o1 = 1 if ms[1]["label"] == "gain" else 0
                if o0 == o1:
                    continue
                for m in methods:
                    s0 = float(vmat[m][rv0[0], rv0[1]])
                    s1 = float(vmat[m][rv1[0], rv1[1]])
                    diff = (s0 - s1) * (o0 - o1)
                    t1_wins[bank][m].append(1.0 if diff > 0 else (0.5 if diff == 0 else 0.0))
            else:
                # Type B: outcome-equivalent, visit_a < visit_b -> record (s_lo_visit, s_hi_visit)
                if rv0[1] <= rv1[1]:
                    lo_rv, hi_rv = rv0, rv1
                else:
                    lo_rv, hi_rv = rv1, rv0
                for m in methods:
                    t2_pair_scores[bank][m].append((float(vmat[m][lo_rv[0], lo_rv[1]]), float(vmat[m][hi_rv[0], hi_rv[1]])))
        elif bank == "basil":
            loc0 = basil_idx.get(ms[0]["root_id"])
            loc1 = basil_idx.get(ms[1]["root_id"])
            if loc0 is None or loc1 is None:
                continue
            def _bscore(m: str, loc: tuple[str, int]) -> float:
                sp, idx = loc
                return float((ba_scores_se if sp == "dev_seen_72" else ba_scores_un)[m][idx])
            if ptype == "A":
                o0 = 1 if ms[0]["correct"] else 0
                o1 = 1 if ms[1]["correct"] else 0
                for m in methods:
                    s0, s1 = _bscore(m, loc0), _bscore(m, loc1)
                    diff = (s0 - s1) * (o0 - o1)
                    t1_wins[bank][m].append(1.0 if diff > 0 else (0.5 if diff == 0 else 0.0))
            else:
                # Type B: member 0 is lo bucket, member 1 is hi bucket
                for m in methods:
                    t2_pair_scores[bank][m].append((_bscore(m, loc0), _bscore(m, loc1)))
        elif bank == "dory":
            sp = p["clock"]["split"]
            if ptype == "A":
                bkt = p["clock"].get("bucket")
                i0s = _dory_match_indices(sp, ms[0]["quad_id"], ms[0]["correct"], bkt)
                i1s = _dory_match_indices(sp, ms[1]["quad_id"], ms[1]["correct"], bkt)
                if not i0s or not i1s:
                    continue
                o0 = 1 if ms[0]["correct"] else 0
                o1 = 1 if ms[1]["correct"] else 0
                for m in methods:
                    s0 = float(np.mean(dory_scores[m][i0s]))
                    s1 = float(np.mean(dory_scores[m][i1s]))
                    diff = (s0 - s1) * (o0 - o1)
                    t1_wins[bank][m].append(1.0 if diff > 0 else (0.5 if diff == 0 else 0.0))
            else:
                blo, bhi = p["clock"].get("bucket_lo"), p["clock"].get("bucket_hi")
                i0s = _dory_match_indices(sp, ms[0]["quad_id"], ms[0]["correct"], blo)
                i1s = _dory_match_indices(sp, ms[1]["quad_id"], ms[1]["correct"], bhi)
                if not i0s or not i1s:
                    continue
                for m in methods:
                    t2_pair_scores[bank][m].append((float(np.mean(dory_scores[m][i0s])), float(np.mean(dory_scores[m][i1s]))))

    # Summarize T1 win rates & T2 pair clock-decode AUROC (|AUROC - 0.5|)
    t1_summary: dict[str, Any] = {"by_bank": {}, "micro_overall": {}}
    t2_pairs_summary: dict[str, Any] = {"by_bank": {}, "micro_overall": {}}
    for b in ("nb43", "inky", "basil", "dory"):
        n_a = len(t1_wins[b][methods[0]])
        t1_summary["by_bank"][b] = {"n_pairs": int(n_a), "win_rate": {m: float(np.mean(t1_wins[b][m])) if n_a > 0 else None for m in methods}}
        n_b = len(t2_pair_scores[b][methods[0]])
        t2_b = {}
        for m in methods:
            if n_b == 0:
                t2_b[m] = None
            else:
                lo_s = [x[0] for x in t2_pair_scores[b][m]]
                hi_s = [x[1] for x in t2_pair_scores[b][m]]
                yy = np.array([0] * n_b + [1] * n_b, dtype=np.int64)
                ss = np.array(lo_s + hi_s, dtype=np.float64)
                auc = safe_auroc(yy, ss)
                pair_hi_gt_lo = float(np.mean([1.0 if h > l else (0.5 if h == l else 0.0) for l, h in t2_pair_scores[b][m]]))
                t2_b[m] = {
                    "clock_decode_auroc": auc,
                    "abs_auroc_minus_05": abs(auc - 0.5) if math.isfinite(auc) else None,
                    "pair_hi_gt_lo_rate": pair_hi_gt_lo,
                    "abs_pair_rate_minus_05": abs(pair_hi_gt_lo - 0.5),
                }
        t2_pairs_summary["by_bank"][b] = {"n_pairs": int(n_b), "metrics": t2_b}

    for m in methods:
        all_t1 = sum((t1_wins[b][m] for b in ("nb43", "inky", "basil", "dory")), [])
        t1_summary["micro_overall"][m] = {"n_pairs": int(len(all_t1)), "win_rate": float(np.mean(all_t1)) if all_t1 else None}
        all_t2 = sum((t2_pair_scores[b][m] for b in ("nb43", "inky", "basil", "dory")), [])
        if all_t2:
            yy = np.array([0] * len(all_t2) + [1] * len(all_t2), dtype=np.int64)
            ss = np.array([x[0] for x in all_t2] + [x[1] for x in all_t2], dtype=np.float64)
            auc = safe_auroc(yy, ss)
            t2_pairs_summary["micro_overall"][m] = {
                "n_pairs": int(len(all_t2)),
                "clock_decode_auroc": auc,
                "abs_auroc_minus_05": abs(auc - 0.5),
            }

    # Exact NK-RIVER-01 quartile T2 clock-decode AUROC among correct plays (basil_seen, basil_unseen, dory_seen, dory_unseen)
    def _quartile_t2(y_ok: np.ndarray, ptok: np.ndarray, score_dict: dict[str, np.ndarray]) -> dict[str, Any]:
        corr = y_ok == 1
        hi = ptok >= np.percentile(ptok[corr], 75)
        lo = ptok <= np.percentile(ptok[corr], 25)
        m = corr & (hi | lo)
        yy = (ptok[m] >= np.percentile(ptok[corr], 75)).astype(np.int64)
        res = {"n_selected": int(np.sum(m)), "n_hi": int(np.sum(yy == 1)), "n_lo": int(np.sum(yy == 0)), "methods": {}}
        for mk, sc in score_dict.items():
            auc = safe_auroc(yy, sc[m])
            res["methods"][mk] = {
                "t2_clock_decode_auroc": auc,
                "abs_auroc_minus_05": abs(auc - 0.5) if math.isfinite(auc) else None,
            }
        return res

    dory_se_m = dory_splits == "dev_seen_16_quads"
    dory_un_m = dory_splits == "dev_unseen_16_quads"
    t2_quartile = {
        "basil_dev_seen_72": _quartile_t2(basil["dev_seen"]["y_ok"], basil["dev_seen"]["prompt_tokens"].astype(float), ba_scores_se),
        "basil_dev_unseen_72": _quartile_t2(basil["dev_unseen"]["y_ok"], basil["dev_unseen"]["prompt_tokens"].astype(float), ba_scores_un),
        "dory_dev_seen_16_quads": _quartile_t2(dory_y[dory_se_m], dory_ptok[dory_se_m], {k: v[dory_se_m] for k, v in dory_scores.items()}),
        "dory_dev_unseen_16_quads": _quartile_t2(dory_y[dory_un_m], dory_ptok[dory_un_m], {k: v[dory_un_m] for k, v in dory_scores.items()}),
    }

    print(
        f"[Suite 4 Done] T1 micro (n={t1_summary['micro_overall']['CanonSpiral_ClockFree']['n_pairs']}): "
        f"ClockFree={t1_summary['micro_overall']['CanonSpiral_ClockFree']['win_rate']:.4f}, "
        f"ClockOnly={t1_summary['micro_overall']['CTRL_clock_only']['win_rate']:.4f} | "
        f"Basil unseen quartile T2 |AUROC-0.5|: ClockFree={t2_quartile['basil_dev_unseen_72']['methods']['CanonSpiral_ClockFree']['abs_auroc_minus_05']:.4f} "
        f"(AUROC={t2_quartile['basil_dev_unseen_72']['methods']['CanonSpiral_ClockFree']['t2_clock_decode_auroc']:.4f}) vs "
        f"ClockCond={t2_quartile['basil_dev_unseen_72']['methods']['CanonSpiral_ClockCond']['abs_auroc_minus_05']:.4f}, "
        f"ClockOnly={t2_quartile['basil_dev_unseen_72']['methods']['CTRL_clock_only']['abs_auroc_minus_05']:.4f}",
        flush=True,
    )
    return {
        "pairs_loaded": {"type_A": int(n_a_total), "type_B": int(n_b_total)},
        "t1_clock_matched_pairs": t1_summary,
        "t2_typeB_outcome_equiv_pairs": t2_pairs_summary,
        "t2_nk_river_quartile_among_correct": t2_quartile,
    }


# =============================================================================
# 11. Suite 5: Calibrated Abstention tau & Selective Risk-Coverage
# =============================================================================

def run_suite5_abstention(s2_cache: dict[str, Any], s3_cache: dict[str, Any]) -> dict[str, Any]:
    print("[Suite 5] Running Platt Calibration + Dual Abstention tau & Risk-Coverage...", flush=True)
    out: dict[str, Any] = {}

    # 5A. Hive 64B: nb43_dev (ID) and nb43 -> inky_dev (ZS & UDA)
    hc = s2_cache["hive_64b"]["nb_ik"]["abst_cache"]["looped_id"]
    cal_h_nb = fit_platt_and_abstention(hc["cal_logits"], hc["cal_y"], hc["cal_ood"])
    out["hive_nb43_dev_in_domain"] = {
        "cal_params": cal_h_nb,
        "eval": evaluate_abstention_suite(hc["id_logits"], hc["id_y"], hc["id_ood"], cal_h_nb),
    }
    out["hive_nb43_to_inky_dev_ZS"] = {
        "cal_params": cal_h_nb,
        "eval": evaluate_abstention_suite(hc["zs_logits"], hc["zs_y"], hc["zs_ood"], cal_h_nb, id_ood_ref=hc["id_ood"]),
    }
    hu = s2_cache["hive_64b"]["nb_ik"]["abst_cache"]["uda"]
    cal_h_u = fit_platt_and_abstention(hu["cal_logits"], hu["cal_y"], hu["cal_ood"])
    out["hive_nb43_to_inky_dev_UDA"] = {
        "cal_params": cal_h_u,
        "eval": evaluate_abstention_suite(hu["eval_logits"], hu["eval_y"], hu["eval_ood"], cal_h_u, id_ood_ref=hc["id_ood"]),
    }

    # 5B. Raw H_6: nb43_dev (ID) and nb43 -> inky_dev (ZS & UDA)
    rc = s2_cache["raw_h6"]["nb_ik"]["abst_cache"]["looped"]
    cal_r_nb = fit_platt_and_abstention(rc["cal_logits"], rc["cal_y"], rc["cal_ood"])
    out["raw_nb43_dev_in_domain"] = {
        "cal_params": cal_r_nb,
        "eval": evaluate_abstention_suite(rc["id_logits"], rc["id_y"], rc["id_ood"], cal_r_nb),
    }
    out["raw_nb43_to_inky_dev_ZS"] = {
        "cal_params": cal_r_nb,
        "eval": evaluate_abstention_suite(rc["zs_logits"], rc["zs_y"], rc["zs_ood"], cal_r_nb, id_ood_ref=rc["id_ood"]),
    }

    # 5C. Multi-backbone OOD survival: nb43+inky -> basil_dev_unseen_72 (ZS & UDA)
    bz = s3_cache["abst_cache"]["zs"]
    cal_bz = fit_platt_and_abstention(bz["cal_logits"], bz["cal_y"], bz["cal_ood"])
    out["lofo_nb43_inky_to_basil_unseen_72_ZS"] = {
        "cal_params": cal_bz,
        "eval": evaluate_abstention_suite(bz["eval_logits"], bz["eval_y"], bz["eval_ood"], cal_bz, id_ood_ref=bz["cal_ood"]),
    }
    bu = s3_cache["abst_cache"]["uda"]
    cal_bu = fit_platt_and_abstention(bu["cal_logits"], bu["cal_y"], bu["cal_ood"])
    out["lofo_nb43_inky_to_basil_unseen_72_UDA"] = {
        "cal_params": cal_bu,
        "eval": evaluate_abstention_suite(bu["eval_logits"], bu["eval_y"], bu["eval_ood"], cal_bu, id_ood_ref=bu["cal_ood"]),
    }

    print(
        f"[Suite 5 Done] Auto-OOD abstain rate: ID_raw_nb43={out['raw_nb43_dev_in_domain']['eval']['auto_ood_abstention_rate']:.3f}, "
        f"nb43->inky_ZS={out['raw_nb43_to_inky_dev_ZS']['eval']['auto_ood_abstention_rate']:.3f}, "
        f"nb43+inky->basil_unseen_72_ZS={out['lofo_nb43_inky_to_basil_unseen_72_ZS']['eval']['auto_ood_abstention_rate']:.3f} "
        f"(OOD sep AUROC={out['lofo_nb43_inky_to_basil_unseen_72_ZS']['eval']['ood_separation_auroc_vs_id']:.4f})",
        flush=True,
    )
    return out


# =============================================================================
# 12. Suite 6: Frozen EvalMath Preflight (--strict --report) & MAM-02 3D Pareto
# =============================================================================

def run_suite6_evalmath_and_mam02(
    evalmath_script: Path,
    evalmath_out_dir: Path,
    s1_out: dict[str, Any],
    s2_cache: dict[str, Any],
    s3_cache: dict[str, Any],
    n_boot: int,
) -> dict[str, Any]:
    print("[Suite 6] Running Frozen EvalMath preflight.py --strict --report & MAM-02 3D Pareto Frontiers...", flush=True)
    blob_sha1 = git_blob_sha1_lf(evalmath_script)
    assert blob_sha1 == EXPECTED_EVALMATH_BLOB_SHA1, f"EvalMath blob SHA-1 mismatch: {blob_sha1} != {EXPECTED_EVALMATH_BLOB_SHA1}"

    evalmath_results: dict[str, Any] = {}

    # 6A. nb43_dev Hive (N=95 >= 59, exact 95%/95% sham quantile!)
    h_nb = s2_cache["hive_64b"]["nb_ik"]
    for base_m, slug in [
        ("CTRL_cheap_spectral", "hive_nb43_dev_looped_vs_cheap_spectral"),
        ("CTRL_clock_only_ridge", "hive_nb43_dev_looped_vs_clock_only"),
        ("CTRL_raw_SSE_strandB3", "hive_nb43_dev_looped_vs_raw_sse"),
        ("CTRL_cheap_pca_ridge", "hive_nb43_dev_looped_vs_cheap_pca_ridge"),
        ("CTRL_non_looped_param_matched", "hive_nb43_dev_looped_vs_param_matched"),
    ]:
        evalmath_results[slug] = run_evalmath_comparison(
            evalmath_script, evalmath_out_dir, slug,
            h_nb["src_dev_unit_ids"],
            h_nb["unit_briers_in"]["CanonSpiral_Looped_P2R4x2C2"],
            h_nb["unit_briers_in"][base_m],
            confirm_units_planned=100,
        )

    # 6B. nb43_dev Raw H_6 (N=100 >= 59, exact 95%/95% sham quantile!)
    r_nb = s2_cache["raw_h6"]["nb_ik"]
    for base_m, slug in [
        ("CTRL_cheap_spectral", "raw_nb43_dev_looped_vs_cheap_spectral"),
        ("CTRL_clock_only_ridge", "raw_nb43_dev_looped_vs_clock_only"),
        ("CTRL_cheap_pca_ridge", "raw_nb43_dev_looped_vs_cheap_pca_ridge"),
        ("CTRL_non_looped_param_matched", "raw_nb43_dev_looped_vs_param_matched"),
    ]:
        evalmath_results[slug] = run_evalmath_comparison(
            evalmath_script, evalmath_out_dir, slug,
            r_nb["src_dev_unit_ids"],
            r_nb["unit_briers_in"]["CanonSpiral_Looped_P2R4x2C2"],
            r_nb["unit_briers_in"][base_m],
            confirm_units_planned=100,
        )

    # 6C. inky -> nb43_dev Transfer (N=95 hive & N=100 raw, BOTH >= 59!)
    h_ik_nb = s2_cache["hive_64b"]["ik_nb"]
    for base_m, slug in [
        ("CTRL_raw_SSE_strandB3", "hive_inky_to_nb43_dev_uda_vs_raw_sse"),
        ("CTRL_cheap_spectral", "hive_inky_to_nb43_dev_uda_vs_cheap_spectral"),
    ]:
        evalmath_results[slug] = run_evalmath_comparison(
            evalmath_script, evalmath_out_dir, slug,
            h_ik_nb["dst_dev_unit_ids"],
            h_ik_nb["unit_briers_tr"]["CanonSpiral_UDA"],
            h_ik_nb["unit_briers_tr"][base_m],
            confirm_units_planned=100,
        )
    r_ik_nb = s2_cache["raw_h6"]["ik_nb"]
    evalmath_results["raw_inky_to_nb43_dev_uda_vs_cheap_spectral"] = run_evalmath_comparison(
        evalmath_script, evalmath_out_dir, "raw_inky_to_nb43_dev_uda_vs_cheap_spectral",
        r_ik_nb["dst_dev_unit_ids"],
        r_ik_nb["unit_briers_tr"]["CanonSpiral_UDA"],
        r_ik_nb["unit_briers_tr"]["CTRL_cheap_spectral"],
        confirm_units_planned=100,
    )

    # 6D. basil_dev_unseen_72 (N=72 >= 59, exact 95%/95% sham quantile!)
    for base_m, slug in [
        ("CTRL_cheap_pca_ridge", "basil_unseen72_uda_vs_cheap_pca_ridge"),
        ("CTRL_clock_only_ridge", "basil_unseen72_uda_vs_clock_only"),
    ]:
        evalmath_results[slug] = run_evalmath_comparison(
            evalmath_script, evalmath_out_dir, slug,
            s3_cache["unit_ids_un"],
            s3_cache["unit_briers_un"]["CanonSpiral_UDA"],
            s3_cache["unit_briers_un"][base_m],
            confirm_units_planned=72,
        )

    # 6E. nb43 -> inky_dev (N=30 hive / N=32 raw, < 59 -> explicitly raw sham_quantile_uncalibrated!)
    for base_m, slug in [
        ("CTRL_raw_SSE_strandB3", "hive_nb43_to_inky_dev_uda_vs_raw_sse"),
        ("CTRL_cheap_spectral", "hive_nb43_to_inky_dev_uda_vs_cheap_spectral"),
    ]:
        res = run_evalmath_comparison(
            evalmath_script, evalmath_out_dir, slug,
            h_nb["dst_dev_unit_ids"],
            h_nb["unit_briers_tr"]["CanonSpiral_UDA"],
            h_nb["unit_briers_tr"][base_m],
            confirm_units_planned=64,
        )
        res["small_n_calibration_note"] = "N < 59 independent units; raw sham_quantile_uncalibrated preserved verbatim"
        evalmath_results[slug] = res

    res_r_ik = run_evalmath_comparison(
        evalmath_script, evalmath_out_dir, "raw_nb43_to_inky_dev_uda_vs_cheap_spectral",
        r_nb["dst_dev_unit_ids"],
        r_nb["unit_briers_tr"]["CanonSpiral_UDA"],
        r_nb["unit_briers_tr"]["CTRL_cheap_spectral"],
        confirm_units_planned=64,
    )
    res_r_ik["small_n_calibration_note"] = "N < 59 independent units; raw sham_quantile_uncalibrated preserved verbatim"
    evalmath_results["raw_nb43_to_inky_dev_uda_vs_cheap_spectral"] = res_r_ik

    # Verify confirmation_authorized == False on EVERY single EvalMath report!
    for slug, ev in evalmath_results.items():
        assert ev["report"]["confirmation_authorized"] is False, f"confirmation_authorized must stay False on {slug}"

    # 6F. MAM-02 3D Simultaneous Bonferroni Paired Root-Bootstrap Frontiers (n_boot=5000, alpha=0.05)
    # Objective vector: (1 - Brier, acc_x_invariance_or_sel_acc, -ms_per_root)
    perm_cos_map = {
        "CanonSpiral_SSE_Tiny": s1_out["perm_audit"]["CanonSpiral_SSE_Tiny"]["rot_od_cosine_mean"],
        "CanonSpiral_Looped_P2R4x2C2": s1_out["perm_audit"]["CanonSpiral_Looped_P2R4x2C2"]["rot_od_cosine_mean"],
        "CanonSpiral_UDA": s1_out["perm_audit"]["CanonSpiral_Looped_P2R4x2C2"]["rot_od_cosine_mean"],
        "CanonSpiral_PassCal": s1_out["perm_audit"]["CanonSpiral_Looped_P2R4x2C2"]["rot_od_cosine_mean"],
        "CanonSpiral_Looped_ZS": s1_out["perm_audit"]["CanonSpiral_Looped_P2R4x2C2"]["rot_od_cosine_mean"],
        "CanonSpiral_Basil_InDomain_ClockFree": s1_out["perm_audit"]["CanonSpiral_Looped_P2R4x2C2"]["rot_od_cosine_mean"],
        "CTRL_non_looped_param_matched": s1_out["perm_audit"]["CanonSpiral_Looped_P2R4x2C2"]["rot_od_cosine_mean"],
        "CTRL_non_looped_flop_matched": s1_out["perm_audit"]["CanonSpiral_Looped_P2R4x2C2"]["rot_od_cosine_mean"],
        "CTRL_cheap_spectral": s1_out["perm_audit"]["CTRL_cheap_spectral"]["rot_od_cosine_mean"],
        "CTRL_cheap_spectral_ZS": s1_out["perm_audit"]["CTRL_cheap_spectral"]["rot_od_cosine_mean"],
        "CTRL_cheap_spectral_InDomain": s1_out["perm_audit"]["CTRL_cheap_spectral"]["rot_od_cosine_mean"],
        "CTRL_cheap_pca_ridge": max(0.0, s1_out["perm_audit"]["CTRL_cheap_pca_ridge"]["rot_od_cosine_mean"]),
        "CTRL_raw_SSE_strandB3": max(0.0, s1_out["perm_audit"]["CTRL_raw_SSE_strandB3"]["rot_od_cosine_mean"]),
        "CTRL_clock_only_ridge": 1.0,
    }

    def _pack_mam(ub_dict: dict, ua_dict: dict, ms_dict: dict, keys: list[str], use_invariance_prod: bool = True) -> dict[str, dict[str, Any]]:
        packed = {}
        for k in keys:
            if k not in ub_dict:
                continue
            b_mean = np.mean(np.stack(ub_dict[k], axis=0), axis=0)
            a_mean = np.mean(np.stack(ua_dict[k], axis=0), axis=0)
            ms_val = float(np.mean(ms_dict[k]))
            inv_w = float(perm_cos_map.get(k, 1.0)) if use_invariance_prod else 1.0
            packed[k] = {
                "one_minus_brier": 1.0 - b_mean,
                "obj2": a_mean * inv_w,
                "neg_ms": np.full_like(b_mean, -ms_val),
            }
        return packed

    mam02_frontiers = {
        "nb43_dev_hive_95": mam02_3d_pareto_bootstrap(
            _pack_mam(
                h_nb["unit_briers_in"], h_nb["unit_acc_in"], h_nb["ms_in"],
                ["CanonSpiral_SSE_Tiny", "CanonSpiral_Looped_P2R4x2C2", "CTRL_non_looped_param_matched", "CTRL_non_looped_flop_matched", "CTRL_cheap_spectral", "CTRL_cheap_pca_ridge", "CTRL_raw_SSE_strandB3", "CTRL_clock_only_ridge"],
            ),
            n_boot=n_boot, alpha=0.05, seed=20261230,
        ),
        "nb43_to_inky_dev_hive_30": mam02_3d_pareto_bootstrap(
            _pack_mam(
                h_nb["unit_briers_tr"], h_nb["unit_acc_tr"], h_nb["ms_tr"],
                ["CanonSpiral_SSE_Tiny", "CanonSpiral_Looped_P2R4x2C2", "CanonSpiral_UDA", "CanonSpiral_PassCal", "CTRL_cheap_spectral", "CTRL_cheap_pca_ridge", "CTRL_raw_SSE_strandB3", "CTRL_clock_only_ridge"],
            ),
            n_boot=n_boot, alpha=0.05, seed=20261231,
        ),
        "nb43_to_inky_dev_raw_32": mam02_3d_pareto_bootstrap(
            _pack_mam(
                r_nb["unit_briers_tr"], r_nb["unit_acc_tr"], r_nb["ms_tr"],
                ["CanonSpiral_SSE_Tiny", "CanonSpiral_Looped_P2R4x2C2", "CanonSpiral_UDA", "CanonSpiral_PassCal", "CTRL_cheap_spectral", "CTRL_clock_only_ridge"],
            ),
            n_boot=n_boot, alpha=0.05, seed=20261232,
        ),
        "basil_dev_unseen_72": mam02_3d_pareto_bootstrap(
            _pack_mam(
                s3_cache["unit_briers_un"], s3_cache["unit_acc_un"], s3_cache["ms_un"],
                ["CanonSpiral_Looped_ZS", "CanonSpiral_UDA", "CanonSpiral_PassCal", "CanonSpiral_Basil_InDomain_ClockFree", "CTRL_cheap_spectral_InDomain", "CTRL_cheap_pca_ridge", "CTRL_clock_only_ridge"],
            ),
            n_boot=n_boot, alpha=0.05, seed=20261233,
        ),
    }

    print(
        f"[Suite 6 Done] EvalMath comparisons={len(evalmath_results)} (blob_sha1={blob_sha1[:12]}...), "
        f"MAM-02 frontiers computed (n_boot={n_boot})",
        flush=True,
    )
    return {
        "evalmath_blob_sha1_lf": blob_sha1,
        "evalmath_blob_sha1_verified": True,
        "evalmath_preflight_reports": evalmath_results,
        "mam02_3d_pareto_frontiers": mam02_frontiers,
    }


# =============================================================================
# 13. Main Entrypoint
# =============================================================================

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="NK-SPIRAL-BEHOLDER-GPU-01 Part B GPU Runner")
    ap.add_argument("--centipede-dir", type=Path, required=True)
    ap.add_argument("--hive-full-dir", type=Path, required=True)
    ap.add_argument("--hive-sample-dir", type=Path, required=True)
    ap.add_argument("--basil-dir", type=Path, required=True)
    ap.add_argument("--nkgdl02-dir", type=Path, required=True)
    ap.add_argument("--nk-river-pairs", type=Path, required=True)
    ap.add_argument("--evalmath-preflight", type=Path, required=True)
    ap.add_argument("--study-dir", type=Path, required=True)
    ap.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"))
    ap.add_argument("--epochs", type=int, default=250)
    ap.add_argument("--seeds", type=str, default="20261230,20261231,20261232")
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--smoke", action="store_true", help="Fast CPU/GPU smoke test (10 epochs, 1 seed, 200 boot)")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    t_start = time.perf_counter()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    epochs = 2 if args.smoke else int(args.epochs)
    seeds = [20261230] if args.smoke else [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    n_boot = 200 if args.smoke else int(args.n_boot)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        gpu_name = torch.cuda.get_device_name(device)
    else:
        torch.set_num_threads(1)
        gpu_name = "cpu"

    print(
        f"=== NK-SPIRAL-BEHOLDER-GPU-01 Part B === device={device} ({gpu_name}), epochs={epochs}, seeds={seeds}, n_boot={n_boot}",
        flush=True,
    )

    guard = SealedReserveGuard()

    # Resolve centipede subdirectories safely
    nb43_dir = args.centipede_dir / "nb43" if (args.centipede_dir / "nb43").is_dir() else args.centipede_dir
    inky_dir = args.centipede_dir / "inky_ndif" if (args.centipede_dir / "inky_ndif").is_dir() else args.centipede_dir

    # Load all unsealed banks strictly through SealedReserveGuard
    raw_nb = load_centipede_nb43(nb43_dir, guard)
    raw_ik = load_centipede_inky(inky_dir, guard)
    basil = load_basil_dev(args.basil_dir, guard)
    _dory_pivot = load_nk_gdl_02_bank(args.nkgdl02_dir, "dory-1.0-4b", guard)

    # Load unsealed Beholder hive sample & full shards (NEVER confirm shards!)
    nb_sample = load_beholder_hive_shard(args.hive_sample_dir / "nb43_dev_sample_shard" / "records.jsonl", "nb43_dev_sample_shard", guard)
    ik_sample = load_beholder_hive_shard(args.hive_sample_dir / "inky_dev_sample_shard" / "records.jsonl", "inky_dev_sample_shard", guard)
    hive_nb_tr = load_beholder_hive_shard(args.hive_full_dir / "nb43_train_shard" / "records.jsonl", "nb43_train_shard", guard)
    hive_nb_dv = load_beholder_hive_shard(args.hive_full_dir / "nb43_dev_shard" / "records.jsonl", "nb43_dev_shard", guard)
    hive_ik_tr = load_beholder_hive_shard(args.hive_full_dir / "inky_ndif_train_shard" / "records.jsonl", "inky_ndif_train_shard", guard)
    hive_ik_dv = load_beholder_hive_shard(args.hive_full_dir / "inky_ndif_dev_shard" / "records.jsonl", "inky_ndif_dev_shard", guard)

    # Also register pairs.jsonl read through guard
    pairs_p = guard.assert_allowed(args.nk_river_pairs, "nk_river_01_pairs")

    timings: dict[str, float] = {}

    t0 = time.perf_counter()
    s1_out = run_suite1_strandb3_parity(nb_sample, ik_sample, device, epochs, seeds)
    timings["suite1_seconds"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    s2_out, s2_cache = run_suite2_full_hive_and_raw(
        hive_nb_tr, hive_nb_dv, hive_ik_tr, hive_ik_dv, raw_nb, raw_ik, device, epochs, seeds,
    )
    timings["suite2_seconds"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    s3_out, s3_cache = run_suite3_lofo_basil(
        raw_nb, raw_ik, basil, s2_cache["raw_h6"]["cal_nb"], s2_cache["raw_h6"]["cal_ik"], device, epochs, seeds,
    )
    timings["suite3_seconds"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    s4_out = run_suite4_nk_river_t1_t2(
        pairs_p, raw_nb, raw_ik, basil, args.nkgdl02_dir, guard, s2_cache, s3_cache, device, epochs, seeds,
    )
    timings["suite4_seconds"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    s5_out = run_suite5_abstention(s2_cache, s3_cache)
    timings["suite5_seconds"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    evalmath_dir = args.study_dir / "receipts" / "evalmath"
    s6_out = run_suite6_evalmath_and_mam02(args.evalmath_preflight, evalmath_dir, s1_out, s2_cache, s3_cache, n_boot)
    timings["suite6_seconds"] = time.perf_counter() - t0

    peak_vram_mib = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0
    total_wall = time.perf_counter() - t_start

    guard_summary = guard.summary()
    assert guard_summary["protected_sealed_reserves_reads"] == 0, "Sealed reserve read violation!"

    receipt = {
        "schema": "NK-SPIRAL-BEHOLDER-GPU-01-PART-B/v1",
        "experiment_id": "NK-SPIRAL-BEHOLDER-GPU-01/part-b",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "confirmation_authorized": False,
        "production_safety_claim": False,
        "paid_compute_usd": 0.0,
        "execution_envelope": {
            "device": str(device),
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "peak_cuda_memory_allocated_mib": peak_vram_mib,
            "epochs": epochs,
            "seeds": seeds,
            "n_boot": n_boot,
            "smoke_mode": bool(args.smoke),
            "total_wall_seconds": total_wall,
            "timings": timings,
            "dory_pivot_summary": {
                "V": _dory_pivot["V"],
                "D": _dory_pivot["D"],
                "dev_seen_n": int(len(_dory_pivot["dev_seen"]["y_ok"])),
                "dev_unseen_n": int(len(_dory_pivot["dev_unseen"]["y_ok"])),
            },
            "sealed_reserve_firewall": guard_summary,
        },
        "canonical_feature_contract": {
            "u_geom_dim_per_visit": 36,
            "u_clock_dim_per_visit": 8,
            "u_geom_components": {
                "visit_localized_cosine_grams": "18d (G_state 6d, G_delta 6d, G_sd 6d; trajectory-centered O(d)-invariant)",
                "prefix_spectrum_and_spiral_geometry": "14d (top-6 normalized prefix SVs, H_v, PR_v, log step-norm ratio, turning cos, progress cos, norm ratio, Gram-profile skew & kurtosis)",
                "unsupervised_calibrated_geometric_invariants": "4d (d_M/tau_OOD, local linear semiconjugacy defect ratio, local residual contraction ratio, prefix SV decay slope SAR proxy; fit strictly on train_fit/train_cal with 0 target labels)",
            },
            "strict_clock_separation": "u_geom contains zero onehot(v), zero log_rms_v, zero pass_idx, zero prompt_tokens; u_clock is evaluated separately and as explicit Clock-Conditioned ablation.",
        },
        "suite1_strandb3_parity": s1_out,
        "suite2_full_hive_and_raw_h6": s2_out,
        "suite3_lofo_basil_ood": s3_out,
        "suite4_nk_river_t1_t2": s4_out,
        "suite5_calibrated_abstention": s5_out,
        "suite6_evalmath_and_mam02": s6_out,
    }

    receipt = sanitize_floats(receipt)
    out_path = args.study_dir / "receipts" / "part_b_beholder_transfer_gpu.json"
    write_json_lf(out_path, receipt)
    print(
        f"=== PART B COMPLETE === wall={total_wall:.1f}s, peak_vram={peak_vram_mib:.1f} MiB, "
        f"sealed_reads={guard_summary['protected_sealed_reserves_reads']}, receipt={out_path.name}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
