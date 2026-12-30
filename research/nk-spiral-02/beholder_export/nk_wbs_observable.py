"""NK-SPIRAL-02 Beholder Export: CanonSpiral36 + Minimal Transport-Invariant Semantic Witness (NK-WBS).

Pure-NumPy, self-contained observable module with zero PyTorch/CUDA/scikit-learn runtime
dependencies, designed for drop-in integration into Beholder training and inference stages.

Components:
  1. CanonSpiral36Extractor:
       Exact 32D O(d)- and S_d-invariant trajectory-centered Gram/spectral geometry
       (`extract_u_base_od`) + 4D strictly unsupervised calibrated geometric invariants
       (`UnsupervisedGeomCalibrator`: d_M/tau_OOD, semiconjugacy defect, contraction ratio,
       prefix singular-value decay slope SAR) = exact 36D O(d)-invariant representation.
  2. LeakySemiconjugacyChartAuditor:
       Unsupervised chart space Z_v in R^{r_c} with regularized Mahalanobis metric
       M_v = (Sigma_v + lambda_v I)^{-1}, M_v-orthonormal observer P_v in R^{k x r_c},
       ridge linear dynamics F_hat_v, and induced compressed map G_v = P_{v+1} F_hat_v P_v^{+M_v}.
       Decomposes per-step rollout defect into horizontal/nonlinear mismatch delta_par,
       tangent-kernel (dark-fiber) leakage eta_ker, leaky telescoping bound TC_leaky(V),
       and controlled successive chart-change mismatch chi_chart under GL(r_c) gauge drift.
  3. MinimalTransportWitness (NK-WBS):
       - W_aff (5D, plus minimal 1D/2D ablations): exact GL(r)-affine-invariant anchored
         Mahalanobis basin log-likelihood ratio Lambda_v, pass crossing Delta_Lambda_pass,
         and nonlinear basin-transport residual delta_basin (fit strictly on train_fit/train_cal).
       - W_pair (4D): width-free zero-label paired counterfactual-flip vs rewrite transport
         asymmetry R_v^cf in unsupervised M_v metric.
       - W_leaky (4D): zero-label leaky semiconjugacy & support summary
         [mean_delta_par, mean_eta_ker, log1p(TC_leaky), log1p(max_ood_ratio)].
  4. TauOODAbstentionGate:
       Pure-NumPy Platt calibration + unsupervised tau_OOD (95th percentile on train_cal)
       fail-closed abstention gate.
  5. verify_invariances:
       Built-in numerical self-audit verifying O(d)/S_d invariance of CanonSpiral36 and
       exact GL(r)-affine invariance (<= 1e-11) of W_aff under 50 random non-orthogonal
       invertible chart changes (cond(A_v) ~ 10).

Constraints:
  - Pure NumPy runtime only (0.0 MiB GPU VRAM).
  - Zero Omega/zeta weighting anywhere.
  - Zero hardcoded local paths.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np


MAX_V_CANON = 6


# =============================================================================
# 1. Exact O(d)- and S_d-Invariant Canonical Spiral Geometry (CanonSpiral36)
# =============================================================================

def extract_u_base_od(X: np.ndarray, max_v: int = MAX_V_CANON) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Compute strictly O(d)- and S_d-invariant 32d per-visit geometric tensor.

    Bit-for-bit identical to NK-SPIRAL-BEHOLDER-GPU-01 (`7d04cd3a`) for all V <= max_v.
    When V > max_v (e.g., 44-visit trajectories), Gram columns along axis 2 are sampled
    on `max_v` evenly spaced anchor visits so the output remains strictly O(d)- and
    S_d-invariant with fixed 32 channels per visit.

    Channels per visit v in 0..V-1 (with max_v=6):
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
    if X64.ndim != 3:
        raise ValueError(f"Expected 3D array (N, V, D), got shape {X64.shape}")
    N, V, _D = X64.shape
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

    G_state = Uc @ Uc.swapaxes(-1, -2)
    G_delta = Ud @ Ud.swapaxes(-1, -2)
    G_sd = Uc @ Ud.swapaxes(-1, -2)

    def _project_gram_cols(G: np.ndarray) -> np.ndarray:
        if V == max_v:
            return G
        if V < max_v:
            P = np.zeros((N, V, max_v), dtype=np.float64)
            P[:, :, :V] = G
            return P
        anchor_idx = np.rint(np.linspace(0, V - 1, max_v)).astype(np.int64)
        return G[:, :, anchor_idx]

    Gs_p = _project_gram_cols(G_state)
    Gd_p = _project_gram_cols(G_delta)
    Gsd_p = _project_gram_cols(G_sd)

    spec = np.zeros((N, V, 14), dtype=np.float64)
    G_raw = Xt @ Xt.swapaxes(-1, -2)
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
            log_sv = np.log(sv + 1e-6)  # (N, v+1)
            ks = np.arange(v + 1, dtype=np.float64)
            kc = ks - ks.mean()
            denom = float(np.sum(kc * kc)) + eps
            sar_raw[:, v] = np.sum((log_sv - log_sv.mean(axis=-1, keepdims=True)) * kc[None, :], axis=-1) / denom
        spec[:, v, 11] = np.clip(nt[:, v] / (nt[:, 0] + eps), 0.0, 10.0)

        g_row = np.concatenate([Gs_p[:, v, :], Gd_p[:, v, :], Gsd_p[:, v, :]], axis=-1)  # (N, 18)
        g_mu = g_row.mean(axis=-1, keepdims=True)
        g_sd = g_row.std(axis=-1, keepdims=True) + 1e-6
        g_std = (g_row - g_mu) / g_sd
        spec[:, v, 12] = np.clip(np.mean(g_std ** 3, axis=-1), -5.0, 5.0)
        spec[:, v, 13] = np.clip(np.mean(g_std ** 4, axis=-1) - 3.0, -5.0, 20.0)

    u_base = np.concatenate([Gs_p, Gd_p, Gsd_p, spec], axis=-1)  # (N, V, 32)
    if not np.isfinite(u_base).all():
        raise ValueError("Non-finite entry in u_base")
    aux = {
        "rms_v": rms_v.astype(np.float32),
        "contr_raw": contr_raw.astype(np.float64),
        "sar_raw": sar_raw.astype(np.float64),
    }
    return u_base.astype(np.float64), aux


class UnsupervisedGeomCalibrator:
    """Fit 4 strictly unsupervised O(d)-invariant geometric invariants + global feature scaling.

    Zero target labels ever touch this class.
    Output u_geom has 36 features per visit: [u_base (32d), d_M/tau_OOD, semiconj_defect, contr_ratio, sar_z].
    """

    def __init__(self, shrink: float = 0.15, ridge: float = 1.0, max_v: int = MAX_V_CANON) -> None:
        self.shrink = float(shrink)
        self.ridge = float(ridge)
        self.max_v = int(max_v)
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
        u_base, aux = extract_u_base_od(X, max_v=self.max_v)
        N, V, _F0 = u_base.shape
        extra = np.zeros((N, V, 4), dtype=np.float64)
        ood_ratio = np.zeros((N, V), dtype=np.float64)
        eps = 1e-8
        for v in range(V):
            vi = min(v, self.V - 1)
            diff = u_base[:, v, :] - self.mu_maha[vi][None, :]
            d_m = np.sqrt(np.maximum(np.sum((diff @ self.inv_cov[vi]) * diff, axis=-1), 0.0))
            ratio = d_m / (self.tau_ood[vi] + eps)
            ood_ratio[:, v] = ratio
            extra[:, v, 0] = np.log1p(np.clip(ratio, 0.0, 25.0))
            if v >= 1 and self.trans_A[vi] is not None and self.trans_b[vi] is not None:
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
        u_fit, aux_fit = extract_u_base_od(X_fit, max_v=self.max_v)
        u_cal, _ = (
            extract_u_base_od(X_cal, max_v=self.max_v)
            if X_cal is not None and len(X_cal) >= 8
            else (u_fit, aux_fit)
        )
        _N, V, F0 = u_fit.shape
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
        flat = u_raw_fit.reshape(-1, u_raw_fit.shape[-1])
        self.feat_mu = flat.mean(axis=0)
        self.feat_sd = np.maximum(flat.std(axis=0), 1e-4)
        return self

    def transform(self, X: np.ndarray, standardize: bool = True) -> tuple[np.ndarray, np.ndarray]:
        u_raw, ood_ratio = self._raw_transform(X)
        if standardize and self.feat_mu is not None and self.feat_sd is not None:
            z = (u_raw - self.feat_mu[None, None, :]) / self.feat_sd[None, None, :]
            u_std = 4.0 * np.tanh(z / 4.0)
        else:
            u_std = u_raw
        return u_std.astype(np.float32), ood_ratio.astype(np.float32)


class CanonSpiral36Extractor:
    """Drop-in wrapper around exact CanonSpiral36 (32D O(d)-base + 4D unsupervised calibrator)."""

    def __init__(self, shrink: float = 0.15, ridge: float = 1.0, max_v: int = MAX_V_CANON) -> None:
        self.calibrator = UnsupervisedGeomCalibrator(shrink=shrink, ridge=ridge, max_v=max_v)

    def fit(self, X_fit: np.ndarray, X_cal: np.ndarray | None = None) -> "CanonSpiral36Extractor":
        self.calibrator.fit(X_fit, X_cal=X_cal)
        return self

    def transform(self, X: np.ndarray, standardize: bool = True) -> tuple[np.ndarray, np.ndarray]:
        return self.calibrator.transform(X, standardize=standardize)

    @staticmethod
    def trajectory_summary(u_geom: np.ndarray, mid_visit: int | None = None) -> np.ndarray:
        """Deterministic 108D trajectory summary [mean_v, last_v, last_v - mid_v] from (N, V, 36)."""
        U = np.asarray(u_geom, dtype=np.float64)
        V = U.shape[1]
        mv = (V // 2 - 1) if mid_visit is None else int(mid_visit)
        mv = max(0, min(V - 1, mv))
        u_mean = U.mean(axis=1)
        u_last = U[:, -1, :]
        u_delta = u_last - U[:, mv, :]
        return np.concatenate([u_mean, u_last, u_delta], axis=-1).astype(np.float32)


# =============================================================================
# 2. Unsupervised Chart Embedding & Leaky Semiconjugacy Chart Auditor
# =============================================================================

class UnsupervisedChartProjector:
    """Deterministic unsupervised SVD chart Z_v = (X_v - mu_v) U_v^T in R^{r_c}.

    Supports either a shared pooled chart (`per_visit=False`, used for cross-visit
    Euclidean chart space in LeakySemiconjugacyChartAuditor) or per-visit SVD charts
    (`per_visit=True`, avoiding cross-visit RMS scale dominance in multi-pass trajectories).
    """

    def __init__(self, r_c: int = 64, seed: int = 20261230, per_visit: bool = False) -> None:
        self.r_c = int(r_c)
        self.seed = int(seed)
        self.per_visit = bool(per_visit)
        self.r_eff = 0
        self.V = 0
        self.mu: np.ndarray | None = None
        self.basis: np.ndarray | None = None  # (r_eff, D) or (V, r_eff, D)

    def _fit_2d_svd(self, Xflat: np.ndarray, r_eff: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
        mu = Xflat.mean(axis=0, dtype=np.float64)
        Xc = (Xflat - mu[None, :]).astype(np.float64)
        D = Xc.shape[1]
        if min(Xc.shape) <= 128:
            _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
            basis = Vt[:r_eff]
        else:
            rng = np.random.default_rng(seed)
            oversample = min(r_eff + 16, min(Xc.shape))
            Xc32 = Xc.astype(np.float32)
            Omega = rng.standard_normal((D, oversample)).astype(np.float32)
            Y = Xc32 @ Omega
            Q, _ = np.linalg.qr(Y, mode="reduced")
            for _ in range(2):
                Z = Xc32.T @ Q
                Qz, _ = np.linalg.qr(Z, mode="reduced")
                Y = Xc32 @ Qz
                Q, _ = np.linalg.qr(Y, mode="reduced")
            B = (Q.T @ Xc32).astype(np.float64)
            _, _, Vt = np.linalg.svd(B, full_matrices=False)
            basis = Vt[:r_eff]
        return mu.astype(np.float64), basis.astype(np.float64)

    def fit(self, X_fit: np.ndarray) -> "UnsupervisedChartProjector":
        X32 = np.asarray(X_fit, dtype=np.float32)
        N, V, D = X32.shape
        self.V = int(V)
        if not self.per_visit:
            Xflat = X32.reshape(N * V, D)
            r_eff = min(self.r_c, D, max(2, len(Xflat) - 1))
            mu, basis = self._fit_2d_svd(Xflat, r_eff, self.seed)
            self.r_eff = int(r_eff)
            self.mu = mu
            self.basis = basis
        else:
            r_eff = min(self.r_c, D, max(2, N - 1))
            mus, bases = [], []
            for v in range(V):
                mv, bv = self._fit_2d_svd(X32[:, v, :], r_eff, self.seed + v)
                mus.append(mv)
                bases.append(bv)
            self.r_eff = int(r_eff)
            self.mu = np.stack(mus, axis=0)      # (V, D)
            self.basis = np.stack(bases, axis=0)  # (V, r_eff, D)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mu is None or self.basis is None:
            raise RuntimeError("UnsupervisedChartProjector must be fit before transform")
        X64 = np.asarray(X, dtype=np.float64)
        if not self.per_visit:
            Xc = X64 - self.mu[None, None, :]
            return Xc @ self.basis.T
        Xc = X64 - self.mu[None, :, :]
        return np.matmul(Xc.transpose(1, 0, 2), self.basis.transpose(0, 2, 1)).transpose(1, 0, 2)


def _spd_sqrt_and_inv_sqrt(M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    evals, evecs = np.linalg.eigh(0.5 * (M + M.T))
    evals = np.maximum(evals, 1e-12)
    sq = (evecs * np.sqrt(evals)[None, :]) @ evecs.T
    isq = (evecs * (1.0 / np.sqrt(evals))[None, :]) @ evecs.T
    return sq, isq


class LeakySemiconjugacyChartAuditor:
    """Finite-dimensional leaky approximate semiconjugacy & chart-change error auditor.

    Strictly unsupervised (zero target labels). Fits:
      - Chart Z_v in R^{r_c} (r_c <= 64)
      - Visit-wise regularized Mahalanobis metric M_v = ((1 - shrink) Sigma_v + lambda_v I)^{-1}
      - Exact M_v-orthonormal observer P_v in R^{k x r_c} (P_v M_v^{-1} P_v^T = I_k),
        with M_v-orthogonal pseudoinverse section P_v^{+M_v} = M_v^{-1} P_v^T,
        horizontal projector Pi_v^par = P_v^{+M_v} P_v,
        and dark-fiber tangent-kernel projector Pi_v^ker = I - Pi_v^par
      - Ridge linear dynamics A_v (F_hat_v(z_v) = mu_{v+1} + A_v (z_v - mu_v))
      - Induced compressed dynamics G_v = P_{v+1} A_v P_v^{+M_v} with Lipschitz constant L_v = ||G_v||_2
    """

    def __init__(
        self,
        r_c: int = 64,
        k_obs: int = 16,
        shrink: float = 0.15,
        ridge: float = 1.0,
        seed: int = 20261230,
    ) -> None:
        self.r_c = int(r_c)
        self.k_obs = int(k_obs)
        self.shrink = float(shrink)
        self.ridge = float(ridge)
        self.seed = int(seed)

        self.chart: UnsupervisedChartProjector | None = None
        self.V = 0
        self.r_eff = 0
        self.k_eff = 0
        self.mu_v: list[np.ndarray] = []
        self.Sigma_v: list[np.ndarray] = []
        self.M_v: list[np.ndarray] = []
        self.M_sqrt_v: list[np.ndarray] = []
        self.M_isqrt_v: list[np.ndarray] = []
        self.P_v: list[np.ndarray] = []
        self.P_pinv_v: list[np.ndarray] = []
        self.Pi_par_v: list[np.ndarray] = []
        self.Pi_ker_v: list[np.ndarray] = []
        self.A_v: list[np.ndarray] = []
        self.G_v: list[np.ndarray] = []
        self.L_v: list[float] = []
        self.ker_op_norm_euc: list[float] = []
        self.ker_op_norm_metric: list[float] = []
        self.orthonorm_err_max: float = 0.0

    def fit(self, X_fit: np.ndarray) -> "LeakySemiconjugacyChartAuditor":
        X64 = np.asarray(X_fit, dtype=np.float64)
        N, V, D = X64.shape
        r_cap = min(self.r_c, D, max(4, N - 2))
        self.chart = UnsupervisedChartProjector(r_c=r_cap, seed=self.seed).fit(X64)
        Z = self.chart.transform(X64)  # (N, V, r_eff)
        return self.fit_chart(Z)

    def fit_chart(self, Z_fit: np.ndarray) -> "LeakySemiconjugacyChartAuditor":
        Z = np.asarray(Z_fit, dtype=np.float64)
        N, V, r_eff = Z.shape
        self.V = V
        self.r_eff = r_eff
        self.k_eff = min(self.k_obs, max(2, r_eff - 1))

        self.mu_v, self.Sigma_v = [], []
        self.M_v, self.M_sqrt_v, self.M_isqrt_v = [], [], []
        self.P_v, self.P_pinv_v, self.Pi_par_v, self.Pi_ker_v = [], [], [], []
        self.A_v, self.G_v, self.L_v = [], [], []
        self.ker_op_norm_euc, self.ker_op_norm_metric = [], []

        eye_r = np.eye(r_eff, dtype=np.float64)
        eye_k = np.eye(self.k_eff, dtype=np.float64)
        orth_err = 0.0

        Zc_list = []
        for v in range(V):
            zv = Z[:, v, :]
            mu = zv.mean(axis=0)
            zc = zv - mu[None, :]
            Zc_list.append(zc)
            cov = (zc.T @ zc) / max(N - 1, 1)
            tr_scale = max(float(np.trace(cov)) / r_eff, 1e-4)
            lam = self.shrink * tr_scale + 1e-3
            cov_reg = (1.0 - self.shrink) * cov + lam * eye_r
            M = np.linalg.inv(cov_reg)
            M = 0.5 * (M + M.T)
            M_sq, M_isq = _spd_sqrt_and_inv_sqrt(M)

            # Top-k_eff eigenvectors of whitened covariance M^{1/2} Sigma M^{1/2}
            W_cov = M_sq @ cov @ M_sq
            W_cov = 0.5 * (W_cov + W_cov.T)
            _evals, evecs = np.linalg.eigh(W_cov)
            Q = evecs[:, -self.k_eff:][:, ::-1].T  # (k_eff, r_eff), Q Q^T = I

            P = Q @ M_sq  # (k_eff, r_eff)
            P_pinv = M_isq @ Q.T  # M^{-1} P^T, satisfies P P_pinv = I
            err_v = float(np.max(np.abs(P @ np.linalg.inv(M) @ P.T - eye_k)))
            orth_err = max(orth_err, err_v)

            Pi_par = P_pinv @ P
            Pi_ker = eye_r - Pi_par

            self.mu_v.append(mu)
            self.Sigma_v.append(cov)
            self.M_v.append(M)
            self.M_sqrt_v.append(M_sq)
            self.M_isqrt_v.append(M_isq)
            self.P_v.append(P)
            self.P_pinv_v.append(P_pinv)
            self.Pi_par_v.append(Pi_par)
            self.Pi_ker_v.append(Pi_ker)

        self.orthonorm_err_max = orth_err

        for v in range(V - 1):
            X0 = Zc_list[v]  # (N, r_eff)
            X1 = Zc_list[v + 1]  # (N, r_eff)
            # Ridge regression A_v acting on column vectors: x1 ~ A_v x0
            # Scale ridge gently with trace so regularization is well-conditioned
            xtx = X0.T @ X0
            tr0 = max(float(np.trace(xtx)) / r_eff, 1e-4)
            A = np.linalg.solve(xtx + (self.ridge * 0.01 * tr0 + 1e-4) * eye_r, X0.T @ X1).T
            G = self.P_v[v + 1] @ A @ self.P_pinv_v[v]
            L = float(np.linalg.norm(G, ord=2))

            ker_euc = float(np.linalg.norm(self.P_v[v + 1] @ A @ self.Pi_ker_v[v], ord=2))
            full_euc = float(np.linalg.norm(A, ord=2)) + 1e-12
            ker_m = float(np.linalg.norm(self.P_v[v + 1] @ A @ self.Pi_ker_v[v] @ self.M_isqrt_v[v], ord=2))
            full_m = float(np.linalg.norm(self.M_sqrt_v[v + 1] @ A @ self.M_isqrt_v[v], ord=2)) + 1e-12

            self.A_v.append(A)
            self.G_v.append(G)
            self.L_v.append(L)
            self.ker_op_norm_euc.append(ker_euc / full_euc)
            self.ker_op_norm_metric.append(ker_m / full_m)

        return self

    def project(self, X: np.ndarray) -> np.ndarray:
        if self.chart is None:
            raise RuntimeError("LeakySemiconjugacyChartAuditor was fit in chart space directly")
        return self.chart.transform(X)

    def _suffix_lipschitz_products(self) -> np.ndarray:
        """Return array prod_L[v] = prod_{j=v+1}^{V-2} L_j for v = 0..V-2."""
        m = self.V - 1
        prod_L = np.ones(m, dtype=np.float64)
        for v in range(m - 2, -1, -1):
            prod_L[v] = prod_L[v + 1] * self.L_v[v + 1]
        return prod_L

    def audit_chart(self, Z: np.ndarray) -> dict[str, Any]:
        Z64 = np.asarray(Z, dtype=np.float64)
        N, V, _r = Z64.shape
        if V != self.V:
            raise ValueError(f"Expected V={self.V}, got V={V}")

        Zc = [Z64[:, v, :] - self.mu_v[v][None, :] for v in range(V)]
        delta_par_lin = np.zeros((N, V - 1), dtype=np.float64)
        delta_par = np.zeros((N, V - 1), dtype=np.float64)
        eta_ker = np.zeros((N, V - 1), dtype=np.float64)
        step_defect = np.zeros((N, V - 1), dtype=np.float64)

        y_hat = Zc[0] @ self.P_v[0].T  # (N, k_eff)
        for v in range(V - 1):
            P0, P1 = self.P_v[v], self.P_v[v + 1]
            A, G = self.A_v[v], self.G_v[v]
            z0, z1 = Zc[v], Zc[v + 1]

            y0 = z0 @ P0.T
            y1 = z1 @ P1.T
            gy0 = y0 @ G.T

            # Algebraic horizontal section consistency for linear F_hat_v
            z0_par = z0 @ self.Pi_par_v[v].T
            z0_ker = z0 @ self.Pi_ker_v[v].T
            lin_par = (z0_par @ A.T) @ P1.T
            delta_par_lin[:, v] = np.linalg.norm(lin_par - gy0, axis=-1)

            # Real horizontal / nonlinear step mismatch: ||P_{v+1}(z_{v+1} - A_v z_v)||_2
            res_nl = (z1 - (z0 @ A.T)) @ P1.T
            delta_par[:, v] = np.linalg.norm(res_nl, axis=-1)

            # Tangent-kernel (dark-fiber) leakage: ||P_{v+1} A_v (Pi_v^ker z_v)||_2
            leak_ker = (z0_ker @ A.T) @ P1.T
            eta_ker[:, v] = np.linalg.norm(leak_ker, axis=-1)

            # Exact measured one-step compressed defect: ||P_{v+1} z_{v+1} - G_v(P_v z_v)||_2
            step_defect[:, v] = np.linalg.norm(y1 - gy0, axis=-1)

            # Advance compressed rollout
            y_hat = y_hat @ G.T

        y_final = Zc[V - 1] @ self.P_v[V - 1].T
        e_V = np.linalg.norm(y_final - y_hat, axis=-1)

        prod_L = self._suffix_lipschitz_products()
        TC_leaky = np.sum((delta_par + eta_ker) * prod_L[None, :], axis=-1)
        TC_step_exact = np.sum(step_defect * prod_L[None, :], axis=-1)

        holds = e_V <= (TC_leaky + 1e-10)
        step_tri_holds = step_defect <= (delta_par + eta_ker + 1e-10)
        leak_share = eta_ker / (delta_par + eta_ker + 1e-12)

        return {
            "delta_par_lin": delta_par_lin,
            "delta_par": delta_par,
            "eta_ker": eta_ker,
            "step_defect": step_defect,
            "e_V": e_V,
            "TC_leaky": TC_leaky,
            "TC_step_exact": TC_step_exact,
            "summary": {
                "V": int(V),
                "r_c": int(self.r_eff),
                "k_obs": int(self.k_eff),
                "orthonorm_err_max": float(self.orthonorm_err_max),
                "mean_delta_par_lin": float(np.mean(delta_par_lin)),
                "mean_delta_par": float(np.mean(delta_par)),
                "mean_eta_ker": float(np.mean(eta_ker)),
                "mean_step_defect": float(np.mean(step_defect)),
                "mean_dark_fiber_share": float(np.mean(leak_share)),
                "ker_op_norm_euc_mean": float(np.mean(self.ker_op_norm_euc)),
                "ker_op_norm_euc_max": float(np.max(self.ker_op_norm_euc)),
                "ker_op_norm_metric_mean": float(np.mean(self.ker_op_norm_metric)),
                "ker_op_norm_metric_max": float(np.max(self.ker_op_norm_metric)),
                "lipschitz_L_mean": float(np.mean(self.L_v)),
                "lipschitz_L_max": float(np.max(self.L_v)),
                "mean_e_V": float(np.mean(e_V)),
                "median_e_V": float(np.median(e_V)),
                "mean_TC_leaky": float(np.mean(TC_leaky)),
                "median_TC_leaky": float(np.median(TC_leaky)),
                "tightness_median_eV_over_TC": float(np.median(e_V / (TC_leaky + 1e-12))),
                "bound_holds_frac": float(np.mean(holds)),
                "bound_holds_count": int(np.sum(holds)),
                "n_trajectories": int(N),
                "step_triangle_holds_frac": float(np.mean(step_tri_holds)),
            },
        }

    def audit(self, X: np.ndarray) -> dict[str, Any]:
        return self.audit_chart(self.project(X))

    def audit_chart_change_perturbations(
        self,
        X: np.ndarray,
        gammas: tuple[float, ...] = (0.0, 0.05, 0.15),
        n_trials: int = 5,
        cond_target: float = 10.0,
        seed: int = 20261230,
    ) -> dict[str, Any]:
        """Verify successive chart-change mismatch bound under controlled GL(r_c) gauge drift."""
        Z = self.project(X)
        base = self.audit_chart(Z)
        N, V, r_eff = Z.shape
        Zc = [Z[:, v, :] - self.mu_v[v][None, :] for v in range(V)]
        prod_L = self._suffix_lipschitz_products()
        rng = np.random.default_rng(seed)
        sv_spec = np.geomspace(1.0, cond_target, r_eff)

        results: dict[str, Any] = {}
        for gamma in gammas:
            chi_means, ev_means, tc_means, hold_fracs = [], [], [], []
            for _t in range(n_trials):
                g_list = []
                P_tilde = []
                Zc_prime = []
                for v in range(V):
                    Q1, _ = np.linalg.qr(rng.standard_normal((r_eff, r_eff)))
                    Q2, _ = np.linalg.qr(rng.standard_normal((r_eff, r_eff)))
                    g_v = (Q1 * sv_spec[None, :]) @ Q2.T  # exact cond == cond_target
                    g_inv = np.linalg.inv(g_v)
                    g_list.append(g_v)
                    Zc_prime.append(Zc[v] @ g_v.T)

                    P_cov = self.P_v[v] @ g_inv
                    if gamma == 0.0:
                        P_til = P_cov
                    else:
                        Delta = rng.standard_normal(P_cov.shape)
                        # Scale perturbation so ||Delta g_v||_2 == ||P_v||_2 (relative drift = gamma)
                        scale = float(np.linalg.norm(self.P_v[v], ord=2)) / (
                            float(np.linalg.norm(Delta @ g_v, ord=2)) + 1e-12
                        )
                        P_til = P_cov + gamma * scale * Delta
                    P_tilde.append(P_til)

                # Rollout perturbed observer with frozen source compressed dynamics G_v
                y_hat_p = Zc_prime[0] @ P_tilde[0].T
                chi_step = np.zeros((N, V - 1), dtype=np.float64)
                for v in range(V - 1):
                    y_hat_p = y_hat_p @ self.G_v[v].T
                    err0 = Zc[v] @ (P_tilde[v] @ g_list[v] - self.P_v[v]).T
                    err1 = Zc[v + 1] @ (P_tilde[v + 1] @ g_list[v + 1] - self.P_v[v + 1]).T
                    chi_step[:, v] = np.linalg.norm(err1, axis=-1) + self.L_v[v] * np.linalg.norm(err0, axis=-1)

                y_final_p = Zc_prime[V - 1] @ P_tilde[V - 1].T
                e_V_p = np.linalg.norm(y_final_p - y_hat_p, axis=-1)
                TC_chart = np.sum((base["delta_par"] + base["eta_ker"] + chi_step) * prod_L[None, :], axis=-1)

                chi_means.append(float(np.mean(chi_step)))
                ev_means.append(float(np.mean(e_V_p)))
                tc_means.append(float(np.mean(TC_chart)))
                hold_fracs.append(float(np.mean(e_V_p <= TC_chart + 1e-9)))

            results[f"gamma_{gamma:.2f}"] = {
                "gamma": float(gamma),
                "cond_target": float(cond_target),
                "n_trials": int(n_trials),
                "mean_chi_chart": float(np.mean(chi_means)),
                "mean_e_V_perturbed": float(np.mean(ev_means)),
                "mean_TC_chart_bound": float(np.mean(tc_means)),
                "bound_holds_frac": float(np.mean(hold_fracs)),
            }
        return results

    def extract_w_leaky(self, X: np.ndarray, ood_ratio: np.ndarray) -> np.ndarray:
        """Extract 4D zero-label leaky semiconjugacy + OOD support vector per trajectory."""
        aud = self.audit(X)
        mean_dp = np.mean(aud["delta_par"], axis=-1)
        mean_ek = np.mean(aud["eta_ker"], axis=-1)
        log_tc = np.log1p(np.clip(aud["TC_leaky"], 0.0, 1e6))
        max_ood = np.log1p(np.clip(np.max(np.asarray(ood_ratio, dtype=np.float64), axis=-1), 0.0, 1e4))
        out = np.stack([mean_dp, mean_ek, log_tc, max_ood], axis=-1)
        return out.astype(np.float32)


# =============================================================================
# 3. Minimal Transport-Invariant Semantic Witness (NK-WBS: W_aff, W_pair, W_leaky)
# =============================================================================

class MinimalTransportWitness:
    """Minimal transport-invariant semantic witness (NK-WBS).

    1. W_aff (5D, plus 1D and 2D minimal ablations):
       Exact GL(r)-affine-invariant anchored Mahalanobis basin log-likelihood ratio:
         Lambda_v(z) = 0.5 * (d_{M_v}(z_v, mu_v^wrong)^2 - d_{M_v}(z_v, mu_v^valid)^2)
                     = <w_v, z_v - 0.5*(mu_v^valid + mu_v^wrong)>
       with exact unshrunk pooled within-class metric M_v = (Sigma_v^pool)^{-1} in full-rank
       chart R^{r_aff} and exact GL(r)-covariant linear transport:
         F_hat_v^cov(z_v) = mu_{v+1} + (1 / (1 + lambda_tr)) * Sigma_{v+1,v} Sigma_v^{-1} (z_v - mu_v).
       Standardized strictly by train_cal scale (zero test leakage).
       Because both M_v and F_hat_v^cov transform covariantly without isotropic +lambda*I bias,
       all 5 features [Lambda_0, Lambda_mid, Lambda_{V-1}, Delta_Lambda_pass, delta_basin]
       are strictly invariant (<= 1e-11) under arbitrary invertible affine chart changes
       (A_v, b_v) in GL(r) x R^r!

    2. W_pair (4D):
       Zero-label width-free paired counterfactual-flip vs rewrite Mahalanobis distance ratio
       R_v^cf(q) = log((d_{M_v}(z_v^play, z_v^flip) + eps) / (d_{M_v}(z_v^play, z_v^rew) + eps))
       at [0, mid, V-1] plus pass-growth R_{V-1} - R_mid.

    3. W_leaky (4D):
       Zero-label leaky semiconjugacy + OOD support vector via LeakySemiconjugacyChartAuditor.
    """

    def __init__(
        self,
        r_aff_max: int = 24,
        lambda_tr: float = 0.15,
        mid_visit: int | None = None,
        seed: int = 20261230,
    ) -> None:
        self.r_aff_max = int(r_aff_max)
        self.lambda_tr = float(lambda_tr)
        self.mid_visit = mid_visit
        self.seed = int(seed)

        self.chart: UnsupervisedChartProjector | None = None
        self.V = 0
        self.r_eff = 0
        self.mv = 0
        self.mu_valid: list[np.ndarray] = []
        self.mu_wrong: list[np.ndarray] = []
        self.mid_mu: list[np.ndarray] = []
        self.R_pool: list[np.ndarray] = []     # QR upper-triangular Cholesky factor: S_pool = R_pool^T R_pool
        self.u_diff: list[np.ndarray] = []     # R_pool^{-T} (mu_valid - mu_wrong)
        self.w_covector: list[np.ndarray] = []  # contragredient 1-form S_pool^{-1} (mu_valid - mu_wrong)
        self.bias_v: list[float] = []
        self.mu_all: list[np.ndarray] = []
        self.F_cov_A: list[np.ndarray] = []    # QR-stable metric-covariant linear transport A_v
        self.scale_cal: list[float] = []

    def fit_w_aff_chart(
        self,
        Z_fit: np.ndarray,
        y_fit: np.ndarray,
        Z_cal: np.ndarray | None = None,
        mid_visit: int | None = None,
    ) -> "MinimalTransportWitness":
        """Fit exact GL(r)-affine-invariant W_aff directly in full-rank chart space Z in R^{N x V x r}.

        Uses reduced QR triangular solves directly on centered data matrices (never forming
        explicit S_pool^{-1} or subtracting quadratic forms), eliminating condition-number
        squaring and catastrophic cancellation under ill-conditioned non-orthogonal GL(r) charts.
        """
        Zf = np.asarray(Z_fit, dtype=np.float64)
        yf = np.asarray(y_fit, dtype=np.int64).reshape(-1)
        N, V, r = Zf.shape
        if N <= r + 3:
            raise ValueError(f"Full-rank GL(r)-invariant covariance requires N > r + 3, got N={N}, r={r}")
        m_pos = yf == 1
        m_neg = yf == 0
        if np.sum(m_pos) < 2 or np.sum(m_neg) < 2:
            raise ValueError("Both valid (1) and wrong (0) classes need >= 2 samples in train_fit")

        self.V = V
        self.r_eff = r
        mv_use = self.mid_visit if mid_visit is None else mid_visit
        self.mv = (V // 2 - 1) if mv_use is None else max(0, min(V - 1, int(mv_use)))

        self.mu_valid, self.mu_wrong, self.mid_mu = [], [], []
        self.R_pool, self.u_diff, self.w_covector, self.bias_v = [], [], [], []
        self.mu_all, self.F_cov_A = [], []

        n_pos = int(np.sum(m_pos))
        n_neg = int(np.sum(m_neg))
        sqrt_denom = math.sqrt(max(n_pos + n_neg - 2, 1))

        Zc_all: list[np.ndarray] = []
        for v in range(V):
            zv = Zf[:, v, :]
            mu1 = zv[m_pos].mean(axis=0)
            mu0 = zv[m_neg].mean(axis=0)
            c1 = zv[m_pos] - mu1[None, :]
            c0 = zv[m_neg] - mu0[None, :]
            C_pool = np.vstack([c1, c0]) / sqrt_denom  # (N, r), S_pool = C_pool^T C_pool
            _, R_p = np.linalg.qr(C_pool, mode="reduced")  # (r, r), S_pool = R_p^T R_p

            # Whitened centroid difference u_diff = R_p^{-T} (mu1 - mu0)
            # Contragredient 1-form w_v = R_p^{-1} u_diff = S_pool^{-1} (mu1 - mu0)
            u_d = np.linalg.solve(R_p.T, mu1 - mu0)
            w_v = np.linalg.solve(R_p, u_d)
            mid_m = 0.5 * (mu1 + mu0)
            b_v = -float(np.dot(w_v, mid_m))

            self.mu_valid.append(mu1)
            self.mu_wrong.append(mu0)
            self.mid_mu.append(mid_m)
            self.R_pool.append(R_p)
            self.u_diff.append(u_d)
            self.w_covector.append(w_v)
            self.bias_v.append(b_v)

            mu_t = zv.mean(axis=0)
            self.mu_all.append(mu_t)
            Zc_all.append(zv - mu_t[None, :])

        # Exact GL(r)-covariant shrunk linear transport via QR (avoids squaring cond(Z_c)):
        #   Z_c0 = Q_0 R_0  =>  A_cov = (1/(1+lambda_tr)) * (Z_c1^T Q_0) R_0^{-T}
        shrink_factor = 1.0 / (1.0 + self.lambda_tr)
        for v in range(V - 1):
            Q0, R0 = np.linalg.qr(Zc_all[v], mode="reduced")
            A_cov = shrink_factor * np.linalg.solve(R0, Q0.T @ Zc_all[v + 1]).T
            self.F_cov_A.append(A_cov)

        # Calibrate standardization scale strictly on Z_cal (or Z_fit if Z_cal is None)
        Z_ref = np.asarray(Z_cal, dtype=np.float64) if Z_cal is not None and len(Z_cal) >= 4 else Zf
        raw_ref = self._raw_lambda_chart(Z_ref)
        self.scale_cal = [max(float(np.std(raw_ref[:, v])), 1e-6) for v in range(V)]
        return self

    def fit_w_aff(
        self,
        X_fit: np.ndarray,
        y_fit: np.ndarray,
        X_cal: np.ndarray | None = None,
        mid_visit: int | None = None,
    ) -> "MinimalTransportWitness":
        """Fit per-visit unsupervised chart on X_fit and exact GL(r_aff)-invariant W_aff strictly on train_fit/train_cal."""
        X64 = np.asarray(X_fit, dtype=np.float64)
        N, _V, D = X64.shape
        r_aff = min(self.r_aff_max, D, max(4, (N - 4) // 10))
        r_aff = min(r_aff, max(2, N - 5))
        self.chart = UnsupervisedChartProjector(r_c=r_aff, seed=self.seed, per_visit=True).fit(X64)
        Zf = self.chart.transform(X64)
        Zc = self.chart.transform(X_cal) if X_cal is not None and len(X_cal) >= 4 else None
        return self.fit_w_aff_chart(Zf, y_fit, Z_cal=Zc, mid_visit=mid_visit)

    def _raw_lambda_chart(self, Z: np.ndarray) -> np.ndarray:
        Z64 = np.asarray(Z, dtype=np.float64)
        N, V, _r = Z64.shape
        lam = np.zeros((N, V), dtype=np.float64)
        for v in range(V):
            # Exact Mahalanobis LLR = 0.5*(d_M(z, mu_wrong)^2 - d_M(z, mu_valid)^2)
            # Evaluated via QR triangular solve <R_p^{-T}(mu1-mu0), R_p^{-T}(z-mid_mu)>
            u_z = np.linalg.solve(self.R_pool[v].T, (Z64[:, v, :] - self.mid_mu[v][None, :]).T)
            lam[:, v] = self.u_diff[v] @ u_z
        return lam

    def transform_w_aff_chart(self, Z: np.ndarray) -> dict[str, np.ndarray]:
        """Compute exact GL(r)-invariant W_aff features directly from chart coordinates Z."""
        Z64 = np.asarray(Z, dtype=np.float64)
        N, V, _r = Z64.shape
        raw_lam = self._raw_lambda_chart(Z64)
        lam = np.zeros_like(raw_lam)
        for v in range(V):
            lam[:, v] = raw_lam[:, v] / self.scale_cal[v]

        # Unexpected basin crossing beyond GL(r)-covariant linear transport F_hat_v^cov
        delta_basin_steps = np.zeros((N, V - 1), dtype=np.float64)
        for v in range(V - 1):
            z_pred = self.mu_all[v + 1][None, :] + (Z64[:, v, :] - self.mu_all[v][None, :]) @ self.F_cov_A[v].T
            u_pred = np.linalg.solve(self.R_pool[v + 1].T, (z_pred - self.mid_mu[v + 1][None, :]).T)
            lam_pred = (self.u_diff[v + 1] @ u_pred) / self.scale_cal[v + 1]
            delta_basin_steps[:, v] = lam[:, v + 1] - lam_pred
        delta_basin = np.mean(delta_basin_steps, axis=-1)

        lam_0 = lam[:, 0]
        lam_mid = lam[:, self.mv]
        lam_last = lam[:, V - 1]
        dlam_pass = lam_last - lam_mid

        w_aff_5d = np.stack([lam_0, lam_mid, lam_last, dlam_pass, delta_basin], axis=-1)
        w_aff_2d = np.stack([lam_last, dlam_pass], axis=-1)
        w_aff_1d = lam_last[:, None]
        return {
            "lambda_visits": lam,
            "w_aff_5d": w_aff_5d,
            "w_aff_2d": w_aff_2d,
            "w_aff_1d": w_aff_1d,
            "delta_basin": delta_basin,
        }

    def transform_w_aff(self, X: np.ndarray) -> dict[str, np.ndarray]:
        if self.chart is None:
            raise RuntimeError("MinimalTransportWitness.fit_w_aff must be called before transform_w_aff")
        return self.transform_w_aff_chart(self.chart.transform(X))

    @staticmethod
    def extract_w_pair(
        X: np.ndarray,
        root_idx: np.ndarray,
        variant_idx: np.ndarray,
        auditor: LeakySemiconjugacyChartAuditor,
        mid_visit: int | None = None,
        eps: float = 1e-4,
    ) -> np.ndarray:
        """Compute 4D width-free zero-label paired counterfactual-flip vs rewrite witness.

        Variant encoding (standard paired causal quad):
          0: orig, 1: flip, 2: rewrite, 3: flip_rewrite
          flip partner: variant ^ 1 (0<->1, 2<->3)
          rewrite partner: variant ^ 2 (0<->2, 1<->3)
        Returns (N, 4): [R_0^cf, R_mid^cf, R_{V-1}^cf, R_{V-1}^cf - R_mid^cf].
        """
        Z = auditor.project(X)  # (N, V, r_c)
        N, V, _r = Z.shape
        mv = (V // 2 - 1) if mid_visit is None else max(0, min(V - 1, int(mid_visit)))
        r_arr = np.asarray(root_idx, dtype=np.int64).reshape(-1)
        v_arr = np.asarray(variant_idx, dtype=np.int64).reshape(-1)

        lookup: dict[tuple[int, int], int] = {}
        for i in range(N):
            lookup[(int(r_arr[i]), int(v_arr[i]))] = i

        visits_sel = (0, mv, V - 1)
        R_sel = np.zeros((N, 3), dtype=np.float64)
        for i in range(N):
            ri, vi = int(r_arr[i]), int(v_arr[i])
            j_flip = lookup.get((ri, vi ^ 1))
            j_rew = lookup.get((ri, vi ^ 2))
            if j_flip is None or j_rew is None:
                continue
            for col, vv in enumerate(visits_sel):
                M = auditor.M_v[vv]
                df = Z[i, vv] - Z[j_flip, vv]
                dr = Z[i, vv] - Z[j_rew, vv]
                dist_f = math.sqrt(max(float(df @ M @ df), 0.0))
                dist_r = math.sqrt(max(float(dr @ M @ dr), 0.0))
                R_sel[i, col] = math.log((dist_f + eps) / (dist_r + eps))

        growth = R_sel[:, 2] - R_sel[:, 1]
        out = np.concatenate([R_sel, growth[:, None]], axis=-1)
        return out.astype(np.float32)


# =============================================================================
# 4. Pure-NumPy Platt Calibration + Unsupervised tau_OOD Abstention Gate
# =============================================================================

class TauOODAbstentionGate:
    """Pure-NumPy Platt calibration + fail-closed unsupervised tau_OOD abstention gate."""

    def __init__(self, ood_quantile: float = 0.95, margin_quantile: float = 0.15, ood_penalty: float = 0.25) -> None:
        self.ood_quantile = float(ood_quantile)
        self.margin_quantile = float(margin_quantile)
        self.ood_penalty = float(ood_penalty)
        self.platt_a: float = 1.0
        self.platt_b: float = 0.0
        self.tau_ood: float = 1.0
        self.tau_margin: float = 0.0

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))

    def fit(self, cal_logits: np.ndarray, cal_y: np.ndarray, cal_ood: np.ndarray, l2_reg: float = 0.25) -> "TauOODAbstentionGate":
        """Fit Platt (a, b) via strictly-convex damped Newton-Raphson with backtracking line search.

        Shrinks gently toward identity calibration (a=1, b=0) so small or linearly separable
        train_cal splits never diverge or saturate predictions to constant 0/1 ties.
        """
        x = np.asarray(cal_logits, dtype=np.float64).reshape(-1)
        y = np.asarray(cal_y, dtype=np.float64).reshape(-1)
        ood = np.asarray(cal_ood, dtype=np.float64).reshape(-1)

        if len(np.unique(y)) < 2 or len(x) < 4:
            a, b = 1.0, 0.0
        else:
            Xmat = np.stack([x, np.ones_like(x)], axis=1)  # (N, 2)
            theta0 = np.array([1.0, 0.0], dtype=np.float64)
            theta = theta0.copy()
            reg_mat = np.diag([float(l2_reg), float(l2_reg) * 0.25])

            def _obj(th: np.ndarray) -> float:
                z = Xmat @ th
                # Numerically stable softplus(z) - y*z
                nll = float(np.sum(np.logaddexp(0.0, z) - y * z))
                diff = th - theta0
                pen = 0.5 * float(diff @ reg_mat @ diff)
                return nll + pen

            f_cur = _obj(theta)
            for _ in range(40):
                z = Xmat @ theta
                p = self._sigmoid(z)
                w = np.maximum(p * (1.0 - p), 1e-8)
                grad = Xmat.T @ (p - y) + reg_mat @ (theta - theta0)
                hess = (Xmat.T * w[None, :]) @ Xmat + reg_mat + 1e-6 * np.eye(2)
                try:
                    d = np.linalg.solve(hess, grad)
                except np.linalg.LinAlgError:
                    break
                if float(np.linalg.norm(d)) < 1e-9:
                    break
                # Backtracking Armijo line search guarantees monotone descent
                step_sz = 1.0
                slope = float(np.dot(grad, d))
                accepted = False
                for _ls in range(20):
                    cand = theta - step_sz * d
                    f_cand = _obj(cand)
                    if math.isfinite(f_cand) and f_cand <= f_cur - 1e-4 * step_sz * slope:
                        theta = cand
                        f_cur = f_cand
                        accepted = True
                        break
                    step_sz *= 0.5
                if not accepted:
                    break

            a = float(np.clip(theta[0], 0.1, 5.0)) if math.isfinite(theta[0]) else 1.0
            b = float(np.clip(theta[1], -5.0, 5.0)) if math.isfinite(theta[1]) else 0.0
            if theta[0] <= 0.05:
                a, b = 1.0, 0.0

        self.platt_a = a
        self.platt_b = b
        p_cal = self._sigmoid(a * x + b)
        self.tau_ood = max(float(np.quantile(ood, self.ood_quantile)), 1e-4)
        self.tau_margin = float(np.quantile(np.abs(p_cal - 0.5), self.margin_quantile))
        return self

    def predict(self, logits: np.ndarray, ood_score: np.ndarray) -> dict[str, np.ndarray]:
        lg = np.asarray(logits, dtype=np.float64).reshape(-1)
        ood = np.asarray(ood_score, dtype=np.float64).reshape(-1)
        cal_logits = self.platt_a * lg + self.platt_b
        probs = self._sigmoid(cal_logits)
        margin = np.abs(probs - 0.5)
        ood_excess = np.maximum(0.0, ood - self.tau_ood)
        conf_score = margin - self.ood_penalty * ood_excess
        abstain_ood = ood > self.tau_ood
        abstain_dual = abstain_ood | (margin < self.tau_margin)
        return {
            "cal_logits": cal_logits,
            "probs": probs,
            "margin": margin,
            "conf_score": conf_score,
            "abstain_ood": abstain_ood,
            "abstain_dual": abstain_dual,
        }

    def to_dict(self) -> dict[str, float]:
        return {
            "platt_a": float(self.platt_a),
            "platt_b": float(self.platt_b),
            "tau_ood": float(self.tau_ood),
            "tau_margin": float(self.tau_margin),
            "ood_quantile": float(self.ood_quantile),
            "margin_quantile": float(self.margin_quantile),
            "ood_penalty": float(self.ood_penalty),
        }


# =============================================================================
# 5. Built-In Numerical Invariance Self-Audit (O(d), S_d, and GL(r_c))
# =============================================================================

def verify_invariances(
    X_sample: np.ndarray | None = None,
    y_sample: np.ndarray | None = None,
    n_od_trials: int = 20,
    n_gl_trials: int = 50,
    r_gl: int = 16,
    cond_target: float = 10.0,
    seed: int = 20261230,
) -> dict[str, Any]:
    """Built-in invariance verification for CanonSpiral36 (O(d) & S_d) and W_aff (GL(r) x R^r).

    Checks:
      1. CanonSpiral36 under random orthogonal rotations Q in O(d) and channel permutations P in S_d:
         requires cosine >= 0.999999 and rel_l2 <= 1e-6.
      2. W_aff (Lambda_v, Delta_Lambda_pass, delta_basin) under 50 random non-orthogonal invertible
         affine chart changes (A_v, b_v) in GL(r) x R^r with cond(A_v) == 10.0 (re-fit from
         transformed coordinates!): requires max_abs_diff <= 1e-11.
    """
    rng = np.random.default_rng(seed)

    # 1. CanonSpiral36 O(d) & S_d invariance
    if X_sample is None:
        X_od = rng.standard_normal((64, 6, 48))
    else:
        X_od = np.asarray(X_sample, dtype=np.float64)
        if X_od.shape[0] > 64:
            X_od = X_od[:64]
        if X_od.shape[2] > 64:
            # Keep O(d) check exact on a deterministic 64D slice if D is huge, or full D if <= 64
            X_od = X_od[:, :, :64]
    N_od, _V_od, D_od = X_od.shape
    n_fit = max(16, (3 * N_od) // 4)
    ext_ref = CanonSpiral36Extractor().fit(X_od[:n_fit], X_od[n_fit:])
    U_ref, ood_ref = ext_ref.transform(X_od)

    od_cos, od_rel, sd_cos, sd_rel = [], [], [], []
    for _ in range(n_od_trials):
        # Random orthogonal matrix Q in O(D_od)
        G = rng.standard_normal((D_od, D_od))
        Q, R = np.linalg.qr(G)
        Q = Q * np.sign(np.diag(R))[None, :]
        X_rot = np.einsum("nvd,de->nve", X_od, Q)
        ext_r = CanonSpiral36Extractor().fit(X_rot[:n_fit], X_rot[n_fit:])
        U_r, _ = ext_r.transform(X_rot)
        a, b = U_ref.astype(np.float64).reshape(-1), U_r.astype(np.float64).reshape(-1)
        od_cos.append(float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)))
        od_rel.append(float(np.linalg.norm(a - b) / (np.linalg.norm(a) + 1e-12)))

        # Random channel permutation in S_{D_od}
        perm = rng.permutation(D_od)
        X_perm = X_od[:, :, perm]
        ext_p = CanonSpiral36Extractor().fit(X_perm[:n_fit], X_perm[n_fit:])
        U_p, _ = ext_p.transform(X_perm)
        bp = U_p.astype(np.float64).reshape(-1)
        sd_cos.append(float(np.dot(a, bp) / (np.linalg.norm(a) * np.linalg.norm(bp) + 1e-12)))
        sd_rel.append(float(np.linalg.norm(a - bp) / (np.linalg.norm(a) + 1e-12)))

    # 2. Exact GL(r) x R^r affine invariance of W_aff (50 random non-orthogonal chart changes, cond=10)
    if X_sample is not None and y_sample is not None and len(X_sample) >= r_gl + 16:
        proj = UnsupervisedChartProjector(r_c=r_gl, seed=seed, per_visit=True).fit(X_sample)
        Z_all = proj.transform(X_sample)
        y_all = np.asarray(y_sample, dtype=np.int64).reshape(-1)
        r_use = Z_all.shape[2]
    else:
        r_use = int(r_gl)
        N_syn = max(160, r_use * 6)
        V_syn = 6
        y_all = (np.arange(N_syn) % 2).astype(np.int64)
        Z_all = rng.standard_normal((N_syn, V_syn, r_use))
        shift = rng.standard_normal((V_syn, r_use)) * 0.5
        Z_all[y_all == 1] += shift[None, :, :]

    N_gl, V_gl, r_gl_eff = Z_all.shape
    n_tr = (3 * N_gl) // 5
    n_ca = (4 * N_gl) // 5
    Z_fit, y_fit = Z_all[:n_tr], y_all[:n_tr]
    Z_cal = Z_all[n_tr:n_ca]
    Z_ev = Z_all[n_ca:]

    w_ref = MinimalTransportWitness().fit_w_aff_chart(Z_fit, y_fit, Z_cal=Z_cal)
    out_ref = w_ref.transform_w_aff_chart(Z_ev)

    sv_spec = np.geomspace(1.0, cond_target, r_gl_eff)
    max_diff_lam = 0.0
    max_diff_5d = 0.0
    max_diff_db = 0.0
    cond_seen = []

    for _ in range(n_gl_trials):
        Z_fit_p = np.zeros_like(Z_fit)
        Z_cal_p = np.zeros_like(Z_cal)
        Z_ev_p = np.zeros_like(Z_ev)
        for v in range(V_gl):
            Q1, _ = np.linalg.qr(rng.standard_normal((r_gl_eff, r_gl_eff)))
            Q2, _ = np.linalg.qr(rng.standard_normal((r_gl_eff, r_gl_eff)))
            A_v = (Q1 * sv_spec[None, :]) @ Q2.T
            b_v = rng.standard_normal(r_gl_eff) * 2.5
            cond_seen.append(float(np.linalg.cond(A_v)))
            Z_fit_p[:, v, :] = Z_fit[:, v, :] @ A_v.T + b_v[None, :]
            Z_cal_p[:, v, :] = Z_cal[:, v, :] @ A_v.T + b_v[None, :]
            Z_ev_p[:, v, :] = Z_ev[:, v, :] @ A_v.T + b_v[None, :]

        w_p = MinimalTransportWitness().fit_w_aff_chart(Z_fit_p, y_fit, Z_cal=Z_cal_p)
        out_p = w_p.transform_w_aff_chart(Z_ev_p)
        max_diff_lam = max(max_diff_lam, float(np.max(np.abs(out_p["lambda_visits"] - out_ref["lambda_visits"]))))
        max_diff_5d = max(max_diff_5d, float(np.max(np.abs(out_p["w_aff_5d"] - out_ref["w_aff_5d"]))))
        max_diff_db = max(max_diff_db, float(np.max(np.abs(out_p["delta_basin"] - out_ref["delta_basin"]))))

    canon_pass = bool(
        min(od_cos) >= 0.999999 and max(od_rel) <= 1e-6
        and min(sd_cos) >= 0.999999 and max(sd_rel) <= 1e-6
    )
    gl_pass = bool(max_diff_lam <= 1e-11 and max_diff_5d <= 1e-11 and max_diff_db <= 1e-11)

    return {
        "canon36_od_invariance": {
            "n_trials": int(n_od_trials),
            "D_tested": int(D_od),
            "rot_od_cosine_min": float(min(od_cos)),
            "rot_od_rel_l2_max": float(max(od_rel)),
            "perm_sd_cosine_min": float(min(sd_cos)),
            "perm_sd_rel_l2_max": float(max(sd_rel)),
            "pass": canon_pass,
        },
        "w_aff_gl_affine_invariance": {
            "n_trials": int(n_gl_trials),
            "r_chart": int(r_gl_eff),
            "V": int(V_gl),
            "cond_target": float(cond_target),
            "cond_mean": float(np.mean(cond_seen)),
            "max_abs_diff_lambda_visits": float(max_diff_lam),
            "max_abs_diff_w_aff_5d": float(max_diff_5d),
            "max_abs_diff_delta_basin": float(max_diff_db),
            "threshold": 1e-11,
            "pass": gl_pass,
        },
        "all_invariances_pass": bool(canon_pass and gl_pass),
    }


if __name__ == "__main__":
    import json
    res = verify_invariances()
    print(json.dumps(res, indent=2, sort_keys=True))
    raise SystemExit(0 if res["all_invariances_pass"] else 1)
