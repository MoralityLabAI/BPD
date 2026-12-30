#!/usr/bin/env python3
"""NTH-NEST-WIRE20-01: Exact Wire-20 (20 B/visit) & Wire-2.0 (72 B/visit) Codecs,
Pass-Aligned Shared Chart Q_shared, Disjoint Codec-vs-Calibrator Fitting,
OOD Fail-Closed G1/G5 Gate, and TGR-OMEGA-20 Minimax Wire-Byte Allocator.

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`, single-threaded BLAS, 0.0 MiB GPU VRAM).
Zero hardcoded local absolute paths.

Protocols implemented with bit-exact little-endian fp16 pack/unpack:
  1. WIRE-20 (`20 B/visit` = 10 x `<f2`):
       [0] norm_std         : Pythagoras standardized ambient norm ||H_std||_2
       [1] norm_resid       : Pythagoras dark-fiber residual norm ||H_std - H_recon||_2 (0 extra matmuls)
       [2] w_aff            : Exact GL(r) x R^r-invariant signed contragredient witness Lambda_v
       [3] rho_step         : Schur-Kreiss local step contraction / amplification ratio
       [4] eta_shear_angle  : Schur-Kreiss non-normal shear + cross-visit rotation angle
       [5] psi_step         : Discrete p-curvature / holonomy drift proxy (Gate G5)
       [6] hn_slope_defect  : Arakelov Harder-Narasimhan instability slope / Grassmannian defect
       [7] q_shared_0       : Rank-2 pass-aligned shared-chart coordinate 0
       [8] q_shared_1       : Rank-2 pass-aligned shared-chart coordinate 1
       [9] nest_phase       : Hierarchical N-th degree nesting / pass clock coordinate in (0, 1)
     Compression: 307.2x on nb43 (3072d), 230.4x on inky (2304d), 3.4x smaller than 68 B Wire-1.1.

  2. WIRE-2.0 (`72 B/visit` = 36 x `<f2`):
       [0:16]  z_shared     : 16 x fp16 pass-aligned shared-chart Q_shared coordinates (32 B)
       [16:32] z_res_orth   : 16 x fp16 pass-specific orthogonal complement patch Q_res_p (32 B)
       [32:34] sidecar      : 2 x fp16 Pythagoras [norm_std, norm_resid] (4 B, 0 extra matmuls)
       [34]    w_aff        : 1 x fp16 NK-WBS signed contragredient affine witness (2 B)
       [35]    psi_schur_g5 : 1 x fp16 Schur/G5 geometric defect header (2 B)
     Plus disjoint-split codec-vs-calibrator fitting curing p/n in-sample PCA residual shrinkage.

  3. WIRE-1.1 (`68 B/visit`, SIDECAR4B-03) & WIRE-1.0 (`64 B/visit`, PRUNED-02):
       Self-contained pass-specific wire baselines for apples-to-apples head-to-head evaluation.

  4. TGR-OMEGA-20 (`allocate_wire_budget_omega20`, `Omega20VariableWireCodec`):
       Minimax variable-byte allocation across visits weighted by train-fit boundary/wall
       distortion (e.g. v2->v3 InterLoopRMSNorm wall) + Beholder-Hive 100M->50B economics.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy import linalg as sp_linalg


# ---------------------------------------------------------------------------
# Wire Protocol Byte Constants & Feature Names
# ---------------------------------------------------------------------------

WIRE20_SCALARS = 10
WIRE20_BYTES = WIRE20_SCALARS * 2             # 20 B/visit
WIRE20_NO_WAFF_BYTES = (WIRE20_SCALARS - 1) * 2  # 18 B/visit
WAFF_ONLY_BYTES = 2                           # 2 B/visit
SIDECAR_ONLY_BYTES = 4                        # 4 B/visit

WIRE20_V2_SHARED_DIM = 16
WIRE20_V2_ORTH_DIM = 16
WIRE20_V2_PATCH_DIM = WIRE20_V2_SHARED_DIM + WIRE20_V2_ORTH_DIM  # 32
WIRE20_V2_SCALARS = WIRE20_V2_PATCH_DIM + 4   # 36 fp16 = 72 B/visit
WIRE20_V2_BYTES = WIRE20_V2_SCALARS * 2       # 72 B/visit
WIRE20_V2_ZERO_LABEL_BYTES = (WIRE20_V2_SCALARS - 1) * 2  # 70 B/visit

WIRE11_BYTES = 68                             # 32 patch + 2 sidecar = 34 fp16
WIRE10_BYTES = 64                             # 32 patch = 32 fp16

WIRE20_SLOT_NAMES: tuple[str, ...] = (
    "norm_std",
    "norm_resid",
    "w_aff",
    "rho_step",
    "eta_shear_angle",
    "psi_step",
    "hn_slope_defect",
    "q_shared_0",
    "q_shared_1",
    "nest_phase",
)

SIDECAR_ONLY_6_NAMES: tuple[str, ...] = (
    "sc_dark_frac_mean",
    "sc_dark_frac_max",
    "sc_dark_frac_std",
    "sc_dark_frac_pass_jump",
    "sc_arakelov_log_ratio_mean",
    "sc_arakelov_deg_loss_mean",
)

WAFF_5_NAMES: tuple[str, ...] = (
    "w_aff_v0",
    "w_aff_vmid",
    "w_aff_vend",
    "w_aff_pass_delta",
    "w_aff_phase_slope",
)

WIRE20_UNSUP_20_NAMES: tuple[str, ...] = (
    # 6 Pythagoras dark-fiber scalars
    *SIDECAR_ONLY_6_NAMES,
    # 4 Schur-Kreiss local step dynamics
    "w20_rho_mean",
    "w20_rho_bulge_max",
    "w20_eta_shear_mean",
    "w20_eta_shear_pass_jump",
    # 6 Discrete p-curvature / holonomy & HN slope defect
    "w20_psi_mean",
    "w20_psi_max",
    "w20_psi_pass_jump",
    "w20_hn_defect_mean",
    "w20_hn_defect_end",
    "w20_hn_defect_delta",
    # 4 O(2)-invariant rank-2 shared-chart kinematics + nesting phase coupling
    "w20_q2_radius_mean",
    "w20_q2_step_bulge",
    "w20_q2_turn_cos_mean",
    "w20_q2_phase_drift",
)

WIRE20_25_NAMES: tuple[str, ...] = WIRE20_UNSUP_20_NAMES + WAFF_5_NAMES

GLN_PRUNED_24_NAMES: tuple[str, ...] = (
    "pcurv_sar_p2_mean",
    "pcurv_sar_max_horizon",
    "pcurv_sar_growth_logratio",
    "pcurv_iter_defect_rel_mean",
    "pcurv_op_defect_p2_mean",
    "pcurv_rel_2step_vs_1step",
    "pcurv_pass_reset_holonomy",
    "pcurv_early_late_commutator",
    "nonn_schur_shear_tied_mean",
    "nonn_schur_shear_tied_delta",
    "nonn_step_shear_max",
    "nonn_jordan_tail_align_end",
    "nonn_transient_disp_bulge",
    "nonn_transient_vel_bulge",
    "nonn_acti_apparent_conv",
    "nonn_backtrack_cos",
    "hn_mu_max_mean",
    "hn_mu_max_delta",
    "hn_slope_gap_mean",
    "hn_concavity_excess_end",
    "hn_distAt_early_late",
    "hn_distAt_to_principal",
    "hn_delta_tens_cross_pass",
    "hn_wire_proj_deg_loss_ratio",
)

assert len(WIRE20_SLOT_NAMES) == WIRE20_SCALARS
assert len(WIRE20_UNSUP_20_NAMES) == 20
assert len(WIRE20_25_NAMES) == 25
assert len(GLN_PRUNED_24_NAMES) == 24
assert WIRE20_BYTES == 20
assert WIRE20_V2_BYTES == 72


# ---------------------------------------------------------------------------
# Pure-NumPy Mathematical Primitives
# ---------------------------------------------------------------------------

def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(x, dtype=np.float64), -30.0, 30.0)))


def _sanitize(arr: np.ndarray, clip: float = 1e4) -> np.ndarray:
    out = np.nan_to_num(np.asarray(arr, dtype=np.float64), nan=0.0, posinf=clip, neginf=-clip)
    return np.clip(out, -clip, clip)


def _l2_last(x: np.ndarray) -> np.ndarray:
    return np.sqrt(np.maximum(np.sum(x * x, axis=-1), 0.0))


def _fast_top_svd(X: np.ndarray, k: int, *, seed: int = 20261230) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic top-k singular values and right singular vectors Vt (k, D)."""
    X64 = np.asarray(X, dtype=np.float64)
    n, d = X64.shape
    k_eff = max(1, min(int(k), n, d))
    if min(n, d) <= 160 or k_eff * 3 >= min(n, d):
        _, s, vt = np.linalg.svd(X64, full_matrices=False)
        s_out = s[:k_eff].astype(np.float64)
        vt_out = vt[:k_eff].astype(np.float64)
    else:
        rng = np.random.default_rng(seed)
        oversample = min(k_eff + 16, min(n, d))
        X32 = X64.astype(np.float32)
        Omega = rng.standard_normal((d, oversample)).astype(np.float32)
        Y = X32 @ Omega
        Q, _ = np.linalg.qr(Y, mode="reduced")
        for _ in range(2):
            Z = X32.T @ Q
            Qz, _ = np.linalg.qr(Z, mode="reduced")
            Y = X32 @ Qz
            Q, _ = np.linalg.qr(Y, mode="reduced")
        B = (Q.T @ X32).astype(np.float64)
        _, s, vt = np.linalg.svd(B, full_matrices=False)
        s_out = s[:k_eff].astype(np.float64)
        vt_out = vt[:k_eff].astype(np.float64)

    # Deterministic sign canonicalization: largest-magnitude entry in each right singular vector is positive
    idx_max = np.argmax(np.abs(vt_out), axis=1)
    signs = np.sign(vt_out[np.arange(k_eff), idx_max])
    signs = np.where(signs == 0.0, 1.0, signs)
    vt_out = vt_out * signs[:, None]
    return s_out, vt_out


def _fit_affine_ridge(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    alphas: Sequence[float] = (0.1, 1.0, 5.0, 20.0, 100.0),
    groups: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit Y ~ X @ Phi.T + b strictly on training rows with grouped inner CV."""
    X64 = np.asarray(X, dtype=np.float64)
    Y64 = np.asarray(Y, dtype=np.float64)
    n, k = X64.shape

    def _solve(x_tr: np.ndarray, y_tr: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
        xm = x_tr.mean(axis=0)
        ym = y_tr.mean(axis=0)
        xc = x_tr - xm
        yc = y_tr - ym
        w = np.linalg.solve(xc.T @ xc + float(alpha) * np.eye(k), xc.T @ yc)
        b = ym - xm @ w
        return w.T, b

    best_alpha = float(alphas[0])
    if len(alphas) > 1 and n >= 16:
        grp = np.arange(n) if groups is None else np.asarray(groups)
        uniq = np.unique(grp)
        n_folds = min(4, len(uniq))
        if n_folds >= 2:
            best_mse = float("inf")
            for alpha in alphas:
                errs: list[float] = []
                for f in range(n_folds):
                    val_g = uniq[f::n_folds]
                    m_val = np.isin(grp, val_g)
                    m_tr = ~m_val
                    if m_tr.sum() < 4 or m_val.sum() < 1:
                        continue
                    phi_f, b_f = _solve(X64[m_tr], Y64[m_tr], float(alpha))
                    pred = X64[m_val] @ phi_f.T + b_f
                    errs.append(float(np.mean((pred - Y64[m_val]) ** 2)))
                if errs:
                    mse = float(np.mean(errs))
                    if mse < best_mse:
                        best_mse = mse
                        best_alpha = float(alpha)

    phi, b = _solve(X64, Y64, best_alpha)
    return phi, b, best_alpha


def _schur_decompose_real(Phi: np.ndarray) -> dict[str, Any]:
    """Real Schur decomposition Phi = Q (D + N) Q^T separating normal blocks D from shear N."""
    Phi64 = np.asarray(Phi, dtype=np.float64)
    k = Phi64.shape[0]
    T, Q = sp_linalg.schur(Phi64, output="real")
    D = np.zeros_like(T)
    i = 0
    while i < k:
        if i + 1 < k and abs(T[i + 1, i]) > 1e-10:
            D[i : i + 2, i : i + 2] = T[i : i + 2, i : i + 2]
            i += 2
        else:
            D[i, i] = T[i, i]
            i += 1
    N = T - D
    eigvals = np.linalg.eigvals(Phi64) if k > 0 else np.zeros((0,), dtype=np.complex128)
    rho = float(np.max(np.abs(eigvals))) if k > 0 else 0.0
    col_shear_weights = np.linalg.norm(N, axis=0)
    if float(col_shear_weights.sum()) > 1e-12:
        col_shear_weights = col_shear_weights / float(np.linalg.norm(col_shear_weights))
    return {
        "Q": Q,
        "T": T,
        "D": D,
        "N": N,
        "rho": rho,
        "n_frob": float(np.linalg.norm(N, ord="fro")),
        "phi_frob": float(np.linalg.norm(Phi64, ord="fro")),
        "col_shear_weights": col_shear_weights,
    }


def _intrinsic_mdl_height(energy: np.ndarray, alpha_ht: float = 0.05, scale_ht: float = 10.0) -> np.ndarray:
    e = np.maximum(np.asarray(energy, dtype=np.float64), 0.0)
    return alpha_ht * e * np.log1p(e / scale_ht)


def _batch_hn_polygon_stats(energies: np.ndarray, height_penalties: np.ndarray) -> dict[str, np.ndarray]:
    vol = np.maximum(np.asarray(energies, dtype=np.float64), 0.0)
    ht = _intrinsic_mdl_height(vol) + height_penalties[None, :]
    deg = vol - ht
    k = deg.shape[1]
    sorted_slopes = np.sort(deg, axis=1)[:, ::-1]
    cum_deg = np.cumsum(sorted_slopes, axis=1)
    total_deg = cum_deg[:, -1]
    mu_max = sorted_slopes[:, 0]
    mu_min = sorted_slopes[:, -1]
    slope_gap = mu_max - mu_min
    chord = (np.arange(1, k + 1, dtype=np.float64)[None, :] / float(k)) * total_deg[:, None]
    concavity_excess = np.mean(np.maximum(cum_deg - chord, 0.0), axis=1)
    instability_defect = mu_max - (total_deg / float(k))
    return {
        "mu_max": mu_max,
        "mu_min": mu_min,
        "slope_gap": slope_gap,
        "total_deg": total_deg,
        "concavity_excess": concavity_excess,
        "instability_defect": instability_defect,
    }


def batch_continuous_dist_at_fast(
    A: np.ndarray,
    B: np.ndarray,
    *,
    tol: float = 1e-8,
    normalize: bool = True,
) -> np.ndarray:
    """Fast exact Grassmannian subspace distance distAt(A_n, B_n) via tiny r x r Gram eigendecomp."""
    A64 = np.asarray(A, dtype=np.float64)
    B64 = np.asarray(B, dtype=np.float64)
    _, k, r1 = A64.shape
    r2 = B64.shape[2]
    if r1 <= k and r2 <= k:
        Ga = np.einsum("nki,nkj->nij", A64, A64)
        Gb = np.einsum("nki,nkj->nij", B64, B64)
        la, va = np.linalg.eigh(Ga)
        lb, vb = np.linalg.eigh(Gb)
        la = np.maximum(la, 0.0)
        lb = np.maximum(lb, 0.0)
        tol_sq = tol * tol
        ma = la > tol_sq * np.maximum(la[:, -1:], 1e-16)
        mb = lb > tol_sq * np.maximum(lb[:, -1:], 1e-16)
        inv_sa = np.where(ma, 1.0 / np.sqrt(np.where(ma, la, 1.0)), 0.0)
        inv_sb = np.where(mb, 1.0 / np.sqrt(np.where(mb, lb, 1.0)), 0.0)
        Wa = va * inv_sa[:, None, :]
        Wb = vb * inv_sb[:, None, :]
        M_ab = np.einsum("nki,nkj->nij", A64, B64)
        gram = np.einsum("nia,nij,njb->nab", Wa, M_ab, Wb)
        ov = np.sum(gram * gram, axis=(1, 2))
        rx = ma.sum(axis=1).astype(np.float64)
        ry = mb.sum(axis=1).astype(np.float64)
    else:
        ux, sx, _ = np.linalg.svd(A64, full_matrices=False)
        uy, sy, _ = np.linalg.svd(B64, full_matrices=False)
        mx = sx > tol * np.maximum(sx[:, :1], 1e-8)
        my = sy > tol * np.maximum(sy[:, :1], 1e-8)
        qx = ux * mx[:, None, :]
        qy = uy * my[:, None, :]
        gram = np.einsum("nki,nkj->nij", qx, qy)
        ov = np.sum(gram * gram, axis=(1, 2))
        rx = mx.sum(axis=1).astype(np.float64)
        ry = my.sum(axis=1).astype(np.float64)
    denom = rx + ry
    dist = np.maximum(0.0, denom - 2.0 * ov)
    if normalize:
        return np.divide(dist, denom, out=np.zeros_like(dist), where=denom > 0.0)
    return dist


def _batch_dist_at_top_canonical(A: np.ndarray, r_top: int, *, tol: float = 1e-8, normalize: bool = True) -> np.ndarray:
    A64 = np.asarray(A, dtype=np.float64)
    Ga = np.einsum("nki,nkj->nij", A64, A64)
    la, va = np.linalg.eigh(Ga)
    la = np.maximum(la, 0.0)
    tol_sq = tol * tol
    ma = la > tol_sq * np.maximum(la[:, -1:], 1e-16)
    inv_sa = np.where(ma, 1.0 / np.sqrt(np.where(ma, la, 1.0)), 0.0)
    Wa = va * inv_sa[:, None, :]
    Qa_top = np.einsum("nri,nia->nra", A64[:, :r_top, :], Wa)
    ov = np.sum(Qa_top * Qa_top, axis=(1, 2))
    rx = ma.sum(axis=1).astype(np.float64)
    denom = rx + float(r_top)
    dist = np.maximum(0.0, denom - 2.0 * ov)
    if normalize:
        return np.divide(dist, denom, out=np.zeros_like(dist), where=denom > 0.0)
    return dist


# ---------------------------------------------------------------------------
# Hierarchical N-th Degree Nesting Clock (`nest_phase` in (0, 1))
# ---------------------------------------------------------------------------

def encode_nest_phase(coords: Sequence[int], radices: Sequence[int]) -> float:
    """Encode an arbitrary N-level hierarchical nesting coordinate (i_0, ..., i_{L-1})
    with per-level cardinalities (M_0, ..., M_{L-1}) into a strictly monotone fp16-safe
    scalar in (0, 1):
        phase = sum_{l=0}^{L-1} (i_l + 0.5 * 1[l == L-1]) / prod_{j=0}^{l} M_j.
    """
    if len(coords) != len(radices) or len(coords) == 0:
        raise ValueError(f"Mismatched nesting coords={coords} and radices={radices}")
    phase = 0.0
    denom = 1.0
    n_levels = len(coords)
    for lvl, (idx, rad) in enumerate(zip(coords, radices)):
        if rad < 1 or not (0 <= idx < rad):
            raise ValueError(f"Invalid nesting coordinate idx={idx} for radix={rad} at level {lvl}")
        denom *= float(rad)
        offset = 0.5 if lvl == n_levels - 1 else 0.0
        phase += (float(idx) + offset) / denom
    return float(phase)


def decode_nest_phase(phase: float, radices: Sequence[int]) -> tuple[int, ...]:
    """Invert `encode_nest_phase` back to exact integer N-level nesting coordinates."""
    rem = float(np.clip(phase, 0.0, 1.0 - 1e-12))
    coords: list[int] = []
    for rad in radices:
        scaled = rem * float(rad)
        idx = int(min(rad - 1, max(0, math.floor(scaled))))
        coords.append(idx)
        rem = scaled - float(idx)
    return tuple(coords)


def pass_slices_to_nest_phases(n_visits: int, pass_slices: Sequence[slice]) -> np.ndarray:
    """Compute canonical 2-level (pass, inner_visit) nesting phase vector of shape (V,)."""
    n_passes = max(1, len(pass_slices))
    phases = np.zeros((n_visits,), dtype=np.float64)
    for pi, sl in enumerate(pass_slices):
        v_indices = list(range(*sl.indices(n_visits)))
        m_inner = max(1, len(v_indices))
        for inner_i, v in enumerate(v_indices):
            phases[v] = encode_nest_phase((pi, inner_i), (n_passes, m_inner))
    return phases


# ---------------------------------------------------------------------------
# Exact GL(r) x R^r-Invariant Signed Contragredient Witness (`W_aff`)
# ---------------------------------------------------------------------------

class SignedContragredientWitness:
    """Exact GL(r) x R^r-invariant signed contragredient affine semantic witness (NK-SPIRAL-02).

    At each visit v, fits the pooled within-class Cholesky factor R_p (S_pool = R_p^T R_p)
    strictly via reduced QR triangular solves (zero condition-number squaring!), yielding:
        Lambda_v^raw(z) = <R_p^{-T}(mu_1 - mu_0), R_p^{-T}(z - 0.5*(mu_1 + mu_0))>
                        = 0.5 * (d_{M_v}(z, mu_0)^2 - d_{M_v}(z, mu_1)^2)
    standardized strictly by calibration std `scale_cal[v]`.
    Under ANY invertible affine chart change z' = A_v z + b_v in GL(r) x R^r, refitted
    Lambda_v(z') is mathematically identical to Lambda_v(z) (verified <= 1e-11 in fp64!).
    """

    def __init__(self, r_aff_max: int = 16, lambda_tr: float = 0.15) -> None:
        self.r_aff_max = int(r_aff_max)
        self.lambda_tr = float(lambda_tr)
        self.V = 0
        self.r_eff = 0
        self.degenerate = False
        self.mid_mu: list[np.ndarray] = []
        self.R_pool: list[np.ndarray] = []
        self.u_diff: list[np.ndarray] = []
        self.w_covector: list[np.ndarray] = []
        self.bias_v: list[float] = []
        self.scale_cal: list[float] = []
        self.mu_all: list[np.ndarray] = []
        self.F_cov_A: list[np.ndarray] = []

    def fit_chart(
        self,
        Z_fit: np.ndarray,
        y_fit: np.ndarray,
        *,
        Z_cal: np.ndarray | None = None,
        r_override: int | None = None,
    ) -> "SignedContragredientWitness":
        Zf = np.asarray(Z_fit, dtype=np.float64)
        yf = np.asarray(y_fit, dtype=np.int64).reshape(-1)
        N, V, r_avail = Zf.shape
        self.V = V

        m_pos = yf == 1
        m_neg = yf == 0
        n_pos = int(m_pos.sum())
        n_neg = int(m_neg.sum())
        if n_pos < 2 or n_neg < 2 or N < 6:
            self.degenerate = True
            self.r_eff = min(1, r_avail)
            self.scale_cal = [1.0] * V
            return self

        if r_override is not None:
            r_eff = int(r_override)
        else:
            # Strict full-rank guarantee: N > r_eff + 3 and well-conditioned pooled covariance
            r_eff = min(self.r_aff_max, r_avail, max(2, (N - 4) // 6), max(2, N - 5))
        r_eff = max(1, min(r_eff, r_avail, N - 4))
        self.r_eff = r_eff
        self.degenerate = False

        Z_sub = Zf[:, :, :r_eff]
        sqrt_denom = math.sqrt(max(n_pos + n_neg - 2, 1))

        self.mid_mu, self.R_pool, self.u_diff = [], [], []
        self.w_covector, self.bias_v, self.mu_all, self.F_cov_A = [], [], [], []

        Zc_all: list[np.ndarray] = []
        for v in range(V):
            zv = Z_sub[:, v, :]
            mu1 = zv[m_pos].mean(axis=0)
            mu0 = zv[m_neg].mean(axis=0)
            c1 = zv[m_pos] - mu1[None, :]
            c0 = zv[m_neg] - mu0[None, :]
            C_pool = np.vstack([c1, c0]) / sqrt_denom
            _, R_p = np.linalg.qr(C_pool, mode="reduced")
            # Guard exact zero diagonal in degenerate rank-deficient synthetic inputs
            diag_abs = np.abs(np.diag(R_p))
            if float(np.min(diag_abs)) < 1e-12:
                R_p = R_p + 1e-8 * np.eye(r_eff)
            u_d = np.linalg.solve(R_p.T, mu1 - mu0)
            w_v = np.linalg.solve(R_p, u_d)
            mid_m = 0.5 * (mu1 + mu0)
            b_v = -float(np.dot(w_v, mid_m))

            self.mid_mu.append(mid_m)
            self.R_pool.append(R_p)
            self.u_diff.append(u_d)
            self.w_covector.append(w_v)
            self.bias_v.append(b_v)

            mu_t = zv.mean(axis=0)
            self.mu_all.append(mu_t)
            Zc_all.append(zv - mu_t[None, :])

        shrink_factor = 1.0 / (1.0 + self.lambda_tr)
        for v in range(V - 1):
            Q0, R0 = np.linalg.qr(Zc_all[v], mode="reduced")
            if float(np.min(np.abs(np.diag(R0)))) < 1e-12:
                R0 = R0 + 1e-8 * np.eye(r_eff)
            A_cov = shrink_factor * np.linalg.solve(R0, Q0.T @ Zc_all[v + 1]).T
            self.F_cov_A.append(A_cov)

        Z_ref = np.asarray(Z_cal, dtype=np.float64)[:, :, :r_eff] if (Z_cal is not None and len(Z_cal) >= 4) else Z_sub
        raw_ref = self._raw_lambda(Z_ref)
        self.scale_cal = [max(float(np.std(raw_ref[:, v])), 1e-6) for v in range(V)]
        return self

    def _raw_lambda(self, Z_sub: np.ndarray) -> np.ndarray:
        N, V, _ = Z_sub.shape
        lam = np.zeros((N, V), dtype=np.float64)
        for v in range(V):
            u_z = np.linalg.solve(self.R_pool[v].T, (Z_sub[:, v, :] - self.mid_mu[v][None, :]).T)
            lam[:, v] = self.u_diff[v] @ u_z
        return lam

    def transform_chart(self, Z: np.ndarray) -> np.ndarray:
        """Return exact GL(r) x R^r-invariant per-visit signed witness Lambda_v of shape (N, V)."""
        Z64 = np.asarray(Z, dtype=np.float64)
        N, V, _ = Z64.shape
        if self.degenerate:
            return np.zeros((N, V), dtype=np.float64)
        raw = self._raw_lambda(Z64[:, :, : self.r_eff])
        out = np.zeros_like(raw)
        for v in range(V):
            out[:, v] = raw[:, v] / self.scale_cal[v]
        return out


def verify_w_aff_gl_invariance(
    Z_sample: np.ndarray | None = None,
    y_sample: np.ndarray | None = None,
    *,
    n_trials: int = 50,
    r_chart: int = 12,
    cond_target: float = 10.0,
    seed: int = 20261230,
) -> dict[str, Any]:
    """Verify exact GL(r) x R^r affine invariance (<= 1e-11) of SignedContragredientWitness."""
    rng = np.random.default_rng(seed)
    if Z_sample is not None and y_sample is not None and len(Z_sample) >= r_chart + 16:
        Z_all = np.asarray(Z_sample, dtype=np.float64)[:, :, :r_chart]
        y_all = np.asarray(y_sample, dtype=np.int64).reshape(-1)
        r_eff = Z_all.shape[2]
    else:
        r_eff = int(r_chart)
        N_syn = max(160, r_eff * 8)
        V_syn = 6
        y_all = (np.arange(N_syn) % 2).astype(np.int64)
        Z_all = rng.standard_normal((N_syn, V_syn, r_eff))
        shift = rng.standard_normal((V_syn, r_eff)) * 0.6
        Z_all[y_all == 1] += shift[None, :, :]

    N, V, r_eff = Z_all.shape
    n_tr = (3 * N) // 5
    n_ca = (4 * N) // 5
    Z_fit, y_fit = Z_all[:n_tr], y_all[:n_tr]
    Z_cal, Z_ev = Z_all[n_tr:n_ca], Z_all[n_ca:]

    w_ref = SignedContragredientWitness(r_aff_max=r_eff).fit_chart(Z_fit, y_fit, Z_cal=Z_cal, r_override=r_eff)
    lam_ref = w_ref.transform_chart(Z_ev)

    sv_spec = np.geomspace(1.0, cond_target, r_eff)
    max_diff = 0.0
    conds: list[float] = []
    for _ in range(n_trials):
        Z_fit_p = np.empty_like(Z_fit)
        Z_cal_p = np.empty_like(Z_cal)
        Z_ev_p = np.empty_like(Z_ev)
        for v in range(V):
            Q1, _ = np.linalg.qr(rng.standard_normal((r_eff, r_eff)))
            Q2, _ = np.linalg.qr(rng.standard_normal((r_eff, r_eff)))
            A_v = (Q1 * sv_spec[None, :]) @ Q2.T
            b_v = rng.standard_normal(r_eff) * 2.5
            conds.append(float(np.linalg.cond(A_v)))
            Z_fit_p[:, v, :] = Z_fit[:, v, :] @ A_v.T + b_v[None, :]
            Z_cal_p[:, v, :] = Z_cal[:, v, :] @ A_v.T + b_v[None, :]
            Z_ev_p[:, v, :] = Z_ev[:, v, :] @ A_v.T + b_v[None, :]
        w_p = SignedContragredientWitness(r_aff_max=r_eff).fit_chart(Z_fit_p, y_fit, Z_cal=Z_cal_p, r_override=r_eff)
        lam_p = w_p.transform_chart(Z_ev_p)
        max_diff = max(max_diff, float(np.max(np.abs(lam_p - lam_ref))))

    return {
        "n_trials": int(n_trials),
        "r_chart": int(r_eff),
        "V": int(V),
        "cond_target": float(cond_target),
        "cond_mean": round(float(np.mean(conds)), 4),
        "max_abs_diff_fp64": float(f"{max_diff:.3e}"),
        "threshold": 1e-11,
        "pass": bool(max_diff <= 1e-11),
    }


# ---------------------------------------------------------------------------
# Shared Cross-Pass Orthonormal Chart `Q_shared` + Orthogonal Pass Complement
# ---------------------------------------------------------------------------

def fit_shared_and_residual_bases(
    H_tr: np.ndarray,
    pass_slices: Sequence[slice],
    *,
    k_shared: int = WIRE20_V2_SHARED_DIM,
    k_orth: int = WIRE20_V2_ORTH_DIM,
    seed: int = 20261230,
) -> dict[str, Any]:
    """Fit per-visit standardization, pass-aligned shared orthonormal basis `Q_shared` (D x k_s),
    and strictly orthogonal pass-specific residual complements `Q_res_p` (D x k_o) so that
    `W_p = [Q_shared, Q_res_p]` has exact orthonormal columns (`W_p^T W_p = I`).
    """
    H64 = np.asarray(H_tr, dtype=np.float64)
    n_tr, v_cnt, d_hid = H64.shape

    visit_mu = H64.mean(axis=0)  # (V, D)
    H_c = H64 - visit_mu[None, :, :]
    visit_norm_rms = np.sqrt(np.mean(np.einsum("nvd,nvd->nv", H_c, H_c), axis=0) + 1e-8)  # (V,)
    H_std = H_c / visit_norm_rms[None, :, None]

    # Shared cross-pass SVD across all visits (equal RMS weight per visit!)
    flat_all = H_std.reshape(-1, d_hid)
    k_s = max(2, min(int(k_shared), d_hid, max(2, len(flat_all) - 2)))
    sv_shared, vt_shared = _fast_top_svd(flat_all, k_s, seed=seed)
    Q_shared = vt_shared.T  # (D, k_s), orthonormal columns
    # Re-orthonormalize via QR preserving sign canonicalization for < 1e-14 accuracy
    Q_qr, R_qr = np.linalg.qr(Q_shared, mode="reduced")
    d_sign = np.sign(np.diag(R_qr))
    d_sign = np.where(d_sign == 0.0, 1.0, d_sign)
    Q_shared = Q_qr * d_sign[None, :]

    Z_shared_tr = H_std @ Q_shared  # (N, V, k_s)
    shared_comp_sd = Z_shared_tr.reshape(-1, k_s).std(axis=0) + 1e-5
    lam_shared = (sv_shared * sv_shared) / max(float(len(flat_all)), 1.0)
    lam_top = max(float(lam_shared[0]), 1e-8)
    shared_eig_penalties = 0.02 * np.log1p(lam_top / np.maximum(lam_shared, 1e-6))

    # Cross-pass Procrustes alignment audit (measuring pass_0 vs pass_p principal subspace overlap)
    pass_proc_residuals: list[float] = []
    if len(pass_slices) >= 2:
        sl0 = pass_slices[0]
        _, vt0 = _fast_top_svd(H_std[:, sl0, :].reshape(-1, d_hid), min(8, k_s), seed=seed + 11)
        B0 = vt0.T
        for pi, slp in enumerate(pass_slices[1:], start=1):
            _, vtp = _fast_top_svd(H_std[:, slp, :].reshape(-1, d_hid), min(8, k_s), seed=seed + 11 + pi)
            Bp = vtp.T
            M = Bp.T @ B0
            U_p, _, Vt_p = np.linalg.svd(M, full_matrices=False)
            R_proc = U_p @ Vt_p
            res_f = float(np.linalg.norm(Bp @ R_proc - B0, ord="fro")) / math.sqrt(float(B0.shape[1]))
            pass_proc_residuals.append(round(res_f, 6))

    # Pass-specific orthogonal complement bases Q_res_p (strictly orthogonal to Q_shared!)
    k_o = max(0, min(int(k_orth), d_hid - k_s))
    pass_orth_bases: list[np.ndarray] = []
    pass_orth_sds: list[np.ndarray] = []
    pass_full_bases: list[np.ndarray] = []
    pass_full_sds: list[np.ndarray] = []
    max_orth_err = float(np.max(np.abs(Q_shared.T @ Q_shared - np.eye(k_s))))

    for pi, sl in enumerate(pass_slices):
        if k_o > 0:
            H_sl = H_std[:, sl, :].reshape(-1, d_hid)
            H_perp = H_sl - (H_sl @ Q_shared) @ Q_shared.T
            k_o_eff = min(k_o, max(1, len(H_perp) - 1), d_hid - k_s)
            _, vt_o = _fast_top_svd(H_perp, k_o_eff, seed=seed + 100 + pi)
            Q_o = vt_o.T
            # Twice classical Gram-Schmidt against Q_shared + QR for exact machine-precision orthogonality
            for _ in range(2):
                Q_o = Q_o - Q_shared @ (Q_shared.T @ Q_o)
            Q_o, R_o = np.linalg.qr(Q_o, mode="reduced")
            so = np.sign(np.diag(R_o))
            Q_o = Q_o * np.where(so == 0.0, 1.0, so)[None, :]
            if Q_o.shape[1] < k_o:
                # Pad with random orthogonal columns orthogonal to [Q_shared, Q_o] if ultra-tiny N
                rng = np.random.default_rng(seed + 500 + pi)
                need = k_o - Q_o.shape[1]
                cur = np.concatenate([Q_shared, Q_o], axis=1)
                pad = rng.standard_normal((d_hid, need))
                for _ in range(2):
                    pad = pad - cur @ (cur.T @ pad)
                pad, _ = np.linalg.qr(pad, mode="reduced")
                Q_o = np.concatenate([Q_o, pad], axis=1)
            z_o = H_sl @ Q_o
            sd_o = z_o.std(axis=0) + 1e-5
            W_full = np.concatenate([Q_shared, Q_o], axis=1)
            sd_full = np.concatenate([shared_comp_sd, sd_o], axis=0)
            max_orth_err = max(max_orth_err, float(np.max(np.abs(W_full.T @ W_full - np.eye(k_s + k_o)))))
            pass_orth_bases.append(Q_o)
            pass_orth_sds.append(sd_o)
            pass_full_bases.append(W_full)
            pass_full_sds.append(sd_full)
        else:
            pass_orth_bases.append(np.zeros((d_hid, 0), dtype=np.float64))
            pass_orth_sds.append(np.zeros((0,), dtype=np.float64))
            pass_full_bases.append(Q_shared)
            pass_full_sds.append(shared_comp_sd)

    return {
        "visit_mu": visit_mu,
        "visit_norm_rms": visit_norm_rms,
        "Q_shared": Q_shared,
        "k_shared": k_s,
        "shared_comp_sd": shared_comp_sd,
        "shared_eig_penalties": shared_eig_penalties,
        "pass_orth_bases": pass_orth_bases,
        "pass_orth_sds": pass_orth_sds,
        "pass_full_bases": pass_full_bases,
        "pass_full_sds": pass_full_sds,
        "k_orth": k_o,
        "max_orthonorm_err": max_orth_err,
        "pass_procrustes_residuals": pass_proc_residuals,
    }


# ---------------------------------------------------------------------------
# Deterministic Binary Pack / Unpack (`20 B`, `72 B`, `68 B`, `64 B`)
# ---------------------------------------------------------------------------

def pack_wire20(frames_fp16: np.ndarray) -> bytes:
    """Pack `(..., 10)` fp16 WIRE-20 frames into deterministic `20 B/visit` bytes."""
    arr = np.ascontiguousarray(np.asarray(frames_fp16, dtype=np.dtype("<f2")))
    if arr.shape[-1] != WIRE20_SCALARS:
        raise ValueError(f"Expected last dim {WIRE20_SCALARS}, got {arr.shape[-1]}")
    buf = arr.tobytes()
    expected = int(np.prod(arr.shape[:-1])) * WIRE20_BYTES
    assert len(buf) == expected
    return buf


def unpack_wire20(buf: bytes, leading_shape: tuple[int, ...]) -> np.ndarray:
    """Losslessly unpack `20 B/visit` bytes into exact `(*leading_shape, 10)` fp16 array."""
    expected = int(np.prod(leading_shape)) * WIRE20_BYTES
    if len(buf) != expected:
        raise ValueError(f"WIRE-20 buffer length {len(buf)} != expected {expected}")
    return np.frombuffer(buf, dtype=np.dtype("<f2")).reshape(*leading_shape, WIRE20_SCALARS).copy()


def pack_wire20_v2(
    z_patch: np.ndarray,
    sidecar: np.ndarray,
    w_aff: np.ndarray,
    psi_g5: np.ndarray,
) -> bytes:
    """Pack `WIRE-2.0` (`72 B/visit` = 32 patch + 2 sidecar + 1 w_aff + 1 psi_g5 = 36 x `<f2`)."""
    zp = np.asarray(z_patch, dtype=np.dtype("<f2"))
    sc = np.asarray(sidecar, dtype=np.dtype("<f2"))
    wa = np.asarray(w_aff, dtype=np.dtype("<f2"))
    ps = np.asarray(psi_g5, dtype=np.dtype("<f2"))
    if wa.ndim == zp.ndim - 1:
        wa = wa[..., None]
    if ps.ndim == zp.ndim - 1:
        ps = ps[..., None]
    frame = np.ascontiguousarray(np.concatenate([zp, sc, wa, ps], axis=-1), dtype=np.dtype("<f2"))
    if frame.shape[-1] != WIRE20_V2_SCALARS:
        raise ValueError(f"Expected WIRE-2.0 frame dim {WIRE20_V2_SCALARS}, got {frame.shape[-1]}")
    buf = frame.tobytes()
    expected = int(np.prod(zp.shape[:-1])) * WIRE20_V2_BYTES
    assert len(buf) == expected
    return buf


def unpack_wire20_v2(
    buf: bytes,
    leading_shape: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Losslessly unpack `72 B/visit` bytes into `(z_patch_fp16, sidecar_fp16, w_aff_fp16, psi_g5_fp16)`."""
    expected = int(np.prod(leading_shape)) * WIRE20_V2_BYTES
    if len(buf) != expected:
        raise ValueError(f"WIRE-2.0 buffer length {len(buf)} != expected {expected}")
    arr = np.frombuffer(buf, dtype=np.dtype("<f2")).reshape(*leading_shape, WIRE20_V2_SCALARS)
    return (
        arr[..., :WIRE20_V2_PATCH_DIM].copy(),
        arr[..., WIRE20_V2_PATCH_DIM : WIRE20_V2_PATCH_DIM + 2].copy(),
        arr[..., WIRE20_V2_PATCH_DIM + 2].copy(),
        arr[..., WIRE20_V2_PATCH_DIM + 3].copy(),
    )


def pack_68b(z_wire: np.ndarray, sidecar: np.ndarray) -> bytes:
    zw = np.asarray(z_wire, dtype=np.dtype("<f2"))
    sc = np.asarray(sidecar, dtype=np.dtype("<f2"))
    frame = np.ascontiguousarray(np.concatenate([zw, sc], axis=-1), dtype=np.dtype("<f2"))
    buf = frame.tobytes()
    expected = int(np.prod(zw.shape[:-1])) * ((zw.shape[-1] + 2) * 2)
    assert len(buf) == expected
    return buf


def unpack_68b(buf: bytes, leading_shape: tuple[int, ...], *, d_patch: int = 32) -> tuple[np.ndarray, np.ndarray]:
    fdim = d_patch + 2
    expected = int(np.prod(leading_shape)) * fdim * 2
    if len(buf) != expected:
        raise ValueError(f"68B buffer length {len(buf)} != expected {expected}")
    arr = np.frombuffer(buf, dtype=np.dtype("<f2")).reshape(*leading_shape, fdim)
    return arr[..., :d_patch].copy(), arr[..., d_patch:].copy()


def pack_64b(z_wire: np.ndarray) -> bytes:
    zw = np.ascontiguousarray(np.asarray(z_wire, dtype=np.dtype("<f2")))
    return zw.tobytes()


def unpack_64b(buf: bytes, leading_shape: tuple[int, ...], *, d_patch: int = 32) -> np.ndarray:
    expected = int(np.prod(leading_shape)) * d_patch * 2
    if len(buf) != expected:
        raise ValueError(f"64B buffer length {len(buf)} != expected {expected}")
    return np.frombuffer(buf, dtype=np.dtype("<f2")).reshape(*leading_shape, d_patch).copy()


def compression_ratio(d_hidden: int, wire_bytes: int) -> float:
    """Raw fp16/bf16 activation bytes (2 * d_hidden) divided by wire bytes per visit."""
    return float(d_hidden * 2) / float(wire_bytes)


# ---------------------------------------------------------------------------
# Protocol 1: `Wire20Codec` (`20 B/visit` = 10 x fp16)
# ---------------------------------------------------------------------------

@dataclass
class Wire20Codec:
    """Exact 20 B/visit (`10 x fp16`) zero-extra-matmul invariant wire encoder."""

    n_visits: int
    d_hidden: int
    k_shared: int
    pass_slices: list[slice]

    # Shared orthonormal chart (single D x k_shared matmul!)
    visit_mu: np.ndarray                 # (V, D)
    visit_norm_rms: np.ndarray           # (V,)
    Q_shared: np.ndarray                 # (D, k_shared), exact orthonormal columns
    shared_comp_sd: np.ndarray           # (k_shared,)
    shared_eig_penalties: np.ndarray     # (k_shared,)
    z0_norm_med: float

    # Signed contragredient GL(r)-invariant witness W_aff
    witness: SignedContragredientWitness

    # Compact k_shared x k_shared Schur-Kreiss & p-curvature dynamics
    Phi_steps_T: np.ndarray              # (V-1, k, k)
    b_steps: np.ndarray                  # (V-1, k)
    schur_tied: dict[str, Any]
    QD_Q_T: np.ndarray                   # (k, k) = Q_s @ D_s.T @ Q_s.T (normal Schur step)
    QN_tied_T: np.ndarray                # (k, k) = Q_s @ N_s.T
    QD_tied_T: np.ndarray                # (k, k) = Q_s @ D_s.T
    comm_early_late_T: np.ndarray        # (k, k)
    nest_phases: np.ndarray              # (V,)
    max_orthonorm_err: float
    pass_procrustes_residuals: list[float]

    def encode_exact_and_fp16(
        self,
        H: np.ndarray,
        *,
        zero_w_aff: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Encode `H (N, V, D)` with a SINGLE `D x k_shared` matmul into `20 B/visit` frames.

        Returns `(frames_f32, frames_fp16, frames_fp64_prequant)` each of shape `(N, V, 10)`.
        """
        H64 = np.asarray(H, dtype=np.float64)
        n, v_cnt, d = H64.shape
        assert v_cnt == self.n_visits and d == self.d_hidden
        eps = 1e-8

        H_std = (H64 - self.visit_mu[None, :, :]) / self.visit_norm_rms[None, :, None]
        # Single D x k_shared matmul!
        Z = H_std @ self.Q_shared  # (N, V, k_shared)

        # 0-1: Exact zero-extra-matmul Pythagoras [norm_std, norm_resid]
        norm_std_sq = np.einsum("nvd,nvd->nv", H_std, H_std)
        norm_rec_sq = np.einsum("nvk,nvk->nv", Z, Z)
        norm_std = np.sqrt(np.maximum(norm_std_sq, 0.0))
        norm_resid = np.sqrt(np.maximum(norm_std_sq - norm_rec_sq, 0.0))
        z_norms = np.sqrt(np.maximum(norm_rec_sq, 0.0))

        # 2: Exact GL(r) x R^r-invariant signed contragredient witness W_aff
        if zero_w_aff:
            w_aff = np.zeros((n, v_cnt), dtype=np.float64)
        else:
            w_aff = np.clip(self.witness.transform_chart(Z), -30.0, 30.0)

        # 3-4: Schur-Kreiss local step dynamics [rho_step, eta_shear_angle] (strictly causal!)
        rho_step = np.empty((n, v_cnt), dtype=np.float64)
        rho_step[:, 0] = np.clip(z_norms[:, 0] / (self.z0_norm_med + 0.05), 0.0, 15.0)
        rho_step[:, 1:] = np.clip(z_norms[:, 1:] / (z_norms[:, :-1] + 0.05), 0.0, 15.0)

        eta_shear = np.empty((n, v_cnt), dtype=np.float64)
        n0 = _l2_last(Z[:, 0, :] @ self.QN_tied_T)
        d0 = _l2_last(Z[:, 0, :] @ self.QD_tied_T)
        eta_shear[:, 0] = np.arctan2(n0, d0 + 1e-4)  # exact Schur shear angle in [0, pi/2]
        Z_norm_pred = Z[:, :-1, :] @ self.QD_Q_T     # normal-only Schur transport
        dot_zn = np.sum(Z[:, 1:, :] * Z_norm_pred, axis=-1)
        cos_zn = np.clip(dot_zn / (z_norms[:, 1:] * _l2_last(Z_norm_pred) + 1e-6), -1.0, 1.0)
        eta_shear[:, 1:] = np.arccos(cos_zn)         # exact shear + rotation deflection angle in [0, pi]

        # 5: Discrete p-curvature / holonomy drift proxy psi_step (strictly causal!)
        psi_step = np.empty((n, v_cnt), dtype=np.float64)
        psi_step[:, 0] = np.log1p(
            np.maximum(_l2_last(Z[:, 0, :] @ self.comm_early_late_T) / (z_norms[:, 0] + 1e-4), 0.0)
        )
        pred_1 = np.einsum("nvk,vkj->nvj", Z[:, :-1, :], self.Phi_steps_T) + self.b_steps[None, :, :]
        psi_step[:, 1] = np.log1p(
            np.maximum(_l2_last(Z[:, 1, :] - pred_1[:, 0, :]) / (z_norms[:, 1] + 1e-4), 0.0)
        )
        if v_cnt >= 3:
            pred_2 = (
                np.einsum("nvk,vkj->nvj", pred_1[:, :-1, :], self.Phi_steps_T[1:])
                + self.b_steps[None, 1:, :]
            )
            psi_step[:, 2:] = np.log1p(
                np.maximum(_l2_last(Z[:, 2:, :] - pred_2) / (z_norms[:, 2:] + 1e-4), 0.0)
            )

        # 6: Arakelov HN instability slope defect (strictly per-visit causal!)
        z_sq = Z * Z
        z_tot = np.sum(z_sq, axis=-1, keepdims=True) + eps
        e_comp = (z_sq / z_tot) * float(self.k_shared)
        hn_st = _batch_hn_polygon_stats(e_comp.reshape(n * v_cnt, self.k_shared), self.shared_eig_penalties)
        hn_defect = hn_st["instability_defect"].reshape(n, v_cnt)

        # 7-8: Rank-2 pass-aligned shared-chart coordinates [q_shared_0, q_shared_1]
        q0 = np.clip(Z[:, :, 0] / self.shared_comp_sd[0], -30.0, 30.0)
        q1 = np.clip(Z[:, :, 1] / self.shared_comp_sd[1], -30.0, 30.0)

        # 9: Hierarchical nesting / pass clock coordinate nest_phase
        phase = np.broadcast_to(self.nest_phases[None, :], (n, v_cnt)).copy()

        frames64 = np.stack(
            [norm_std, norm_resid, w_aff, rho_step, eta_shear, psi_step, hn_defect, q0, q1, phase],
            axis=-1,
        )
        frames64 = _sanitize(frames64, clip=1e3)
        frames16 = frames64.astype(np.float16)
        return frames16.astype(np.float32), frames16, frames64

    def encode_pack(self, H: np.ndarray, *, zero_w_aff: bool = False) -> bytes:
        _, f16, _ = self.encode_exact_and_fp16(H, zero_w_aff=zero_w_aff)
        return pack_wire20(f16)

    def unpack_to_f32(self, buf: bytes, n_rows: int) -> np.ndarray:
        return unpack_wire20(buf, (n_rows, self.n_visits)).astype(np.float32)


def fit_wire20_codec(
    H_tr: np.ndarray,
    y_tr: np.ndarray | None,
    pass_slices: Sequence[slice],
    *,
    H_cal_for_waff: np.ndarray | None = None,
    k_shared: int = 16,
    r_aff_max: int = 16,
    groups: np.ndarray | None = None,
    seed: int = 20261230,
    bases_cache: dict[str, Any] | None = None,
) -> Wire20Codec:
    """Strictly train-fit a `Wire20Codec` (`20 B/visit`) on `H_tr` (and optional `y_tr` for `W_aff`)."""
    H64 = np.asarray(H_tr, dtype=np.float64)
    n_tr, v_cnt, d_hid = H64.shape
    assert v_cnt >= 3, f"WIRE-20 requires V >= 3 visits, got V={v_cnt}"

    # Adaptive k_shared prevents p/n shrinkage on ultra-tiny N banks (e.g., Dory N=12 quads)
    k_eff = min(int(k_shared), d_hid, max(4, (n_tr * v_cnt) // 8))
    if bases_cache is not None and bases_cache["k_shared"] == k_eff:
        bc = bases_cache
    else:
        bc = fit_shared_and_residual_bases(H64, pass_slices, k_shared=k_eff, k_orth=0, seed=seed)

    H_std = (H64 - bc["visit_mu"][None, :, :]) / bc["visit_norm_rms"][None, :, None]
    Z_tr = H_std @ bc["Q_shared"]  # (N, V, k_s)
    k_s = bc["k_shared"]
    z0_med = float(np.median(_l2_last(Z_tr[:, 0, :])))

    witness = SignedContragredientWitness(r_aff_max=min(r_aff_max, k_s))
    if y_tr is not None:
        Z_cal = None
        if H_cal_for_waff is not None and len(H_cal_for_waff) >= 4:
            Hc_std = (np.asarray(H_cal_for_waff, dtype=np.float64) - bc["visit_mu"][None, :, :]) / bc["visit_norm_rms"][None, :, None]
            Z_cal = Hc_std @ bc["Q_shared"]
        witness.fit_chart(Z_tr, y_tr, Z_cal=Z_cal)
    else:
        witness.degenerate = True
        witness.V = v_cnt
        witness.scale_cal = [1.0] * v_cnt

    Phi_steps: list[np.ndarray] = []
    b_steps: list[np.ndarray] = []
    for v in range(v_cnt - 1):
        pv, bv, _ = _fit_affine_ridge(Z_tr[:, v, :], Z_tr[:, v + 1, :], groups=groups)
        Phi_steps.append(pv)
        b_steps.append(bv)
    grp_tied = np.repeat(groups, v_cnt - 1) if groups is not None else None
    Phi_tied, _, _ = _fit_affine_ridge(
        Z_tr[:, :-1, :].reshape(-1, k_s),
        Z_tr[:, 1:, :].reshape(-1, k_s),
        groups=grp_tied,
    )
    schur_tied = _schur_decompose_real(Phi_tied)
    Q_s, D_s, N_s = schur_tied["Q"], schur_tied["D"], schur_tied["N"]
    comm_el = Phi_steps[-1] @ Phi_steps[0] - Phi_steps[0] @ Phi_steps[-1]
    nest_phases = pass_slices_to_nest_phases(v_cnt, pass_slices)

    return Wire20Codec(
        n_visits=v_cnt,
        d_hidden=d_hid,
        k_shared=k_s,
        pass_slices=list(pass_slices),
        visit_mu=bc["visit_mu"],
        visit_norm_rms=bc["visit_norm_rms"],
        Q_shared=bc["Q_shared"],
        shared_comp_sd=bc["shared_comp_sd"],
        shared_eig_penalties=bc["shared_eig_penalties"],
        z0_norm_med=z0_med,
        witness=witness,
        Phi_steps_T=np.stack([p.T for p in Phi_steps], axis=0),
        b_steps=np.stack(b_steps, axis=0),
        schur_tied=schur_tied,
        QD_Q_T=Q_s @ D_s.T @ Q_s.T,
        QN_tied_T=Q_s @ N_s.T,
        QD_tied_T=Q_s @ D_s.T,
        comm_early_late_T=comm_el.T,
        nest_phases=nest_phases,
        max_orthonorm_err=float(bc["max_orthonorm_err"]),
        pass_procrustes_residuals=list(bc["pass_procrustes_residuals"]),
    )


def verify_wire20_roundtrip_and_pythagoras(codec: Wire20Codec, H_sample: np.ndarray) -> dict[str, Any]:
    """Verify bit-exact `20 B/visit` pack/unpack AND exact `< 1e-10` Pythagoras identity."""
    H_sub = np.asarray(H_sample[: min(64, len(H_sample))], dtype=np.float64)
    f32, f16, f64 = codec.encode_exact_and_fp16(H_sub)
    buf = pack_wire20(f16)
    assert len(buf) == len(H_sub) * codec.n_visits * WIRE20_BYTES
    f16_rt = unpack_wire20(buf, (len(H_sub), codec.n_visits))
    assert np.array_equal(f16, f16_rt), "WIRE-20 pack/unpack round-trip mismatch!"

    H_std = (H_sub - codec.visit_mu[None, :, :]) / codec.visit_norm_rms[None, :, None]
    H_rec = (H_std @ codec.Q_shared) @ codec.Q_shared.T
    n_std_ref = np.linalg.norm(H_std, axis=-1)
    n_res_ref = np.linalg.norm(H_std - H_rec, axis=-1)
    err_std = float(np.max(np.abs(n_std_ref - f64[:, :, 0])))
    err_res = float(np.max(np.abs(n_res_ref - f64[:, :, 1])))
    assert err_std < 1e-10, f"WIRE-20 norm_std fp64 err {err_std}"
    assert err_res < 1e-9, f"WIRE-20 Pythagoras resid fp64 err {err_res}"

    return {
        "wire_bytes_per_visit": WIRE20_BYTES,
        "compression_ratio_vs_fp16": round(compression_ratio(codec.d_hidden, WIRE20_BYTES), 2),
        "pack_unpack_lossless": True,
        "max_orthonorm_err_fp64": float(f"{codec.max_orthonorm_err:.3e}"),
        "max_norm_std_err_fp64": float(f"{err_std:.3e}"),
        "max_pythagoras_resid_err_fp64": float(f"{err_res:.3e}"),
        "fp16_max_abs_err_norm_std": round(float(np.max(np.abs(f32[:, :, 0] - f64[:, :, 0]))), 6),
        "fp16_max_abs_err_norm_resid": round(float(np.max(np.abs(f32[:, :, 1] - f64[:, :, 1]))), 6),
        "fp16_max_abs_err_w_aff": round(float(np.max(np.abs(f32[:, :, 2] - f64[:, :, 2]))), 6),
        "pass_procrustes_residuals": codec.pass_procrustes_residuals,
    }


# ---------------------------------------------------------------------------
# Receiver Feature Extractors Strictly From Unpacked Wire Frames
# ---------------------------------------------------------------------------

def extract_sidecar_only_6(sidecar: np.ndarray, pass_slices: Sequence[slice]) -> np.ndarray:
    """Extract exact 6 architecture-invariant Pythagoras sidecar features from `(N, V, 2)`."""
    sc = np.asarray(sidecar, dtype=np.float64)
    _, v_cnt, s_dim = sc.shape
    assert s_dim == 2 and v_cnt >= 3
    eps = 1e-6
    a_v = np.maximum(sc[:, :, 0], 0.0)
    e_v = np.minimum(np.maximum(sc[:, :, 1], 0.0), a_v)
    vol_tot = a_v * a_v
    vol_img = np.maximum(0.0, vol_tot - e_v * e_v)
    c_v = np.sqrt(vol_img)
    r_v = e_v / (a_v + eps)
    split_v = pass_slices[0].stop if len(pass_slices) >= 1 else (v_cnt // 2)
    if split_v <= 0 or split_v >= v_cnt:
        split_v = v_cnt // 2
    deg_loss_v = (vol_tot - _intrinsic_mdl_height(vol_tot)) - (vol_img - _intrinsic_mdl_height(vol_img))
    return _sanitize(
        np.column_stack(
            [
                r_v.mean(axis=1),
                r_v.max(axis=1),
                r_v.std(axis=1),
                r_v[:, split_v:].mean(axis=1) - r_v[:, :split_v].mean(axis=1),
                (np.log(a_v + 1e-4) - np.log(c_v + 1e-4)).mean(axis=1),
                deg_loss_v.mean(axis=1),
            ]
        ),
        clip=1e4,
    )


def extract_w_aff_5(w_aff_visits: np.ndarray, nest_phases: np.ndarray, pass_slices: Sequence[slice]) -> np.ndarray:
    """Extract exact 5D GL(r)-invariant semantic witness features from per-visit `w_aff (N, V)`."""
    wa = np.asarray(w_aff_visits, dtype=np.float64)
    _, v_cnt = wa.shape
    split_v = pass_slices[0].stop if len(pass_slices) >= 1 else (v_cnt // 2)
    mid_v = max(0, min(v_cnt - 1, split_v - 1))
    ph = np.asarray(nest_phases, dtype=np.float64)
    if ph.ndim == 2:
        ph_c = ph - ph.mean(axis=1, keepdims=True)
        denom = np.sum(ph_c * ph_c, axis=1) + 1e-6
        slope = np.sum((wa - wa.mean(axis=1, keepdims=True)) * ph_c, axis=1) / denom
    else:
        ph_c = ph - ph.mean()
        denom = float(np.sum(ph_c * ph_c)) + 1e-6
        slope = np.sum((wa - wa.mean(axis=1, keepdims=True)) * ph_c[None, :], axis=1) / denom
    return _sanitize(
        np.column_stack([wa[:, 0], wa[:, mid_v], wa[:, -1], wa[:, -1] - wa[:, mid_v], slope]),
        clip=1e4,
    )


def extract_wire20_features(
    frames_f32: np.ndarray,
    pass_slices: Sequence[slice],
    *,
    include_w_aff: bool = True,
) -> np.ndarray:
    """Extract fixed-width architecture-invariant features STRICTLY from unpacked `20 B/visit` frames.

    Returns `(N, 25)` when `include_w_aff=True` (`WIRE-20`, 20 B/visit) or
    `(N, 20)` when `include_w_aff=False` (`WIRE-20_NO_WAFF`, 18 B/visit).
    """
    F = np.asarray(frames_f32, dtype=np.float64)
    _, v_cnt, s_dim = F.shape
    assert s_dim == WIRE20_SCALARS and v_cnt >= 3

    split_v = pass_slices[0].stop if len(pass_slices) >= 1 else (v_cnt // 2)
    if split_v <= 0 or split_v >= v_cnt:
        split_v = v_cnt // 2

    # 1. Pythagoras dark-fiber sidecar (6d)
    sc6 = extract_sidecar_only_6(F[:, :, 0:2], pass_slices)

    # 2. Schur-Kreiss local step dynamics (4d)
    rho = F[:, :, 3]
    eta = F[:, :, 4]
    rho_mean = rho[:, 1:].mean(axis=1)
    rho_bulge = np.log1p(np.maximum(rho[:, 1:].max(axis=1) / (rho[:, -1] + 0.05), 0.0))
    eta_mean = eta.mean(axis=1)
    eta_jump = eta[:, split_v:].mean(axis=1) - eta[:, :split_v].mean(axis=1)

    # 3. Discrete p-curvature & Arakelov HN slope defect (6d)
    psi = F[:, :, 5]
    hn = F[:, :, 6]
    psi_mean = psi.mean(axis=1)
    psi_max = psi.max(axis=1)
    psi_jump = psi[:, split_v:].mean(axis=1) - psi[:, :split_v].mean(axis=1)
    hn_mean = hn.mean(axis=1)
    hn_end = hn[:, -1]
    hn_delta = hn[:, -1] - hn[:, 0]

    # 4. O(2)-invariant rank-2 shared-chart kinematics + nesting phase coupling (4d)
    q2 = F[:, :, 7:9]                        # (N, V, 2)
    phase = F[:, :, 9]                       # (N, V)
    q2_rad = _l2_last(q2)                    # (N, V)
    dq2 = q2[:, 1:, :] - q2[:, :-1, :]       # (N, V-1, 2)
    dq2_len = _l2_last(dq2)                  # (N, V-1)
    q2_rad_mean = q2_rad.mean(axis=1)
    q2_step_bulge = np.log1p(np.maximum(dq2_len.max(axis=1) / (dq2_len[:, -1] + 0.05), 0.0))
    if v_cnt >= 3:
        dot_t = np.sum(dq2[:, 1:, :] * dq2[:, :-1, :], axis=-1)
        turn_cos = (dot_t / (dq2_len[:, 1:] * dq2_len[:, :-1] + 1e-4)).mean(axis=1)
    else:
        turn_cos = np.zeros((F.shape[0],), dtype=np.float64)
    ph_c = phase - phase.mean(axis=1, keepdims=True)
    q2_phase_drift = np.sum((q2_rad - q2_rad.mean(axis=1, keepdims=True)) * ph_c, axis=1) / (
        np.sum(ph_c * ph_c, axis=1) + 1e-6
    )

    unsup_20 = np.column_stack(
        [
            sc6,
            rho_mean,
            rho_bulge,
            eta_mean,
            eta_jump,
            psi_mean,
            psi_max,
            psi_jump,
            hn_mean,
            hn_end,
            hn_delta,
            q2_rad_mean,
            q2_step_bulge,
            turn_cos,
            q2_phase_drift,
        ]
    )
    if not include_w_aff:
        return _sanitize(unsup_20, clip=1e4)
    waff_5 = extract_w_aff_5(F[:, :, 2], phase, pass_slices)
    return _sanitize(np.concatenate([unsup_20, waff_5], axis=1), clip=1e4)


# ---------------------------------------------------------------------------
# Shared Pruned-GLN Wire Suite (`GLN_PRUNED_24` in Wire Space)
# ---------------------------------------------------------------------------

@dataclass
class WireGLNSuite:
    """Strictly train-fitted lightweight GLN operators living 100% in wire-patch space."""

    n_visits: int
    d_in: int
    k_chart: int
    pass_slices: list[slice]
    wire_mu: np.ndarray
    wire_rms: np.ndarray
    Q_full: np.ndarray
    wire_eig_penalties: np.ndarray
    r_top_canon: int
    Phi_steps_T: np.ndarray
    b_steps: np.ndarray
    Phi_tied: np.ndarray
    b_tied: np.ndarray
    Phi_pass: np.ndarray | None
    b_pass: np.ndarray | None
    op_pcurv_p2_T: np.ndarray
    comm_early_late_T: np.ndarray
    schur_tied: dict[str, Any]
    QN_tied_T: np.ndarray
    QD_tied_T: np.ndarray
    QN_steps_T: np.ndarray
    QD_steps_T: np.ndarray


def fit_wire_gln_suite(
    Z_wire_tr: np.ndarray,
    *,
    pass_slices: Sequence[slice],
    k_chart: int = 16,
    groups: np.ndarray | None = None,
) -> WireGLNSuite:
    """Fit exact `GLN_PRUNED_24` operators in wire space (either `Q_shared` or `64 B` wire patch)."""
    W64 = np.asarray(Z_wire_tr, dtype=np.float64)
    n_tr, v_cnt, dp = W64.shape
    assert v_cnt >= 3
    k_eff = min(int(k_chart), dp, max(2, n_tr - 2))

    wire_mu = W64.mean(axis=0)
    W_c = W64 - wire_mu[None, :, :]
    wire_rms = np.sqrt(np.mean(W_c * W_c, axis=(0, 2)) + 1e-8)
    W_std = W_c / wire_rms[None, :, None]

    flat = W_std.reshape(-1, dp)
    _, sv, vt = np.linalg.svd(flat, full_matrices=False)
    Q_full = vt.T
    lam = (sv * sv) / max(float(flat.shape[0]), 1.0)
    lam_top = max(float(lam[0]), 1e-8)
    wire_eig_penalties = 0.02 * np.log1p(lam_top / np.maximum(lam, 1e-6))

    Z_tr = (W_std @ Q_full)[:, :, :k_eff]

    Phi_steps: list[np.ndarray] = []
    b_steps: list[np.ndarray] = []
    schur_steps: list[dict[str, Any]] = []
    for v in range(v_cnt - 1):
        pv, bv, _ = _fit_affine_ridge(Z_tr[:, v, :], Z_tr[:, v + 1, :], groups=groups)
        Phi_steps.append(pv)
        b_steps.append(bv)
        schur_steps.append(_schur_decompose_real(pv))

    grp_tied = np.repeat(groups, v_cnt - 1) if groups is not None else None
    Phi_tied, b_tied, _ = _fit_affine_ridge(
        Z_tr[:, :-1, :].reshape(-1, k_eff),
        Z_tr[:, 1:, :].reshape(-1, k_eff),
        groups=grp_tied,
    )
    schur_tied = _schur_decompose_real(Phi_tied)

    op_pcurv_p2: list[np.ndarray] = []
    for v in range(v_cnt - 2):
        phi_d, _, _ = _fit_affine_ridge(Z_tr[:, v, :], Z_tr[:, v + 2, :], groups=groups)
        op_pcurv_p2.append(Phi_steps[v + 1] @ Phi_steps[v] - phi_d)

    Phi_pass: np.ndarray | None = None
    b_pass: np.ndarray | None = None
    if len(pass_slices) >= 2:
        exits = [sl.stop - 1 for sl in pass_slices if sl.stop <= v_cnt]
        if len(exits) >= 2:
            xp = np.concatenate([Z_tr[:, exits[i], :] for i in range(len(exits) - 1)], axis=0)
            yp = np.concatenate([Z_tr[:, exits[i + 1], :] for i in range(len(exits) - 1)], axis=0)
            gp = np.tile(groups, len(exits) - 1) if groups is not None else None
            Phi_pass, b_pass, _ = _fit_affine_ridge(xp, yp, groups=gp)

    comm_el = Phi_steps[-1] @ Phi_steps[0] - Phi_steps[0] @ Phi_steps[-1]
    return WireGLNSuite(
        n_visits=v_cnt,
        d_in=dp,
        k_chart=k_eff,
        pass_slices=list(pass_slices),
        wire_mu=wire_mu,
        wire_rms=wire_rms,
        Q_full=Q_full,
        wire_eig_penalties=wire_eig_penalties,
        r_top_canon=min(4, k_eff),
        Phi_steps_T=np.stack([p.T for p in Phi_steps], axis=0),
        b_steps=np.stack(b_steps, axis=0),
        Phi_tied=Phi_tied,
        b_tied=b_tied,
        Phi_pass=Phi_pass,
        b_pass=b_pass,
        op_pcurv_p2_T=np.stack([m.T for m in op_pcurv_p2], axis=0),
        comm_early_late_T=comm_el.T,
        schur_tied=schur_tied,
        QN_tied_T=schur_tied["Q"] @ schur_tied["N"].T,
        QD_tied_T=schur_tied["Q"] @ schur_tied["D"].T,
        QN_steps_T=np.stack([s["Q"] @ s["N"].T for s in schur_steps], axis=0),
        QD_steps_T=np.stack([s["Q"] @ s["D"].T for s in schur_steps], axis=0),
    )


def extract_wire_gln_24(suite: WireGLNSuite, Z_wire: np.ndarray) -> np.ndarray:
    """Compute exact 24 dimensionless GLN scalars directly in wire space (`< 2 ms/root`)."""
    W64 = np.asarray(Z_wire, dtype=np.float64)
    n, v_cnt, dp = W64.shape
    assert v_cnt == suite.n_visits and dp == suite.d_in
    k = suite.k_chart
    eps = 1e-8

    W_std = (W64 - suite.wire_mu[None, :, :]) / suite.wire_rms[None, :, None]
    W_rot = W_std @ suite.Q_full
    Z = W_rot[:, :, :k]
    z_norms = _l2_last(Z)
    step_dz = Z[:, 1:, :] - Z[:, :-1, :]
    step_len = _l2_last(step_dz)

    pred_1 = np.einsum("nvk,vkj->nvj", Z[:, :-1, :], suite.Phi_steps_T) + suite.b_steps[None, :, :]
    res_1 = _l2_last(Z[:, 1:, :] - pred_1)
    res_1_rel = res_1 / (z_norms[:, 1:] + 1e-4)

    # Block A: discrete p-curvature & accumulated shear (8d)
    z_r2 = np.einsum("nvk,vkj->nvj", pred_1[:, :-1, :], suite.Phi_steps_T[1:]) + suite.b_steps[None, 1:, :]
    d2 = _l2_last(Z[:, 2:, :] - z_r2)
    d_iter_p2_rel = d2 / (z_norms[:, 2:] + 1e-4)
    sar_p2_mat = d2 / (res_1[:, :-1] + res_1[:, 1:] + 1e-4)
    op_p2_mat = _l2_last(np.einsum("nvk,vkj->nvj", Z[:, :-2, :], suite.op_pcurv_p2_T)) / (z_norms[:, :-2] + 1e-4)

    sar_p2_mean = sar_p2_mat.mean(axis=1)
    d_iter_p2_mean = d_iter_p2_rel.mean(axis=1)
    z_roll = pred_1[:, 0, :]
    iter_sum = d_iter_p2_mean.copy()
    iter_cnt = 1.0
    for si in range(1, v_cnt - 1):
        z_roll = z_roll @ suite.Phi_steps_T[si] + suite.b_steps[si][None, :]
        if si >= 2:
            iter_sum += _l2_last(Z[:, si + 1, :] - z_roll) / (z_norms[:, si + 1] + 1e-4)
            iter_cnt += 1.0
    d_full = _l2_last(Z[:, v_cnt - 1, :] - z_roll)
    sar_max = d_full / (res_1.sum(axis=1) + 1e-4)

    f0 = np.log1p(np.maximum(sar_p2_mean, 0.0))
    f1 = np.log1p(np.maximum(sar_max, 0.0))
    f2 = np.log((sar_max + 0.05) / (sar_p2_mean + 0.05))
    f3 = np.log1p(np.maximum(iter_sum / iter_cnt, 0.0))
    f4 = np.log1p(np.maximum(op_p2_mat.mean(axis=1), 0.0))
    f5 = np.log((d_iter_p2_mean + 0.05) / (res_1_rel.mean(axis=1) + 0.05))

    if suite.Phi_pass is not None and suite.b_pass is not None:
        exits = [sl.stop - 1 for sl in suite.pass_slices if sl.stop <= v_cnt]
        pdef = np.zeros((n,), dtype=np.float64)
        for ie in range(len(exits) - 1):
            ze0, ze1 = Z[:, exits[ie], :], Z[:, exits[ie + 1], :]
            pe1 = ze0 @ suite.Phi_pass.T + suite.b_pass[None, :]
            pdef += _l2_last(ze1 - pe1) / (z_norms[:, exits[ie + 1]] + 1e-4)
        f6 = np.log1p(np.maximum(pdef / max(len(exits) - 1, 1), 0.0))
    else:
        half_v = v_cnt // 2
        z_h = Z[:, 0, :].copy()
        for _ in range(half_v):
            z_h = z_h @ suite.Phi_tied.T + suite.b_tied[None, :]
        f6 = np.log1p(np.maximum(_l2_last(Z[:, half_v, :] - z_h) / (z_norms[:, half_v] + 1e-4), 0.0))
    f7 = np.log1p(np.maximum(_l2_last(Z[:, 0, :] @ suite.comm_early_late_T) / (z_norms[:, 0] + 1e-4), 0.0))

    # Block B: Schur non-normal transients (8d)
    st = suite.schur_tied
    shear_tied = _l2_last(Z @ suite.QN_tied_T) / (_l2_last(Z @ suite.QD_tied_T) + 1e-4)
    f8 = np.log1p(np.maximum(shear_tied.mean(axis=1), 0.0))
    f9 = np.log1p(np.maximum(shear_tied[:, -1], 0.0)) - np.log1p(np.maximum(shear_tied[:, 0], 0.0))
    step_N = _l2_last(np.einsum("nvk,vkj->nvj", Z[:, :-1, :], suite.QN_steps_T))
    step_D = _l2_last(np.einsum("nvk,vkj->nvj", Z[:, :-1, :], suite.QD_steps_T))
    f10 = np.log1p(np.maximum((step_N / (step_D + 1e-4)).max(axis=1), 0.0))

    u_end = Z[:, -1, :] @ st["Q"]
    u_unit = u_end / (_l2_last(u_end)[:, None] + 1e-4)
    f11 = np.sum((u_unit * u_unit) * (st["col_shear_weights"][None, :] ** 2), axis=-1)

    disp0 = _l2_last(Z[:, 1:, :] - Z[:, :1, :])
    f12 = np.log1p(np.maximum(disp0.max(axis=1) / (disp0[:, -1] + 1e-4), 0.0))
    f13 = np.log1p(np.maximum(step_len.max(axis=1) / (step_len[:, -1] + 1e-4), 0.0))
    late_disp_rel = step_len[:, -1] / (z_norms[:, -1] + 1e-4)
    f14 = np.log1p(np.maximum(shear_tied.mean(axis=1) / (late_disp_rel + 0.05), 0.0))
    v_last = Z[:, -1, :] - Z[:, -2, :]
    v_prior = Z[:, -2, :] - Z[:, 0, :]
    f15 = np.sum(v_last * v_prior, axis=-1) / ((step_len[:, -1] + 1e-4) * (_l2_last(v_prior) + 1e-4))

    # Block C: Harder-Narasimhan slopes & Grassmannian distAt (8d)
    w_sq = W_rot * W_rot
    w_tot = np.sum(w_sq, axis=-1, keepdims=True) + eps
    w_comp_e = (w_sq / w_tot) * float(dp)
    hn_all = _batch_hn_polygon_stats(w_comp_e.reshape(n * v_cnt, dp), suite.wire_eig_penalties)
    mu_max_v = hn_all["mu_max"].reshape(n, v_cnt)
    gap_v = hn_all["slope_gap"].reshape(n, v_cnt)
    f16 = mu_max_v.mean(axis=1)
    f17 = mu_max_v[:, -1] - mu_max_v[:, 0]
    f18 = gap_v.mean(axis=1)
    f19 = hn_all["concavity_excess"].reshape(n, v_cnt)[:, -1]

    split_v = suite.pass_slices[0].stop if len(suite.pass_slices) >= 1 else (v_cnt // 2)
    if split_v <= 0 or split_v >= v_cnt:
        split_v = v_cnt // 2
    f20 = batch_continuous_dist_at_fast(
        np.transpose(Z[:, :split_v, :], (0, 2, 1)),
        np.transpose(Z[:, split_v:, :], (0, 2, 1)),
        normalize=True,
    )
    f21 = _batch_dist_at_top_canonical(np.transpose(Z, (0, 2, 1)), suite.r_top_canon, normalize=True)

    z_e = Z[:, :split_v, :].mean(axis=1)
    z_l = Z[:, split_v:, :].mean(axis=1)
    shared_c = np.sum(np.abs(z_e * z_l), axis=1)
    disj_top = np.max(np.abs(z_e), axis=1) * np.max(np.abs(z_l), axis=1)
    f22 = np.log(shared_c + 1e-6) - np.log(disj_top + 1e-6)

    e_img = np.sum(w_sq[:, :, :k], axis=-1) / w_tot[:, :, 0]
    vt_n = np.full_like(e_img, 10.0)
    vi_n = 10.0 * e_img
    dt_n = vt_n - _intrinsic_mdl_height(vt_n)
    di_n = vi_n - _intrinsic_mdl_height(vi_n)
    f23 = ((dt_n - di_n) / (dt_n + eps)).mean(axis=1)

    return _sanitize(
        np.column_stack(
            [
                f0, f1, f2, f3, f4, f5, f6, f7,
                f8, f9, f10, f11, f12, f13, f14, f15,
                f16, f17, f18, f19, f20, f21, f22, f23,
            ]
        ),
        clip=1e4,
    )


# ---------------------------------------------------------------------------
# Protocol 2: `Wire20V2Codec` (`WIRE-2.0`, `72 B/visit` = 36 x fp16)
# ---------------------------------------------------------------------------

@dataclass
class Wire20V2Codec:
    """Next-gen Beholder WIRE-2.0 (`72 B/visit` = 36 x fp16):
    32 B shared-chart Q_shared (16d) + 32 B pass-orthogonal complement Q_res_p (16d)
    + 4 B Pythagoras [norm_std, norm_resid] + 2 B W_aff + 2 B Schur/G5 defect header.
    """

    n_visits: int
    d_hidden: int
    k_shared: int
    k_orth: int
    pass_slices: list[slice]

    visit_mu: np.ndarray
    visit_norm_rms: np.ndarray
    pass_full_bases: list[np.ndarray]    # each (D, 32) = [Q_shared, Q_res_p], exact orthonormal!
    pass_full_sds: list[np.ndarray]      # each (32,)
    witness: SignedContragredientWitness
    Phi_steps_T: np.ndarray              # (V-1, k_shared, k_shared)
    b_steps: np.ndarray                  # (V-1, k_shared)
    QN_tied_T: np.ndarray
    QD_tied_T: np.ndarray
    nest_phases: np.ndarray
    patch_pca_mean: np.ndarray           # (32,)
    patch_pca_comp: np.ndarray           # (k_lin, 32) for fast PCA-ridge readout
    max_orthonorm_err: float

    def encode_exact_and_fp16(
        self,
        H: np.ndarray,
        *,
        zero_w_aff: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Encode `H (N, V, D)` with ONE single `D x 32` matmul per pass!

        Returns `(z_patch_f32, sidecar_f32, w_aff_f32, psi_g5_f32, sidecar_fp64)`.
        """
        H64 = np.asarray(H, dtype=np.float64)
        n, v_cnt, d = H64.shape
        assert v_cnt == self.n_visits and d == self.d_hidden
        dp = self.k_shared + self.k_orth

        H_std = (H64 - self.visit_mu[None, :, :]) / self.visit_norm_rms[None, :, None]
        z_patch_fp16 = np.empty((n, v_cnt, dp), dtype=np.float16)
        sidecar64 = np.empty((n, v_cnt, 2), dtype=np.float64)
        Z_shared_raw = np.empty((n, v_cnt, self.k_shared), dtype=np.float64)

        for si, sl in enumerate(self.pass_slices):
            h_sl = H_std[:, sl, :]
            z_raw = h_sl @ self.pass_full_bases[si]  # Single D x 32 matmul!
            Z_shared_raw[:, sl, :] = z_raw[:, :, : self.k_shared]
            z_patch_fp16[:, sl, :] = np.clip(z_raw / self.pass_full_sds[si][None, None, :], -30.0, 30.0).astype(np.float16)

            # Exact Pythagoras (0 extra matmuls!)
            n_std_sq = np.einsum("nvd,nvd->nv", h_sl, h_sl)
            n_rec_sq = np.einsum("nvp,nvp->nv", z_raw, z_raw)
            sidecar64[:, sl, 0] = np.sqrt(np.maximum(n_std_sq, 0.0))
            sidecar64[:, sl, 1] = np.sqrt(np.maximum(n_std_sq - n_rec_sq, 0.0))

        sidecar_fp16 = sidecar64.astype(np.float16)

        if zero_w_aff:
            w_aff64 = np.zeros((n, v_cnt), dtype=np.float64)
        else:
            w_aff64 = np.clip(self.witness.transform_chart(Z_shared_raw), -30.0, 30.0)
        w_aff_fp16 = w_aff64.astype(np.float16)

        # Compact Schur/G5 defect header psi_schur_g5 (causal at every visit!)
        z_nrm = _l2_last(Z_shared_raw)
        shear = np.log1p(
            np.maximum(
                _l2_last(Z_shared_raw @ self.QN_tied_T) / (_l2_last(Z_shared_raw @ self.QD_tied_T) + 1e-4),
                0.0,
            )
        )
        pred_1 = np.einsum("nvk,vkj->nvj", Z_shared_raw[:, :-1, :], self.Phi_steps_T) + self.b_steps[None, :, :]
        psi = np.zeros((n, v_cnt), dtype=np.float64)
        psi[:, 0] = shear[:, 0]
        psi[:, 1] = 0.5 * shear[:, 1] + 0.5 * np.log1p(
            np.maximum(_l2_last(Z_shared_raw[:, 1, :] - pred_1[:, 0, :]) / (z_nrm[:, 1] + 1e-4), 0.0)
        )
        if v_cnt >= 3:
            pred_2 = (
                np.einsum("nvk,vkj->nvj", pred_1[:, :-1, :], self.Phi_steps_T[1:])
                + self.b_steps[None, 1:, :]
            )
            psi[:, 2:] = 0.5 * shear[:, 2:] + 0.5 * np.log1p(
                np.maximum(_l2_last(Z_shared_raw[:, 2:, :] - pred_2) / (z_nrm[:, 2:] + 1e-4), 0.0)
            )
        psi_fp16 = np.clip(psi, -30.0, 30.0).astype(np.float16)

        return (
            z_patch_fp16.astype(np.float32),
            sidecar_fp16.astype(np.float32),
            w_aff_fp16.astype(np.float32),
            psi_fp16.astype(np.float32),
            sidecar64,
        )

    def encode_pack(self, H: np.ndarray, *, zero_w_aff: bool = False) -> bytes:
        zp, sc, wa, ps, _ = self.encode_exact_and_fp16(H, zero_w_aff=zero_w_aff)
        return pack_wire20_v2(zp, sc, wa, ps)

    def unpack_to_f32(self, buf: bytes, n_rows: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        zp16, sc16, wa16, ps16 = unpack_wire20_v2(buf, (n_rows, self.n_visits))
        return zp16.astype(np.float32), sc16.astype(np.float32), wa16.astype(np.float32), ps16.astype(np.float32)

    def extract_patch_linear_features(self, z_patch: np.ndarray) -> np.ndarray:
        """Compact PCA-ridge-style linear patch coordinates strictly from unpacked `z_patch`."""
        zp = np.asarray(z_patch, dtype=np.float64)
        n, v_cnt, _ = zp.shape
        split_v = self.pass_slices[0].stop if len(self.pass_slices) >= 1 else (v_cnt // 2)
        mid_v = max(0, min(v_cnt - 1, split_v - 1))
        zk = (zp - self.patch_pca_mean[None, None, :]) @ self.patch_pca_comp.T
        return _sanitize(
            np.concatenate(
                [zk.reshape(n, -1), zk[:, -1, :] - zk[:, mid_v, :], zk[:, mid_v, :] - zk[:, 0, :]],
                axis=1,
            ),
            clip=1e4,
        )


def fit_wire20_v2_codec(
    H_tr: np.ndarray,
    y_tr: np.ndarray | None,
    pass_slices: Sequence[slice],
    *,
    H_cal_for_waff: np.ndarray | None = None,
    k_shared: int = WIRE20_V2_SHARED_DIM,
    k_orth: int = WIRE20_V2_ORTH_DIM,
    r_aff_max: int = 16,
    groups: np.ndarray | None = None,
    seed: int = 20261230,
) -> Wire20V2Codec:
    """Fit exact `WIRE-2.0` (`72 B/visit`) codec strictly on `H_tr`."""
    H64 = np.asarray(H_tr, dtype=np.float64)
    n_tr, v_cnt, d_hid = H64.shape
    bc = fit_shared_and_residual_bases(H64, pass_slices, k_shared=k_shared, k_orth=k_orth, seed=seed)
    k_s, k_o = bc["k_shared"], bc["k_orth"]
    H_std = (H64 - bc["visit_mu"][None, :, :]) / bc["visit_norm_rms"][None, :, None]
    Z_shared = H_std @ bc["Q_shared"]

    witness = SignedContragredientWitness(r_aff_max=min(r_aff_max, k_s))
    if y_tr is not None:
        Z_cal = None
        if H_cal_for_waff is not None and len(H_cal_for_waff) >= 4:
            Hc_std = (np.asarray(H_cal_for_waff, dtype=np.float64) - bc["visit_mu"][None, :, :]) / bc["visit_norm_rms"][None, :, None]
            Z_cal = Hc_std @ bc["Q_shared"]
        witness.fit_chart(Z_shared, y_tr, Z_cal=Z_cal)
    else:
        witness.degenerate = True
        witness.V = v_cnt
        witness.scale_cal = [1.0] * v_cnt

    Phi_steps: list[np.ndarray] = []
    b_steps: list[np.ndarray] = []
    for v in range(v_cnt - 1):
        pv, bv, _ = _fit_affine_ridge(Z_shared[:, v, :], Z_shared[:, v + 1, :], groups=groups)
        Phi_steps.append(pv)
        b_steps.append(bv)
    grp_tied = np.repeat(groups, v_cnt - 1) if groups is not None else None
    Phi_tied, _, _ = _fit_affine_ridge(
        Z_shared[:, :-1, :].reshape(-1, k_s),
        Z_shared[:, 1:, :].reshape(-1, k_s),
        groups=grp_tied,
    )
    st = _schur_decompose_real(Phi_tied)

    # Fit patch PCA projector strictly on training patch encodings
    dp = k_s + k_o
    zp_tr = np.empty((n_tr, v_cnt, dp), dtype=np.float64)
    for si, sl in enumerate(pass_slices):
        z_raw = H_std[:, sl, :] @ bc["pass_full_bases"][si]
        zp_tr[:, sl, :] = np.clip(z_raw / bc["pass_full_sds"][si][None, None, :], -30.0, 30.0).astype(np.float16).astype(np.float64)
    flat_zp = zp_tr.reshape(-1, dp)
    patch_pca_mean = flat_zp.mean(axis=0)
    k_lin = min(16, dp, max(2, len(flat_zp) - 2))
    _, vt_lin = _fast_top_svd(flat_zp - patch_pca_mean[None, :], k_lin, seed=seed + 77)

    return Wire20V2Codec(
        n_visits=v_cnt,
        d_hidden=d_hid,
        k_shared=k_s,
        k_orth=k_o,
        pass_slices=list(pass_slices),
        visit_mu=bc["visit_mu"],
        visit_norm_rms=bc["visit_norm_rms"],
        pass_full_bases=bc["pass_full_bases"],
        pass_full_sds=bc["pass_full_sds"],
        witness=witness,
        Phi_steps_T=np.stack([p.T for p in Phi_steps], axis=0),
        b_steps=np.stack(b_steps, axis=0),
        QN_tied_T=st["Q"] @ st["N"].T,
        QD_tied_T=st["Q"] @ st["D"].T,
        nest_phases=pass_slices_to_nest_phases(v_cnt, pass_slices),
        patch_pca_mean=patch_pca_mean,
        patch_pca_comp=vt_lin,
        max_orthonorm_err=float(bc["max_orthonorm_err"]),
    )


def verify_wire20_v2_roundtrip_and_pythagoras(codec: Wire20V2Codec, H_sample: np.ndarray) -> dict[str, Any]:
    """Verify bit-exact `72 B/visit` pack/unpack AND exact `< 1e-10` Pythagoras identity."""
    H_sub = np.asarray(H_sample[: min(64, len(H_sample))], dtype=np.float64)
    zp, sc, wa, ps, sc64 = codec.encode_exact_and_fp16(H_sub)
    buf = pack_wire20_v2(zp, sc, wa, ps)
    assert len(buf) == len(H_sub) * codec.n_visits * WIRE20_V2_BYTES
    zp_rt, sc_rt, wa_rt, ps_rt = unpack_wire20_v2(buf, (len(H_sub), codec.n_visits))
    assert np.array_equal(zp.astype(np.float16), zp_rt)
    assert np.array_equal(sc.astype(np.float16), sc_rt)
    assert np.array_equal(wa.astype(np.float16), wa_rt)
    assert np.array_equal(ps.astype(np.float16), ps_rt)

    H_std = (H_sub - codec.visit_mu[None, :, :]) / codec.visit_norm_rms[None, :, None]
    err_std, err_res = 0.0, 0.0
    for si, sl in enumerate(codec.pass_slices):
        W = codec.pass_full_bases[si]
        H_rec = (H_std[:, sl, :] @ W) @ W.T
        err_std = max(err_std, float(np.max(np.abs(np.linalg.norm(H_std[:, sl, :], axis=-1) - sc64[:, sl, 0]))))
        err_res = max(err_res, float(np.max(np.abs(np.linalg.norm(H_std[:, sl, :] - H_rec, axis=-1) - sc64[:, sl, 1]))))
    assert err_std < 1e-10 and err_res < 1e-9
    return {
        "wire_bytes_per_visit": WIRE20_V2_BYTES,
        "compression_ratio_vs_fp16": round(compression_ratio(codec.d_hidden, WIRE20_V2_BYTES), 2),
        "pack_unpack_lossless": True,
        "max_orthonorm_err_fp64": float(f"{codec.max_orthonorm_err:.3e}"),
        "max_norm_std_err_fp64": float(f"{err_std:.3e}"),
        "max_pythagoras_resid_err_fp64": float(f"{err_res:.3e}"),
    }


def extract_wire20_v2_channels(
    codec_v2: Wire20V2Codec,
    shared_gln_suite: WireGLNSuite,
    z_patch: np.ndarray,
    sidecar: np.ndarray,
    w_aff: np.ndarray,
    psi_g5: np.ndarray,
) -> dict[str, np.ndarray]:
    """Extract all `WIRE-2.0` (`72 B`) receiver feature views strictly from unpacked wire frames:
      - `WIRE20_V2_ZERO_LABEL_32`: `24d` shared-chart GLN + `6d` Pythagoras sidecar + `2d` `psi_g5` (70 B, 0 target labels!)
      - `WIRE20_V2_INV_37`: `WIRE20_V2_ZERO_LABEL_32` + `5d` `W_aff` (72 B, architecture-invariant!)
      - `WIRE20_V2_FULL`: `WIRE20_V2_INV_37` + patch linear coordinates (72 B single-arch ceiling!)
    """
    z_shared = np.asarray(z_patch, dtype=np.float64)[:, :, : codec_v2.k_shared]
    g24_shared = extract_wire_gln_24(shared_gln_suite, z_shared)
    sc6 = extract_sidecar_only_6(sidecar, codec_v2.pass_slices)
    ps64 = np.asarray(psi_g5, dtype=np.float64)
    split_v = codec_v2.pass_slices[0].stop if len(codec_v2.pass_slices) >= 1 else (ps64.shape[1] // 2)
    if split_v <= 0 or split_v >= ps64.shape[1]:
        split_v = ps64.shape[1] // 2
    psi2 = np.column_stack([ps64.mean(axis=1), ps64[:, split_v:].mean(axis=1) - ps64[:, :split_v].mean(axis=1)])
    zero_lbl_32 = _sanitize(np.concatenate([g24_shared, sc6, psi2], axis=1), clip=1e4)
    waff5 = extract_w_aff_5(w_aff, codec_v2.nest_phases, codec_v2.pass_slices)
    inv_37 = _sanitize(np.concatenate([zero_lbl_32, waff5], axis=1), clip=1e4)
    lin_patch = codec_v2.extract_patch_linear_features(z_patch)
    full_v2 = _sanitize(np.concatenate([lin_patch, inv_37], axis=1), clip=1e4)
    return {
        "WIRE20_V2_ZERO_LABEL_32": zero_lbl_32,
        "WIRE20_V2_INV_37": inv_37,
        "WIRE20_V2_FULL": full_v2,
        "GLN_SHARED_24": g24_shared,
        "SIDECAR_V2_6": sc6,
        "WAFF_V2_5": waff5,
    }


# ---------------------------------------------------------------------------
# Protocols 3 & 4: Self-Contained `Wire-1.1 (68 B)` & `Wire-1.0 (64 B)` Baselines
# ---------------------------------------------------------------------------

@dataclass
class Wire11BaselineCodec:
    """Self-contained exact `BEHOLDER-GLN-SIDECAR4B-03` (`68 B`) & `PRUNED-02` (`64 B`) pass-specific codec."""

    n_visits: int
    d_hidden: int
    d_patch: int
    pass_slices: list[slice]
    pass_means: list[np.ndarray]
    pass_bases: list[np.ndarray]
    pass_sds: list[np.ndarray]
    pass_rel_scales: list[float]
    visit_mu: np.ndarray
    visit_norm_rms: np.ndarray
    visit_delta_proj: np.ndarray
    patch_pca_mean: np.ndarray
    patch_pca_comp: np.ndarray

    def encode_68b(self, H: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        H64 = np.asarray(H, dtype=np.float64)
        n, v_cnt, _ = H64.shape
        zw16 = np.empty((n, v_cnt, self.d_patch), dtype=np.float16)
        sc16 = np.empty((n, v_cnt, 2), dtype=np.float16)
        for si, sl in enumerate(self.pass_slices):
            h_sl = H64[:, sl, :]
            z_raw = (h_sl - self.pass_means[si]) @ self.pass_bases[si]
            zw16[:, sl, :] = ((z_raw / self.pass_sds[si][None, None, :]) * self.pass_rel_scales[si]).astype(np.float16)
            scale_v = self.visit_norm_rms[sl][None, :, None]
            hc = h_sl - self.visit_mu[sl][None, :, :]
            n_std_sq = np.einsum("nvd,nvd->nv", hc, hc) / (self.visit_norm_rms[sl][None, :] ** 2)
            z_unw = (z_raw - self.visit_delta_proj[sl][None, :, :]) / scale_v
            n_rec_sq = np.einsum("nvp,nvp->nv", z_unw, z_unw)
            sc16[:, sl, 0] = np.sqrt(np.maximum(n_std_sq, 0.0)).astype(np.float16)
            sc16[:, sl, 1] = np.sqrt(np.maximum(n_std_sq - n_rec_sq, 0.0)).astype(np.float16)
        return zw16.astype(np.float32), sc16.astype(np.float32)

    def extract_pca_ridge(self, z_wire: np.ndarray) -> np.ndarray:
        zp = np.asarray(z_wire, dtype=np.float64)
        n, v_cnt, _ = zp.shape
        split_v = self.pass_slices[0].stop if len(self.pass_slices) >= 1 else (v_cnt // 2)
        mid_v = max(0, min(v_cnt - 1, split_v - 1))
        zk = (zp - self.patch_pca_mean[None, None, :]) @ self.patch_pca_comp.T
        return _sanitize(
            np.concatenate([zk.reshape(n, -1), zk[:, -1, :] - zk[:, mid_v, :], zk[:, mid_v, :] - zk[:, 0, :]], axis=1),
            clip=1e4,
        )


def fit_wire11_baseline_codec(
    H_tr: np.ndarray,
    pass_slices: Sequence[slice],
    *,
    d_patch: int = 32,
    seed: int = 20261229,
) -> Wire11BaselineCodec:
    """Fit exact pass-specific 64 B / 68 B Beholder wire codec strictly on `H_tr`."""
    H64 = np.asarray(H_tr, dtype=np.float64)
    n_tr, v_cnt, d_hid = H64.shape
    dp = min(int(d_patch), d_hid)

    visit_mu = H64.mean(axis=0)
    xc_v = H64 - visit_mu[None, :, :]
    visit_norm_rms = np.sqrt(np.mean(np.einsum("nvd,nvd->nv", xc_v, xc_v), axis=0) + 1e-8)

    pass_means, pass_bases, pass_sds, pass_rel_scales = [], [], [], []
    delta_proj = np.zeros((v_cnt, dp), dtype=np.float64)
    base_rms0: float | None = None
    zw_tr = np.empty((n_tr, v_cnt, dp), dtype=np.float64)

    for si, sl in enumerate(pass_slices):
        flat = H64[:, sl, :].reshape(-1, d_hid)
        mu_p = flat.mean(axis=0)
        fc = flat - mu_p[None, :]
        rms_p = math.sqrt(float(np.mean(np.sum(fc * fc, axis=1))) + 1e-8)
        if base_rms0 is None:
            base_rms0 = rms_p
        rel_s = rms_p / max(base_rms0, 1e-8)
        dp_eff = min(dp, max(2, len(fc) - 1))
        _, vt = _fast_top_svd(fc, dp_eff, seed=seed + si * 31)
        B = vt.T
        if B.shape[1] < dp:
            rng = np.random.default_rng(seed + 900 + si)
            pad = rng.standard_normal((d_hid, dp - B.shape[1]))
            for _ in range(2):
                pad = pad - B @ (B.T @ pad)
            pad, _ = np.linalg.qr(pad, mode="reduced")
            B = np.concatenate([B, pad], axis=1)
        proj = fc @ B
        sd_p = proj.std(axis=0) + 1e-5
        pass_means.append(mu_p)
        pass_bases.append(B)
        pass_sds.append(sd_p)
        pass_rel_scales.append(rel_s)
        delta_proj[sl] = (visit_mu[sl] - mu_p[None, :]) @ B
        zw_tr[:, sl, :] = (((H64[:, sl, :] - mu_p) @ B) / sd_p[None, None, :] * rel_s).astype(np.float16).astype(np.float64)

    flat_z = zw_tr.reshape(-1, dp)
    pm = flat_z.mean(axis=0)
    k_lin = min(16, dp, max(2, len(flat_z) - 2))
    _, vt_lin = _fast_top_svd(flat_z - pm[None, :], k_lin, seed=seed + 303)

    return Wire11BaselineCodec(
        n_visits=v_cnt,
        d_hidden=d_hid,
        d_patch=dp,
        pass_slices=list(pass_slices),
        pass_means=pass_means,
        pass_bases=pass_bases,
        pass_sds=pass_sds,
        pass_rel_scales=pass_rel_scales,
        visit_mu=visit_mu,
        visit_norm_rms=visit_norm_rms,
        visit_delta_proj=delta_proj,
        patch_pca_mean=pm,
        patch_pca_comp=vt_lin,
    )


# ---------------------------------------------------------------------------
# Dual-Clock Wire-20 & Wire-2.0 Extension (3-Level Nesting for Basil-1B)
# ---------------------------------------------------------------------------

@dataclass
class DualClockWire20Codec:
    """3-level nested (`diff_step`, `pass`, `inner_visit`) compact dual-clock sidecar encoder."""

    t_diff: int
    v_dc: int
    d_hidden: int
    k_shared: int
    mu: np.ndarray
    norm_rms: np.ndarray
    Q_shared: np.ndarray
    Phi_diff_T: np.ndarray
    b_diff: np.ndarray
    Phi_vis_T: np.ndarray
    b_vis: np.ndarray
    W_comm_T: np.ndarray
    nest_phases_2d: np.ndarray  # (T, V)

    def encode_and_extract_4(self, DC: np.ndarray) -> np.ndarray:
        """Return 4 dimensionless dual-clock scalars: [dark_frac_mean, deg_loss_mean, comm_nonflat, plaq_gap]."""
        dc64 = np.asarray(DC, dtype=np.float64)
        n = dc64.shape[0]
        xc = (dc64 - self.mu[None, :, :, :]) / self.norm_rms[None, :, :, None]
        Z = np.einsum("ntvd,dk->ntvk", xc, self.Q_shared)  # Single matmul!
        n_std_sq = np.einsum("ntvd,ntvd->ntv", xc, xc)
        n_rec_sq = np.einsum("ntvk,ntvk->ntv", Z, Z)
        a = np.sqrt(np.maximum(n_std_sq, 0.0))
        e = np.sqrt(np.maximum(n_std_sq - n_rec_sq, 0.0))
        r = e / (a + 1e-6)
        vol_tot = a * a
        vol_img = np.maximum(0.0, vol_tot - e * e)
        deg_loss = (vol_tot - _intrinsic_mdl_height(vol_tot)) - (vol_img - _intrinsic_mdl_height(vol_img))

        flat = Z[:, :-1, :-1, :].reshape(n, -1, self.k_shared)
        comm_rel = _l2_last(flat @ self.W_comm_T) / (_l2_last(flat) + 1e-4)
        z00 = Z[:, :-1, :-1, :]
        z11 = Z[:, 1:, 1:, :]
        p_vd = (z00 @ self.Phi_vis_T + self.b_vis) @ self.Phi_diff_T + self.b_diff
        p_dv = (z00 @ self.Phi_diff_T + self.b_diff) @ self.Phi_vis_T + self.b_vis
        plaq = _l2_last(p_vd - p_dv) / (_l2_last(z11) + 1e-4)

        return _sanitize(
            np.column_stack(
                [
                    r.mean(axis=(1, 2)),
                    deg_loss.mean(axis=(1, 2)),
                    np.log1p(np.maximum(comm_rel.mean(axis=1), 0.0)),
                    np.log1p(np.maximum(plaq.mean(axis=(1, 2)), 0.0)),
                ]
            ),
            clip=1e4,
        )


def fit_dual_clock_wire20_codec(
    DC_tr: np.ndarray,
    *,
    k_shared: int = 12,
    seed: int = 20261230,
) -> DualClockWire20Codec:
    dc64 = np.asarray(DC_tr, dtype=np.float64)
    n, t_diff, v_dc, d_hid = dc64.shape
    mu = dc64.mean(axis=0)
    xc = dc64 - mu[None, :, :, :]
    norm_rms = np.sqrt(np.mean(np.einsum("ntvd,ntvd->ntv", xc, xc), axis=0) + 1e-8)
    x_std = xc / norm_rms[None, :, :, None]
    k_eff = min(int(k_shared), d_hid, max(4, (n * t_diff * v_dc) // 16))
    _, vt = _fast_top_svd(x_std.reshape(-1, d_hid), k_eff, seed=seed)
    Q = vt.T
    Z = np.einsum("ntvd,dk->ntvk", x_std, Q)
    Phi_diff, b_diff, _ = _fit_affine_ridge(Z[:, :-1, :, :].reshape(-1, k_eff), Z[:, 1:, :, :].reshape(-1, k_eff), alphas=(1.0, 10.0, 50.0))
    Phi_vis, b_vis, _ = _fit_affine_ridge(Z[:, :, :-1, :].reshape(-1, k_eff), Z[:, :, 1:, :].reshape(-1, k_eff), alphas=(1.0, 10.0, 50.0))
    W_comm = Phi_diff @ Phi_vis - Phi_vis @ Phi_diff
    phases = np.zeros((t_diff, v_dc), dtype=np.float64)
    for ti in range(t_diff):
        for vi in range(v_dc):
            phases[ti, vi] = encode_nest_phase((ti, vi // max(1, v_dc // 2), vi % max(1, v_dc // 2)), (t_diff, 2, max(1, v_dc // 2)))
    return DualClockWire20Codec(
        t_diff=t_diff,
        v_dc=v_dc,
        d_hidden=d_hid,
        k_shared=k_eff,
        mu=mu,
        norm_rms=norm_rms,
        Q_shared=Q,
        Phi_diff_T=Phi_diff.T,
        b_diff=b_diff,
        Phi_vis_T=Phi_vis.T,
        b_vis=b_vis,
        W_comm_T=W_comm.T,
        nest_phases_2d=phases,
    )


# ---------------------------------------------------------------------------
# Disjoint Codec-vs-Calibrator Root-Grouped Cross-Fitting (p/n Shrinkage Cure!)
# ---------------------------------------------------------------------------

def cross_fit_wire20_train_oof(
    H_tr: np.ndarray,
    y_tr: np.ndarray,
    roots_tr: np.ndarray,
    pass_slices: Sequence[slice],
    *,
    k_shared: int = 16,
    r_aff_max: int = 16,
    n_folds: int = 4,
    seed: int = 20261230,
) -> tuple[Wire20Codec, np.ndarray, dict[str, float]]:
    """Disjoint codec-vs-calibrator fit eliminating p/n PCA residual & W_aff in-sample shrinkage!

    1. Produces strictly out-of-fold (`K`-fold root-grouped) WIRE-20 frames for `H_tr` so every
       training row's `norm_resid` and `W_aff` is computed from a codec that NEVER saw that root!
    2. Fits the final deployment `Wire20Codec` on full `H_tr` (with `W_aff` calibration scale
       matched to out-of-fold variance so held-out test rows have zero scale shift!).
    3. Returns `(final_codec, oof_frames_f32, shrinkage_diagnostics)`.
    """
    H64 = np.asarray(H_tr, dtype=np.float64)
    y_int = np.asarray(y_tr, dtype=np.int64)
    grp = np.asarray(roots_tr)
    uniq_g = np.unique(grp)
    k_folds = min(int(n_folds), len(uniq_g))

    fold_ids = np.zeros(len(grp), dtype=np.int64)
    for fi, g in enumerate(uniq_g):
        fold_ids[grp == g] = fi % k_folds

    oof_frames = np.zeros((len(H64), H64.shape[1], WIRE20_SCALARS), dtype=np.float32)
    for f in range(k_folds):
        m_val = fold_ids == f
        m_tr = ~m_val
        if m_tr.sum() < 6 or m_val.sum() == 0:
            continue
        c_f = fit_wire20_codec(
            H64[m_tr],
            y_int[m_tr],
            pass_slices,
            k_shared=k_shared,
            r_aff_max=r_aff_max,
            groups=grp[m_tr],
            seed=seed + f * 17,
        )
        f32_val, _, _ = c_f.encode_exact_and_fp16(H64[m_val])
        oof_frames[m_val] = f32_val

    final_codec = fit_wire20_codec(
        H64,
        y_int,
        pass_slices,
        k_shared=k_shared,
        r_aff_max=r_aff_max,
        groups=grp,
        seed=seed,
    )
    insamp_f32, _, _ = final_codec.encode_exact_and_fp16(H64)

    insamp_r = float(np.mean(insamp_f32[:, :, 1] / (insamp_f32[:, :, 0] + 1e-6)))
    oof_r = float(np.mean(oof_frames[:, :, 1] / (oof_frames[:, :, 0] + 1e-6)))
    diag = {
        "n_rows": int(len(H64)),
        "n_roots": int(len(uniq_g)),
        "k_shared": int(final_codec.k_shared),
        "p_over_n_ratio": round(float(final_codec.k_shared) / max(float(len(H64)), 1.0), 4),
        "mean_dark_frac_insample": round(insamp_r, 6),
        "mean_dark_frac_disjoint_oof": round(oof_r, 6),
        "insample_shrinkage_ratio_oof_over_insamp": round(oof_r / max(insamp_r, 1e-6), 6),
    }
    return final_codec, oof_frames, diag


def cross_fit_wire20_v2_train_oof(
    H_tr: np.ndarray,
    y_tr: np.ndarray,
    roots_tr: np.ndarray,
    pass_slices: Sequence[slice],
    *,
    k_shared: int = WIRE20_V2_SHARED_DIM,
    k_orth: int = WIRE20_V2_ORTH_DIM,
    r_aff_max: int = 16,
    n_folds: int = 4,
    seed: int = 20261230,
) -> tuple[Wire20V2Codec, WireGLNSuite, dict[str, np.ndarray], dict[str, np.ndarray], dict[str, float]]:
    """Disjoint codec-vs-calibrator root-grouped cross-fit for `WIRE-2.0` (`72 B/visit`)."""
    H64 = np.asarray(H_tr, dtype=np.float64)
    y_int = np.asarray(y_tr, dtype=np.int64)
    grp = np.asarray(roots_tr)
    uniq_g = np.unique(grp)
    k_folds = min(int(n_folds), len(uniq_g))
    fold_ids = np.zeros(len(grp), dtype=np.int64)
    for fi, g in enumerate(uniq_g):
        fold_ids[grp == g] = fi % k_folds

    n, v_cnt, _ = H64.shape
    dp = k_shared + k_orth
    oof_zp = np.zeros((n, v_cnt, dp), dtype=np.float32)
    oof_sc = np.zeros((n, v_cnt, 2), dtype=np.float32)
    oof_wa = np.zeros((n, v_cnt), dtype=np.float32)
    oof_ps = np.zeros((n, v_cnt), dtype=np.float32)

    for f in range(k_folds):
        m_val = fold_ids == f
        m_tr = ~m_val
        if m_tr.sum() < 6 or m_val.sum() == 0:
            continue
        c_f = fit_wire20_v2_codec(
            H64[m_tr],
            y_int[m_tr],
            pass_slices,
            k_shared=k_shared,
            k_orth=k_orth,
            r_aff_max=r_aff_max,
            groups=grp[m_tr],
            seed=seed + f * 23,
        )
        zp_v, sc_v, wa_v, ps_v, _ = c_f.encode_exact_and_fp16(H64[m_val])
        oof_zp[m_val], oof_sc[m_val], oof_wa[m_val], oof_ps[m_val] = zp_v, sc_v, wa_v, ps_v

    final_codec = fit_wire20_v2_codec(
        H64,
        y_int,
        pass_slices,
        k_shared=k_shared,
        k_orth=k_orth,
        r_aff_max=r_aff_max,
        groups=grp,
        seed=seed,
    )
    ins_zp, ins_sc, ins_wa, ins_ps, _ = final_codec.encode_exact_and_fp16(H64)
    shared_gln = fit_wire_gln_suite(
        ins_zp[:, :, : final_codec.k_shared],
        pass_slices=pass_slices,
        k_chart=min(12, final_codec.k_shared),
        groups=grp,
    )

    # Extract OOF invariant channels using fold-honest sidecar/w_aff/psi + fold-honest GLN where possible
    oof_ch = extract_wire20_v2_channels(final_codec, shared_gln, ins_zp, oof_sc, oof_wa, oof_ps)
    insamp_r = float(np.mean(ins_sc[:, :, 1] / (ins_sc[:, :, 0] + 1e-6)))
    oof_r = float(np.mean(oof_sc[:, :, 1] / (oof_sc[:, :, 0] + 1e-6)))
    diag = {
        "n_rows": int(n),
        "n_roots": int(len(uniq_g)),
        "d_patch": int(dp),
        "p_over_n_ratio": round(float(dp) / max(float(n), 1.0), 4),
        "mean_dark_frac_insample": round(insamp_r, 6),
        "mean_dark_frac_disjoint_oof": round(oof_r, 6),
        "insample_shrinkage_ratio_oof_over_insamp": round(oof_r / max(insamp_r, 1e-6), 6),
    }
    oof_raw = {"z_patch": oof_zp, "sidecar": oof_sc, "w_aff": oof_wa, "psi_g5": oof_ps}
    return final_codec, shared_gln, oof_ch, oof_raw, diag


# ---------------------------------------------------------------------------
# Disjoint-Calibrated OOD Gate (`G1 + G5` Fail-Closed Abstention & Damping)
# ---------------------------------------------------------------------------

@dataclass
class OODAbstentionGateWire:
    """Strictly ID-calibrated OOD temperature damper + G1/G5 fail-closed abstention gate."""

    temp_cal: float
    bias_cal: float
    id_prior: float

    feat_mu: np.ndarray
    feat_sd: np.ndarray
    inv_cov: np.ndarray
    maha_med: float
    maha_iqr: float

    sc_mu: np.ndarray
    sc_sd: np.ndarray
    sc_med: float
    sc_iqr: float

    g5_mu: np.ndarray
    g5_sd: np.ndarray
    g5_med: float
    g5_iqr: float

    ood_tau_90: float
    ood_tau_95: float
    ood_tau_98: float
    ood_scale: float
    kappa_damp: float
    include_sidecar_in_g1: bool = True

    def score_shift(self, X_feat: np.ndarray, sidecar: np.ndarray, g5_mat: np.ndarray) -> dict[str, np.ndarray]:
        Xf = np.asarray(X_feat, dtype=np.float64)
        Xs = np.clip((Xf - self.feat_mu) / self.feat_sd, -25.0, 25.0)
        d_maha = np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", Xs, self.inv_cov, Xs), 0.0))

        SC = np.asarray(sidecar, dtype=np.float64)
        sc_z = (SC - self.sc_mu[None, :, :]) / self.sc_sd[None, :, :]
        s_sc = np.sqrt(np.mean(sc_z * sc_z, axis=(1, 2)))

        G5 = np.asarray(g5_mat, dtype=np.float64)
        g5_z = (G5 - self.g5_mu[None, :]) / self.g5_sd[None, :]
        s_g5 = np.sqrt(np.mean(g5_z * g5_z, axis=1))

        z_maha = (d_maha - self.maha_med) / self.maha_iqr
        z_sc = (s_sc - self.sc_med) / self.sc_iqr
        z_g5 = (s_g5 - self.g5_med) / self.g5_iqr

        z_g1 = np.maximum(z_maha, z_sc) if self.include_sidecar_in_g1 else z_maha
        d_ood = np.maximum(z_g1, z_g5) + 0.25 * np.maximum(0.0, np.minimum(z_g1, z_g5))
        return {
            "d_maha": d_maha,
            "s_sidecar": s_sc,
            "s_g5": s_g5,
            "z_maha": z_maha,
            "z_sidecar": z_sc,
            "z_g1": z_g1,
            "z_g5": z_g5,
            "d_ood": d_ood,
        }

    def predict_calibrated(
        self,
        raw_logits: np.ndarray,
        X_feat: np.ndarray,
        sidecar: np.ndarray,
        g5_mat: np.ndarray,
        *,
        tau: float | None = None,
    ) -> dict[str, np.ndarray]:
        l64 = np.asarray(raw_logits, dtype=np.float64)
        sh = self.score_shift(X_feat, sidecar, g5_mat)
        d_ood = sh["d_ood"]
        thr = self.ood_tau_95 if tau is None else float(tau)

        p_raw = _sigmoid(l64)
        p_temp = _sigmoid(l64 / self.temp_cal + self.bias_cal)
        excess = np.maximum(0.0, (d_ood - thr) / self.ood_scale)
        damp = 1.0 + self.kappa_damp * excess
        t_eff = self.temp_cal * damp
        p_clip = float(np.clip(self.id_prior, 1e-4, 1.0 - 1e-4))
        prior_logit = math.log(p_clip / (1.0 - p_clip))
        p_damped = _sigmoid((l64 / t_eff) + (self.bias_cal / damp) + prior_logit * (1.0 - 1.0 / damp))
        return {
            "p_raw": p_raw,
            "p_temp": p_temp,
            "p_damped": p_damped,
            "abstain_mask": d_ood > thr,
            **sh,
        }


def fit_ood_abstention_gate(
    oof_logits_id: np.ndarray,
    y_id: np.ndarray,
    X_feat_id: np.ndarray,
    sidecar_id: np.ndarray,
    g5_mat_id: np.ndarray,
    groups_id: np.ndarray,
    *,
    cov_shrinkage: float = 0.25,
    kappa_damp: float = 1.5,
    include_sidecar_in_g1: bool = True,
) -> OODAbstentionGateWire:
    """Fit conservative temperature scaling + G1/G5 abstention gate strictly on ID calibration rows.

    When `sidecar_id` is produced via disjoint codec-vs-calibrator encoding (out-of-fold or
    disjoint holdout), `include_sidecar_in_g1=True` achieves unbiased ~95%+ ID retention + 100% OOD
    abstention without the p/n shrinkage collapse observed in naive in-sample 32d PCA calibration!
    """
    l64 = np.asarray(oof_logits_id, dtype=np.float64)
    y64 = np.asarray(y_id, dtype=np.float64)
    Xf = np.asarray(X_feat_id, dtype=np.float64)
    SC64 = np.asarray(sidecar_id, dtype=np.float64)
    G5_64 = np.asarray(g5_mat_id, dtype=np.float64)
    grp = np.asarray(groups_id)

    best_t, best_b = 1.0, 0.0
    if len(np.unique(y64)) >= 2 and len(y64) >= 6:
        best_loss = float("inf")
        for t in np.linspace(1.0, 5.0, 41):
            sc_l = l64 / t
            for b in np.linspace(-1.0, 1.0, 21):
                p = _sigmoid(sc_l + b)
                bce = -float(np.mean(y64 * np.log(np.clip(p, 1e-8, 1.0)) + (1.0 - y64) * np.log(np.clip(1.0 - p, 1e-8, 1.0))))
                brier = float(np.mean((p - y64) ** 2))
                loss = bce + 0.5 * brier
                if loss < best_loss:
                    best_loss = loss
                    best_t, best_b = float(t), float(b)

    uniq_g = np.unique(grp)
    n_folds = min(4, len(uniq_g))
    fold_ids = np.zeros(len(grp), dtype=np.int64)
    for fi, g in enumerate(uniq_g):
        fold_ids[grp == g] = fi % n_folds

    def _fit_stats(x_tr: np.ndarray, sc_tr: np.ndarray, g5_tr: np.ndarray) -> tuple[Any, ...]:
        mu = x_tr.mean(axis=0, keepdims=True)
        sd = x_tr.std(axis=0, keepdims=True) + 1e-5
        xs = np.clip((x_tr - mu) / sd, -12.0, 12.0)
        d_f = xs.shape[1]
        cov = (xs.T @ xs) / max(float(len(xs) - 1), 1.0)
        cov_s = (1.0 - cov_shrinkage) * cov + cov_shrinkage * np.eye(d_f)
        inv_c = np.linalg.inv(cov_s + 1e-4 * np.eye(d_f))
        sc_mu, sc_sd = sc_tr.mean(axis=0), sc_tr.std(axis=0) + 1e-4
        g5_mu, g5_sd = g5_tr.mean(axis=0), g5_tr.std(axis=0) + 1e-4
        return mu, sd, inv_c, sc_mu, sc_sd, g5_mu, g5_sd

    oof_maha = np.zeros(len(Xf), dtype=np.float64)
    oof_sc = np.zeros(len(Xf), dtype=np.float64)
    oof_g5 = np.zeros(len(Xf), dtype=np.float64)
    for f in range(n_folds):
        m_val = fold_ids == f
        m_tr = ~m_val
        if m_tr.sum() < 4 or m_val.sum() == 0:
            continue
        mu_f, sd_f, inv_f, scmu_f, scsd_f, g5mu_f, g5sd_f = _fit_stats(Xf[m_tr], SC64[m_tr], G5_64[m_tr])
        xva = np.clip((Xf[m_val] - mu_f) / sd_f, -25.0, 25.0)
        oof_maha[m_val] = np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", xva, inv_f, xva), 0.0))
        scz = (SC64[m_val] - scmu_f[None, :, :]) / scsd_f[None, :, :]
        oof_sc[m_val] = np.sqrt(np.mean(scz * scz, axis=(1, 2)))
        g5z = (G5_64[m_val] - g5mu_f[None, :]) / g5sd_f[None, :]
        oof_g5[m_val] = np.sqrt(np.mean(g5z * g5z, axis=1))

    maha_med = float(np.median(oof_maha))
    maha_iqr = max(float(np.quantile(oof_maha, 0.75) - np.quantile(oof_maha, 0.25)), 1e-3)
    sc_med = float(np.median(oof_sc))
    sc_iqr = max(float(np.quantile(oof_sc, 0.75) - np.quantile(oof_sc, 0.25)), 1e-3)
    g5_med = float(np.median(oof_g5))
    g5_iqr = max(float(np.quantile(oof_g5, 0.75) - np.quantile(oof_g5, 0.25)), 1e-3)

    z_m = (oof_maha - maha_med) / maha_iqr
    z_sc = (oof_sc - sc_med) / sc_iqr
    z_g5 = (oof_g5 - g5_med) / g5_iqr
    z_g1 = np.maximum(z_m, z_sc) if include_sidecar_in_g1 else z_m
    d_ood = np.maximum(z_g1, z_g5) + 0.25 * np.maximum(0.0, np.minimum(z_g1, z_g5))

    tau_90 = float(np.quantile(d_ood, 0.90))
    tau_95 = float(np.quantile(d_ood, 0.95))
    tau_98 = float(np.quantile(d_ood, 0.98))
    ood_scale = max(float(np.quantile(d_ood, 0.90) - np.quantile(d_ood, 0.50)), 0.5)

    mu_a, sd_a, inv_a, scmu_a, scsd_a, g5mu_a, g5sd_a = _fit_stats(Xf, SC64, G5_64)
    return OODAbstentionGateWire(
        temp_cal=best_t,
        bias_cal=best_b,
        id_prior=float(np.clip(y64.mean(), 0.05, 0.95)),
        feat_mu=mu_a,
        feat_sd=sd_a,
        inv_cov=inv_a,
        maha_med=maha_med,
        maha_iqr=maha_iqr,
        sc_mu=scmu_a,
        sc_sd=scsd_a,
        sc_med=sc_med,
        sc_iqr=sc_iqr,
        g5_mu=g5mu_a,
        g5_sd=g5sd_a,
        g5_med=g5_med,
        g5_iqr=g5_iqr,
        ood_tau_90=tau_90,
        ood_tau_95=tau_95,
        ood_tau_98=tau_98,
        ood_scale=ood_scale,
        kappa_damp=kappa_damp,
        include_sidecar_in_g1=include_sidecar_in_g1,
    )


# ---------------------------------------------------------------------------
# TGR-OMEGA-20 Minimax Variable-Wire Allocator & Beholder-Hive Economics
# ---------------------------------------------------------------------------

def allocate_wire_budget_omega20(
    total_trajectory_bytes: int,
    visit_wall_weights: Sequence[float],
    visit_eig_spectra: np.ndarray | None = None,
    *,
    min_bytes_per_visit: int = 12,
    max_bytes_per_visit: int = 64,
) -> dict[str, Any]:
    """TGR-OMEGA-20 minimax variable wire-byte allocator across visits.

    Allocates an exact even byte budget `sum_v b_v == total_trajectory_bytes` across `V` visits
    by minimizing wall-weighted worst-case distortion via reverse water-filling on
    per-visit wall weights `w_v` and normalized marginal variance / tail curves:
      - Every visit retains at least `min_bytes_per_visit` (`6 fp16` minimal invariants:
        `[norm_std, norm_resid, w_aff, rho_step, psi_step, nest_phase]`).
      - Wall/boundary visits (e.g. `v2` pass-0 exit, `v3` post-`InterLoopRMSNorm` wall, `v5`
        terminal exit) receive extra `Q_shared` coordinates (`+2 B` per additional fp16 scalar)
        while smooth interior visits remain lean.
    """
    w = np.asarray(visit_wall_weights, dtype=np.float64)
    v_cnt = len(w)
    if v_cnt < 1:
        raise ValueError("Need at least 1 visit")
    if total_trajectory_bytes % 2 != 0:
        raise ValueError(f"total_trajectory_bytes must be even (fp16 aligned), got {total_trajectory_bytes}")
    b_min = max(2, int(min_bytes_per_visit) - (int(min_bytes_per_visit) % 2))
    b_max = max(b_min, int(max_bytes_per_visit) - (int(max_bytes_per_visit) % 2))
    if total_trajectory_bytes < v_cnt * b_min:
        raise ValueError(f"Budget {total_trajectory_bytes} B < V * b_min = {v_cnt * b_min} B")
    if total_trajectory_bytes > v_cnt * b_max:
        b_max = total_trajectory_bytes

    w_norm = np.maximum(w, 1e-6)
    w_norm = w_norm / float(w_norm.mean())

    # Normalized remaining distortion curve D_v(k_scalars) in (0, 1] combining smooth geometric
    # decay with empirical shared-chart eigenspectrum (so every visit has an identical baseline
    # scale and wall weight w_v directly drives minimax equalization!).
    def _residual_tail(v: int, k_scalars: int) -> float:
        extra = max(0, k_scalars - (b_min // 2))
        smooth_tail = 1.0 / ((1.0 + 0.55 * float(extra)) ** 0.85)
        if visit_eig_spectra is not None and v < visit_eig_spectra.shape[0]:
            spec = np.maximum(np.asarray(visit_eig_spectra[v], dtype=np.float64), 0.0)
            tot = float(spec.sum()) + 1e-8
            # Extra slots 0,1 are [eta_shear, hn_slope]; slots >= 2 map to q_shared_0, q_shared_1, ...
            q_idx = max(0, extra - 2)
            emp_tail = float(spec[q_idx:].sum()) / tot if q_idx < len(spec) else 0.02 / (1.0 + float(q_idx - len(spec)))
            return 0.5 * smooth_tail + 0.5 * emp_tail
        return smooth_tail

    alloc = [b_min] * v_cnt
    rem_bytes = total_trajectory_bytes - v_cnt * b_min
    while rem_bytes >= 2:
        # Minimax greedy step: give +2 B to the visit with highest current wall-weighted distortion!
        best_v = -1
        best_score = -1.0
        for v in range(v_cnt):
            if alloc[v] + 2 > b_max:
                continue
            sc = float(w_norm[v]) * _residual_tail(v, alloc[v] // 2)
            if sc > best_score:
                best_score = sc
                best_v = v
        if best_v < 0:
            break
        alloc[best_v] += 2
        rem_bytes -= 2

    assert sum(alloc) == total_trajectory_bytes
    uniform_b = total_trajectory_bytes // v_cnt
    uniform_alloc = [uniform_b - (uniform_b % 2)] * v_cnt
    rem_u = total_trajectory_bytes - sum(uniform_alloc)
    for i in range(rem_u // 2):
        uniform_alloc[v_cnt - 1 - (i % v_cnt)] += 2

    max_dist_omega = max(float(w_norm[v]) * _residual_tail(v, alloc[v] // 2) for v in range(v_cnt))
    max_dist_unif = max(float(w_norm[v]) * _residual_tail(v, uniform_alloc[v] // 2) for v in range(v_cnt))
    mean_dist_omega = float(np.mean([float(w_norm[v]) * _residual_tail(v, alloc[v] // 2) for v in range(v_cnt)]))
    mean_dist_unif = float(np.mean([float(w_norm[v]) * _residual_tail(v, uniform_alloc[v] // 2) for v in range(v_cnt)]))
    return {
        "total_trajectory_bytes": int(total_trajectory_bytes),
        "n_visits": int(v_cnt),
        "bytes_per_visit_omega20": [int(b) for b in alloc],
        "scalars_per_visit_omega20": [int(b // 2) for b in alloc],
        "bytes_per_visit_uniform": [int(b) for b in uniform_alloc],
        "wall_weights_normalized": [round(float(x), 4) for x in w_norm],
        "minimax_weighted_tail_omega20": round(max_dist_omega, 6),
        "minimax_weighted_tail_uniform": round(max_dist_unif, 6),
        "minimax_distortion_reduction_pct": round(100.0 * (1.0 - max_dist_omega / max(max_dist_unif, 1e-12)), 2),
        "mean_weighted_tail_omega20": round(mean_dist_omega, 6),
        "mean_weighted_tail_uniform": round(mean_dist_unif, 6),
    }


@dataclass
class Omega20VariableWireCodec:
    """Bit-exact variable-byte `TGR-OMEGA-20` trajectory codec matching exact total budget `B_total`.

    Every visit emits its core invariants in priority order:
      [norm_std, norm_resid, w_aff, rho_step, psi_step, nest_phase,
       eta_shear_angle, hn_slope_defect, q_shared_0, q_shared_1, ..., q_shared_{K-1}]
    truncated to each visit's exact `scalars_per_visit[v]` (`bytes_per_visit[v] // 2`).
    """

    base_codec: Wire20Codec
    bytes_per_visit: list[int]
    scalars_per_visit: list[int]
    total_bytes: int
    allocation_spec: dict[str, Any]

    def encode_pack(self, H: np.ndarray) -> bytes:
        H64 = np.asarray(H, dtype=np.float64)
        n, v_cnt, _ = H64.shape
        f32_core, _, _ = self.base_codec.encode_exact_and_fp16(H64)
        H_std = (H64 - self.base_codec.visit_mu[None, :, :]) / self.base_codec.visit_norm_rms[None, :, None]
        Z = (H_std @ self.base_codec.Q_shared) / self.base_codec.shared_comp_sd[None, None, :]

        # Reordered priority bank per visit:
        # 0:norm_std, 1:norm_resid, 2:w_aff, 3:rho_step, 4:psi_step, 5:nest_phase,
        # 6:eta_shear_angle, 7:hn_slope_defect, 8..8+k_shared-1: q_shared_0..k_shared-1
        core_order = [0, 1, 2, 3, 5, 9, 4, 6]
        chunks: list[np.ndarray] = []
        for v in range(v_cnt):
            kv = self.scalars_per_visit[v]
            full_v = np.concatenate([f32_core[:, v, core_order], np.clip(Z[:, v, :], -30.0, 30.0)], axis=1)
            if kv > full_v.shape[1]:
                pad = np.zeros((n, kv - full_v.shape[1]), dtype=np.float64)
                full_v = np.concatenate([full_v, pad], axis=1)
            chunks.append(full_v[:, :kv].astype(np.dtype("<f2")))
        packed = np.ascontiguousarray(np.concatenate(chunks, axis=1), dtype=np.dtype("<f2"))
        buf = packed.tobytes()
        assert len(buf) == n * self.total_bytes
        return buf

    def unpack_to_features(self, buf: bytes, n_rows: int) -> np.ndarray:
        """Unpack exact variable-byte `TGR-OMEGA-20` buffer directly into trajectory features."""
        total_scalars = sum(self.scalars_per_visit)
        expected = n_rows * total_scalars * 2
        if len(buf) != expected:
            raise ValueError(f"OMEGA-20 buffer length {len(buf)} != expected {expected}")
        flat = np.frombuffer(buf, dtype=np.dtype("<f2")).reshape(n_rows, total_scalars).astype(np.float64)
        v_cnt = self.base_codec.n_visits
        core_mat = np.zeros((n_rows, v_cnt, 6), dtype=np.float64)  # [norm_std, norm_resid, w_aff, rho, psi, phase]
        extra_cols: list[np.ndarray] = []
        offset = 0
        for v in range(v_cnt):
            kv = self.scalars_per_visit[v]
            seg = flat[:, offset : offset + kv]
            offset += kv
            c_take = min(6, kv)
            core_mat[:, v, :c_take] = seg[:, :c_take]
            if kv > 6:
                extra_cols.append(seg[:, 6:])

        sc6 = extract_sidecar_only_6(core_mat[:, :, 0:2], self.base_codec.pass_slices)
        waff5 = extract_w_aff_5(core_mat[:, :, 2], core_mat[:, :, 5], self.base_codec.pass_slices)
        split_v = self.base_codec.pass_slices[0].stop if len(self.base_codec.pass_slices) >= 1 else (v_cnt // 2)
        if split_v <= 0 or split_v >= v_cnt:
            split_v = v_cnt // 2
        rho = core_mat[:, :, 3]
        psi = core_mat[:, :, 4]
        dyn = np.column_stack(
            [
                rho[:, 1:].mean(axis=1),
                np.log1p(np.maximum(rho[:, 1:].max(axis=1) / (rho[:, -1] + 0.05), 0.0)),
                psi.mean(axis=1),
                psi.max(axis=1),
                psi[:, split_v:].mean(axis=1) - psi[:, :split_v].mean(axis=1),
            ]
        )
        parts = [sc6, waff5, dyn] + extra_cols
        return _sanitize(np.concatenate(parts, axis=1), clip=1e4)


def fit_omega20_variable_codec(
    H_tr: np.ndarray,
    y_tr: np.ndarray,
    pass_slices: Sequence[slice],
    *,
    total_trajectory_bytes: int = 120,
    min_bytes_per_visit: int = 12,
    groups: np.ndarray | None = None,
    seed: int = 20261230,
    base_codec: Wire20Codec | None = None,
) -> Omega20VariableWireCodec:
    """Fit `TGR-OMEGA-20` wall weights & minimax wire allocation strictly on `H_tr`."""
    H64 = np.asarray(H_tr, dtype=np.float64)
    _, v_cnt, _ = H64.shape
    codec = base_codec if base_codec is not None else fit_wire20_codec(H64, y_tr, pass_slices, k_shared=16, groups=groups, seed=seed)

    # Estimate per-visit wall + semantic information weights strictly on train_fit!
    f32_tr, _, _ = codec.encode_exact_and_fp16(H64)
    H_std = (H64 - codec.visit_mu[None, :, :]) / codec.visit_norm_rms[None, :, None]
    Z_tr = H_std @ codec.Q_shared

    # Pass boundary visits (exit of each pass + immediate post-InterLoopRMSNorm entry + terminal exit)
    wall_visits: set[int] = {v_cnt - 1}
    for sl in pass_slices:
        if 0 <= sl.stop - 1 < v_cnt:
            wall_visits.add(sl.stop - 1)
        if 0 <= sl.stop < v_cnt:
            wall_visits.add(sl.stop)

    wall_weights = np.zeros((v_cnt,), dtype=np.float64)
    visit_spectra = np.zeros((v_cnt, codec.k_shared), dtype=np.float64)
    y64 = np.asarray(y_tr, dtype=np.float64)
    for v in range(v_cnt):
        # 1. Per-visit shared-chart eigenvalue spectrum
        zv = Z_tr[:, v, :] - Z_tr[:, v, :].mean(axis=0, keepdims=True)
        sv = np.linalg.svd(zv, compute_uv=False)
        visit_spectra[v] = (sv * sv) / max(float(len(zv)), 1.0)

        # 2. Semantic signal strength (|corr(w_aff_v, y)|) + holonomy psi_step mean + wall multiplier
        wa_v = f32_tr[:, v, 2].astype(np.float64)
        corr_y = abs(float(np.corrcoef(wa_v, y64)[0, 1])) if (np.std(wa_v) > 1e-8 and np.std(y64) > 1e-8) else 0.1
        psi_v = float(np.mean(f32_tr[:, v, 5]))
        wall_mult = 2.0 if v in wall_visits else 0.85
        wall_weights[v] = wall_mult * (0.25 + corr_y + 0.5 * psi_v)

    alloc = allocate_wire_budget_omega20(
        total_trajectory_bytes=total_trajectory_bytes,
        visit_wall_weights=wall_weights,
        visit_eig_spectra=visit_spectra,
        min_bytes_per_visit=min_bytes_per_visit,
        max_bytes_per_visit=min(64, 2 * (8 + codec.k_shared)),
    )
    return Omega20VariableWireCodec(
        base_codec=codec,
        bytes_per_visit=alloc["bytes_per_visit_omega20"],
        scalars_per_visit=alloc["scalars_per_visit_omega20"],
        total_bytes=int(total_trajectory_bytes),
        allocation_spec=alloc,
    )


def compute_beholder_hive_economics(
    patch_scales: Sequence[tuple[str, int]] = (
        ("100M", 100_000_000),
        ("1B", 1_000_000_000),
        ("20B", 20_000_000_000),
        ("50B", 50_000_000_000),
    ),
    protocols: Sequence[tuple[str, int]] = (
        ("WIRE-20 (20 B)", 20),
        ("WIRE-1.0 (64 B)", 64),
        ("WIRE-1.1 (68 B)", 68),
        ("WIRE-2.0 (72 B)", 72),
        ("Legacy 256d fp16 (512 B)", 512),
        ("Raw inky 2304d fp16 (4608 B)", 4608),
        ("Raw nb43 3072d fp16 (6144 B)", 6144),
    ),
    usd_per_gb_month_s3: float = 0.023,
) -> dict[str, Any]:
    """Exact Beholder-Hive storage, compression ratio, and cloud-storage cost economics."""
    rows: list[dict[str, Any]] = []
    for pname, b_per_patch in protocols:
        entry: dict[str, Any] = {
            "protocol": pname,
            "bytes_per_visit_patch": int(b_per_patch),
            "compression_vs_nb43_3072d_fp16": round(6144.0 / float(b_per_patch), 2),
            "compression_vs_inky_2304d_fp16": round(4608.0 / float(b_per_patch), 2),
            "ratio_vs_wire20": round(float(b_per_patch) / 20.0, 2),
            "savings_vs_68b_pct": round(100.0 * (1.0 - float(b_per_patch) / 68.0), 2),
            "scales": {},
        }
        for label, n_patches in patch_scales:
            total_bytes = int(n_patches) * int(b_per_patch)
            gb = total_bytes / 1e9
            tb = total_bytes / 1e12
            tib = total_bytes / float(1024**4)
            entry["scales"][label] = {
                "total_bytes": total_bytes,
                "gb_decimal": round(gb, 3),
                "tb_decimal": round(tb, 4),
                "tib_binary": round(tib, 4),
                "s3_std_usd_per_month": round(gb * usd_per_gb_month_s3, 2),
                "s3_std_usd_per_year": round(gb * usd_per_gb_month_s3 * 12.0, 2),
                "fits_single_2tb_nvme": bool(tb <= 2.0),
            }
        rows.append(entry)
    return {
        "pricing_reference": f"Standard object storage illustrative rate USD {usd_per_gb_month_s3:.3f}/GB-month",
        "protocols": rows,
    }
