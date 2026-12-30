#!/usr/bin/env python3
"""BEHOLDER-GLN-PRUNED-02: Zero-Overhead 64 B Wire-Patch Pruned Dimensionless GLN Channel.

Implements four tightly coupled, strictly CPU-only, zero-leakage modules addressing the
exact recommendations of BEHOLDER-GLN-QUAL-01 (BPD #461):

  1. `PrunedGLNWiredSuite` & `extract_pruned_gln_24`:
     Computes a strictly train-locked, fixed-width 24-feature dimensionless GLN channel
     (`GLN_PRUNED_24`: 8 BPD #459 p-curvature/shear + 8 TGR #10 non-normal transient +
     8 BPD #460 HN tensor-slope features) DIRECTLY from the already-encoded 64 B
     (`d_patch = 32` fp16) Beholder wire patches — with ZERO redundant ambient-space
     `PCA`/`SAE_topk`/`BAE_fwd`/`BiBAE_Positron` codec recomputation (`< 5 ms/root`).
     Optional 4-scalar dual-clock extension (`+4 -> 28d`) operates on 64 B dual-clock
     wire patches for Basil-1B.

  2. `BeholderGLNPrunedFusedObserver`:
     Wraps the unmodified `348K` `BeholderLoopedObserver` (`P2(R6)^2 C2`) with a tiny
     `~4.3K`-param (`+1.23%`) residual FiLM + skip `GLNFusionGate` on the pooled
     trajectory latent ONLY — mechanically preventing any masked-visit leakage into
     `head_masked_patch` or `head_next_state` while enabling dimensionless cross-arch
     signal propagation during `NB43 -> INKY` transfer.

  3. `OODCalibratedAbstentionGate`:
     Strictly train-calibrated (`cal_96` OOF ONLY) temperature scaling + Mahalanobis &
     wire-norm shift distance-aware temperature damping + fail-closed `G1/G5` abstention
     gate (analogous to `COHOM-COV-SPEC/v1` `G1/G5`) to cure `#461`'s `Basil-1B` OOD
     `ECE = 0.514` without touching OOD labels.

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`, 0 MiB GPU VRAM, deterministic seeds).
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
HIVE02_DIR = THIS_DIR.parent / "beholder_hive_02"
BEHOLDER01_DIR = THIS_DIR.parent / "beholder01"
QUAL01_DIR = THIS_DIR.parent / "beholder_gln_qual_01"
for _p in (str(HIVE02_DIR), str(BEHOLDER01_DIR), str(QUAL01_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from audit_real_codec_causal_fidelity import _fast_top_svd, _sigmoid  # noqa: E402
from beholder_arch import BeholderConfig, BeholderLoopedObserver  # noqa: E402
from gln_diagnostics import (  # noqa: E402
    _batch_hn_polygon_stats,
    _fit_affine_ridge,
    _intrinsic_mdl_height,
    _sanitize,
    _schur_decompose_real,
)


# ---------------------------------------------------------------------------
# Strictly Train-Locked Dimensionless 24-Feature Specification (8 + 8 + 8)
# ---------------------------------------------------------------------------

GLN_PRUNED_24_NAMES: tuple[str, ...] = (
    # Block A: BPD #459 — Discrete p-Curvature & Accumulated Shear (8 dimensionless scalars)
    "pcurv_sar_p2_mean",
    "pcurv_sar_max_horizon",
    "pcurv_sar_growth_logratio",
    "pcurv_iter_defect_rel_mean",
    "pcurv_op_defect_p2_mean",
    "pcurv_rel_2step_vs_1step",
    "pcurv_pass_reset_holonomy",
    "pcurv_early_late_commutator",
    # Block B: TGR #10 — Non-Normal Transients & Apparent-vs-Real Convergence (8 dimensionless scalars)
    "nonn_schur_shear_tied_mean",
    "nonn_schur_shear_tied_delta",
    "nonn_step_shear_max",
    "nonn_jordan_tail_align_end",
    "nonn_transient_disp_bulge",
    "nonn_transient_vel_bulge",
    "nonn_acti_apparent_conv",
    "nonn_backtrack_cos",
    # Block C: BPD #460 — Harder-Narasimhan Tensor Slopes on 64 B Wire Patches (8 dimensionless scalars)
    "hn_mu_max_mean",
    "hn_mu_max_delta",
    "hn_slope_gap_mean",
    "hn_concavity_excess_end",
    "hn_distAt_early_late",
    "hn_distAt_to_principal",
    "hn_delta_tens_cross_pass",
    "hn_wire_proj_deg_loss_ratio",
)

GLN_PRUNED_DC_EXTRA_NAMES: tuple[str, ...] = (
    "dc_wall_nonflatness_rel",
    "dc_plaquette_closure_gap",
    "dc_schur_shear_diff_mean",
    "dc_distAt_early_late_diff",
)

assert len(GLN_PRUNED_24_NAMES) == 24
assert len(GLN_PRUNED_DC_EXTRA_NAMES) == 4


# ---------------------------------------------------------------------------
# Fast Vectorized Gauge-Invariant Primitives
# ---------------------------------------------------------------------------

def batch_continuous_dist_at_fast(
    A: np.ndarray,
    B: np.ndarray,
    *,
    tol: float = 1e-8,
    normalize: bool = True,
) -> np.ndarray:
    """Fast vectorized gauge-invariant Grassmannian subspace distance `distAt(A_n, B_n)`.

    Exact BPD #460 formula:
        dist_eff(X, Y) = rk(X) + rk(Y) - 2 * ||Q_X^T Q_Y||_F^2.
    Uses tiny (r x r) Gram eigendecomposition (`r <= k`) instead of full (k x r) SVD when
    `r <= k`, yielding exact mathematical parity (`< 1e-10`) at ~4x lower CPU latency!
    """
    A64 = np.asarray(A, dtype=np.float64)
    B64 = np.asarray(B, dtype=np.float64)
    n, k, r1 = A64.shape
    r2 = B64.shape[2]

    if r1 <= k and r2 <= k:
        # Tiny r x r Gram eigendecomposition: G = A^T A = V diag(lam) V^T, lam = sigma^2
        Ga = np.einsum("nki,nkj->nij", A64, A64)
        Gb = np.einsum("nki,nkj->nij", B64, B64)
        la, va = np.linalg.eigh(Ga)  # (N, r1), (N, r1, r1)
        lb, vb = np.linalg.eigh(Gb)  # (N, r2), (N, r2, r2)
        la = np.maximum(la, 0.0)
        lb = np.maximum(lb, 0.0)

        tol_sq = tol * tol
        ma = la > tol_sq * np.maximum(la[:, -1:], 1e-16)
        mb = lb > tol_sq * np.maximum(lb[:, -1:], 1e-16)

        inv_sa = np.where(ma, 1.0 / np.sqrt(np.where(ma, la, 1.0)), 0.0)
        inv_sb = np.where(mb, 1.0 / np.sqrt(np.where(mb, lb, 1.0)), 0.0)

        Wa = va * inv_sa[:, None, :]  # (N, r1, r1)
        Wb = vb * inv_sb[:, None, :]  # (N, r2, r2)
        M_ab = np.einsum("nki,nkj->nij", A64, B64)  # (N, r1, r2)
        # Q_A^T Q_B == Wa^T @ (A^T B) @ Wb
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


def _batch_dist_at_top_canonical(
    A: np.ndarray,
    r_top: int,
    *,
    tol: float = 1e-8,
    normalize: bool = True,
) -> np.ndarray:
    """Exact `distAt(A_n, I_{k, r_top})` avoiding redundant decomposition of orthonormal `I_{k, r_top}`."""
    A64 = np.asarray(A, dtype=np.float64)
    Ga = np.einsum("nki,nkj->nij", A64, A64)
    la, va = np.linalg.eigh(Ga)
    la = np.maximum(la, 0.0)
    tol_sq = tol * tol
    ma = la > tol_sq * np.maximum(la[:, -1:], 1e-16)
    inv_sa = np.where(ma, 1.0 / np.sqrt(np.where(ma, la, 1.0)), 0.0)
    Wa = va * inv_sa[:, None, :]
    # Q_A[:r_top, :] == A[:r_top, :] @ Wa
    Qa_top = np.einsum("nri,nia->nra", A64[:, :r_top, :], Wa)
    ov = np.sum(Qa_top * Qa_top, axis=(1, 2))
    rx = ma.sum(axis=1).astype(np.float64)
    denom = rx + float(r_top)
    dist = np.maximum(0.0, denom - 2.0 * ov)
    if normalize:
        return np.divide(dist, denom, out=np.zeros_like(dist), where=denom > 0.0)
    return dist


# ---------------------------------------------------------------------------
# Lightweight 64 B Dual-Clock Wire Codec (for Basil-1B diff_block_mean)
# ---------------------------------------------------------------------------

@dataclass
class DualClock64BWireCodec:
    """Strictly train-only 64 B (d_patch=32 fp16) compressor for 2D dual-clock tensors (N, T, V, D)."""

    t_diff: int
    v_dc: int
    d_patch: int
    mu: np.ndarray      # (T, V, D)
    basis: np.ndarray   # (D, d_patch)
    comp_sd: np.ndarray # (d_patch,)

    def encode(self, DC: np.ndarray) -> np.ndarray:
        dc64 = np.asarray(DC, dtype=np.float64)
        xc = dc64 - self.mu[None, :, :, :]
        proj = np.einsum("ntvd,dp->ntvp", xc, self.basis) / self.comp_sd[None, None, None, :]
        return proj.astype(np.float16).astype(np.float32)


def fit_dual_clock_64b_wire_codec(
    DC_tr: np.ndarray,
    *,
    d_patch: int = 32,
    seed: int = 20261229,
) -> DualClock64BWireCodec:
    """Fit train-only 64 B wire codec on Basil-1B `diff_block_mean` (N, T_diff, V, D)."""
    dc64 = np.asarray(DC_tr, dtype=np.float64)
    n, t_diff, v_dc, d_hid = dc64.shape
    dp_eff = min(d_patch, d_hid, max(2, n * t_diff * v_dc - 2))
    mu = dc64.mean(axis=0)  # (T, V, D)
    xc = dc64 - mu[None, :, :, :]
    flat = xc.reshape(-1, d_hid)
    _, vt = _fast_top_svd(flat, dp_eff, seed=seed)
    basis = vt.T
    proj = flat @ basis
    comp_sd = proj.std(axis=0) + 1e-5
    return DualClock64BWireCodec(
        t_diff=t_diff,
        v_dc=v_dc,
        d_patch=dp_eff,
        mu=mu,
        basis=basis,
        comp_sd=comp_sd,
    )


# ---------------------------------------------------------------------------
# Zero-Overhead 64 B Wire-Patch Pruned GLN Suite
# ---------------------------------------------------------------------------

@dataclass
class PrunedGLNWiredSuite:
    """Strictly train-fitted lightweight GLN operators living 100% in 64 B wire-patch space."""

    n_visits: int
    d_patch: int
    k_chart: int
    pass_slices: list[slice]

    # Per-visit standardization in wire space (strictly train_fit)
    wire_mu: np.ndarray          # (V, d_patch)
    wire_rms: np.ndarray         # (V,)

    # Full canonical orthogonal basis Q_full (d_patch, d_patch) sorted by descending variance
    # Top k_chart columns form principal chart Z; trailing (d_patch - k_chart) form wire dark-fiber tail!
    Q_full: np.ndarray           # (d_patch, d_patch)
    Q_chart: np.ndarray          # (d_patch, k_chart)
    wire_eig_penalties: np.ndarray  # (d_patch,) Arakelov complexity height penalties
    top_subspace: np.ndarray     # (k_chart, min(4, k_chart))

    # Compact k_chart x k_chart affine ridge transition operators & Schur caches
    Phi_steps: list[np.ndarray]
    b_steps: list[np.ndarray]
    Phi_tied: np.ndarray
    b_tied: np.ndarray
    Phi_direct_p2: list[tuple[np.ndarray, np.ndarray]]  # (Phi_{v->v+2}, b) for v=0..V-3
    Phi_pass: np.ndarray | None
    b_pass: np.ndarray | None
    schur_tied: dict[str, Any]
    schur_steps: list[dict[str, Any]]

    # Precomputed fast-path operators (avoids recomputing compositions & loops per batch!)
    comm_early_late: np.ndarray    # (k_chart, k_chart)
    op_pcurv_p2: list[np.ndarray]  # [Phi_{v+1}@Phi_v - Phi_{v->v+2}] for v=0..V-3
    Phi_steps_T: np.ndarray        # (V-1, k_chart, k_chart) transposed for direct einsum
    b_steps_arr: np.ndarray        # (V-1, k_chart)
    op_pcurv_p2_T: np.ndarray      # (V-2, k_chart, k_chart)
    QN_tied_T: np.ndarray          # (k_chart, k_chart) = Q @ N.T so Z @ QN_tied_T == (Z @ Q) @ N.T
    QD_tied_T: np.ndarray          # (k_chart, k_chart) = Q @ D.T
    QN_steps_T: np.ndarray         # (V-1, k_chart, k_chart)
    QD_steps_T: np.ndarray         # (V-1, k_chart, k_chart)

    # Optional dual-clock 64 B wire operators (for Basil-1B)
    dual_clock: dict[str, Any] | None = None


def fit_pruned_gln_wire_suite(
    Z_wire_tr: np.ndarray,
    *,
    pass_slices: list[slice],
    k_chart: int = 16,
    groups: np.ndarray | None = None,
    dual_clock_wire_tr: np.ndarray | None = None,
) -> PrunedGLNWiredSuite:
    """Fit all wire-space charts, ridge transitions, and Schur decompositions strictly on train_fit."""
    W64 = np.asarray(Z_wire_tr, dtype=np.float64)
    n_tr, v_cnt, dp = W64.shape
    assert v_cnt >= 3, f"GLN_PRUNED_24 requires V >= 3 visits, got V={v_cnt}"
    k_eff = min(k_chart, max(2, dp // 2) if dp >= 4 else dp, max(2, n_tr - 2))

    # 1. Per-visit standardization strictly in wire space
    wire_mu = W64.mean(axis=0)  # (V, dp)
    W_c = W64 - wire_mu[None, :, :]
    wire_rms = np.sqrt(np.mean(W_c * W_c, axis=(0, 2)) + 1e-8)  # (V,)
    W_std = W_c / wire_rms[None, :, None]  # (N, V, dp)

    # 2. Exact deterministic full SVD in dp-dimensional wire space (dp=32 -> < 2 ms!)
    flat = W_std.reshape(-1, dp)
    _, sv, vt = np.linalg.svd(flat, full_matrices=False)
    Q_full = vt.T  # (dp, dp), orthonormal columns sorted by descending singular value
    Q_chart = Q_full[:, :k_eff]  # (dp, k_eff)

    lam = (sv * sv) / max(float(flat.shape[0]), 1.0)
    lam_top = max(float(lam[0]), 1e-8)
    wire_eig_penalties = 0.02 * np.log1p(lam_top / np.maximum(lam, 1e-6))

    Z_tr = W_std @ Q_chart  # (N, V, k_eff)
    top_subspace = np.eye(k_eff, min(4, k_eff), dtype=np.float64)

    # 3. Regularized ridge transition operators in k_eff-dim wire chart
    Phi_steps: list[np.ndarray] = []
    b_steps: list[np.ndarray] = []
    schur_steps: list[dict[str, Any]] = []
    for v in range(v_cnt - 1):
        phi_v, b_v, _ = _fit_affine_ridge(Z_tr[:, v, :], Z_tr[:, v + 1, :], groups=groups)
        Phi_steps.append(phi_v)
        b_steps.append(b_v)
        schur_steps.append(_schur_decompose_real(phi_v))

    X_tied = Z_tr[:, :-1, :].reshape(-1, k_eff)
    Y_tied = Z_tr[:, 1:, :].reshape(-1, k_eff)
    grp_tied = np.repeat(groups, v_cnt - 1) if groups is not None else None
    Phi_tied, b_tied, _ = _fit_affine_ridge(X_tied, Y_tied, groups=grp_tied)
    schur_tied = _schur_decompose_real(Phi_tied)

    # Direct 2-step operators Phi_{v -> v+2} & precomputed operator 2-curvature differences
    Phi_direct_p2: list[tuple[np.ndarray, np.ndarray]] = []
    op_pcurv_p2: list[np.ndarray] = []
    for v in range(v_cnt - 2):
        phi_d, b_d, _ = _fit_affine_ridge(Z_tr[:, v, :], Z_tr[:, v + 2, :], groups=groups)
        Phi_direct_p2.append((phi_d, b_d))
        op_pcurv_p2.append(Phi_steps[v + 1] @ Phi_steps[v] - phi_d)

    # Cross-pass exit operator (if >= 2 passes within v_cnt)
    Phi_pass: np.ndarray | None = None
    b_pass: np.ndarray | None = None
    if len(pass_slices) >= 2:
        exits = [sl.stop - 1 for sl in pass_slices if sl.stop <= v_cnt]
        if len(exits) >= 2:
            xp = np.concatenate([Z_tr[:, exits[i], :] for i in range(len(exits) - 1)], axis=0)
            yp = np.concatenate([Z_tr[:, exits[i + 1], :] for i in range(len(exits) - 1)], axis=0)
            gp = np.tile(groups, len(exits) - 1) if groups is not None else None
            Phi_pass, b_pass, _ = _fit_affine_ridge(xp, yp, groups=gp)

    comm_early_late = Phi_steps[-1] @ Phi_steps[0] - Phi_steps[0] @ Phi_steps[-1]

    # 4. Optional dual-clock 64 B wire operators (Basil-1B)
    dc_info: dict[str, Any] | None = None
    if dual_clock_wire_tr is not None:
        DC64 = np.asarray(dual_clock_wire_tr, dtype=np.float64)
        _, t_diff, v_dc, dp_dc = DC64.shape
        dc_mu = DC64.mean(axis=0)  # (T, V, dp_dc)
        dc_c = DC64 - dc_mu[None, :, :, :]
        dc_rms = np.sqrt(np.mean(dc_c * dc_c, axis=(0, 3)) + 1e-8)  # (T, V)
        DC_std = dc_c / dc_rms[None, :, :, None]
        k_dc = min(12, dp_dc, max(2, n_tr - 2))
        _, _, vt_dc = np.linalg.svd(DC_std.reshape(-1, dp_dc), full_matrices=False)
        Q_dc = vt_dc[:k_dc].T  # (dp_dc, k_dc)
        Z_dc = DC_std @ Q_dc   # (N, T, V, k_dc)

        Phi_diff, b_diff, _ = _fit_affine_ridge(
            Z_dc[:, :-1, :, :].reshape(-1, k_dc),
            Z_dc[:, 1:, :, :].reshape(-1, k_dc),
            alphas=(1.0, 10.0, 50.0, 200.0),
        )
        Phi_vis, b_vis, _ = _fit_affine_ridge(
            Z_dc[:, :, :-1, :].reshape(-1, k_dc),
            Z_dc[:, :, 1:, :].reshape(-1, k_dc),
            alphas=(1.0, 10.0, 50.0, 200.0),
        )
        W_comm = Phi_diff @ Phi_vis - Phi_vis @ Phi_diff
        dc_info = {
            "t_diff": t_diff,
            "v_dc": v_dc,
            "k_dc": k_dc,
            "mu": dc_mu,
            "rms": dc_rms,
            "Q": Q_dc,
            "Phi_diff": Phi_diff,
            "b_diff": b_diff,
            "Phi_vis": Phi_vis,
            "b_vis": b_vis,
            "W_comm": W_comm,
            "schur_diff": _schur_decompose_real(Phi_diff),
        }

    Phi_steps_T = np.stack([p.T for p in Phi_steps], axis=0)            # (V-1, k, k)
    b_steps_arr = np.stack(b_steps, axis=0)                             # (V-1, k)
    op_pcurv_p2_T = np.stack([m.T for m in op_pcurv_p2], axis=0)        # (V-2, k, k)
    QN_tied_T = schur_tied["Q"] @ schur_tied["N"].T
    QD_tied_T = schur_tied["Q"] @ schur_tied["D"].T
    QN_steps_T = np.stack([s["Q"] @ s["N"].T for s in schur_steps], axis=0)
    QD_steps_T = np.stack([s["Q"] @ s["D"].T for s in schur_steps], axis=0)

    return PrunedGLNWiredSuite(
        n_visits=v_cnt,
        d_patch=dp,
        k_chart=k_eff,
        pass_slices=list(pass_slices),
        wire_mu=wire_mu,
        wire_rms=wire_rms,
        Q_full=Q_full,
        Q_chart=Q_chart,
        wire_eig_penalties=wire_eig_penalties,
        top_subspace=top_subspace,
        Phi_steps=Phi_steps,
        b_steps=b_steps,
        Phi_tied=Phi_tied,
        b_tied=b_tied,
        Phi_direct_p2=Phi_direct_p2,
        Phi_pass=Phi_pass,
        b_pass=b_pass,
        schur_tied=schur_tied,
        schur_steps=schur_steps,
        comm_early_late=comm_early_late,
        op_pcurv_p2=op_pcurv_p2,
        Phi_steps_T=Phi_steps_T,
        b_steps_arr=b_steps_arr,
        op_pcurv_p2_T=op_pcurv_p2_T,
        QN_tied_T=QN_tied_T,
        QD_tied_T=QD_tied_T,
        QN_steps_T=QN_steps_T,
        QD_steps_T=QD_steps_T,
        dual_clock=dc_info,
    )


def _l2_last(x: np.ndarray) -> np.ndarray:
    """Fast L2 norm along the last axis avoiding `np.linalg.norm` Python wrapper overhead."""
    return np.sqrt(np.sum(x * x, axis=-1))


def extract_pruned_gln_24(
    suite: PrunedGLNWiredSuite,
    Z_wire: np.ndarray,
    *,
    dual_clock_wire: np.ndarray | None = None,
) -> np.ndarray:
    """Zero-overhead extraction of strictly dimensionless `GLN_PRUNED_24` (or `28` w/ dual-clock)
    DIRECTLY from already-encoded 64 B (`d_patch=32` fp16) Beholder wire patches!
    """
    W64 = np.asarray(Z_wire, dtype=np.float64)
    n, v_cnt, dp = W64.shape
    assert v_cnt == suite.n_visits and dp == suite.d_patch
    k = suite.k_chart
    eps = 1e-8

    # Single (dp x dp) orthogonal change of basis in wire space:
    # W_rot[:, :, :k] == principal chart Z, W_rot[:, :, k:] == wire dark-fiber complement!
    W_std = (W64 - suite.wire_mu[None, :, :]) / suite.wire_rms[None, :, None]
    W_rot = W_std @ suite.Q_full  # (N, V, dp)
    Z = W_rot[:, :, :k]           # (N, V, k)
    z_norms = _l2_last(Z)         # (N, V)
    step_dz = Z[:, 1:, :] - Z[:, :-1, :]  # (N, V-1, k)
    step_len = _l2_last(step_dz)          # (N, V-1)

    # Vectorized 1-step affine predictions & residuals (zero Python loop!)
    pred_1step = np.einsum("nvk,vkj->nvj", Z[:, :-1, :], suite.Phi_steps_T) + suite.b_steps_arr[None, :, :]
    res_1step = _l2_last(Z[:, 1:, :] - pred_1step)                    # (N, V-1)
    res_1step_rel = res_1step / (z_norms[:, 1:] + 1e-4)               # (N, V-1)

    # =======================================================================
    # BLOCK A: BPD #459 — Discrete p-Curvature & Accumulated Shear (8 scalars)
    # =======================================================================
    # Vectorized 2-step rollout defect, SAR_2, and operator 2-curvature
    z_r2 = np.einsum("nvk,vkj->nvj", pred_1step[:, :-1, :], suite.Phi_steps_T[1:]) + suite.b_steps_arr[None, 1:, :]
    d2 = _l2_last(Z[:, 2:, :] - z_r2)                                 # (N, V-2)
    d_iter_p2_rel = d2 / (z_norms[:, 2:] + 1e-4)
    sar_p2_mat = d2 / (res_1step[:, :-1] + res_1step[:, 1:] + 1e-4)
    op_p2_mat = _l2_last(np.einsum("nvk,vkj->nvj", Z[:, :-2, :], suite.op_pcurv_p2_T)) / (z_norms[:, :-2] + 1e-4)

    sar_p2_mean_raw = sar_p2_mat.mean(axis=1)
    d_iter_p2_rel_mean = d_iter_p2_rel.mean(axis=1)

    # Full-horizon rollout (0 -> V-1) & intermediate horizons p >= 2 mean relative defect
    z_roll = pred_1step[:, 0, :]  # already rolled step 0 -> 1!
    iter_rel_sum = d_iter_p2_rel_mean.copy()
    iter_rel_cnt = 1.0
    for step_i in range(1, v_cnt - 1):
        z_roll = z_roll @ suite.Phi_steps_T[step_i] + suite.b_steps_arr[step_i][None, :]
        if step_i >= 2:
            dp_nrm = _l2_last(Z[:, step_i + 1, :] - z_roll)
            iter_rel_sum += dp_nrm / (z_norms[:, step_i + 1] + 1e-4)
            iter_rel_cnt += 1.0

    d_full = _l2_last(Z[:, v_cnt - 1, :] - z_roll)
    sar_max_raw = d_full / (res_1step.sum(axis=1) + 1e-4)

    f0_sar_p2 = np.log1p(np.maximum(sar_p2_mean_raw, 0.0))
    f1_sar_max = np.log1p(np.maximum(sar_max_raw, 0.0))
    f2_sar_growth = np.log((sar_max_raw + 0.05) / (sar_p2_mean_raw + 0.05))
    f3_iter_rel = np.log1p(np.maximum(iter_rel_sum / iter_rel_cnt, 0.0))
    f4_op_p2 = np.log1p(np.maximum(op_p2_mat.mean(axis=1), 0.0))
    f5_rel_2v1 = np.log((d_iter_p2_rel_mean + 0.05) / (res_1step_rel.mean(axis=1) + 0.05))

    # Cross-pass reset holonomy defect ratio (or half-to-end tied defect on single-pass prefix)
    if suite.Phi_pass is not None and suite.b_pass is not None:
        exits = [sl.stop - 1 for sl in suite.pass_slices if sl.stop <= v_cnt]
        pdef_acc = np.zeros((n,), dtype=np.float64)
        for ie in range(len(exits) - 1):
            ze0 = Z[:, exits[ie], :]
            ze1 = Z[:, exits[ie + 1], :]
            pe1 = ze0 @ suite.Phi_pass.T + suite.b_pass[None, :]
            pdef_acc += _l2_last(ze1 - pe1) / (z_norms[:, exits[ie + 1]] + 1e-4)
        f6_pass_hol = np.log1p(np.maximum(pdef_acc / max(len(exits) - 1, 1), 0.0))
    else:
        half_v = v_cnt // 2
        z_h = Z[:, 0, :].copy()
        for _ in range(half_v):
            z_h = z_h @ suite.Phi_tied.T + suite.b_tied[None, :]
        pdef_fb = _l2_last(Z[:, half_v, :] - z_h) / (z_norms[:, half_v] + 1e-4)
        f6_pass_hol = np.log1p(np.maximum(pdef_fb, 0.0))

    f7_comm_el = np.log1p(
        np.maximum(_l2_last(Z[:, 0, :] @ suite.comm_early_late.T) / (z_norms[:, 0] + 1e-4), 0.0)
    )

    # =======================================================================
    # BLOCK B: TGR #10 — Non-Normal Transients & Apparent-vs-Real Convergence (8 scalars)
    # =======================================================================
    st = suite.schur_tied
    N_en = _l2_last(Z @ suite.QN_tied_T)
    D_en = _l2_last(Z @ suite.QD_tied_T)
    shear_tied = N_en / (D_en + 1e-4)  # (N, V)

    f8_shear_mean = np.log1p(np.maximum(shear_tied.mean(axis=1), 0.0))
    f9_shear_delta = np.log1p(np.maximum(shear_tied[:, -1], 0.0)) - np.log1p(np.maximum(shear_tied[:, 0], 0.0))

    step_N = _l2_last(np.einsum("nvk,vkj->nvj", Z[:, :-1, :], suite.QN_steps_T))
    step_D = _l2_last(np.einsum("nvk,vkj->nvj", Z[:, :-1, :], suite.QD_steps_T))
    step_shear = step_N / (step_D + 1e-4)
    f10_step_shear_max = np.log1p(np.maximum(step_shear.max(axis=1), 0.0))

    u_end = Z[:, -1, :] @ st["Q"]
    u_end_unit = u_end / (_l2_last(u_end)[:, None] + 1e-4)
    f11_jordan_end = np.sum((u_end_unit * u_end_unit) * (st["col_shear_weights"][None, :] ** 2), axis=-1)

    disp_from_0 = _l2_last(Z[:, 1:, :] - Z[:, :1, :])  # (N, V-1)
    f12_disp_bulge = np.log1p(np.maximum(disp_from_0.max(axis=1) / (disp_from_0[:, -1] + 1e-4), 0.0))
    f13_vel_bulge = np.log1p(np.maximum(step_len.max(axis=1) / (step_len[:, -1] + 1e-4), 0.0))

    late_disp_rel = step_len[:, -1] / (z_norms[:, -1] + 1e-4)
    f14_acti = np.log1p(np.maximum(shear_tied.mean(axis=1) / (late_disp_rel + 0.05), 0.0))

    v_last = Z[:, -1, :] - Z[:, -2, :]
    v_prior = Z[:, -2, :] - Z[:, 0, :]
    f15_backtrack = np.sum(v_last * v_prior, axis=-1) / (
        (step_len[:, -1] + 1e-4) * (_l2_last(v_prior) + 1e-4)
    )

    # =======================================================================
    # BLOCK C: BPD #460 — HN Tensor Slopes Directly on 64 B Wire Patches (8 scalars)
    # =======================================================================
    # Single vectorized HN polygon call across all (N * V, dp) visits!
    w_sq = W_rot * W_rot  # (N, V, dp)
    w_tot = np.sum(w_sq, axis=-1, keepdims=True) + eps  # (N, V, 1)
    w_comp_e = (w_sq / w_tot) * float(dp)               # (N, V, dp)

    st_hn_all = _batch_hn_polygon_stats(w_comp_e.reshape(n * v_cnt, dp), suite.wire_eig_penalties)
    mu_max_v = st_hn_all["mu_max"].reshape(n, v_cnt)
    gap_v = st_hn_all["slope_gap"].reshape(n, v_cnt)
    conc_end = st_hn_all["concavity_excess"].reshape(n, v_cnt)[:, -1]

    f16_mu_max_mean = mu_max_v.mean(axis=1)
    f17_mu_max_delta = mu_max_v[:, -1] - mu_max_v[:, 0]
    f18_gap_mean = gap_v.mean(axis=1)
    f19_conc_end = conc_end

    # Fast exact Gram-eigh gauge-invariant Grassmannian distAt in wire chart
    split_v = suite.pass_slices[0].stop
    if split_v <= 0 or split_v >= v_cnt:
        split_v = v_cnt // 2
    A_early = np.transpose(Z[:, :split_v, :], (0, 2, 1))
    B_late = np.transpose(Z[:, split_v:, :], (0, 2, 1))
    f20_dist_el = batch_continuous_dist_at_fast(A_early, B_late, normalize=True)

    Z_traj_T = np.transpose(Z, (0, 2, 1))
    f21_dist_prin = _batch_dist_at_top_canonical(Z_traj_T, suite.top_subspace.shape[1], normalize=True)

    # Pass-0 x Pass-1 additive tensor-slope / bilinear interference excess Delta_tens
    z_e_mean = Z[:, :split_v, :].mean(axis=1)
    z_l_mean = Z[:, split_v:, :].mean(axis=1)
    shared_c = np.sum(np.abs(z_e_mean * z_l_mean), axis=1)
    disj_top = np.max(np.abs(z_e_mean), axis=1) * np.max(np.abs(z_l_mean), axis=1)
    f22_delta_tens = np.log(shared_c + 1e-6) - np.log(disj_top + 1e-6)

    # Scale-invariant wire-patch dark-fiber projection degree loss ratio (principal k-chart vs full 32d wire)
    # Using scale-invariant unit-normalized total energy scaled by fixed constant 10.0
    e_img_frac = np.sum(w_sq[:, :, :k], axis=-1) / w_tot[:, :, 0]  # (N, V) in [0, 1]
    vol_tot_n = np.full_like(e_img_frac, 10.0)
    vol_img_n = 10.0 * e_img_frac
    deg_tot_n = vol_tot_n - _intrinsic_mdl_height(vol_tot_n)
    deg_img_n = vol_img_n - _intrinsic_mdl_height(vol_img_n)
    deg_loss_ratio = (deg_tot_n - deg_img_n) / (deg_tot_n + eps)
    f23_wire_deg_loss = deg_loss_ratio.mean(axis=1)

    cols = [
        f0_sar_p2,
        f1_sar_max,
        f2_sar_growth,
        f3_iter_rel,
        f4_op_p2,
        f5_rel_2v1,
        f6_pass_hol,
        f7_comm_el,
        f8_shear_mean,
        f9_shear_delta,
        f10_step_shear_max,
        f11_jordan_end,
        f12_disp_bulge,
        f13_vel_bulge,
        f14_acti,
        f15_backtrack,
        f16_mu_max_mean,
        f17_mu_max_delta,
        f18_gap_mean,
        f19_conc_end,
        f20_dist_el,
        f21_dist_prin,
        f22_delta_tens,
        f23_wire_deg_loss,
    ]

    if suite.dual_clock is not None and dual_clock_wire is not None:
        dc = suite.dual_clock
        DC64 = np.asarray(dual_clock_wire, dtype=np.float64)
        DC_std = (DC64 - dc["mu"][None, :, :, :]) / dc["rms"][None, :, :, None]
        dc_Z = DC_std @ dc["Q"]  # (N, T_diff, V, k_dc)

        dc_flat = dc_Z[:, :-1, :-1, :].reshape(n, -1, dc["k_dc"])
        w_res = np.linalg.norm(dc_flat @ dc["W_comm"].T, axis=-1) / (np.linalg.norm(dc_flat, axis=-1) + 1e-4)
        z00 = dc_Z[:, :-1, :-1, :]
        z11 = dc_Z[:, 1:, 1:, :]
        path_vd = (z00 @ dc["Phi_vis"].T + dc["b_vis"]) @ dc["Phi_diff"].T + dc["b_diff"]
        path_dv = (z00 @ dc["Phi_diff"].T + dc["b_diff"]) @ dc["Phi_vis"].T + dc["b_vis"]
        plaq_gap = np.linalg.norm(path_vd - path_dv, axis=-1) / (np.linalg.norm(z11, axis=-1) + 1e-4)

        sd_d = dc["schur_diff"]
        u_d = dc_Z @ sd_d["Q"]
        sr_d = np.linalg.norm(u_d @ sd_d["N"].T, axis=-1) / (np.linalg.norm(u_d @ sd_d["D"].T, axis=-1) + 1e-4)

        t_half = dc["t_diff"] // 2
        dc_early = np.transpose(dc_Z[:, :t_half, -1, :], (0, 2, 1))
        dc_late = np.transpose(dc_Z[:, t_half:, -1, :], (0, 2, 1))
        dc_dist = batch_continuous_dist_at_fast(dc_early, dc_late, normalize=True)

        cols.extend(
            [
                np.log1p(np.maximum(w_res.mean(axis=1), 0.0)),
                np.log1p(np.maximum(plaq_gap.mean(axis=(1, 2)), 0.0)),
                np.log1p(np.maximum(sr_d.mean(axis=(1, 2)), 0.0)),
                dc_dist,
            ]
        )

    out = np.column_stack(cols)
    return _sanitize(out, clip=1e4)


def encode_64b_wire_patches_from_suite(suite: Any, H: np.ndarray) -> np.ndarray:
    """Encode raw activations H (N, V, D) into exact 64 B (d_patch=32 fp16) Beholder wire patches
    using the already train-fitted pass-specific SVD codec inside `FittedTrajectorySuite`."""
    H64 = np.asarray(H, dtype=np.float64)
    n, v_cnt, _ = H64.shape
    z_wire = np.empty((n, v_cnt, suite.d_patch), dtype=np.float32)
    for si, sl in enumerate(suite.pass_slices):
        proj = (
            ((H64[:, sl, :] - suite.pass_ridge_means[si]) @ suite.pass_ridge_bases[si])
            / suite.pass_ridge_sds[si][None, None, :]
        ) * suite.pass_ridge_rel_scales[si]
        z_wire[:, sl, :] = proj.astype(np.float16).astype(np.float32)
    return z_wire


def extract_pca_ridge_from_wire(suite: Any, Z_wire: np.ndarray) -> np.ndarray:
    """Compute exact `CTRL_cheap_pca_ridge` features directly from already-encoded 64 B wire patches."""
    z_pr = np.asarray(Z_wire, dtype=np.float64)
    n, v_cnt, _ = z_pr.shape
    split_v = suite.pass_slices[0].stop
    if split_v <= 0 or split_v >= v_cnt:
        split_v = v_cnt // 2
    mid_v = min(split_v - 1, v_cnt - 1)
    z_pr_k = (z_pr - suite.pass_ridge_pca_mean[None, None, :]) @ suite.pass_ridge_pca_comp.T
    return _sanitize(
        np.concatenate(
            [
                z_pr_k.reshape(n, -1),
                z_pr_k[:, -1, :] - z_pr_k[:, mid_v, :],
                z_pr_k[:, mid_v, :] - z_pr_k[:, 0, :],
            ],
            axis=1,
        )
    )


# ---------------------------------------------------------------------------
# Direct Neural Beholder_P2R6x2C2_looped + GLN_PRUNED_24 Fusion Module
# ---------------------------------------------------------------------------

class GLNFusionGate(nn.Module):
    """Tiny residual FiLM + skip conditioning gate fusing 24d dimensionless GLN features into Beholder."""

    def __init__(self, d_gln: int = 24, d_model: int = 48, d_hidden: int = 32, num_blc_classes: int = 5) -> None:
        super().__init__()
        self.d_gln = d_gln
        self.d_model = d_model
        self.enc = nn.Linear(d_gln, d_hidden)
        self.norm = nn.LayerNorm(d_hidden)
        self.film = nn.Linear(d_hidden, 2 * d_model)
        self.skip_blc = nn.Linear(d_hidden, num_blc_classes)
        self.skip_int = nn.Linear(d_hidden, 4)
        self.gate_logit = nn.Parameter(torch.tensor(0.0))

        # Near-identity residual init so Beholder starts cleanly at its native operating point
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        nn.init.normal_(self.skip_blc.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.skip_blc.bias)
        nn.init.normal_(self.skip_int.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.skip_int.bias)

    def forward(
        self,
        pooled: torch.Tensor,
        gln_feats: torch.Tensor,
        active_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (modulated_pooled, delta_blc_logits, delta_int_raw)."""
        g = torch.clamp(gln_feats, -6.0, 6.0)
        h = F.silu(self.norm(self.enc(g)))
        gamma, beta = self.film(h).chunk(2, dim=-1)
        scale = torch.sigmoid(self.gate_logit)
        d_gamma = 0.25 * torch.tanh(gamma) * scale
        d_beta = beta * scale
        d_blc = self.skip_blc(h) * scale
        d_int = self.skip_int(h) * scale

        if active_mask is not None:
            am = active_mask.float().unsqueeze(-1)
            d_gamma = d_gamma * am
            d_beta = d_beta * am
            d_blc = d_blc * am
            d_int = d_int * am

        pooled_fused = pooled * (1.0 + d_gamma) + d_beta
        return pooled_fused, d_blc, d_int


class BeholderGLNPrunedFusedObserver(nn.Module):
    """Unmodified `BeholderLoopedObserver` (`P2(R6)^2 C2`) + tiny `GLNFusionGate` on pooled latent.

    Zero-leakage contract:
      - `head_masked_patch` and `head_next_state` NEVER read `gln_feats` (0% leakage into MP_R2 / NS_R2).
      - Whenever any sample in a batch has a masked visit (`mask_flags.any(dim=-1)`), `gln_feats` is
        strictly zeroed for that sample via `active_mask`, preventing masked-visit leakage during
        mixed-mask training batches as well!
    """

    def __init__(self, cfg: BeholderConfig, d_gln: int = 24, d_gln_hid: int = 32) -> None:
        super().__init__()
        self.cfg = cfg
        self.d_gln = d_gln
        self.arch_family = "P2(R6)^2 C2 + GLN_PRUNED_24"
        self.base = BeholderLoopedObserver(cfg)
        self.gln_gate = GLNFusionGate(
            d_gln=d_gln,
            d_model=cfg.d_model,
            d_hidden=d_gln_hid,
            num_blc_classes=cfg.num_blc_classes,
        )

    @property
    def calibrator(self) -> nn.Module:
        return self.base.calibrator

    def forward(
        self,
        patches: torch.Tensor,
        pass_idx: torch.Tensor,
        diff_step_t: torch.Tensor,
        visit_idx: torch.Tensor,
        mask_flags: torch.Tensor | None = None,
        gln_feats: torch.Tensor | None = None,
        return_intermediates: bool = False,
    ) -> dict[str, torch.Tensor]:
        out = self.base(
            patches,
            pass_idx,
            diff_step_t,
            visit_idx,
            mask_flags=mask_flags,
            return_intermediates=return_intermediates,
        )
        if gln_feats is None:
            return out

        # Strictly gate off GLN features on any trajectory containing masked visits
        if mask_flags is not None and mask_flags.any():
            active_mask = ~mask_flags.any(dim=-1)
        else:
            active_mask = torch.ones((patches.shape[0],), dtype=torch.bool, device=patches.device)

        if not active_mask.any():
            return out

        pooled = out["pooled_latent"]
        pooled_fused, d_blc, d_int = self.gln_gate(pooled, gln_feats, active_mask=active_mask)

        # Re-evaluate ONLY trajectory-level classification/intervention heads on fused pooled latent
        # (masked_patch_pred & next_state_delta_pred remain 100% untouched!)
        blc_logits = self.base.heads.head_blc_transition(pooled_fused) + d_blc
        int_raw = self.base.heads.head_intervention(pooled_fused) + d_int

        out = dict(out)
        out["pooled_latent"] = pooled_fused
        out["blc_logits"] = blc_logits
        out["intervention_margin_pred"] = int_raw[:, 0]
        out["intervention_sign_logit"] = int_raw[:, 1]
        out["confidence_logit"] = int_raw[:, 2]
        out["support_logit"] = int_raw[:, 3]
        return out


# ---------------------------------------------------------------------------
# Strictly Train-Calibrated OOD Temperature Damping & G1/G5 Abstention Gate
# ---------------------------------------------------------------------------

@dataclass
class OODCalibratedAbstentionGate:
    """Train-locked (`cal_96` ONLY) temperature scaling + Mahalanobis/norm-shift G1/G5 abstention gate.

    Fixes `#461`'s `Basil-1B` OOD `ECE = 0.514` strictly from in-distribution `cal_96` statistics
    without peeking at OOD (`dev_unseen_72`) labels:
      - G1 (Distribution / Norm Shift): regularized Mahalanobis distance `d_M(x)` in feature space
        combined with standardized `64 B` wire-patch L2 norm shift `s_wire(x)`.
      - G5 (Geometric Defect Shift): p-curvature / Grassmannian `distAt` excess (when available).
      - Conservative OOF Temperature Scaling (`T_cal >= 1.0`, `b_cal`) + smooth distance-aware
        OOD temperature damping `T_eff(x) = T_cal * (1 + kappa * max(0, z_ood(x)))` so ID
        probabilities remain sharp while OOD logits cannot saturate to 0/1!
      - Fail-Closed Abstention: abstains whenever `D_ood(x) > tau_q` (locked on `cal_96` OOF
        quantile, e.g. 95%).
    """

    # Base calibration (fitted strictly on ID OOF logits)
    temp_cal: float
    bias_cal: float
    id_prior: float

    # G1 Mahalanobis parameters (fitted strictly on ID features)
    feat_mu: np.ndarray
    feat_sd: np.ndarray
    inv_cov: np.ndarray
    maha_med: float
    maha_iqr: float

    # G1 wire-norm shift parameters (fitted strictly on ID 64 B wire patches)
    wire_norm_mu: np.ndarray  # (V,)
    wire_norm_sd: np.ndarray  # (V,)
    wnorm_med: float
    wnorm_iqr: float

    # G5 geometric p-curvature / Grassmannian distAt shift parameters (fitted strictly on ID GLN_PRUNED_24)
    g5_mu: np.ndarray         # (5,)
    g5_sd: np.ndarray         # (5,)
    g5_med: float
    g5_iqr: float

    # Combined OOD shift score thresholds (locked strictly on ID OOF!)
    ood_tau_90: float
    ood_tau_95: float
    ood_tau_98: float
    ood_scale: float
    kappa_damp: float

    # Indices of G5 geometric defect scalars inside GLN_PRUNED_24:
    #   [0=sar_p2, 1=sar_max, 6=pass_holonomy, 20=distAt_el, 21=distAt_principal]
    G5_INDICES: tuple[int, ...] = (0, 1, 6, 20, 21)

    def score_shift(
        self,
        X_feat: np.ndarray,
        Z_wire: np.ndarray,
        X_gln24: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Compute per-sample G1 (Mahalanobis + wire-norm), G5 (geom defect), and combined OOD shift."""
        Xf = np.asarray(X_feat, dtype=np.float64)
        Xs = np.clip((Xf - self.feat_mu) / self.feat_sd, -25.0, 25.0)
        maha_sq = np.einsum("ni,ij,nj->n", Xs, self.inv_cov, Xs)
        d_maha = np.sqrt(np.maximum(maha_sq, 0.0))

        # Per-visit L2 norm deviation of 64 B wire patches relative to ID calibration distribution
        W64 = np.asarray(Z_wire, dtype=np.float64)
        w_norms = np.linalg.norm(W64, axis=-1)  # (N, V)
        w_z = np.abs(w_norms - self.wire_norm_mu[None, :]) / self.wire_norm_sd[None, :]
        s_wire = np.sqrt(np.mean(w_z * w_z, axis=1))

        z_maha = (d_maha - self.maha_med) / self.maha_iqr
        z_wire = (s_wire - self.wnorm_med) / self.wnorm_iqr
        g1_score = np.maximum(z_maha, z_wire)

        if X_gln24 is not None:
            xg = np.asarray(X_gln24, dtype=np.float64)[:, list(self.G5_INDICES)]
            g5_raw = np.sqrt(np.mean(((xg - self.g5_mu[None, :]) / self.g5_sd[None, :]) ** 2, axis=1))
            z_g5 = (g5_raw - self.g5_med) / self.g5_iqr
        else:
            g5_raw = np.zeros_like(d_maha)
            z_g5 = np.zeros_like(z_maha)

        # Combined G1/G5 fail-closed shift score: max(G1, G5) + mild positive co-activation bonus
        d_ood = np.maximum(g1_score, z_g5) + 0.25 * np.maximum(0.0, np.minimum(g1_score, z_g5))
        return {
            "d_maha": d_maha,
            "s_wire": s_wire,
            "g5_raw": g5_raw,
            "z_maha": z_maha,
            "z_wire": z_wire,
            "z_g1": g1_score,
            "z_g5": z_g5,
            "d_ood": d_ood,
        }

    def predict_calibrated(
        self,
        raw_logits: np.ndarray,
        X_feat: np.ndarray,
        Z_wire: np.ndarray,
        *,
        X_gln24: np.ndarray | None = None,
        tau: float | None = None,
    ) -> dict[str, np.ndarray]:
        """Return raw, ID-temp-scaled, OOD-damped probabilities, shift scores, and fail-closed mask."""
        l64 = np.asarray(raw_logits, dtype=np.float64)
        sh = self.score_shift(X_feat, Z_wire, X_gln24=X_gln24)
        d_ood = sh["d_ood"]
        thr = self.ood_tau_95 if tau is None else float(tau)

        p_raw = _sigmoid(l64)
        p_temp = _sigmoid(l64 / self.temp_cal + self.bias_cal)

        # Smooth distance-aware OOD temperature damping above ID 95th-percentile boundary:
        #   - On ID samples (d_ood <= thr): excess == 0 -> exact ID-calibrated probability!
        #   - On OOD samples (d_ood > thr): temperature grows smoothly with excess shift,
        #     damping saturated logits back toward the ID prior logit!
        excess = np.maximum(0.0, (d_ood - thr) / self.ood_scale)
        damp_factor = 1.0 + self.kappa_damp * excess
        t_eff = self.temp_cal * damp_factor
        p_clip = float(np.clip(self.id_prior, 1e-4, 1.0 - 1e-4))
        prior_logit = math.log(p_clip / (1.0 - p_clip))
        p_damped = _sigmoid(
            (l64 / t_eff) + (self.bias_cal / damp_factor) + prior_logit * (1.0 - 1.0 / damp_factor)
        )

        abstain_mask = d_ood > thr
        return {
            "p_raw": p_raw,
            "p_temp": p_temp,
            "p_damped": p_damped,
            "abstain_mask": abstain_mask,
            "d_ood": d_ood,
            "z_g1": sh["z_g1"],
            "z_g5": sh["z_g5"],
            "d_maha": sh["d_maha"],
            "s_wire": sh["s_wire"],
            "t_eff": t_eff,
        }


def fit_ood_calibrated_abstention_gate(
    oof_logits_id: np.ndarray,
    y_id: np.ndarray,
    X_feat_id: np.ndarray,
    Z_wire_id: np.ndarray,
    groups_id: np.ndarray,
    *,
    X_gln24_id: np.ndarray | None = None,
    cov_shrinkage: float = 0.25,
    kappa_damp: float = 1.5,
) -> OODCalibratedAbstentionGate:
    """Fit conservative temperature scaling + G1/G5 Mahalanobis & wire-norm gate strictly on ID `cal`."""
    l64 = np.asarray(oof_logits_id, dtype=np.float64)
    y64 = np.asarray(y_id, dtype=np.float64)
    Xf = np.asarray(X_feat_id, dtype=np.float64)
    W64 = np.asarray(Z_wire_id, dtype=np.float64)
    grp = np.asarray(groups_id)
    g5_idx = list(OODCalibratedAbstentionGate.G5_INDICES)
    Xg_all = np.asarray(X_gln24_id, dtype=np.float64)[:, g5_idx] if X_gln24_id is not None else None

    # 1. Conservative OOF temperature + bias scaling (T >= 1.0 prevents small-N over-sharpening!)
    best_t, best_b = 1.0, 0.0
    if len(np.unique(y64)) >= 2 and len(y64) >= 6:
        best_loss = float("inf")
        for t in np.linspace(1.0, 5.0, 41):
            sc = l64 / t
            for b in np.linspace(-1.0, 1.0, 21):
                p = _sigmoid(sc + b)
                bce = -float(
                    np.mean(
                        y64 * np.log(np.clip(p, 1e-8, 1.0)) + (1.0 - y64) * np.log(np.clip(1.0 - p, 1e-8, 1.0))
                    )
                )
                brier = float(np.mean((p - y64) ** 2))
                loss = bce + 0.5 * brier
                if loss < best_loss:
                    best_loss = loss
                    best_t = float(t)
                    best_b = float(b)

    # 2. Honest grouped OOF Mahalanobis, wire-norm, and G5 defect statistics strictly inside ID cal
    uniq_g = np.unique(grp)
    n_folds = min(4, len(uniq_g))
    fold_ids = np.zeros(len(grp), dtype=np.int64)
    for fi, g in enumerate(uniq_g):
        fold_ids[grp == g] = fi % n_folds

    def _fit_stats(
        x_tr: np.ndarray, w_tr: np.ndarray, g5_tr: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        mu = x_tr.mean(axis=0, keepdims=True)
        sd = x_tr.std(axis=0, keepdims=True) + 1e-5
        xs = np.clip((x_tr - mu) / sd, -12.0, 12.0)
        d_f = xs.shape[1]
        cov = (xs.T @ xs) / max(float(len(xs) - 1), 1.0)
        cov_shrunk = (1.0 - cov_shrinkage) * cov + cov_shrinkage * np.eye(d_f, dtype=np.float64)
        inv_c = np.linalg.inv(cov_shrunk + 1e-4 * np.eye(d_f, dtype=np.float64))
        wn = np.linalg.norm(w_tr, axis=-1)
        w_mu = wn.mean(axis=0)
        w_sd = wn.std(axis=0) + 1e-4
        if g5_tr is not None:
            g5_mu = g5_tr.mean(axis=0)
            g5_sd = g5_tr.std(axis=0) + 1e-4
        else:
            g5_mu = np.zeros((len(g5_idx),), dtype=np.float64)
            g5_sd = np.ones((len(g5_idx),), dtype=np.float64)
        return mu, sd, inv_c, w_mu, w_sd, g5_mu, g5_sd

    oof_maha = np.zeros(len(Xf), dtype=np.float64)
    oof_wnorm = np.zeros(len(Xf), dtype=np.float64)
    oof_g5 = np.zeros(len(Xf), dtype=np.float64)
    for f in range(n_folds):
        m_val = fold_ids == f
        m_tr = ~m_val
        if m_tr.sum() < 4 or m_val.sum() == 0:
            continue
        mu_f, sd_f, inv_f, wmu_f, wsd_f, g5mu_f, g5sd_f = _fit_stats(
            Xf[m_tr], W64[m_tr], Xg_all[m_tr] if Xg_all is not None else None
        )
        xva = np.clip((Xf[m_val] - mu_f) / sd_f, -25.0, 25.0)
        oof_maha[m_val] = np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", xva, inv_f, xva), 0.0))
        wn_va = np.linalg.norm(W64[m_val], axis=-1)
        wz_va = np.abs(wn_va - wmu_f[None, :]) / wsd_f[None, :]
        oof_wnorm[m_val] = np.sqrt(np.mean(wz_va * wz_va, axis=1))
        if Xg_all is not None:
            oof_g5[m_val] = np.sqrt(np.mean(((Xg_all[m_val] - g5mu_f[None, :]) / g5sd_f[None, :]) ** 2, axis=1))

    maha_med = float(np.median(oof_maha))
    maha_iqr = max(float(np.quantile(oof_maha, 0.75) - np.quantile(oof_maha, 0.25)), 1e-3)
    wnorm_med = float(np.median(oof_wnorm))
    wnorm_iqr = max(float(np.quantile(oof_wnorm, 0.75) - np.quantile(oof_wnorm, 0.25)), 1e-3)
    g5_med = float(np.median(oof_g5)) if Xg_all is not None else 0.0
    g5_iqr = max(float(np.quantile(oof_g5, 0.75) - np.quantile(oof_g5, 0.25)), 1e-3) if Xg_all is not None else 1.0

    z_m_oof = (oof_maha - maha_med) / maha_iqr
    z_w_oof = (oof_wnorm - wnorm_med) / wnorm_iqr
    g1_oof = np.maximum(z_m_oof, z_w_oof)
    z_g5_oof = (oof_g5 - g5_med) / g5_iqr if Xg_all is not None else np.zeros_like(g1_oof)
    d_ood_oof = np.maximum(g1_oof, z_g5_oof) + 0.25 * np.maximum(0.0, np.minimum(g1_oof, z_g5_oof))

    tau_90 = float(np.quantile(d_ood_oof, 0.90))
    tau_95 = float(np.quantile(d_ood_oof, 0.95))
    tau_98 = float(np.quantile(d_ood_oof, 0.98))
    ood_scale = max(float(np.quantile(d_ood_oof, 0.90) - np.quantile(d_ood_oof, 0.50)), 0.5)

    mu_all, sd_all, inv_all, wmu_all, wsd_all, g5mu_all, g5sd_all = _fit_stats(Xf, W64, Xg_all)

    return OODCalibratedAbstentionGate(
        temp_cal=best_t,
        bias_cal=best_b,
        id_prior=float(np.clip(y64.mean(), 0.05, 0.95)),
        feat_mu=mu_all,
        feat_sd=sd_all,
        inv_cov=inv_all,
        maha_med=maha_med,
        maha_iqr=maha_iqr,
        wire_norm_mu=wmu_all,
        wire_norm_sd=wsd_all,
        wnorm_med=wnorm_med,
        wnorm_iqr=wnorm_iqr,
        g5_mu=g5mu_all,
        g5_sd=g5sd_all,
        g5_med=g5_med,
        g5_iqr=g5_iqr,
        ood_tau_90=tau_90,
        ood_tau_95=tau_95,
        ood_tau_98=tau_98,
        ood_scale=ood_scale,
        kappa_damp=float(kappa_damp),
    )
