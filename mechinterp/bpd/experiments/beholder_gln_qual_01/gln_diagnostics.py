#!/usr/bin/env python3
"""BEHOLDER-GLN-QUAL-01: Reusable CPU-Only GLN & Baseline Trajectory Diagnostics.

Implements and cleanly partitions 7 hidden-only diagnostic feature families grounded in
three `constantterm/gln` formalization bridges + real `BEHOLDER-HIVE-02` baselines:

  Baselines (Hidden-Only):
    1. `BASE_PCA`:           Shared & per-visit PCA reconstruction MSE/NMSE, Mahalanobis
                             distance, top-PC drift, path straightness, effective rank.
    2. `BASE_JACOBIAN`:      1-step ridge transition residuals, step displacements/cosines,
                             local tangent amplification, Rayleigh quotients, singular-mode
                             alignment with fitted transition operators Phi_v.
    3. `BASE_BAE_EXISTING`:  Real 64 B (`d=32`) `SAE_topk`, `BAE_fwd`, `BiBAE_Positron`
                             reconstruction MSE/NMSE/residual ratios + `BEHOLDER-HIVE-02`
                             `CTRL_cheap_spectral_hidden` features.
    4. `BASE_ALL`:           Union `BASE_PCA + BASE_JACOBIAN + BASE_BAE_EXISTING`.

  GLN Diagnostics (Hidden-Only):
    5. `GLN_PCURV` (BPD #459):
                             Multi-step iterated transport defect Psi_p(z) vs cumulative
                             1-step residual sum (shear accumulation ratio SAR), operator
                             p-curvature (Phi_{v+p-1}...Phi_v - Phi_{v->v+p}) z_v, tied
                             unital/Frobenius p-curvature growth slope, pass commutator
                             non-flatness, 2D dual-clock plaquette wall non-flatness (on
                             dual-clock models like Basil-1B), and exact INT8 Z/pZ modular
                             transport defect & quantization divergence.
    6. `GLN_NONNORMAL` (TGR #10):
                             Real Schur decomposition Phi = Q (D + N) Q^T, trajectory Schur
                             shear-to-normal energy ||N u_v|| / ||D u_v||, Jordan-tail
                             alignment, finite-horizon non-normal transient amplification vs
                             spectral-radius envelope, empirical displacement/norm/velocity
                             transient bulges, apparent-vs-real convergence trap index (ACTI),
                             and empirical spectral-radius bound violation indicator.
    7. `GLN_HNSLOPE` (BPD #460):
                             Per-trajectory Harder-Narasimhan polygon slopes (mu_max, mu_min,
                             slope gap, Arakelov degree, concavity excess), exact BAE/PCA
                             bottleneck projection degree loss (deg(X) - deg(f(X))) vs kernel
                             degree deg(X cap ker f) & height surplus, oblique interference
                             excess, gauge-invariant cross-visit & raw-vs-recon Grassmannian
                             subspace distance `distAt`, and non-disjoint bilinear component
                             interference excess Delta_tens.

  Reference / Ceiling Controls (Logged Separately):
    - `CTRL_cheap_pca_ridge`: Exact `BEHOLDER-HIVE-02` linear 64 B pass-specific SVD coords.
    - `REF_output_confidence`: External logit/margin/entropy reference (NEVER mixed into
                               hidden-only models).

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`, 0.0 MiB GPU VRAM, deterministic seeds,
strictly train-only fitting, explicit sealed-reserve blocklist guard).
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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy import linalg as sp_linalg

THIS_DIR = Path(__file__).resolve().parent
HIVE02_DIR = THIS_DIR.parent / "beholder_hive_02"
if str(HIVE02_DIR) not in sys.path:
    sys.path.insert(0, str(HIVE02_DIR))

from audit_real_codec_causal_fidelity import (  # noqa: E402
    BAEForwardCodec,
    BiBAEPositronCodec,
    GlobalPCACodec,
    SAETopKCodec,
    _fast_top_svd,
    _sigmoid,
)


# ---------------------------------------------------------------------------
# Strict Governance: Protected Sealed Reserves Blocklist & Path Audit
# ---------------------------------------------------------------------------

PROTECTED_SEALED_RESERVES_13: tuple[str, ...] = (
    "nk01_confirm_seen_72",
    "nk01_confirm_unseen_72",
    "blc17_72world_reserve",
    "gauge05_conf_split_sealed",
    "nk03_confirm_24",
    "gimme_confirm_sealed_64001_64128",
    "bae02_eval_holdout_930001_930064",
    "basil_bae01_sealed_confirm_144",
    "positron02_conf_fresh_sealed_64",
    "bae03_fresh_confirm_970001_970060",
    "bae04_inky_eval_980001_980102",
    "bae05_nanbeige_confirm_sealed",
    "bae_corpus_01_confirm_sealed_256",
)

# Explicitly published Centipede holdout files (confirmation_authorized = False)
ALLOWED_PUBLISHED_CENTIPEDE_HOLDOUT_FILES: frozenset[str] = frozenset(
    {
        "nb43_full_confirm_confirm.npz",
        "inky_ndif_full_confirm.npz",
    }
)


class SealedReserveViolationError(RuntimeError):
    """Raised immediately if any code attempts to access a sealed confirmation reserve."""


class PathAccessLedger:
    """Audits every file path opened during a run against the sealed-reserve blocklist."""

    def __init__(self) -> None:
        self.allowed_reads: list[str] = []
        self.sealed_reads: int = 0

    def check_and_record(self, path: str | Path) -> Path:
        p = Path(path)
        norm = str(p).replace("\\", "/").lower()
        name = p.name.lower()

        for token in PROTECTED_SEALED_RESERVES_13:
            if token.lower() in norm:
                self.sealed_reads += 1
                raise SealedReserveViolationError(
                    f"BLOCKED read on protected sealed reserve token {token!r}: {p.name}"
                )

        if name not in ALLOWED_PUBLISHED_CENTIPEDE_HOLDOUT_FILES:
            if (
                "confirm_" in name
                or "/confirm_" in norm
                or "confirm_seen" in norm
                or "confirm_unseen" in norm
                or "_sealed" in norm
                or "sealed_" in norm
            ):
                self.sealed_reads += 1
                raise SealedReserveViolationError(
                    f"BLOCKED read on non-authorized confirm/sealed path: {p.name}"
                )

        self.allowed_reads.append(p.name)
        return p


# ---------------------------------------------------------------------------
# Low-Level Mathematical Primitives (Exact BPD #459, TGR #10, BPD #460)
# ---------------------------------------------------------------------------

def _sanitize(arr: np.ndarray, clip: float = 1e6) -> np.ndarray:
    out = np.nan_to_num(np.asarray(arr, dtype=np.float64), nan=0.0, posinf=clip, neginf=-clip)
    return np.clip(out, -clip, clip)


def _fit_affine_ridge(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    alphas: Sequence[float] = (0.1, 1.0, 5.0, 20.0, 100.0),
    groups: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit Y ~ X @ Phi.T + b strictly on training data, choosing ridge alpha via grouped CV."""
    X64 = np.asarray(X, dtype=np.float64)
    Y64 = np.asarray(Y, dtype=np.float64)
    n, k = X64.shape

    def _solve(x_tr: np.ndarray, y_tr: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
        xm = x_tr.mean(axis=0)
        ym = y_tr.mean(axis=0)
        xc = x_tr - xm
        yc = y_tr - ym
        w = np.linalg.solve(xc.T @ xc + alpha * np.eye(k), xc.T @ yc)  # (k, k)
        b = ym - xm @ w
        return w.T, b  # Phi = w.T so Y_hat = X @ Phi.T + b (col vec: Phi @ x + b)

    best_alpha = float(alphas[0])
    if len(alphas) > 1 and n >= 16:
        if groups is None:
            uniq = np.arange(n)
            grp = uniq
        else:
            grp = np.asarray(groups)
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
    """Real Schur decomposition Phi = Q T Q^T = Q (D + N) Q^T (TGR #10 non-normal analysis)."""
    Phi64 = np.asarray(Phi, dtype=np.float64)
    k = Phi64.shape[0]
    T, Q = sp_linalg.schur(Phi64, output="real")

    # Identify 1x1 and 2x2 real Schur diagonal blocks (subdiagonal nonzero -> 2x2 block)
    D = np.zeros_like(T)
    i = 0
    while i < k:
        if i + 1 < k and abs(T[i + 1, i]) > 1e-10:
            D[i : i + 2, i : i + 2] = T[i : i + 2, i : i + 2]
            i += 2
        else:
            D[i, i] = T[i, i]
            i += 1
    N = T - D  # Strictly upper block-triangular non-normal shear matrix

    eigvals = np.linalg.eigvals(Phi64)
    rho = float(np.max(np.abs(eigvals))) if k > 0 else 0.0
    frob_sq = float(np.sum(Phi64 ** 2))
    eig_sq = float(np.sum(np.abs(eigvals) ** 2))
    henrici = math.sqrt(max(0.0, frob_sq - eig_sq))
    n_frob = float(np.linalg.norm(N, ord="fro"))
    phi_frob = float(np.linalg.norm(Phi64, ord="fro"))
    rel_shear = n_frob / max(phi_frob, 1e-12)

    # Finite-horizon transient norm envelope ||Phi^t||_2 / (rho^t + eps)
    powers: list[np.ndarray] = []
    cur = np.eye(k, dtype=np.float64)
    op_norms: list[float] = []
    overshoot_ratios: list[float] = []
    for t in range(1, 7):
        cur = cur @ Phi64
        powers.append(cur.copy())
        nrm = float(np.linalg.svd(cur, compute_uv=False)[0])
        op_norms.append(nrm)
        overshoot_ratios.append(nrm / max(rho ** t, 1e-3))

    svals = np.linalg.svd(Phi64, compute_uv=False)
    # Column shear weight of each Schur coordinate (Jordan tail excitation weight)
    col_shear_weights = np.linalg.norm(N, axis=0)  # (k,)
    if float(col_shear_weights.sum()) > 1e-12:
        col_shear_weights = col_shear_weights / float(np.linalg.norm(col_shear_weights))

    return {
        "Q": Q,
        "T": T,
        "D": D,
        "N": N,
        "rho": rho,
        "henrici": henrici,
        "n_frob": n_frob,
        "phi_frob": phi_frob,
        "rel_shear": rel_shear,
        "sigma_max": float(svals[0]),
        "sigma_min": float(svals[-1]),
        "powers": powers,
        "op_norms_1_6": op_norms,
        "max_transient_overshoot": float(max(overshoot_ratios)),
        "col_shear_weights": col_shear_weights,
    }


def _quantize_fixed_point_mod_p(
    Phi: np.ndarray,
    *,
    bits: int = 8,
    frac_bits: int = 6,
    primes: Sequence[int] = (3, 5, 7),
) -> dict[str, Any]:
    """BPD #459 INT8 fixed-point chart quantization and exact Z/pZ p-curvature operators."""
    scale = 1 << frac_bits
    qmax = (1 << (bits - 1)) - 1
    q_int = np.clip(np.rint(np.asarray(Phi, dtype=np.float64) * scale), -qmax, qmax).astype(np.int64)
    dequant = q_int.astype(np.float64) / float(scale)
    k = q_int.shape[0]
    eye_i = np.eye(k, dtype=np.int64)

    def _mat_pow_mod(A: np.ndarray, exp: int, p: int) -> np.ndarray:
        res = eye_i % p
        base = A % p
        e = exp
        while e > 0:
            if e & 1:
                res = (res @ base) % p
            base = (base @ base) % p
            e >>= 1
        return res

    mod_ops: dict[int, dict[str, Any]] = {}
    for p in primes:
        inv_s = pow(scale % p, -1, p)
        Ap = (q_int * inv_s) % p
        Ap_p = _mat_pow_mod(Ap, p, p)
        Ap_2 = _mat_pow_mod(Ap, 2, p)
        psi_p = (Ap_p - eye_i) % p
        psi_2 = (Ap_2 - eye_i) % p
        frob_p = (Ap_p - Ap) % p
        mod_ops[p] = {
            "Ap": Ap,
            "psi_p": psi_p,
            "psi_2": psi_2,
            "frob_p": frob_p,
            "psi_p_zero_frac": float(np.mean(psi_p == 0)),
        }
    return {
        "bits": bits,
        "scale": scale,
        "qmax": qmax,
        "dequant": dequant,
        "dequant_err_fro": float(np.linalg.norm(Phi - dequant, ord="fro")),
        "mod_ops": mod_ops,
    }


def _intrinsic_mdl_height(energy: np.ndarray, alpha_ht: float = 0.05, scale_ht: float = 10.0) -> np.ndarray:
    """Exact strictly convex superadditive intrinsic height from BPD #460 (`bpd_hn_slopes.py`)."""
    e = np.maximum(np.asarray(energy, dtype=np.float64), 0.0)
    return alpha_ht * e * np.log1p(e / scale_ht)


def _batch_hn_polygon_stats(
    energies: np.ndarray,
    height_penalties: np.ndarray,
) -> dict[str, np.ndarray]:
    """Vectorized Harder-Narasimhan polygon summary over (N, K) rank-1 component energies.

    For each row n, component j has rank 1, volume v_j = energies[n, j],
    height h_j = intrinsic_mdl_height(v_j) + height_penalties[j], degree d_j = v_j - h_j,
    slope mu_j = d_j. Sorting in descending slope order yields the exact canonical HN
    filtration & upper concave polygon!
    """
    vol = np.maximum(np.asarray(energies, dtype=np.float64), 0.0)
    ht = _intrinsic_mdl_height(vol) + height_penalties[None, :]
    deg = vol - ht  # (N, K)
    k = deg.shape[1]
    sorted_slopes = np.sort(deg, axis=1)[:, ::-1]  # descending: mu_1 >= mu_2 >= ... >= mu_K
    cum_deg = np.cumsum(sorted_slopes, axis=1)  # (N, K)
    total_deg = cum_deg[:, -1]
    mu_max = sorted_slopes[:, 0]
    mu_min = sorted_slopes[:, -1]
    slope_gap = mu_max - mu_min
    top4_mean_slope = sorted_slopes[:, : min(4, k)].mean(axis=1)
    # Semistable linear chord at rank r = 1..K is (r / K) * total_deg
    chord = (np.arange(1, k + 1, dtype=np.float64)[None, :] / float(k)) * total_deg[:, None]
    concavity_excess = np.mean(np.maximum(cum_deg - chord, 0.0), axis=1)
    # Positive-slope rank fraction (effective semistable support)
    pos_frac = np.mean(sorted_slopes > 0.0, axis=1)
    return {
        "mu_max": mu_max,
        "mu_min": mu_min,
        "slope_gap": slope_gap,
        "top4_slope": top4_mean_slope,
        "total_deg": total_deg,
        "concavity_excess": concavity_excess,
        "pos_frac": pos_frac,
    }


def _batch_continuous_dist_at(A: np.ndarray, B: np.ndarray, tol: float = 1e-8) -> np.ndarray:
    """Gauge-invariant Grassmannian subspace distance `distAt(A_n, B_n)` for batch (N, k, r1), (N, k, r2).

    Exact formula from BPD #460 (`bpd_hn_slopes.py` `continuous_dist_at`):
        dist_eff(X, Y) = rk(X) + rk(Y) - 2 * ||Q_X^T Q_Y||_F^2.
    Invariant under all O(k) gauge rotations and column permutations.
    """
    n = A.shape[0]
    out = np.zeros((n,), dtype=np.float64)
    for i in range(n):
        ux, sx, _ = np.linalg.svd(A[i], full_matrices=False)
        uy, sy, _ = np.linalg.svd(B[i], full_matrices=False)
        rx = int(np.sum(sx > tol * max(float(sx[0]) if len(sx) else 1.0, 1e-8)))
        ry = int(np.sum(sy > tol * max(float(sy[0]) if len(sy) else 1.0, 1e-8)))
        qx = ux[:, :rx]
        qy = uy[:, :ry]
        ov = float(np.sum((qx.T @ qy) ** 2)) if (rx > 0 and ry > 0) else 0.0
        out[i] = max(0.0, float(rx + ry) - 2.0 * ov)
    return out


def _spectral_hidden_features_general(H: np.ndarray) -> np.ndarray:
    """General-V version of `BEHOLDER-HIVE-02` `CTRL_cheap_spectral_hidden` (0 logit access)."""
    x = np.asarray(H, dtype=np.float64)
    n, v, _ = x.shape
    rms = np.sqrt(np.mean(x ** 2, axis=-1) + 1e-8)  # (N, V)
    u = x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)
    cos_adj = np.sum(u[:, 1:] * u[:, :-1], axis=-1)  # (N, V-1)
    half = v // 2
    cos_cross = np.sum(u[:, :half] * u[:, half : 2 * half], axis=-1)  # (N, V//2)
    delta = x[:, 1:] - x[:, :-1]
    d_rms = np.sqrt(np.mean(delta ** 2, axis=-1) + 1e-8)  # (N, V-1)
    mu = x.mean(axis=-1, keepdims=True)
    sd = x.std(axis=-1, keepdims=True) + 1e-6
    kurt = np.clip(np.mean(((x - mu) / sd) ** 4, axis=-1) - 3.0, -5.0, 30.0)  # (N, V)
    xn = x / (rms.mean(axis=-1, keepdims=True)[:, :, None] + 1e-8)
    g_mat = np.einsum("ntd,nsd->nts", xn, xn)
    eig = np.maximum(np.linalg.eigvalsh(g_mat)[:, ::-1], 0.0)
    ev = eig / (eig.sum(axis=-1, keepdims=True) + 1e-8)  # (N, V)
    spec_ent = -np.sum(ev * np.log(ev + 1e-12), axis=-1, keepdims=True)  # (N, 1)
    part_ratio = 1.0 / (np.sum(ev ** 2, axis=-1, keepdims=True) + 1e-8)  # (N, 1)
    norm_ratio = np.clip(rms[:, -1:] / (rms[:, :1] + 1e-6), 0.0, 12.0)  # (N, 1)
    return np.concatenate([rms, cos_adj, cos_cross, d_rms, kurt, ev, spec_ent, part_ratio, norm_ratio], axis=-1)


# ---------------------------------------------------------------------------
# Strict Train-Only Trajectory Diagnostic Suite (Fitted on train_fit ONLY)
# ---------------------------------------------------------------------------

@dataclass
class FittedTrajectorySuite:
    """Strictly train-fitted charts, ridge transition operators, real 64 B codecs, and Schur/mod-p caches."""

    n_visits: int
    d_hidden: int
    k_chart: int
    d_patch: int
    wire_bytes: int
    pass_slices: list[slice]

    # Per-visit standardization (train_fit only)
    visit_mu: np.ndarray            # (V, D)
    visit_rms: np.ndarray           # (V,)

    # Shared chart Q_shared (D, k) & shared PCA eigenvalues (k,)
    Q_shared: np.ndarray            # (D, k)
    shared_sd: np.ndarray           # (k,)
    shared_sv: np.ndarray           # (k,)
    shared_top_subspace: np.ndarray # (k, min(4, k))

    # Per-visit PCA charts (V, D, d_patch) & variance eigenvalues
    Q_visit: np.ndarray             # (V, D, d_patch)
    visit_comp_sd: np.ndarray       # (V, d_patch)
    visit_eig_penalties: np.ndarray # (V, k) Arakelov complexity height penalties

    # Regularized ridge transition operators in shared k-dim chart
    Phi_steps: list[np.ndarray]     # V-1 operators (k, k)
    b_steps: list[np.ndarray]       # V-1 intercepts (k,)
    alpha_steps: list[float]
    Phi_tied: np.ndarray            # (k, k)
    b_tied: np.ndarray              # (k,)
    alpha_tied: float
    Phi_direct: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]  # (v, p) -> (Phi_{v->v+p}, b)
    Phi_pass: np.ndarray | None
    b_pass: np.ndarray | None

    # Schur & SVD & INT8 mod-p operator caches
    schur_steps: list[dict[str, Any]]
    schur_tied: dict[str, Any]
    svd_steps: list[tuple[np.ndarray, np.ndarray, np.ndarray]]  # (U, s, Vt)
    mod_p_tied: dict[str, Any]

    # Real 64 B codecs fitted strictly on train_fit
    codec_pca: GlobalPCACodec
    codec_sae: SAETopKCodec
    codec_bae: BAEForwardCodec
    codec_bibae: BiBAEPositronCodec

    # Pass-specific 64 B SVD basis for CTRL_cheap_pca_ridge (matching BEHOLDER-HIVE-02)
    pass_ridge_means: list[np.ndarray]
    pass_ridge_bases: list[np.ndarray]
    pass_ridge_sds: list[np.ndarray]
    pass_ridge_rel_scales: list[float]
    pass_ridge_pca_mean: np.ndarray
    pass_ridge_pca_comp: np.ndarray  # (16, d_patch)

    # Optional dual-clock operators (for Basil-1B diff_block_mean: (N, T_diff, V, D))
    dual_clock: dict[str, Any] | None = None

    # Operator audit summary metadata
    operator_audit: dict[str, Any] = field(default_factory=dict)


def _compute_train_only_vjp_proxy(
    H_tr: np.ndarray,
    *,
    readout_w: np.ndarray | None = None,
    norm_w: np.ndarray | None = None,
    nb43_mode: bool = False,
    train_targets: np.ndarray | None = None,
    groups: np.ndarray | None = None,
) -> np.ndarray:
    """Construct strictly train-only per-visit VJP / sensitivity matrix lam_tr (N, V, D) for BiBAE_Positron."""
    n, v_cnt, d = H_tr.shape
    lam = np.zeros((n, v_cnt, d), dtype=np.float32)

    if nb43_mode and readout_w is not None and norm_w is not None:
        w_diff = readout_w.astype(np.float64)
        nw = norm_w.astype(np.float64)
        for v in range(v_cnt):
            h64 = H_tr[:, v, :].astype(np.float64)
            if v in (2, 5):
                lam[:, v, :] = np.broadcast_to(w_diff[None, :], (n, d)).astype(np.float32)
            else:
                u = nw * w_diff
                ms = np.mean(h64 ** 2, axis=-1, keepdims=True) + 1e-6
                rms = np.sqrt(ms)
                uh = np.sum(h64 * u[None, :], axis=-1, keepdims=True)
                lam[:, v, :] = ((u[None, :] - (uh / (d * ms)) * h64) / rms).astype(np.float32)
        return lam

    if train_targets is not None:
        # Train-only ridge direction to train_targets (either (N, V) per-visit margins or (N,) scalar target)
        t_arr = np.asarray(train_targets, dtype=np.float64)
        for v in range(v_cnt):
            yv = t_arr[:, v] if t_arr.ndim == 2 else t_arr
            hv = H_tr[:, v, :].astype(np.float64)
            mu = hv.mean(axis=0)
            xc = hv - mu
            yc = yv - yv.mean()
            # Dual ridge solve (N x N) strictly on train_fit
            alpha = np.linalg.solve(xc @ xc.T + 100.0 * np.eye(n), yc)
            w = xc.T @ alpha
            wn = float(np.linalg.norm(w))
            if wn > 1e-12:
                w = w / wn
            lam[:, v, :] = np.broadcast_to(w[None, :], (n, d)).astype(np.float32)
        return lam

    # Fallback unsupervised leading singular direction
    for v in range(v_cnt):
        hv = H_tr[:, v, :].astype(np.float64)
        _, vt = _fast_top_svd(hv - hv.mean(axis=0), 1, seed=700 + v)
        lam[:, v, :] = np.broadcast_to(vt[0][None, :], (n, d)).astype(np.float32)
    return lam


def fit_trajectory_suite(
    H_tr: np.ndarray,
    *,
    pass_slices: list[slice],
    k_chart: int = 16,
    d_patch: int = 32,
    wire_bytes: int = 64,
    readout_w: np.ndarray | None = None,
    norm_w: np.ndarray | None = None,
    nb43_mode: bool = False,
    train_targets_for_codecs: np.ndarray | None = None,
    groups: np.ndarray | None = None,
    dual_clock_tr: np.ndarray | None = None,
    seed: int = 20261229,
) -> FittedTrajectorySuite:
    """Fit ALL charts, transition operators, Schur/mod-p caches, and real 64 B codecs strictly on train_fit."""
    H64 = np.asarray(H_tr, dtype=np.float64)
    n_tr, v_cnt, d_hid = H64.shape
    k_eff = min(k_chart, d_hid, max(2, n_tr - 2))
    dp_eff = min(d_patch, d_hid, max(2, n_tr - 2))

    # 1. Per-visit standardization & per-visit PCA charts
    visit_mu = np.zeros((v_cnt, d_hid), dtype=np.float64)
    visit_rms = np.ones((v_cnt,), dtype=np.float64)
    H_std = np.zeros_like(H64)
    Q_visit = np.zeros((v_cnt, d_hid, dp_eff), dtype=np.float64)
    visit_comp_sd = np.ones((v_cnt, dp_eff), dtype=np.float64)
    visit_eig_penalties = np.zeros((v_cnt, k_eff), dtype=np.float64)

    for v in range(v_cnt):
        xv = H64[:, v, :]
        mu = xv.mean(axis=0)
        xc = xv - mu
        rms = float(np.sqrt(np.mean(xc ** 2)) + 1e-8)
        visit_mu[v] = mu
        visit_rms[v] = rms
        xn = xc / rms
        H_std[:, v, :] = xn
        sv_v, vt_v = _fast_top_svd(xn, dp_eff, seed=seed + 10 + v)
        Q_visit[v] = vt_v.T
        proj_v = xn @ Q_visit[v]
        visit_comp_sd[v] = proj_v.std(axis=0) + 1e-5
        # Arakelov complexity penalty: log(1 + lambda_1 / lambda_j) scaled mildly
        lam_v = (sv_v[:k_eff] ** 2) / max(float(n_tr), 1.0)
        lam_top = max(float(lam_v[0]), 1e-8)
        visit_eig_penalties[v] = 0.02 * np.log1p(lam_top / np.maximum(lam_v, 1e-6))

    # 2. Shared k-dim orthonormal chart across all visits (in per-visit standardized space)
    H_std_flat = H_std.reshape(-1, d_hid)
    sv_sh, vt_sh = _fast_top_svd(H_std_flat, k_eff, seed=seed + 100)
    Q_shared = vt_sh.T  # (D, k)
    Z_tr = np.einsum("nvd,dk->nvk", H_std, Q_shared)  # (N, V, k)
    shared_sd = Z_tr.reshape(-1, k_eff).std(axis=0) + 1e-5
    # Dominant train-fit subspace inside shared chart (top-4 directions)
    shared_top_subspace = np.eye(k_eff, min(4, k_eff), dtype=np.float64)

    # 3. Regularized ridge transition operators Phi_v : z_v -> z_{v+1} (strictly train_fit!)
    Phi_steps: list[np.ndarray] = []
    b_steps: list[np.ndarray] = []
    alpha_steps: list[float] = []
    schur_steps: list[dict[str, Any]] = []
    svd_steps: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for v in range(v_cnt - 1):
        phi_v, b_v, al_v = _fit_affine_ridge(Z_tr[:, v, :], Z_tr[:, v + 1, :], groups=groups)
        Phi_steps.append(phi_v)
        b_steps.append(b_v)
        alpha_steps.append(al_v)
        schur_steps.append(_schur_decompose_real(phi_v))
        svd_steps.append(np.linalg.svd(phi_v, full_matrices=False))

    # Tied transition operator across all steps
    X_tied = Z_tr[:, :-1, :].reshape(-1, k_eff)
    Y_tied = Z_tr[:, 1:, :].reshape(-1, k_eff)
    grp_tied = np.repeat(groups, v_cnt - 1) if groups is not None else None
    Phi_tied, b_tied, alpha_tied = _fit_affine_ridge(X_tied, Y_tied, groups=grp_tied)
    schur_tied = _schur_decompose_real(Phi_tied)
    mod_p_tied = _quantize_fixed_point_mod_p(Phi_tied, bits=8, frac_bits=6, primes=(3, 5, 7))

    # Direct multi-step operators Phi_{v -> v+p} for p >= 2 (for exact discrete p-curvature!)
    Phi_direct: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    for p in range(2, v_cnt):
        for v in range(0, v_cnt - p):
            phi_d, b_d, _ = _fit_affine_ridge(Z_tr[:, v, :], Z_tr[:, v + p, :], groups=groups)
            Phi_direct[(v, p)] = (phi_d, b_d)

    # Cross-pass operator (if >= 2 passes with matching widths or pass-exit mapping)
    Phi_pass: np.ndarray | None = None
    b_pass: np.ndarray | None = None
    if len(pass_slices) >= 2:
        exits = [sl.stop - 1 for sl in pass_slices if sl.stop <= v_cnt]
        if len(exits) >= 2:
            xp = np.concatenate([Z_tr[:, exits[i], :] for i in range(len(exits) - 1)], axis=0)
            yp = np.concatenate([Z_tr[:, exits[i + 1], :] for i in range(len(exits) - 1)], axis=0)
            gp = np.tile(groups, len(exits) - 1) if groups is not None else None
            Phi_pass, b_pass, _ = _fit_affine_ridge(xp, yp, groups=gp)

    # 4. Real 64 B Codecs fitted strictly on train_fit
    H32 = H_tr.astype(np.float32)
    flat_raw = H64.reshape(-1, d_hid)
    mu_raw = flat_raw.mean(axis=0)
    _, vt_raw = _fast_top_svd(flat_raw - mu_raw, wire_bytes // 2, seed=seed + 200)
    codec_pca = GlobalPCACodec(wire_bytes, d_hid, mu_raw, vt_raw)

    lam_tr = _compute_train_only_vjp_proxy(
        H_tr,
        readout_w=readout_w,
        norm_w=norm_w,
        nb43_mode=nb43_mode,
        train_targets=train_targets_for_codecs,
        groups=groups,
    )

    # Precompute standardized subspace for fast deterministic SAE_topk training
    sub_dim = min(128 if n_tr >= 256 else 64, d_hid, max(16, n_tr * v_cnt - 2))
    dict_size = min(256 if n_tr >= 256 else 128, max(sub_dim * 2, 64))
    _, vt_sae_sub = _fast_top_svd(H_std_flat, sub_dim, seed=seed + 300)
    Q_sae_sub = vt_sae_sub.T
    Xn_sae_sub = H_std_flat @ Q_sae_sub
    codec_sae = SAETopKCodec(wire_bytes, d_hid, v_cnt, dict_size=dict_size, sub_dim=sub_dim, seed=seed + 301)
    codec_sae.fit(H32, lam_tr, precomp_std=(visit_mu, visit_rms, Xn_sae_sub, Q_sae_sub))

    codec_bae = BAEForwardCodec(wire_bytes, d_hid, v_cnt)
    codec_bae.fit(H32, lam_tr)

    codec_bibae = BiBAEPositronCodec(wire_bytes, d_hid, v_cnt, gram_weight=250.0)
    codec_bibae.fit(H32, lam_tr)

    # 5. Pass-specific 64 B SVD codec for CTRL_cheap_pca_ridge (exact BEHOLDER-HIVE-02 recipe)
    pass_ridge_means: list[np.ndarray] = []
    pass_ridge_bases: list[np.ndarray] = []
    pass_ridge_sds: list[np.ndarray] = []
    pass_ridge_rel_scales: list[float] = []
    pass0_rms = float(np.sqrt(np.mean(H64[:, pass_slices[0], :] ** 2) + 1e-8))
    z_pr = np.zeros((n_tr, v_cnt, dp_eff), dtype=np.float64)
    for si, sl in enumerate(pass_slices):
        xp = H64[:, sl, :].reshape(-1, d_hid)
        p_rms = float(np.sqrt(np.mean(xp ** 2) + 1e-8))
        rel_sc = p_rms / max(pass0_rms, 1e-6)
        mu_p = xp.mean(axis=0)
        xc_p = xp - mu_p
        w0: np.ndarray | None = None
        if readout_w is not None:
            w0 = readout_w.astype(np.float64).copy()
            w0 /= float(np.linalg.norm(w0)) + 1e-12
        elif train_targets_for_codecs is not None:
            t_arr = np.asarray(train_targets_for_codecs, dtype=np.float64)
            ym = t_arr[:, sl].reshape(-1) if t_arr.ndim == 2 else np.repeat(t_arr, xp.shape[0] // n_tr)
            ym_c = ym - ym.mean()
            k_r = min(48, xc_p.shape[0] - 1, xc_p.shape[1] - 1)
            sr, vtr = _fast_top_svd(xc_p, k_r, seed=seed + 400 + si)
            ur = (xc_p @ vtr.T) / np.maximum(sr[None, :], 1e-8)
            coef_z = (sr / (sr ** 2 + 10.0)) * (ur.T @ ym_c)
            w0 = vtr.T @ coef_z
            w0 /= float(np.linalg.norm(w0)) + 1e-12
        if w0 is not None and dp_eff >= 2:
            xc_orth = xc_p - (xc_p @ w0)[:, None] * w0[None, :]
            _, vt_p = _fast_top_svd(xc_orth, dp_eff - 1, seed=seed + 450 + si)
            b_mat = np.vstack([w0[None, :], vt_p])
            q_mat = np.zeros_like(b_mat)
            for i in range(dp_eff):
                vec = b_mat[i].copy()
                for j in range(i):
                    vec -= float(np.dot(vec, q_mat[j])) * q_mat[j]
                q_mat[i] = vec / (float(np.linalg.norm(vec)) + 1e-12)
            w_basis = q_mat.T
        else:
            _, vt_p = _fast_top_svd(xc_p, dp_eff, seed=seed + 450 + si)
            w_basis = vt_p.T
        z_raw = xc_p @ w_basis
        csd = z_raw.std(axis=0) + 1e-5
        pass_ridge_means.append(mu_p)
        pass_ridge_bases.append(w_basis)
        pass_ridge_sds.append(csd)
        pass_ridge_rel_scales.append(rel_sc)
        proj = (((H64[:, sl, :] - mu_p) @ w_basis) / csd[None, None, :]) * rel_sc
        z_pr[:, sl, :] = proj.astype(np.float16).astype(np.float64)

    flat_pr = z_pr.reshape(-1, dp_eff)
    pr_mean = flat_pr.mean(axis=0)
    _, _, vt_pr = np.linalg.svd(flat_pr - pr_mean, full_matrices=False)
    pr_comp = vt_pr[: min(16, dp_eff)]

    # 6. Optional 2D Dual-Clock Lattice operators (Basil-1B `diff_block_mean`: (N, T_diff, V, D))
    dual_clock_info: dict[str, Any] | None = None
    if dual_clock_tr is not None:
        DC64 = np.asarray(dual_clock_tr, dtype=np.float64)
        _, t_diff, v_dc, d_dc = DC64.shape
        dc_mu = np.zeros((t_diff, v_dc, d_dc), dtype=np.float64)
        dc_rms = np.ones((t_diff, v_dc), dtype=np.float64)
        DC_std = np.zeros_like(DC64)
        for td in range(t_diff):
            for vd in range(v_dc):
                xd = DC64[:, td, vd, :]
                md = xd.mean(axis=0)
                xc = xd - md
                rd = float(np.sqrt(np.mean(xc ** 2)) + 1e-8)
                dc_mu[td, vd] = md
                dc_rms[td, vd] = rd
                DC_std[:, td, vd, :] = xc / rd
        k_dc = min(12, d_dc, max(2, n_tr - 2))
        _, vt_dc = _fast_top_svd(DC_std.reshape(-1, d_dc), k_dc, seed=seed + 600)
        Q_dc = vt_dc.T  # (D, k_dc)
        Z_dc = np.einsum("ntvd,dk->ntvk", DC_std, Q_dc)  # (N, T_diff, V, k_dc)

        # Tied diffusion-step operator Phi_diff (t -> t+1) and recurrent-visit operator Phi_vis (v -> v+1)
        X_d = Z_dc[:, :-1, :, :].reshape(-1, k_dc)
        Y_d = Z_dc[:, 1:, :, :].reshape(-1, k_dc)
        Phi_diff, b_diff, _ = _fit_affine_ridge(X_d, Y_d, alphas=(1.0, 10.0, 50.0, 200.0))

        X_v = Z_dc[:, :, :-1, :].reshape(-1, k_dc)
        Y_v = Z_dc[:, :, 1:, :].reshape(-1, k_dc)
        Phi_vis, b_vis, _ = _fit_affine_ridge(X_v, Y_v, alphas=(1.0, 10.0, 50.0, 200.0))

        # 2-cell commutator wall non-flatness operator: W = Phi_diff @ Phi_vis - Phi_vis @ Phi_diff
        W_comm = Phi_diff @ Phi_vis - Phi_vis @ Phi_diff
        denom_comm = max(
            float(np.linalg.norm(Phi_diff @ Phi_vis, "fro")),
            float(np.linalg.norm(Phi_vis @ Phi_diff, "fro")),
            1e-12,
        )
        dual_clock_info = {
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
            "wall_nonflatness_op": float(np.linalg.norm(W_comm, "fro") / denom_comm),
            "schur_diff": _schur_decompose_real(Phi_diff),
            "schur_vis": _schur_decompose_real(Phi_vis),
        }

    # Operator audit summary (logged into receipt for mechanistic transparency!)
    op_audit: dict[str, Any] = {
        "k_chart": k_eff,
        "d_patch": dp_eff,
        "tied_operator": {
            "ridge_alpha": alpha_tied,
            "spectral_radius": round(schur_tied["rho"], 6),
            "sigma_max": round(schur_tied["sigma_max"], 6),
            "sigma_min": round(schur_tied["sigma_min"], 6),
            "henrici_non_normality": round(schur_tied["henrici"], 6),
            "rel_schur_shear_energy": round(schur_tied["rel_shear"], 6),
            "max_transient_overshoot_h6": round(schur_tied["max_transient_overshoot"], 6),
            "int8_dequant_err_fro": round(mod_p_tied["dequant_err_fro"], 6),
            "mod_p_psi_zero_frac": {str(p): round(d["psi_p_zero_frac"], 4) for p, d in mod_p_tied["mod_ops"].items()},
        },
        "per_step_operators": [
            {
                "step": f"v{v}->v{v+1}",
                "ridge_alpha": alpha_steps[v],
                "spectral_radius": round(schur_steps[v]["rho"], 6),
                "sigma_max": round(schur_steps[v]["sigma_max"], 6),
                "sigma_min": round(schur_steps[v]["sigma_min"], 6),
                "henrici_non_normality": round(schur_steps[v]["henrici"], 6),
                "rel_schur_shear_energy": round(schur_steps[v]["rel_shear"], 6),
                "max_transient_overshoot_h6": round(schur_steps[v]["max_transient_overshoot"], 6),
            }
            for v in range(v_cnt - 1)
        ],
    }
    if dual_clock_info is not None:
        op_audit["dual_clock_lattice"] = {
            "wall_nonflatness_op": round(dual_clock_info["wall_nonflatness_op"], 6),
            "diff_op_henrici": round(dual_clock_info["schur_diff"]["henrici"], 6),
            "diff_op_rel_shear": round(dual_clock_info["schur_diff"]["rel_shear"], 6),
            "vis_op_henrici": round(dual_clock_info["schur_vis"]["henrici"], 6),
            "vis_op_rel_shear": round(dual_clock_info["schur_vis"]["rel_shear"], 6),
        }

    return FittedTrajectorySuite(
        n_visits=v_cnt,
        d_hidden=d_hid,
        k_chart=k_eff,
        d_patch=dp_eff,
        wire_bytes=wire_bytes,
        pass_slices=pass_slices,
        visit_mu=visit_mu,
        visit_rms=visit_rms,
        Q_shared=Q_shared,
        shared_sd=shared_sd,
        shared_sv=sv_sh,
        shared_top_subspace=shared_top_subspace,
        Q_visit=Q_visit,
        visit_comp_sd=visit_comp_sd,
        visit_eig_penalties=visit_eig_penalties,
        Phi_steps=Phi_steps,
        b_steps=b_steps,
        alpha_steps=alpha_steps,
        Phi_tied=Phi_tied,
        b_tied=b_tied,
        alpha_tied=alpha_tied,
        Phi_direct=Phi_direct,
        Phi_pass=Phi_pass,
        b_pass=b_pass,
        schur_steps=schur_steps,
        schur_tied=schur_tied,
        svd_steps=svd_steps,
        mod_p_tied=mod_p_tied,
        codec_pca=codec_pca,
        codec_sae=codec_sae,
        codec_bae=codec_bae,
        codec_bibae=codec_bibae,
        pass_ridge_means=pass_ridge_means,
        pass_ridge_bases=pass_ridge_bases,
        pass_ridge_sds=pass_ridge_sds,
        pass_ridge_rel_scales=pass_ridge_rel_scales,
        pass_ridge_pca_mean=pr_mean,
        pass_ridge_pca_comp=pr_comp,
        dual_clock=dual_clock_info,
        operator_audit=op_audit,
    )


# ---------------------------------------------------------------------------
# Feature Group Extraction (Strictly Hidden-Only, Partitioned into 7 Groups)
# ---------------------------------------------------------------------------

def _codec_roundtrip(codec: Any, H32: np.ndarray) -> np.ndarray:
    """Exact encode_pack -> unpack_decode roundtrip through a real 64 B codec."""
    n, v_cnt, d = H32.shape
    H_hat = np.zeros((n, v_cnt, d), dtype=np.float64)
    for v in range(v_cnt):
        buf = codec.encode_pack(H32[:, v, :], v)
        H_hat[:, v, :] = codec.unpack_decode(buf, n, v).astype(np.float64)
    return H_hat


def extract_all_feature_groups(
    suite: FittedTrajectorySuite,
    H: np.ndarray,
    *,
    dual_clock_H: np.ndarray | None = None,
    include_bibae_in_features: bool = True,
) -> dict[str, np.ndarray]:
    """Extract matched per-trajectory feature matrices cleanly partitioned by diagnostic group.

    Returns dict mapping group name -> (N, F_g) float64 feature matrix:
      - `BASE_PCA`
      - `BASE_JACOBIAN`
      - `BASE_BAE_EXISTING`
      - `BASE_ALL`
      - `GLN_PCURV`
      - `GLN_NONNORMAL`
      - `GLN_HNSLOPE`
      - `GLN_TRIO`
      - `BASE_ALL_PLUS_GLN_TRIO`
      - `CTRL_cheap_pca_ridge`
      - `PCA_RIDGE_PLUS_GLN_TRIO`
    Also returns `_recons` dict of real 64 B decoded trajectories for Target Suite 2!
    """
    H64 = np.asarray(H, dtype=np.float64)
    H32 = H64.astype(np.float32)
    n, v_cnt, d = H64.shape
    assert v_cnt == suite.n_visits and d == suite.d_hidden
    k = suite.k_chart
    eps = 1e-8

    # Per-visit standardized ambient tensor & shared chart coordinates Z: (N, V, k)
    H_std = (H64 - suite.visit_mu[None, :, :]) / suite.visit_rms[None, :, None]
    Z = np.einsum("nvd,dk->nvk", H_std, suite.Q_shared)  # (N, V, k)

    # Real 64 B codec roundtrips
    H_pca = _codec_roundtrip(suite.codec_pca, H32)
    H_sae = _codec_roundtrip(suite.codec_sae, H32)
    H_bae = _codec_roundtrip(suite.codec_bae, H32)
    H_bibae = _codec_roundtrip(suite.codec_bibae, H32)

    # =======================================================================
    # GROUP 1: BASE_PCA
    # =======================================================================
    pca_feats: list[np.ndarray] = []
    # Shared k-dim PCA reconstruction MSE & NMSE per visit
    H_sh_recon = np.einsum("nvk,dk->nvd", Z, suite.Q_shared)
    sh_sq_err = np.sum((H_std - H_sh_recon) ** 2, axis=-1)  # (N, V)
    sh_sq_tot = np.sum(H_std ** 2, axis=-1) + eps           # (N, V)
    sh_nmse = sh_sq_err / sh_sq_tot
    pca_feats.extend([sh_sq_err / d, sh_nmse, sh_nmse.mean(axis=1, keepdims=True), sh_nmse.max(axis=1, keepdims=True)])

    # Per-visit d_patch=32 PCA reconstruction MSE, NMSE, Mahalanobis distance
    pv_nmse = np.zeros((n, v_cnt), dtype=np.float64)
    pv_maha = np.zeros((n, v_cnt), dtype=np.float64)
    pv_top1_conc = np.zeros((n, v_cnt), dtype=np.float64)
    pv_eff_rank = np.zeros((n, v_cnt), dtype=np.float64)
    for v in range(v_cnt):
        zv = H_std[:, v, :] @ suite.Q_visit[v]  # (N, dp)
        err_v = np.sum((H_std[:, v, :] - zv @ suite.Q_visit[v].T) ** 2, axis=-1)
        tot_v = np.sum(H_std[:, v, :] ** 2, axis=-1) + eps
        pv_nmse[:, v] = err_v / tot_v
        pv_maha[:, v] = np.sqrt(np.mean((zv / suite.visit_comp_sd[v][None, :]) ** 2, axis=-1))
        e_comp = zv ** 2
        p_comp = e_comp / (e_comp.sum(axis=-1, keepdims=True) + eps)
        pv_top1_conc[:, v] = p_comp[:, 0]
        pv_eff_rank[:, v] = 1.0 / (np.sum(p_comp ** 2, axis=-1) + eps)
    pca_feats.extend(
        [
            pv_nmse,
            pv_maha,
            pv_maha.mean(axis=1, keepdims=True),
            pv_top1_conc,
            pv_eff_rank,
        ]
    )

    # Top-PC projection drift, path length, straightness, chart energy, trajectory Gram eff-rank
    z_norms = np.linalg.norm(Z, axis=-1)  # (N, V)
    step_dz = Z[:, 1:, :] - Z[:, :-1, :]  # (N, V-1, k)
    step_len = np.linalg.norm(step_dz, axis=-1)  # (N, V-1)
    path_len = step_len.sum(axis=1, keepdims=True) + eps
    net_drift = np.linalg.norm(Z[:, -1, :] - Z[:, 0, :], axis=-1, keepdims=True)
    straightness = net_drift / path_len
    # Global 64B PCA codec reconstruction MSE/NMSE
    pca64_err = np.sum((H64 - H_pca) ** 2, axis=-1)  # (N, V)
    pca64_nmse = pca64_err / (np.sum((H64 - suite.visit_mu[None, :, :]) ** 2, axis=-1) + eps)
    # Trajectory Gram effective rank in shared chart
    G_z = np.einsum("nvk,nuk->nvu", Z, Z)
    eig_z = np.maximum(np.linalg.eigvalsh(G_z)[:, ::-1], 0.0)
    ev_z = eig_z / (eig_z.sum(axis=-1, keepdims=True) + eps)
    z_eff_rank = 1.0 / (np.sum(ev_z ** 2, axis=-1, keepdims=True) + eps)
    z_spec_ent = -np.sum(ev_z * np.log(ev_z + 1e-12), axis=-1, keepdims=True)

    pca_feats.extend(
        [
            z_norms,
            net_drift,
            path_len,
            straightness,
            pca64_nmse,
            pca64_nmse.mean(axis=1, keepdims=True),
            z_eff_rank,
            z_spec_ent,
        ]
    )
    X_BASE_PCA = _sanitize(np.concatenate(pca_feats, axis=1))

    # =======================================================================
    # GROUP 2: BASE_JACOBIAN
    # =======================================================================
    jac_feats: list[np.ndarray] = []
    res_1step = np.zeros((n, v_cnt - 1), dtype=np.float64)
    res_1step_rel = np.zeros((n, v_cnt - 1), dtype=np.float64)
    tan_amp = np.zeros((n, v_cnt - 1), dtype=np.float64)
    rayleigh = np.zeros((n, v_cnt - 1), dtype=np.float64)
    top_sv_align = np.zeros((n, v_cnt - 1), dtype=np.float64)
    bot_sv_align = np.zeros((n, v_cnt - 1), dtype=np.float64)
    cos_z_step = np.zeros((n, v_cnt - 1), dtype=np.float64)
    disp_h_rel = np.zeros((n, v_cnt - 1), dtype=np.float64)

    for v in range(v_cnt - 1):
        zv = Z[:, v, :]
        zv1 = Z[:, v + 1, :]
        phi_v = suite.Phi_steps[v]
        b_v = suite.b_steps[v]
        pred_v1 = zv @ phi_v.T + b_v[None, :]
        r_v = np.linalg.norm(zv1 - pred_v1, axis=-1)
        res_1step[:, v] = r_v
        res_1step_rel[:, v] = r_v / (np.linalg.norm(zv1, axis=-1) + 1e-4)

        lin_img = zv @ phi_v.T
        zv_nrm = np.linalg.norm(zv, axis=-1) + 1e-4
        tan_amp[:, v] = np.linalg.norm(lin_img, axis=-1) / zv_nrm
        rayleigh[:, v] = np.sum(zv * lin_img, axis=-1) / (zv_nrm ** 2)

        _, sv_step, vt_step = suite.svd_steps[v]
        # Weighted alignment with leading & trailing right singular directions of Phi_v
        top_proj = np.sum((zv @ vt_step[:2].T) ** 2, axis=-1) / (zv_nrm ** 2)
        bot_proj = np.sum((zv @ vt_step[-2:].T) ** 2, axis=-1) / (zv_nrm ** 2)
        top_sv_align[:, v] = top_proj * float(sv_step[0])
        bot_sv_align[:, v] = bot_proj * float(sv_step[-1])

        cos_z_step[:, v] = np.sum(zv * zv1, axis=-1) / (zv_nrm * (np.linalg.norm(zv1, axis=-1) + 1e-4))
        disp_h_rel[:, v] = np.linalg.norm(H_std[:, v + 1, :] - H_std[:, v, :], axis=-1) / (
            np.linalg.norm(H_std[:, v, :], axis=-1) + 1e-4
        )

    # Local tangent amplification of velocity vector dz_v
    vel_amp = np.zeros((n, max(1, v_cnt - 2)), dtype=np.float64)
    for v in range(1, v_cnt - 1):
        dz_prev = Z[:, v, :] - Z[:, v - 1, :]
        dz_nrm = np.linalg.norm(dz_prev, axis=-1) + 1e-4
        vel_amp[:, v - 1] = np.linalg.norm(dz_prev @ suite.Phi_steps[v].T, axis=-1) / dz_nrm

    # Tied 1-step residual summary
    res_tied_all = np.linalg.norm(Z[:, 1:, :] - (Z[:, :-1, :] @ suite.Phi_tied.T + suite.b_tied[None, None, :]), axis=-1)
    jac_feats.extend(
        [
            res_1step,
            res_1step_rel,
            res_1step.mean(axis=1, keepdims=True),
            res_1step.max(axis=1, keepdims=True),
            (res_1step[:, -1:] / (res_1step[:, :1] + 1e-4)),
            step_len,
            disp_h_rel,
            cos_z_step,
            tan_amp,
            rayleigh,
            top_sv_align,
            bot_sv_align,
            vel_amp,
            res_tied_all.mean(axis=1, keepdims=True),
            res_tied_all.max(axis=1, keepdims=True),
        ]
    )
    X_BASE_JACOBIAN = _sanitize(np.concatenate(jac_feats, axis=1))

    # =======================================================================
    # GROUP 3: BASE_BAE_EXISTING (Real 64 B codecs + CTRL_cheap_spectral_hidden)
    # =======================================================================
    bae_feats_nobibae: list[np.ndarray] = []
    bae_feats_bibae_extra: list[np.ndarray] = []
    tot_centered_sq = np.sum((H64 - suite.visit_mu[None, :, :]) ** 2, axis=-1) + eps  # (N, V)
    for h_rec, is_bibae in (
        (H_sae, False),
        (H_bae, False),
        (H_bibae, True),
    ):
        err_sq = np.sum((H64 - h_rec) ** 2, axis=-1)  # (N, V)
        nmse_c = err_sq / tot_centered_sq
        res_ratio = np.sqrt(err_sq) / (np.linalg.norm(H64, axis=-1) + eps)
        rec_norm_ratio = np.linalg.norm(h_rec, axis=-1) / (np.linalg.norm(H64, axis=-1) + eps)
        blk = [
            nmse_c,
            nmse_c.mean(axis=1, keepdims=True),
            nmse_c.max(axis=1, keepdims=True),
            res_ratio.mean(axis=1, keepdims=True),
            rec_norm_ratio.mean(axis=1, keepdims=True),
        ]
        if is_bibae:
            bae_feats_bibae_extra.extend(blk)
        else:
            bae_feats_nobibae.extend(blk)

    # Disagreement between BAE_fwd and SAE_topk (and BiBAE if enabled)
    sae_vs_bae = np.linalg.norm(H_sae - H_bae, axis=-1) / (np.linalg.norm(H64, axis=-1) + eps)
    bae_feats_nobibae.extend([sae_vs_bae, sae_vs_bae.mean(axis=1, keepdims=True)])
    bibae_vs_bae = np.linalg.norm(H_bibae - H_bae, axis=-1) / (np.linalg.norm(H64, axis=-1) + eps)
    bae_feats_bibae_extra.extend([bibae_vs_bae, bibae_vs_bae.mean(axis=1, keepdims=True)])

    # Exact CTRL_cheap_spectral_hidden features from BEHOLDER-HIVE-02
    spec_hid = _spectral_hidden_features_general(H64)
    bae_feats_nobibae.append(spec_hid)
    X_BASE_BAE_NOBIBAE = _sanitize(np.concatenate(bae_feats_nobibae, axis=1))
    if include_bibae_in_features:
        X_BASE_BAE_EXISTING = _sanitize(np.concatenate(bae_feats_nobibae + bae_feats_bibae_extra, axis=1))
    else:
        X_BASE_BAE_EXISTING = X_BASE_BAE_NOBIBAE

    # =======================================================================
    # GROUP 4: BASE_ALL (and strictly readout-blind BASE_ALL_NOBIBAE)
    # =======================================================================
    X_BASE_ALL = np.concatenate([X_BASE_PCA, X_BASE_JACOBIAN, X_BASE_BAE_EXISTING], axis=1)
    X_BASE_ALL_NOBIBAE = np.concatenate([X_BASE_PCA, X_BASE_JACOBIAN, X_BASE_BAE_NOBIBAE], axis=1)

    # =======================================================================
    # GROUP 5: GLN_PCURV (BPD #459 — Discrete p-Curvature, Accumulated Shear & Mod-p)
    # =======================================================================
    pcurv_feats: list[np.ndarray] = []

    # 5a. Multi-step iterated operator defect Psi_p(z) vs cumulative 1-step residual sum (SAR)
    sar_by_p: list[np.ndarray] = []
    iter_rel_by_p: list[np.ndarray] = []
    op_pcurv_by_p: list[np.ndarray] = []
    for p in range(2, v_cnt):
        d_iter_list: list[np.ndarray] = []
        sar_list: list[np.ndarray] = []
        op_pc_list: list[np.ndarray] = []
        for v in range(0, v_cnt - p):
            # Rollout affine 1-step operators v -> v+1 -> ... -> v+p
            z_roll = Z[:, v, :].copy()
            phi_comp = np.eye(k, dtype=np.float64)
            for j in range(p):
                phi_j = suite.Phi_steps[v + j]
                b_j = suite.b_steps[v + j]
                z_roll = z_roll @ phi_j.T + b_j[None, :]
                phi_comp = phi_j @ phi_comp
            d_iter = np.linalg.norm(Z[:, v + p, :] - z_roll, axis=-1)
            s_1step = np.sum(res_1step[:, v : v + p], axis=1)
            d_rel = d_iter / (np.linalg.norm(Z[:, v + p, :], axis=-1) + 1e-4)
            sar = d_iter / (s_1step + 1e-4)
            d_iter_list.append(d_rel[:, None])
            sar_list.append(sar[:, None])

            # Direct vs iterated discrete p-curvature: (Phi_{v+p-1}...Phi_v - Phi_{v->v+p}) z_v
            phi_dir, _ = suite.Phi_direct[(v, p)]
            psi_op_mat = phi_comp - phi_dir
            psi_op_vec = np.linalg.norm(Z[:, v, :] @ psi_op_mat.T, axis=-1) / (np.linalg.norm(Z[:, v, :], axis=-1) + 1e-4)
            op_pc_list.append(psi_op_vec[:, None])

        d_iter_p = np.concatenate(d_iter_list, axis=1)
        sar_p = np.concatenate(sar_list, axis=1)
        op_pc_p = np.concatenate(op_pc_list, axis=1)
        iter_rel_by_p.append(d_iter_p.mean(axis=1, keepdims=True))
        sar_by_p.append(sar_p.mean(axis=1, keepdims=True))
        op_pcurv_by_p.append(op_pc_p.mean(axis=1, keepdims=True))
        pcurv_feats.extend([d_iter_p, sar_p, op_pc_p])

    # Growth slope of iterated defect & SAR across horizons p=2..V-1
    if len(sar_by_p) >= 2:
        sar_growth = sar_by_p[-1] / (sar_by_p[0] + 1e-4)
        iter_growth = iter_rel_by_p[-1] / (iter_rel_by_p[0] + 1e-4)
        pcurv_feats.extend([sar_growth, iter_growth])

    # 5b. Tied-operator discrete unital p-curvature (Phi_tied^p - I) z_0 & Frobenius defect (Phi_tied^p - Phi_tied) z_0
    z0 = Z[:, 0, :]
    z0_nrm = np.linalg.norm(z0, axis=-1, keepdims=True) + 1e-4
    eye_k = np.eye(k, dtype=np.float64)
    psi1_z0 = np.linalg.norm(z0 @ (suite.Phi_tied - eye_k).T, axis=-1, keepdims=True) / z0_nrm
    unital_ratios: list[np.ndarray] = [psi1_z0]
    for p in (2, 3, 5):
        phi_p = suite.schur_tied["powers"][p - 1]
        psi_p_z0 = np.linalg.norm(z0 @ (phi_p - eye_k).T, axis=-1, keepdims=True) / z0_nrm
        frob_p_z0 = np.linalg.norm(z0 @ (phi_p - suite.Phi_tied).T, axis=-1, keepdims=True) / z0_nrm
        shear_ratio_p = psi_p_z0 / (psi1_z0 + 1e-4)
        unital_ratios.extend([psi_p_z0, frob_p_z0, shear_ratio_p])
    pcurv_feats.extend(unital_ratios)

    # 5c. Cross-pass transport defect & early/late commutator non-flatness (fixed 3 cols for cross-arch parity!)
    if suite.Phi_pass is not None and suite.b_pass is not None:
        exits = [sl.stop - 1 for sl in suite.pass_slices if sl.stop <= v_cnt]
        pdef_list: list[np.ndarray] = []
        for idx_e in range(len(exits) - 1):
            ze0 = Z[:, exits[idx_e], :]
            ze1 = Z[:, exits[idx_e + 1], :]
            pred_e1 = ze0 @ suite.Phi_pass.T + suite.b_pass[None, :]
            pdef = np.linalg.norm(ze1 - pred_e1, axis=-1, keepdims=True) / (np.linalg.norm(ze1, axis=-1, keepdims=True) + 1e-4)
            pdef_list.append(pdef)
        pdef_mat = np.concatenate(pdef_list, axis=1)
        phi_p2 = suite.Phi_pass @ suite.Phi_pass
        pass2_def = np.linalg.norm(Z[:, exits[0], :] @ (phi_p2 - eye_k).T, axis=-1, keepdims=True) / (
            np.linalg.norm(Z[:, exits[0], :], axis=-1, keepdims=True) + 1e-4
        )
        pcurv_feats.extend([pdef_mat.mean(axis=1, keepdims=True), pdef_mat.max(axis=1, keepdims=True), pass2_def])
    else:
        # Single-pass fallback (e.g., 4-visit models): use half-to-end tied power defect
        half_v = v_cnt // 2
        phi_h = suite.schur_tied["powers"][min(half_v - 1, 5)]
        pred_end = Z[:, 0, :] @ phi_h.T + suite.b_tied[None, :]
        pdef_fb = np.linalg.norm(Z[:, half_v, :] - pred_end, axis=-1, keepdims=True) / (
            np.linalg.norm(Z[:, half_v, :], axis=-1, keepdims=True) + 1e-4
        )
        phi_p2 = phi_h @ phi_h
        p2_fb = np.linalg.norm(Z[:, 0, :] @ (phi_p2 - eye_k).T, axis=-1, keepdims=True) / z0_nrm
        pcurv_feats.extend([pdef_fb, pdef_fb, p2_fb])

    # Early vs late operator commutator [Phi_early, Phi_late] z_0
    if len(suite.Phi_steps) >= 2:
        phi_early = suite.Phi_steps[0]
        phi_late = suite.Phi_steps[-1]
        comm = phi_late @ phi_early - phi_early @ phi_late
        comm_z0 = np.linalg.norm(z0 @ comm.T, axis=-1, keepdims=True) / z0_nrm
        comm_zend = np.linalg.norm(Z[:, -1, :] @ comm.T, axis=-1, keepdims=True) / (
            np.linalg.norm(Z[:, -1, :], axis=-1, keepdims=True) + 1e-4
        )
        pcurv_feats.extend([comm_z0, comm_zend])

    # 5d. Quantized INT8 mod-p residual transport defect & quantization divergence (BPD #459 Regime 5)
    deq_phi = suite.mod_p_tied["dequant"]
    deq_p2 = deq_phi @ deq_phi
    deq_p3 = deq_p2 @ deq_phi
    flt_p2 = suite.schur_tied["powers"][1]
    flt_p3 = suite.schur_tied["powers"][2]
    q_div2 = np.linalg.norm(z0 @ (deq_p2 - flt_p2).T, axis=-1, keepdims=True) / z0_nrm
    q_div3 = np.linalg.norm(z0 @ (deq_p3 - flt_p3).T, axis=-1, keepdims=True) / z0_nrm
    pcurv_feats.extend([q_div2, q_div3])

    # Exact Z/pZ modular residual defect on INT8-quantized trajectory state q(z_0) & q(z_end)
    q_scale = suite.mod_p_tied["scale"]
    q_max = suite.mod_p_tied["qmax"]
    qz0 = np.clip(np.rint(z0 * q_scale), -q_max, q_max).astype(np.int64)
    qz_end = np.clip(np.rint(Z[:, -1, :] * q_scale), -q_max, q_max).astype(np.int64)
    for p, mdict in suite.mod_p_tied["mod_ops"].items():
        # Exact centered modular norm in [0, 0.5]
        r_p = (qz0 @ mdict["psi_p"].T) % p
        r_p_dist = np.minimum(r_p, p - r_p).astype(np.float64) / float(p)
        r_2 = (qz0 @ mdict["psi_2"].T) % p
        r_2_dist = np.minimum(r_2, p - r_2).astype(np.float64) / float(p)
        r_end = (qz_end @ mdict["frob_p"].T) % p
        r_end_dist = np.minimum(r_end, p - r_end).astype(np.float64) / float(p)
        mod_collapse_ratio = (r_p_dist.mean(axis=1, keepdims=True) + 1e-4) / (r_2_dist.mean(axis=1, keepdims=True) + 1e-4)
        pcurv_feats.extend(
            [
                r_p_dist.mean(axis=1, keepdims=True),
                r_end_dist.mean(axis=1, keepdims=True),
                mod_collapse_ratio,
            ]
        )

    # 5e. Optional 2D Dual-Clock 2-Cell Wall Non-Flatness (Basil-1B `diff_block_mean`)
    dc_Z: np.ndarray | None = None
    if suite.dual_clock is not None and dual_clock_H is not None:
        dc = suite.dual_clock
        DC64 = np.asarray(dual_clock_H, dtype=np.float64)
        DC_std = (DC64 - dc["mu"][None, :, :, :]) / dc["rms"][None, :, :, None]
        dc_Z = np.einsum("ntvd,dk->ntvk", DC_std, dc["Q"])  # (N, T_diff, V, k_dc)
        # Operator 2-cell commutator projected onto every (t, v) plaquette
        W_c = dc["W_comm"]
        dc_flat = dc_Z[:, :-1, :-1, :].reshape(n, -1, dc["k_dc"])
        w_res = np.linalg.norm(dc_flat @ W_c.T, axis=-1) / (np.linalg.norm(dc_flat, axis=-1) + 1e-4)
        # Empirical 2-cell plaquette closure defect: path (vis->diff) vs (diff->vis)
        p_d, b_d = dc["Phi_diff"], dc["b_diff"]
        p_v, b_v = dc["Phi_vis"], dc["b_vis"]
        z00 = dc_Z[:, :-1, :-1, :]
        z11 = dc_Z[:, 1:, 1:, :]
        path_vd = (z00 @ p_v.T + b_v) @ p_d.T + b_d
        path_dv = (z00 @ p_d.T + b_d) @ p_v.T + b_v
        plaq_gap = np.linalg.norm(path_vd - path_dv, axis=-1) / (np.linalg.norm(z11, axis=-1) + 1e-4)
        plaq_err = np.linalg.norm(z11 - 0.5 * (path_vd + path_dv), axis=-1) / (np.linalg.norm(z11, axis=-1) + 1e-4)
        pcurv_feats.extend(
            [
                w_res.mean(axis=1, keepdims=True),
                w_res.max(axis=1, keepdims=True),
                plaq_gap.mean(axis=(1, 2))[:, None],
                plaq_gap.max(axis=(1, 2))[:, None],
                plaq_err.mean(axis=(1, 2))[:, None],
                plaq_err.max(axis=(1, 2))[:, None],
            ]
        )

    X_GLN_PCURV = _sanitize(np.concatenate(pcurv_feats, axis=1))

    # =======================================================================
    # GROUP 6: GLN_NONNORMAL (TGR #10 — Non-Normal Transients & Apparent-vs-Real Convergence)
    # =======================================================================
    nn_feats: list[np.ndarray] = []

    # 6a. Trajectory Schur shear-to-normal energy under tied operator Phi_tied = Q (D + N) Q^T
    st = suite.schur_tied
    U_tied = Z @ st["Q"]  # (N, V, k)
    N_energy_tied = np.linalg.norm(U_tied @ st["N"].T, axis=-1)  # (N, V)
    D_energy_tied = np.linalg.norm(U_tied @ st["D"].T, axis=-1)  # (N, V)
    shear_ratio_tied = N_energy_tied / (D_energy_tied + 1e-4)    # (N, V)
    # Alignment with Jordan-tail coordinates (high column norm in N)
    u_unit = U_tied / (np.linalg.norm(U_tied, axis=-1, keepdims=True) + 1e-4)
    jordan_tail_align = np.sum((u_unit ** 2) * (st["col_shear_weights"][None, None, :] ** 2), axis=-1)  # (N, V)

    nn_feats.extend(
        [
            shear_ratio_tied,
            shear_ratio_tied.mean(axis=1, keepdims=True),
            shear_ratio_tied.max(axis=1, keepdims=True),
            shear_ratio_tied[:, -1:] - shear_ratio_tied[:, :1],
            jordan_tail_align,
            jordan_tail_align.mean(axis=1, keepdims=True),
            jordan_tail_align[:, -1:],
        ]
    )

    # 6b. Step-specific Schur shear projection ||N_v u_v|| / ||D_v u_v||
    step_shear_ratio = np.zeros((n, v_cnt - 1), dtype=np.float64)
    for v in range(v_cnt - 1):
        sv_sch = suite.schur_steps[v]
        uv = Z[:, v, :] @ sv_sch["Q"]
        ne = np.linalg.norm(uv @ sv_sch["N"].T, axis=-1)
        de = np.linalg.norm(uv @ sv_sch["D"].T, axis=-1)
        step_shear_ratio[:, v] = ne / (de + 1e-4)
    nn_feats.extend([step_shear_ratio, step_shear_ratio.mean(axis=1, keepdims=True), step_shear_ratio.max(axis=1, keepdims=True)])

    # 6c. Trajectory-specific finite-horizon non-normal transient overshoot vs spectral-radius envelope
    rho_t = max(st["rho"], 1e-3)
    overshoot_z0 = np.zeros((n, 6), dtype=np.float64)
    overshoot_zmid = np.zeros((n, 6), dtype=np.float64)
    z_mid = Z[:, v_cnt // 2, :]
    z_mid_nrm = np.linalg.norm(z_mid, axis=-1) + 1e-4
    for t_idx, phi_t in enumerate(st["powers"]):
        t = t_idx + 1
        env = max(rho_t ** t, 1e-3)
        overshoot_z0[:, t_idx] = np.linalg.norm(z0 @ phi_t.T, axis=-1) / (z0_nrm[:, 0] * env)
        overshoot_zmid[:, t_idx] = np.linalg.norm(z_mid @ phi_t.T, axis=-1) / (z_mid_nrm * env)
    max_ov_z0 = overshoot_z0.max(axis=1, keepdims=True)
    argmax_ov_z0 = (np.argmax(overshoot_z0, axis=1, keepdims=True).astype(np.float64) + 1.0) / 6.0
    max_ov_zmid = overshoot_zmid.max(axis=1, keepdims=True)
    nn_feats.extend([max_ov_z0, argmax_ov_z0, max_ov_zmid, overshoot_z0[:, :3]])

    # 6d. Empirical trajectory transient bulges & apparent-vs-real convergence trap indicators!
    disp_from_0 = np.linalg.norm(Z[:, 1:, :] - Z[:, :1, :], axis=-1)  # (N, V-1)
    disp_bulge = disp_from_0.max(axis=1, keepdims=True) / (disp_from_0[:, -1:] + 1e-4)
    norm_bulge_end = z_norms.max(axis=1, keepdims=True) / (z_norms[:, -1:] + 1e-4)
    norm_bulge_start = z_norms.max(axis=1, keepdims=True) / (z_norms[:, :1] + 1e-4)
    vel_bulge = step_len.max(axis=1, keepdims=True) / (step_len[:, -1:] + 1e-4)
    late_disp_rel = step_len[:, -1:] / (z_norms[:, -1:] + 1e-4)
    early_disp_mean = step_len[:, :-1].mean(axis=1, keepdims=True) if v_cnt >= 3 else step_len[:, :1]
    late_decel_ratio = step_len[:, -1:] / (early_disp_mean + 1e-4)

    # Apparent Convergence Trap Index (ACTI): high Schur shear + high bulge while late displacement shrinks!
    acti_shear = shear_ratio_tied.mean(axis=1, keepdims=True) / (late_disp_rel + 0.05)
    acti_bulge = disp_bulge * np.maximum(0.0, 1.0 - step_len[:, -1:] / (step_len.max(axis=1, keepdims=True) + 1e-4))
    acti_overshoot = max_ov_z0 / (late_decel_ratio + 0.05)

    # Empirical spectral-radius bound violation (direct analogue of TGR #10 `naiveBoundViolations`)
    step1_nrm = step_len[:, :1] + 1e-4
    rho_env = np.array([max(rho_t ** t, 1e-3) for t in range(1, v_cnt)], dtype=np.float64)[None, :]
    bound_viol_mat = (disp_from_0 - rho_env * step1_nrm) / step1_nrm  # (N, V-1)
    max_bound_viol = bound_viol_mat.max(axis=1, keepdims=True)
    frac_bound_viol = np.mean(bound_viol_mat > 0.0, axis=1, keepdims=True)

    # Reversal / backtracking cosine (does late step reverse earlier excursion?)
    backtrack_cos = np.sum((Z[:, -1, :] - Z[:, -2, :]) * (Z[:, -2, :] - Z[:, 0, :]), axis=-1, keepdims=True) / (
        (step_len[:, -1:] + 1e-4) * (np.linalg.norm(Z[:, -2, :] - Z[:, 0, :], axis=-1, keepdims=True) + 1e-4)
    )

    nn_feats.extend(
        [
            disp_bulge,
            norm_bulge_end,
            norm_bulge_start,
            vel_bulge,
            late_decel_ratio,
            acti_shear,
            acti_bulge,
            acti_overshoot,
            max_bound_viol,
            frac_bound_viol,
            backtrack_cos,
        ]
    )

    if dc_Z is not None and suite.dual_clock is not None:
        sd_d = suite.dual_clock["schur_diff"]
        sd_v = suite.dual_clock["schur_vis"]
        u_d = dc_Z @ sd_d["Q"]
        sr_d = np.linalg.norm(u_d @ sd_d["N"].T, axis=-1) / (np.linalg.norm(u_d @ sd_d["D"].T, axis=-1) + 1e-4)
        u_v = dc_Z @ sd_v["Q"]
        sr_v = np.linalg.norm(u_v @ sd_v["N"].T, axis=-1) / (np.linalg.norm(u_v @ sd_v["D"].T, axis=-1) + 1e-4)
        # Diffusion-clock bulge over steps t=0..5
        d_step = np.linalg.norm(dc_Z[:, 1:, -1, :] - dc_Z[:, :-1, -1, :], axis=-1)
        dc_decel = d_step[:, -1:] / (d_step[:, :-1].mean(axis=1, keepdims=True) + 1e-4)
        nn_feats.extend(
            [
                sr_d.mean(axis=(1, 2))[:, None],
                sr_d.max(axis=(1, 2))[:, None],
                sr_v.mean(axis=(1, 2))[:, None],
                dc_decel,
            ]
        )

    X_GLN_NONNORMAL = _sanitize(np.concatenate(nn_feats, axis=1))

    # =======================================================================
    # GROUP 7: GLN_HNSLOPE (BPD #460 — HN Tensor Slopes, Degree Loss, distAt, Delta_tens)
    # =======================================================================
    hn_feats: list[np.ndarray] = []

    # 7a. Per-visit & trajectory-averaged Harder-Narasimhan polygon stats
    mu_max_v = np.zeros((n, v_cnt), dtype=np.float64)
    mu_min_v = np.zeros((n, v_cnt), dtype=np.float64)
    gap_v = np.zeros((n, v_cnt), dtype=np.float64)
    deg_v = np.zeros((n, v_cnt), dtype=np.float64)
    conc_v = np.zeros((n, v_cnt), dtype=np.float64)
    for v in range(v_cnt):
        comp_e = (Z[:, v, :] ** 2) / (np.sum(Z[:, v, :] ** 2, axis=-1, keepdims=True) + eps) * float(k)
        st_hn = _batch_hn_polygon_stats(comp_e, suite.visit_eig_penalties[v])
        mu_max_v[:, v] = st_hn["mu_max"]
        mu_min_v[:, v] = st_hn["mu_min"]
        gap_v[:, v] = st_hn["slope_gap"]
        deg_v[:, v] = st_hn["total_deg"]
        conc_v[:, v] = st_hn["concavity_excess"]

    hn_feats.extend(
        [
            mu_max_v,
            mu_max_v[:, -1:] - mu_max_v[:, :1],
            mu_min_v.mean(axis=1, keepdims=True),
            gap_v,
            gap_v.mean(axis=1, keepdims=True),
            deg_v.mean(axis=1, keepdims=True),
            deg_v[:, -1:] - deg_v[:, :1],
            conc_v.mean(axis=1, keepdims=True),
            conc_v[:, -1:],
        ]
    )

    # 7b. Exact BAE/PCA bottleneck projection degree loss & dark-fiber kernel degree (BPD #460 Expt A)
    #     Evaluate on real 64 B codecs (PCA, BAE_fwd, and optionally BiBAE_Positron)
    codec_list: list[tuple[str, np.ndarray]] = [("pca", H_pca), ("bae", H_bae)]
    if include_bibae_in_features:
        codec_list.append(("bibae", H_bibae))
    for _, h_rec in codec_list:
        h_rec_std = (h_rec - suite.visit_mu[None, :, :]) / suite.visit_rms[None, :, None]
        h_ker_std = H_std - h_rec_std
        vol_tot = np.sum(H_std ** 2, axis=-1) / d       # (N, V)
        vol_img = np.sum(h_rec_std ** 2, axis=-1) / d   # (N, V)
        vol_ker = np.sum(h_ker_std ** 2, axis=-1) / d   # (N, V)
        ht_tot = _intrinsic_mdl_height(vol_tot)
        ht_img = _intrinsic_mdl_height(vol_img)
        ht_ker = _intrinsic_mdl_height(vol_ker)
        deg_tot = vol_tot - ht_tot
        deg_img = vol_img - ht_img
        deg_ker = vol_ker - ht_ker
        deg_loss = deg_tot - deg_img
        ht_surplus = ht_tot - (ht_img + ht_ker)
        # Oblique / non-orthogonal Pythagorean interference excess |vol_tot - (vol_img + vol_ker)|
        oblique_excess = np.abs(vol_tot - (vol_img + vol_ker)) / (vol_tot + eps)
        loss_over_bound = deg_loss / (np.abs(deg_ker) + 1e-4)
        hn_feats.extend(
            [
                deg_loss.mean(axis=1, keepdims=True),
                deg_loss[:, -1:],
                deg_ker.mean(axis=1, keepdims=True),
                deg_ker[:, -1:],
                ht_surplus.mean(axis=1, keepdims=True),
                oblique_excess.mean(axis=1, keepdims=True),
                oblique_excess[:, -1:],
                loss_over_bound.mean(axis=1, keepdims=True),
            ]
        )

    # 7c. Gauge-invariant Grassmannian subspace distance `distAt` (BPD #460 Expt C)
    # Cross-pass subspace distance: early span vs late span in shared chart
    split_v = suite.pass_slices[0].stop
    if split_v <= 0 or split_v >= v_cnt:
        split_v = v_cnt // 2
    A_early = np.transpose(Z[:, :split_v, :], (0, 2, 1))  # (N, k, r_early)
    B_late = np.transpose(Z[:, split_v:, :], (0, 2, 1))   # (N, k, r_late)
    dist_early_late = _batch_continuous_dist_at(A_early, B_late)[:, None]

    # Sliding window distAt between consecutive 2-visit spans
    slide_dists: list[np.ndarray] = []
    for v in range(0, v_cnt - 2):
        w1 = np.transpose(Z[:, v : v + 2, :], (0, 2, 1))
        w2 = np.transpose(Z[:, v + 1 : v + 3, :], (0, 2, 1))
        slide_dists.append(_batch_continuous_dist_at(w1, w2)[:, None])
    slide_mat = np.concatenate(slide_dists, axis=1) if slide_dists else np.zeros((n, 1))

    # distAt between trajectory span and train-fit top-4 principal subspace (OOD/dark-fiber drift!)
    Z_traj_T = np.transpose(Z, (0, 2, 1))  # (N, k, V)
    top_sub_batch = np.broadcast_to(suite.shared_top_subspace[None, :, :], (n, k, suite.shared_top_subspace.shape[1]))
    dist_to_principal = _batch_continuous_dist_at(Z_traj_T, top_sub_batch)[:, None]

    # distAt between raw trajectory span and real 64 B BAE_fwd reconstructed trajectory span
    Z_bae = np.einsum("nvd,dk->nvk", (H_bae - suite.visit_mu[None, :, :]) / suite.visit_rms[None, :, None], suite.Q_shared)
    dist_raw_vs_bae = _batch_continuous_dist_at(Z_traj_T, np.transpose(Z_bae, (0, 2, 1)))[:, None]

    hn_feats.extend(
        [
            dist_early_late,
            slide_mat,
            slide_mat.mean(axis=1, keepdims=True),
            dist_to_principal,
            dist_raw_vs_bae,
        ]
    )

    # 7d. Non-disjoint bilinear component interference excess Delta_tens (BPD #460 Expt B)
    # Compare contracted cross-pass bilinear singular value / dot-product against disjoint Kronecker bound!
    # For each trajectory: M_cross = Z_early @ Z_late^T (r_e x r_l) and coordinate-wise sum |z_e . z_l| vs max_j |z_e,j| max_j |z_l,j|
    z_e_mean = Z[:, :split_v, :].mean(axis=1)   # (N, k)
    z_l_mean = Z[:, split_v:, :].mean(axis=1)   # (N, k)
    # Constructive coordinate-sharing interference excess (exact analogue of bpd_hn_slopes.py line 1031!)
    shared_contract = np.sum(np.abs(z_e_mean * z_l_mean), axis=1, keepdims=True)
    disjoint_top = (np.max(np.abs(z_e_mean), axis=1, keepdims=True) * np.max(np.abs(z_l_mean), axis=1, keepdims=True))
    delta_tens_coord = np.log(shared_contract + 1e-6) - np.log(disjoint_top + 1e-6)

    # Signed vs absolute constructive cancellation ratio
    signed_contract = np.abs(np.sum(z_e_mean * z_l_mean, axis=1, keepdims=True))
    delta_tens_signed = np.log(signed_contract + 1e-6) - np.log(disjoint_top + 1e-6)

    # Bilinear operator norm vs disjoint product of operator norms on early vs late matrices
    s_e_top = np.linalg.svd(Z[:, :split_v, :], compute_uv=False)[:, 0:1]
    s_l_top = np.linalg.svd(Z[:, split_v:, :], compute_uv=False)[:, 0:1]
    cross_mat = np.einsum("nek,nlk->nel", Z[:, :split_v, :], Z[:, split_v:, :])
    s_cross_top = np.linalg.svd(cross_mat, compute_uv=False)[:, 0:1]
    delta_tens_svd = np.log(s_cross_top + 1e-6) - (np.log(s_e_top + 1e-6) + np.log(s_l_top + 1e-6))

    # Overlapping codec component interference (PCA vs BAE_fwd residual cross-coupling)
    Z_pca_res = Z - np.einsum("nvd,dk->nvk", (H_pca - suite.visit_mu[None, :, :]) / suite.visit_rms[None, :, None], suite.Q_shared)
    Z_bae_res = Z - Z_bae
    res_contract = np.sum(np.abs(Z_pca_res[:, -1, :] * Z_bae_res[:, -1, :]), axis=1, keepdims=True)
    res_disj = np.max(np.abs(Z_pca_res[:, -1, :]), axis=1, keepdims=True) * np.max(np.abs(Z_bae_res[:, -1, :]), axis=1, keepdims=True)
    delta_tens_codec = np.log(res_contract + 1e-6) - np.log(res_disj + 1e-6)

    hn_feats.extend([delta_tens_coord, delta_tens_signed, delta_tens_svd, delta_tens_codec])

    if dc_Z is not None:
        # Cross-clock distAt (early diffusion steps vs late diffusion steps) & interference
        dc_early = np.transpose(dc_Z[:, :3, -1, :], (0, 2, 1))
        dc_late = np.transpose(dc_Z[:, 3:, -1, :], (0, 2, 1))
        dc_dist = _batch_continuous_dist_at(dc_early, dc_late)[:, None]
        hn_feats.append(dc_dist)

    X_GLN_HNSLOPE = _sanitize(np.concatenate(hn_feats, axis=1))

    # =======================================================================
    # COMBINED GLN & CEILING CONTROLS
    # =======================================================================
    X_GLN_TRIO = np.concatenate([X_GLN_PCURV, X_GLN_NONNORMAL, X_GLN_HNSLOPE], axis=1)
    X_BASE_PLUS_GLN = np.concatenate([X_BASE_ALL, X_GLN_TRIO], axis=1)

    # Exact BEHOLDER-HIVE-02 CTRL_cheap_pca_ridge features on 64 B pass-specific SVD patches
    z_pr = np.zeros((n, v_cnt, suite.d_patch), dtype=np.float64)
    for si, sl in enumerate(suite.pass_slices):
        proj = (
            ((H64[:, sl, :] - suite.pass_ridge_means[si]) @ suite.pass_ridge_bases[si])
            / suite.pass_ridge_sds[si][None, None, :]
        ) * suite.pass_ridge_rel_scales[si]
        z_pr[:, sl, :] = proj.astype(np.float16).astype(np.float64)
    z_pr_k = (z_pr - suite.pass_ridge_pca_mean[None, None, :]) @ suite.pass_ridge_pca_comp.T  # (N, V, 16)
    mid_v = min(split_v - 1, v_cnt - 1)
    X_PCA_RIDGE = _sanitize(
        np.concatenate(
            [
                z_pr_k.reshape(n, -1),
                z_pr_k[:, -1, :] - z_pr_k[:, mid_v, :],
                z_pr_k[:, mid_v, :] - z_pr_k[:, 0, :],
            ],
            axis=1,
        )
    )
    X_PCA_RIDGE_PLUS_GLN = np.concatenate([X_PCA_RIDGE, X_GLN_TRIO], axis=1)

    return {
        "BASE_PCA": X_BASE_PCA,
        "BASE_JACOBIAN": X_BASE_JACOBIAN,
        "BASE_BAE_EXISTING": X_BASE_BAE_EXISTING,
        "BASE_ALL": X_BASE_ALL,
        "BASE_ALL_NOBIBAE": X_BASE_ALL_NOBIBAE,
        "GLN_PCURV": X_GLN_PCURV,
        "GLN_NONNORMAL": X_GLN_NONNORMAL,
        "GLN_HNSLOPE": X_GLN_HNSLOPE,
        "GLN_TRIO": X_GLN_TRIO,
        "BASE_ALL_PLUS_GLN_TRIO": X_BASE_PLUS_GLN,
        "CTRL_cheap_pca_ridge": X_PCA_RIDGE,
        "PCA_RIDGE_PLUS_GLN_TRIO": X_PCA_RIDGE_PLUS_GLN,
        "_recons": {
            "PCA": H_pca,
            "SAE_topk": H_sae,
            "BAE_fwd": H_bae,
            "BiBAE_Positron": H_bibae,
        },
    }


def extract_codec_specific_hn_and_base_features(
    suite: FittedTrajectorySuite,
    H: np.ndarray,
    H_recon: np.ndarray,
    *,
    visit_idx: int = -1,
) -> dict[str, np.ndarray]:
    """Strictly non-circular per-codec features for Target Suite 2 (no readout-trained codec leakage!).

    Compares codec-only raw hidden error (`CODEC_RAW_MSE`), `BASE_PCA`, `BASE_JACOBIAN`, and
    codec-specific `GLN_HNSLOPE` (HN projection degree loss, kernel degree, height surplus,
    oblique excess, raw-vs-recon `distAt`, and non-disjoint component interference excess)
    for predicting real causal TV distortion & verdict flips of that specific codec.
    """
    H64 = np.asarray(H, dtype=np.float64)
    Hr = np.asarray(H_recon, dtype=np.float64)
    n, v_cnt, d = H64.shape
    v = (v_cnt + visit_idx) if visit_idx < 0 else visit_idx
    eps = 1e-8

    H_std = (H64 - suite.visit_mu[None, :, :]) / suite.visit_rms[None, :, None]
    Hr_std = (Hr - suite.visit_mu[None, :, :]) / suite.visit_rms[None, :, None]
    H_ker_std = H_std - Hr_std

    # 1. CODEC_RAW_MSE (only codec Euclidean reconstruction MSE / NMSE / residual norms)
    err_sq_all = np.sum((H64 - Hr) ** 2, axis=-1)
    tot_sq_all = np.sum((H64 - suite.visit_mu[None, :, :]) ** 2, axis=-1) + eps
    nmse_all = err_sq_all / tot_sq_all
    res_l2_v = np.linalg.norm(H64[:, v, :] - Hr[:, v, :], axis=-1, keepdims=True)
    raw_l2_v = np.linalg.norm(H64[:, v, :], axis=-1, keepdims=True) + eps
    rec_l2_v = np.linalg.norm(Hr[:, v, :], axis=-1, keepdims=True)
    X_CODEC_MSE = _sanitize(
        np.concatenate(
            [
                nmse_all[:, v : v + 1],
                nmse_all.mean(axis=1, keepdims=True),
                nmse_all.max(axis=1, keepdims=True),
                err_sq_all[:, v : v + 1] / d,
                res_l2_v / raw_l2_v,
                rec_l2_v / raw_l2_v,
            ],
            axis=1,
        )
    )

    # 2. CODEC_GLN_HNSLOPE (codec-specific HN projection degree loss, kernel degree, distAt, Delta_tens)
    vol_tot = np.sum(H_std ** 2, axis=-1) / d
    vol_img = np.sum(Hr_std ** 2, axis=-1) / d
    vol_ker = np.sum(H_ker_std ** 2, axis=-1) / d
    ht_tot = _intrinsic_mdl_height(vol_tot)
    ht_img = _intrinsic_mdl_height(vol_img)
    ht_ker = _intrinsic_mdl_height(vol_ker)
    deg_tot = vol_tot - ht_tot
    deg_img = vol_img - ht_img
    deg_ker = vol_ker - ht_ker
    deg_loss = deg_tot - deg_img
    ht_surplus = ht_tot - (ht_img + ht_ker)
    oblique_exc = np.abs(vol_tot - (vol_img + vol_ker)) / (vol_tot + eps)
    # Cross-term inner product <h_img, h_ker> / (||h_img|| ||h_ker||) (exact non-orthogonality / interference!)
    cross_cos = np.sum(Hr_std * H_ker_std, axis=-1) / (
        (np.linalg.norm(Hr_std, axis=-1) + eps) * (np.linalg.norm(H_ker_std, axis=-1) + eps)
    )

    # HN polygon of RAW vs RECON vs KERNEL in per-visit PCA basis at visit v
    Qv = suite.Q_visit[v]
    k_use = min(suite.k_chart, Qv.shape[1])
    z_raw_v = H_std[:, v, :] @ Qv[:, :k_use]
    z_rec_v = Hr_std[:, v, :] @ Qv[:, :k_use]
    z_ker_v = H_ker_std[:, v, :] @ Qv[:, :k_use]
    e_raw = (z_raw_v ** 2) / (np.sum(z_raw_v ** 2, axis=-1, keepdims=True) + eps) * float(k_use)
    e_rec = (z_rec_v ** 2) / (np.sum(z_rec_v ** 2, axis=-1, keepdims=True) + eps) * float(k_use)
    e_ker = (z_ker_v ** 2) / (np.sum(z_ker_v ** 2, axis=-1, keepdims=True) + eps) * float(k_use)
    hn_raw = _batch_hn_polygon_stats(e_raw, suite.visit_eig_penalties[v, :k_use])
    hn_rec = _batch_hn_polygon_stats(e_rec, suite.visit_eig_penalties[v, :k_use])
    hn_ker = _batch_hn_polygon_stats(e_ker, suite.visit_eig_penalties[v, :k_use])

    # Slope shift induced by codec bottleneck
    d_mu_max = (hn_raw["mu_max"] - hn_rec["mu_max"])[:, None]
    d_slope_gap = (hn_raw["slope_gap"] - hn_rec["slope_gap"])[:, None]
    d_conc = (hn_raw["concavity_excess"] - hn_rec["concavity_excess"])[:, None]

    # Gauge-invariant distAt between raw trajectory span & reconstructed trajectory span in shared chart
    Z_raw = np.einsum("nvd,dk->nvk", H_std, suite.Q_shared)
    Z_rec = np.einsum("nvd,dk->nvk", Hr_std, suite.Q_shared)
    dist_raw_rec = _batch_continuous_dist_at(
        np.transpose(Z_raw, (0, 2, 1)), np.transpose(Z_rec, (0, 2, 1))
    )[:, None]
    # Also distAt on the final-2-visit local subspace
    dist_late_rec = _batch_continuous_dist_at(
        np.transpose(Z_raw[:, -2:, :], (0, 2, 1)), np.transpose(Z_rec[:, -2:, :], (0, 2, 1))
    )[:, None]

    # Non-disjoint interference excess Delta_tens between retained image z_rec_v & dropped kernel z_ker_v
    # (Measures constructive coordinate-sharing between kept components and dropped dark-fiber components!)
    contract_ik = np.sum(np.abs(z_rec_v * z_ker_v), axis=1, keepdims=True)
    disj_ik = np.max(np.abs(z_rec_v), axis=1, keepdims=True) * np.max(np.abs(z_ker_v), axis=1, keepdims=True)
    delta_tens_ik = np.log(contract_ik + 1e-6) - np.log(disj_ik + 1e-6)

    # Tail-energy fraction lost in high-height (low-variance) PCA directions vs top-4 directions
    ker_top4 = np.sum(z_ker_v[:, :4] ** 2, axis=1, keepdims=True) / (np.sum(H_ker_std[:, v, :] ** 2, axis=1, keepdims=True) + eps)
    ker_mid = np.sum(z_ker_v[:, 4:] ** 2, axis=1, keepdims=True) / (np.sum(H_ker_std[:, v, :] ** 2, axis=1, keepdims=True) + eps)
    ker_ambient = 1.0 - np.clip(ker_top4 + ker_mid, 0.0, 1.0)

    X_CODEC_HNSLOPE = _sanitize(
        np.concatenate(
            [
                deg_loss[:, v : v + 1],
                deg_loss.mean(axis=1, keepdims=True),
                deg_ker[:, v : v + 1],
                deg_ker.mean(axis=1, keepdims=True),
                ht_surplus[:, v : v + 1],
                ht_surplus.mean(axis=1, keepdims=True),
                oblique_exc[:, v : v + 1],
                oblique_exc.mean(axis=1, keepdims=True),
                cross_cos[:, v : v + 1],
                np.abs(cross_cos).mean(axis=1, keepdims=True),
                hn_raw["mu_max"][:, None],
                hn_raw["slope_gap"][:, None],
                hn_ker["mu_max"][:, None],
                hn_ker["total_deg"][:, None],
                d_mu_max,
                d_slope_gap,
                d_conc,
                dist_raw_rec,
                dist_late_rec,
                delta_tens_ik,
                ker_top4,
                ker_mid,
                ker_ambient,
            ],
            axis=1,
        )
    )
    return {
        "CODEC_RAW_MSE": X_CODEC_MSE,
        "CODEC_GLN_HNSLOPE": X_CODEC_HNSLOPE,
    }


def compute_quad_cycle_holonomy_audit(
    suite: FittedTrajectorySuite,
    H: np.ndarray,
    root_idx: np.ndarray,
    variant_idx: np.ndarray,
) -> dict[str, Any]:
    """Audit 4-play Stagecraft counterfactual quad cycle holonomy (orig -> rew -> flip_rew -> flip -> orig).

    Logged strictly as a cohort-level geometric diagnostic (NEVER fed into single-play predictors!).
    """
    H64 = np.asarray(H, dtype=np.float64)
    H_std = (H64 - suite.visit_mu[None, :, :]) / suite.visit_rms[None, :, None]
    Z = np.einsum("nvd,dk->nvk", H_std, suite.Q_shared)  # (N, V, k)
    n_roots = len(np.unique(root_idx))
    assert len(root_idx) == n_roots * 4
    Zq = Z.reshape(n_roots, 4, suite.n_visits, suite.k_chart)  # variants [0=orig, 1=flip, 2=rew, 3=flip_rew]

    # Measure quad parallelogram non-flatness at each visit:
    # (z_flip_rew - z_rew) - (z_flip - z_orig) normalized by ||z_flip - z_orig||
    # Equals exact discrete 2-cell commutator of flip and rewrite on the activation manifold!
    d_flip_orig = Zq[:, 1] - Zq[:, 0]
    d_flip_rew = Zq[:, 3] - Zq[:, 2]
    d_rew_orig = Zq[:, 2] - Zq[:, 0]
    comm_2cell = d_flip_rew - d_flip_orig  # (n_roots, V, k)
    comm_rel = np.linalg.norm(comm_2cell, axis=-1) / (np.linalg.norm(d_flip_orig, axis=-1) + 1e-4)
    rew_over_flip = np.linalg.norm(d_rew_orig, axis=-1) / (np.linalg.norm(d_flip_orig, axis=-1) + 1e-4)

    return {
        "n_quads": int(n_roots),
        "per_visit_quad_2cell_commutator_rel_mean": [round(float(x), 6) for x in comm_rel.mean(axis=0)],
        "per_visit_rewrite_over_flip_ratio_mean": [round(float(x), 6) for x in rew_over_flip.mean(axis=0)],
        "v_final_quad_commutator_rel_mean": round(float(comm_rel[:, -1].mean()), 6),
    }
