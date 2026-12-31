"""Independent clean-room implementation of July Lineage-Before-Holonomy primitives.

Convention pinned to:
  - Lineage Before Holonomy (Application release 0.2.0, July 20, 2026)
  - MoralityLabAI/RSITopology @ 1490351216907dcced264e1ab088b263fe8ff270
  - Orientation-reversal liveness at arbitrary rank r:
      sum_e arccos(prod_i sigma_i^(e)) >= pi  <=>  orientation channel live.

All operations run strictly on CPU (NumPy/SciPy float64) with zero GPU calls.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np
from scipy.linalg import expm

Array = np.ndarray

JULY_LINEAGE_FLOOR = 0.90
ASTRA_LINEAGE_FLOOR = 0.95
DEFAULT_SUPPORT_FLOOR = 0.01


@dataclass(frozen=True)
class SubspaceFrameReceipt:
    """Rank-r subspace frame and independent reconstruction-error audit."""

    frame: Array  # (D, r), orthonormal columns
    rank: int
    ambient_dim: int
    n_samples: int
    centered: bool
    singular_values: tuple[float, ...]
    support_ratio: float           # sigma_r / sigma_1
    spectral_gap_ratio: float      # sigma_r / sigma_{r+1} (inf if r == min(N,D))
    total_energy: float            # ||X_use||_F^2
    captured_energy: float         # sum_{i=1}^r sigma_i^2
    residual_energy: float         # ||X_use - X_use U U^T||_F^2
    residual_energy_frac: float    # residual_energy / total_energy
    normalized_mse: float          # ||X - X_hat||_F^2 / ||X - mean(X)||_F^2
    mean_vector: Array             # (D,)
    split_half_min_retention: float | None
    split_half_mean_lineage: float | None


@dataclass(frozen=True)
class LoopHolonomyReceipt:
    """Gauge-invariant holonomy, edge-retention, orientation, and liveness receipt."""

    matrix: Array                              # (r, r) orthogonal
    rank: int
    perimeter: int
    edge_singular_values: tuple[Array, ...]    # each (r,) in [0, 1]
    edge_worst_retentions: tuple[float, ...]   # sigma_min^2 per edge
    edge_mean_lineages: tuple[float, ...]      # mean(sigma^2) per edge
    min_edge_retention: float
    mean_edge_lineage: float
    determinant: float
    orientation_reversing: bool
    edge_line_angles_rad: tuple[float, ...]    # arccos(prod_i sigma_i) per edge
    orientation_budget_rad: float
    orientation_budget_deg: float
    orientation_frustration_margin_deg: float  # 180 - budget_deg
    orientation_liveness_status: str           # forced_positive | live_orientable | live_reversing
    canonical_angles_deg: tuple[float, ...] | None
    max_canonical_angle_deg: float | None
    mean_canonical_angle_deg: float | None
    geodesic_angle_deg: float | None
    identity_loss: float                       # 1 - tr(H) / r
    frobenius_loss: float                      # ||H - I||_F
    unitary_error: float                       # ||H^T H - I||_2


def validate_orthonormal_frame(frame: Array, *, atol: float = 1e-8) -> Array:
    """Validate that `frame` is a finite (D, r) matrix with orthonormal columns."""
    arr = np.asarray(frame, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < arr.shape[1] or arr.shape[1] == 0:
        raise ValueError(f"Expected tall nonempty 2D frame, got shape={arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Frame contains non-finite values")
    gram = arr.T @ arr
    err = float(np.linalg.norm(gram - np.eye(arr.shape[1]), ord=2))
    if err > atol:
        raise ValueError(f"Frame columns not orthonormal: ||U^T U - I||_2 = {err:.3e}")
    return arr


def split_half_subspace_agreement(
    samples: Array,
    rank: int,
    *,
    center: bool = True,
) -> tuple[float | None, float | None]:
    """Even/odd split-half stability diagnostic (NOT a matched noise certificate)."""
    X = np.asarray(samples, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 2 * rank:
        return None, None
    xa = X[0::2]
    xb = X[1::2]
    if xa.shape[0] < rank or xb.shape[0] < rank:
        return None, None
    if center:
        xa = xa - xa.mean(axis=0, keepdims=True)
        xb = xb - xb.mean(axis=0, keepdims=True)
    _, sa, vta = np.linalg.svd(xa, full_matrices=False)
    _, sb, vtb = np.linalg.svd(xb, full_matrices=False)
    if sa[0] <= 1e-15 or sb[0] <= 1e-15 or len(sa) < rank or len(sb) < rank:
        return None, None
    ua = vta[:rank].T
    ub = vtb[:rank].T
    sv = np.clip(np.linalg.svd(ub.T @ ua, compute_uv=False), 0.0, 1.0)
    return float(sv[-1] ** 2), float(np.mean(sv**2))


def estimate_subspace_frame(
    samples: Array,
    rank: int,
    *,
    center: bool = True,
    compute_split_half: bool = True,
) -> SubspaceFrameReceipt:
    """Estimate top-r orthonormal basis via thin SVD and audit reconstruction error."""
    X = np.asarray(samples, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"Expected 2D samples [N, D], got {X.shape}")
    n_samples, d_amb = X.shape
    if rank < 1 or rank > min(n_samples, d_amb):
        raise ValueError(f"Rank {rank} invalid for sample shape {X.shape}")
    if not np.all(np.isfinite(X)):
        raise ValueError("Non-finite activation samples")

    mean_vec = X.mean(axis=0)
    X_ctr = X - mean_vec[None, :]
    ctr_energy = float(np.sum(X_ctr * X_ctr))
    X_use = X_ctr if center else X
    total_energy = float(np.sum(X_use * X_use))

    # Fast exact small-side Gram eigendecomposition when n_samples << d_amb (e.g. 16 x 1024)
    used_gram = False
    if 2 * n_samples <= d_amb:
        G = X_use @ X_use.T
        evals, U_l = np.linalg.eigh(G)
        evals = evals[::-1]
        U_l = U_l[:, ::-1]
        s = np.sqrt(np.maximum(evals, 0.0))
        if s[0] > 0.0 and s[rank - 1] > 1e-6 * s[0]:
            frame = (X_use.T @ U_l[:, :rank]) / s[:rank][None, :]
            # Orthonormalize via thin QR only if tiny floating-point drift > 1e-11
            if float(np.linalg.norm(frame.T @ frame - np.eye(rank), ord=2)) > 1e-11:
                q, rmat = np.linalg.qr(frame, mode="reduced")
                signs = np.where(np.diag(rmat) >= 0.0, 1.0, -1.0)
                frame = q * signs
            used_gram = True

    if not used_gram:
        _, s, vt = np.linalg.svd(X_use, full_matrices=False)
        frame = vt[:rank].T.copy()  # (D, r)
        if float(np.linalg.norm(frame.T @ frame - np.eye(rank), ord=2)) > 1e-10:
            q, rmat = np.linalg.qr(frame, mode="reduced")
            signs = np.where(np.diag(rmat) >= 0.0, 1.0, -1.0)
            frame = q * signs

    s_top = s[:rank]
    captured_energy = float(np.sum(s_top * s_top))
    # Exact Pythagorean identity for orthonormal projection onto `frame`
    proj_coords = X_use @ frame
    proj_energy = float(np.sum(proj_coords * proj_coords))
    residual_energy = max(0.0, float(total_energy - proj_energy))
    residual_frac = float(residual_energy / max(total_energy, 1e-30))
    nmse = float(residual_energy / max(ctr_energy, 1e-30))

    support_ratio = float(s[rank - 1] / max(s[0], 1e-30)) if s[0] > 0 else 0.0
    if rank < len(s) and s[rank] > 1e-30:
        spectral_gap = float(s[rank - 1] / s[rank])
    else:
        spectral_gap = float("inf") if s[rank - 1] > 0 else 0.0

    sh_min, sh_mean = (
        split_half_subspace_agreement(X, rank, center=center)
        if compute_split_half
        else (None, None)
    )
    return SubspaceFrameReceipt(
        frame=frame,
        rank=rank,
        ambient_dim=d_amb,
        n_samples=n_samples,
        centered=center,
        singular_values=tuple(float(v) for v in s),
        support_ratio=support_ratio,
        spectral_gap_ratio=spectral_gap,
        total_energy=total_energy,
        captured_energy=captured_energy,
        residual_energy=residual_energy,
        residual_energy_frac=residual_frac,
        normalized_mse=nmse,
        mean_vector=mean_vec,
        split_half_min_retention=sh_min,
        split_half_mean_lineage=sh_mean,
    )


def procrustes_transport(source_basis: Array, target_basis: Array) -> tuple[Array, Array]:
    """Closest orthogonal coordinate transport Q_{target <- source} = U V^T from SVD(B_target^T B_source)."""
    src = validate_orthonormal_frame(source_basis)
    dst = validate_orthonormal_frame(target_basis)
    if src.shape != dst.shape:
        raise ValueError(f"Frame shape mismatch: {src.shape} vs {dst.shape}")
    overlap = dst.T @ src
    left, sv, right_t = np.linalg.svd(overlap)
    transport = left @ right_t
    return transport, np.clip(sv, 0.0, 1.0)


def canonical_rotation_angles_deg(matrix: Array) -> tuple[float, ...]:
    """Gauge-invariant canonical rotation angles in [0, 180] for an SO(r) holonomy matrix."""
    H = np.asarray(matrix, dtype=np.float64)
    if H.ndim != 2 or H.shape[0] != H.shape[1] or H.shape[0] == 0:
        raise ValueError("Holonomy must be nonempty square matrix")
    if float(np.linalg.norm(H.T @ H - np.eye(H.shape[0]), ord=2)) > 1e-7:
        raise ValueError("Holonomy matrix must be orthogonal")
    det = float(np.linalg.det(H))
    if det < 1.0 - 1e-6:
        raise ValueError("Canonical rotation angles require det(H) = +1 (SO(r)); reflection detected")

    eigs = np.linalg.eigvals(H)
    tol = 1e-7
    angles_rad: list[float] = []
    pos_fixed = 0
    neg_fixed = 0
    for ev in eigs:
        im = float(np.imag(ev))
        re = float(np.real(ev))
        if abs(im) > tol:
            if im > 0.0:
                angles_rad.append(float(abs(np.angle(ev))))
        elif re < 0.0:
            neg_fixed += 1
        else:
            pos_fixed += 1
    if neg_fixed % 2 != 0:
        raise ValueError("SO(r) holonomy has unpaired -1 eigenvalue")
    angles_rad.extend([math.pi] * (neg_fixed // 2))
    angles_rad.extend([0.0] * (pos_fixed // 2))
    expected = H.shape[0] // 2
    if len(angles_rad) != expected:
        raise ValueError(f"Expected {expected} canonical planes, resolved {len(angles_rad)}")
    return tuple(sorted(float(math.degrees(a)) for a in angles_rad))


def loop_holonomy(frames: Sequence[Array]) -> LoopHolonomyReceipt:
    """Compose July-convention polar transports around a closed cycle of unique vertices."""
    vals = tuple(validate_orthonormal_frame(f) for f in frames)
    if len(vals) < 3:
        raise ValueError("A closed holonomy cycle requires at least 3 vertices")
    shape = vals[0].shape
    if any(f.shape != shape for f in vals[1:]):
        raise ValueError("All cycle frames must share ambient dimension and rank")
    rank = shape[1]
    H = np.eye(rank, dtype=np.float64)
    edge_svs: list[Array] = []
    edge_worst: list[float] = []
    edge_mean: list[float] = []
    edge_line_angles: list[float] = []

    targets = vals[1:] + vals[:1]
    for src, dst in zip(vals, targets):
        Q, sv = procrustes_transport(src, dst)
        H = Q @ H
        edge_svs.append(sv)
        sq = sv**2
        edge_worst.append(float(np.min(sq)))
        edge_mean.append(float(np.mean(sq)))
        # Induced Lambda^r R^D line bundle principal angle: arccos(prod_i cos(alpha_i))
        prod_cos = float(np.clip(np.prod(sv), 0.0, 1.0))
        edge_line_angles.append(float(math.acos(prod_cos)))

    unitary_err = float(np.linalg.norm(H.T @ H - np.eye(rank), ord=2))
    det = float(np.linalg.det(H))
    rev = det < 0.0
    budget_rad = float(sum(edge_line_angles))
    budget_deg = float(math.degrees(budget_rad))
    frust_margin_deg = float(180.0 - budget_deg)

    # Mathematical invariant check: det(H) = -1 requires budget >= pi (within float tol)
    if rev and budget_rad < math.pi - 1e-6:
        raise ArithmeticError(
            f"Orientation-liveness theorem violated: det={det:.4f} with budget={budget_deg:.3f} deg < 180"
        )
    if budget_rad < math.pi - 1e-9:
        liveness_status = "orientation_forced_positive"
    elif rev:
        liveness_status = "live_reversing"
    else:
        liveness_status = "live_orientable"

    if rev:
        c_angles = None
        max_ang = None
        mean_ang = None
        geo_ang = None
    else:
        c_angles = canonical_rotation_angles_deg(H)
        max_ang = float(max(c_angles, default=0.0))
        mean_ang = float(np.mean(c_angles)) if c_angles else 0.0
        geo_ang = float(math.sqrt(sum(a * a for a in c_angles)))

    id_loss = float(1.0 - np.trace(H) / rank)
    frob_loss = float(np.linalg.norm(H - np.eye(rank), ord="fro"))

    return LoopHolonomyReceipt(
        matrix=H,
        rank=rank,
        perimeter=len(vals),
        edge_singular_values=tuple(edge_svs),
        edge_worst_retentions=tuple(edge_worst),
        edge_mean_lineages=tuple(edge_mean),
        min_edge_retention=float(min(edge_worst)),
        mean_edge_lineage=float(np.mean(edge_mean)),
        determinant=det,
        orientation_reversing=rev,
        edge_line_angles_rad=tuple(edge_line_angles),
        orientation_budget_rad=budget_rad,
        orientation_budget_deg=budget_deg,
        orientation_frustration_margin_deg=frust_margin_deg,
        orientation_liveness_status=liveness_status,
        canonical_angles_deg=c_angles,
        max_canonical_angle_deg=max_ang,
        mean_canonical_angle_deg=mean_ang,
        geodesic_angle_deg=geo_ang,
        identity_loss=id_loss,
        frobenius_loss=frob_loss,
        unitary_error=unitary_err,
    )


def qualify_cycle(
    frames: Sequence[Array],
    support_ratios: Sequence[float],
    *,
    support_floor: float = DEFAULT_SUPPORT_FLOOR,
    lineage_floor: float = JULY_LINEAGE_FLOOR,
) -> dict[str, Any]:
    """Apply frozen certificate stack (support -> lineage -> orientation/liveness -> holonomy)."""
    min_supp = float(min(support_ratios))
    supported = min_supp >= support_floor
    rec = loop_holonomy(frames)
    admitted = supported and (rec.min_edge_retention >= lineage_floor)
    if not supported:
        status = "unsupported"
    elif not admitted:
        status = "broken_cycle"
    else:
        status = "admitted"
    return {
        "status": status,
        "supported": supported,
        "admitted": admitted,
        "min_support_ratio": min_supp,
        "min_edge_retention": rec.min_edge_retention,
        "mean_edge_lineage": rec.mean_edge_lineage,
        "determinant": rec.determinant,
        "orientation_reversing": rec.orientation_reversing,
        "orientation_budget_deg": rec.orientation_budget_deg,
        "orientation_frustration_margin_deg": rec.orientation_frustration_margin_deg,
        "orientation_liveness_status": rec.orientation_liveness_status,
        "max_canonical_angle_deg": rec.max_canonical_angle_deg,
        "mean_canonical_angle_deg": rec.mean_canonical_angle_deg,
        "geodesic_angle_deg": rec.geodesic_angle_deg,
        "identity_loss": rec.identity_loss,
        "frobenius_loss": rec.frobenius_loss,
        "unitary_error": rec.unitary_error,
    }


def _resample_frames_tangent(
    frames: Sequence[Array],
    noise_scale: float,
    rng: np.random.Generator,
) -> tuple[Array, ...]:
    """Perturb orthonormal frames independently along their Grassmann tangent spaces."""
    out: list[Array] = []
    for f in frames:
        d, r = f.shape
        raw_z = rng.standard_normal((d, r))
        # Efficient tangent projection (I - U U^T) Z without forming d x d matrix
        tangent = raw_z - f @ (f.T @ raw_z)
        q, rmat = np.linalg.qr(f + noise_scale * tangent, mode="reduced")
        signs = np.where(np.diag(rmat) >= 0.0, 1.0, -1.0)
        out.append(q * signs)
    return tuple(out)


def _sample_flat_null_loop_stats(
    rank: int,
    ambient_dim: int,
    perimeter: int,
    sigma: float,
    rng: np.random.Generator,
) -> tuple[float, float, float, float, bool, float | None]:
    """Exact O((P*r)^3) tangent-perturbed flat loop via Bartlett Wishart Gram representation.

    Mathematically identical in distribution to QR-orthonormalizing `[I_r; sigma * Z_k]`
    with i.i.d. Gaussian Z_k in R^{(D-r) x r}: uses exact Bartlett decomposition when
    D - r >= P * r and direct Z^T Z otherwise.
    """
    d_perp = ambient_dim - rank
    m = perimeter * rank
    if d_perp <= 0 or sigma <= 0.0:
        return 1.0, 1.0, 0.0, 0.0, False, 0.0

    if d_perp >= m:
        R = np.zeros((m, m), dtype=np.float64)
        idx_tri = np.triu_indices(m, k=1)
        R[idx_tri] = rng.standard_normal(len(idx_tri[0]))
        dfs = np.arange(d_perp, d_perp - m, -1, dtype=np.float64)
        R[np.diag_indices(m)] = np.sqrt(rng.chisquare(dfs))
        G = R.T @ R
    else:
        Z = rng.standard_normal((d_perp, m))
        G = Z.T @ Z

    eye = np.eye(rank, dtype=np.float64)
    s2 = sigma * sigma
    L_inv: list[Array] = []
    for k in range(perimeter):
        sl = slice(k * rank, (k + 1) * rank)
        L = np.linalg.cholesky(eye + s2 * G[sl, sl])
        L_inv.append(np.linalg.solve(L, eye))

    H = np.eye(rank, dtype=np.float64)
    worst_rets: list[float] = []
    mean_lins: list[float] = []
    for k in range(perimeter):
        kn = (k + 1) % perimeter
        sl_a = slice(k * rank, (k + 1) * rank)
        sl_b = slice(kn * rank, (kn + 1) * rank)
        M = L_inv[k] @ (eye + s2 * G[sl_a, sl_b]) @ L_inv[kn].T
        u, sv, vt = np.linalg.svd(M, full_matrices=False)
        sv = np.clip(sv, 0.0, 1.0)
        T = u @ vt
        H = H @ T
        sq = sv * sv
        worst_rets.append(float(np.min(sq)))
        mean_lins.append(float(np.mean(sq)))

    det = float(np.linalg.det(H))
    rev = det < 0.0
    id_loss = float(1.0 - np.trace(H) / rank)
    frob_loss = float(np.linalg.norm(H - eye, ord="fro"))
    max_ang = None if rev else float(max(canonical_rotation_angles_deg(H), default=0.0))
    return float(min(worst_rets)), float(np.mean(mean_lins)), id_loss, frob_loss, rev, max_ang


def matched_flat_noise_null(
    *,
    rank: int,
    ambient_dim: int,
    perimeter: int,
    target_min_retention: float,
    sample_size: int = 1,
    replicates: int = 256,
    seed: int = 20261231,
) -> dict[str, Any]:
    """Flat-connection tangent-resampling noise null matched by (rank, D, perimeter, retention, N).

    Calibrates isotropic tangent noise scale sigma by deterministic bisection so that a flat
    constant-subspace loop of identical (rank, D, perimeter) reproduces `target_min_retention`,
    then draws `replicates` exact null loops (via Bartlett Wishart Gram identity) and bootstraps
    cohort means at `sample_size`.
    """
    if not (0.0 < target_min_retention < 1.0):
        target_clamped = float(np.clip(target_min_retention, 1e-4, 1.0 - 1e-7))
    else:
        target_clamped = float(target_min_retention)

    def _mean_min_ret(sigma: float, n_probe: int, probe_seed: int) -> float:
        rng_p = np.random.default_rng(probe_seed)
        vals = [_sample_flat_null_loop_stats(rank, ambient_dim, perimeter, sigma, rng_p)[0] for _ in range(n_probe)]
        return float(np.mean(vals))

    # Bracket and bisect sigma (retention decreases monotonically with sigma)
    lo, hi = 0.0, 0.01
    while _mean_min_ret(hi, 16, seed + 1) > target_clamped and hi < 100.0:
        hi *= 2.0
    for step in range(18):
        mid = 0.5 * (lo + hi)
        val = _mean_min_ret(mid, 24, seed + 100 + step)
        if val > target_clamped:
            lo = mid
        else:
            hi = mid
    sigma_cal = 0.5 * (lo + hi)

    rng = np.random.default_rng(seed + 10_000)
    per_loop_ret: list[float] = []
    per_loop_mean_lin: list[float] = []
    per_loop_id_loss: list[float] = []
    per_loop_frob: list[float] = []
    per_loop_max_ang: list[float] = []
    rev_count = 0

    for _ in range(replicates):
        mr, ml, idl, fl, rev, mang = _sample_flat_null_loop_stats(rank, ambient_dim, perimeter, sigma_cal, rng)
        per_loop_ret.append(mr)
        per_loop_mean_lin.append(ml)
        per_loop_id_loss.append(idl)
        per_loop_frob.append(fl)
        if rev:
            rev_count += 1
        elif mang is not None:
            per_loop_max_ang.append(mang)

    # Cohort-mean null distribution matched to sample_size via bootstrap over null loop draws
    n_eff = max(1, int(sample_size))
    arr_id = np.asarray(per_loop_id_loss, dtype=np.float64)
    arr_frob = np.asarray(per_loop_frob, dtype=np.float64)
    arr_ang = np.asarray(per_loop_max_ang, dtype=np.float64) if per_loop_max_ang else np.array([np.nan])

    boot_rng = np.random.default_rng(seed + 20_000)
    cohort_id = np.array([arr_id[boot_rng.integers(0, len(arr_id), size=n_eff)].mean() for _ in range(1000)])
    cohort_frob = np.array([arr_frob[boot_rng.integers(0, len(arr_frob), size=n_eff)].mean() for _ in range(1000)])

    return {
        "rank": int(rank),
        "ambient_dim": int(ambient_dim),
        "perimeter": int(perimeter),
        "sample_size": int(n_eff),
        "replicates": int(replicates),
        "target_min_retention": float(target_min_retention),
        "calibrated_noise_scale": float(sigma_cal),
        "achieved_mean_min_retention": float(np.mean(per_loop_ret)),
        "achieved_mean_edge_lineage": float(np.mean(per_loop_mean_lin)),
        "orientation_reversal_rate": float(rev_count / max(replicates, 1)),
        "per_loop_identity_loss": {
            "mean": float(np.mean(arr_id)),
            "std": float(np.std(arr_id, ddof=1)),
            "p50": float(np.quantile(arr_id, 0.50)),
            "p95": float(np.quantile(arr_id, 0.95)),
            "p99": float(np.quantile(arr_id, 0.99)),
        },
        "per_loop_frobenius_loss": {
            "mean": float(np.mean(arr_frob)),
            "std": float(np.std(arr_frob, ddof=1)),
            "p50": float(np.quantile(arr_frob, 0.50)),
            "p95": float(np.quantile(arr_frob, 0.95)),
            "p99": float(np.quantile(arr_frob, 0.99)),
        },
        "per_loop_max_angle_deg": (
            None
            if not per_loop_max_ang
            else {
                "mean": float(np.mean(arr_ang)),
                "std": float(np.std(arr_ang, ddof=1)) if len(arr_ang) > 1 else 0.0,
                "p50": float(np.quantile(arr_ang, 0.50)),
                "p95": float(np.quantile(arr_ang, 0.95)),
                "p99": float(np.quantile(arr_ang, 0.99)),
            }
        ),
        "cohort_mean_identity_loss": {
            "mean": float(np.mean(cohort_id)),
            "p95": float(np.quantile(cohort_id, 0.95)),
            "p99": float(np.quantile(cohort_id, 0.99)),
        },
        "cohort_mean_frobenius_loss": {
            "mean": float(np.mean(cohort_frob)),
            "p95": float(np.quantile(cohort_frob, 0.95)),
            "p99": float(np.quantile(cohort_frob, 0.99)),
        },
    }


# ---------------------------------------------------------------------------
# Synthetic Flat / Curved Fixtures (July Parity + Rank-4 / Rank-8 Extensions)
# ---------------------------------------------------------------------------

def _plane_gen(dim: int, i: int, j: int, scale: float = 1.0) -> Array:
    m = np.zeros((dim, dim), dtype=np.float64)
    m[i, j] = scale
    m[j, i] = -scale
    return m


def build_july_gr24_loop(mode: str, *, steps: int = 10, step_size: float = 0.1) -> tuple[Array, ...]:
    """Exact reproduction of July Gr(2,4) matched flat vs curved loop."""
    ctx = _plane_gen(4, 0, 2) + 0.7 * _plane_gen(4, 1, 3)
    if mode == "flat":
        trn = 0.7 * _plane_gen(4, 0, 2) - _plane_gen(4, 1, 3)
    elif mode == "curved":
        trn = 0.7 * _plane_gen(4, 0, 3) - _plane_gen(4, 1, 2)
    else:
        raise ValueError(mode)
    side = steps * step_size
    pts: list[tuple[float, float]] = [(i * step_size, 0.0) for i in range(steps + 1)]
    pts.extend((side, i * step_size) for i in range(1, steps + 1))
    pts.extend((i * step_size, side) for i in range(steps - 1, -1, -1))
    pts.extend((0.0, i * step_size) for i in range(steps - 1, 0, -1))
    base = np.eye(4, 2, dtype=np.float64)
    return tuple(expm(s * ctx + t * trn) @ base for s, t in pts)


def build_higher_rank_loop(
    mode: str,
    *,
    rank: int,
    ambient_dim: int | None = None,
    steps: int = 8,
    step_size: float = 0.1,
) -> tuple[Array, ...]:
    """Construct exact rank-r (r in {4, 8}, even) flat or curved direct-sum loops in Gr(r, D)."""
    if rank % 2 != 0 or rank < 2:
        raise ValueError("Even rank >= 2 required")
    n_blocks = rank // 2
    d_amb = ambient_dim if ambient_dim is not None else 2 * rank
    if d_amb < 2 * rank:
        raise ValueError("ambient_dim must be >= 2 * rank")

    block_loops = []
    for b in range(n_blocks):
        sub_mode = "flat" if mode == "flat" else ("curved" if b == 0 else "flat")
        # In curved mode, curve first half of blocks with distinct step scalings for non-degenerate angles
        if mode == "curved_multi":
            sub_mode = "curved"
            sc = step_size * (1.0 - 0.15 * b)
        else:
            sc = step_size
        block_loops.append(build_july_gr24_loop(sub_mode, steps=steps, step_size=sc))

    n_pts = len(block_loops[0])
    out: list[Array] = []
    for k in range(n_pts):
        F = np.zeros((d_amb, rank), dtype=np.float64)
        for b in range(n_blocks):
            F[4 * b : 4 * (b + 1), 2 * b : 2 * (b + 1)] = block_loops[b][k]
        out.append(F)
    return tuple(out)


def verify_july_synthetic_fixtures() -> dict[str, Any]:
    """Reproduce July synthetic flat/curved, perimeter-vs-area, gauge, reversal, reflection, and rank-4/8 controls."""
    flat_rec = loop_holonomy(build_july_gr24_loop("flat", steps=10, step_size=0.1))
    curv_rec = loop_holonomy(build_july_gr24_loop("curved", steps=10, step_size=0.1))

    # Perimeter vs Area scaling law (exact July parameters)
    steps_grid = (2, 4, 6, 8, 10, 12)
    perims, noise_vars, areas, curv_angles = [], [], [], []
    for st in steps_grid:
        fl = build_july_gr24_loop("flat", steps=st, step_size=0.02)
        phases = []
        for rep in range(128):
            rng = np.random.default_rng(20260711 + st * 100_000 + rep)
            samp = _resample_frames_tangent(fl, 0.0195, rng)
            h = loop_holonomy(samp).matrix
            if np.linalg.det(h) > 0:
                ang = math.degrees(math.atan2(h[1, 0] - h[0, 1], h[0, 0] + h[1, 1]))
                phases.append(ang)
        perims.append(4 * st)
        noise_vars.append(float(np.var(phases, ddof=1)))
        cv = loop_holonomy(build_july_gr24_loop("curved", steps=st, step_size=0.02))
        areas.append(float((st * 0.02) ** 2))
        curv_angles.append(float(cv.max_canonical_angle_deg))

    def _r2(x: Sequence[float], y: Sequence[float]) -> dict[str, float]:
        xa, ya = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
        c = np.polyfit(xa, ya, 1)
        pred = np.polyval(c, xa)
        r2 = 1.0 - float(np.sum((ya - pred) ** 2)) / max(float(np.sum((ya - ya.mean()) ** 2)), 1e-30)
        return {"slope": float(c[0]), "intercept": float(c[1]), "r2": float(r2)}

    # Gauge covariance, reversal, and reflection handling at rank 4 and rank 8
    higher_checks: dict[str, Any] = {}
    rng = np.random.default_rng(20261231)
    for r in (4, 8):
        fl_r = build_higher_rank_loop("flat", rank=r, ambient_dim=2 * r + 4, steps=8, step_size=0.1)
        cv_r = build_higher_rank_loop("curved_multi", rank=r, ambient_dim=2 * r + 4, steps=8, step_size=0.1)
        r_fl = loop_holonomy(fl_r)
        r_cv = loop_holonomy(cv_r)

        # Random O(r) gauges including reflections at every vertex
        gs = []
        reframed = []
        for f in cv_r:
            q, _ = np.linalg.qr(rng.standard_normal((r, r)))
            if rng.random() < 0.5:
                q[:, 0] *= -1.0
            gs.append(q)
            reframed.append(f @ q)
        r_gauge = loop_holonomy(reframed)
        gauge_err = float(np.linalg.norm(r_gauge.matrix - gs[0].T @ r_cv.matrix @ gs[0], ord=2))

        # Reversal test: H(C^-1) == H(C)^T
        rev_frames = (cv_r[0],) + tuple(reversed(cv_r[1:]))
        r_rev = loop_holonomy(rev_frames)
        rev_err = float(np.linalg.norm(r_rev.matrix - r_cv.matrix.T, ord=2))

        # Deliberate orientation-reversing Mobius-like cycle (det = -1) with large budget >= pi
        # 4-step half-turn with sign flip in plane 0 -> budget >= 180 deg, det = -1
        mobius_frames = []
        for k in range(4):
            th = (math.pi / 4.0) * k
            M = np.zeros((2 * r + 4, r), dtype=np.float64)
            M[0, 0] = math.cos(th)
            M[1, 0] = math.sin(th)
            for j in range(1, r):
                M[j + 1, j] = 1.0
            mobius_frames.append(M)
        # Wait: 4 steps of pi/4 closes at th=3*pi/4 -> closing step pi/4 gives total pi -> antipodal flip!
        # Use 5 steps of pi/5 so every edge has cos(pi/5)=0.809 > 0 and closing angle = pi/5 -> exact antipode!
        mobius_frames = []
        for k in range(5):
            th = (math.pi / 5.0) * k
            M = np.zeros((2 * r + 4, r), dtype=np.float64)
            M[0, 0] = math.cos(th)
            M[1, 0] = math.sin(th)
            for j in range(1, r):
                M[j + 1, j] = 1.0
            mobius_frames.append(M)
        r_mob = loop_holonomy(mobius_frames)

        higher_checks[f"rank_{r}"] = {
            "flat_max_angle_deg": r_fl.max_canonical_angle_deg,
            "flat_identity_loss": r_fl.identity_loss,
            "curved_canonical_angles_deg": list(r_cv.canonical_angles_deg or ()),
            "curved_identity_loss": r_cv.identity_loss,
            "curved_min_retention": r_cv.min_edge_retention,
            "gauge_covariance_error": gauge_err,
            "reversal_error": rev_err,
            "mobius_det": r_mob.determinant,
            "mobius_orientation_reversing": r_mob.orientation_reversing,
            "mobius_liveness_status": r_mob.orientation_liveness_status,
            "mobius_canonical_angles_suppressed": r_mob.canonical_angles_deg is None,
        }

    return {
        "july_gr24_matched": {
            "flat_min_retention": flat_rec.min_edge_retention,
            "curved_min_retention": curv_rec.min_edge_retention,
            "retention_match_abs_err": abs(flat_rec.min_edge_retention - curv_rec.min_edge_retention),
            "flat_angle_deg": flat_rec.max_canonical_angle_deg,
            "curved_angle_deg": curv_rec.max_canonical_angle_deg,
            "curved_signed_return": float(np.trace(curv_rec.matrix) / 2.0),
            "expected_july_min_ret": 0.9900332889206206,
            "expected_july_curved_deg": 62.1727167978,
            "expected_july_signed_return": 0.466809,
        },
        "perimeter_vs_area": {
            "curved_angle_vs_area": _r2(areas, curv_angles),
            "flat_noise_var_vs_perimeter": _r2(perims, noise_vars),
        },
        "higher_rank_controls": higher_checks,
    }
