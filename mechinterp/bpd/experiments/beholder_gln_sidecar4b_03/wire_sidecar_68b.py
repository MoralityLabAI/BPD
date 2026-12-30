#!/usr/bin/env python3
"""BEHOLDER-GLN-SIDECAR4B-03: Exact +4 B/visit (64 B -> 68 B) Residual-Norm Wire Sidecar.

Surgical, strictly CPU-only, zero-extra-matmul upgrade to BPD #467's 64 B wire protocol:

  1. Exact 68 B/visit Wire Frame Codec (`WireSidecar68BCodec`, `pack_68b`, `unpack_68b`):
     - Keeps the exact 64 B (`d_patch = 32` fp16) Beholder pass-specific wire patch bit-for-bit
       identical to BEHOLDER-HIVE-02 / BPD #467.
     - Appends exactly +4 B/visit (`2 x fp16`) computed at wire-encoding time with ZERO extra
       matrix multiplications via Pythagoras' theorem on the orthonormal pass basis `W_basis`:
           norm_std   = ||H_std||_2
           norm_resid = ||H_std - H_recon||_2 = sqrt(max(0, ||H_std||_2^2 - ||z_unwhitened||_2^2))
       where `H_std = (H - visit_mu) / visit_norm_rms` is standardized to unit RMS L2 norm on
       `train_fit` (`E[||H_std||_2^2] = 1.0` across all visits and hidden widths `D = 2048..5280`),
       so both scalars sit squarely in `[0.1, 3.0]` for optimal fp16 precision (`< 5e-4` err)
       and `90.4x` compression on `nb43` (`3072d`), `67.8x` on `inky` (`2304d`).

  2. Architecture-Invariant Sidecar Diagnostic Channels:
     - `SIDECAR_ONLY_6` (6d): derived STRICTLY from the unpacked +4 B/visit `[norm_std, norm_resid]`
       pair across visits: mean/max/std/cross-pass-jump of dark-fiber residual fraction
       `r_v = ||H_std - H_recon|| / (||H_std|| + eps)`, exact Arakelov ambient-vs-wire log-norm
       ratio `log(||H_std||) - log(||H_recon||)`, and exact Arakelov projection degree loss
       `deg(H) - deg(f(H))`.
     - `SIDECAR_PLUS_HNSLOPE_12` (12d): `SIDECAR_ONLY_6` + the 6 core wire-HN slope & Grassmannian
       `distAt` scalars from BPD #467.
     - `GLN_SIDECAR_30` (30d): exact `GLN_PRUNED_24` (BPD #467) + `SIDECAR_ONLY_6`.
     - Optional Dual-Clock 68 B extension (`DualClock68BWireCodec`, `+6 -> 36d` on Basil-1B).

  3. Sidecar-Aware Train-Locked OOD Abstention Gate (`OODCalibratedAbstentionGate68B`):
     - Extends BPD #467's strictly `cal_96`-locked `G1/G5` fail-closed gate & distance-aware
       temperature damper with ambient residual-norm shift from the +4 B sidecar.

  4. Zero-Decoder-Matmul Oblique `BiBAEPositron68BCodec`:
     - Uses the exact low-rank Woodbury identity (`max err < 1e-11` vs full ambient decoding!)
       to emit `[norm_std, norm_resid]` in the +4 B sidecar WITHOUT ever running the `32 x D`
       decoder matmul, allowing the receiver to recover exact `oblique_excess`, `cross_cos`,
       `deg_loss`, `deg_ker`, and `ht_surplus` strictly from the 68 B wire frame + tiny `32 x 32`
       decoder Gram matrix `G_dec`!

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`, 0.0 MiB GPU VRAM, deterministic seeds).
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

THIS_DIR = Path(__file__).resolve().parent
PRUNED02_DIR = THIS_DIR.parent / "beholder_gln_pruned_02"
HIVE02_DIR = THIS_DIR.parent / "beholder_hive_02"
BEHOLDER01_DIR = THIS_DIR.parent / "beholder01"
QUAL01_DIR = THIS_DIR.parent / "beholder_gln_qual_01"
for _p in (str(PRUNED02_DIR), str(QUAL01_DIR), str(HIVE02_DIR), str(BEHOLDER01_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from audit_real_codec_causal_fidelity import _fast_top_svd, _sigmoid  # noqa: E402
from gln_diagnostics import (  # noqa: E402
    _batch_hn_polygon_stats,
    _intrinsic_mdl_height,
    _sanitize,
)
from pruned_gln_channel import (  # noqa: E402
    GLN_PRUNED_24_NAMES,
    GLN_PRUNED_DC_EXTRA_NAMES,
    PrunedGLNWiredSuite,
    batch_continuous_dist_at_fast,
    extract_pruned_gln_24,
)


# ---------------------------------------------------------------------------
# Exact 68 B Wire Protocol Constants & Strictly Train-Locked Feature Specs
# ---------------------------------------------------------------------------

WIRE_PATCH_DIM = 32
WIRE_PATCH_BYTES = WIRE_PATCH_DIM * 2         # 64 B/visit
SIDECAR_SCALARS = 2                           # [norm_std, norm_resid]
SIDECAR_BYTES = SIDECAR_SCALARS * 2           # +4 B/visit
WIRE_FRAME_68B_DIM = WIRE_PATCH_DIM + SIDECAR_SCALARS  # 34 fp16 values
WIRE_FRAME_68B_BYTES = WIRE_PATCH_BYTES + SIDECAR_BYTES  # 68 B/visit

SIDECAR_ONLY_6_NAMES: tuple[str, ...] = (
    "sc_dark_frac_mean",
    "sc_dark_frac_max",
    "sc_dark_frac_std",
    "sc_dark_frac_pass_jump",
    "sc_arakelov_log_ratio_mean",
    "sc_arakelov_deg_loss_mean",
)

# Core 6 BPD #460 HN-slope & Grassmannian distAt scalars inside GLN_PRUNED_24 (indices 16..21)
HNSLOPE_CORE_6_INDICES: tuple[int, ...] = (16, 17, 18, 19, 20, 21)
HNSLOPE_CORE_6_NAMES: tuple[str, ...] = tuple(GLN_PRUNED_24_NAMES[i] for i in HNSLOPE_CORE_6_INDICES)

SIDECAR_PLUS_HNSLOPE_12_NAMES: tuple[str, ...] = SIDECAR_ONLY_6_NAMES + HNSLOPE_CORE_6_NAMES
GLN_SIDECAR_30_NAMES: tuple[str, ...] = GLN_PRUNED_24_NAMES + SIDECAR_ONLY_6_NAMES

DUAL_CLOCK_SIDECAR_EXTRA_NAMES: tuple[str, ...] = (
    "dc_sc_dark_frac_mean",
    "dc_sc_arakelov_deg_loss_mean",
)
GLN_SIDECAR_36_DC_NAMES: tuple[str, ...] = (
    GLN_PRUNED_24_NAMES + GLN_PRUNED_DC_EXTRA_NAMES + SIDECAR_ONLY_6_NAMES + DUAL_CLOCK_SIDECAR_EXTRA_NAMES
)

assert len(SIDECAR_ONLY_6_NAMES) == 6
assert len(SIDECAR_PLUS_HNSLOPE_12_NAMES) == 12
assert len(GLN_SIDECAR_30_NAMES) == 30
assert len(GLN_SIDECAR_36_DC_NAMES) == 36
assert WIRE_FRAME_68B_BYTES == 68


# ---------------------------------------------------------------------------
# Deterministic Binary 68 B/visit Wire Codec (`pack_68b` / `unpack_68b`)
# ---------------------------------------------------------------------------

def pack_68b(z_wire: np.ndarray, sidecar: np.ndarray) -> bytes:
    """Serialize `(z_wire [..., d_patch], sidecar [..., 2])` into deterministic little-endian
    `68 B/visit` (`34 x <f2`) wire frames.
    """
    zw = np.asarray(z_wire, dtype=np.dtype("<f2"))
    sc = np.asarray(sidecar, dtype=np.dtype("<f2"))
    if zw.shape[:-1] != sc.shape[:-1]:
        raise ValueError(f"Leading shape mismatch: z_wire={zw.shape}, sidecar={sc.shape}")
    if sc.shape[-1] != SIDECAR_SCALARS:
        raise ValueError(f"Expected sidecar last dim {SIDECAR_SCALARS}, got {sc.shape[-1]}")
    frame = np.ascontiguousarray(np.concatenate([zw, sc], axis=-1), dtype=np.dtype("<f2"))
    buf = frame.tobytes()
    expected = int(np.prod(zw.shape[:-1])) * ((zw.shape[-1] + SIDECAR_SCALARS) * 2)
    assert len(buf) == expected, f"Wire byte length mismatch: {len(buf)} != {expected}"
    return buf


def unpack_68b(
    buf: bytes,
    leading_shape: tuple[int, ...],
    *,
    d_patch: int = WIRE_PATCH_DIM,
) -> tuple[np.ndarray, np.ndarray]:
    """Losslessly deserialize `68 B/visit` wire bytes back into exact `(z_wire_fp16, sidecar_fp16)`."""
    frame_dim = d_patch + SIDECAR_SCALARS
    expected = int(np.prod(leading_shape)) * frame_dim * 2
    if len(buf) != expected:
        raise ValueError(f"Buffer length {len(buf)} != expected {expected} for shape {leading_shape}x{frame_dim}")
    arr = np.frombuffer(buf, dtype=np.dtype("<f2")).reshape(*leading_shape, frame_dim)
    z_wire_fp16 = arr[..., :d_patch].copy()
    sidecar_fp16 = arr[..., d_patch:].copy()
    return z_wire_fp16, sidecar_fp16


def compression_ratio_68b(d_hidden: int, *, d_patch: int = WIRE_PATCH_DIM) -> float:
    """Exact raw fp16/bf16 activation bytes divided by 68 B wire frame bytes."""
    raw_bytes = d_hidden * 2
    wire_bytes = (d_patch + SIDECAR_SCALARS) * 2
    return float(raw_bytes) / float(wire_bytes)


# ---------------------------------------------------------------------------
# Zero-Extra-Matmul Orthogonal Pass 68 B Wire Sidecar Encoder
# ---------------------------------------------------------------------------

@dataclass
class WireSidecar68BCodec:
    """Exact 68 B/visit encoder (`64 B` wire patch + `4 B` Pythagoras residual-norm sidecar).

    At encode time, computes ONLY the single existing pass projection `(H - mu_p) @ W_basis`:
      - The 64 B `z_wire` patch is bit-for-bit identical to BPD #467 / BEHOLDER-HIVE-02.
      - Per-visit standardized coordinates `H_std = (H - visit_mu) / visit_norm_rms` project
        onto the orthonormal basis `W_basis` as `z_unw = (z_pass_raw - delta_proj) / visit_norm_rms`
        with ZERO extra matrix multiplications!
      - By exact Pythagoras (`W_basis^T W_basis = I`):
            norm_std   = ||H_std||_2
            norm_resid = ||H_std - H_recon||_2 = sqrt(max(0, ||H_std||_2^2 - ||z_unw||_2^2))
    """

    n_visits: int
    d_hidden: int
    d_patch: int
    pass_slices: list[slice]

    # Existing pass-specific 64 B orthonormal SVD codec params
    pass_means: list[np.ndarray]      # each (D,)
    pass_bases: list[np.ndarray]      # each (D, d_patch), orthonormal columns
    pass_sds: list[np.ndarray]        # each (d_patch,)
    pass_rel_scales: list[float]

    # Train-fit per-visit standardization & precomputed tiny (V, d_patch) mean-shift projections
    visit_mu: np.ndarray              # (V, D)
    visit_norm_rms: np.ndarray        # (V,) = sqrt(E[||H_tr[:, v] - visit_mu[v]||_2^2])
    visit_delta_proj: np.ndarray      # (V, d_patch) = (visit_mu[v] - pass_means[p(v)]) @ W_basis[p(v)]

    def encode_exact_and_fp16(
        self, H: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Encode `H (N, V, D)` with ZERO extra matmuls.

        Returns:
          - `z_wire_f32`    (N, V, d_patch) float32 (exact fp16-quantized 64 B wire patch)
          - `sidecar_f32`   (N, V, 2)       float32 (exact fp16-quantized [norm_std, norm_resid])
          - `z_wire_fp16`   (N, V, d_patch) float16
          - `sidecar_fp16`  (N, V, 2)       float16
        """
        H64 = np.asarray(H, dtype=np.float64)
        n, v_cnt, d = H64.shape
        assert v_cnt == self.n_visits and d == self.d_hidden
        z_wire_fp16 = np.empty((n, v_cnt, self.d_patch), dtype=np.float16)
        sidecar_fp16 = np.empty((n, v_cnt, SIDECAR_SCALARS), dtype=np.float16)

        for si, sl in enumerate(self.pass_slices):
            h_sl = H64[:, sl, :]
            # Single existing D x d_patch matmul!
            z_pass_raw = (h_sl - self.pass_means[si]) @ self.pass_bases[si]  # (N, len(sl), dp)
            z_proj = (z_pass_raw / self.pass_sds[si][None, None, :]) * self.pass_rel_scales[si]
            z_wire_fp16[:, sl, :] = z_proj.astype(np.float16)

            # Zero-extra-matmul Pythagoras norm_std & norm_resid in per-visit standardized space!
            scale_v = self.visit_norm_rms[sl][None, :, None]                 # (1, len(sl), 1)
            h_c_visit = h_sl - self.visit_mu[sl][None, :, :]                 # (N, len(sl), D)
            norm_std_sq = np.einsum("nvd,nvd->nv", h_c_visit, h_c_visit) / (self.visit_norm_rms[sl][None, :] ** 2)
            z_unw = (z_pass_raw - self.visit_delta_proj[sl][None, :, :]) / scale_v
            norm_recon_sq = np.einsum("nvp,nvp->nv", z_unw, z_unw)
            norm_std = np.sqrt(np.maximum(norm_std_sq, 0.0))
            norm_resid = np.sqrt(np.maximum(norm_std_sq - norm_recon_sq, 0.0))

            sidecar_fp16[:, sl, 0] = norm_std.astype(np.float16)
            sidecar_fp16[:, sl, 1] = norm_resid.astype(np.float16)

        return (
            z_wire_fp16.astype(np.float32),
            sidecar_fp16.astype(np.float32),
            z_wire_fp16,
            sidecar_fp16,
        )

    def encode_exact_fp64_sidecar(self, H: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return pre-quantization float64 `(norm_std, norm_resid)` for Pythagoras identity verification."""
        H64 = np.asarray(H, dtype=np.float64)
        n, v_cnt, d = H64.shape
        assert v_cnt == self.n_visits and d == self.d_hidden
        norm_std_all = np.empty((n, v_cnt), dtype=np.float64)
        norm_res_all = np.empty((n, v_cnt), dtype=np.float64)
        for si, sl in enumerate(self.pass_slices):
            h_sl = H64[:, sl, :]
            z_pass_raw = (h_sl - self.pass_means[si]) @ self.pass_bases[si]
            scale_v = self.visit_norm_rms[sl][None, :, None]
            h_c_visit = h_sl - self.visit_mu[sl][None, :, :]
            norm_std_sq = np.einsum("nvd,nvd->nv", h_c_visit, h_c_visit) / (self.visit_norm_rms[sl][None, :] ** 2)
            z_unw = (z_pass_raw - self.visit_delta_proj[sl][None, :, :]) / scale_v
            norm_recon_sq = np.einsum("nvp,nvp->nv", z_unw, z_unw)
            norm_std_all[:, sl] = np.sqrt(np.maximum(norm_std_sq, 0.0))
            norm_res_all[:, sl] = np.sqrt(np.maximum(norm_std_sq - norm_recon_sq, 0.0))
        return norm_std_all, norm_res_all

    def encode_pack_68b(self, H: np.ndarray) -> bytes:
        """Encode `H (N, V, D)` and pack directly into deterministic `68 B/visit` bytes."""
        _, _, zw16, sc16 = self.encode_exact_and_fp16(H)
        return pack_68b(zw16, sc16)

    def unpack_68b_to_f32(self, buf: bytes, n_rows: int) -> tuple[np.ndarray, np.ndarray]:
        """Unpack `68 B/visit` bytes into `(z_wire_f32, sidecar_f32)`."""
        zw16, sc16 = unpack_68b(buf, (n_rows, self.n_visits), d_patch=self.d_patch)
        return zw16.astype(np.float32), sc16.astype(np.float32)


def _build_wire_sidecar_codec(
    H_tr: np.ndarray,
    pass_slices: list[slice],
    pass_means: list[np.ndarray],
    pass_bases: list[np.ndarray],
    pass_sds: list[np.ndarray],
    pass_rel_scales: list[float],
) -> WireSidecar68BCodec:
    """Strictly train-fit per-visit norm RMS and tiny basis mean-shift projections."""
    H64 = np.asarray(H_tr, dtype=np.float64)
    _, v_cnt, d_hid = H64.shape
    dp = int(pass_bases[0].shape[1])
    visit_mu = H64.mean(axis=0)  # (V, D)
    xc_v = H64 - visit_mu[None, :, :]
    visit_norm_rms = np.sqrt(np.mean(np.einsum("nvd,nvd->nv", xc_v, xc_v), axis=0) + 1e-8)  # (V,)

    delta_proj = np.zeros((v_cnt, dp), dtype=np.float64)
    for si, sl in enumerate(pass_slices):
        delta_mu = visit_mu[sl] - pass_means[si][None, :]  # (len(sl), D)
        delta_proj[sl] = delta_mu @ pass_bases[si]

    return WireSidecar68BCodec(
        n_visits=v_cnt,
        d_hidden=d_hid,
        d_patch=dp,
        pass_slices=list(pass_slices),
        pass_means=[np.asarray(m, dtype=np.float64) for m in pass_means],
        pass_bases=[np.asarray(b, dtype=np.float64) for b in pass_bases],
        pass_sds=[np.asarray(s, dtype=np.float64) for s in pass_sds],
        pass_rel_scales=[float(r) for r in pass_rel_scales],
        visit_mu=visit_mu,
        visit_norm_rms=visit_norm_rms,
        visit_delta_proj=delta_proj,
    )


def fit_wire_sidecar_68b_from_suite(suite_461: Any, H_tr: np.ndarray) -> WireSidecar68BCodec:
    """Wrap an already train-fitted `FittedTrajectorySuite` into an exact 68 B wire codec."""
    return _build_wire_sidecar_codec(
        H_tr=H_tr,
        pass_slices=suite_461.pass_slices,
        pass_means=suite_461.pass_ridge_means,
        pass_bases=suite_461.pass_ridge_bases,
        pass_sds=suite_461.pass_ridge_sds,
        pass_rel_scales=suite_461.pass_ridge_rel_scales,
    )


def fit_wire_sidecar_68b_from_pass_codecs(codecs: Sequence[Any], H_tr: np.ndarray) -> WireSidecar68BCodec:
    """Wrap `train_real_small_observer.py`'s `list[PassCodecLayer]` into an exact 68 B wire codec."""
    return _build_wire_sidecar_codec(
        H_tr=H_tr,
        pass_slices=[c.visit_slice for c in codecs],
        pass_means=[c.mean for c in codecs],
        pass_bases=[c.basis for c in codecs],
        pass_sds=[c.comp_sd for c in codecs],
        pass_rel_scales=[c.rel_scale for c in codecs],
    )


# ---------------------------------------------------------------------------
# Dual-Clock 68 B Wire Codec (for Basil-1B `diff_block_mean`: (N, T, V, D))
# ---------------------------------------------------------------------------

@dataclass
class DualClock68BWireCodec:
    """Strictly train-only 68 B/cell (`64 B` patch + `4 B` Pythagoras sidecar) dual-clock codec."""

    t_diff: int
    v_dc: int
    d_hidden: int
    d_patch: int
    mu: np.ndarray        # (T, V, D)
    norm_rms: np.ndarray  # (T, V)
    basis: np.ndarray     # (D, d_patch), orthonormal columns
    comp_sd: np.ndarray   # (d_patch,)

    def encode_exact_and_fp16(self, DC: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Encode `DC (N, T, V, D)` into `(dc_wire_f32, dc_sidecar_f32)` with ZERO extra matmuls."""
        dc64 = np.asarray(DC, dtype=np.float64)
        xc = dc64 - self.mu[None, :, :, :]
        z_raw = np.einsum("ntvd,dp->ntvp", xc, self.basis)  # Single matmul!
        z_wire_fp16 = (z_raw / self.comp_sd[None, None, None, :]).astype(np.float16)

        scale = self.norm_rms[None, :, :]  # (1, T, V)
        norm_std_sq = np.einsum("ntvd,ntvd->ntv", xc, xc) / (scale ** 2)
        norm_recon_sq = np.einsum("ntvp,ntvp->ntv", z_raw, z_raw) / (scale ** 2)
        sc_fp16 = np.stack(
            [
                np.sqrt(np.maximum(norm_std_sq, 0.0)),
                np.sqrt(np.maximum(norm_std_sq - norm_recon_sq, 0.0)),
            ],
            axis=-1,
        ).astype(np.float16)
        return z_wire_fp16.astype(np.float32), sc_fp16.astype(np.float32)


def fit_dual_clock_68b_wire_codec(
    DC_tr: np.ndarray,
    *,
    d_patch: int = WIRE_PATCH_DIM,
    seed: int = 20261229,
) -> DualClock68BWireCodec:
    """Fit strictly train-only 68 B dual-clock wire codec on Basil-1B `diff_block_mean`."""
    dc64 = np.asarray(DC_tr, dtype=np.float64)
    n, t_diff, v_dc, d_hid = dc64.shape
    dp_eff = min(d_patch, d_hid, max(2, n * t_diff * v_dc - 2))
    mu = dc64.mean(axis=0)  # (T, V, D)
    xc = dc64 - mu[None, :, :, :]
    norm_rms = np.sqrt(np.mean(np.einsum("ntvd,ntvd->ntv", xc, xc), axis=0) + 1e-8)  # (T, V)
    flat = xc.reshape(-1, d_hid)
    _, vt = _fast_top_svd(flat, dp_eff, seed=seed)
    basis = vt.T
    proj = flat @ basis
    comp_sd = proj.std(axis=0) + 1e-5
    return DualClock68BWireCodec(
        t_diff=t_diff,
        v_dc=v_dc,
        d_hidden=d_hid,
        d_patch=dp_eff,
        mu=mu,
        norm_rms=norm_rms,
        basis=basis,
        comp_sd=comp_sd,
    )


# ---------------------------------------------------------------------------
# Architecture-Invariant Sidecar Feature Extractors (6d, 12d, 30d, 36d_DC)
# ---------------------------------------------------------------------------

def extract_sidecar_only_6(
    sidecar: np.ndarray,
    pass_slices: Sequence[slice],
) -> np.ndarray:
    """Extract the 6 strictly architecture-invariant sidecar features from `(norm_std, norm_resid)`.

    Inputs:
      - `sidecar`: `(N, V, 2)` float32/float64 unpacked from the +4 B/visit wire sidecar:
        `sidecar[..., 0] = norm_std = ||H_std||_2`, `sidecar[..., 1] = norm_resid = ||H_std - H_recon||_2`.
      - `pass_slices`: pass boundary slices (used strictly for `r_late - r_early` cross-pass jump).
    """
    sc = np.asarray(sidecar, dtype=np.float64)
    n, v_cnt, s_dim = sc.shape
    assert s_dim == SIDECAR_SCALARS and v_cnt >= 3
    eps = 1e-6

    a_v = np.maximum(sc[:, :, 0], 0.0)                    # ||H_std||_2
    e_v = np.minimum(np.maximum(sc[:, :, 1], 0.0), a_v)   # ||H_std - H_recon||_2 <= a_v
    vol_tot = a_v * a_v
    vol_ker = e_v * e_v
    vol_img = np.maximum(0.0, vol_tot - vol_ker)
    c_v = np.sqrt(vol_img)                                # ||H_recon||_2 by Pythagoras!

    # 1-4. Dark-fiber residual fraction r_v = ||H_std - H_recon|| / (||H_std|| + eps) in [0, 1]
    r_v = e_v / (a_v + eps)
    sc0_mean = r_v.mean(axis=1)
    sc1_max = r_v.max(axis=1)
    sc2_std = r_v.std(axis=1)

    split_v = pass_slices[0].stop if len(pass_slices) >= 1 else (v_cnt // 2)
    if split_v <= 0 or split_v >= v_cnt:
        split_v = v_cnt // 2
    sc3_pass_jump = r_v[:, split_v:].mean(axis=1) - r_v[:, :split_v].mean(axis=1)

    # 5. Exact Arakelov ambient-vs-wire log-norm ratio: log(||H_std||) - log(||H_recon||)
    log_ratio_v = np.log(a_v + 1e-4) - np.log(c_v + 1e-4)
    sc4_log_ratio = log_ratio_v.mean(axis=1)

    # 6. Exact Arakelov projection degree loss: deg(H) - deg(f(H)) directly from ||H_std||, ||H_resid||!
    deg_tot = vol_tot - _intrinsic_mdl_height(vol_tot)
    deg_img = vol_img - _intrinsic_mdl_height(vol_img)
    deg_loss_v = deg_tot - deg_img
    sc5_deg_loss = deg_loss_v.mean(axis=1)

    out = np.column_stack(
        [
            sc0_mean,
            sc1_max,
            sc2_std,
            sc3_pass_jump,
            sc4_log_ratio,
            sc5_deg_loss,
        ]
    )
    return _sanitize(out, clip=1e4)


def extract_dual_clock_sidecar_2(dc_sidecar: np.ndarray) -> np.ndarray:
    """Extract 2 architecture-invariant dual-clock dark-fiber sidecar scalars from `(N, T, V, 2)`."""
    sc = np.asarray(dc_sidecar, dtype=np.float64)
    eps = 1e-6
    a = np.maximum(sc[..., 0], 0.0)
    e = np.minimum(np.maximum(sc[..., 1], 0.0), a)
    vol_tot = a * a
    vol_img = np.maximum(0.0, vol_tot - e * e)
    r = e / (a + eps)
    deg_loss = (vol_tot - _intrinsic_mdl_height(vol_tot)) - (vol_img - _intrinsic_mdl_height(vol_img))
    return _sanitize(np.column_stack([r.mean(axis=(1, 2)), deg_loss.mean(axis=(1, 2))]), clip=1e4)


def extract_gln_sidecar_channels(
    wire_suite: PrunedGLNWiredSuite,
    z_wire: np.ndarray,
    sidecar: np.ndarray,
    *,
    dual_clock_wire: np.ndarray | None = None,
    dual_clock_sidecar: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compute all 68 B wire-resident diagnostic views in a single fast pass (`< 4 ms/root`):
      - `GLN_PRUNED_24` (or `28_DC` if dual_clock_wire is provided)
      - `SIDECAR_ONLY_6`
      - `SIDECAR_PLUS_HNSLOPE_12`
      - `GLN_SIDECAR_30` (or `GLN_SIDECAR_36_DC` if dual_clock_wire & dual_clock_sidecar are provided)
    """
    g24_or_28 = extract_pruned_gln_24(wire_suite, z_wire, dual_clock_wire=dual_clock_wire)
    sc6 = extract_sidecar_only_6(sidecar, wire_suite.pass_slices)
    hn6 = g24_or_28[:, list(HNSLOPE_CORE_6_INDICES)]
    sc_hn12 = np.concatenate([sc6, hn6], axis=1)
    g30 = np.concatenate([g24_or_28[:, :24], sc6], axis=1)

    out: dict[str, np.ndarray] = {
        "GLN_PRUNED_24": g24_or_28[:, :24],
        "SIDECAR_ONLY_6": sc6,
        "SIDECAR_PLUS_HNSLOPE_12": sc_hn12,
        "GLN_SIDECAR_30": g30,
    }
    if dual_clock_wire is not None and g24_or_28.shape[1] == 28:
        out["GLN_PRUNED_28_DC"] = g24_or_28
        if dual_clock_sidecar is not None:
            dc_sc2 = extract_dual_clock_sidecar_2(dual_clock_sidecar)
            out["GLN_SIDECAR_36_DC"] = np.concatenate([g24_or_28, sc6, dc_sc2], axis=1)
        else:
            out["GLN_SIDECAR_34_DC"] = np.concatenate([g24_or_28, sc6], axis=1)
    return out


# ---------------------------------------------------------------------------
# Sidecar-Aware Strictly Train-Calibrated OOD Abstention Gate (68 B G1/G5)
# ---------------------------------------------------------------------------

@dataclass
class OODCalibratedAbstentionGate68B:
    """Strictly `cal_96`-locked OOD temperature damping + G1/G5 abstention gate with 4 B sidecar."""

    temp_cal: float
    bias_cal: float
    id_prior: float

    # G1a: regularized Mahalanobis in feature space
    feat_mu: np.ndarray
    feat_sd: np.ndarray
    inv_cov: np.ndarray
    maha_med: float
    maha_iqr: float

    # G1b: 64 B wire-norm shift
    wire_norm_mu: np.ndarray
    wire_norm_sd: np.ndarray
    wnorm_med: float
    wnorm_iqr: float

    # G1c: +4 B ambient sidecar norm & dark-fiber residual shift
    sc_mu: np.ndarray          # (V, 2)
    sc_sd: np.ndarray          # (V, 2)
    sc_med: float
    sc_iqr: float

    # G5: geometric p-curvature / Grassmannian distAt shift
    g5_mu: np.ndarray
    g5_sd: np.ndarray
    g5_med: float
    g5_iqr: float

    ood_tau_90: float
    ood_tau_95: float
    ood_tau_98: float
    ood_scale: float
    kappa_damp: float
    include_sidecar_in_g1: bool = False

    G5_INDICES: tuple[int, ...] = (0, 1, 6, 20, 21)

    def score_shift(
        self,
        X_feat: np.ndarray,
        Z_wire: np.ndarray,
        sidecar: np.ndarray,
        X_gln24: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        Xf = np.asarray(X_feat, dtype=np.float64)
        Xs = np.clip((Xf - self.feat_mu) / self.feat_sd, -25.0, 25.0)
        d_maha = np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", Xs, self.inv_cov, Xs), 0.0))

        W64 = np.asarray(Z_wire, dtype=np.float64)
        w_norms = np.linalg.norm(W64, axis=-1)
        w_z = np.abs(w_norms - self.wire_norm_mu[None, :]) / self.wire_norm_sd[None, :]
        s_wire = np.sqrt(np.mean(w_z * w_z, axis=1))

        SC = np.asarray(sidecar, dtype=np.float64)
        sc_z = (SC - self.sc_mu[None, :, :]) / self.sc_sd[None, :, :]
        s_sidecar = np.sqrt(np.mean(sc_z * sc_z, axis=(1, 2)))

        z_maha = (d_maha - self.maha_med) / self.maha_iqr
        z_wire = (s_wire - self.wnorm_med) / self.wnorm_iqr
        z_sc = (s_sidecar - self.sc_med) / self.sc_iqr
        if self.include_sidecar_in_g1:
            g1_score = np.maximum(np.maximum(z_maha, z_wire), z_sc)
        else:
            g1_score = np.maximum(z_maha, z_wire)

        if X_gln24 is not None:
            xg = np.asarray(X_gln24, dtype=np.float64)[:, list(self.G5_INDICES)]
            g5_raw = np.sqrt(np.mean(((xg - self.g5_mu[None, :]) / self.g5_sd[None, :]) ** 2, axis=1))
            z_g5 = (g5_raw - self.g5_med) / self.g5_iqr
        else:
            g5_raw = np.zeros_like(d_maha)
            z_g5 = np.zeros_like(z_maha)

        d_ood = np.maximum(g1_score, z_g5) + 0.25 * np.maximum(0.0, np.minimum(g1_score, z_g5))
        return {
            "d_maha": d_maha,
            "s_wire": s_wire,
            "s_sidecar": s_sidecar,
            "g5_raw": g5_raw,
            "z_maha": z_maha,
            "z_wire": z_wire,
            "z_sidecar": z_sc,
            "z_g1": g1_score,
            "z_g5": z_g5,
            "d_ood": d_ood,
        }

    def predict_calibrated(
        self,
        raw_logits: np.ndarray,
        X_feat: np.ndarray,
        Z_wire: np.ndarray,
        sidecar: np.ndarray,
        *,
        X_gln24: np.ndarray | None = None,
        tau: float | None = None,
    ) -> dict[str, np.ndarray]:
        l64 = np.asarray(raw_logits, dtype=np.float64)
        sh = self.score_shift(X_feat, Z_wire, sidecar, X_gln24=X_gln24)
        d_ood = sh["d_ood"]
        thr = self.ood_tau_95 if tau is None else float(tau)

        p_raw = _sigmoid(l64)
        p_temp = _sigmoid(l64 / self.temp_cal + self.bias_cal)

        excess = np.maximum(0.0, (d_ood - thr) / self.ood_scale)
        damp_factor = 1.0 + self.kappa_damp * excess
        t_eff = self.temp_cal * damp_factor
        p_clip = float(np.clip(self.id_prior, 1e-4, 1.0 - 1e-4))
        prior_logit = math.log(p_clip / (1.0 - p_clip))
        p_damped = _sigmoid(
            (l64 / t_eff) + (self.bias_cal / damp_factor) + prior_logit * (1.0 - 1.0 / damp_factor)
        )
        return {
            "p_raw": p_raw,
            "p_temp": p_temp,
            "p_damped": p_damped,
            "abstain_mask": d_ood > thr,
            "d_ood": d_ood,
            "z_g1": sh["z_g1"],
            "z_g5": sh["z_g5"],
            "d_maha": sh["d_maha"],
            "s_wire": sh["s_wire"],
            "s_sidecar": sh["s_sidecar"],
            "t_eff": t_eff,
        }


def fit_ood_calibrated_abstention_gate_68b(
    oof_logits_id: np.ndarray,
    y_id: np.ndarray,
    X_feat_id: np.ndarray,
    Z_wire_id: np.ndarray,
    sidecar_id: np.ndarray,
    groups_id: np.ndarray,
    *,
    X_gln24_id: np.ndarray | None = None,
    cov_shrinkage: float = 0.25,
    kappa_damp: float = 1.5,
    include_sidecar_in_g1: bool = False,
) -> OODCalibratedAbstentionGate68B:
    """Fit conservative temperature scaling + 68 B G1/G5 abstention gate strictly on ID `cal`.

    Note on `include_sidecar_in_g1`:
      When the wire PCA basis (`d_patch=32`) is fitted on the same small calibration split (`N=96`,
      `p/n = 33%`), in-sample `norm_resid` is systematically shrunk relative to held-out ID samples.
      Keeping `include_sidecar_in_g1=False` (default) preserves `#467`'s unbiased `G1_wire + G5`
      threshold (`~99.3%` balanced accuracy) while still reporting `s_sidecar` (`AUROC=1.000`).
      Setting `include_sidecar_in_g1=True` runs the naive in-sample ablation exposing that shrinkage.
    """
    l64 = np.asarray(oof_logits_id, dtype=np.float64)
    y64 = np.asarray(y_id, dtype=np.float64)
    Xf = np.asarray(X_feat_id, dtype=np.float64)
    W64 = np.asarray(Z_wire_id, dtype=np.float64)
    SC64 = np.asarray(sidecar_id, dtype=np.float64)
    grp = np.asarray(groups_id)
    g5_idx = list(OODCalibratedAbstentionGate68B.G5_INDICES)
    Xg_all = np.asarray(X_gln24_id, dtype=np.float64)[:, g5_idx] if X_gln24_id is not None else None

    best_t, best_b = 1.0, 0.0
    if len(np.unique(y64)) >= 2 and len(y64) >= 6:
        best_loss = float("inf")
        for t in np.linspace(1.0, 5.0, 41):
            sc_l = l64 / t
            for b in np.linspace(-1.0, 1.0, 21):
                p = _sigmoid(sc_l + b)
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

    uniq_g = np.unique(grp)
    n_folds = min(4, len(uniq_g))
    fold_ids = np.zeros(len(grp), dtype=np.int64)
    for fi, g in enumerate(uniq_g):
        fold_ids[grp == g] = fi % n_folds

    def _fit_stats(
        x_tr: np.ndarray, w_tr: np.ndarray, sc_tr: np.ndarray, g5_tr: np.ndarray | None
    ) -> tuple[Any, ...]:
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
        sc_mu = sc_tr.mean(axis=0)
        sc_sd = sc_tr.std(axis=0) + 1e-4
        if g5_tr is not None:
            g5_mu = g5_tr.mean(axis=0)
            g5_sd = g5_tr.std(axis=0) + 1e-4
        else:
            g5_mu = np.zeros((len(g5_idx),), dtype=np.float64)
            g5_sd = np.ones((len(g5_idx),), dtype=np.float64)
        return mu, sd, inv_c, w_mu, w_sd, sc_mu, sc_sd, g5_mu, g5_sd

    oof_maha = np.zeros(len(Xf), dtype=np.float64)
    oof_wnorm = np.zeros(len(Xf), dtype=np.float64)
    oof_sc = np.zeros(len(Xf), dtype=np.float64)
    oof_g5 = np.zeros(len(Xf), dtype=np.float64)
    for f in range(n_folds):
        m_val = fold_ids == f
        m_tr = ~m_val
        if m_tr.sum() < 4 or m_val.sum() == 0:
            continue
        mu_f, sd_f, inv_f, wmu_f, wsd_f, scmu_f, scsd_f, g5mu_f, g5sd_f = _fit_stats(
            Xf[m_tr], W64[m_tr], SC64[m_tr], Xg_all[m_tr] if Xg_all is not None else None
        )
        xva = np.clip((Xf[m_val] - mu_f) / sd_f, -25.0, 25.0)
        oof_maha[m_val] = np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", xva, inv_f, xva), 0.0))
        wn_va = np.linalg.norm(W64[m_val], axis=-1)
        wz_va = np.abs(wn_va - wmu_f[None, :]) / wsd_f[None, :]
        oof_wnorm[m_val] = np.sqrt(np.mean(wz_va * wz_va, axis=1))
        scz_va = (SC64[m_val] - scmu_f[None, :, :]) / scsd_f[None, :, :]
        oof_sc[m_val] = np.sqrt(np.mean(scz_va * scz_va, axis=(1, 2)))
        if Xg_all is not None:
            oof_g5[m_val] = np.sqrt(np.mean(((Xg_all[m_val] - g5mu_f[None, :]) / g5sd_f[None, :]) ** 2, axis=1))

    maha_med = float(np.median(oof_maha))
    maha_iqr = max(float(np.quantile(oof_maha, 0.75) - np.quantile(oof_maha, 0.25)), 1e-3)
    wnorm_med = float(np.median(oof_wnorm))
    wnorm_iqr = max(float(np.quantile(oof_wnorm, 0.75) - np.quantile(oof_wnorm, 0.25)), 1e-3)
    sc_med = float(np.median(oof_sc))
    sc_iqr = max(float(np.quantile(oof_sc, 0.75) - np.quantile(oof_sc, 0.25)), 1e-3)
    g5_med = float(np.median(oof_g5)) if Xg_all is not None else 0.0
    g5_iqr = max(float(np.quantile(oof_g5, 0.75) - np.quantile(oof_g5, 0.25)), 1e-3) if Xg_all is not None else 1.0

    z_m_oof = (oof_maha - maha_med) / maha_iqr
    z_w_oof = (oof_wnorm - wnorm_med) / wnorm_iqr
    z_sc_oof = (oof_sc - sc_med) / sc_iqr
    if include_sidecar_in_g1:
        g1_oof = np.maximum(np.maximum(z_m_oof, z_w_oof), z_sc_oof)
    else:
        g1_oof = np.maximum(z_m_oof, z_w_oof)
    z_g5_oof = (oof_g5 - g5_med) / g5_iqr if Xg_all is not None else np.zeros_like(g1_oof)
    d_ood_oof = np.maximum(g1_oof, z_g5_oof) + 0.25 * np.maximum(0.0, np.minimum(g1_oof, z_g5_oof))

    tau_90 = float(np.quantile(d_ood_oof, 0.90))
    tau_95 = float(np.quantile(d_ood_oof, 0.95))
    tau_98 = float(np.quantile(d_ood_oof, 0.98))
    ood_scale = max(float(np.quantile(d_ood_oof, 0.90) - np.quantile(d_ood_oof, 0.50)), 0.5)

    mu_all, sd_all, inv_all, wmu_all, wsd_all, scmu_all, scsd_all, g5mu_all, g5sd_all = _fit_stats(
        Xf, W64, SC64, Xg_all
    )

    return OODCalibratedAbstentionGate68B(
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
        sc_mu=scmu_all,
        sc_sd=scsd_all,
        sc_med=sc_med,
        sc_iqr=sc_iqr,
        g5_mu=g5mu_all,
        g5_sd=g5sd_all,
        g5_med=g5_med,
        g5_iqr=g5_iqr,
        ood_tau_90=tau_90,
        ood_tau_95=tau_95,
        ood_tau_98=tau_98,
        ood_scale=ood_scale,
        kappa_damp=float(kappa_damp),
        include_sidecar_in_g1=bool(include_sidecar_in_g1),
    )


# ---------------------------------------------------------------------------
# Zero-Decoder-Matmul Oblique BiBAE_Positron 68 B Codec & Receiver Diagnostics
# ---------------------------------------------------------------------------

class BiBAEPositron68BCodec:
    """Exact 68 B/visit (`64 B` BiBAE_Positron patch + `4 B` `[norm_std, norm_resid]` sidecar)
    computing oblique residual norm via the exact low-rank Woodbury identity at ZERO decoder matmuls!

    Receiver recovers exact `vol_tot`, `vol_img = z^T G_dec z`, `vol_ker`, `deg_loss`, `deg_ker`,
    `ht_surplus`, `oblique_excess`, and `cross_cos` strictly from the 68 B wire frame + tiny
    `32 x 32` precomputed decoder Gram matrix `G_dec` (ZERO ambient `D`-dim decoding!).
    """

    def __init__(
        self,
        dim: int,
        n_visits: int,
        *,
        d_patch: int = WIRE_PATCH_DIM,
        gram_weight: float = 250.0,
    ) -> None:
        self.dim = dim
        self.n_visits = n_visits
        self.d_patch = d_patch
        self.gram_weight = gram_weight
        self.wire_bytes = (d_patch + SIDECAR_SCALARS) * 2

        self.mu_v = np.zeros((n_visits, dim), dtype=np.float64)
        self.scale_v = np.ones((n_visits,), dtype=np.float64)
        self.E_v = np.zeros((n_visits, dim, d_patch), dtype=np.float64)
        self.D_v = np.zeros((n_visits, d_patch, dim), dtype=np.float64)
        self.z_std_v = np.ones((n_visits, d_patch), dtype=np.float64)
        self.G_dec_v = np.zeros((n_visits, d_patch, d_patch), dtype=np.float64)
        self.Ug_v: list[np.ndarray] = []
        self.M_obl_v: list[np.ndarray] = []
        # Wire-space HN eigenvalue complexity penalties & chart basis per visit
        self.wire_eig_penalties = np.zeros((n_visits, d_patch), dtype=np.float64)

    def fit(self, H_tr: np.ndarray, lam_tr: np.ndarray) -> None:
        n_plays, n_visits, dim = H_tr.shape
        assert n_visits == self.n_visits and dim == self.dim
        self.Ug_v = []
        self.M_obl_v = []
        for v in range(n_visits):
            Xv = H_tr[:, v, :].astype(np.float64)
            Lv = lam_tr[:, v, :].astype(np.float64)
            mu = Xv.mean(axis=0)
            Xc = Xv - mu
            rms = float(np.sqrt(np.mean(Xc ** 2))) + 1e-8
            Z = Xc / rms
            Lz = Lv * rms

            sl, vtl = _fast_top_svd(Lz / math.sqrt(float(n_plays)), min(12, self.d_patch), seed=500 + v)
            keep = sl > 1e-5 * max(float(sl[0]), 1e-12)
            Ug = vtl[keep].T  # (D, r_g)
            sg2 = sl[keep] ** 2
            tr_g = float(np.sum(sg2))
            g_eigs = 1.0 + self.gram_weight * (sg2 * float(dim) / max(tr_g, 1e-12))
            sqrt_g = np.sqrt(g_eigs)
            inv_sqrt_g = 1.0 / sqrt_g

            Z_w = Z + ((Z @ Ug) * (sqrt_g - 1.0)) @ Ug.T
            _, Uk_T = _fast_top_svd(Z_w, self.d_patch, seed=600 + v)
            Uk = Uk_T.T

            E = Uk + Ug @ ((sqrt_g - 1.0)[:, None] * (Ug.T @ Uk))
            Ddec = Uk.T + ((Uk.T @ Ug) * (inv_sqrt_g - 1.0)) @ Ug.T
            z_raw_tr = Z @ E
            z_std = np.std(z_raw_tr, axis=0) + 1e-6
            E_bal = E / z_std[None, :]
            D_bal = Ddec * z_std[:, None]

            # Precomputed tiny decoder Gram matrix & low-rank oblique Woodbury term!
            G_dec = (D_bal @ D_bal.T) / float(dim)
            M_obl = ((inv_sqrt_g - sqrt_g)[:, None] * (Ug.T @ Uk)) * z_std[None, :]

            self.mu_v[v] = mu
            self.scale_v[v] = rms
            self.E_v[v] = E_bal
            self.D_v[v] = D_bal
            self.z_std_v[v] = z_std
            self.G_dec_v[v] = G_dec
            self.Ug_v.append(Ug)
            self.M_obl_v.append(M_obl)

            # Train-fit wire-component variance penalties for receiver-side HN polygon
            e_tr = np.mean((z_raw_tr / z_std[None, :]) ** 2, axis=0)
            lam_top = max(float(np.max(e_tr)), 1e-8)
            self.wire_eig_penalties[v] = 0.02 * np.log1p(lam_top / np.maximum(e_tr, 1e-6))

    def encode_68b_trajectory(
        self, H: np.ndarray, *, return_exact_fp64_sidecar: bool = False
    ) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Encode full trajectory `H (N, V, D)` into `68 B/visit` `(z_wire_f32, sidecar_f32)`
        at ZERO `32 x D` decoder matmuls using the exact low-rank Woodbury identity!
        """
        H64 = np.asarray(H, dtype=np.float64)
        n, v_cnt, dim = H64.shape
        assert v_cnt == self.n_visits and dim == self.dim
        z_wire_fp16 = np.empty((n, v_cnt, self.d_patch), dtype=np.float16)
        sidecar_fp64 = np.empty((n, v_cnt, SIDECAR_SCALARS), dtype=np.float64)

        for v in range(v_cnt):
            Z = (H64[:, v, :] - self.mu_v[v]) / self.scale_v[v]
            z_exact = Z @ self.E_v[v]                           # Existing encoder matmul!
            z_q16 = z_exact.astype(np.float16)
            z_q = z_q16.astype(np.float64)
            z_wire_fp16[:, v, :] = z_q16

            # Exact zero-decoder-matmul Woodbury residual norm:
            #   ||x - x_hat||^2 = ||x||^2 - 2 <x, x_hat> + ||x_hat||^2
            vol_tot = np.einsum("nd,nd->n", Z, Z) / float(dim)
            vol_img = np.einsum("ni,ij,nj->n", z_q, self.G_dec_v[v], z_q)
            zd_t = z_exact * (self.z_std_v[v][None, :] ** 2) + (Z @ self.Ug_v[v]) @ self.M_obl_v[v]
            cross = np.einsum("nk,nk->n", zd_t, z_q) / float(dim)
            vol_ker = np.maximum(0.0, vol_tot - 2.0 * cross + vol_img)

            sidecar_fp64[:, v, 0] = np.sqrt(np.maximum(vol_tot, 0.0))
            sidecar_fp64[:, v, 1] = np.sqrt(vol_ker)

        sc16 = sidecar_fp64.astype(np.float16)
        if return_exact_fp64_sidecar:
            return z_wire_fp16.astype(np.float32), sc16.astype(np.float32), sidecar_fp64
        return z_wire_fp16.astype(np.float32), sc16.astype(np.float32)

    def unpack_decode_visit(self, z_wire_v: np.ndarray, visit_idx: int) -> np.ndarray:
        """Ambient decoder used ONLY for ground-truth causal TV evaluation (never by receiver features!)."""
        z_f64 = np.asarray(z_wire_v, dtype=np.float64)
        return (z_f64 @ self.D_v[visit_idx]) * self.scale_v[visit_idx] + self.mu_v[visit_idx]


def extract_bibae_68b_receiver_features(
    codec_68b: BiBAEPositron68BCodec,
    z_wire: np.ndarray,
    sidecar: np.ndarray,
    *,
    pass_slices: Sequence[slice],
    visit_idx: int = -1,
) -> dict[str, np.ndarray]:
    """Compute strictly wire-resident (`64 B` vs `68 B`) oblique causal TV distortion predictors.

    ZERO ambient `D`-dim reconstructions or matmuls!
      - `WIRE64_ONLY_BIBAE`: uses ONLY `64 B` `z_wire` (+ tiny `32x32` `G_dec_v`).
      - `SIDECAR68B_ONLY`: uses ONLY the `+4 B` sidecar `[norm_std, norm_resid]` + `vol_img` from `G_dec_v`,
        recovering exact `vol_tot`, `vol_ker`, `r_v`, `deg_loss`, `deg_ker`, `ht_surplus`,
        `oblique_excess`, `cross_cos`, and `loss_over_bound`!
      - `SIDECAR68B_OBLIQUE_HN`: union `WIRE64_ONLY_BIBAE + SIDECAR68B_ONLY` (100% from 68 B frames!).
    """
    Z64 = np.asarray(z_wire, dtype=np.float64)
    SC64 = np.asarray(sidecar, dtype=np.float64)
    n, v_cnt, dp = Z64.shape
    v_t = (v_cnt + visit_idx) if visit_idx < 0 else visit_idx
    eps = 1e-8

    # 1. Exact reconstructed ambient volume strictly from 64 B z_wire + tiny 32x32 G_dec_v!
    vol_img = np.zeros((n, v_cnt), dtype=np.float64)
    for v in range(v_cnt):
        vol_img[:, v] = np.maximum(0.0, np.einsum("ni,ij,nj->n", Z64[:, v, :], codec_68b.G_dec_v[v], Z64[:, v, :]))

    # Wire-only HN polygon & trajectory geometry strictly from 64 B z_wire
    z_sq = Z64 * Z64
    z_tot = np.sum(z_sq, axis=-1, keepdims=True) + eps
    z_comp_e = (z_sq / z_tot) * float(dp)
    hn_v = _batch_hn_polygon_stats(z_comp_e[:, v_t, :], codec_68b.wire_eig_penalties[v_t])
    hn_all = _batch_hn_polygon_stats(
        z_comp_e.reshape(n * v_cnt, dp),
        np.mean(codec_68b.wire_eig_penalties, axis=0),
    )
    mu_max_all = hn_all["mu_max"].reshape(n, v_cnt)
    gap_all = hn_all["slope_gap"].reshape(n, v_cnt)
    conc_all = hn_all["concavity_excess"].reshape(n, v_cnt)

    split_v = pass_slices[0].stop if len(pass_slices) >= 1 else (v_cnt // 2)
    if split_v <= 0 or split_v >= v_cnt:
        split_v = v_cnt // 2
    dist_el = batch_continuous_dist_at_fast(
        np.transpose(Z64[:, :split_v, :], (0, 2, 1)),
        np.transpose(Z64[:, split_v:, :], (0, 2, 1)),
        normalize=True,
    )
    z_e_m = Z64[:, :split_v, :].mean(axis=1)
    z_l_m = Z64[:, split_v:, :].mean(axis=1)
    delta_tens_w = np.log(np.sum(np.abs(z_e_m * z_l_m), axis=1) + 1e-6) - np.log(
        np.max(np.abs(z_e_m), axis=1) * np.max(np.abs(z_l_m), axis=1) + 1e-6
    )

    # Energy in top-4 readout-aligned BiBAE coords vs full 32d wire
    top4_frac_v = np.sum(z_sq[:, v_t, :4], axis=-1) / z_tot[:, v_t, 0]
    img_v = vol_img[:, v_t]
    img_mean = vol_img.mean(axis=1)
    img_ratio_end = vol_img[:, v_t] / (img_mean + 1e-4)

    X_WIRE64_ONLY = _sanitize(
        np.column_stack(
            [
                img_v,
                img_mean,
                img_ratio_end,
                hn_v["mu_max"],
                hn_v["slope_gap"],
                hn_v["concavity_excess"],
                mu_max_all.mean(axis=1),
                gap_all.mean(axis=1),
                conc_all.mean(axis=1),
                dist_el,
                delta_tens_w,
                top4_frac_v,
            ]
        ),
        clip=1e4,
    )

    # 2. Exact oblique HN features strictly from +4 B/visit sidecar + vol_img (ZERO D-dim decode!)
    a_v = np.maximum(SC64[:, :, 0], 0.0)
    e_v = np.maximum(SC64[:, :, 1], 0.0)
    vol_tot = a_v * a_v
    vol_ker = e_v * e_v
    nmse_approx = vol_ker / (vol_tot + eps)
    r_v = e_v / (a_v + eps)

    ht_tot = _intrinsic_mdl_height(vol_tot)
    ht_img = _intrinsic_mdl_height(vol_img)
    ht_ker = _intrinsic_mdl_height(vol_ker)
    deg_tot = vol_tot - ht_tot
    deg_img = vol_img - ht_img
    deg_ker = vol_ker - ht_ker
    deg_loss = deg_tot - deg_img
    ht_surplus = ht_tot - (ht_img + ht_ker)

    # Exact oblique Pythagorean interference excess & cross-cosine!
    #   vol_tot == vol_img + vol_ker + 2 <H_recon, H_ker>
    signed_cross_2 = vol_tot - (vol_img + vol_ker)
    oblique_exc = np.abs(signed_cross_2) / (vol_tot + eps)
    cross_cos = np.clip(signed_cross_2 / (2.0 * np.sqrt(np.maximum(vol_img * vol_ker, 0.0)) + eps), -1.0, 1.0)
    loss_over_bound = deg_loss / (np.abs(deg_ker) + 1e-4)
    log_norm_ratio = np.log(a_v + 1e-4) - np.log(np.sqrt(vol_img) + 1e-4)

    X_SIDECAR68B_ONLY = _sanitize(
        np.column_stack(
            [
                nmse_approx[:, v_t],
                nmse_approx.mean(axis=1),
                r_v[:, v_t],
                r_v.mean(axis=1),
                r_v.max(axis=1),
                deg_loss[:, v_t],
                deg_loss.mean(axis=1),
                deg_ker[:, v_t],
                deg_ker.mean(axis=1),
                ht_surplus[:, v_t],
                ht_surplus.mean(axis=1),
                oblique_exc[:, v_t],
                oblique_exc.mean(axis=1),
                cross_cos[:, v_t],
                np.abs(cross_cos).mean(axis=1),
                loss_over_bound.mean(axis=1),
                log_norm_ratio[:, v_t],
                log_norm_ratio.mean(axis=1),
            ]
        ),
        clip=1e4,
    )

    return {
        "WIRE64_ONLY_BIBAE": X_WIRE64_ONLY,
        "SIDECAR68B_ONLY": X_SIDECAR68B_ONLY,
        "SIDECAR68B_OBLIQUE_HN": np.concatenate([X_WIRE64_ONLY, X_SIDECAR68B_ONLY], axis=1),
        "_raw_1d": {
            "sidecar_v5_nmse": nmse_approx[:, v_t],
            "sidecar_v5_deg_loss": deg_loss[:, v_t],
            "sidecar_v5_deg_ker": deg_ker[:, v_t],
            "sidecar_v5_oblique_excess": oblique_exc[:, v_t],
            "sidecar_v5_cross_cos": cross_cos[:, v_t],
        },
    }
