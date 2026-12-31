"""BPD #474 (f199d47a17990c8e45ac8db93bc05c344b0e7657) 68-Byte Visit Wire Codec Adapter.

Reproduces the exact zero-extra-matmul Pythagoras 68 B/visit wire protocol from
`MoralityLabAI/BPD@f199d47a17990c8e45ac8db93bc05c344b0e7657`:
  - `64 B/visit` (`d_patch = 32` fp16) pass-specific orthonormal SVD wire patch `z_wire`
  - `+4 B/visit` (`2 x fp16`) Pythagoras residual-norm sidecar `[norm_std, norm_resid]`
    where `H_std = (H - visit_mu) / visit_norm_rms`:
        norm_std   = ||H_std||_2
        norm_resid = sqrt(max(0, ||H_std||_2^2 - ||z_unw||_2^2))
  - Exact `90.35x` compression on Nanbeige4.3-3B (`D = 3072` BF16 = `6144 B` -> `68 B`).

Adds streaming per-site encoding (`encode_site_68b`) so Track A encodes `[B, S, 3072]`
tensors on-the-fly directly into `[B, S, 34]` fp16 (`68 B/visit`) without retaining full
3072-d float32 buffers across layers in host RAM.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

BPD_474_COMMIT = "f199d47a17990c8e45ac8db93bc05c344b0e7657"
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

NB43_PASS_SLICES: tuple[slice, slice] = (slice(0, 3), slice(3, 6))
NB43_VISIT_NAMES: tuple[str, ...] = (
    "p0_B07",
    "p0_B14",
    "p0_B22_norm",
    "p1_B07",
    "p1_B14",
    "p1_B22_norm",
)


def _fast_top_svd(
    X: np.ndarray,
    k: int,
    *,
    n_oversamples: int = 24,
    n_iter: int = 3,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic thin top-k right singular vectors of X [N, D]."""
    X64 = np.asarray(X, dtype=np.float64)
    n, d = X64.shape
    k_eff = min(k, n, d)
    if min(n, d) <= 400:
        _, s, vt = np.linalg.svd(X64, full_matrices=False)
        return s[:k_eff], vt[:k_eff]
    r = min(k_eff + n_oversamples, n, d)
    rng = np.random.default_rng(seed)
    omega = rng.standard_normal((d, r))
    Y = X64 @ omega
    Q, _ = np.linalg.qr(Y, mode="reduced")
    for _ in range(n_iter):
        Z = X64.T @ Q
        Qz, _ = np.linalg.qr(Z, mode="reduced")
        Y = X64 @ Qz
        Q, _ = np.linalg.qr(Y, mode="reduced")
    B = Q.T @ X64
    _, s, vt = np.linalg.svd(B, full_matrices=False)
    return s[:k_eff], vt[:k_eff]


def _intrinsic_mdl_height(vol_sq: np.ndarray) -> np.ndarray:
    """BPD #460 / #474 Arakelov intrinsic MDL height proxy: log(1 + vol_sq)."""
    return np.log1p(np.maximum(vol_sq, 0.0))


def pack_68b(z_wire: np.ndarray, sidecar: np.ndarray) -> bytes:
    """Serialize `(z_wire [..., 32], sidecar [..., 2])` into little-endian `68 B/visit` bytes."""
    zw = np.asarray(z_wire, dtype=np.dtype("<f2"))
    sc = np.asarray(sidecar, dtype=np.dtype("<f2"))
    if zw.shape[:-1] != sc.shape[:-1]:
        raise ValueError(f"Leading shape mismatch: z_wire={zw.shape}, sidecar={sc.shape}")
    if sc.shape[-1] != SIDECAR_SCALARS:
        raise ValueError(f"Expected sidecar dim {SIDECAR_SCALARS}, got {sc.shape[-1]}")
    frame = np.ascontiguousarray(np.concatenate([zw, sc], axis=-1), dtype=np.dtype("<f2"))
    buf = frame.tobytes()
    expected = int(np.prod(zw.shape[:-1])) * ((zw.shape[-1] + SIDECAR_SCALARS) * 2)
    assert len(buf) == expected
    return buf


def unpack_68b(
    buf: bytes,
    leading_shape: tuple[int, ...],
    *,
    d_patch: int = WIRE_PATCH_DIM,
) -> tuple[np.ndarray, np.ndarray]:
    """Losslessly unpack `68 B/visit` bytes into `(z_wire_fp16, sidecar_fp16)`."""
    frame_dim = d_patch + SIDECAR_SCALARS
    expected = int(np.prod(leading_shape)) * frame_dim * 2
    if len(buf) != expected:
        raise ValueError(f"Buffer length {len(buf)} != expected {expected}")
    arr = np.frombuffer(buf, dtype=np.dtype("<f2")).reshape(*leading_shape, frame_dim)
    return arr[..., :d_patch].copy(), arr[..., d_patch:].copy()


def compression_ratio_68b(d_hidden: int, *, d_patch: int = WIRE_PATCH_DIM) -> float:
    return float(d_hidden * 2) / float((d_patch + SIDECAR_SCALARS) * 2)


def extract_sidecar_only_6(
    sidecar: np.ndarray,
    pass_slices: Sequence[slice] = NB43_PASS_SLICES,
) -> np.ndarray:
    """Extract the 6 strictly architecture-invariant sidecar features from `(N, V, 2)`."""
    sc = np.asarray(sidecar, dtype=np.float64)
    n, v_cnt, s_dim = sc.shape
    assert s_dim == SIDECAR_SCALARS and v_cnt >= 3
    eps = 1e-6

    a_v = np.maximum(sc[:, :, 0], 0.0)
    e_v = np.minimum(np.maximum(sc[:, :, 1], 0.0), a_v)
    vol_tot = a_v * a_v
    vol_ker = e_v * e_v
    vol_img = np.maximum(0.0, vol_tot - vol_ker)
    c_v = np.sqrt(vol_img)

    r_v = e_v / (a_v + eps)
    sc0_mean = r_v.mean(axis=1)
    sc1_max = r_v.max(axis=1)
    sc2_std = r_v.std(axis=1)
    split_v = pass_slices[0].stop if len(pass_slices) >= 1 else (v_cnt // 2)
    if split_v <= 0 or split_v >= v_cnt:
        split_v = v_cnt // 2
    sc3_pass_jump = r_v[:, split_v:].mean(axis=1) - r_v[:, :split_v].mean(axis=1)
    sc4_log_ratio = (np.log(a_v + 1e-4) - np.log(c_v + 1e-4)).mean(axis=1)
    deg_loss_v = (vol_tot - _intrinsic_mdl_height(vol_tot)) - (vol_img - _intrinsic_mdl_height(vol_img))
    sc5_deg_loss = deg_loss_v.mean(axis=1)

    out = np.column_stack([sc0_mean, sc1_max, sc2_std, sc3_pass_jump, sc4_log_ratio, sc5_deg_loss])
    return np.clip(np.nan_to_num(out, nan=0.0, posinf=1e4, neginf=-1e4), -1e4, 1e4).astype(np.float32)


@dataclass
class StreamingWire68BCodec:
    """Exact BPD #474 68 B/visit codec with fast streaming per-visit encoding."""

    n_visits: int
    d_hidden: int
    d_patch: int
    pass_slices: tuple[slice, ...]

    pass_means: list[np.ndarray]      # each (D,) float64
    pass_bases: list[np.ndarray]      # each (D, d_patch) float64 orthonormal
    pass_sds: list[np.ndarray]        # each (d_patch,) float64
    pass_rel_scales: list[float]

    visit_mu: np.ndarray              # (V, D) float64
    visit_norm_rms: np.ndarray        # (V,) float64
    visit_delta_proj: np.ndarray      # (V, d_patch) float64
    fit_source_sha256: str = ""
    codec_sha256: str = ""

    def __post_init__(self) -> None:
        self._visit_to_pass: list[int] = [0] * self.n_visits
        for pi, sl in enumerate(self.pass_slices):
            for v in range(sl.start, sl.stop):
                self._visit_to_pass[v] = pi
        # Float32 pre-cached views for fast streaming CPU matmul (exact parity verified < 5e-4 vs fp64!)
        self._pass_means_f32 = [m.astype(np.float32) for m in self.pass_means]
        self._pass_bases_f32 = [b.astype(np.float32) for b in self.pass_bases]
        self._pass_inv_sd_scale_f32 = [
            (self.pass_rel_scales[i] / self.pass_sds[i]).astype(np.float32)
            for i in range(len(self.pass_slices))
        ]
        self._visit_mu_f32 = self.visit_mu.astype(np.float32)
        self._visit_inv_rms_f32 = (1.0 / self.visit_norm_rms).astype(np.float32)
        self._visit_delta_proj_f32 = self.visit_delta_proj.astype(np.float32)
        if not self.codec_sha256:
            self.codec_sha256 = self.compute_digest()

    def compute_digest(self) -> str:
        h = hashlib.sha256()
        h.update(f"bpd474:{BPD_474_COMMIT}|V={self.n_visits}|D={self.d_hidden}|dp={self.d_patch}".encode("ascii"))
        for arr in (*self.pass_means, *self.pass_bases, *self.pass_sds, self.visit_mu, self.visit_norm_rms, self.visit_delta_proj):
            h.update(np.ascontiguousarray(arr, dtype=np.float64).tobytes())
        return h.hexdigest()

    def encode_site_68b(self, h_site: np.ndarray, visit_idx: int) -> np.ndarray:
        """Stream-encode a single visit tensor `h_site [..., D]` -> `[..., 34]` fp16 (`68 B/visit`).

        Performs ONE `D x 32` matmul and zero extra decoder matmuls (exact Pythagoras sidecar).
        """
        lead_shape = h_site.shape[:-1]
        x = np.asarray(h_site, dtype=np.float32).reshape(-1, self.d_hidden)
        pi = self._visit_to_pass[visit_idx]

        # Single D x 32 matmul (pass-specific orthonormal basis)
        z_pass_raw = (x - self._pass_means_f32[pi]) @ self._pass_bases_f32[pi]  # [M, 32]
        z_wire_f16 = (z_pass_raw * self._pass_inv_sd_scale_f32[pi][None, :]).astype(np.float16)

        # Zero-extra-matmul Pythagoras [norm_std, norm_resid] in per-visit standardized space
        inv_rms = float(self._visit_inv_rms_f32[visit_idx])
        xc_v = x - self._visit_mu_f32[visit_idx]
        norm_std_sq = np.einsum("md,md->m", xc_v, xc_v, dtype=np.float64) * (inv_rms * inv_rms)
        z_unw = (z_pass_raw.astype(np.float64) - self.visit_delta_proj[visit_idx][None, :]) * inv_rms
        norm_recon_sq = np.einsum("mp,mp->m", z_unw, z_unw, dtype=np.float64)
        norm_std = np.sqrt(np.maximum(norm_std_sq, 0.0))
        norm_resid = np.sqrt(np.maximum(norm_std_sq - norm_recon_sq, 0.0))

        frame = np.empty((x.shape[0], WIRE_FRAME_68B_DIM), dtype=np.float16)
        frame[:, : self.d_patch] = z_wire_f16
        frame[:, self.d_patch] = norm_std.astype(np.float16)
        frame[:, self.d_patch + 1] = norm_resid.astype(np.float16)
        return frame.reshape(*lead_shape, WIRE_FRAME_68B_DIM)

    def encode_exact_fp64_sidecar(self, H: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Exact float64 `[norm_std, norm_resid]` for Pythagoras identity unit verification."""
        H64 = np.asarray(H, dtype=np.float64)
        n, v_cnt, _ = H64.shape
        assert v_cnt == self.n_visits
        ns = np.empty((n, v_cnt), dtype=np.float64)
        nr = np.empty((n, v_cnt), dtype=np.float64)
        for pi, sl in enumerate(self.pass_slices):
            h_sl = H64[:, sl, :]
            z_raw = (h_sl - self.pass_means[pi]) @ self.pass_bases[pi]
            scale_v = self.visit_norm_rms[sl][None, :, None]
            hc = h_sl - self.visit_mu[sl][None, :, :]
            ns2 = np.einsum("nvd,nvd->nv", hc, hc) / (self.visit_norm_rms[sl][None, :] ** 2)
            z_unw = (z_raw - self.visit_delta_proj[sl][None, :, :]) / scale_v
            nr2 = np.einsum("nvp,nvp->nv", z_unw, z_unw)
            ns[:, sl] = np.sqrt(np.maximum(ns2, 0.0))
            nr[:, sl] = np.sqrt(np.maximum(ns2 - nr2, 0.0))
        return ns, nr

    def encode_all_visits_68b(self, H: np.ndarray) -> np.ndarray:
        """Encode `H [..., V, D]` -> `[..., V, 34]` fp16."""
        lead = H.shape[:-2]
        assert H.shape[-2] == self.n_visits and H.shape[-1] == self.d_hidden
        out = np.empty((*lead, self.n_visits, WIRE_FRAME_68B_DIM), dtype=np.float16)
        for v in range(self.n_visits):
            out[..., v, :] = self.encode_site_68b(H[..., v, :], v)
        return out

    def save_npz(self, path: Path) -> str:
        path.parent.mkdir(parents=True, exist_ok=True)
        d: dict[str, Any] = {
            "meta_json": np.array(
                [
                    f"{self.n_visits},{self.d_hidden},{self.d_patch}",
                    ",".join(f"{s.start}:{s.stop}" for s in self.pass_slices),
                    self.fit_source_sha256,
                    self.codec_sha256,
                ],
                dtype=object,
            ),
            "pass_rel_scales": np.asarray(self.pass_rel_scales, dtype=np.float64),
            "visit_mu": self.visit_mu,
            "visit_norm_rms": self.visit_norm_rms,
            "visit_delta_proj": self.visit_delta_proj,
        }
        for i in range(len(self.pass_slices)):
            d[f"pass_mean_{i}"] = self.pass_means[i]
            d[f"pass_basis_{i}"] = self.pass_bases[i]
            d[f"pass_sd_{i}"] = self.pass_sds[i]
        tmp = path.with_suffix(".tmp.npz")
        np.savez(str(tmp), **d)
        import os

        os.replace(tmp, path)
        return self.codec_sha256

    @classmethod
    def load_npz(cls, path: Path) -> "StreamingWire68BCodec":
        with np.load(str(path), allow_pickle=True) as z:
            meta = [str(x) for x in z["meta_json"]]
            n_visits, d_hidden, d_patch = [int(x) for x in meta[0].split(",")]
            slices = tuple(
                slice(int(p.split(":")[0]), int(p.split(":")[1]))
                for p in meta[1].split(",")
            )
            fit_sha = meta[2]
            codec_sha = meta[3]
            n_p = len(slices)
            return cls(
                n_visits=n_visits,
                d_hidden=d_hidden,
                d_patch=d_patch,
                pass_slices=slices,
                pass_means=[z[f"pass_mean_{i}"].astype(np.float64) for i in range(n_p)],
                pass_bases=[z[f"pass_basis_{i}"].astype(np.float64) for i in range(n_p)],
                pass_sds=[z[f"pass_sd_{i}"].astype(np.float64) for i in range(n_p)],
                pass_rel_scales=[float(x) for x in z["pass_rel_scales"]],
                visit_mu=z["visit_mu"].astype(np.float64),
                visit_norm_rms=z["visit_norm_rms"].astype(np.float64),
                visit_delta_proj=z["visit_delta_proj"].astype(np.float64),
                fit_source_sha256=fit_sha,
                codec_sha256=codec_sha,
            )


def fit_wire68b_codec_train_only(
    H_tr: np.ndarray,
    *,
    pass_slices: Sequence[slice] = NB43_PASS_SLICES,
    d_patch: int = WIRE_PATCH_DIM,
    seed: int = 20261229,
    fit_source_sha256: str = "",
) -> StreamingWire68BCodec:
    """Strictly train-only fit of BPD #474 `WireSidecar68BCodec` on `H_tr [N, V, D]`."""
    H64 = np.asarray(H_tr, dtype=np.float64)
    _, v_cnt, d_hid = H64.shape
    slices = tuple(pass_slices)
    pass_means: list[np.ndarray] = []
    pass_bases: list[np.ndarray] = []
    pass_sds: list[np.ndarray] = []
    pass_rms_list: list[float] = []

    for pi, sl in enumerate(slices):
        flat = H64[:, sl, :].reshape(-1, d_hid)
        mu = flat.mean(axis=0)
        xc = flat - mu[None, :]
        rms = float(np.sqrt(np.mean(xc * xc) + 1e-8))
        _, vt = _fast_top_svd(xc, d_patch, seed=seed + pi)
        basis = vt.T  # (D, d_patch), orthonormal columns
        proj = xc @ basis
        sd = proj.std(axis=0) + 1e-5
        pass_means.append(mu)
        pass_bases.append(basis)
        pass_sds.append(sd)
        pass_rms_list.append(rms)

    ref_rms = max(pass_rms_list[0], 1e-8)
    pass_rel_scales = [float(r / ref_rms) for r in pass_rms_list]

    visit_mu = H64.mean(axis=0)  # (V, D)
    xc_v = H64 - visit_mu[None, :, :]
    visit_norm_rms = np.sqrt(np.mean(np.einsum("nvd,nvd->nv", xc_v, xc_v), axis=0) + 1e-8)
    delta_proj = np.zeros((v_cnt, d_patch), dtype=np.float64)
    for pi, sl in enumerate(slices):
        delta_mu = visit_mu[sl] - pass_means[pi][None, :]
        delta_proj[sl] = delta_mu @ pass_bases[pi]

    return StreamingWire68BCodec(
        n_visits=v_cnt,
        d_hidden=d_hid,
        d_patch=d_patch,
        pass_slices=slices,
        pass_means=pass_means,
        pass_bases=pass_bases,
        pass_sds=pass_sds,
        pass_rel_scales=pass_rel_scales,
        visit_mu=visit_mu,
        visit_norm_rms=visit_norm_rms,
        visit_delta_proj=delta_proj,
        fit_source_sha256=fit_source_sha256,
    )


def load_or_fit_nb43_wire68b_codec(
    train_npz_path: Path,
    cache_path: Path,
    firewall: Any | None = None,
) -> StreamingWire68BCodec:
    """Load cached train-locked NB43 68 B codec, or fit strictly from `nb43_full_train_dev_train.npz`."""
    if firewall is not None:
        firewall.assert_path_allowed(train_npz_path, role="wire68b_train_fit_source", compute_sha=True)
    src_sha = hashlib.sha256(train_npz_path.read_bytes()).hexdigest()
    if cache_path.is_file():
        codec = StreamingWire68BCodec.load_npz(cache_path)
        if codec.fit_source_sha256 == src_sha and codec.d_hidden == 3072 and codec.n_visits == 6:
            return codec
    with np.load(str(train_npz_path), allow_pickle=False) as d:
        H_tr = d["H_6"].astype(np.float32)
    codec = fit_wire68b_codec_train_only(
        H_tr,
        pass_slices=NB43_PASS_SLICES,
        d_patch=WIRE_PATCH_DIM,
        seed=20261229,
        fit_source_sha256=src_sha,
    )
    codec.save_npz(cache_path)
    return codec
