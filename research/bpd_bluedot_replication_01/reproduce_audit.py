#!/usr/bin/env python3
"""Independent CPU-only replication & confound audit for BPD-BLUEDOT-REPLICATION-01.

Audits:
  1. BPD #456 (4da8067dc8d968f9e0e4c0557ce6dbc5981d282c): 0.9997 vs 0.0189 claim
     (synthetic CalibratedTrajectoryWorld; exact replay + controls + uncertainty)
  2. BPD #457 (1df4595bc3c46671ec05e2db5316c45136761ab5): 0.999993 vs 0.6996 all-6 claim
     (real cached nb43 & inky_ndif .npz banks; exact recomputation + circularity,
      leakage, root overlap, normalization, equal wire budget, readout asymmetry,
      stored-margin replay, and 2000-rep root-cluster bootstrap CIs)
  3. BPD #464 (d7ea23266fa1ae91ec178b5867f57d33161a8174): shard root/unit overlap check
  4. BPD #457 observer H2H receipt denominators & BPD #480 exact test-count check

Strictly CPU-only, zero protected sealed reserve reads, zero new neural/model training.
(Exact pinned #456/#457 NumPy SAE_topk dictionary routines are replayed ONLY to verify
published numbers verbatim, separately flagged from closed-form SVD/Ridge/Gramian controls.)
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import hashlib
import importlib.util
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

EXTRACTED = Path()
CENTIPEDE_DIR = Path()
BPD_REPO = Path()
OUT_JSON = Path()

PROTECTED_SEALED_RESERVES_13 = (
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


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _guard_path(p: Path) -> Path:
    s = str(p).lower().replace("\\", "/")
    for tok in PROTECTED_SEALED_RESERVES_13:
        if tok in s:
            raise RuntimeError(f"BLOCKED protected sealed reserve: {p}")
    return p


def _f_causal_from_arrays(dy_hat: np.ndarray, dy_true: np.ndarray) -> float:
    return 1.0 - float(np.sum((dy_hat - dy_true) ** 2) / max(np.sum(dy_true ** 2), 1e-12))


def _boot_ci_roots(
    fn_per_root_arrays,
    roots: np.ndarray,
    n_boot: int = 2000,
    seed: int = 20261231,
) -> tuple[float, float, float]:
    """Cluster bootstrap over unique roots. fn_per_root_arrays takes index array of roots -> scalar."""
    uniq = np.unique(roots)
    n_u = len(uniq)
    # Build mapping from root pos -> sample indices
    root_to_idx = [np.where(roots == r)[0] for r in uniq]
    point = fn_per_root_arrays(np.arange(len(roots)))
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        draw = rng.integers(0, n_u, size=n_u)
        idx = np.concatenate([root_to_idx[j] for j in draw])
        vals[b] = fn_per_root_arrays(idx)
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return float(point), float(lo), float(hi)


def _boot_ci_ratio_f_causal(
    err_sq_by_root: np.ndarray,  # [R]
    tot_sq_by_root: np.ndarray,  # [R]
    n_boot: int = 2000,
    seed: int = 20261231,
) -> dict[str, float]:
    """Fast exact cluster bootstrap for F_causal = 1 - sum(err_sq)/sum(tot_sq) over roots."""
    n_r = len(err_sq_by_root)
    pt = 1.0 - float(err_sq_by_root.sum() / max(tot_sq_by_root.sum(), 1e-12))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_r, size=(n_boot, n_r))
    es = err_sq_by_root[idx].sum(axis=1)
    ts = tot_sq_by_root[idx].sum(axis=1)
    vals = 1.0 - es / np.maximum(ts, 1e-12)
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return {"point": round(pt, 6), "ci95_lo": round(float(lo), 6), "ci95_hi": round(float(hi), 6)}


def _boot_ci_mean_visit_f_causal(
    err_sq_rv: np.ndarray,  # [R, V]
    tot_sq_rv: np.ndarray,  # [R, V]
    n_boot: int = 2000,
    seed: int = 20261231,
) -> dict[str, float]:
    """Fast exact cluster bootstrap for unweighted mean across V visits of per-visit F_causal."""
    n_r = err_sq_rv.shape[0]
    pt_v = 1.0 - err_sq_rv.sum(axis=0) / np.maximum(tot_sq_rv.sum(axis=0), 1e-12)
    pt = float(np.mean(pt_v))
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        draw = rng.integers(0, n_r, size=n_r)
        es = err_sq_rv[draw].sum(axis=0)
        ts = tot_sq_rv[draw].sum(axis=0)
        vals[b] = float(np.mean(1.0 - es / np.maximum(ts, 1e-12)))
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return {"point": round(pt, 6), "ci95_lo": round(float(lo), 6), "ci95_hi": round(float(hi), 6)}


def _boot_ci_diff_mean_visit_f_causal(
    err_a_rv: np.ndarray,
    err_b_rv: np.ndarray,
    tot_rv: np.ndarray,
    n_boot: int = 2000,
    seed: int = 20261231,
) -> dict[str, float]:
    """Paired cluster bootstrap for mean_v(F_causal_A - F_causal_B)."""
    n_r = tot_rv.shape[0]
    fa = float(np.mean(1.0 - err_a_rv.sum(axis=0) / np.maximum(tot_rv.sum(axis=0), 1e-12)))
    fb = float(np.mean(1.0 - err_b_rv.sum(axis=0) / np.maximum(tot_rv.sum(axis=0), 1e-12)))
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        draw = rng.integers(0, n_r, size=n_r)
        ts = np.maximum(tot_rv[draw].sum(axis=0), 1e-12)
        va = float(np.mean(1.0 - err_a_rv[draw].sum(axis=0) / ts))
        vb = float(np.mean(1.0 - err_b_rv[draw].sum(axis=0) / ts))
        vals[b] = va - vb
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return {"diff": round(fa - fb, 6), "ci95_lo": round(float(lo), 6), "ci95_hi": round(float(hi), 6)}


# ===========================================================================
# PART 1: BPD #456 (0.9997 vs 0.0189) AUDIT
# ===========================================================================

class PerVisitStdPCACodec:
    """Matched-normalization control: per-visit (mu_v, rms_v) standardized PCA (zero wire bytes overhead vs SAE/BAE/BiBAE)."""
    def __init__(self, wire_bytes: int, dim: int, n_visits: int) -> None:
        self.wire_bytes = wire_bytes
        self.dim = dim
        self.n_visits = n_visits
        self.k = wire_bytes // 2
        self.name = f"PCA_pv_std_{self.k}d"
        self.mu_v = np.zeros((n_visits, dim), dtype=np.float32)
        self.scale_v = np.ones(n_visits, dtype=np.float32)
        self.W_v = np.zeros((n_visits, dim, self.k), dtype=np.float32)

    def fit(self, H_tr: np.ndarray, lam_tr: np.ndarray | None = None) -> None:
        for v in range(self.n_visits):
            Xv = H_tr[:, v, :].astype(np.float64)
            mu = Xv.mean(axis=0)
            Xc = Xv - mu
            rms = float(np.sqrt(np.mean(Xc ** 2))) + 1e-8
            Z = Xc / rms
            if min(Z.shape) <= 600:
                _, _, vt = np.linalg.svd(Z, full_matrices=False)
                W = vt[: self.k].T
            else:
                # Randomized SVD deterministic
                rng = np.random.default_rng(42 + v)
                r = min(self.k + 24, min(Z.shape))
                Q, _ = np.linalg.qr(Z @ rng.standard_normal((Z.shape[1], r)), mode="reduced")
                for _ in range(3):
                    Qz, _ = np.linalg.qr(Z.T @ Q, mode="reduced")
                    Q, _ = np.linalg.qr(Z @ Qz, mode="reduced")
                _, _, vt = np.linalg.svd(Q.T @ Z, full_matrices=False)
                W = vt[: self.k].T
            self.mu_v[v] = mu.astype(np.float32)
            self.scale_v[v] = np.float32(rms)
            self.W_v[v] = W.astype(np.float32)

    def encode_pack(self, X: np.ndarray, v: int) -> bytes:
        z = ((X - self.mu_v[v]) / self.scale_v[v]) @ self.W_v[v]
        return z.astype(np.float16).tobytes()

    def unpack_decode(self, buf: bytes, n_rows: int, v: int) -> np.ndarray:
        z = np.frombuffer(buf, dtype=np.float16).reshape(n_rows, self.k).astype(np.float32)
        return (z @ self.W_v[v].T) * self.scale_v[v] + self.mu_v[v]


class SupervisedVJPPCAOnly:
    """Cheap supervised linear baseline: top-k eigenvectors of E_train[lam_v lam_v^T] ONLY (ignores H covariance)."""
    def __init__(self, wire_bytes: int, dim: int, n_visits: int) -> None:
        self.wire_bytes = wire_bytes
        self.dim = dim
        self.n_visits = n_visits
        self.k = wire_bytes // 2
        self.name = f"VJP_subspace_{self.k}d"
        self.mu_v = np.zeros((n_visits, dim), dtype=np.float32)
        self.scale_v = np.ones(n_visits, dtype=np.float32)
        self.W_v = np.zeros((n_visits, dim, self.k), dtype=np.float32)

    def fit(self, H_tr: np.ndarray, lam_tr: np.ndarray) -> None:
        for v in range(self.n_visits):
            Xv = H_tr[:, v, :].astype(np.float64)
            Lv = lam_tr[:, v, :].astype(np.float64)
            mu = Xv.mean(axis=0)
            Xc = Xv - mu
            rms = float(np.sqrt(np.mean(Xc ** 2))) + 1e-8
            Lz = Lv * rms
            _, _, vt = np.linalg.svd(Lz / math.sqrt(float(len(Xv))), full_matrices=False)
            self.mu_v[v] = mu.astype(np.float32)
            self.scale_v[v] = np.float32(rms)
            self.W_v[v] = vt[: self.k].T.astype(np.float32)

    def encode_pack(self, X: np.ndarray, v: int) -> bytes:
        z = ((X - self.mu_v[v]) / self.scale_v[v]) @ self.W_v[v]
        return z.astype(np.float16).tobytes()

    def unpack_decode(self, buf: bytes, n_rows: int, v: int) -> np.ndarray:
        z = np.frombuffer(buf, dtype=np.float16).reshape(n_rows, self.k).astype(np.float32)
        return (z @ self.W_v[v].T) * self.scale_v[v] + self.mu_v[v]


class HybridVJPPlusPCAStd:
    """Cheap hybrid linear baseline: top-r_vjp VJP directions + (k-r_vjp) residual PCA_std directions (exact 64B, no oblique Gramian!)."""
    def __init__(self, wire_bytes: int, dim: int, n_visits: int, r_vjp: int = 1) -> None:
        self.wire_bytes = wire_bytes
        self.dim = dim
        self.n_visits = n_visits
        self.k = wire_bytes // 2
        self.r_vjp = min(r_vjp, self.k)
        self.name = f"Hybrid_VJP{self.r_vjp}_PCA{self.k - self.r_vjp}"
        self.mu_v = np.zeros((n_visits, dim), dtype=np.float32)
        self.scale_v = np.ones(n_visits, dtype=np.float32)
        self.W_v = np.zeros((n_visits, dim, self.k), dtype=np.float32)

    def fit(self, H_tr: np.ndarray, lam_tr: np.ndarray) -> None:
        for v in range(self.n_visits):
            Xv = H_tr[:, v, :].astype(np.float64)
            Lv = lam_tr[:, v, :].astype(np.float64)
            mu = Xv.mean(axis=0)
            Xc = Xv - mu
            rms = float(np.sqrt(np.mean(Xc ** 2))) + 1e-8
            Z = Xc / rms
            Lz = Lv * rms
            _, _, vtl = np.linalg.svd(Lz / math.sqrt(float(len(Xv))), full_matrices=False)
            Q1 = vtl[: self.r_vjp].T  # [D, r_vjp]
            if self.k > self.r_vjp:
                Zr = Z - (Z @ Q1) @ Q1.T
                if min(Zr.shape) <= 600:
                    _, _, vt2 = np.linalg.svd(Zr, full_matrices=False)
                    Q2 = vt2[: self.k - self.r_vjp].T
                else:
                    rng = np.random.default_rng(77 + v)
                    r = min((self.k - self.r_vjp) + 24, min(Zr.shape))
                    Q, _ = np.linalg.qr(Zr @ rng.standard_normal((Zr.shape[1], r)), mode="reduced")
                    for _ in range(3):
                        Qz, _ = np.linalg.qr(Zr.T @ Q, mode="reduced")
                        Q, _ = np.linalg.qr(Zr @ Qz, mode="reduced")
                    _, _, vt2 = np.linalg.svd(Q.T @ Zr, full_matrices=False)
                    Q2 = vt2[: self.k - self.r_vjp].T
                W = np.hstack([Q1, Q2])
                # Re-orthogonalize for fp16 precision
                W, _ = np.linalg.qr(W, mode="reduced")
            else:
                W = Q1
            self.mu_v[v] = mu.astype(np.float32)
            self.scale_v[v] = np.float32(rms)
            self.W_v[v] = W.astype(np.float32)

    def encode_pack(self, X: np.ndarray, v: int) -> bytes:
        z = ((X - self.mu_v[v]) / self.scale_v[v]) @ self.W_v[v]
        return z.astype(np.float16).tobytes()

    def unpack_decode(self, buf: bytes, n_rows: int, v: int) -> np.ndarray:
        z = np.frombuffer(buf, dtype=np.float16).reshape(n_rows, self.k).astype(np.float32)
        return (z @ self.W_v[v].T) * self.scale_v[v] + self.mu_v[v]


def audit_pr456() -> dict[str, Any]:
    print("=== Auditing BPD #456 (0.9997 vs 0.0189) ===")
    m456 = _load_mod("m456", EXTRACTED / "pr456" / "data_economics_and_codec_audit.py")
    world = m456.CalibratedTrajectoryWorld(seed=20261228)
    tr = world.sample_roots(n_roots=384, seed=10101)
    ev = world.sample_roots(n_roots=192, seed=20202)
    vjp_fd = world.verify_vjp_finite_difference(ev)

    # Check effective rank of E[lam lam^T] per visit
    vjp_ranks = []
    for v in range(world.n_visits):
        Lv = tr["lam_true"][:, v, :].astype(np.float64)
        s = np.linalg.svd(Lv, compute_uv=False)
        e = s ** 2
        er = float(np.exp(-np.sum((e / e.sum()) * np.log(e / e.sum() + 1e-30))))
        top1_frac = float(e[0] / e.sum())
        top16_frac = float(e[:16].sum() / e.sum())
        vjp_ranks.append({
            "visit": v,
            "effective_rank": round(er, 3),
            "top1_energy_frac": round(top1_frac, 6),
            "top16_energy_frac": round(top16_frac, 6),
            "top5_sv_ratio": [round(float(x / s[0]), 5) for x in s[:5]],
        })

    # Per-visit dy_true energy fraction (shows weighting in global F_causal)
    dy_true = ev["dy_true"]
    dy_e_pv = [float(np.sum(dy_true[:, v] ** 2)) for v in range(world.n_visits)]
    dy_e_tot = sum(dy_e_pv)
    h_e_pv = [float(np.sum((ev["H"][:, v, :] - ev["H"][:, v, :].mean(axis=0)) ** 2)) for v in range(world.n_visits)]
    h_e_tot = sum(h_e_pv)

    # Build codecs for exact replay + matched normalization + equal rank + VJP ablations
    codecs: list[tuple[str, Any, int]] = []
    # Exact PR #456 64B replay (note: SAE_topk runs pinned 16-epoch numpy dict fit)
    codecs.append(("PCA_global_64B_orig", m456.GlobalPCACodec(64), 64))
    codecs.append(("SAE_topk_64B_orig_k16", m456.SAETopKCodec(64, dict_size=512, n_visits=4, seed=1101), 64))
    codecs.append(("BAE_fwd_64B_orig", m456.BAEForwardCodec(64, n_visits=4), 64))
    codecs.append(("BiBAE_Positron_64B_orig_g250", m456.BiBAEPositronCodec(64, n_visits=4, gram_weight=250.0), 64))
    # Controls!
    codecs.append(("PCA_pv_std_64B_k32", PerVisitStdPCACodec(64, 256, 4), 64))
    codecs.append(("PCA_pv_std_32B_k16_eqrank", PerVisitStdPCACodec(32, 256, 4), 32))
    codecs.append(("SAE_topk_128B_k32_eqrank", m456.SAETopKCodec(128, dict_size=512, n_visits=4, seed=1101), 128))
    codecs.append(("BiBAE_Positron_64B_gram0_noVJP", m456.BiBAEPositronCodec(64, n_visits=4, gram_weight=0.0), 64))
    codecs.append(("VJP_only_2B_k1_rank1", SupervisedVJPPCAOnly(2, 256, 4), 2))
    codecs.append(("VJP_only_32B_k16", SupervisedVJPPCAOnly(32, 256, 4), 32))
    codecs.append(("VJP_only_64B_k32", SupervisedVJPPCAOnly(64, 256, 4), 64))
    codecs.append(("Hybrid_VJP1_PCA31_64B", HybridVJPPlusPCAStd(64, 256, 4, r_vjp=1), 64))
    codecs.append(("Hybrid_VJP16_PCA16_64B", HybridVJPPlusPCAStd(64, 256, 4, r_vjp=16), 64))

    # SAE_topk zero-epoch SVD-init control (strictly 0 Adam steps)
    class SAESVDInitOnly(m456.SAETopKCodec):
        def fit(self, H_tr, lam_tr):
            rng = np.random.default_rng(self.seed + self.wire_bytes)
            Z_list = []
            for v in range(self.n_visits):
                Xv = H_tr[:, v, :].astype(np.float64)
                mu = Xv.mean(axis=0)
                rms = float(np.sqrt(np.mean((Xv - mu) ** 2))) + 1e-8
                self.mu_v[v] = mu.astype(np.float32)
                self.scale_v[v] = np.float32(rms)
                Z_list.append((Xv - mu) / rms)
            Xn = np.vstack(Z_list)
            _, _, vt = np.linalg.svd(Xn, full_matrices=False)
            D_init = np.zeros((self.dict_size, 256), dtype=np.float64)
            D_init[:256] = vt
            rem = self.dict_size - 256
            if rem > 0:
                rr = rng.normal(0.0, 1.0, size=(rem, 256))
                rr -= (rr @ vt[:32].T) @ vt[:32]
                rr /= np.maximum(np.linalg.norm(rr, axis=1, keepdims=True), 1e-12)
                D_init[256:] = rr
            self.W_dec = D_init.astype(np.float32)
            W_enc = D_init.T.copy()
            if rem > 0:
                W_enc[:, 256:] *= 0.35
            self.W_enc = W_enc.astype(np.float32)

    codecs.append(("SAE_topk_64B_k16_0epoch_svdinit", SAESVDInitOnly(64, dict_size=512, n_visits=4, seed=1101), 64))

    # SAE_topk + VJP Gramian whitening (gives SAE exact same readout info BiBAE gets!)
    # Check: if SAE_topk gets G_v whitening (zero Adam or exact same 16 epochs), wait let's do 0-epoch Gramian-weighted SVD atoms
    # so zero extra training, showing pure info asymmetry!
    class SAEGramian0Epoch:
        name = "SAE_gramian_64B_k16_0epoch"
        def __init__(self, wb=64, gram_weight=250.0):
            self.wb = wb
            self.k_active = wb // 4
            self.gw = gram_weight
            self.bibae_ref = m456.BiBAEPositronCodec(wb, n_visits=4, gram_weight=gram_weight)
        def fit(self, H_tr, lam_tr):
            # Compute G_v^{1/2} U (256 orthonormal directions in G_v metric) and use top-k_active coords!
            self.mu_v = np.zeros((4, 256), dtype=np.float32)
            self.scale_v = np.ones(4, dtype=np.float32)
            self.E_v = np.zeros((4, 256, 256), dtype=np.float32)
            self.D_v = np.zeros((4, 256, 256), dtype=np.float32)
            for v in range(4):
                Xv = H_tr[:, v, :].astype(np.float64)
                Lv = lam_tr[:, v, :].astype(np.float64)
                mu = Xv.mean(axis=0); rms = float(np.sqrt(np.mean((Xv - mu) ** 2))) + 1e-8
                Z = (Xv - mu) / rms; Lz = Lv * rms
                sigma = (Z.T @ Z) / len(Xv)
                G_raw = (Lz.T @ Lz) / len(Xv)
                G = np.eye(256) + self.gw * (G_raw / max(float(np.trace(G_raw)) / 256.0, 1e-12))
                gv, gvec = np.linalg.eigh(G); gv = np.maximum(gv, 1e-10)
                Gh = (gvec * np.sqrt(gv)) @ gvec.T
                Gih = (gvec / np.sqrt(gv)) @ gvec.T
                Sw = 0.5 * (Gh @ sigma @ Gh + (Gh @ sigma @ Gh).T)
                sv, svec = np.linalg.eigh(Sw)
                U = svec[:, np.argsort(sv)[::-1]]
                E = Gh @ U; D = U.T @ Gih
                self.mu_v[v] = mu.astype(np.float32); self.scale_v[v] = np.float32(rms)
                self.E_v[v] = E.astype(np.float32); self.D_v[v] = D.astype(np.float32)
        def encode_pack(self, X, v):
            pre = ((X - self.mu_v[v]) / self.scale_v[v]) @ self.E_v[v]
            k = self.k_active
            idx = np.argpartition(np.abs(pre), -k, axis=1)[:, -k:]
            rows = np.arange(X.shape[0])[:, None]
            return idx.astype(np.uint16).tobytes() + pre[rows, idx].astype(np.float16).tobytes()
        def unpack_decode(self, buf, n_rows, v):
            k = self.k_active; half = n_rows * k * 2
            idx = np.frombuffer(buf[:half], dtype=np.uint16).reshape(n_rows, k)
            vals = np.frombuffer(buf[half:], dtype=np.float16).reshape(n_rows, k).astype(np.float32)
            return (np.einsum("nk,nkd->nd", vals, self.D_v[v][idx]) * self.scale_v[v]) + self.mu_v[v]

    codecs.append(("SAE_gramian_64B_k16_0epoch", SAEGramian0Epoch(64, 250.0), 64))

    rows_out: dict[str, Any] = {}
    H_ev = ev["H"]
    delta_ev = ev["delta"]
    y_base = ev["y_base"]
    n_ev, n_v, _ = H_ev.shape

    for label, codec, wb in codecs:
        codec.fit(tr["H"], tr["lam_true"])
        err_rv_cleanbase = np.zeros((n_ev, n_v), dtype=np.float64)  # PR#456 formula: hv + delta_hat
        err_rv_hatbase = np.zeros((n_ev, n_v), dtype=np.float64)    # True compressed replay: y(hhat_pert) - y(hhat_clean)
        tot_rv = dy_true ** 2
        nmse_pv = []
        raw_e = 0.0; raw_t = 0.0
        pv_fc_clean = []; pv_fc_hat = []
        for v in range(n_v):
            hv = H_ev[:, v, :]
            dv = delta_ev[:, v, :]
            bc = codec.encode_pack(hv, v)
            assert len(bc) == n_ev * wb
            hv_hat = codec.unpack_decode(bc, n_ev, v)
            bp = codec.encode_pack(hv + dv, v)
            hp_hat = codec.unpack_decode(bp, n_ev, v)

            hv64 = hv.astype(np.float64); hh64 = hv_hat.astype(np.float64); hph64 = hp_hat.astype(np.float64)
            mu_ev = hv64.mean(axis=0, keepdims=True)
            ev_sq = float(np.sum((hv64 - hh64) ** 2))
            tv_sq = float(np.sum((hv64 - mu_ev) ** 2))
            nmse_pv.append(ev_sq / max(tv_sq, 1e-12))
            raw_e += ev_sq; raw_t += tv_sq

            delta_hat = hph64 - hh64
            dy_c_clean = world.readout_after_visit_perturbation(hv64 + delta_hat, v, ev["c_innovs"]) - y_base
            y_c_base = world.readout_after_visit_perturbation(hh64, v, ev["c_innovs"])
            y_c_pert = world.readout_after_visit_perturbation(hph64, v, ev["c_innovs"])
            dy_c_hat = y_c_pert - y_c_base

            e_c = (dy_c_clean - dy_true[:, v]) ** 2
            e_h = (dy_c_hat - dy_true[:, v]) ** 2
            err_rv_cleanbase[:, v] = e_c
            err_rv_hatbase[:, v] = e_h
            pv_fc_clean.append(1.0 - float(e_c.sum() / max(tot_rv[:, v].sum(), 1e-12)))
            pv_fc_hat.append(1.0 - float(e_h.sum() / max(tot_rv[:, v].sum(), 1e-12)))

        ci_g_clean = _boot_ci_ratio_f_causal(err_rv_cleanbase.sum(axis=1), tot_rv.sum(axis=1))
        ci_g_hat = _boot_ci_ratio_f_causal(err_rv_hatbase.sum(axis=1), tot_rv.sum(axis=1))
        ci_vm_clean = _boot_ci_mean_visit_f_causal(err_rv_cleanbase, tot_rv)

        rows_out[label] = {
            "wire_bytes": wb,
            "r2_raw_pooled": round(1.0 - raw_e / max(raw_t, 1e-12), 6),
            "r2_std_visit_mean": round(1.0 - float(np.mean(nmse_pv)), 6),
            "f_causal_global_cleanbase": ci_g_clean,
            "f_causal_global_hatbase": ci_g_hat,
            "f_causal_visitmean_cleanbase": ci_vm_clean,
            "per_visit_f_causal_cleanbase": [round(x, 6) for x in pv_fc_clean],
            "per_visit_f_causal_hatbase": [round(x, 6) for x in pv_fc_hat],
            "per_visit_1_minus_nmse": [round(1.0 - x, 6) for x in nmse_pv],
        }

    # Check exact match to PR#456 receipt
    r456 = json.loads((EXTRACTED / "pr456" / "data_economics_and_codec_audit.json").read_text())
    cb456 = r456["empirical_cpu_codec_benchmark"]["headline_64B_proof"]
    repro_diffs = {
        "PCA": round(rows_out["PCA_global_64B_orig"]["f_causal_global_cleanbase"]["point"] - cb456["PCA_64B"]["causal_fidelity"], 6),
        "SAE_topk": round(rows_out["SAE_topk_64B_orig_k16"]["f_causal_global_cleanbase"]["point"] - cb456["SAE_topk_64B"]["causal_fidelity"], 6),
        "BAE_fwd": round(rows_out["BAE_fwd_64B_orig"]["f_causal_global_cleanbase"]["point"] - cb456["BAE_fwd_64B"]["causal_fidelity"], 6),
        "BiBAE_Positron": round(rows_out["BiBAE_Positron_64B_orig_g250"]["f_causal_global_cleanbase"]["point"] - cb456["BiBAE_Positron_64B"]["causal_fidelity"], 6),
    }
    print("  PR#456 repro diffs:", repro_diffs)
    for k, v in rows_out.items():
        print(f"  {k:32s} {v['wire_bytes']:3d}B | r2raw={v['r2_raw_pooled']:.4f} r2std={v['r2_std_visit_mean']:.4f} | Fc_g={v['f_causal_global_cleanbase']['point']:.6f} [{v['f_causal_global_cleanbase']['ci95_lo']:.4f},{v['f_causal_global_cleanbase']['ci95_hi']:.4f}] | Fc_hat={v['f_causal_global_hatbase']['point']:.6f}")

    return {
        "vjp_fd_max_rel_err": vjp_fd,
        "vjp_effective_ranks": vjp_ranks,
        "per_visit_dy_true_energy_frac": [round(x / dy_e_tot, 6) for x in dy_e_pv],
        "per_visit_H_centered_energy_frac": [round(x / h_e_tot, 6) for x in h_e_pv],
        "per_visit_scale_ratios_sq": [round(float((s / 0.25) ** 2), 2) for s in world.visit_scales],
        "repro_diffs_vs_committed_receipt": repro_diffs,
        "decoder_param_bytes_uncounted": {
            "GlobalPCA_mu_W_fp32": (256 + 256 * 32) * 4,
            "BAE_fwd_mu_scale_W_fp32": 4 * (256 + 1 + 256 * 32) * 4,
            "BiBAE_mu_scale_E_D_fp32": 4 * (256 + 1 + 2 * 256 * 32) * 4,
            "SAE_mu_scale_Wenc_Wdec_fp32": (4 * (256 + 1) + 2 * 512 * 256) * 4,
        },
        "methods": rows_out,
    }


# ===========================================================================
# PART 2: BPD #457 (0.999993 vs 0.6996) REAL CACHED DATA AUDIT
# ===========================================================================

def _check_splits_integrity(splits: dict[str, dict[str, np.ndarray]], label: str) -> dict[str, Any]:
    root_sets = {sp: set(int(x) for x in d["root_idx"].tolist()) for sp, d in splits.items()}
    overlaps = {
        "train_dev": len(root_sets["train"] & root_sets["dev"]),
        "train_confirm": len(root_sets["train"] & root_sets["confirm"]),
        "dev_confirm": len(root_sets["dev"] & root_sets["confirm"]),
    }
    # Check duplicate exact hidden states across splits (v5 rounded hash)
    v5_hashes = {}
    for sp, d in splits.items():
        hs = set()
        for row in d["H_6"][:, 5, :]:
            hs.add(hashlib.blake2b(np.ascontiguousarray(row).tobytes(), digest_size=8).hexdigest())
        v5_hashes[sp] = hs
    h_overlaps = {
        "train_dev": len(v5_hashes["train"] & v5_hashes["dev"]),
        "train_confirm": len(v5_hashes["train"] & v5_hashes["confirm"]),
        "dev_confirm": len(v5_hashes["dev"] & v5_hashes["confirm"]),
    }
    info = {
        "label": label,
        "keys": {sp: sorted(d.keys()) for sp, d in splits.items()},
        "shapes": {sp: list(d["H_6"].shape) for sp, d in splits.items()},
        "n_unique_roots": {sp: len(s) for sp, s in root_sets.items()},
        "root_idx_ranges": {sp: [min(s), max(s)] for sp, s in root_sets.items()},
        "root_overlaps": overlaps,
        "exact_v5_hidden_overlaps": h_overlaps,
    }
    # Also check variant counts and root pairing
    for sp, d in splits.items():
        vals, cnts = np.unique(d["variant_idx"], return_counts=True)
        info[f"{sp}_variant_counts"] = {int(k): int(v) for k, v in zip(vals, cnts)}
        if "prompt_sha256" in d or "seed" in d:
            for key in ("seed", "regime"):
                if key in d:
                    info[f"{sp}_{key}_unique"] = len(set(d[key].tolist()))
    return info


class OracleScalarMarginCodec:
    """2 B/visit (1 fp16) oracle readout scalar codec: stores m_v = readout_fn(h_v, v) explicitly."""
    name = "Oracle_2B_scalar_margin"
    def __init__(self, readout_fn, dim: int, n_visits: int) -> None:
        self.readout_fn = readout_fn
        self.dim = dim
        self.n_visits = n_visits
        self.wire_bytes = 2
    def fit(self, H_tr, lam_tr):
        return None
    def encode_pack(self, X, v):
        m = self.readout_fn(X.astype(np.float64), v).astype(np.float16)
        return m.tobytes()
    def eval_margins_only(self, X, v):
        buf = self.encode_pack(X, v)
        assert len(buf) == X.shape[0] * 2
        return np.frombuffer(buf, dtype=np.float16).astype(np.float64)


class LinearRidge1DCodec:
    """2 B/visit (1 fp16) linear projection onto train-only ridge direction w_v (NO lm_head weights)."""
    def __init__(self, dim: int, n_visits: int, w_list: list[np.ndarray], b_list: list[float]) -> None:
        self.dim = dim
        self.n_visits = n_visits
        self.wire_bytes = 2
        self.mu_v = np.zeros((n_visits, dim), dtype=np.float64)
        self.u_v = np.zeros((n_visits, dim), dtype=np.float64)
        self.b_list = b_list
        self.w_list = w_list
        self.name = "Ridge_1D_2B"
    def fit(self, H_tr: np.ndarray, lam_tr=None):
        for v in range(self.n_visits):
            self.mu_v[v] = H_tr[:, v, :].astype(np.float64).mean(axis=0)
            w = self.w_list[v]
            self.u_v[v] = w / max(float(np.linalg.norm(w)), 1e-12)
    def encode_pack(self, X: np.ndarray, v: int) -> bytes:
        z = ((X.astype(np.float64) - self.mu_v[v]) @ self.u_v[v]).astype(np.float16)
        return z.tobytes()
    def unpack_decode(self, buf: bytes, n_rows: int, v: int) -> np.ndarray:
        z = np.frombuffer(buf, dtype=np.float16).reshape(n_rows).astype(np.float64)
        return (z[:, None] * self.u_v[v][None, :] + self.mu_v[v]).astype(np.float32)


def _eval_nb43_or_inky_codec(
    *,
    codec: Any,
    wire_bytes: int,
    split_data: dict[str, np.ndarray],
    readout_fn,
    dim: int,
    idx_o: np.ndarray,
    idx_f: np.ndarray,
    pair_roots: np.ndarray,
    stored_margins: np.ndarray | None = None,
    alt_readout_fn=None,
) -> dict[str, Any]:
    H = split_data["H_6"].astype(np.float32)
    n_plays, n_visits, _ = H.shape
    uniq_roots = np.unique(pair_roots)
    n_r = len(uniq_roots)
    root_map = {int(r): i for i, r in enumerate(uniq_roots)}
    pair_rpos = np.array([root_map[int(r)] for r in pair_roots], dtype=np.int64)

    err_rv_clean = np.zeros((n_r, n_visits), dtype=np.float64)
    err_rv_hat = np.zeros((n_r, n_visits), dtype=np.float64)
    tot_rv = np.zeros((n_r, n_visits), dtype=np.float64)
    err_rv_live = np.zeros((n_r, n_visits), dtype=np.float64)
    tot_rv_live = np.zeros((n_r, n_visits), dtype=np.float64)
    err_rv_alt = np.zeros((n_r, n_visits), dtype=np.float64)
    tot_rv_alt = np.zeros((n_r, n_visits), dtype=np.float64)

    pv_r2 = []
    pv_tv = []
    pv_vflip_cnt = []
    pv_vflip_vs_stored_cnt = []
    pv_true_swap_flips = []
    pv_rec_swap_flips = []
    pv_fc_clean = []
    pv_fc_hat = []
    pv_fc_live = []
    pv_fc_alt = []
    pv_mrec = []

    for v in range(n_visits):
        hv = H[:, v, :]
        buf = codec.encode_pack(hv, v)
        assert len(buf) == n_plays * wire_bytes
        hh = codec.unpack_decode(buf, n_plays, v).astype(np.float64)
        hv64 = hv.astype(np.float64)
        mu_v = hv64.mean(axis=0, keepdims=True)
        nmse_v = float(np.sum((hv64 - hh) ** 2) / max(np.sum((hv64 - mu_v) ** 2), 1e-12))
        pv_r2.append(1.0 - nmse_v)

        m_orig = readout_fn(hv64, v)
        m_hat = readout_fn(hh, v)
        p_orig = 1.0 / (1.0 + np.exp(-np.clip(m_orig, -40.0, 40.0)))
        p_hat = 1.0 / (1.0 + np.exp(-np.clip(m_hat, -40.0, 40.0)))
        pv_tv.append(float(np.mean(np.abs(p_hat - p_orig))))
        pv_vflip_cnt.append(int(np.sum((m_hat > 0.0) != (m_orig > 0.0))))
        if stored_margins is not None:
            mst = stored_margins[:, v].astype(np.float64)
            pv_vflip_vs_stored_cnt.append(int(np.sum((m_hat > 0.0) != (mst > 0.0))))

        # Counterfactual swap patching
        m_o = m_orig[idx_o]; m_f = m_orig[idx_f]
        dm_true = m_f - m_o
        dh_hat = hh[idx_f] - hh[idx_o]
        m_patched = readout_fn(hv64[idx_o] + dh_hat, v)
        dm_clean = m_patched - m_o
        dm_hat = m_hat[idx_f] - m_hat[idx_o]

        ec = (dm_clean - dm_true) ** 2
        eh = (dm_hat - dm_true) ** 2
        tv = dm_true ** 2
        np.add.at(err_rv_clean[:, v], pair_rpos, ec)
        np.add.at(err_rv_hat[:, v], pair_rpos, eh)
        np.add.at(tot_rv[:, v], pair_rpos, tv)
        pv_fc_clean.append(1.0 - float(ec.sum() / max(tv.sum(), 1e-12)))
        pv_fc_hat.append(1.0 - float(eh.sum() / max(tv.sum(), 1e-12)))
        pv_mrec.append(float(np.sum(dm_clean * np.sign(dm_true)) / max(np.sum(np.abs(dm_true)), 1e-12)))

        tfm = (m_f > 0.0) != (m_o > 0.0)
        cfm = (m_patched > 0.0) != (m_o > 0.0)
        pv_true_swap_flips.append(int(np.sum(tfm)))
        pv_rec_swap_flips.append(int(np.sum(tfm & cfm)))

        if stored_margins is not None:
            dm_live = stored_margins[idx_f, v].astype(np.float64) - stored_margins[idx_o, v].astype(np.float64)
            el = (dm_clean - dm_live) ** 2
            tl = dm_live ** 2
            np.add.at(err_rv_live[:, v], pair_rpos, el)
            np.add.at(tot_rv_live[:, v], pair_rpos, tl)
            pv_fc_live.append(1.0 - float(el.sum() / max(tl.sum(), 1e-12)))

        if alt_readout_fn is not None:
            ma_o = alt_readout_fn(hv64[idx_o], v)
            ma_f = alt_readout_fn(hv64[idx_f], v)
            dma_true = ma_f - ma_o
            dma_hat = alt_readout_fn(hv64[idx_o] + dh_hat, v) - ma_o
            ea = (dma_hat - dma_true) ** 2
            ta = dma_true ** 2
            np.add.at(err_rv_alt[:, v], pair_rpos, ea)
            np.add.at(tot_rv_alt[:, v], pair_rpos, ta)
            pv_fc_alt.append(1.0 - float(ea.sum() / max(ta.sum(), 1e-12)))

    out = {
        "wire_bytes": wire_bytes,
        "r2_std": round(float(np.mean(pv_r2)), 6),
        "per_visit_r2": [round(x, 6) for x in pv_r2],
        "v5_tv_mean": round(pv_tv[5], 6),
        "v5_verdict_flips_vs_readout": f"{pv_vflip_cnt[5]}/{n_plays}",
        "all6_verdict_flips_vs_readout": f"{sum(pv_vflip_cnt)}/{n_plays * n_visits}",
        "pv_verdict_flips_vs_readout": pv_vflip_cnt,
        "pv_true_swap_flips": pv_true_swap_flips,
        "pv_rec_swap_flips": pv_rec_swap_flips,
        "all6_f_causal_cleanbase": _boot_ci_mean_visit_f_causal(err_rv_clean, tot_rv),
        "all6_f_causal_hatbase": _boot_ci_mean_visit_f_causal(err_rv_hat, tot_rv),
        "pv_f_causal_cleanbase": [round(x, 6) for x in pv_fc_clean],
        "pv_f_causal_hatbase": [round(x, 6) for x in pv_fc_hat],
        "all6_margin_recovery": round(float(np.mean(pv_mrec)), 6),
        "_err_rv_clean": err_rv_clean,
        "_tot_rv": tot_rv,
    }
    if stored_margins is not None:
        out["v5_verdict_flips_vs_stored"] = f"{pv_vflip_vs_stored_cnt[5]}/{n_plays}"
        out["all6_f_causal_vs_stored_dm"] = _boot_ci_mean_visit_f_causal(err_rv_live, tot_rv_live)
        out["pv_f_causal_vs_stored_dm"] = [round(x, 6) for x in pv_fc_live]
        out["_err_rv_live"] = err_rv_live
        out["_tot_rv_live"] = tot_rv_live
    if alt_readout_fn is not None:
        out["all6_f_causal_alt_readout"] = _boot_ci_mean_visit_f_causal(err_rv_alt, tot_rv_alt)
        out["pv_f_causal_alt_readout"] = [round(x, 6) for x in pv_fc_alt]
    return out


def audit_pr457() -> dict[str, Any]:
    print("\n=== Auditing BPD #457 (0.999993 vs 0.6996 & real cached .npz) ===")
    m457 = _load_mod("m457", EXTRACTED / "pr457" / "audit_real_codec_causal_fidelity.py")
    r457 = json.loads((EXTRACTED / "pr457" / "real_codec_causal_fidelity.json").read_text())

    # 1. Load nb43
    nb_dir = _guard_path(CENTIPEDE_DIR / "nb43")
    rw = np.load(_guard_path(nb_dir / "frozen_readout_weights.npz"), allow_pickle=False)
    lm_head_tf = rw["lm_head_tf"].astype(np.float64)
    norm_w = rw["norm_weight"].astype(np.float64)
    w_diff = lm_head_tf[0] - lm_head_tf[1]
    nb_splits = {}
    for sp, fn in (("train", "nb43_full_train_dev_train.npz"), ("dev", "nb43_full_train_dev_dev.npz"), ("confirm", "nb43_full_confirm_confirm.npz")):
        fp = _guard_path(nb_dir / fn)
        with np.load(fp, allow_pickle=False) as d:
            nb_splits[sp] = {k: d[k].copy() for k in d.files}
    nb_int = _check_splits_integrity(nb_splits, "nb43")
    print("  nb43 integrity overlaps:", nb_int["root_overlaps"], "v5_hidden_overlaps:", nb_int["exact_v5_hidden_overlaps"])

    tr, cf = nb_splits["train"], nb_splits["confirm"]
    dim_nb = 3072
    H_tr = tr["H_6"].astype(np.float32)
    lam_tr = np.zeros_like(H_tr, dtype=np.float32)
    vjp_ranks_nb = []
    for v in range(6):
        lam_tr[:, v, :] = m457.nb43_native_vjp(H_tr[:, v, :], v, w_diff, norm_w).astype(np.float32)
        Lv = lam_tr[:, v, :].astype(np.float64)
        _, s, _ = np.linalg.svd(Lv[:400], full_matrices=False)
        e = s ** 2
        er = float(np.exp(-np.sum((e / e.sum()) * np.log(e / e.sum() + 1e-30))))
        vjp_ranks_nb.append({
            "visit": v,
            "effective_rank_n400": round(er, 4),
            "top1_energy_frac": round(float(e[0] / e.sum()), 8),
            "top2_energy_frac": round(float(e[:2].sum() / e.sum()), 8),
            "sv2_over_sv1": round(float(s[1] / s[0]), 6),
        })
    print("  nb43 lam_tr ranks:", vjp_ranks_nb)

    def nb_readout(h, v):
        return m457.nb43_native_margin(h, v, w_diff, norm_w)

    # Check raw H_6 readout vs stored BF16 margins flip count on nb43 confirm!
    raw_vs_stored = []
    for v in range(6):
        m_nat = nb_readout(cf["H_6"][:, v, :].astype(np.float64), v)
        m_st = cf["margins"][:, v].astype(np.float64)
        raw_vs_stored.append({
            "visit": v,
            "flips_raw_vs_stored": f"{int(np.sum((m_nat > 0.0) != (m_st > 0.0)))}/{len(m_st)}",
            "mae": round(float(np.mean(np.abs(m_nat - m_st))), 6),
            "corr": round(float(np.corrcoef(m_nat, m_st)[0, 1]), 6),
        })

    # Precompute PCA / SAE subspace
    Xpool_tr = H_tr.reshape(-1, dim_nb).astype(np.float64)
    mu_g = Xpool_tr.mean(axis=0)
    _, Vt_g = m457._fast_top_svd(Xpool_tr - mu_g, 128, seed=42)
    sae_precomp = m457._precompute_sae_subspace(H_tr, sub_dim=256, seed=1101)

    # Also fit a disjoint-half NON-lm_head Ridge readout on nb43 train (roots 0..249 vs 250..499) for anti-circularity test!
    u_nb_tr = sorted(np.unique(tr["root_idx"]).tolist())
    mid = len(u_nb_tr) // 2
    m_A = np.isin(tr["root_idx"], u_nb_tr[:mid])
    m_B = np.isin(tr["root_idx"], u_nb_tr[mid:])
    nb_wA, nb_bA, nb_wB, nb_bB, nb_cos_AB = [], [], [], [], []
    nb_lamA = np.zeros_like(H_tr, dtype=np.float32)
    for v in range(6):
        wA, bA, _ = m457.fit_ridge_cv_train_only(tr["H_6"][m_A, v, :], tr["margins"][m_A, v], tr["root_idx"][m_A])
        wB, bB, _ = m457.fit_ridge_cv_train_only(tr["H_6"][m_B, v, :], tr["margins"][m_B, v], tr["root_idx"][m_B])
        nb_wA.append(wA); nb_bA.append(bA); nb_wB.append(wB); nb_bB.append(bB)
        nb_cos_AB.append(round(float(np.dot(wA, wB) / (np.linalg.norm(wA) * np.linalg.norm(wB) + 1e-12)), 4))
        nb_lamA[:, v, :] = np.broadcast_to(wA[None, :].astype(np.float32), (len(H_tr), dim_nb))
    # Also cosine between ridge wA and exact frozen w_diff (on v5)
    cos_wA_wdiff_v5 = float(np.dot(nb_wA[5], w_diff) / (np.linalg.norm(nb_wA[5]) * np.linalg.norm(w_diff)))

    # Also build an orthogonal-to-w_diff random/semantic test readout (top-PC of rewrite deltas on train!)
    v0 = np.where(tr["variant_idx"] == 0)[0]
    v2 = np.where(tr["variant_idx"] == 2)[0]
    alt_dirs = []
    for v in range(6):
        d_rew = (tr["H_6"][v2, v, :] - tr["H_6"][v0, v, :]).astype(np.float64)
        # Project out w_diff (and norm_w*w_diff) to measure non-target causal/rewrite subspace retention!
        g_vec = w_diff if v in (2, 5) else (norm_w * w_diff)
        gu = g_vec / np.linalg.norm(g_vec)
        d_orth = d_rew - np.outer(d_rew @ gu, gu)
        _, vt_r = m457._fast_top_svd(d_orth, 1, seed=900 + v)
        alt_dirs.append(vt_r[0])

    def nb_alt_readout(h, v):
        return np.asarray(h, dtype=np.float64) @ alt_dirs[v]

    idx_o, idx_f = m457._pair_indices(cf["root_idx"], cf["variant_idx"])
    pair_roots = cf["root_idx"][idx_o]

    # Evaluate Oracle 2B scalar margin codec separately
    oc = OracleScalarMarginCodec(nb_readout, dim_nb, 6)
    oc_pv_fc = []
    oc_v5_flips = 0
    oc_v5_tv = 0.0
    for v in range(6):
        hv64 = cf["H_6"][:, v, :].astype(np.float64)
        m_orig = nb_readout(hv64, v)
        m_hat = oc.eval_margins_only(hv64, v)
        dm_t = m_orig[idx_f] - m_orig[idx_o]
        dm_h = m_hat[idx_f] - m_hat[idx_o]
        oc_pv_fc.append(round(_f_causal_from_arrays(dm_h, dm_t), 6))
        if v == 5:
            p_o = 1.0 / (1.0 + np.exp(-np.clip(m_orig, -40, 40)))
            p_h = 1.0 / (1.0 + np.exp(-np.clip(m_hat, -40, 40)))
            oc_v5_tv = float(np.mean(np.abs(p_h - p_o)))
            oc_v5_flips = int(np.sum((m_hat > 0.0) != (m_orig > 0.0)))

    # Codecs to evaluate on nb43 confirm
    nb_codecs: list[tuple[str, Any, int]] = [
        ("PCA_global_64B_orig", m457.GlobalPCACodec(64, dim_nb, mu_g, Vt_g), 64),
        ("PCA_pv_std_64B_k32", PerVisitStdPCACodec(64, dim_nb, 6), 64),
        ("PCA_pv_std_32B_k16_eqrank", PerVisitStdPCACodec(32, dim_nb, 6), 32),
        ("SAE_topk_64B_orig_k16", m457.SAETopKCodec(64, dim_nb, 6, dict_size=512, sub_dim=256, seed=1101), 64),
        ("SAE_topk_128B_k32_eqrank", m457.SAETopKCodec(128, dim_nb, 6, dict_size=512, sub_dim=256, seed=1101), 128),
        ("BAE_fwd_64B_orig", m457.BAEForwardCodec(64, dim_nb, 6), 64),
        ("BiBAE_Positron_64B_orig_g250", m457.BiBAEPositronCodec(64, dim_nb, 6, gram_weight=250.0), 64),
        ("BiBAE_Positron_64B_gram0_noVJP", m457.BiBAEPositronCodec(64, dim_nb, 6, gram_weight=0.0), 64),
        ("BiBAE_Positron_64B_ridgeA_g250", m457.BiBAEPositronCodec(64, dim_nb, 6, gram_weight=250.0), 64),
        ("Ridge_1D_2B_wA", LinearRidge1DCodec(dim_nb, 6, nb_wA, nb_bA), 2),
        ("Hybrid_wA1_PCA31_64B", HybridVJPPlusPCAStd(64, dim_nb, 6, r_vjp=1), 64),
        ("Hybrid_VJP1_PCA31_64B", HybridVJPPlusPCAStd(64, dim_nb, 6, r_vjp=1), 64),
    ]

    nb_res = {}
    nb_raw_errs = {}
    for label, c, wb in nb_codecs:
        if isinstance(c, m457.SAETopKCodec):
            c.fit(H_tr, lam_tr, precomp_std=sae_precomp)
        elif label in ("BiBAE_Positron_64B_ridgeA_g250", "Hybrid_wA1_PCA31_64B"):
            c.fit(H_tr, nb_lamA)
        else:
            c.fit(H_tr, lam_tr)
        r = _eval_nb43_or_inky_codec(
            codec=c, wire_bytes=wb, split_data=cf, readout_fn=nb_readout, dim=dim_nb,
            idx_o=idx_o, idx_f=idx_f, pair_roots=pair_roots, stored_margins=cf["margins"],
            alt_readout_fn=nb_alt_readout,
        )
        nb_raw_errs[label] = (r.pop("_err_rv_clean"), r.pop("_tot_rv"), r.pop("_err_rv_live"), r.pop("_tot_rv_live"))
        nb_res[label] = r
        print(f"  nb43 {label:32s} {wb:3d}B | r2={r['r2_std']:.4f} | all6_Fc={r['all6_f_causal_cleanbase']['point']:.6f} [{r['all6_f_causal_cleanbase']['ci95_lo']:.4f},{r['all6_f_causal_cleanbase']['ci95_hi']:.4f}] | v5_Fc={r['pv_f_causal_cleanbase'][5]:.6f} | v5_tv={r['v5_tv_mean']:.6f} | v5_flip={r['v5_verdict_flips_vs_readout']} | alt_Fc={r['all6_f_causal_alt_readout']['point']:.4f}")

    # Exact PR#457 nb43 repro diffs
    nb_ref = r457["models"]["nanbeige_43_3b"]["headline_64B_comparison"]["confirm"]
    nb_repro_diffs = {
        "PCA": round(nb_res["PCA_global_64B_orig"]["all6_f_causal_cleanbase"]["point"] - nb_ref["PCA"]["all6_f_causal_mean"], 6),
        "SAE_topk": round(nb_res["SAE_topk_64B_orig_k16"]["all6_f_causal_cleanbase"]["point"] - nb_ref["SAE_topk"]["all6_f_causal_mean"], 6),
        "BAE_fwd": round(nb_res["BAE_fwd_64B_orig"]["all6_f_causal_cleanbase"]["point"] - nb_ref["BAE_fwd"]["all6_f_causal_mean"], 6),
        "BiBAE_Positron": round(nb_res["BiBAE_Positron_64B_orig_g250"]["all6_f_causal_cleanbase"]["point"] - nb_ref["BiBAE_Positron"]["all6_f_causal_mean"], 6),
    }

    # Check paired diff CIs on nb43
    nb_paired = {
        "BiBAE_vs_SAE_k16": _boot_ci_diff_mean_visit_f_causal(nb_raw_errs["BiBAE_Positron_64B_orig_g250"][0], nb_raw_errs["SAE_topk_64B_orig_k16"][0], nb_raw_errs["BiBAE_Positron_64B_orig_g250"][1]),
        "BiBAE_vs_PCA_pv_std": _boot_ci_diff_mean_visit_f_causal(nb_raw_errs["BiBAE_Positron_64B_orig_g250"][0], nb_raw_errs["PCA_pv_std_64B_k32"][0], nb_raw_errs["BiBAE_Positron_64B_orig_g250"][1]),
        "BiBAE_vs_Hybrid_VJP1_PCA31": _boot_ci_diff_mean_visit_f_causal(nb_raw_errs["BiBAE_Positron_64B_orig_g250"][0], nb_raw_errs["Hybrid_VJP1_PCA31_64B"][0], nb_raw_errs["BiBAE_Positron_64B_orig_g250"][1]),
        "BiBAE_gram0_vs_BAE_fwd": _boot_ci_diff_mean_visit_f_causal(nb_raw_errs["BiBAE_Positron_64B_gram0_noVJP"][0], nb_raw_errs["BAE_fwd_64B_orig"][0], nb_raw_errs["BiBAE_Positron_64B_orig_g250"][1]),
        "SAE_k32_128B_vs_PCA_pv_std_64B": _boot_ci_diff_mean_visit_f_causal(nb_raw_errs["SAE_topk_128B_k32_eqrank"][0], nb_raw_errs["PCA_pv_std_64B_k32"][0], nb_raw_errs["BiBAE_Positron_64B_orig_g250"][1]),
        "BiBAE_ridgeA_vs_Hybrid_wA1_live": _boot_ci_diff_mean_visit_f_causal(nb_raw_errs["BiBAE_Positron_64B_ridgeA_g250"][2], nb_raw_errs["Hybrid_wA1_PCA31_64B"][2], nb_raw_errs["BiBAE_Positron_64B_orig_g250"][3]),
    }

    # Check non-zero v5 TV / flips even for Ridge_1D_2B_wA vs stored BF16 margins!
    # 2. Load inky_ndif
    in_dir = _guard_path(CENTIPEDE_DIR / "inky_ndif")
    in_splits = {}
    for sp, fn in (("train", "inky_ndif_full_train.npz"), ("dev", "inky_ndif_full_dev.npz"), ("confirm", "inky_ndif_full_confirm.npz")):
        fp = _guard_path(in_dir / fn)
        with np.load(fp, allow_pickle=False) as d:
            in_splits[sp] = {k: d[k].copy() for k in d.files}
    in_int = _check_splits_integrity(in_splits, "inky_ndif")
    print("  inky integrity overlaps:", in_int["root_overlaps"], "v5_hidden_overlaps:", in_int["exact_v5_hidden_overlaps"])

    itr, icf = in_splits["train"], in_splits["confirm"]
    dim_in = 2304
    mA_i = itr["root_idx"] < 32
    mB_i = itr["root_idx"] >= 32
    wA_i, bA_i, wB_i, bB_i, cos_AB_i = [], [], [], [], []
    lamA_i = np.zeros_like(itr["H_6"], dtype=np.float32)
    for v in range(6):
        wA, bA, _ = m457.fit_ridge_cv_train_only(itr["H_6"][mA_i, v, :], itr["margins"][mA_i, v], itr["root_idx"][mA_i])
        wB, bB, _ = m457.fit_ridge_cv_train_only(itr["H_6"][mB_i, v, :], itr["margins"][mB_i, v], itr["root_idx"][mB_i])
        wA_i.append(wA); bA_i.append(bA); wB_i.append(wB); bB_i.append(bB)
        cos_AB_i.append(round(float(np.dot(wA, wB) / (np.linalg.norm(wA) * np.linalg.norm(wB) + 1e-12)), 4))
        lamA_i[:, v, :] = np.broadcast_to(wA[None, :].astype(np.float32), (len(itr["H_6"]), dim_in))

    def inky_wB_readout(h, v):
        return np.asarray(h, dtype=np.float64) @ wB_i[v] + bB_i[v]

    # Full-train readout (for checking exact PR#457 inky 1.0000 circularity!)
    wFull_i, bFull_i = [], []
    lamFull_i = np.zeros_like(itr["H_6"], dtype=np.float32)
    for v in range(6):
        wf, bf, _ = m457.fit_ridge_cv_train_only(itr["H_6"][:, v, :], itr["margins"][:, v], itr["root_idx"])
        wFull_i.append(wf); bFull_i.append(bf)
        lamFull_i[:, v, :] = np.broadcast_to(wf[None, :].astype(np.float32), (len(itr["H_6"]), dim_in))

    idx_o_i, idx_f_i = m457._pair_indices(icf["root_idx"], icf["variant_idx"])
    pair_roots_i = icf["root_idx"][idx_o_i]
    Xpool_i = itr["H_6"].reshape(-1, dim_in).astype(np.float64)
    mu_gi = Xpool_i.mean(axis=0)
    _, Vt_gi = m457._fast_top_svd(Xpool_i - mu_gi, 128, seed=42)
    sae_pre_i = m457._precompute_sae_subspace(itr["H_6"].astype(np.float32), sub_dim=256, seed=1101)

    in_codecs = [
        ("PCA_global_64B_orig", m457.GlobalPCACodec(64, dim_in, mu_gi, Vt_gi), 64, "A"),
        ("PCA_pv_std_64B_k32", PerVisitStdPCACodec(64, dim_in, 6), 64, "A"),
        ("SAE_topk_64B_orig_k16", m457.SAETopKCodec(64, dim_in, 6, dict_size=512, sub_dim=256, seed=1101), 64, "A"),
        ("SAE_topk_128B_k32_eqrank", m457.SAETopKCodec(128, dim_in, 6, dict_size=512, sub_dim=256, seed=1101), 128, "A"),
        ("BAE_fwd_64B_orig", m457.BAEForwardCodec(64, dim_in, 6), 64, "A"),
        ("BiBAE_Positron_64B_gram0_noVJP", m457.BiBAEPositronCodec(64, dim_in, 6, gram_weight=0.0), 64, "A"),
        ("BiBAE_Positron_64B_halfA_g250", m457.BiBAEPositronCodec(64, dim_in, 6, gram_weight=250.0), 64, "A"),
        ("BiBAE_Positron_64B_full_g250", m457.BiBAEPositronCodec(64, dim_in, 6, gram_weight=250.0), 64, "full"),
        ("Ridge_1D_2B_halfA", LinearRidge1DCodec(dim_in, 6, wA_i, bA_i), 2, "A"),
        ("Hybrid_wA1_PCA31_64B", HybridVJPPlusPCAStd(64, dim_in, 6, r_vjp=1), 64, "A"),
    ]
    in_res = {}
    in_raw_errs = {}
    H_itr = itr["H_6"].astype(np.float32)
    for label, c, wb, mode in in_codecs:
        lam_use = lamFull_i if mode == "full" else lamA_i
        if isinstance(c, m457.SAETopKCodec):
            c.fit(H_itr, lam_use, precomp_std=sae_pre_i)
        else:
            c.fit(H_itr, lam_use)
        r = _eval_nb43_or_inky_codec(
            codec=c, wire_bytes=wb, split_data=icf, readout_fn=inky_wB_readout, dim=dim_in,
            idx_o=idx_o_i, idx_f=idx_f_i, pair_roots=pair_roots_i, stored_margins=icf["margins"],
        )
        in_raw_errs[label] = (r.pop("_err_rv_clean"), r.pop("_tot_rv"), r.pop("_err_rv_live"), r.pop("_tot_rv_live"))
        in_res[label] = r
        print(f"  inky {label:32s} {wb:3d}B | r2={r['r2_std']:.4f} | vs_wB={r['all6_f_causal_cleanbase']['point']:.4f} [{r['all6_f_causal_cleanbase']['ci95_lo']:.4f},{r['all6_f_causal_cleanbase']['ci95_hi']:.4f}] | vs_live={r['all6_f_causal_vs_stored_dm']['point']:.4f} [{r['all6_f_causal_vs_stored_dm']['ci95_lo']:.4f},{r['all6_f_causal_vs_stored_dm']['ci95_hi']:.4f}] | v5_tv={r['v5_tv_mean']:.5f}")

    in_paired_live = {
        "BiBAE_halfA_vs_BAE_fwd": _boot_ci_diff_mean_visit_f_causal(in_raw_errs["BiBAE_Positron_64B_halfA_g250"][2], in_raw_errs["BAE_fwd_64B_orig"][2], in_raw_errs["BAE_fwd_64B_orig"][3]),
        "BiBAE_halfA_vs_PCA_pv_std": _boot_ci_diff_mean_visit_f_causal(in_raw_errs["BiBAE_Positron_64B_halfA_g250"][2], in_raw_errs["PCA_pv_std_64B_k32"][2], in_raw_errs["BAE_fwd_64B_orig"][3]),
        "BiBAE_halfA_vs_SAE_k16": _boot_ci_diff_mean_visit_f_causal(in_raw_errs["BiBAE_Positron_64B_halfA_g250"][2], in_raw_errs["SAE_topk_64B_orig_k16"][2], in_raw_errs["BAE_fwd_64B_orig"][3]),
        "BiBAE_halfA_vs_Ridge_1D_2B": _boot_ci_diff_mean_visit_f_causal(in_raw_errs["BiBAE_Positron_64B_halfA_g250"][2], in_raw_errs["Ridge_1D_2B_halfA"][2], in_raw_errs["BAE_fwd_64B_orig"][3]),
        "BiBAE_halfA_vs_Hybrid_wA1_PCA31": _boot_ci_diff_mean_visit_f_causal(in_raw_errs["BiBAE_Positron_64B_halfA_g250"][2], in_raw_errs["Hybrid_wA1_PCA31_64B"][2], in_raw_errs["BAE_fwd_64B_orig"][3]),
        "Ridge_1D_2B_vs_BAE_fwd": _boot_ci_diff_mean_visit_f_causal(in_raw_errs["Ridge_1D_2B_halfA"][2], in_raw_errs["BAE_fwd_64B_orig"][2], in_raw_errs["BAE_fwd_64B_orig"][3]),
        "SAE_k32_128B_vs_PCA_pv_std_64B": _boot_ci_diff_mean_visit_f_causal(in_raw_errs["SAE_topk_128B_k32_eqrank"][2], in_raw_errs["PCA_pv_std_64B_k32"][2], in_raw_errs["BAE_fwd_64B_orig"][3]),
    }
    print("  inky paired diffs vs live NDIF dm:", json.dumps(in_paired_live, indent=2))

    return {
        "nb43_integrity": nb_int,
        "nb43_vjp_effective_ranks": vjp_ranks_nb,
        "nb43_raw_readout_vs_stored_bf16": raw_vs_stored,
        "nb43_ridge_cos_AB": nb_cos_AB,
        "nb43_cos_wA_wdiff_v5": round(cos_wA_wdiff_v5, 5),
        "nb43_oracle_2B_scalar_margin": {"pv_f_causal": oc_pv_fc, "all6_f_causal": round(float(np.mean(oc_pv_fc)), 6), "v5_tv": round(oc_v5_tv, 6), "v5_flips": f"{oc_v5_flips}/{len(cf['H_6'])}"},
        "nb43_repro_diffs_vs_committed_receipt": nb_repro_diffs,
        "nb43_methods_confirm": nb_res,
        "nb43_paired_diffs_confirm": nb_paired,
        "inky_integrity": in_int,
        "inky_ridge_cos_AB": cos_AB_i,
        "inky_methods_confirm_vs_wB_and_live": in_res,
        "inky_paired_diffs_vs_live_ndif_dm": in_paired_live,
    }


# ===========================================================================
# PART 3: BPD #464 (strandB3) SHARD OVERLAP & PR #457 / #480 CHECKS
# ===========================================================================

def audit_pr464_and_pr457_obs_and_pr480() -> dict[str, Any]:
    print("\n=== Auditing PR #464 shard overlap, PR #457 obs H2H, PR #480 test counts ===")
    out: dict[str, Any] = {}
    for name in ("nb43_dev_sample_shard", "inky_dev_sample_shard"):
        raw = subprocess.check_output([
            "git", "-C", str(BPD_REPO), "show",
            f"1df4595bc3c46671ec05e2db5316c45136761ab5:mechinterp/bpd/experiments/beholder_hive_02/receipts/exported_hive_shards/{name}/records.jsonl"
        ]).decode("utf-8")
        recs = [json.loads(ln) for ln in raw.splitlines() if ln.strip()]
        units = {}
        seeds = set()
        rids = set()
        for r in recs:
            u = r["root"]["independent_unit"]
            rid = r["root"]["root_id"]
            sd = r["root"]["seed"]
            seeds.add(sd)
            rids.add(rid)
            units.setdefault(u, set()).add(rid)
        multi_rid_per_unit = {u: sorted(rs) for u, rs in units.items() if len(rs) > 1}
        out[name] = {
            "n_records": len(recs),
            "n_unique_root_id": len(rids),
            "n_unique_independent_unit": len(units),
            "n_unique_seed": len(seeds),
            "units_with_multiple_root_ids_count": len(multi_rid_per_unit),
            "sample_unit_mapping": {u: sorted(rs) for u, rs in list(units.items())[:3]},
        }
        print(f"  {name}: recs={len(recs)} root_ids={len(rids)} units={len(units)} seeds={len(seeds)} multi={len(multi_rid_per_unit)}")

    # PR#457 observer H2H receipt summary check
    obs = json.loads((EXTRACTED / "pr457" / "real_observer_head_to_head.json").read_text())
    out["pr457_obs_keys"] = list(obs.keys())
    if "nanbeige_43_3b" in obs:
        out["pr457_obs_nb43_splits"] = obs["nanbeige_43_3b"].get("split_sizes")
    elif "cohorts" in obs:
        out["pr457_obs_cohorts_keys"] = list(obs["cohorts"].keys())

    # PR#480 exact test metrics & counts
    q = json.loads(subprocess.check_output([
        "git", "-C", str(BPD_REPO), "show",
        "024613e37214d545fec556aa512e4931dad4f56f:research/nanbeholder_qual_01/receipts/qual_01_results.json"
    ]))
    pr480_arms = {}
    for arm, d in q["arms_100pct"].items():
        t = d["test"]
        pr480_arms[arm] = {
            "n_test_pairs": t.get("n_pairs") or t.get("n"),
            "env_id_floor_acc": round(t["env_id_floor_acc"], 6),
            "sel_dm_acc": round(t["sel_dm_acc"], 6),
            "sel_util_acc": round(t["sel_util_acc"], 6),
            "mean_within_env_r_dmargin": round(t["mean_within_env_r_dmargin"], 6),
            "mean_within_env_r_dh": round(t["mean_within_env_r_dh"], 6),
            "delta_sel_dm_vs_floor_examples_on_244": round((t["sel_dm_acc"] - t["env_id_floor_acc"]) * 244, 3),
        }
    out["pr480_arms_100pct"] = pr480_arms
    print("  PR#480 arms_100pct:", json.dumps(pr480_arms, indent=2))
    return out


def _extract_pinned(bpd_repo: Path, dst: Path) -> None:
    items = [
        ("4da8067dc8d968f9e0e4c0557ce6dbc5981d282c", "mechinterp/bpd/experiments/beholder01/data_economics_and_codec_audit.py", "pr456/data_economics_and_codec_audit.py"),
        ("4da8067dc8d968f9e0e4c0557ce6dbc5981d282c", "mechinterp/bpd/experiments/beholder01/receipts/data_economics_and_codec_audit.json", "pr456/data_economics_and_codec_audit.json"),
        ("1df4595bc3c46671ec05e2db5316c45136761ab5", "mechinterp/bpd/experiments/beholder_hive_02/audit_real_codec_causal_fidelity.py", "pr457/audit_real_codec_causal_fidelity.py"),
        ("1df4595bc3c46671ec05e2db5316c45136761ab5", "mechinterp/bpd/experiments/beholder_hive_02/receipts/real_codec_causal_fidelity.json", "pr457/real_codec_causal_fidelity.json"),
        ("1df4595bc3c46671ec05e2db5316c45136761ab5", "mechinterp/bpd/experiments/beholder_hive_02/receipts/real_observer_head_to_head.json", "pr457/real_observer_head_to_head.json"),
    ]
    for rev, rp, outp in items:
        p = dst / outp
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(subprocess.check_output(["git", "-C", str(bpd_repo), "show", f"{rev}:{rp}"]))


def main() -> None:
    import argparse, tempfile
    global EXTRACTED, CENTIPEDE_DIR, BPD_REPO, OUT_JSON
    ap = argparse.ArgumentParser(description="BPD-BLUEDOT-REPLICATION-01 CPU-only audit")
    ap.add_argument("--bpd-repo", type=Path, required=True)
    ap.add_argument("--centipede-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("audit_results.json"))
    args = ap.parse_args()
    BPD_REPO = args.bpd_repo.resolve()
    CENTIPEDE_DIR = args.centipede_dir.resolve()
    OUT_JSON = args.out.resolve()
    td = tempfile.TemporaryDirectory(prefix="bpd_repl_01_")
    EXTRACTED = Path(td.name)
    _extract_pinned(BPD_REPO, EXTRACTED)
    t0 = time.perf_counter()
    res = {
        "audit_id": "BPD-BLUEDOT-REPLICATION-01",
        "execution_envelope": {
            "device": "cpu",
            "gpu_vram_mib": 0,
            "paid_compute_usd": 0.0,
            "protected_sealed_reserves_reads": 0,
            "new_model_or_observer_training": False,
            "note": "Pinned #456/#457 NumPy SAE_topk dictionary routines replayed strictly to verify published claims verbatim; all new controls are closed-form SVD/Ridge/Gramian.",
        },
        "pr456_audit": audit_pr456(),
        "pr457_audit": audit_pr457(),
        "pr464_pr457obs_pr480": audit_pr464_and_pr457_obs_and_pr480(),
    }
    res["execution_envelope"]["wall_seconds"] = round(time.perf_counter() - t0, 3)
    OUT_JSON.write_text(json.dumps(res, indent=2, sort_keys=False), encoding="utf-8")
    print(f"\nDONE in {res['execution_envelope']['wall_seconds']:.2f}s -> {OUT_JSON}")


if __name__ == "__main__":
    main()
