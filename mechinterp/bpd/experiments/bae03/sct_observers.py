#!/usr/bin/env python3
"""BAE-03 Sparse Coupled-Trajectory Observer Codecs & Exact Wire-Byte Accounting.

Implements the exact hybrid representation motivated by Basil BAE-01:
    h_hat_r = mu_r + U z_r + D s_r

(NO diffusion clock is invented for autoregressive Qwen3.5-0.8B; indices are strictly
recurrent visit `r in {0, 1, 2, 3}`!)

Exact verified wire-byte packing (`pack()` -> `bytes`, `assert len(payload) <= budget_bytes`):
  - Dense fp16 coordinate:  2 B each (`np.float16`, zero NaN/Inf verified).
  - Sparse entry:           4 B each (`uint16` index [2-bit visit + 14-bit atom] + `fp16` value).
  - Budgets:
      tight_256B = 256 B / 4-visit trajectory (64 B/visit)
      med_512B   = 512 B / 4-visit trajectory (128 B/visit)

Tournament arms (12 exact arms):
  1. hybrid_sct_bae             (mu + U z + D s; trace-normalized Gramian!)
  2. hybrid_sct_bae_nogramian   (mu + U z + D s; lambda_G = 0 zero-weight ablation!)
  3. hybrid_sct_bae_overweight  (mu + U z + D s; 64x unnormalized Gramian reproducing BAE-01!)
  4. sae_per_visit              (4 independent Top-K SAEs, exact 256/512 B packed!)
  5. sae_shared                 (1 shared Top-K SAE pooled across visits, exact 256/512 B packed!)
  6. pca_traj                   (coupled 4-visit trajectory PCA, exact 256/512 B packed!)
  7. pca_per_visit              (uncoupled per-visit PCA, exact 256/512 B packed!)
  8. bae_dense                  (dense trajectory BAE + trace-normalized Gramian!)
  9. bae_dense_nogramian        (dense trajectory BAE, lambda_G = 0!)
 10. ctrl_random_haar           (random orthonormal trajectory basis!)
 11. ctrl_random_sparse         (random unit sparse dictionary!)
 12. ctrl_shuffled_visit        (visit-permuted hybrid_sct_bae on (2,0,3,1)!)
"""
from __future__ import annotations

import math
import struct
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SHUFFLED_PERM = (2, 0, 3, 1)


# ---------------------------------------------------------------------------
# Bit-exact fp16 + uint16 wire-byte codecs (real bytes serialized & unpacked!)
# ---------------------------------------------------------------------------

def pack_dense_fp16(z: np.ndarray, budget_bytes: int) -> bytes:
    zf = np.asarray(z, dtype=np.float16)
    assert np.all(np.isfinite(zf)), "Non-finite fp16 dense code!"
    buf = zf.tobytes()
    assert len(buf) <= budget_bytes, f"Dense payload {len(buf)} > {budget_bytes} B"
    return buf


def unpack_dense_fp16(buf: bytes, shape: tuple[int, ...]) -> np.ndarray:
    return np.frombuffer(buf, dtype=np.float16).reshape(shape).astype(np.float64)


def pack_sparse_u16_fp16(visits: np.ndarray, atoms: np.ndarray, vals: np.ndarray, budget_bytes: int) -> bytes:
    """Pack sparse entries as exact 4 B/entry: uint16((v << 14) | atom) + fp16(val)."""
    visits = np.asarray(visits, dtype=np.int64)
    atoms = np.asarray(atoms, dtype=np.int64)
    vals16 = np.asarray(vals, dtype=np.float16)
    assert np.all((visits >= 0) & (visits < 4))
    assert np.all((atoms >= 0) & (atoms < 16384))
    assert np.all(np.isfinite(vals16)), "Non-finite fp16 sparse value!"
    keys = ((visits << 14) | atoms).astype(np.uint16)
    out = bytearray(len(keys) * 4)
    out[0::4], out[1::4] = keys.tobytes()[0::2], keys.tobytes()[1::2]
    vb = vals16.tobytes()
    out[2::4], out[3::4] = vb[0::2], vb[1::2]
    assert len(out) <= budget_bytes, f"Sparse payload {len(out)} > {budget_bytes} B"
    return bytes(out)


def unpack_sparse_u16_fp16(buf: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    b = np.frombuffer(buf, dtype=np.uint8).reshape(-1, 4)
    keys = np.frombuffer(b[:, :2].tobytes(), dtype=np.uint16).astype(np.int64)
    vals = np.frombuffer(b[:, 2:].tobytes(), dtype=np.float16).astype(np.float64)
    visits = (keys >> 14) & 3
    atoms = keys & 0x3FFF
    return visits, atoms, vals


def pack_hybrid(z: np.ndarray, visits: np.ndarray, atoms: np.ndarray, vals: np.ndarray, budget_bytes: int) -> bytes:
    b_d = pack_dense_fp16(z, budget_bytes)
    b_s = pack_sparse_u16_fp16(visits, atoms, vals, budget_bytes - len(b_d))
    # Fixed (k_traj, k_sparse) config is known to decoder; zero dynamic header bytes needed.
    full = b_d + b_s
    assert len(full) <= budget_bytes, f"Hybrid {len(full)} > {budget_bytes} B"
    return full


def unpack_hybrid(buf: bytes, k_traj: int) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    nb_d = k_traj * 2
    z = unpack_dense_fp16(buf[:nb_d], (k_traj,))
    sp = unpack_sparse_u16_fp16(buf[nb_d:])
    return z, sp


# ---------------------------------------------------------------------------
# PyTorch Top-K Sparse Dictionary (unit-norm columns, fast CUDA training)
# ---------------------------------------------------------------------------

class TopKDict(nn.Module):
    def __init__(self, d_in: int, n_atoms: int) -> None:
        super().__init__()
        self.d_in = d_in
        self.n_atoms = n_atoms
        self.W_enc = nn.Parameter(torch.empty(n_atoms, d_in))
        self.b_enc = nn.Parameter(torch.zeros(n_atoms))
        self.W_dec = nn.Parameter(torch.empty(d_in, n_atoms))
        nn.init.kaiming_uniform_(self.W_dec, a=math.sqrt(5))
        self.normalize_decoder_()
        with torch.no_grad():
            self.W_enc.copy_(self.W_dec.T)

    @torch.no_grad()
    def normalize_decoder_(self) -> None:
        self.W_dec.div_(self.W_dec.norm(dim=0, keepdim=True).clamp_min(1e-8))

    def encode_topk(self, x: torch.Tensor, k: int) -> torch.Tensor:
        kk = min(k, self.n_atoms)
        pre = F.relu(F.linear(x, self.W_enc, self.b_enc))
        vals, idx = torch.topk(pre, k=kk, dim=-1)
        f = torch.zeros_like(pre)
        f.scatter_(-1, idx, vals)
        return f

    def forward(self, x: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        f = self.encode_topk(x, k)
        return f, F.linear(f, self.W_dec)


def fit_topk_dict(X_tr: np.ndarray, n_atoms: int, k_train: int, *, seed: int, device: str, steps: int = 400, lr: float = 3e-3, w_gram: np.ndarray | None = None) -> TopKDict:
    """Fit unit-norm Top-K sparse dictionary on centered X_tr [N, D] (optionally weighted!)."""
    torch.manual_seed(seed)
    D = X_tr.shape[1]
    mod = TopKDict(D, n_atoms).to(device)
    xt = torch.tensor(X_tr, dtype=torch.float32, device=device)
    opt = torch.optim.Adam(mod.parameters(), lr=lr)
    wt = torch.tensor(w_gram, dtype=torch.float32, device=device) if w_gram is not None else None
    for _ in range(steps):
        opt.zero_grad()
        _, xh = mod(xt, k_train)
        err = xh - xt
        loss = (err ** 2).mean()
        if wt is not None:
            # Dimension-normalized sensitivity Gramian term: (mean(err @ wt)^2)
            g_err = torch.matmul(err, wt)
            loss = loss + (g_err ** 2).mean()
        loss.backward()
        opt.step()
        mod.normalize_decoder_()
    mod.eval()
    return mod


def encode_pooled_sparse_exact(mod: TopKDict, R: np.ndarray, k_total: int, budget_bytes: int, device: str) -> tuple[np.ndarray, list[int]]:
    """R: [N, V, D] -> pool top-k_total across ALL visits, pack/unpack exact bytes!"""
    N, V, D = R.shape
    M = mod.n_atoms
    with torch.no_grad():
        rt = torch.tensor(R.reshape(N * V, D), dtype=torch.float32, device=device)
        pre = F.relu(F.linear(rt, mod.W_enc, mod.b_enc)).cpu().numpy().reshape(N, V, M)
        W_dec = mod.W_dec.detach().cpu().numpy().astype(np.float64)  # [D, M]
    recon = np.zeros((N, V, D), dtype=np.float64)
    byte_lens = []
    for i in range(N):
        flat = pre[i].ravel()
        kk = min(k_total, flat.size)
        if kk > 0:
            top = np.argpartition(-flat, kk - 1)[:kk]
            top = top[np.argsort(-flat[top])]
            vs = top // M
            ms = top % M
            vals = flat[top]
        else:
            vs, ms, vals = np.array([], dtype=np.int64), np.array([], dtype=np.int64), np.array([], dtype=np.float64)
        buf = pack_sparse_u16_fp16(vs, ms, vals, budget_bytes)
        byte_lens.append(len(buf))
        uv, um, uval = unpack_sparse_u16_fp16(buf)
        for v_j, m_j, val_j in zip(uv, um, uval):
            recon[i, v_j] += val_j * W_dec[:, m_j]
    return recon, byte_lens


def encode_per_visit_sparse_exact(mods: list[TopKDict], R: np.ndarray, k_per_v: int, budget_bytes: int, device: str) -> tuple[np.ndarray, list[int]]:
    N, V, D = R.shape
    recon = np.zeros((N, V, D), dtype=np.float64)
    byte_lens = []
    pres = []
    Wds = []
    with torch.no_grad():
        for v in range(V):
            rt = torch.tensor(R[:, v, :], dtype=torch.float32, device=device)
            pres.append(F.relu(F.linear(rt, mods[v].W_enc, mods[v].b_enc)).cpu().numpy())
            Wds.append(mods[v].W_dec.detach().cpu().numpy().astype(np.float64))
    for i in range(N):
        buf = bytearray()
        for v in range(V):
            row = pres[v][i]
            kk = min(k_per_v, row.size)
            top = np.argpartition(-row, kk - 1)[:kk]
            top = top[np.argsort(-row[top])]
            vs = np.full(kk, v, dtype=np.int64)
            vb = pack_sparse_u16_fp16(vs, top, row[top], budget_bytes // V)
            buf.extend(vb)
            uv, um, uval = unpack_sparse_u16_fp16(vb)
            for m_j, val_j in zip(um, uval):
                recon[i, v] += val_j * Wds[v][:, m_j]
        assert len(buf) <= budget_bytes
        byte_lens.append(len(buf))
    return recon, byte_lens


# ---------------------------------------------------------------------------
# Trace-Normalized Gramian Metric Builder (Fixes Basil BAE-01's 64x Bug!)
# ---------------------------------------------------------------------------

def build_gramian_factor(lam_vjp_cal: np.ndarray, mode: str) -> tuple[np.ndarray, dict[str, float]]:
    """Build sensitivity weighting matrix W_g [VD, r] on CALIBRATION VJP costates ONLY.

    Modes:
      - `zero`:       no Gramian (returns zeros)
      - `normalized`: G = (1 / N) * sum lam lam^T, rescaled so trace(G) / VD == 1.0!
                      Combined with alpha = 1.0 -> exact 1:1 balance with Euclidean MSE!
      - `overweight_64x`: intentionally replicates Basil BAE-01's unnormalized 64x bug!
    """
    N, V, D = lam_vjp_cal.shape
    VD = V * D
    if mode == "zero":
        return np.zeros((VD, 1), dtype=np.float64), {"trace_ratio": 0.0, "eff_scale": 0.0}
    L = lam_vjp_cal.reshape(N, VD)
    # SVD of L / sqrt(N) gives low-rank Gramian square root without forming VD×VD explicitly!
    _, s, vt = np.linalg.svd(L / math.sqrt(max(N, 1)), full_matrices=False)
    r = min(32, len(s))
    s_r = s[:r]
    tr = float(np.sum(s_r ** 2))
    # Dimension-normalized trace scale: make mean((err @ W_g)^2) == mean(err^2) for isotropic err!
    # For err ~ I: E[(err @ W_g)^2] = (1/r) * tr(W_g W_g^T) vs mean(err^2) = 1.
    if mode == "normalized":
        scale = math.sqrt(float(r) / max(tr, 1e-12))
    elif mode == "overweight_64x":
        scale = math.sqrt(64.0 * float(r) / max(tr, 1e-12))
    else:
        raise ValueError(mode)
    W_g = (vt[:r].T * (s_r * scale)[None, :]).astype(np.float64)  # [VD, r]
    return W_g, {"raw_trace": round(tr, 6), "rank": r, "eff_scale": round(scale, 6)}


def fit_weighted_trajectory_basis(Xc_tr: np.ndarray, k_traj: int, W_g: np.ndarray | None, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Fit coupled trajectory basis (enc P_enc [VD, k], dec U [VD, k])!

    For unweighted (`W_g is None`), exact truncated SVD (`P_enc = U`).
    For Gramian-weighted (`M = I + W_g W_g^T`), exact oblique metric PCA in metric `M^{1/2}`:
    minimize ||(X - Z U^T) M^{1/2}||_F^2 -> closed-form eig/SVD in metric-weighted space!
    """
    N, VD = Xc_tr.shape
    kk = min(k_traj, N - 1, VD)
    if W_g is None or np.linalg.norm(W_g) < 1e-12:
        _, _, vt = np.linalg.svd(Xc_tr, full_matrices=False)
        U = vt[:kk].T.astype(np.float64)
        return U, U  # enc=U, dec=U (exact orthogonal projector!)

    # Low-rank Woodbury/metric trick: M = I + W_g W_g^T = I + Q diag(w^2) Q^T
    # M^{1/2} = I + Q diag(sqrt(1 + w^2) - 1) Q^T; M^{-1/2} = I + Q diag(1/sqrt(1 + w^2) - 1) Q^T!
    Q, sg, _ = np.linalg.svd(W_g, full_matrices=False)
    sq_p = np.sqrt(1.0 + sg ** 2) - 1.0
    sq_m = (1.0 / np.sqrt(1.0 + sg ** 2)) - 1.0

    def mul_mhalf(X: np.ndarray) -> np.ndarray:
        return X + (X @ Q) * sq_p[None, :] @ Q.T

    def mul_minvhalf(Y: np.ndarray) -> np.ndarray:
        return Y + (Y @ Q) * sq_m[None, :] @ Q.T

    Xw = mul_mhalf(Xc_tr)
    _, _, vt = np.linalg.svd(Xw, full_matrices=False)
    Vk = vt[:kk].T  # [VD, kk] orthonormal in M-weighted space
    # Reconstruction in original space: X_hat = (X M^{1/2} V_k) V_k^T M^{-1/2}
    # => enc P_enc = M^{1/2} V_k, dec U = M^{-1/2} V_k!
    P_enc = mul_mhalf(Vk.T).T.astype(np.float64)
    U_dec = mul_minvhalf(Vk.T).T.astype(np.float64)
    return P_enc, U_dec


def encode_dense_exact(Xc: np.ndarray, P_enc: np.ndarray, U_dec: np.ndarray, budget_bytes: int) -> tuple[np.ndarray, list[int]]:
    Z = Xc @ P_enc
    N, kk = Z.shape
    X_hat = np.zeros_like(Xc)
    byte_lens = []
    for i in range(N):
        buf = pack_dense_fp16(Z[i], budget_bytes)
        byte_lens.append(len(buf))
        zi = unpack_dense_fp16(buf, (kk,))
        X_hat[i] = zi @ U_dec.T
    return X_hat, byte_lens


def flop_counts(kind: str, D: int, V: int, k_traj: int = 0, m_atoms: int = 0, k_sparse: int = 0) -> dict[str, float]:
    """Exact 2*MAC FLOP estimates per 4-visit trajectory (encode, decode, param count)."""
    VD = V * D
    if kind == "sae_per_visit":
        enc = V * 2 * D * m_atoms
        dec = 2 * D * k_sparse  # sparse gather!
        params = V * (2 * D * m_atoms + m_atoms)
    elif kind == "sae_shared":
        enc = V * 2 * D * m_atoms
        dec = 2 * D * k_sparse
        params = 2 * D * m_atoms + m_atoms
    elif kind == "pca_per_visit":
        enc = V * 2 * D * (k_traj // V)
        dec = enc
        params = V * D * (k_traj // V)
    elif kind in ("pca_traj", "bae_dense", "ctrl_random_haar"):
        enc = 2 * VD * k_traj
        dec = 2 * VD * k_traj
        params = VD * k_traj if kind == "pca_traj" else 2 * VD * k_traj
    elif kind == "ctrl_random_sparse":
        enc = V * 2 * D * m_atoms
        dec = 2 * D * k_sparse
        params = D * m_atoms
    else:  # hybrid_sct_bae
        enc = 2 * VD * k_traj + V * 2 * D * m_atoms
        dec = 2 * VD * k_traj + 2 * D * k_sparse
        params = (2 * VD * k_traj) + (2 * D * m_atoms + m_atoms)
    return {"enc_mflops": round(enc / 1e6, 4), "dec_mflops": round(dec / 1e6, 4), "params": int(params)}
