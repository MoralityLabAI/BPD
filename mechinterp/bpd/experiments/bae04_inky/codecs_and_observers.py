#!/usr/bin/env python3
"""BAE-04-INKY Observers, Bit-Exact Wire-Byte Codecs (256/512 B), Geometry & Stats.

Server-safe PyTorch implementations (no sklearn/scipy required inside NDIF remote sessions!).
Supports:
  - Bit-exact `fp16` (2 B/coord) & `uint16+fp16` (4 B/sparse entry) serialization (`<= budget_bytes`).
  - Stage 1: Prelude vs Coda Top-K SAE, PCA, and Haar Random at exact 256/512 B.
  - Stage 2: Aligned 3-pass Dense Trajectory BAE (attention-residual block states `[B1, B2]` vs
    active-only `[B2]`), Per-Pass Top-K SAE, Trajectory PCA, Per-Pass PCA, Shuffled-Pass, Haar Random.
  - Stage 3: BiBAE (`LoopedBidirBAE`), `POSITRON_flat_lin`, `SAE_topk_vjp_head`, `LoopedForwardBAE`,
    `UnsupTopKSAE` with exact top-k causal swap reconstruction helpers.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SHUFFLED_PASS_PERM: tuple[int, int, int] = (2, 0, 1)


# =============================================================================
# 1. Bit-Exact Wire-Byte Serialization (256 B / 512 B)
# =============================================================================

def pack_dense_fp16(z: np.ndarray, budget_bytes: int) -> bytes:
    """Serialize dense latent vector as exact fp16 (2 B/coord) and assert <= budget_bytes."""
    zf = np.asarray(z, dtype=np.float16).reshape(-1)
    assert np.all(np.isfinite(zf)), "Non-finite fp16 dense coordinate!"
    buf = zf.tobytes()
    assert len(buf) <= budget_bytes, f"Dense payload {len(buf)} B > budget {budget_bytes} B"
    return buf


def unpack_dense_fp16(buf: bytes, n_coords: int) -> np.ndarray:
    arr = np.frombuffer(buf, dtype=np.float16)
    assert arr.size == n_coords, f"Expected {n_coords} fp16 coords, got {arr.size}"
    return arr.astype(np.float32)


def pack_sparse_u16_fp16(
    indices: np.ndarray,
    values: np.ndarray,
    budget_bytes: int,
    slot_ids: np.ndarray | None = None,
) -> bytes:
    """Serialize sparse entries as exact 4 B/entry: uint16((slot << 14) | atom) + fp16(val)."""
    idx = np.asarray(indices, dtype=np.int64).reshape(-1)
    vals16 = np.asarray(values, dtype=np.float16).reshape(-1)
    assert idx.size == vals16.size
    assert np.all(np.isfinite(vals16)), "Non-finite fp16 sparse value!"
    if slot_ids is None:
        slots = np.zeros_like(idx)
    else:
        slots = np.asarray(slot_ids, dtype=np.int64).reshape(-1)
    assert np.all((slots >= 0) & (slots < 4)), "Slot id out of 2-bit range [0..3]"
    assert np.all((idx >= 0) & (idx < 16384)), "Atom id out of 14-bit range [0..16383]"
    keys = ((slots << 14) | idx).astype(np.uint16)
    kb = keys.tobytes()
    vb = vals16.tobytes()
    out = bytearray(idx.size * 4)
    out[0::4] = kb[0::2]
    out[1::4] = kb[1::2]
    out[2::4] = vb[0::2]
    out[3::4] = vb[1::2]
    assert len(out) <= budget_bytes, f"Sparse payload {len(out)} B > budget {budget_bytes} B"
    return bytes(out)


def unpack_sparse_u16_fp16(buf: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    b = np.frombuffer(buf, dtype=np.uint8).reshape(-1, 4)
    keys = np.frombuffer(b[:, :2].tobytes(), dtype=np.uint16).astype(np.int64)
    vals = np.frombuffer(b[:, 2:].tobytes(), dtype=np.float16).astype(np.float32)
    slots = (keys >> 14) & 3
    atoms = keys & 0x3FFF
    return slots, atoms, vals


def fp16_roundtrip_torch(z: torch.Tensor) -> torch.Tensor:
    """Simulate bit-exact fp16 wire-byte quantization on torch tensors (safe clamp to fp16 finite range)."""
    return z.clamp(-65000.0, 65000.0).to(torch.float16).to(z.dtype)


def budget_layout(budget_bytes: int, n_passes: int = 3) -> dict[str, int]:
    """Exact wire-byte matched allocations for 256 B and 512 B budgets.

    Single-site (Prelude / Coda):
      - Dense (`fp16`, 2 B): `k_dense_single = budget_bytes // 2` (128 for 256 B; 256 for 512 B)
      - Sparse (`u16+fp16`, 4 B): `k_sparse_single = budget_bytes // 4` (64 for 256 B; 128 for 512 B)

    3-Pass Looped Core Trajectory:
      - Dense coupled trajectory (`fp16`, 2 B): `k_dense_traj = budget_bytes // 2` (128 for 256 B; 256 for 512 B)
      - Dense per-pass uncoupled (`fp16`, 2 B): `k_dense_per_pass = floor(k_dense_traj / 3)`
        -> `256 B`: `42 * 3 = 126 coords = 252 B <= 256 B` (or split `(43, 43, 42) = 128 coords = 256 B` exact!)
        -> `512 B`: `(86, 85, 85) = 256 coords = 512 B` exact!
      - Sparse per-pass Top-K (`u16+fp16`, 4 B): `k_sparse_total = budget_bytes // 4`
        -> `256 B`: `(22, 21, 21) = 64 entries = 256 B` exact!
        -> `512 B`: `(43, 43, 42) = 128 entries = 512 B` exact!
    """
    k_dense = budget_bytes // 2
    k_sparse = budget_bytes // 4

    def _split(total: int, parts: int) -> list[int]:
        base = total // parts
        rem = total % parts
        return [base + (1 if i < rem else 0) for i in range(parts)]

    d_splits = _split(k_dense, n_passes)
    s_splits = _split(k_sparse, n_passes)
    assert sum(d_splits) * 2 == budget_bytes
    assert sum(s_splits) * 4 == budget_bytes
    return {
        "budget_bytes": budget_bytes,
        "k_dense_single": k_dense,
        "k_sparse_single": k_sparse,
        "k_dense_traj": k_dense,
        "k_dense_per_pass": d_splits,
        "k_sparse_per_pass": s_splits,
        "dense_bytes_exact": sum(d_splits) * 2,
        "sparse_bytes_exact": sum(s_splits) * 4,
    }


# =============================================================================
# 2. Pure-PyTorch Observers (Remote-Session-Safe for NDIF!)
# =============================================================================

class RemoteTopKSAE(nn.Module):
    """Top-K Sparse Autoencoder with centered bias and unit-norm decoder columns."""

    def __init__(self, d_in: int, m_atoms: int, k_active: int) -> None:
        super().__init__()
        self.d_in = int(d_in)
        self.m_atoms = int(m_atoms)
        self.k_active = min(int(k_active), int(m_atoms))
        self.W_enc = nn.Parameter(torch.empty(self.m_atoms, self.d_in))
        self.b_enc = nn.Parameter(torch.zeros(self.m_atoms))
        self.W_dec = nn.Parameter(torch.empty(self.d_in, self.m_atoms))
        self.b_dec = nn.Parameter(torch.zeros(self.d_in))
        nn.init.kaiming_uniform_(self.W_dec, a=math.sqrt(5))
        self.normalize_decoder_()
        with torch.no_grad():
            self.W_enc.copy_(self.W_dec.T)

    @torch.no_grad()
    def normalize_decoder_(self) -> None:
        self.W_dec.div_(self.W_dec.norm(dim=0, keepdim=True).clamp_min(1e-8))

    def encode_topk(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pre = F.relu(F.linear(x - self.b_dec, self.W_enc, self.b_enc))
        vals, idx = torch.topk(pre, k=self.k_active, dim=-1)
        return vals, idx

    def forward(self, x: torch.Tensor, quantize_fp16: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        vals, idx = self.encode_topk(x)
        if quantize_fp16:
            vals = fp16_roundtrip_torch(vals)
        f = torch.zeros(x.shape[0], self.m_atoms, device=x.device, dtype=x.dtype)
        f.scatter_(-1, idx, vals)
        x_hat = F.linear(f, self.W_dec, self.b_dec)
        return x_hat, vals, idx


class RemoteDenseTrajBAE(nn.Module):
    """Coupled 3-Pass Trajectory Dense BAE trained remotely on NDIF.

    Operates on centered concatenated pass-trajectory states `X_c in R^{N x D_traj}`
    (either full attention-residual middle blocks `[B1^(0), B2^(0), B1^(1), B2^(1), B1^(2), B2^(2)]`
    or active-only `[B2^(0), B2^(1), B2^(2)]`).

    Includes optional trace-normalized readout-sensitivity weighting (BAE-03 design)
    and smooth tail/minimax hinge penalty (BAE-01 bounded-distortion objective) — NO sparsity penalty!
    """

    def __init__(self, d_traj: int, k_lat: int) -> None:
        super().__init__()
        self.d_traj = int(d_traj)
        self.k_lat = int(k_lat)
        self.register_buffer("mu", torch.zeros(self.d_traj))
        self.W_enc = nn.Parameter(torch.empty(self.k_lat, self.d_traj))
        self.b_enc = nn.Parameter(torch.zeros(self.k_lat))
        self.W_dec = nn.Parameter(torch.empty(self.d_traj, self.k_lat))
        self.b_dec = nn.Parameter(torch.zeros(self.d_traj))
        nn.init.orthogonal_(self.W_enc)
        with torch.no_grad():
            self.W_dec.copy_(self.W_enc.T)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x - self.mu, self.W_enc, self.b_enc)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return F.linear(z, self.W_dec, self.b_dec) + self.mu

    def forward(self, x: torch.Tensor, quantize_fp16: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        if quantize_fp16:
            z = fp16_roundtrip_torch(z)
        return self.decode(z), z


class RemoteLoopedGatedBAE(nn.Module):
    """Forward-only weight-tied recurrent gated BAE iterating across Inkling's 3 passes (ablation)."""

    def __init__(self, d_pass: int, k_lat: int) -> None:
        super().__init__()
        self.d_pass = int(d_pass)
        self.k_lat = int(k_lat)
        self.enc = nn.Linear(self.d_pass, self.k_lat, bias=True)
        self.gate = nn.Linear(2 * self.k_lat, self.k_lat, bias=True)
        self.upd = nn.Linear(2 * self.k_lat, self.k_lat, bias=True)
        self.dec_h = nn.Linear(self.k_lat, self.d_pass, bias=True)
        nn.init.constant_(self.gate.bias, -1.0)

    def forward(self, H: torch.Tensor, quantize_fp16: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        # H: [N, P, D_pass]
        _, P, _ = H.shape
        es = [self.enc(H[:, p, :]) for p in range(P)]
        z = es[0]
        zs = [z]
        for p in range(1, P):
            inp = torch.cat([z, es[p]], dim=-1)
            z = z + torch.sigmoid(self.gate(inp)) * torch.tanh(self.upd(inp))
            zs.append(z)
        Z = torch.stack(zs, dim=1)
        if quantize_fp16:
            Z = fp16_roundtrip_torch(Z)
        H_hat = torch.stack([self.dec_h(Z[:, p, :]) for p in range(P)], dim=1)
        return Z, H_hat


class RemoteLoopedBidirBAE(nn.Module):
    """Stage 3: TRUE weight-tied forward + backward looped BiBAE across Inkling's 3 passes.

    Forward loop `0 -> 2` accumulates causal state `z^f_p`.
    Backward loop `2 -> 0` propagates readout-conditioned context `z^b_p` (zero test-time backward pass!).
    Joint state `z_p = 0.5 * (z^f_p + z^b_p)` decodes BOTH `H_p` and task-specific adjoint `λ̂_p`.
    """

    def __init__(self, d_pass: int, k_lat: int) -> None:
        super().__init__()
        self.d_pass = int(d_pass)
        self.k_lat = int(k_lat)
        self.enc = nn.Linear(self.d_pass, self.k_lat, bias=True)
        self.fwd_gate = nn.Linear(2 * self.k_lat, self.k_lat, bias=True)
        self.fwd_upd = nn.Linear(2 * self.k_lat, self.k_lat, bias=True)
        self.bwd_gate = nn.Linear(2 * self.k_lat, self.k_lat, bias=True)
        self.bwd_upd = nn.Linear(2 * self.k_lat, self.k_lat, bias=True)
        self.dec_h = nn.Linear(self.k_lat, self.d_pass, bias=True)
        self.dec_lam = nn.Linear(self.k_lat, self.d_pass, bias=False)
        nn.init.constant_(self.fwd_gate.bias, -1.0)
        nn.init.constant_(self.bwd_gate.bias, -1.0)

    def encode(self, H: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _, P, _ = H.shape
        es = [self.enc(H[:, p, :]) for p in range(P)]
        zf = [es[0]]
        for p in range(1, P):
            inp = torch.cat([zf[-1], es[p]], dim=-1)
            zf.append(zf[-1] + torch.sigmoid(self.fwd_gate(inp)) * torch.tanh(self.fwd_upd(inp)))
        zb_rev = [es[P - 1]]
        for p in range(P - 2, -1, -1):
            inp = torch.cat([zb_rev[-1], es[p]], dim=-1)
            zb_rev.append(zb_rev[-1] + torch.sigmoid(self.bwd_gate(inp)) * torch.tanh(self.bwd_upd(inp)))
        zb = list(reversed(zb_rev))
        Z = torch.stack([0.5 * (zf[p] + zb[p]) for p in range(P)], dim=1)
        disagree = torch.stack([torch.norm(zf[p] - zb[p], dim=-1) for p in range(P)], dim=1)
        return Z, disagree

    def decode_h(self, Z: torch.Tensor) -> torch.Tensor:
        return torch.stack([self.dec_h(Z[:, p, :]) for p in range(Z.shape[1])], dim=1)

    def decode_lam(self, Z: torch.Tensor) -> torch.Tensor:
        return torch.stack([self.dec_lam(Z[:, p, :]) for p in range(Z.shape[1])], dim=1)

    def forward(
        self, H: torch.Tensor, quantize_fp16: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        Z, disagree = self.encode(H)
        if quantize_fp16:
            Z = fp16_roundtrip_torch(Z)
        return Z, self.decode_h(Z), self.decode_lam(Z), disagree


class RemoteFlatPositron(nn.Module):
    """Stage 3: Flat coupled bidirectional Positron observer decoding BOTH `H` and `λ̂`."""

    def __init__(self, d_traj: int, k_lat: int) -> None:
        super().__init__()
        self.d_traj = int(d_traj)
        self.k_lat = int(k_lat)
        self.enc = nn.Linear(self.d_traj, self.k_lat, bias=True)
        self.dec_h = nn.Linear(self.k_lat, self.d_traj, bias=True)
        self.dec_lam = nn.Linear(self.k_lat, self.d_traj, bias=False)

    def encode(self, X: torch.Tensor) -> torch.Tensor:
        return self.enc(X)

    def forward(
        self, X: torch.Tensor, quantize_fp16: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        Z = self.encode(X)
        if quantize_fp16:
            Z = fp16_roundtrip_torch(Z)
        return Z, self.dec_h(Z), self.dec_lam(Z)


class RemoteTopKSAEVJPHead(nn.Module):
    """Stage 3 fairness control: Top-K SAE with matched-supervision low-rank adjoint readout head."""

    def __init__(self, d_in: int, m_atoms: int, k_active: int, r_vjp: int = 32) -> None:
        super().__init__()
        self.sae = RemoteTopKSAE(d_in, m_atoms, k_active)
        self.vjp_u = nn.Linear(m_atoms, r_vjp, bias=False)
        self.vjp_v = nn.Linear(r_vjp, d_in, bias=False)

    def forward(
        self, x: torch.Tensor, quantize_fp16: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x_hat, vals, idx = self.sae(x, quantize_fp16=quantize_fp16)
        f = torch.zeros(x.shape[0], self.sae.m_atoms, device=x.device, dtype=x.dtype)
        f.scatter_(-1, idx, vals)
        lam_hat = self.vjp_v(self.vjp_u(f))
        return f, x_hat, lam_hat, idx


def count_params(mod: nn.Module) -> int:
    return int(sum(p.numel() for p in mod.parameters()))


# =============================================================================
# 3. Geometry, Effective Rank & Exact Paired Statistics (Local Post-Processing)
# =============================================================================

def geometry_stats_np(X: np.ndarray) -> dict[str, float]:
    """Compute RMS, raw & post-mean centered excess kurtosis, Hoyer sparsity, effective rank.

    Matches BAE-03's Stage-1 convention (`kurt_rawD` vs `kurt_ctrD` after subtracting static mean `mu`).
    """
    Xf = np.asarray(X, dtype=np.float64)
    n, d = Xf.shape
    rms = float(np.sqrt(np.mean(Xf ** 2)))
    # Raw across-channel excess kurtosis (averaged over samples)
    m2_raw = np.mean((Xf - Xf.mean(axis=1, keepdims=True)) ** 2, axis=1).clip(1e-12)
    m4_raw = np.mean((Xf - Xf.mean(axis=1, keepdims=True)) ** 4, axis=1)
    kurt_raw = float(np.mean(m4_raw / (m2_raw ** 2) - 3.0))

    # Centered across samples (subtract static per-channel mean mu!)
    Xc = Xf - Xf.mean(axis=0, keepdims=True)
    m2_ctr = np.mean((Xc - Xc.mean(axis=1, keepdims=True)) ** 2, axis=1).clip(1e-12)
    m4_ctr = np.mean((Xc - Xc.mean(axis=1, keepdims=True)) ** 4, axis=1)
    kurt_ctr = float(np.mean(m4_ctr / (m2_ctr ** 2) - 3.0))

    # Hoyer sparsity on raw & centered
    l1 = np.sum(np.abs(Xf), axis=1)
    l2 = np.sqrt(np.sum(Xf ** 2, axis=1)).clip(1e-12)
    sqd = math.sqrt(d)
    hoyer_raw = float(np.mean((sqd - l1 / l2) / (sqd - 1.0)))

    l1c = np.sum(np.abs(Xc), axis=1)
    l2c = np.sqrt(np.sum(Xc ** 2, axis=1)).clip(1e-12)
    hoyer_ctr = float(np.mean((sqd - l1c / l2c) / (sqd - 1.0)))

    # Roy-Vetterli spectral entropy effective rank of centered matrix
    _, s, _ = np.linalg.svd(Xc, full_matrices=False)
    ev = (s ** 2)
    ev_sum = float(ev.sum())
    if ev_sum <= 1e-15:
        erank = 0.0
    else:
        p = ev / ev_sum
        p = p[p > 1e-15]
        erank = float(math.exp(-np.sum(p * np.log(p))))

    return {
        "n_samples": int(n),
        "dim": int(d),
        "rms": round(rms, 5),
        "kurt_rawD": round(kurt_raw, 3),
        "kurt_ctrD": round(kurt_ctr, 3),
        "hoyer_raw": round(hoyer_raw, 4),
        "hoyer_ctr": round(hoyer_ctr, 4),
        "effective_rank": round(erank, 3),
    }


def paired_root_test(
    a_vals: list[float] | np.ndarray,
    b_vals: list[float] | np.ndarray,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired root-level bootstrap 95% CI + exact Wilcoxon signed-rank p-value (diff = A - B)."""
    from scipy.stats import wilcoxon

    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    assert a.shape == b.shape and a.ndim == 1
    d = a - b
    n = len(d)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = d[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    if np.allclose(d, 0.0):
        w_p = 1.0
    else:
        try:
            w_p = float(wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)
        except Exception:
            w_p = 1.0
    return {
        "n_roots": int(n),
        "mean_a": round(float(a.mean()), 6),
        "mean_b": round(float(b.mean()), 6),
        "mean_diff_a_minus_b": round(float(d.mean()), 6),
        "ci95_lo": round(float(ci_lo), 6),
        "ci95_hi": round(float(ci_hi), 6),
        "wilcoxon_p": round(w_p, 6),
        "frac_a_lt_b": round(float(np.mean(d < 0)), 4),
        "frac_a_gt_b": round(float(np.mean(d > 0)), 4),
    }


def holm_bonferroni(p_map: dict[str, float]) -> dict[str, float]:
    """Step-down Holm-Bonferroni FWER adjustment."""
    items = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(items):
        val = min(1.0, (m - rank) * float(p))
        running_max = max(running_max, val)
        adj[k] = round(running_max, 6)
    return adj


def flop_counts_inky(
    kind: str, d_unit: int, n_slots: int = 1, k_dense: int = 0, m_atoms: int = 0, k_sparse: int = 0
) -> dict[str, Any]:
    """Exact 2*MAC encode/decode MFLOPs and parameter count."""
    d_tot = d_unit * n_slots
    if kind == "sae_single":
        enc = 2 * d_unit * m_atoms
        dec = 2 * d_unit * k_sparse
        params = 2 * d_unit * m_atoms + m_atoms + d_unit
    elif kind == "sae_per_pass":
        enc = n_slots * 2 * d_unit * m_atoms
        dec = 2 * d_unit * k_sparse  # total sparse gathers across all passes
        params = n_slots * (2 * d_unit * m_atoms + m_atoms + d_unit)
    elif kind in ("pca_single", "pca_traj", "ctrl_haar"):
        enc = 2 * d_tot * k_dense
        dec = 2 * d_tot * k_dense
        params = d_tot * k_dense + d_tot
    elif kind == "pca_per_pass":
        k_p = k_dense // max(1, n_slots)
        enc = n_slots * 2 * d_unit * k_p
        dec = enc
        params = n_slots * (d_unit * k_p + d_unit)
    elif kind == "bae_dense":
        enc = 2 * d_tot * k_dense
        dec = 2 * d_tot * k_dense
        params = 2 * d_tot * k_dense + k_dense + d_tot
    else:
        enc = dec = params = 0
    return {
        "enc_mflops": round(enc / 1e6, 4),
        "dec_mflops": round(dec / 1e6, 4),
        "params": int(params),
    }
