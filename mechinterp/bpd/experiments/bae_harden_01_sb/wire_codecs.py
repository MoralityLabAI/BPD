#!/usr/bin/env python3
"""Bit-exact 256 B & 512 B wire-byte codecs and matched-supervision observers.

Implements strict wire serialization (`pack -> bytes [assert len <= B] -> unpack`)
with identical per-visit standardization and identical supervision parity across
ALL competing architectures:
  - `direct_margin_2B`         (exact 2 B fp16 model margin)
  - `pca_traj` / `linear_proj_sup` (coupled 4-visit trajectory linear bottleneck)
  - `margin_plus_pca` / `margin_plus_linear_sup` (2 B margin + (B-2) B linear)
  - `sae_per_visit` / `_sup`   (4 independent per-visit Top-K SAEs, 4 B/entry)
  - `sae_shared` / `_sup`      (1 shared Top-K SAE pooled across 4 visits, 4 B/entry)
  - `mlp_flat` / `_sup`        (non-recurrent flat MLP trajectory AE)
  - `bae_forward` / `_sup`     (weight-tied residual-gated looped forward BAE)
  - `bae_bidir` / `_sup`       (weight-tied forward+backward looped bidirectional BAE)
  - `ctrl_shuffled_visit` / `_sup` (bae_bidir on visit permutation (2,0,3,1))
  - `ctrl_permuted_label` / `_sup` (bae_bidir with permuted training op labels)

Zero privileged evaluation readout vectors (`lm_head` / VJP) are given to any codec.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SHUFFLED_VISIT_PERM: tuple[int, ...] = (2, 0, 3, 1)

BUDGET_SPECS: dict[str, dict[str, int]] = {
    "tight_256B": {
        "bytes": 256,
        "k_dense": 128,       # 128 * 2 B = 256 B
        "k_pv_dense": 32,     # 4 * 32 * 2 B = 256 B
        "k_margin_pca": 127,  # 2 B margin + 127 * 2 B = 256 B
        "k_pv_sparse": 16,    # 4 * 16 * 4 B = 256 B
        "k_shared_sparse": 64,# 64 * 4 B = 256 B
    },
    "med_512B": {
        "bytes": 512,
        "k_dense": 256,       # 256 * 2 B = 512 B
        "k_pv_dense": 64,     # 4 * 64 * 2 B = 512 B
        "k_margin_pca": 255,  # 2 B margin + 255 * 2 B = 512 B
        "k_pv_sparse": 32,    # 4 * 32 * 4 B = 512 B
        "k_shared_sparse": 128,# 128 * 4 B = 512 B
    },
}


# ---------------------------------------------------------------------------
# Bit-exact Wire Packing / Unpacking (real bytes serialized & verified!)
# ---------------------------------------------------------------------------

def pack_dense_fp16(z: np.ndarray, budget_bytes: int) -> bytes:
    zf = np.clip(np.asarray(z, dtype=np.float32), -65000.0, 65000.0).astype(np.float16)
    assert np.all(np.isfinite(zf)), "Non-finite fp16 dense wire value!"
    buf = zf.tobytes()
    assert len(buf) <= budget_bytes, f"Dense payload {len(buf)} B > {budget_bytes} B"
    return buf


def unpack_dense_fp16(buf: bytes, shape: tuple[int, ...]) -> np.ndarray:
    return np.frombuffer(buf, dtype=np.float16).reshape(shape).astype(np.float32)


def pack_sparse_u16_fp16(
    visits: np.ndarray,
    atoms: np.ndarray,
    vals: np.ndarray,
    budget_bytes: int,
) -> bytes:
    """Pack sparse entries as exact 4 B/entry: uint16((visit << 14) | atom) + fp16(val)."""
    visits = np.asarray(visits, dtype=np.int64)
    atoms = np.asarray(atoms, dtype=np.int64)
    vals16 = np.clip(np.asarray(vals, dtype=np.float32), -65000.0, 65000.0).astype(np.float16)
    assert np.all((visits >= 0) & (visits < 4))
    assert np.all((atoms >= 0) & (atoms < 16384))
    assert np.all(np.isfinite(vals16)), "Non-finite fp16 sparse wire value!"
    keys = ((visits << 14) | atoms).astype(np.uint16)
    out = bytearray(len(keys) * 4)
    kb = keys.tobytes()
    vb = vals16.tobytes()
    out[0::4] = kb[0::2]
    out[1::4] = kb[1::2]
    out[2::4] = vb[0::2]
    out[3::4] = vb[1::2]
    assert len(out) <= budget_bytes, f"Sparse payload {len(out)} B > {budget_bytes} B"
    return bytes(out)


def unpack_sparse_u16_fp16(buf: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(buf) == 0:
        e = np.array([], dtype=np.int64)
        return e, e, np.array([], dtype=np.float32)
    b = np.frombuffer(buf, dtype=np.uint8).reshape(-1, 4)
    keys = np.frombuffer(b[:, :2].tobytes(), dtype=np.uint16).astype(np.int64)
    vals = np.frombuffer(b[:, 2:].tobytes(), dtype=np.float16).astype(np.float32)
    visits = (keys >> 14) & 3
    atoms = keys & 0x3FFF
    return visits, atoms, vals


def roundtrip_dense_batch(Z: np.ndarray, budget_bytes: int) -> tuple[np.ndarray, int]:
    """Pack and unpack every item in Z [N, ...] through exact fp16 wire bytes."""
    N = Z.shape[0]
    tail_shape = Z.shape[1:]
    out = np.empty_like(Z, dtype=np.float32)
    max_b = 0
    for i in range(N):
        buf = pack_dense_fp16(Z[i].ravel(), budget_bytes)
        if len(buf) > max_b:
            max_b = len(buf)
        out[i] = unpack_dense_fp16(buf, tail_shape)
    return out, max_b


def roundtrip_per_visit_sparse_batch(
    pre: np.ndarray,  # [N, V, M] >= 0
    k_per_v: int,
    budget_bytes: int,
) -> tuple[np.ndarray, int]:
    """Pack/unpack exact top-k_per_v sparse entries per visit (4 B/entry)."""
    N, V, M = pre.shape
    out = np.zeros((N, V, M), dtype=np.float32)
    max_b = 0
    for i in range(N):
        vs_all, ms_all, vals_all = [], [], []
        for v in range(V):
            row = pre[i, v]
            kk = min(k_per_v, M)
            top = np.argpartition(-row, kk - 1)[:kk]
            top = top[np.argsort(-row[top])]
            vs_all.append(np.full(kk, v, dtype=np.int64))
            ms_all.append(top.astype(np.int64))
            vals_all.append(row[top])
        buf = pack_sparse_u16_fp16(
            np.concatenate(vs_all),
            np.concatenate(ms_all),
            np.concatenate(vals_all),
            budget_bytes,
        )
        if len(buf) > max_b:
            max_b = len(buf)
        uv, um, uval = unpack_sparse_u16_fp16(buf)
        out[i, uv, um] = uval
    return out, max_b


def roundtrip_pooled_sparse_batch(
    pre: np.ndarray,  # [N, V, M] >= 0
    k_total: int,
    budget_bytes: int,
) -> tuple[np.ndarray, int]:
    """Pack/unpack exact pooled top-k_total sparse entries across all visits (4 B/entry)."""
    N, V, M = pre.shape
    out = np.zeros((N, V, M), dtype=np.float32)
    max_b = 0
    for i in range(N):
        flat = pre[i].ravel()
        kk = min(k_total, flat.size)
        top = np.argpartition(-flat, kk - 1)[:kk]
        top = top[np.argsort(-flat[top])]
        vs = top // M
        ms = top % M
        vals = flat[top]
        buf = pack_sparse_u16_fp16(vs, ms, vals, budget_bytes)
        if len(buf) > max_b:
            max_b = len(buf)
        uv, um, uval = unpack_sparse_u16_fp16(buf)
        out[i, uv, um] = uval
    return out, max_b


# ---------------------------------------------------------------------------
# Identical Per-Visit Normalization (strictly train-fit!)
# ---------------------------------------------------------------------------

def fit_per_visit_standardizer(H_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """H_train: [N, V, D] -> (mu [V, D], scale [V, 1]) strictly on training data."""
    x = H_train.astype(np.float64)
    mu = x.mean(axis=0)  # [V, D]
    xc = x - mu[None, :, :]
    scale = np.sqrt(np.mean(xc ** 2, axis=(0, 2), keepdims=False)).clip(1e-6, None)  # [V]
    return mu.astype(np.float32), scale[:, None].astype(np.float32)


def apply_per_visit_standardizer(H: np.ndarray, mu: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return ((H.astype(np.float32) - mu[None, :, :]) / scale[None, :, :]).astype(np.float32)


def count_params(mod: nn.Module) -> int:
    return int(sum(p.numel() for p in mod.parameters()))


# ---------------------------------------------------------------------------
# Paired Interaction Feature Map (identical across ALL codecs & baselines)
# ---------------------------------------------------------------------------

def paired_interaction_features_np(u_base: np.ndarray, u_pert: np.ndarray) -> np.ndarray:
    """Symmetric paired interaction map: [du, |du|, du * u_base]."""
    du = u_pert - u_base
    return np.concatenate([du, np.abs(du), du * u_base], axis=-1).astype(np.float32)


def paired_interaction_features_torch(u_base: torch.Tensor, u_pert: torch.Tensor) -> torch.Tensor:
    du = u_pert - u_base
    return torch.cat([du, torch.abs(du), du * u_base], dim=-1)


# ---------------------------------------------------------------------------
# Unified Neural Wire Codecs (usable in BOTH Tier A Unsup and Tier B Sup!)
# ---------------------------------------------------------------------------

class LinearTrajCodec(nn.Module):
    """Coupled 4-visit flat linear bottleneck (k=128/256 fp16 -> 256/512 B)."""

    def __init__(self, d_in: int, n_visits: int, k_wire: int, *, include_margin: bool = False) -> None:
        super().__init__()
        self.d_in = d_in
        self.n_visits = n_visits
        self.k_wire = k_wire
        self.include_margin = include_margin
        self.enc = nn.Linear(n_visits * d_in, k_wire)
        self.dec = nn.Linear(k_wire, n_visits * d_in)
        self.code_dim = k_wire + (1 if include_margin else 0)

    def encode_decode(self, x: torch.Tensor, margin: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        B, V, D = x.shape
        z = self.enc(x.reshape(B, V * D))
        xh = self.dec(z).reshape(B, V, D)
        if self.include_margin:
            assert margin is not None
            code = torch.cat([margin.unsqueeze(-1), z], dim=-1)
        else:
            code = z
        return code, xh

    @torch.no_grad()
    def wire_eval_np(self, x_np: np.ndarray, margin_np: np.ndarray, budget_bytes: int, device: str) -> tuple[np.ndarray, np.ndarray, int]:
        xt = torch.tensor(x_np, dtype=torch.float32, device=device)
        B, V, D = xt.shape
        z = self.enc(xt.reshape(B, V * D)).cpu().numpy()
        if self.include_margin:
            packed_in = np.concatenate([margin_np[:, None].astype(np.float32), z], axis=-1)
        else:
            packed_in = z
        code_q, max_b = roundtrip_dense_batch(packed_in, budget_bytes)
        z_q = code_q[:, 1:] if self.include_margin else code_q
        xh = self.dec(torch.tensor(z_q, dtype=torch.float32, device=device)).cpu().numpy().reshape(B, V, D)
        return code_q, xh, max_b


class FlatMLPCodec(nn.Module):
    """Non-recurrent nonlinear trajectory AE controlling for nonlinearity without recurrence."""

    def __init__(self, d_in: int, n_visits: int, k_wire: int, d_hid: int = 384) -> None:
        super().__init__()
        self.d_in = d_in
        self.n_visits = n_visits
        self.k_wire = k_wire
        self.code_dim = k_wire
        self.enc1 = nn.Linear(n_visits * d_in, d_hid)
        self.enc2 = nn.Linear(d_hid, k_wire)
        self.dec1 = nn.Linear(k_wire, d_hid)
        self.dec2 = nn.Linear(d_hid, n_visits * d_in)

    def encode_decode(self, x: torch.Tensor, margin: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        B, V, D = x.shape
        z = self.enc2(F.gelu(self.enc1(x.reshape(B, V * D))))
        xh = self.dec2(F.gelu(self.dec1(z))).reshape(B, V, D)
        return z, xh

    @torch.no_grad()
    def wire_eval_np(self, x_np: np.ndarray, margin_np: np.ndarray, budget_bytes: int, device: str) -> tuple[np.ndarray, np.ndarray, int]:
        xt = torch.tensor(x_np, dtype=torch.float32, device=device)
        B, V, D = xt.shape
        z = self.enc2(F.gelu(self.enc1(xt.reshape(B, V * D)))).cpu().numpy()
        z_q, max_b = roundtrip_dense_batch(z, budget_bytes)
        xh = self.dec2(F.gelu(self.dec1(torch.tensor(z_q, dtype=torch.float32, device=device)))).cpu().numpy().reshape(B, V, D)
        return z_q, xh, max_b


class PerVisitTopKSAECodec(nn.Module):
    """4 independent per-visit Top-K SAEs packing exact 4 B/entry sparse codes."""

    def __init__(self, d_in: int, n_visits: int, n_atoms_pv: int, k_per_v: int) -> None:
        super().__init__()
        self.d_in = d_in
        self.n_visits = n_visits
        self.n_atoms_pv = n_atoms_pv
        self.k_per_v = min(k_per_v, n_atoms_pv)
        self.code_dim = n_visits * n_atoms_pv
        self.W_enc = nn.ParameterList([nn.Parameter(torch.empty(n_atoms_pv, d_in)) for _ in range(n_visits)])
        self.b_enc = nn.ParameterList([nn.Parameter(torch.zeros(n_atoms_pv)) for _ in range(n_visits)])
        self.W_dec = nn.ParameterList([nn.Parameter(torch.empty(d_in, n_atoms_pv)) for _ in range(n_visits)])
        self.b_dec = nn.ParameterList([nn.Parameter(torch.zeros(d_in)) for _ in range(n_visits)])
        for v in range(n_visits):
            nn.init.kaiming_uniform_(self.W_dec[v], a=math.sqrt(5))
            with torch.no_grad():
                self.W_dec[v].div_(self.W_dec[v].norm(dim=0, keepdim=True).clamp_min(1e-8))
                self.W_enc[v].copy_(self.W_dec[v].T)

    @torch.no_grad()
    def normalize_decoder_(self) -> None:
        for v in range(self.n_visits):
            self.W_dec[v].div_(self.W_dec[v].norm(dim=0, keepdim=True).clamp_min(1e-8))

    def encode_decode(self, x: torch.Tensor, margin: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        B, V, D = x.shape
        fs, xhs = [], []
        for v in range(V):
            xv = x[:, v, :] - self.b_dec[v]
            pre = F.relu(F.linear(xv, self.W_enc[v], self.b_enc[v]))
            vals, idx = torch.topk(pre, k=self.k_per_v, dim=-1)
            fv = torch.zeros_like(pre)
            fv.scatter_(-1, idx, vals)
            xhv = F.linear(fv, self.W_dec[v], self.b_dec[v])
            fs.append(fv)
            xhs.append(xhv)
        code = torch.stack(fs, dim=1).reshape(B, V * self.n_atoms_pv)
        xh = torch.stack(xhs, dim=1)
        return code, xh

    @torch.no_grad()
    def wire_eval_np(self, x_np: np.ndarray, margin_np: np.ndarray, budget_bytes: int, device: str) -> tuple[np.ndarray, np.ndarray, int]:
        xt = torch.tensor(x_np, dtype=torch.float32, device=device)
        B, V, D = xt.shape
        pres = []
        for v in range(V):
            xv = xt[:, v, :] - self.b_dec[v]
            pres.append(F.relu(F.linear(xv, self.W_enc[v], self.b_enc[v])).cpu().numpy())
        pre_arr = np.stack(pres, axis=1)  # [B, V, M]
        f_q, max_b = roundtrip_per_visit_sparse_batch(pre_arr, self.k_per_v, budget_bytes)
        xhs = []
        for v in range(V):
            ft = torch.tensor(f_q[:, v, :], dtype=torch.float32, device=device)
            xhs.append(F.linear(ft, self.W_dec[v], self.b_dec[v]).cpu().numpy())
        xh = np.stack(xhs, axis=1)
        return f_q.reshape(B, V * self.n_atoms_pv), xh, max_b


class SharedTopKSAECodec(nn.Module):
    """1 shared Top-K SAE pooling top-k_total entries across all 4 visits (4 B/entry)."""

    def __init__(self, d_in: int, n_visits: int, n_atoms: int, k_total: int) -> None:
        super().__init__()
        self.d_in = d_in
        self.n_visits = n_visits
        self.n_atoms = n_atoms
        self.k_total = min(k_total, n_visits * n_atoms)
        self.code_dim = n_visits * n_atoms
        self.W_enc = nn.Parameter(torch.empty(n_atoms, d_in))
        self.b_enc = nn.Parameter(torch.zeros(n_atoms))
        self.W_dec = nn.Parameter(torch.empty(d_in, n_atoms))
        self.b_dec = nn.Parameter(torch.zeros(d_in))
        nn.init.kaiming_uniform_(self.W_dec, a=math.sqrt(5))
        with torch.no_grad():
            self.W_dec.div_(self.W_dec.norm(dim=0, keepdim=True).clamp_min(1e-8))
            self.W_enc.copy_(self.W_dec.T)

    @torch.no_grad()
    def normalize_decoder_(self) -> None:
        self.W_dec.div_(self.W_dec.norm(dim=0, keepdim=True).clamp_min(1e-8))

    def encode_decode(self, x: torch.Tensor, margin: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        B, V, D = x.shape
        pre = F.relu(F.linear(x - self.b_dec, self.W_enc, self.b_enc))  # [B, V, M]
        flat = pre.reshape(B, V * self.n_atoms)
        vals, idx = torch.topk(flat, k=self.k_total, dim=-1)
        f_flat = torch.zeros_like(flat)
        f_flat.scatter_(-1, idx, vals)
        f = f_flat.reshape(B, V, self.n_atoms)
        xh = F.linear(f, self.W_dec, self.b_dec)
        return f_flat, xh

    @torch.no_grad()
    def wire_eval_np(self, x_np: np.ndarray, margin_np: np.ndarray, budget_bytes: int, device: str) -> tuple[np.ndarray, np.ndarray, int]:
        xt = torch.tensor(x_np, dtype=torch.float32, device=device)
        B, V, D = xt.shape
        pre = F.relu(F.linear(xt - self.b_dec, self.W_enc, self.b_enc)).cpu().numpy()
        f_q, max_b = roundtrip_pooled_sparse_batch(pre, self.k_total, budget_bytes)
        ft = torch.tensor(f_q, dtype=torch.float32, device=device)
        xh = F.linear(ft, self.W_dec, self.b_dec).cpu().numpy()
        return f_q.reshape(B, V * self.n_atoms), xh, max_b


class LoopedForwardBAECodec(nn.Module):
    """Weight-tied residual-gated looped forward BAE packing exact fp16 wire bytes."""

    def __init__(self, d_in: int, n_visits: int, k_pv: int, d_cell: int = 256) -> None:
        super().__init__()
        self.d_in = d_in
        self.n_visits = n_visits
        self.k_pv = k_pv
        self.d_cell = d_cell
        self.code_dim = n_visits * k_pv
        self.in_proj = nn.Linear(d_in, d_cell)
        self.fwd_gate = nn.Linear(2 * d_cell, d_cell)
        self.fwd_upd = nn.Linear(2 * d_cell, d_cell)
        nn.init.constant_(self.fwd_gate.bias, -1.0)
        self.to_wire = nn.Linear(d_cell, k_pv)
        self.dec_h = nn.Linear(k_pv, d_in)

    def encode_decode(self, x: torch.Tensor, margin: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        B, V, D = x.shape
        es = [self.in_proj(x[:, t, :]) for t in range(V)]
        s = es[0]
        zs = [self.to_wire(s)]
        for t in range(1, V):
            inp = torch.cat([s, es[t]], dim=-1)
            s = s + torch.sigmoid(self.fwd_gate(inp)) * torch.tanh(self.fwd_upd(inp))
            zs.append(self.to_wire(s))
        Z = torch.stack(zs, dim=1)  # [B, V, k_pv]
        xh = self.dec_h(Z)
        return Z.reshape(B, V * self.k_pv), xh

    @torch.no_grad()
    def wire_eval_np(self, x_np: np.ndarray, margin_np: np.ndarray, budget_bytes: int, device: str) -> tuple[np.ndarray, np.ndarray, int]:
        xt = torch.tensor(x_np, dtype=torch.float32, device=device)
        B, V, D = xt.shape
        z_flat, _ = self.encode_decode(xt)
        z_np = z_flat.cpu().numpy()
        z_q, max_b = roundtrip_dense_batch(z_np, budget_bytes)
        xh = self.dec_h(torch.tensor(z_q.reshape(B, V, self.k_pv), dtype=torch.float32, device=device)).cpu().numpy()
        return z_q, xh, max_b


class LoopedBidirBAECodec(nn.Module):
    """Weight-tied forward + backward looped bidirectional BAE packing exact fp16 wire bytes."""

    def __init__(self, d_in: int, n_visits: int, k_pv: int, d_cell: int = 256) -> None:
        super().__init__()
        self.d_in = d_in
        self.n_visits = n_visits
        self.k_pv = k_pv
        self.d_cell = d_cell
        self.code_dim = n_visits * k_pv
        self.in_proj = nn.Linear(d_in, d_cell)
        self.fwd_gate = nn.Linear(2 * d_cell, d_cell)
        self.fwd_upd = nn.Linear(2 * d_cell, d_cell)
        self.bwd_gate = nn.Linear(2 * d_cell, d_cell)
        self.bwd_upd = nn.Linear(2 * d_cell, d_cell)
        nn.init.constant_(self.fwd_gate.bias, -1.0)
        nn.init.constant_(self.bwd_gate.bias, -1.0)
        self.to_wire = nn.Linear(d_cell, k_pv)
        self.dec_h = nn.Linear(k_pv, d_in)

    def encode_decode(self, x: torch.Tensor, margin: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        B, V, D = x.shape
        es = [self.in_proj(x[:, t, :]) for t in range(V)]
        zf = [es[0]]
        for t in range(1, V):
            inp = torch.cat([zf[-1], es[t]], dim=-1)
            zf.append(zf[-1] + torch.sigmoid(self.fwd_gate(inp)) * torch.tanh(self.fwd_upd(inp)))
        zb_rev = [es[V - 1]]
        for t in range(V - 2, -1, -1):
            inp = torch.cat([zb_rev[-1], es[t]], dim=-1)
            zb_rev.append(zb_rev[-1] + torch.sigmoid(self.bwd_gate(inp)) * torch.tanh(self.bwd_upd(inp)))
        zb = list(reversed(zb_rev))
        Z = torch.stack([self.to_wire(0.5 * (zf[t] + zb[t])) for t in range(V)], dim=1)
        xh = self.dec_h(Z)
        return Z.reshape(B, V * self.k_pv), xh

    @torch.no_grad()
    def wire_eval_np(self, x_np: np.ndarray, margin_np: np.ndarray, budget_bytes: int, device: str) -> tuple[np.ndarray, np.ndarray, int]:
        xt = torch.tensor(x_np, dtype=torch.float32, device=device)
        B, V, D = xt.shape
        z_flat, _ = self.encode_decode(xt)
        z_np = z_flat.cpu().numpy()
        z_q, max_b = roundtrip_dense_batch(z_np, budget_bytes)
        xh = self.dec_h(torch.tensor(z_q.reshape(B, V, self.k_pv), dtype=torch.float32, device=device)).cpu().numpy()
        return z_q, xh, max_b


class DirectMargin2BCodec(nn.Module):
    """Exact 2-byte fp16 direct model margin control (zero hidden activations)."""

    def __init__(self) -> None:
        super().__init__()
        self.code_dim = 1
        self.dummy = nn.Parameter(torch.zeros(1), requires_grad=False)

    def encode_decode(self, x: torch.Tensor, margin: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        assert margin is not None
        return margin.unsqueeze(-1), torch.zeros_like(x)

    @torch.no_grad()
    def wire_eval_np(self, x_np: np.ndarray, margin_np: np.ndarray, budget_bytes: int, device: str) -> tuple[np.ndarray, np.ndarray, int]:
        m_q, max_b = roundtrip_dense_batch(margin_np[:, None].astype(np.float32), 2)
        return m_q, np.zeros_like(x_np, dtype=np.float32), max_b


class PairedAttributionHead(nn.Module):
    """Identical 2-layer paired operation-attribution + verdict auxiliary head."""

    def __init__(self, code_dim: int, d_hidden: int = 128, n_classes: int = 4) -> None:
        super().__init__()
        self.op_net = nn.Sequential(
            nn.LayerNorm(3 * code_dim),
            nn.Linear(3 * code_dim, d_hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_hidden, n_classes),
        )
        self.ver_net = nn.Sequential(
            nn.LayerNorm(code_dim),
            nn.Linear(code_dim, 1),
        )

    def forward_op(self, z_base: torch.Tensor, z_pert: torch.Tensor) -> torch.Tensor:
        feat = paired_interaction_features_torch(z_base, z_pert)
        return self.op_net(feat)

    def forward_ver(self, z: torch.Tensor) -> torch.Tensor:
        return self.ver_net(z).squeeze(-1)


def build_codec_by_name(
    codec_name: str,
    budget_key: str,
    *,
    d_in: int = 1024,
    n_visits: int = 4,
    sae_atoms_pv: int = 256,
    sae_atoms_shared: int = 512,
    bae_d_cell: int = 256,
) -> nn.Module:
    bs = BUDGET_SPECS[budget_key]
    if codec_name == "direct_margin_2B":
        return DirectMargin2BCodec()
    if codec_name in ("linear_proj_sup", "pca_traj"):
        return LinearTrajCodec(d_in, n_visits, bs["k_dense"], include_margin=False)
    if codec_name in ("margin_plus_linear_sup", "margin_plus_pca"):
        return LinearTrajCodec(d_in, n_visits, bs["k_margin_pca"], include_margin=True)
    if codec_name in ("sae_per_visit", "sae_per_visit_sup"):
        return PerVisitTopKSAECodec(d_in, n_visits, sae_atoms_pv, bs["k_pv_sparse"])
    if codec_name in ("sae_shared", "sae_shared_sup"):
        return SharedTopKSAECodec(d_in, n_visits, sae_atoms_shared, bs["k_shared_sparse"])
    if codec_name in ("mlp_flat", "mlp_flat_sup"):
        return FlatMLPCodec(d_in, n_visits, bs["k_dense"], d_hid=384)
    if codec_name in ("bae_forward", "bae_forward_sup"):
        return LoopedForwardBAECodec(d_in, n_visits, bs["k_pv_dense"], d_cell=bae_d_cell)
    if codec_name in (
        "bae_bidir",
        "bae_bidir_sup",
        "ctrl_shuffled_visit",
        "ctrl_shuffled_visit_sup",
        "ctrl_permuted_label",
        "ctrl_permuted_label_sup",
    ):
        return LoopedBidirBAECodec(d_in, n_visits, bs["k_pv_dense"], d_cell=bae_d_cell)
    raise ValueError(f"Unknown codec_name: {codec_name!r}")
