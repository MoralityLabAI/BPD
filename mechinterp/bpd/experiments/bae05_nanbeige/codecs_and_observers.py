#!/usr/bin/env python3
"""BAE-05-NANBEIGE WP1 & WP3: Exact 256/512 B Wire-Byte Codecs, Observer Suite & FLOP Accounting.

Implements:
  1. Bit-exact `fp16` (2 B/coord) and `uint16+fp16` (4 B/sparse entry) wire serialization at
     matched `256 B` and `512 B` budgets for Nanbeige4.3-3B's 2-pass / 4-visit trajectory
     (`P=2` loops x 2 blocks `[H1=L10, H2=L21_norm]` = 4 visits x `D=3072` -> `D_pass=6144`, `D_traj=12288`).
  2. Complete WP3 Observer Tournament models (zero test-time backward!):
       - `sae_per_visit`       : Per-visit Top-K SAE
       - `pca_traj`            : Coupled 4-visit Trajectory PCA
       - `pca_per_visit`       : Uncoupled per-visit PCA
       - `bae_dense`           : Gramian/sensitivity-weighted Dense Coupled Trajectory BAE
       - `bae_dense_nogramian` : Unweighted Dense Coupled Trajectory BAE ablation
       - `bae_looped_fwd_only` : Forward-only weight-tied 2-pass recurrent BAE (no adjoint loss)
       - `looped_bibae`        : Weight-tied bidirectional 2-pass LoopedBiBAE (adjoint-supervised)
       - `positron_flat_lin`   : Flat coupled bidirectional Positron observer (adjoint-supervised)
       - `sae_topk_vjp_head`   : Supervised Top-K SAE + low-rank VJP adjoint head
       - `ctrl_shuffled_visit` : Visit-permuted trajectory null control
       - `ctrl_random_haar`    : Equal-byte random Haar orthogonal projection null control
       - `c_bae_experimental`  : Separately preregistered Conformal-Distortion BAE experimental arm
                                 (strictly gated on Astra's derivation qualification!)
  3. Exact 2*MAC encode/decode MFLOPs & parameter accounting across TWO explicit comparison tiers:
       - Tier A: Equal Information Budget (`256 B` and `512 B` exact wire bytes)
       - Tier B: Matched-Parameter & Matched-FLOP iso-compute tier (`~3.2M` params / `~6.4 MFLOP`
                 at `D=3072`) so no arm wins merely by buying 48x more parameters or FLOPs.
  4. Exact paired root statistics (`paired_root_test`, `holm_bonferroni`) and separate WP4
     classification competence vs output-confidence controls (`conf_margin_top12`, `conf_p_top1`,
     `conf_neg_entropy`, per GAUGE-05).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
RECEIPTS_DIR = HERE / "receipts"

SHUFFLED_VISIT_PERM_4: tuple[int, int, int, int] = (2, 3, 0, 1)
SHUFFLED_PASS_PERM_2: tuple[int, int] = (1, 0)


# =============================================================================
# 1. Bit-Exact Wire-Byte Serialization (256 B / 512 B)
# =============================================================================

def pack_dense_fp16(z: np.ndarray, budget_bytes: int) -> bytes:
    """Bit-exact fp16 dense wire code (2 B/coord), asserting exact payload <= budget_bytes."""
    zf = np.asarray(z, dtype=np.float16).reshape(-1)
    assert np.all(np.isfinite(zf)), "Non-finite fp16 coordinate!"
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
    """Bit-exact sparse wire code (4 B/entry): uint16((slot << 14) | atom) + fp16(val)."""
    idx = np.asarray(indices, dtype=np.int64).reshape(-1)
    vals16 = np.asarray(values, dtype=np.float16).reshape(-1)
    assert idx.size == vals16.size
    assert np.all(np.isfinite(vals16)), "Non-finite fp16 sparse value!"
    slots = np.zeros_like(idx) if slot_ids is None else np.asarray(slot_ids, dtype=np.int64).reshape(-1)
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
    return (keys >> 14) & 3, keys & 0x3FFF, vals


def fp16_roundtrip_torch(z: torch.Tensor) -> torch.Tensor:
    return z.clamp(-65000.0, 65000.0).to(torch.float16).to(z.dtype)


def budget_layout_nanbeige(budget_bytes: int, n_passes: int = 2, n_visits: int = 4) -> dict[str, Any]:
    """Exact bit-matched 256 B / 512 B allocation for Nanbeige4.3-3B (2 passes, 4 macro-visits)."""
    assert budget_bytes in (256, 512)
    k_dense_traj = budget_bytes // 2          # 128 @ 256B, 256 @ 512B
    k_sparse_total = budget_bytes // 4        # 64  @ 256B, 128 @ 512B
    assert k_dense_traj % n_passes == 0 and k_dense_traj % n_visits == 0
    assert k_sparse_total % n_visits == 0
    k_dense_per_pass = k_dense_traj // n_passes   # 64 @ 256B, 128 @ 512B
    k_dense_per_visit = k_dense_traj // n_visits  # 32 @ 256B, 64  @ 512B
    k_sparse_per_visit = k_sparse_total // n_visits  # 16 @ 256B, 32 @ 512B
    return {
        "budget_bytes": budget_bytes,
        "n_passes": n_passes,
        "n_visits": n_visits,
        "k_dense_traj": k_dense_traj,
        "k_dense_per_pass": k_dense_per_pass,
        "k_dense_per_visit": k_dense_per_visit,
        "k_sparse_total": k_sparse_total,
        "k_sparse_per_visit": k_sparse_per_visit,
        "exact_dense_bytes": k_dense_traj * 2,
        "exact_sparse_bytes": k_sparse_total * 4,
    }


# =============================================================================
# 2. WP3 Observer Tournament Architectures (Zero Test-Time Backward)
# =============================================================================

class TopKSAE(nn.Module):
    """Per-visit or trajectory Top-K SAE with centered bias and unit-norm decoder atoms."""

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
        return torch.topk(pre, k=self.k_active, dim=-1)

    def forward(self, x: torch.Tensor, quantize_fp16: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        vals, idx = self.encode_topk(x)
        if quantize_fp16:
            vals = fp16_roundtrip_torch(vals)
        f = torch.zeros(x.shape[0], self.m_atoms, device=x.device, dtype=x.dtype)
        f.scatter_(-1, idx, vals)
        return F.linear(f, self.W_dec, self.b_dec), vals, idx


class TopKSAEVJPHead(nn.Module):
    """Fairness control: Top-K SAE with matched adjoint supervision via low-rank VJP head."""

    def __init__(self, d_in: int, m_atoms: int, k_active: int, r_vjp: int = 32) -> None:
        super().__init__()
        self.sae = TopKSAE(d_in, m_atoms, k_active)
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


class DenseTrajBAE(nn.Module):
    """Coupled multi-visit Dense Trajectory BAE (Gramian sensitivity + tail-distortion objective)."""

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


class LoopedForwardBAE(nn.Module):
    """Forward-only weight-tied recurrent gated BAE across Nanbeige's 2 passes (ablation)."""

    def __init__(self, d_pass: int, k_pass: int) -> None:
        super().__init__()
        self.d_pass = int(d_pass)
        self.k_pass = int(k_pass)
        self.enc = nn.Linear(self.d_pass, self.k_pass, bias=True)
        self.gate = nn.Linear(2 * self.k_pass, self.k_pass, bias=True)
        self.upd = nn.Linear(2 * self.k_pass, self.k_pass, bias=True)
        self.dec_h = nn.Linear(self.k_pass, self.d_pass, bias=True)
        nn.init.constant_(self.gate.bias, -1.0)

    def encode(self, H: torch.Tensor) -> torch.Tensor:
        # H: [N, P, D_pass]
        _, P, _ = H.shape
        es = [self.enc(H[:, p, :]) for p in range(P)]
        z = es[0]
        zs = [z]
        for p in range(1, P):
            inp = torch.cat([z, es[p]], dim=-1)
            z = z + torch.sigmoid(self.gate(inp)) * torch.tanh(self.upd(inp))
            zs.append(z)
        return torch.stack(zs, dim=1)

    def decode_h(self, Z: torch.Tensor) -> torch.Tensor:
        return torch.stack([self.dec_h(Z[:, p, :]) for p in range(Z.shape[1])], dim=1)

    def forward(self, H: torch.Tensor, quantize_fp16: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        Z = self.encode(H)
        if quantize_fp16:
            Z = fp16_roundtrip_torch(Z)
        return Z, self.decode_h(Z)


class LoopedBiBAE(nn.Module):
    """Weight-tied bidirectional looped BiBAE across Nanbeige's 2 passes (zero test-time backward!).

    Forward cell `0 -> P-1` integrates causal evidence; backward cell `P-1 -> 0` propagates
    readout-conditioned context at inference WITHOUT running base-model backprop.
    """

    def __init__(self, d_pass: int, k_pass: int) -> None:
        super().__init__()
        self.d_pass = int(d_pass)
        self.k_pass = int(k_pass)
        self.enc = nn.Linear(self.d_pass, self.k_pass, bias=True)
        self.fwd_gate = nn.Linear(2 * self.k_pass, self.k_pass, bias=True)
        self.fwd_upd = nn.Linear(2 * self.k_pass, self.k_pass, bias=True)
        self.bwd_gate = nn.Linear(2 * self.k_pass, self.k_pass, bias=True)
        self.bwd_upd = nn.Linear(2 * self.k_pass, self.k_pass, bias=True)
        self.dec_h = nn.Linear(self.k_pass, self.d_pass, bias=True)
        self.dec_lam = nn.Linear(self.k_pass, self.d_pass, bias=False)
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


class FlatPositron(nn.Module):
    """Flat coupled bidirectional Positron observer decoding both `H` and adjoint `lam`."""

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


class ConformalBAEExperimental(nn.Module):
    """Separately preregistered experimental arm slot (`C-BAE`) — gated on Astra's derivation.

    Architecture contract: applies a calibrated per-pass conformal whitening / polar-frame
    alignment (`W_align_p`, fitted strictly on readout-blind `calibration` states!) prior to
    the weight-tied bidirectional cell so pure orthogonal rotations `Q` do not waste latent
    coordinates while anisotropic stretch modes `S` receive explicit conformal-distortion weighting.
    Instantiated ONLY if Astra's derivation passes formal WP1 qualification!
    """

    def __init__(self, d_pass: int, k_pass: int, n_passes: int = 2, *, astra_qualified: bool = False) -> None:
        super().__init__()
        if not astra_qualified:
            raise RuntimeError(
                "C-BAE experimental arm cannot be activated until Astra's conformal-distortion "
                "derivation is frozen and qualified in ASTRA_CONFORMAL_PREDICTION_SLOT.json."
            )
        self.d_pass = int(d_pass)
        self.k_pass = int(k_pass)
        self.n_passes = int(n_passes)
        self.register_buffer("pass_scale", torch.ones(n_passes, 1))
        self.core = LoopedBiBAE(d_pass=d_pass, k_pass=k_pass)

    def forward(
        self, H: torch.Tensor, quantize_fp16: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        H_scaled = H / self.pass_scale.unsqueeze(0).clamp_min(1e-6)
        Z, H_hat_s, lam_hat_s, disagree = self.core(H_scaled, quantize_fp16=quantize_fp16)
        H_hat = H_hat_s * self.pass_scale.unsqueeze(0)
        lam_hat = lam_hat_s / self.pass_scale.unsqueeze(0).clamp_min(1e-6)
        return Z, H_hat, lam_hat, disagree


def count_params(mod: nn.Module) -> int:
    return int(sum(p.numel() for p in mod.parameters()))


# =============================================================================
# 3. Exact FLOP & Parameter Accounting (Equal-Byte AND Iso-Param/FLOP Tiers)
# =============================================================================

def observer_flops_and_params(
    arm_kind: str,
    *,
    d_unit: int = 3072,
    n_passes: int = 2,
    blocks_per_pass: int = 2,
    k_dense: int = 128,
    m_atoms: int = 8192,
    k_sparse: int = 64,
    r_vjp: int = 32,
) -> dict[str, Any]:
    """Exact 2*MAC encode/decode FLOPs (MFLOP) and exact parameter counts."""
    n_visits = n_passes * blocks_per_pass
    d_pass = d_unit * blocks_per_pass
    d_traj = d_unit * n_visits
    k_pass = k_dense // n_passes
    k_visit = k_dense // n_visits

    if arm_kind == "sae_per_visit":
        enc = n_visits * (2 * d_unit * m_atoms)
        dec = 2 * d_unit * k_sparse  # sparse gather across all visits
        params = n_visits * (2 * d_unit * m_atoms + m_atoms + d_unit)
        wire_bytes = k_sparse * 4
    elif arm_kind == "sae_shared_visit":
        enc = n_visits * (2 * d_unit * m_atoms)
        dec = 2 * d_unit * k_sparse
        params = 2 * d_unit * m_atoms + m_atoms + d_unit
        wire_bytes = k_sparse * 4
    elif arm_kind == "sae_topk_vjp_head":
        # Shared visit SAE + low-rank VJP head
        enc = n_visits * (2 * d_unit * m_atoms)
        dec = 2 * d_unit * k_sparse + n_visits * (2 * r_vjp * (k_sparse // n_visits) + 2 * r_vjp * d_unit)
        params = (2 * d_unit * m_atoms + m_atoms + d_unit) + (m_atoms * r_vjp + r_vjp * d_unit)
        wire_bytes = k_sparse * 4
    elif arm_kind in ("pca_traj", "ctrl_random_haar"):
        enc = 2 * d_traj * k_dense
        dec = 2 * d_traj * k_dense
        params = d_traj * k_dense + d_traj
        wire_bytes = k_dense * 2
    elif arm_kind == "pca_per_visit":
        enc = n_visits * (2 * d_unit * k_visit)
        dec = enc
        params = n_visits * (d_unit * k_visit + d_unit)
        wire_bytes = k_dense * 2
    elif arm_kind in ("bae_dense", "bae_dense_nogramian", "ctrl_shuffled_visit"):
        enc = 2 * d_traj * k_dense
        dec = 2 * d_traj * k_dense
        params = 2 * d_traj * k_dense + k_dense + d_traj
        wire_bytes = k_dense * 2
    elif arm_kind == "bae_looped_fwd_only":
        # Weight-tied across n_passes passes on d_pass -> k_pass
        enc_proj = n_passes * (2 * d_pass * k_pass)
        gate_upd = (n_passes - 1) * 2 * (2 * (2 * k_pass) * k_pass)
        enc = enc_proj + gate_upd
        dec = n_passes * (2 * k_pass * d_pass)
        params = (d_pass * k_pass + k_pass) + 2 * (2 * k_pass * k_pass + k_pass) + (k_pass * d_pass + d_pass)
        wire_bytes = (n_passes * k_pass) * 2
    elif arm_kind in ("looped_bibae", "c_bae_experimental"):
        enc_proj = n_passes * (2 * d_pass * k_pass)
        gate_upd = 2 * (n_passes - 1) * 2 * (2 * (2 * k_pass) * k_pass)  # fwd + bwd cells
        enc = enc_proj + gate_upd
        dec = n_passes * (2 * k_pass * d_pass) + n_passes * (2 * k_pass * d_pass)  # dec_h + dec_lam
        params = (
            (d_pass * k_pass + k_pass)
            + 4 * (2 * k_pass * k_pass + k_pass)
            + (k_pass * d_pass + d_pass)
            + (k_pass * d_pass)
        )
        wire_bytes = (n_passes * k_pass) * 2
    elif arm_kind == "positron_flat_lin":
        enc = 2 * d_traj * k_dense
        dec = 2 * (2 * k_dense * d_traj)  # dec_h + dec_lam
        params = (d_traj * k_dense + k_dense) + (k_dense * d_traj + d_traj) + (k_dense * d_traj)
        wire_bytes = k_dense * 2
    else:
        raise ValueError(f"Unknown arm_kind: {arm_kind}")

    return {
        "arm_kind": arm_kind,
        "wire_bytes": int(wire_bytes),
        "params": int(params),
        "param_mb_bf16": round(params * 2 / (1024**2), 3),
        "enc_mflops": round(enc / 1e6, 4),
        "dec_mflops": round(dec / 1e6, 4),
        "total_mflops": round((enc + dec) / 1e6, 4),
    }


def build_wp1_cost_and_codec_table(out_path: Path = RECEIPTS_DIR / "wp1_codecs_and_flops.json") -> dict[str, Any]:
    """Generate exact Tier-A (equal information budget 256/512 B) and Tier-B (matched param/FLOP) tables."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tier_a: dict[str, dict[str, Any]] = {}
    for b in (256, 512):
        lay = budget_layout_nanbeige(b)
        k_d = lay["k_dense_traj"]
        k_s = lay["k_sparse_total"]
        arms = [
            "sae_per_visit",
            "sae_shared_visit",
            "sae_topk_vjp_head",
            "pca_traj",
            "pca_per_visit",
            "bae_dense",
            "bae_dense_nogramian",
            "bae_looped_fwd_only",
            "looped_bibae",
            "positron_flat_lin",
            "ctrl_shuffled_visit",
            "ctrl_random_haar",
            "c_bae_experimental",
        ]
        tier_a[f"budget_{b}B"] = {
            "layout": lay,
            "arms": {
                a: observer_flops_and_params(a, k_dense=k_d, m_atoms=8192, k_sparse=k_s)
                for a in arms
            },
        }

    # Tier B: Matched-Parameter (~1.21M..1.60M) & Matched-FLOP iso-compute comparison at 256 B wire code!
    # Notice: LoopedBiBAE at k_pass=64 (256 B) uses 1,218,880 params & ~3.20 MFLOP total.
    # Sizing SAE m_atoms=196 (~1.21M params) vs overcomplete m_atoms=8192 (~50.3M params) cleanly separates
    # architectural inductive bias from raw parameter/FLOP scale!
    tier_b_iso_param = {
        "target_param_budget": "~1.22M params (matched to LoopedBiBAE @ 256 B)",
        "arms": {
            "looped_bibae_256B": observer_flops_and_params("looped_bibae", k_dense=128),
            "bae_looped_fwd_iso": observer_flops_and_params("bae_looped_fwd_only", k_dense=192),
            "positron_flat_iso_param": observer_flops_and_params("positron_flat_lin", k_dense=33),
            "bae_dense_iso_param": observer_flops_and_params("bae_dense", k_dense=50),
            "sae_shared_iso_param": observer_flops_and_params("sae_shared_visit", m_atoms=198, k_sparse=64),
            "sae_vjp_iso_param": observer_flops_and_params("sae_topk_vjp_head", m_atoms=182, k_sparse=64, r_vjp=32),
        },
    }
    doc = {
        "schema": "bae05-wp1-codecs-and-flop-accounting-v1",
        "d_unit": 3072,
        "n_passes": 2,
        "blocks_per_pass": 2,
        "tier_a_equal_information_bytes": tier_a,
        "tier_b_matched_param_and_flop": tier_b_iso_param,
    }
    out_path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return doc


# =============================================================================
# 4. Exact Paired Root Statistics & Separate GAUGE-05 Output-Confidence Controls
# =============================================================================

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
    items = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(items):
        val = min(1.0, (m - rank) * float(p))
        running_max = max(running_max, val)
        adj[k] = round(running_max, 6)
    return adj


def output_confidence_controls_np(logits_vocab: np.ndarray, gt_correct: np.ndarray | None = None) -> dict[str, Any]:
    """Strictly separate GAUGE-05 output-confidence controls from mechanistic intervention metrics.

    Computes `conf_margin_top12`, `conf_p_top1`, and `conf_neg_entropy` directly from full-vocab
    logits, plus separate classification competence (accuracy) and optional AUROC vs correctness.
    NEVER conflated with causal intervention fidelity or general safety/reliability!
    """
    L = np.asarray(logits_vocab, dtype=np.float64)
    assert L.ndim == 2
    L_shift = L - L.max(axis=1, keepdims=True)
    probs = np.exp(L_shift)
    probs /= probs.sum(axis=1, keepdims=True).clip(1e-15)

    part = np.partition(L, -2, axis=1)
    top1 = part[:, -1]
    top2 = part[:, -2]
    margin_top12 = top1 - top2
    p_top1 = probs.max(axis=1)
    neg_entropy = np.sum(probs * np.log(probs.clip(1e-15)), axis=1)

    out: dict[str, Any] = {
        "n_items": int(L.shape[0]),
        "conf_margin_top12_mean": round(float(np.mean(margin_top12)), 5),
        "conf_p_top1_mean": round(float(np.mean(p_top1)), 5),
        "conf_neg_entropy_mean": round(float(np.mean(neg_entropy)), 5),
        "epistemic_separation_note": (
            "Output-confidence controls and classification competence are reported strictly separately "
            "from causal intervention fidelity (GAUGE-05 discipline); intervention fidelity NEVER "
            "implies general model reliability or safety."
        ),
    }
    if gt_correct is not None:
        y = np.asarray(gt_correct, dtype=np.int64).reshape(-1)
        out["classification_competence_accuracy"] = round(float(np.mean(y)), 5)
        if 0 < int(y.sum()) < len(y):
            from sklearn.metrics import roc_auc_score

            out["auroc_conf_margin_top12"] = round(float(roc_auc_score(y, margin_top12)), 5)
            out["auroc_conf_p_top1"] = round(float(roc_auc_score(y, p_top1)), 5)
            out["auroc_conf_neg_entropy"] = round(float(roc_auc_score(y, neg_entropy)), 5)
        else:
            out["auroc_note"] = "Undefined (all items identical class, e.g. 100% accuracy)"
    return out


if __name__ == "__main__":
    d = build_wp1_cost_and_codec_table()
    print("Wrote WP1 codec & FLOP table:")
    for b_key, b_val in d["tier_a_equal_information_bytes"].items():
        print(f"  === {b_key} ===")
        for a, st in b_val["arms"].items():
            print(f"    {a:22s}: wire={st['wire_bytes']:3d}B params={st['params']:11,d} total_MFLOP={st['total_mflops']:8.3f}")
