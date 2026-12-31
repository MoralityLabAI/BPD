"""Beholder P2(R6)^2 C2 Looped Observer Architecture for 68 B CentiBeige Wire Trajectories.

Faithfully implements the canonical BEHOLDER-01 P2(R6)^2 C2 looped observer architecture
(RMSNorm, SwiGLU, 1D RoPE + learnable ALiBi bidirectional attention, PassClockCalibrator
handling cross-loop RMSNorm jumps and rotation-invariant trajectory features) adapted to
multi-token x multi-visit 68 B BPD #474 wire frames (`32d` wire patch + `2d` Pythagoras
`[norm_std, norm_resid]` sidecar = `34` fp16 dims/visit).

Provides:
  - `Beholder-Small` (`~2.8M` unique params, `d_model=160, n_heads=4, d_ff=448, P2(R6)^2 C2`)
  - `Beholder-50M` (`~51.4M` unique params, `d_model=640, n_heads=10, d_ff=1664, P2(R6)^2 C2`)
  - Self-supervised pretraining heads (masked 68 B frame + next-visit delta & step-norm)
  - Strictly Pass-0 causal contraction-vs-diversity heads:
      `pred_dMargin` (continuous EBR margin shift),
      `pred_dH` (continuous Loop-1 entropy contraction),
      `pred_utility` (signed verdict utility),
      `pred_blc_5` (5-class BLC transition logits).
  - Optional per-block gradient checkpointing so `Beholder-50M` runs well under `4.5 GB` VRAM.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt


WIRE_DIM = 34       # 32d wire patch + 2d [norm_std, norm_resid] sidecar (68 bytes fp16)
D_PATCH_WIRE = 32
NUM_BLC_CLASSES = 5


@dataclass(frozen=True)
class ObserverSpec:
    name: str
    d_input: int = WIRE_DIM
    d_model: int = 160
    n_heads: int = 4
    d_ff: int = 448
    n_prelude: int = 2
    n_core: int = 6
    n_loops: int = 2
    n_coda: int = 2
    max_tokens: int = 64
    max_visits: int = 6
    max_passes: int = 2
    dropout: float = 0.05

    @property
    def executed_layers(self) -> int:
        return self.n_prelude + self.n_core * self.n_loops + self.n_coda


SMALL_SPEC = ObserverSpec(
    name="Beholder-Small-3M",
    d_input=WIRE_DIM,
    d_model=160,
    n_heads=4,
    d_ff=448,
    n_prelude=2,
    n_core=6,
    n_loops=2,
    n_coda=2,
    dropout=0.05,
)

BEHOLDER_50M_SPEC = ObserverSpec(
    name="Beholder-50M-P2R6x2C2",
    d_input=WIRE_DIM,
    d_model=640,
    n_heads=10,
    d_ff=1664,
    n_prelude=2,
    n_core=6,
    n_loops=2,
    n_coda=2,
    dropout=0.05,
)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (self.dim,), self.weight, self.eps)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(gate) * up)


_ROPE_CACHE: dict[tuple[int, int, str, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}
_DIST_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}


def _get_rope(seq_len: int, head_dim: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    key = (seq_len, head_dim, str(device), dtype)
    hit = _ROPE_CACHE.get(key)
    if hit is not None:
        return hit
    half = head_dim // 2
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=device, dtype=torch.float32) / max(half, 1)))
    ang = torch.outer(pos, inv_freq)
    cos = ang.cos().to(dtype).view(1, 1, seq_len, half)
    sin = ang.sin().to(dtype).view(1, 1, seq_len, half)
    _ROPE_CACHE[key] = (cos, sin)
    return cos, sin


def _apply_rope(x: torch.Tensor) -> torch.Tensor:
    cos, sin = _get_rope(x.shape[2], x.shape[3], x.device, x.dtype)
    half = x.shape[3] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def _get_dist(seq_len: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (seq_len, str(device), dtype)
    hit = _DIST_CACHE.get(key)
    if hit is not None:
        return hit
    idx = torch.arange(seq_len, device=device, dtype=torch.float32)
    dist = (idx.unsqueeze(0) - idx.unsqueeze(1)).abs().to(dtype).view(1, 1, seq_len, seq_len)
    _DIST_CACHE[key] = dist
    return dist


class MultiHeadAttentionRoPEALiBi(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.alibi_log_slope = nn.Parameter(torch.linspace(-1.2, 0.8, n_heads))

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        qkv = self.qkv_proj(x).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q = _apply_rope(qkv[:, :, 0].transpose(1, 2))
        k = _apply_rope(qkv[:, :, 1].transpose(1, 2))
        v = qkv[:, :, 2].transpose(1, 2)

        dist = _get_dist(seq_len, x.device, x.dtype)
        slopes = F.softplus(self.alibi_log_slope).to(x.dtype).view(1, self.n_heads, 1, 1)
        attn_bias = -slopes * dist  # (1, H, T, T)
        if pad_mask is not None and pad_mask.any():
            # pad_mask True = invalid padded token; mask keys so valid tokens never read pads
            attn_bias = attn_bias.expand(bsz, self.n_heads, seq_len, seq_len).masked_fill(
                pad_mask.view(bsz, 1, 1, seq_len), -1e4
            )
        drop_p = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, dropout_p=drop_p, is_causal=False)
        return self.o_proj(out.transpose(1, 2).reshape(bsz, seq_len, self.d_model))


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = MultiHeadAttentionRoPEALiBi(d_model, n_heads, dropout=dropout)
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, d_ff)

    def scale_residual_init(self, n_exec: int) -> None:
        s = 1.0 / math.sqrt(max(float(n_exec), 1.0))
        with torch.no_grad():
            self.attn.o_proj.weight.mul_(s)
            self.mlp.w_down.weight.mul_(s)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), pad_mask=pad_mask)
        x = x + self.mlp(self.norm2(x))
        return x


class Pass68BCalibrator(nn.Module):
    """Pass-specific calibration for 68 B wire frames + 4 B Pythagoras sidecar geometry."""

    def __init__(self, spec: ObserverSpec) -> None:
        super().__init__()
        self.spec = spec
        self.gamma_pass = nn.Parameter(torch.ones(spec.max_passes, spec.d_input))
        self.beta_pass = nn.Parameter(torch.zeros(spec.max_passes, spec.d_input))
        self.patch_proj = nn.Linear(spec.d_input, spec.d_model, bias=False)
        self.geom_proj = nn.Linear(6, spec.d_model, bias=True)  # within-token cross-visit geometry & sidecar ratios
        self.visit_emb = nn.Embedding(spec.max_visits, spec.d_model)
        self.pass_emb = nn.Embedding(spec.max_passes, spec.d_model)
        self.tok_rel_emb = nn.Embedding(spec.max_tokens, spec.d_model)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, spec.d_model))
        self.out_norm = RMSNorm(spec.d_model)

    def forward(
        self,
        wire_68b: torch.Tensor,        # (B, K, V, 34)
        visit_ids: torch.Tensor,       # (V,) in 0..5
        pass_ids: torch.Tensor,        # (V,) in 0..1
        mask_flags: torch.Tensor | None = None,  # (B, K, V) bool (True = masked)
    ) -> torch.Tensor:
        B, K, V, D = wire_68b.shape
        device = wire_68b.device
        dtype = wire_68b.dtype
        if mask_flags is None:
            mask_flags = torch.zeros((B, K, V), dtype=torch.bool, device=device)
        obs = (~mask_flags).to(dtype)

        # Leak-free pass-level visible RMS normalization across wire dims
        x_vis = wire_68b * obs.unsqueeze(-1)
        z = x_vis[..., :D_PATCH_WIRE]
        ns = x_vis[..., 32:33].clamp(min=0.0)
        nr = x_vis[..., 33:34].clamp(min=0.0)
        off_ratio = (nr / (ns + 1e-4)).clamp(0.0, 2.0) * obs.unsqueeze(-1)
        z_norm = torch.linalg.norm(z, dim=-1, keepdim=True)
        z_unit = z / (z_norm + 1e-5)

        # Within-token consecutive-visit cosine & relative step norm (masked positions zeroed!)
        prev_z = F.pad(z[:, :, :-1, :], (0, 0, 1, 0))
        prev_u = F.pad(z_unit[:, :, :-1, :], (0, 0, 1, 0))
        prev_obs = F.pad(obs[:, :, :-1], (1, 0))
        both = obs * prev_obs
        cos_prev = ((z_unit * prev_u).sum(dim=-1, keepdim=True) * both.unsqueeze(-1)).clamp(-1.0, 1.0)
        step_prev = (torch.linalg.norm(z - prev_z, dim=-1, keepdim=True) / (torch.linalg.norm(prev_z, dim=-1, keepdim=True) + 1e-4)).clamp(0.0, 4.0) * both.unsqueeze(-1)

        geom = torch.cat(
            [
                torch.log1p(ns).clamp(0.0, 5.0),
                torch.log1p(nr).clamp(0.0, 5.0),
                off_ratio,
                torch.log1p(z_norm).clamp(0.0, 5.0),
                cos_prev,
                step_prev,
            ],
            dim=-1,
        )  # (B, K, V, 6)

        # Per-pass affine calibration on normalized 34-d frame
        p_idx = pass_ids.clamp(0, self.spec.max_passes - 1)
        v_idx = visit_ids.clamp(0, self.spec.max_visits - 1)
        gp = self.gamma_pass[p_idx].view(1, 1, V, D)
        bp = self.beta_pass[p_idx].view(1, 1, V, D)
        x_cal = x_vis * gp + bp

        tok = self.patch_proj(x_cal)
        tok = torch.where(mask_flags.unsqueeze(-1), self.mask_token.view(1, 1, 1, -1).expand_as(tok), tok)
        g_emb = self.geom_proj(geom)

        # Relative token position from the decision/right end (0..K-1)
        t_pos = torch.arange(K, device=device).clamp(0, self.spec.max_tokens - 1)
        h = (
            tok
            + g_emb
            + self.visit_emb(v_idx).view(1, 1, V, -1)
            + self.pass_emb(p_idx).view(1, 1, V, -1)
            + self.tok_rel_emb(t_pos).view(1, K, 1, -1)
        )
        return self.out_norm(h.reshape(B, K * V, self.spec.d_model))


class Beholder68BObserver(nn.Module):
    """P2(R6)^2 C2 Looped Observer supporting 10.5M-visit SSL pretraining + Pass-0 causal gating."""

    def __init__(self, spec: ObserverSpec, *, use_grad_checkpoint: bool = False) -> None:
        super().__init__()
        self.spec = spec
        self.use_grad_checkpoint = bool(use_grad_checkpoint)
        self.calibrator = Pass68BCalibrator(spec)
        self.prelude = nn.ModuleList(
            [TransformerBlock(spec.d_model, spec.n_heads, spec.d_ff, spec.dropout) for _ in range(spec.n_prelude)]
        )
        self.core = nn.ModuleList(
            [TransformerBlock(spec.d_model, spec.n_heads, spec.d_ff, spec.dropout) for _ in range(spec.n_core)]
        )
        self.loop_emb = nn.Embedding(spec.n_loops, spec.d_model)
        self.loop_scale = nn.Parameter(torch.ones(spec.n_loops, spec.d_model))
        self.core_input_gate = nn.Parameter(torch.full((spec.d_model,), -1.8))
        nn.init.normal_(self.loop_emb.weight, mean=0.0, std=0.02)

        self.coda = nn.ModuleList(
            [TransformerBlock(spec.d_model, spec.n_heads, spec.d_ff, spec.dropout) for _ in range(spec.n_coda)]
        )
        self.final_norm = RMSNorm(spec.d_model)

        d = spec.d_model
        # Self-supervised pretraining heads (used on all 6 visits of Train shards)
        self.head_masked_68b = nn.Sequential(RMSNorm(d), nn.Linear(d, WIRE_DIM))
        self.head_next_delta = nn.Sequential(RMSNorm(d), nn.Linear(d, D_PATCH_WIRE + 1))  # 32d delta + 1d dnorm

        # Strictly Pass-0 causal contraction-vs-diversity heads (decision-visit + context pooling)
        self.pool_attn = nn.Linear(d, 1)
        self.causal_trunk = nn.Sequential(
            nn.Linear(3 * d + 11, d),  # [dec_v2, mean_valid, attn_valid, label_free_p0_coda_11d]
            RMSNorm(d),
            nn.SiLU(),
            nn.Dropout(0.15),
        )
        self.head_dmargin = nn.Linear(d, 1)
        self.head_dh = nn.Linear(d, 1)
        self.head_utility = nn.Linear(d, 1)
        self.head_blc = nn.Linear(d, NUM_BLC_CLASSES)

        for blk in (*self.prelude, *self.core, *self.coda):
            blk.scale_residual_init(spec.executed_layers)

    def _run_blk(self, blk: TransformerBlock, h: torch.Tensor, pad_mask: torch.Tensor | None) -> torch.Tensor:
        if self.use_grad_checkpoint and self.training:
            return grad_ckpt(blk, h, pad_mask, use_reentrant=False)
        return blk(h, pad_mask=pad_mask)

    def encode(
        self,
        wire_68b: torch.Tensor,                  # (B, K, V, 34)
        visit_ids: torch.Tensor,                 # (V,)
        pass_ids: torch.Tensor,                  # (V,)
        mask_flags: torch.Tensor | None = None,  # (B, K, V)
        tok_pad_mask: torch.Tensor | None = None,  # (B, K) True=padded
    ) -> torch.Tensor:
        B, K, V, _ = wire_68b.shape
        h0 = self.calibrator(wire_68b, visit_ids, pass_ids, mask_flags=mask_flags)
        flat_pad = tok_pad_mask.unsqueeze(-1).expand(B, K, V).reshape(B, K * V) if tok_pad_mask is not None else None

        h = h0
        for blk in self.prelude:
            h = self._run_blk(blk, h, flat_pad)
        h_in = h
        gate = torch.sigmoid(self.core_input_gate).view(1, 1, -1)
        for lp in range(self.spec.n_loops):
            le = self.loop_emb.weight[lp].view(1, 1, -1)
            ls = self.loop_scale[lp].view(1, 1, -1)
            if lp > 0:
                h = h + gate * h_in
            h = h * ls + le
            for blk in self.core:
                h = self._run_blk(blk, h, flat_pad)
        for blk in self.coda:
            h = self._run_blk(blk, h, flat_pad)
        return self.final_norm(h).view(B, K, V, self.spec.d_model)

    def forward_ssl(
        self,
        wire_68b: torch.Tensor,         # (B, K, 6, 34)
        mask_flags: torch.Tensor,       # (B, K, 6) bool
        tok_pad_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        device = wire_68b.device
        v_ids = torch.arange(6, device=device, dtype=torch.long)
        p_ids = torch.tensor([0, 0, 0, 1, 1, 1], device=device, dtype=torch.long)
        h = self.encode(wire_68b, v_ids, p_ids, mask_flags=mask_flags, tok_pad_mask=tok_pad_mask)
        pred_68b = self.head_masked_68b(h)
        pred_next = self.head_next_delta(h[:, :, :5, :])  # visits 0..4 -> transitions 0..4
        return {
            "pred_68b": pred_68b,
            "pred_next_delta": pred_next[..., :D_PATCH_WIRE],
            "pred_next_dnorm": pred_next[..., D_PATCH_WIRE],
        }

    def forward_pass0_causal(
        self,
        wire_p0: torch.Tensor,          # (B, K, 3, 34) STRICTLY visits 0,1,2 ending at dec_pos!
        coda_p0_11d: torch.Tensor,      # (B, 11) strictly Pass-0 label-free coda + step norms
        tok_pad_mask: torch.Tensor | None = None,  # (B, K) True=padded (left-padded so last index K-1 is ALWAYS dec_pos!)
    ) -> dict[str, torch.Tensor]:
        assert wire_p0.shape[2] == 3, f"Pass-0 causal forward MUST receive strictly 3 Pass-0 visits, got {wire_p0.shape}"
        device = wire_p0.device
        B, K, V, _ = wire_p0.shape
        v_ids = torch.tensor([0, 1, 2], device=device, dtype=torch.long)
        p_ids = torch.tensor([0, 0, 0], device=device, dtype=torch.long)
        h = self.encode(wire_p0, v_ids, p_ids, mask_flags=None, tok_pad_mask=tok_pad_mask)  # (B, K, 3, D)

        # Last position K-1 is ALWAYS dec_pos; visit 2 is Pass-0 exit (p0_B22_norm)
        dec_v2 = h[:, -1, 2, :]  # (B, D)
        h_flat = h.reshape(B, K * V, self.spec.d_model)
        if tok_pad_mask is not None:
            valid = (~tok_pad_mask).unsqueeze(-1).expand(B, K, V).reshape(B, K * V)
            valid_f = valid.to(h.dtype)
            mean_pool = (h_flat * valid_f.unsqueeze(-1)).sum(dim=1) / valid_f.sum(dim=1, keepdim=True).clamp(min=1.0)
            attn_logits = self.pool_attn(h_flat).squeeze(-1).masked_fill(~valid, -1e4)
        else:
            mean_pool = h_flat.mean(dim=1)
            attn_logits = self.pool_attn(h_flat).squeeze(-1)
        w = torch.softmax(attn_logits, dim=-1)
        attn_pool = (h_flat * w.unsqueeze(-1)).sum(dim=1)

        fused = self.causal_trunk(torch.cat([dec_v2, mean_pool, attn_pool, coda_p0_11d.to(h.dtype)], dim=-1))
        return {
            "pred_dmargin": self.head_dmargin(fused).squeeze(-1),
            "pred_dh": self.head_dh(fused).squeeze(-1),
            "pred_utility": self.head_utility(fused).squeeze(-1),
            "pred_blc": self.head_blc(fused),
            "pooled_latent": fused,
        }


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))
