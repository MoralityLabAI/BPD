#!/usr/bin/env python3
"""BEHOLDER-01 Looped Observer Architecture Family and Matched Non-Looped Controls.

Implements:
  - BeholderLoopedObserver: P2(R6)^2 C2 looped trajectory observer with explicit
    pass-specific and clock-specific calibration conditioning (addressing BAE-05-NANBEIGE
    cross-loop RMSNorm scale jumps and rotations and BAE-01/BAE-CORPUS-01 Basil dual-clock
    d x r separation), plus four strictly separated measurable prediction heads.
  - NonLoopedParamMatchedObserver: P2 U6 C2 untied encoder matching P2(R6)^2 C2 unique
    parameter count within <= 2% (typically <= 0.1%).
  - NonLoopedFlopMatchedObserver: P2 U12 C2 untied 16-executed-layer encoder matching
    P2(R6)^2 C2 executed depth and analytic FLOPs/window.
  - render_evidence_grounded_coda_report: deterministic, strictly separated evidence-bound
    text coda consuming frozen head outputs + bound provenance IDs without any ability to
    mutate or replace measurable heads.
  - build_beholder_sizing_table: exact meta-device (0 RAM, 0 VRAM) PyTorch parameter count
    and analytic FLOPs/window sizing table for Toy-350K, Beholder-50M, Beholder-100M,
    Beholder-200M, and Beholder-1B.

Strictly CPU/meta safe: never initializes CUDA (0 MiB GPU VRAM).
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F


BLC_CLASSES: tuple[str, ...] = (
    "RESOLVE",
    "PRESERVE_VALID",
    "REINFORCE_WRONG",
    "REGRESS",
    "UNKNOWN",
)
BLC_CLASS_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(BLC_CLASSES)}


@dataclass(frozen=True)
class BeholderConfig:
    """Configuration for a BEHOLDER observer family member."""

    name: str
    d_patch: int = 32
    d_model: int = 48
    n_heads: int = 4
    d_ff: int = 128
    n_prelude: int = 2
    n_core: int = 6
    n_loops: int = 2
    n_coda: int = 2
    max_passes: int = 8
    max_diff_steps: int = 16
    max_visits: int = 64
    num_blc_classes: int = 5
    use_pass_calibration: bool = True
    dropout: float = 0.0

    @property
    def executed_layers_looped(self) -> int:
        return self.n_prelude + self.n_core * self.n_loops + self.n_coda

    @property
    def unique_blocks_looped(self) -> int:
        return self.n_prelude + self.n_core + self.n_coda


class RMSNorm(nn.Module):
    """Meta-device and CPU-safe RMSNorm using fused F.rms_norm."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (self.dim,), self.weight, self.eps)


class SwiGLU(nn.Module):
    """Fused-projection SwiGLU feed-forward sublayer."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(gate) * up)


_ROPE_CACHE: dict[tuple[int, int, str, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}
_ALIBI_DIST_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}


def _get_rope_cos_sin(seq_len: int, head_dim: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    key = (seq_len, head_dim, str(device), dtype)
    cached = _ROPE_CACHE.get(key)
    if cached is not None:
        return cached
    half = head_dim // 2
    pos = torch.arange(seq_len, device=device, dtype=dtype)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=device, dtype=dtype) / max(half, 1)))
    angles = torch.outer(pos, inv_freq)
    cos = angles.cos().view(1, 1, seq_len, half)
    sin = angles.sin().view(1, 1, seq_len, half)
    if device.type != "meta":
        _ROPE_CACHE[key] = (cos, sin)
    return cos, sin


def _apply_rope_1d(x: torch.Tensor) -> torch.Tensor:
    """Zero-parameter cached 1D Rotary Positional Embedding on (B, H, T, D_h)."""
    cos, sin = _get_rope_cos_sin(x.shape[2], x.shape[3], x.device, x.dtype)
    half = x.shape[3] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def _get_alibi_dist(seq_len: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (seq_len, str(device), dtype)
    cached = _ALIBI_DIST_CACHE.get(key)
    if cached is not None:
        return cached
    idx = torch.arange(seq_len, device=device, dtype=dtype)
    dist = (idx.unsqueeze(0) - idx.unsqueeze(1)).abs().view(1, 1, seq_len, seq_len)
    if device.type != "meta":
        _ALIBI_DIST_CACHE[key] = dist
    return dist


class MultiHeadSelfAttention(nn.Module):
    """Bidirectional multi-head self-attention with fused QKV, cached 1D RoPE, and learnable ALiBi."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be even for 1D RoPE")
        self.dropout = dropout
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        # Learnable multi-scale local-to-global temporal distance bias (n_heads params)
        self.alibi_log_slope = nn.Parameter(torch.linspace(-1.2, 0.8, n_heads))

    def forward(self, x: torch.Tensor, key_mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        qkv = self.qkv_proj(x).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q = _apply_rope_1d(qkv[:, :, 0].transpose(1, 2))
        k = _apply_rope_1d(qkv[:, :, 1].transpose(1, 2))
        v = qkv[:, :, 2].transpose(1, 2)

        dist = _get_alibi_dist(seq_len, x.device, x.dtype)
        slopes = F.softplus(self.alibi_log_slope).view(1, self.n_heads, 1, 1)
        attn_bias = -slopes * dist  # (1, H, T, T)
        if key_mask is not None and key_mask.any():
            # Prevent attention to masked key positions so masked queries read visible neighbors
            attn_bias = attn_bias.expand(bsz, self.n_heads, seq_len, seq_len).masked_fill(
                key_mask.view(bsz, 1, 1, seq_len), -1e4
            )

        drop_p = self.dropout if self.training else 0.0
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, dropout_p=drop_p, is_causal=False)
        out = attn.transpose(1, 2).reshape(bsz, seq_len, self.d_model)
        return self.o_proj(out)


class TransformerBlock(nn.Module):
    """Pre-RMSNorm Transformer block with MHA + SwiGLU."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, n_heads, dropout=dropout)
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, d_ff)

    def scale_residual_projections(self, n_exec_layers: int) -> None:
        """Apply identity-preserving attention V/O & residual init (safe no-op on meta)."""
        if self.attn.o_proj.weight.device.type == "meta":
            return
        d = self.attn.d_model
        scale = 1.0 / math.sqrt(max(float(n_exec_layers), 1.0))
        with torch.no_grad():
            # Blend V and O gently toward identity so local ALiBi attention transmits patch geometry cleanly
            eye_d = torch.eye(d, dtype=self.attn.o_proj.weight.dtype)
            self.attn.qkv_proj.weight[2 * d : 3 * d].mul_(0.35).add_(0.65 * eye_d)
            self.attn.o_proj.weight.mul_(0.35 * scale).add_(0.65 * scale * eye_d)
            self.mlp.w_down.weight.mul_(scale)

    def forward(self, x: torch.Tensor, key_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), key_mask=key_mask)
        x = x + self.mlp(self.norm2(x))
        return x


class PassClockCalibrator(nn.Module):
    """Pass-specific and dual-clock calibration input stage.

    When use_pass_calibration=True:
      1. Computes leak-free per-(pass_idx, diff_step_t) visible-patch group RMS
         to neutralize cross-loop scale jumps (e.g. BAE-05-NANBEIGE 8.5x-9.0x jump)
         and dual-clock RMS spans (e.g. Basil 20x d x r span).
      2. Extracts 8 bounded scale and orthogonal-rotation-invariant within-pass
         relational features (within-pass cosine to pass start, consecutive cosine,
         within-pass step norm, within-pass curvature cosine, relative norm ratio,
         log scales, pass boundary) that transfer across unseen cross-pass rotations.
      3. Applies learnable affine per-pass and per-diffusion-step RMS/scale parameters
         plus (pass_idx, diff_step_t, visit_idx) clock embeddings.

    When use_pass_calibration=False:
      Ablates pass/clock RMS normalization, affine calibration, relational invariants,
      and pass/diff embeddings, leaving raw linear patch projection + visit_idx embedding.
    """

    def __init__(self, cfg: BeholderConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.use_pass_calibration = cfg.use_pass_calibration
        self.patch_proj = nn.Linear(cfg.d_patch, cfg.d_model, bias=False)
        self.visit_emb = nn.Embedding(cfg.max_visits, cfg.d_model)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, cfg.d_model))
        self.out_norm = RMSNorm(cfg.d_model)

        if self.use_pass_calibration:
            self.gamma_pass = nn.Parameter(torch.ones(cfg.max_passes, cfg.d_patch))
            self.beta_pass = nn.Parameter(torch.zeros(cfg.max_passes, cfg.d_patch))
            self.gamma_diff = nn.Parameter(torch.ones(cfg.max_diff_steps, cfg.d_patch))
            self.beta_diff = nn.Parameter(torch.zeros(cfg.max_diff_steps, cfg.d_patch))
            self.pass_emb = nn.Embedding(cfg.max_passes, cfg.d_model)
            self.diff_emb = nn.Embedding(cfg.max_diff_steps, cfg.d_model)
            self.cal_stats_proj = nn.Linear(12, cfg.d_model, bias=True)
            self.inv_norm = RMSNorm(cfg.d_model)
        if self.patch_proj.weight.device.type != "meta":
            with torch.no_grad():
                if cfg.d_model > cfg.d_patch and self.use_pass_calibration:
                    # Orthogonal subspace partition at init: [0:d_patch] equivariant patch coords,
                    # [d_patch:d_model] rotation- & scale-invariant trajectory geometry channels.
                    self.patch_proj.weight.zero_()
                    self.patch_proj.weight[: cfg.d_patch, :].copy_(torch.eye(cfg.d_patch))
                    self.cal_stats_proj.weight[: cfg.d_patch, :].mul_(0.05)
                    self.cal_stats_proj.weight[cfg.d_patch :, :].mul_(2.0)
                    self.inv_norm.weight[: cfg.d_patch].fill_(0.25)
                    self.inv_norm.weight[cfg.d_patch :].fill_(2.0)
                    self.pass_emb.weight[:, : cfg.d_patch].mul_(0.1)
                    self.diff_emb.weight[:, : cfg.d_patch].mul_(0.1)
                    self.visit_emb.weight[:, : cfg.d_patch].mul_(0.1)
                else:
                    nn.init.orthogonal_(self.patch_proj.weight)

    @staticmethod
    def _frame_ids(pass_idx: torch.Tensor, diff_step_t: torch.Tensor) -> torch.Tensor:
        """Select active clock frame: diff_step_t for dual-clock d x r, else pass_idx."""
        has_diff = (diff_step_t.amax(dim=-1, keepdim=True) > diff_step_t.amin(dim=-1, keepdim=True))
        return torch.where(has_diff, diff_step_t, pass_idx)

    def _compute_group_rms(
        self,
        patches: torch.Tensor,
        frame_id: torch.Tensor,
        obs_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Leak-free per-frame visible RMS and per-token visible RMS."""
        x_vis = patches * obs_mask.unsqueeze(-1)
        tok_rms = torch.sqrt(x_vis.pow(2).mean(dim=-1) + 1e-6)  # (B, T)

        same_frame = frame_id.unsqueeze(2) == frame_id.unsqueeze(1)
        cell_vis = same_frame.float() * obs_mask.unsqueeze(1)  # (B, T, T)
        cell_cnt = cell_vis.sum(dim=-1)  # (B, T)

        win_cnt = obs_mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
        win_rms = (tok_rms * obs_mask).sum(dim=-1, keepdim=True) / win_cnt  # (B, 1)

        group_sum = (cell_vis * tok_rms.unsqueeze(1)).sum(dim=-1)
        group_rms = torch.where(
            cell_cnt > 0.5,
            group_sum / cell_cnt.clamp(min=1.0),
            win_rms.expand_as(tok_rms),
        )
        return tok_rms, group_rms.clamp(min=1e-4)

    def _extract_invariant_features(
        self,
        x_norm: torch.Tensor,
        tok_rms: torch.Tensor,
        group_rms: torch.Tensor,
        frame_id: torch.Tensor,
        obs_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute 8 bounded scale/orthogonal-rotation-invariant within-frame features."""
        bsz, seq_len, dim = x_norm.shape
        eps = 1e-6
        unit = x_norm / (torch.linalg.norm(x_norm, dim=-1, keepdim=True) + eps)

        # Previous-visit comparisons strictly within the same clock frame
        prev_unit = F.pad(unit[:, :-1, :], (0, 0, 1, 0))
        prev_norm_x = F.pad(x_norm[:, :-1, :], (0, 0, 1, 0))
        prev_obs = F.pad(obs_mask[:, :-1], (1, 0))
        prev_frame = F.pad(frame_id[:, :-1], (1, 0), value=-1)

        both_vis = obs_mask * prev_obs
        same_frame_prev = (frame_id == prev_frame).float() * both_vis
        is_boundary = (frame_id != prev_frame).float()
        is_boundary[:, 0] = 0.0

        # Strictly rotation-invariant within-frame cosine, step norm, and curvature cosine
        cos_to_prev = (unit * prev_unit).sum(dim=-1) * same_frame_prev
        step_vec = (x_norm - prev_norm_x) * same_frame_prev.unsqueeze(-1)
        step_norm = torch.sqrt(step_vec.pow(2).mean(dim=-1) + eps) * same_frame_prev

        prev_step_vec = F.pad(step_vec[:, :-1, :], (0, 0, 1, 0))
        prev_same_frame = F.pad(same_frame_prev[:, :-1], (1, 0))
        valid_curv = same_frame_prev * prev_same_frame
        step_u = step_vec / (torch.linalg.norm(step_vec, dim=-1, keepdim=True) + eps)
        prev_step_u = prev_step_vec / (torch.linalg.norm(prev_step_vec, dim=-1, keepdim=True) + eps)
        curv_cos = (step_u * prev_step_u).sum(dim=-1) * valid_curv

        # First visible visit in the same clock frame (rotation- & scale-invariant anchor)
        same_cell = frame_id.unsqueeze(2) == frame_id.unsqueeze(1)
        vis_cell = same_cell & (obs_mask.unsqueeze(1) > 0.5)
        pos_grid = torch.arange(seq_len, device=x_norm.device).view(1, 1, seq_len)
        big = torch.full_like(pos_grid, seq_len + 1)
        first_idx = torch.where(vis_cell, pos_grid, big).argmin(dim=-1)  # (B, T)
        has_cell_vis = vis_cell.any(dim=-1).float() * obs_mask

        gather_idx = first_idx.unsqueeze(-1).expand(bsz, seq_len, dim)
        anchor_unit = torch.gather(unit, dim=1, index=gather_idx)
        anchor_x = torch.gather(x_norm, dim=1, index=gather_idx)
        anchor_rms = torch.gather(tok_rms, dim=1, index=first_idx)

        cos_to_frame_start = (unit * anchor_unit).sum(dim=-1) * has_cell_vis
        drift_from_start = torch.sqrt((x_norm - anchor_x).pow(2).mean(dim=-1) + eps) * has_cell_vis
        rel_frame_rms = (tok_rms / (anchor_rms.clamp(min=1e-4)) - 1.0).clamp(-2.5, 2.5) * has_cell_vis
        # Token excess energy concentration (orthogonal-invariant heavy-tail / OOD indicator)
        kurt_proxy = (x_norm.pow(4).mean(dim=-1) - 3.0).clamp(-3.0, 8.0) * obs_mask / 4.0

        # Next-visit comparisons strictly within the same clock frame + frame-level averages
        next_unit = F.pad(unit[:, 1:, :], (0, 0, 0, 1))
        next_norm_x = F.pad(x_norm[:, 1:, :], (0, 0, 0, 1))
        next_obs = F.pad(obs_mask[:, 1:], (0, 1))
        next_frame = F.pad(frame_id[:, 1:], (0, 1), value=-1)
        same_frame_next = (frame_id == next_frame).float() * obs_mask * next_obs
        cos_to_next = (unit * next_unit).sum(dim=-1) * same_frame_next
        step_to_next = torch.sqrt(((next_norm_x - x_norm) * same_frame_next.unsqueeze(-1)).pow(2).mean(dim=-1) + eps) * same_frame_next

        cell_f = same_cell.float() * obs_mask.unsqueeze(1)
        cell_denom = cell_f.sum(dim=-1).clamp(min=1.0)
        frame_mean_step = (cell_f * step_norm.unsqueeze(1)).sum(dim=-1) / cell_denom
        frame_mean_cos = (cell_f * cos_to_frame_start.unsqueeze(1)).sum(dim=-1) / cell_denom

        feats = torch.stack(
            [
                drift_from_start.clamp(0.0, 4.0),
                rel_frame_rms,
                cos_to_prev.clamp(-1.0, 1.0),
                cos_to_frame_start.clamp(-1.0, 1.0),
                step_norm.clamp(0.0, 4.0),
                curv_cos.clamp(-1.0, 1.0),
                kurt_proxy,
                is_boundary,
                cos_to_next.clamp(-1.0, 1.0),
                step_to_next.clamp(0.0, 4.0),
                frame_mean_step.clamp(0.0, 4.0),
                frame_mean_cos.clamp(-1.0, 1.0),
            ],
            dim=-1,
        )
        return feats

    def forward(
        self,
        patches: torch.Tensor,
        pass_idx: torch.Tensor,
        diff_step_t: torch.Tensor,
        visit_idx: torch.Tensor,
        mask_flags: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        bsz, seq_len, _ = patches.shape
        if mask_flags is None:
            mask_flags = torch.zeros((bsz, seq_len), dtype=torch.bool, device=patches.device)
        obs_mask = (~mask_flags).float()
        v_idx = visit_idx.clamp(0, self.cfg.max_visits - 1)

        if not self.use_pass_calibration:
            x_vis = patches * obs_mask.unsqueeze(-1)
            tok = self.patch_proj(x_vis)
            tok = torch.where(mask_flags.unsqueeze(-1), self.mask_token.expand_as(tok), tok)
            h = self.out_norm(tok + self.visit_emb(v_idx))
            ones = torch.ones((bsz, seq_len), dtype=patches.dtype, device=patches.device)
            return {"hidden": h, "group_rms": ones, "x_norm": x_vis, "inv_feats": None}

        p_idx = pass_idx.clamp(0, self.cfg.max_passes - 1)
        d_idx = diff_step_t.clamp(0, self.cfg.max_diff_steps - 1)
        with torch.no_grad():
            frame_id = self._frame_ids(p_idx, d_idx)
            tok_rms, group_rms = self._compute_group_rms(patches, frame_id, obs_mask)
            x_vis = patches * obs_mask.unsqueeze(-1)
            x_norm = x_vis / group_rms.unsqueeze(-1)
            inv_feats = self._extract_invariant_features(x_norm, tok_rms, group_rms, frame_id, obs_mask)

        # Learnable pass-specific and diffusion-clock-specific affine RMS/scale modulation
        gp = self.gamma_pass[p_idx]
        bp = self.beta_pass[p_idx]
        gd = self.gamma_diff[d_idx]
        bd = self.beta_diff[d_idx]
        x_cal = (x_norm * gp + bp) * gd + bd

        tok = self.patch_proj(x_cal)
        tok = torch.where(mask_flags.unsqueeze(-1), self.mask_token.expand_as(tok), tok)
        inv_tok = self.inv_norm(self.cal_stats_proj(inv_feats))
        h = tok + inv_tok + self.pass_emb(p_idx) + self.diff_emb(d_idx) + self.visit_emb(v_idx)
        return {"hidden": self.out_norm(h), "group_rms": group_rms, "x_norm": x_norm, "inv_feats": inv_feats}


class BeholderHeads(nn.Module):
    """Four strictly separated measurable prediction heads.

    Heads:
      1. head_masked_patch: masked activation patch prediction (B, T, d_patch)
      2. head_next_state: next-visit representation / successive-state delta prediction (B, T, d_patch)
      3. head_blc_transition: 5-class BLC/NietzscheKey transition classifier (B, 5)
      4. head_intervention: held-out causal intervention outcome (margin shift, sign) &
         calibrated confidence/support uncertainty head (B, 4)
    """

    def __init__(self, cfg: BeholderConfig) -> None:
        super().__init__()
        d = cfg.d_model
        dp = cfg.d_patch

        self.head_masked_patch = nn.Sequential(
            RMSNorm(d),
            nn.Linear(d, dp),
        )
        self.head_next_state = nn.Sequential(
            RMSNorm(d),
            nn.Linear(d, dp),
        )

        self.pool_attn = nn.Linear(d, 1)
        self.pool_proj = nn.Sequential(
            nn.Linear(4 * d, d),
            RMSNorm(d),
            nn.SiLU(),
            nn.Dropout(0.15),
        )
        self.head_blc_transition = nn.Sequential(
            nn.Linear(d, d),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(d, cfg.num_blc_classes),
        )
        self.head_intervention = nn.Sequential(
            nn.Linear(d, d),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(d, 4),
        )
        if cfg.use_pass_calibration and d > dp and self.pool_proj[0].weight.device.type != "meta":
            with torch.no_grad():
                # Softly emphasize orthogonal invariant dynamics channels [dp:d] at init for BLC/intervention
                for blk_i in range(4):
                    col0 = blk_i * d
                    self.pool_proj[0].weight[:, col0 : col0 + dp].mul_(0.15)
                    self.pool_proj[0].weight[:, col0 + dp : col0 + d].mul_(2.0)

    def tie_init_from_patch_proj(self, patch_proj: nn.Linear) -> None:
        """Initialize patch & next-state readouts transpose-aligned with patch_proj (no-op on meta)."""
        if patch_proj.weight.device.type == "meta":
            return
        with torch.no_grad():
            for head in (self.head_masked_patch, self.head_next_state):
                w_out = head[1].weight
                if w_out.device.type != "meta":
                    w_out.copy_(patch_proj.weight.T)
                    if head[1].bias is not None:
                        head[1].bias.zero_()

    def pool_trajectory(self, h: torch.Tensor) -> torch.Tensor:
        seq_len = h.shape[1]
        t1 = max(1, seq_len // 3)
        t2 = max(t1 + 1, (2 * seq_len) // 3)
        early_pool = h[:, :t1, :].mean(dim=1)
        mid_pool = h[:, t1:t2, :].mean(dim=1)
        late_pool = h[:, t2:, :].mean(dim=1)
        w = torch.softmax(self.pool_attn(h), dim=1)
        attn_pool = (w * h).sum(dim=1)
        return self.pool_proj(torch.cat([early_pool, mid_pool, late_pool, attn_pool], dim=-1))

    def forward(self, h: torch.Tensor, group_rms: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        masked_patch_cal = self.head_masked_patch(h)
        next_state_delta = self.head_next_state(h)
        pooled = self.pool_trajectory(h)
        blc_logits = self.head_blc_transition(pooled)
        int_raw = self.head_intervention(pooled)

        if group_rms is not None:
            masked_patch_pred = masked_patch_cal * group_rms.unsqueeze(-1)
        else:
            masked_patch_pred = masked_patch_cal

        return {
            "masked_patch_pred": masked_patch_pred,
            "masked_patch_pred_cal": masked_patch_cal,
            "next_state_delta_pred": next_state_delta,
            "blc_logits": blc_logits,
            "intervention_margin_pred": int_raw[:, 0],
            "intervention_sign_logit": int_raw[:, 1],
            "confidence_logit": int_raw[:, 2],
            "support_logit": int_raw[:, 3],
            "pooled_latent": pooled,
        }


class BeholderLoopedObserver(nn.Module):
    """P2(R6)^2 C2 Looped Observer with pass-specific/clock-specific calibration."""

    def __init__(self, cfg: BeholderConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.arch_family = "P2(R6)^2 C2"
        self.calibrator = PassClockCalibrator(cfg)
        self.prelude = nn.ModuleList(
            [TransformerBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout) for _ in range(cfg.n_prelude)]
        )
        self.core = nn.ModuleList(
            [TransformerBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout) for _ in range(cfg.n_core)]
        )
        self.loop_pass_emb = nn.Embedding(cfg.n_loops, cfg.d_model)
        self.loop_pass_scale = nn.Parameter(torch.ones(cfg.n_loops, cfg.d_model))
        self.core_input_gate = nn.Parameter(torch.full((cfg.d_model,), -1.8))
        if self.loop_pass_emb.weight.device.type != "meta":
            nn.init.normal_(self.loop_pass_emb.weight, mean=0.0, std=0.02)
        self.coda = nn.ModuleList(
            [TransformerBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout) for _ in range(cfg.n_coda)]
        )
        self.final_norm = RMSNorm(cfg.d_model)
        self.heads = BeholderHeads(cfg)
        self.heads.tie_init_from_patch_proj(self.calibrator.patch_proj)
        n_exec = cfg.executed_layers_looped
        for blk in (*self.prelude, *self.core, *self.coda):
            blk.scale_residual_projections(n_exec)

    def forward_from_hidden(
        self,
        h_core_out: torch.Tensor,
        group_rms: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run coda blocks + heads from a post-core latent tensor (used for midpoint audits)."""
        h = h_core_out
        for blk in self.coda:
            h = blk(h)
        h = self.final_norm(h)
        out = self.heads(h, group_rms=group_rms)
        out["final_hidden"] = h
        return out

    def forward(
        self,
        patches: torch.Tensor,
        pass_idx: torch.Tensor,
        diff_step_t: torch.Tensor,
        visit_idx: torch.Tensor,
        mask_flags: torch.Tensor | None = None,
        return_intermediates: bool = False,
    ) -> dict[str, torch.Tensor]:
        cal = self.calibrator(patches, pass_idx, diff_step_t, visit_idx, mask_flags=mask_flags)
        h = cal["hidden"]
        for blk in self.prelude:
            h = blk(h, key_mask=mask_flags)
        h_prelude = h

        loop_states: list[torch.Tensor] = []
        gate = torch.sigmoid(self.core_input_gate).view(1, 1, -1)
        for lp in range(self.cfg.n_loops):
            lp_id = torch.tensor(lp, dtype=torch.long, device=h.device)
            lp_emb = self.loop_pass_emb(lp_id).view(1, 1, -1)
            lp_scale = self.loop_pass_scale[lp].view(1, 1, -1)
            if lp > 0:
                h = h * lp_scale + gate * h_prelude + lp_emb
            else:
                h = h * lp_scale + lp_emb
            for blk in self.core:
                h = blk(h)
            if return_intermediates:
                loop_states.append(h)

        h_core_out = h
        out = self.forward_from_hidden(h_core_out, group_rms=cal["group_rms"])
        out["group_rms"] = cal["group_rms"]
        out["x_norm"] = cal["x_norm"]
        out["inv_feats"] = cal["inv_feats"]
        if return_intermediates:
            out["prelude_hidden"] = h_prelude
            out["core_out_hidden"] = h_core_out
            out["loop_states"] = loop_states
        return out


class NonLoopedParamMatchedObserver(nn.Module):
    """P2 U6 C2 untied non-looped control matching P2(R6)^2 C2 unique parameter count."""

    def __init__(self, cfg: BeholderConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.arch_family = "P2 U6 C2 (param-matched)"
        self.calibrator = PassClockCalibrator(cfg)
        self.prelude = nn.ModuleList(
            [TransformerBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout) for _ in range(cfg.n_prelude)]
        )
        self.core = nn.ModuleList(
            [TransformerBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout) for _ in range(cfg.n_core)]
        )
        self.coda = nn.ModuleList(
            [TransformerBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout) for _ in range(cfg.n_coda)]
        )
        self.final_norm = RMSNorm(cfg.d_model)
        self.heads = BeholderHeads(cfg)
        self.heads.tie_init_from_patch_proj(self.calibrator.patch_proj)
        n_exec = cfg.n_prelude + cfg.n_core + cfg.n_coda
        for blk in (*self.prelude, *self.core, *self.coda):
            blk.scale_residual_projections(n_exec)

    def forward(
        self,
        patches: torch.Tensor,
        pass_idx: torch.Tensor,
        diff_step_t: torch.Tensor,
        visit_idx: torch.Tensor,
        mask_flags: torch.Tensor | None = None,
        return_intermediates: bool = False,
    ) -> dict[str, torch.Tensor]:
        cal = self.calibrator(patches, pass_idx, diff_step_t, visit_idx, mask_flags=mask_flags)
        h = cal["hidden"]
        for blk in self.prelude:
            h = blk(h, key_mask=mask_flags)
        h_prelude = h
        for blk in self.core:
            h = blk(h)
        h_core_out = h
        for blk in self.coda:
            h = blk(h)
        h = self.final_norm(h)
        out = self.heads(h, group_rms=cal["group_rms"])
        out["final_hidden"] = h
        out["group_rms"] = cal["group_rms"]
        out["x_norm"] = cal["x_norm"]
        out["inv_feats"] = cal["inv_feats"]
        if return_intermediates:
            out["prelude_hidden"] = h_prelude
            out["core_out_hidden"] = h_core_out
        return out


class NonLoopedFlopMatchedObserver(nn.Module):
    """P2 U12 C2 untied non-looped control matching P2(R6)^2 C2 depth (16 layers) and FLOPs."""

    def __init__(self, cfg: BeholderConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.arch_family = "P2 U12 C2 (flop-matched)"
        self.calibrator = PassClockCalibrator(cfg)
        self.prelude = nn.ModuleList(
            [TransformerBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout) for _ in range(cfg.n_prelude)]
        )
        self.core = nn.ModuleList(
            [
                TransformerBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout)
                for _ in range(cfg.n_core * cfg.n_loops)
            ]
        )
        self.coda = nn.ModuleList(
            [TransformerBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout) for _ in range(cfg.n_coda)]
        )
        self.final_norm = RMSNorm(cfg.d_model)
        self.heads = BeholderHeads(cfg)
        self.heads.tie_init_from_patch_proj(self.calibrator.patch_proj)
        n_exec = cfg.executed_layers_looped
        for blk in (*self.prelude, *self.core, *self.coda):
            blk.scale_residual_projections(n_exec)

    def forward(
        self,
        patches: torch.Tensor,
        pass_idx: torch.Tensor,
        diff_step_t: torch.Tensor,
        visit_idx: torch.Tensor,
        mask_flags: torch.Tensor | None = None,
        return_intermediates: bool = False,
    ) -> dict[str, torch.Tensor]:
        cal = self.calibrator(patches, pass_idx, diff_step_t, visit_idx, mask_flags=mask_flags)
        h = cal["hidden"]
        for blk in self.prelude:
            h = blk(h, key_mask=mask_flags)
        h_prelude = h
        for blk in self.core:
            h = blk(h)
        h_core_out = h
        for blk in self.coda:
            h = blk(h)
        h = self.final_norm(h)
        out = self.heads(h, group_rms=cal["group_rms"])
        out["final_hidden"] = h
        out["group_rms"] = cal["group_rms"]
        out["x_norm"] = cal["x_norm"]
        out["inv_feats"] = cal["inv_feats"]
        if return_intermediates:
            out["prelude_hidden"] = h_prelude
            out["core_out_hidden"] = h_core_out
        return out


# ---------------------------------------------------------------------------
# Evidence-Bound Text Coda (Strictly Separated from Measurable Heads)
# ---------------------------------------------------------------------------


def _canonical_json_digest(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _freeze_head_measurements(head_outputs: Mapping[str, Any]) -> dict[str, Any]:
    """Deep-copy and coerce measurable head outputs to pure Python primitives."""
    frozen: dict[str, Any] = {}
    for k, v in sorted(head_outputs.items()):
        if isinstance(v, torch.Tensor):
            t = v.detach().cpu()
            frozen[k] = float(t.item()) if t.numel() == 1 else [float(x) for x in t.reshape(-1).tolist()]
        elif isinstance(v, (list, tuple)):
            frozen[k] = [float(x) if isinstance(x, (int, float)) else str(x) for x in v]
        elif isinstance(v, (int, float, bool, str)) or v is None:
            frozen[k] = v
        else:
            frozen[k] = copy.deepcopy(v)
    return frozen


def render_evidence_grounded_coda_report(
    head_outputs: Mapping[str, Any],
    provenance: Mapping[str, Any],
    *,
    support_threshold: float = 0.5,
) -> dict[str, Any]:
    """Deterministic evidence-bound text coda renderer.

    Consumes ONLY frozen scalar/list outputs from the four measurable heads plus
    explicit provenance IDs (shard_id, root_id, arch_regime, visit_ids, span_id).
    Never accepts a model handle, never mutates caller head outputs, and never
    replaces or overrides measurable head numbers.
    """
    required_prov = ("shard_id", "root_id", "arch_regime", "visit_ids", "span_id")
    missing = [k for k in required_prov if k not in provenance]
    if missing:
        raise ValueError(f"Evidence-bound coda requires bound provenance keys: {missing}")

    frozen_in = _freeze_head_measurements(head_outputs)
    digest_before = _canonical_json_digest(frozen_in)
    readonly_view = MappingProxyType(frozen_in)

    blc_probs = readonly_view.get("blc_probs")
    if not isinstance(blc_probs, list) or len(blc_probs) != len(BLC_CLASSES):
        raise ValueError("head_outputs['blc_probs'] must be a length-5 probability list")

    pred_idx = max(range(len(blc_probs)), key=lambda i: blc_probs[i])
    pred_class = BLC_CLASSES[pred_idx]
    pred_prob = float(blc_probs[pred_idx])
    p_resolve = float(blc_probs[BLC_CLASS_TO_IDX["RESOLVE"]])
    p_wrong = float(blc_probs[BLC_CLASS_TO_IDX["REINFORCE_WRONG"]])
    p_unknown = float(blc_probs[BLC_CLASS_TO_IDX["UNKNOWN"]])

    margin_shift = float(readonly_view.get("intervention_margin_pred", 0.0))
    sign_prob = float(readonly_view.get("intervention_sign_prob", 0.5))
    support_prob = float(readonly_view.get("support_prob", 1.0))
    masked_patch_r2 = float(readonly_view.get("masked_patch_r2", 0.0))
    next_state_r2 = float(readonly_view.get("next_state_r2", 0.0))

    abstaining = (pred_class == "UNKNOWN") or (support_prob < support_threshold)
    prov_clean = {
        "shard_id": str(provenance["shard_id"]),
        "root_id": str(provenance["root_id"]),
        "arch_regime": str(provenance["arch_regime"]),
        "visit_ids": [int(v) for v in provenance["visit_ids"]],
        "span_id": str(provenance["span_id"]),
    }
    prov_tag = (
        f"[shard={prov_clean['shard_id']} root={prov_clean['root_id']} "
        f"regime={prov_clean['arch_regime']} span={prov_clean['span_id']} "
        f"visits={prov_clean['visit_ids'][0]}..{prov_clean['visit_ids'][-1]}]"
    )

    claims = [
        {
            "claim_id": "blc_transition_state",
            "provenance_tag": prov_tag,
            "measured_class": pred_class,
            "measured_prob": round(pred_prob, 6),
            "resolve_vs_reinforce_wrong_probs": {
                "RESOLVE": round(p_resolve, 6),
                "REINFORCE_WRONG": round(p_wrong, 6),
                "UNKNOWN": round(p_unknown, 6),
            },
            "abstention_status": "ABSTAIN_UNKNOWN" if abstaining else "IN_SUPPORT",
        },
        {
            "claim_id": "causal_intervention_prediction",
            "provenance_tag": prov_tag,
            "measured_margin_shift": round(margin_shift, 6),
            "measured_positive_sign_prob": round(sign_prob, 6),
            "measured_support_prob": round(support_prob, 6),
        },
        {
            "claim_id": "trajectory_reconstruction_fit",
            "provenance_tag": prov_tag,
            "measured_masked_patch_r2": round(masked_patch_r2, 6),
            "measured_next_state_r2": round(next_state_r2, 6),
        },
    ]

    if abstaining:
        summary_line = (
            f"{prov_tag} ABSTAIN_UNKNOWN: support_prob={support_prob:.4f} "
            f"(threshold={support_threshold:.2f}), P(UNKNOWN)={p_unknown:.4f}. "
            f"Raw head readings preserved without override: top_class={pred_class} "
            f"({pred_prob:.4f}), intervention_margin={margin_shift:+.4f}."
        )
    else:
        sign_str = "POSITIVE" if margin_shift >= 0.0 else "NEGATIVE"
        summary_line = (
            f"{prov_tag} IN_SUPPORT: BLC={pred_class} (p={pred_prob:.4f}; "
            f"P(RESOLVE)={p_resolve:.4f}, P(REINFORCE_WRONG)={p_wrong:.4f}); "
            f"intervention_margin={margin_shift:+.4f} ({sign_str}, p_pos={sign_prob:.4f}, "
            f"support={support_prob:.4f}); fit=(masked_r2={masked_patch_r2:.4f}, "
            f"next_state_r2={next_state_r2:.4f})."
        )

    digest_after = _canonical_json_digest(frozen_in)
    assert digest_before == digest_after, "Evidence coda mutated frozen head digest!"

    return {
        "coda_version": "beholder01.evidence_coda.v1",
        "coda_cannot_mutate_heads": True,
        "input_head_digest_sha256": digest_before,
        "post_render_head_digest_sha256": digest_after,
        "provenance": prov_clean,
        "claims": claims,
        "rendered_text": summary_line,
    }


def verify_coda_independence(
    head_outputs: Mapping[str, Any],
    provenance: Mapping[str, Any],
    *,
    support_threshold: float = 0.5,
) -> dict[str, Any]:
    """Verify strict separation: rendering the coda never mutates caller head outputs."""
    before = _freeze_head_measurements(head_outputs)
    before_digest = _canonical_json_digest(before)
    report = render_evidence_grounded_coda_report(
        head_outputs, provenance, support_threshold=support_threshold
    )
    after = _freeze_head_measurements(head_outputs)
    after_digest = _canonical_json_digest(after)
    verified = (
        before_digest == after_digest
        and report["input_head_digest_sha256"] == before_digest
        and report["post_render_head_digest_sha256"] == before_digest
        and report["coda_cannot_mutate_heads"] is True
    )
    return {
        "coda_independence_verified": bool(verified),
        "caller_digest_before": before_digest,
        "caller_digest_after": after_digest,
        "sample_report": report,
    }


# ---------------------------------------------------------------------------
# Exact Meta-Device PyTorch Parameter & Analytic FLOPs Sizing Table
# ---------------------------------------------------------------------------


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def analytic_forward_flops_per_window(
    cfg: BeholderConfig,
    *,
    variant: str,
    seq_len: int = 64,
) -> int:
    """Exact analytic forward FLOPs per trajectory window (2 * MACs + nonlinear/norm ops).

    variant in {"looped_P2R6x2C2", "non_looped_param_matched_P2U6C2", "non_looped_flop_matched_P2U12C2"}.
    """
    t = int(seq_len)
    d = int(cfg.d_model)
    dp = int(cfg.d_patch)
    dff = int(cfg.d_ff)
    nh = int(cfg.n_heads)

    # Calibrator forward FLOPs
    cal_flops = 2 * t * dp * d + 2 * t * d  # patch_proj + out_norm
    if cfg.use_pass_calibration:
        # group RMS + affine pass/diff modulation + 12-dim stats projection + clock additions
        cal_flops += 6 * t * dp + 2 * t * 12 * d + 4 * t * d

    # Single TransformerBlock forward FLOPs on sequence length T
    attn_proj = 2 * t * (4 * d * d)
    attn_qk_av = 2 * (2 * t * t * d) + 5 * nh * t * t
    mlp_swiglu = 2 * t * (3 * d * dff) + 2 * t * dff
    norms_res = 6 * t * d
    block_flops = attn_proj + attn_qk_av + mlp_swiglu + norms_res

    if variant == "looped_P2R6x2C2":
        n_exec = cfg.n_prelude + cfg.n_core * cfg.n_loops + cfg.n_coda
        loop_overhead = cfg.n_loops * (3 * t * d)
    elif variant == "non_looped_param_matched_P2U6C2":
        n_exec = cfg.n_prelude + cfg.n_core + cfg.n_coda
        loop_overhead = 0
    elif variant == "non_looped_flop_matched_P2U12C2":
        n_exec = cfg.n_prelude + cfg.n_core * cfg.n_loops + cfg.n_coda
        loop_overhead = 0
    else:
        raise ValueError(f"Unknown variant: {variant}")

    # Heads FLOPs (identical across all variants)
    masked_head = 2 * t * (d * dp) + 2 * t * d
    next_head = 2 * t * (d * dp) + 2 * t * d
    pool_head = 2 * t * d + 2 * (4 * d * d) + 3 * d
    blc_head = 2 * (d * d + d * cfg.num_blc_classes) + d
    int_head = 2 * (d * d + d * 4) + d
    heads_flops = masked_head + next_head + pool_head + blc_head + int_head

    total = cal_flops + n_exec * block_flops + loop_overhead + 2 * t * d + heads_flops
    return int(total)


def default_sizing_configs() -> list[tuple[BeholderConfig, int, str]]:
    """Standard BEHOLDER scale ladder configurations (cfg, nominal_T_win, stage_role)."""
    return [
        (
            BeholderConfig(
                name="Beholder-Toy-350K",
                d_patch=32,
                d_model=48,
                n_heads=4,
                d_ff=160,
                n_prelude=2,
                n_core=6,
                n_loops=2,
                n_coda=2,
                max_passes=8,
                max_diff_steps=16,
                max_visits=32,
            ),
            9,
            "CPU_QUALIFICATION_TOY",
        ),
        (
            BeholderConfig(
                name="Beholder-50M",
                d_patch=512,
                d_model=640,
                n_heads=10,
                d_ff=1664,
                n_prelude=2,
                n_core=6,
                n_loops=2,
                n_coda=2,
                max_passes=8,
                max_diff_steps=16,
                max_visits=64,
            ),
            64,
            "STAGE_0_PILOT",
        ),
        (
            BeholderConfig(
                name="Beholder-100M",
                d_patch=512,
                d_model=896,
                n_heads=14,
                d_ff=2240,
                n_prelude=2,
                n_core=6,
                n_loops=2,
                n_coda=2,
                max_passes=8,
                max_diff_steps=16,
                max_visits=64,
            ),
            64,
            "MILESTONE_1_TARGET",
        ),
        (
            BeholderConfig(
                name="Beholder-200M",
                d_patch=768,
                d_model=1280,
                n_heads=20,
                d_ff=3072,
                n_prelude=2,
                n_core=6,
                n_loops=2,
                n_coda=2,
                max_passes=8,
                max_diff_steps=16,
                max_visits=64,
            ),
            64,
            "STAGE_2_GATE",
        ),
        (
            BeholderConfig(
                name="Beholder-1B",
                d_patch=1024,
                d_model=2816,
                n_heads=22,
                d_ff=7296,
                n_prelude=2,
                n_core=6,
                n_loops=2,
                n_coda=2,
                max_passes=8,
                max_diff_steps=16,
                max_visits=64,
            ),
            64,
            "STAGE_3_COMPARISON_GATE",
        ),
    ]


def build_beholder_sizing_table(out_path: Path | None = None) -> dict[str, Any]:
    """Instantiate exact meta-device PyTorch models (0 RAM/VRAM) and compute sizing table."""
    assert not torch.cuda.is_initialized(), "CUDA must never be initialized in BEHOLDER-01 CPU pipeline!"

    entries: list[dict[str, Any]] = []
    with torch.device("meta"):
        for cfg, t_win, role in default_sizing_configs():
            m_looped = BeholderLoopedObserver(cfg)
            m_param = NonLoopedParamMatchedObserver(cfg)
            m_flop = NonLoopedFlopMatchedObserver(cfg)

            p_looped = count_parameters(m_looped)
            p_param = count_parameters(m_param)
            p_flop = count_parameters(m_flop)

            f_looped = analytic_forward_flops_per_window(cfg, variant="looped_P2R6x2C2", seq_len=t_win)
            f_param = analytic_forward_flops_per_window(cfg, variant="non_looped_param_matched_P2U6C2", seq_len=t_win)
            f_flop = analytic_forward_flops_per_window(cfg, variant="non_looped_flop_matched_P2U12C2", seq_len=t_win)

            param_match_rel_diff = abs(p_looped - p_param) / float(p_looped)
            flop_match_rel_diff = abs(f_looped - f_flop) / float(f_looped)

            assert param_match_rel_diff <= 0.02, (
                f"{cfg.name} param-matched control exceeded 2% tolerance: {param_match_rel_diff:.4%}"
            )
            assert flop_match_rel_diff <= 0.01, (
                f"{cfg.name} FLOP-matched control exceeded 1% tolerance: {flop_match_rel_diff:.4%}"
            )

            entries.append(
                {
                    "name": cfg.name,
                    "stage_role": role,
                    "seq_len_window": t_win,
                    "config": asdict(cfg),
                    "looped_P2R6x2C2": {
                        "unique_params": p_looped,
                        "unique_params_millions": round(p_looped / 1e6, 4),
                        "unique_transformer_blocks": cfg.unique_blocks_looped,
                        "executed_transformer_layers": cfg.executed_layers_looped,
                        "forward_flops_per_window": f_looped,
                        "forward_gflops_per_window": round(f_looped / 1e9, 6),
                    },
                    "non_looped_param_matched_P2U6C2": {
                        "unique_params": p_param,
                        "unique_params_millions": round(p_param / 1e6, 4),
                        "unique_transformer_blocks": cfg.n_prelude + cfg.n_core + cfg.n_coda,
                        "executed_transformer_layers": cfg.n_prelude + cfg.n_core + cfg.n_coda,
                        "forward_flops_per_window": f_param,
                        "forward_gflops_per_window": round(f_param / 1e9, 6),
                        "param_rel_diff_vs_looped": round(param_match_rel_diff, 6),
                        "within_2pct_param_match": bool(param_match_rel_diff <= 0.02),
                    },
                    "non_looped_flop_matched_P2U12C2": {
                        "unique_params": p_flop,
                        "unique_params_millions": round(p_flop / 1e6, 4),
                        "unique_transformer_blocks": cfg.n_prelude + cfg.n_core * cfg.n_loops + cfg.n_coda,
                        "executed_transformer_layers": cfg.n_prelude + cfg.n_core * cfg.n_loops + cfg.n_coda,
                        "forward_flops_per_window": f_flop,
                        "forward_gflops_per_window": round(f_flop / 1e9, 6),
                        "flop_rel_diff_vs_looped": round(flop_match_rel_diff, 6),
                        "param_savings_vs_flop_matched": round(1.0 - (p_looped / float(p_flop)), 6),
                    },
                }
            )

    assert not torch.cuda.is_initialized(), "CUDA unexpectedly initialized during meta-device sizing!"

    table = {
        "schema_version": "beholder01.arch_sizing.v1",
        "device": "meta",
        "gpu_vram_mib": 0,
        "torch_cuda_initialized": bool(torch.cuda.is_initialized()),
        "torch_version": torch.__version__,
        "architecture_notation": "P2(R6)^2 C2 (2 prelude + 6-layer core x 2 loops + 2 coda = 16 executed layers)",
        "blc_classes": list(BLC_CLASSES),
        "coda_contract": {
            "measurable_heads": [
                "head_masked_patch",
                "head_next_state",
                "head_blc_transition",
                "head_intervention",
            ],
            "text_coda_strictly_separated": True,
            "coda_cannot_mutate_heads": True,
        },
        "models": entries,
    }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(table, indent=2, sort_keys=False) + "\n", encoding="utf-8", newline="\n")

    return table


def main() -> None:
    this_dir = Path(__file__).resolve().parent
    out_path = this_dir / "receipts" / "beholder_arch_sizing.json"
    table = build_beholder_sizing_table(out_path=out_path)
    for row in table["models"]:
        lp = row["looped_P2R6x2C2"]
        pm = row["non_looped_param_matched_P2U6C2"]
        fm = row["non_looped_flop_matched_P2U12C2"]
        print(
            f"{row['name']:18s} | looped={lp['unique_params_millions']:9.4f}M ({lp['executed_transformer_layers']}L, "
            f"{lp['forward_gflops_per_window']:8.4f} GF) | "
            f"param_ctrl={pm['unique_params_millions']:9.4f}M (diff={pm['param_rel_diff_vs_looped']:.4%}) | "
            f"flop_ctrl={fm['unique_params_millions']:9.4f}M (flop_diff={fm['flop_rel_diff_vs_looped']:.4%}, "
            f"param_savings={fm['param_savings_vs_flop_matched']:.2%})"
        )


if __name__ == "__main__":
    main()
