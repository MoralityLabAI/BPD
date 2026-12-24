"""Exact Zero-Copy mmap Safetensors Streaming Runner for Inkling-2-Mini (Stock & Goodfire QK-Neurons).

Solves the Phase 0 memory wall without ANY unqualified quantization:
  - Standard `transformers 5.24.1` (`Inkling2LoopDequantizeExperts`) materializes all 26.39B
    parameters into BF16 (~49.15 GiB stock / ~49.62 GiB QK-Neurons), exceeding 16 GiB VRAM and
    47 GiB host RAM.
  - This runner opens official `model-00001-of-00001.safetensors` (and optional Goodfire
    `qk_neurons.safetensors`) via zero-copy `safetensors.safe_open(..., device="cpu")`, keeping
    dense BF16 attention/norms/routers resident (~1.48 GiB + 0.89 GiB QK-neurons) and slicing ONLY
    the top-8 active MoE experts per token (`get_slice(key)[expert_idx]`) with exact official
    NVFP4 (E2M1 + F8_E4M3 block-16 + amax/outer_scale_denominator) and MXFP8 (F8_E4M3 + UE8M0
    block-32) dequantization matching `transformers.core_model_loading.Inkling2LoopDequantizeExperts`.

Exposes read-only LSA visit/block interface hooks across all 48 logical visits (v0..v47):
  - Prelude Block 1:     L0..L5   (visits 0..5)
  - Looped Core Pass 1:  L6..L17  (visits 6..17,  Blocks 2 & 3)
  - Looped Core Pass 2:  L6..L17  (visits 18..29, Blocks 2 & 3 + cross-pass messages)
  - Looped Core Pass 3:  L6..L17  (visits 30..41, Blocks 2 & 3 + cross-pass messages)
  - Coda Block 4:        L18..L23 (visits 42..47)

Projected peak RAM on full 26.4B checkpoint: ~3.82 GiB host RAM, 0 MiB GPU VRAM.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

E2M1_VALUES = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
_E2M1_LUT: torch.Tensor | None = None


def _get_byte_to_e2m1_lut(device: torch.device) -> torch.Tensor:
    global _E2M1_LUT
    if _E2M1_LUT is None or _E2M1_LUT.device != device:
        vals = torch.tensor(E2M1_VALUES, dtype=torch.float32, device=device)
        byte = torch.arange(256, device=device)
        _E2M1_LUT = torch.stack((vals[byte & 0xF], vals[byte >> 4]), dim=-1)  # [256, 2]
    return _E2M1_LUT


@torch.no_grad()
def dequantize_nvfp4_expert(
    weight_u8: torch.Tensor,         # [rows, cols // 2] uint8
    scale_f8: torch.Tensor,          # [rows, cols // 16] float8_e4m3fn
    amax: torch.Tensor,              # scalar float32
    outer_denom: torch.Tensor,       # scalar float32
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Bit-exact single-expert NVFP4 dequantization matching transformers Inkling2LoopDequantizeExperts."""
    rows, half_cols = weight_u8.shape
    cols = half_cols * 2
    lut = _get_byte_to_e2m1_lut(weight_u8.device)
    codes = weight_u8.to(torch.uint8).long()
    block_scale = scale_f8.float()  # [rows, cols // 16]
    vals = lut[codes].reshape(*block_scale.shape, 16) * block_scale[..., None]
    factor = amax.float() / outer_denom.float()
    return (vals * factor).reshape(rows, cols).to(dtype)


@torch.no_grad()
def dequantize_mxfp8_expert(
    weight_f8: torch.Tensor,         # [rows, cols] float8_e4m3fn
    scale_ue8m0: torch.Tensor,       # [rows, cols // 32] uint8
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Bit-exact single-expert MXFP8 dequantization matching transformers Inkling2LoopDequantizeExperts."""
    rows, cols = weight_f8.shape
    block_scale = scale_ue8m0.float()  # [rows, cols // 32]
    vals = weight_f8.float().reshape(*block_scale.shape, 32)
    vals = vals * torch.exp2(block_scale - 127.0)[..., None]
    return vals.reshape(rows, cols).to(dtype)


def rms_norm_unweighted(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    dt = x.dtype
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)).to(dt)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    dt = x.dtype
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (weight * xf).to(dt)


def l2_clip(x: torch.Tensor, threshold: float) -> torch.Tensor:
    dt = x.dtype
    xf = x.float()
    norm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    return (xf * (threshold / (norm + 1e-6)).clamp(max=1.0)).to(dt)


def softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    return torch.tanh(x / cap) * cap


@dataclass
class LSATraceRecord:
    """Read-only per-visit LSA trace capturing block, pass, residual, and Q/K neuron stats."""
    visit_idx: int
    physical_layer: int
    block_id: int          # 1=prelude, 2/3=loop_core, 4=coda
    loop_pass: int         # 0 for prelude/coda, 1..3 for looped core
    is_global: bool
    resid_post_last: torch.Tensor                     # [d_model] float32 at final prompt token
    attn_res_weights_last: list[float]                # depth-wise alpha over available blocks
    cross_loop_weights_last: list[float] | None       # beta over [B2, B3] from previous pass (if pass >= 2)
    qk_mode: str                                      # "stock" or "qk_neurons"
    q_last: torch.Tensor | None = None                # [n_qh * head_dim] or neuron z_q [n_qh * m]
    k_last: torch.Tensor | None = None
    q_active_frac: float | None = None
    k_active_frac: float | None = None


@dataclass
class StreamingForwardOutput:
    logits_last: torch.Tensor                         # [unpadded_vocab_size] float32
    final_hidden_last: torch.Tensor                   # [d_model] float32
    visits: list[LSATraceRecord] = field(default_factory=list)


class QKNeuronLinear(nn.Module):
    """Exact mirror of Goodfire/Inkling-2-Mini-QK-Neurons `QKNeuronProjection`."""

    def __init__(
        self,
        weight: torch.Tensor,
        bias: torch.Tensor,
        dec: torch.Tensor,
        num_heads: int,
        neurons_per_head: int,
        head_dim: int,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.neurons_per_head = neurons_per_head
        self.head_dim = head_dim
        self.register_buffer("weight", weight)
        self.register_buffer("bias", bias)
        self.register_buffer("dec", dec)

    def forward_with_neurons(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = x.shape
        x2 = x.reshape(-1, orig_shape[-1])
        z_flat = F.relu(F.linear(x2.to(self.weight.dtype), self.weight, self.bias))
        z = z_flat.view(-1, self.num_heads, self.neurons_per_head)
        out = torch.bmm(z.transpose(0, 1), self.dec).transpose(0, 1)
        y = out.reshape(*orig_shape[:-1], self.num_heads * self.head_dim).to(x.dtype)
        return y, z_flat.reshape(*orig_shape[:-1], self.num_heads * self.neurons_per_head)


class Inkling2MmapStreamingRunner:
    """Zero-copy mmap streaming exact runner for official Inkling-2-Mini & Goodfire QK-Neurons.

    Works on BOTH full 26.4B checkpoints (official `model-00001-of-00001.safetensors` +
    optional `qk_neurons.safetensors`) AND miniature synthetic safetensors fixtures for
    bit-exact parity testing against `transformers.Inkling2LoopForConditionalGeneration`.
    """

    def __init__(
        self,
        model_safetensors: Path,
        config_dict: dict[str, Any],
        qk_neurons_safetensors: Path | None = None,
        dtype: torch.dtype = torch.bfloat16,
        device: str = "cpu",
    ):
        self.model_path = Path(model_safetensors)
        self.qk_path = Path(qk_neurons_safetensors) if qk_neurons_safetensors else None
        self.dtype = dtype
        self.device = torch.device(device)

        tc = config_dict.get("text_config", config_dict)
        self.hidden_size = int(tc["hidden_size"])
        self.num_hidden_layers = int(tc["num_hidden_layers"])
        self.vocab_size = int(tc["vocab_size"])
        self.unpadded_vocab_size = int(tc.get("unpadded_vocab_size", self.vocab_size))
        self.num_heads = int(tc["num_attention_heads"])
        self.num_kv_heads = int(tc["num_key_value_heads"])
        self.head_dim = int(tc["head_dim"])
        self.n_kv_groups = self.num_heads // self.num_kv_heads
        self.d_rel = int(tc["d_rel"])
        self.rel_extent = int(tc["rel_extent"])
        self.sliding_window = int(tc["sliding_window_size"])
        self.local_layer_ids = set(tc["local_layer_ids"])
        self.sconv_k = int(tc["sconv_kernel_size"])
        self.rms_eps = float(tc["rms_norm_eps"])
        self.qk_clip = float(tc["qk_l2_clip_threshold"])
        self.rel_clip = float(tc["rel_l2_clip_threshold"])
        self.log_floor = float(tc["log_scaling_n_floor"])
        self.log_alpha = float(tc["log_scaling_alpha"])
        self.final_softcap = float(tc["final_logit_softcapping"])
        self.block_size = int(tc["n_layers_per_attn_res_block"])
        self.n_experts = int(tc["n_routed_experts"])
        self.top_k = int(tc["num_experts_per_tok"])
        self.route_scale = float(tc["route_scale"])
        self.gate_softcap = float(tc["mlp_gate_softcap"])
        self.up_softcap = float(tc["mlp_up_softcap"])
        lc = tc["loop_config"]
        self.loop_start = int(lc["core_start"])
        self.loop_end = int(lc["core_end"])
        self.num_passes = int(lc["num_passes"])

        self.qk_cfg = config_dict.get("qk_neurons_config") or {}
        self.neurons_per_head = int(self.qk_cfg.get("neurons_per_head", 256))

        self._st = safe_open(str(self.model_path), framework="pt", device="cpu")
        self._keys = set(self._st.keys())
        self._qk_st = safe_open(str(self.qk_path), framework="pt", device="cpu") if self.qk_path else None

    def _get(self, key: str, to_dtype: torch.dtype | None = None) -> torch.Tensor:
        t = self._st.get_tensor(key)
        if to_dtype is not None:
            t = t.to(to_dtype)
        return t.to(self.device)

    def _get_expert_weights(self, li: int, expert_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Slice & dequantize ONLY a single expert (0 full-128-expert materialization!)."""
        p = f"model.llm.layers.{li}.mlp.experts"
        w13_key = f"{p}.w13_weight"
        w2_key = f"{p}.w2_weight"
        w13_slice = self._st.get_slice(w13_key)[expert_idx].to(self.device)
        w2_slice = self._st.get_slice(w2_key)[expert_idx].to(self.device)

        if f"{p}.w13_weight_amax" in self._keys:
            # Official NVFP4 format (layers 0..19)
            w13 = dequantize_nvfp4_expert(
                w13_slice,
                self._st.get_slice(f"{p}.w13_weight_scale")[expert_idx].to(self.device),
                self._st.get_slice(f"{p}.w13_weight_amax")[expert_idx].to(self.device),
                self._st.get_tensor(f"{p}.w13_weight_outer_scale_denominator").to(self.device),
                dtype=self.dtype,
            )
            w2 = dequantize_nvfp4_expert(
                w2_slice,
                self._st.get_slice(f"{p}.w2_weight_scale")[expert_idx].to(self.device),
                self._st.get_slice(f"{p}.w2_weight_amax")[expert_idx].to(self.device),
                self._st.get_tensor(f"{p}.w2_weight_outer_scale_denominator").to(self.device),
                dtype=self.dtype,
            )
            return w13, w2
        elif f"{p}.w13_weight_scale" in self._keys:
            # Official MXFP8 format (layers 20..23)
            w13 = dequantize_mxfp8_expert(
                w13_slice,
                self._st.get_slice(f"{p}.w13_weight_scale")[expert_idx].to(self.device),
                dtype=self.dtype,
            )
            w2 = dequantize_mxfp8_expert(
                w2_slice,
                self._st.get_slice(f"{p}.w2_weight_scale")[expert_idx].to(self.device),
                dtype=self.dtype,
            )
            return w13, w2
        else:
            # Plain BF16/FP32 experts (e.g. miniature parity fixture)
            return w13_slice.to(self.dtype), w2_slice.to(self.dtype)

    def _block_attn_res(
        self, block_states: torch.Tensor, partial: torch.Tensor, query: torch.Tensor
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        """Exact mirror of `Inkling2LoopBlockAttentionResidual` returning (outputs, attn_weights)."""
        stacked = torch.cat([block_states, partial.unsqueeze(-2)], dim=-2).float()
        stacked = rms_norm_unweighted(stacked, eps=1e-6)  # [B, T, M, H]
        q = query.float().view(-1, self.hidden_size)      # [n_q, H]
        q = q.expand(*stacked.shape[:-2], -1, -1)         # [B, T, n_q, H]
        scores = torch.matmul(q, stacked.transpose(-2, -1)) * (self.hidden_size ** -0.5)
        w = F.softmax(scores, dim=-1, dtype=torch.float32)  # [B, T, n_q, M]
        out = torch.matmul(w, stacked)                       # [B, T, n_q, H]
        return list(out.unbind(-2)), w

    def _message_attn_res(
        self, prev_blocks: torch.Tensor, prev_partial: torch.Tensor, query4: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact mirror of `Inkling2LoopMessageAttentionResidual` returning (messages [B,T,4,H], w)."""
        stacked = torch.cat([prev_blocks, prev_partial.unsqueeze(-2)], dim=-2).float()
        stacked = rms_norm_unweighted(stacked, eps=1e-6)
        q = query4.float().expand(*stacked.shape[:-2], -1, -1)  # [B, T, 4, H]
        scores = torch.matmul(q, stacked.transpose(-2, -1)) * (self.hidden_size ** -0.5)
        w = F.softmax(scores, dim=-1, dtype=torch.float32)       # [B, T, 4, M]
        out = torch.matmul(w, stacked)                           # [B, T, 4, H]
        return out, w

    def _message_gate(self, h: torch.Tensor, msg: torch.Tensor, li: int, ctrl: str) -> torch.Tensor:
        """Exact mirror of `Inkling2LoopMessageGate`."""
        hf, mf = h.float(), msg.float()
        p = f"model.llm.layers.{li}.controllers.{ctrl}"
        w_down = self._get(f"{p}.down_weight", self.dtype)
        w_forget = self._get(f"{p}.forget_weight", torch.float32)
        w_gain = self._get(f"{p}.gain_weight", torch.float32)
        cat = torch.cat([rms_norm_unweighted(hf, self.rms_eps), rms_norm_unweighted(mf, self.rms_eps)], dim=-1)
        z = F.linear(cat.to(w_down.dtype), w_down).float()
        fg = torch.tanh(F.linear(z, w_forget))
        mg = torch.tanh(F.linear(z, w_gain))
        return (1.0 - fg) * hf + mg * mf

    def _short_conv(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """Exact mirror of `Inkling2LoopShortConvolution` (prefill, no padding)."""
        dt = x.dtype
        xf = x.float()
        res = xf
        seq_len = xf.shape[1]
        w = weight.squeeze(1).float()  # [C, K]
        pad = w.shape[-1] - 1
        out = F.conv1d(xf.transpose(1, 2), w.unsqueeze(1), padding=pad, groups=w.shape[0])[:, :, :seq_len]
        out = out.transpose(1, 2)
        return ((out + res) / math.sqrt(self.sconv_k + 1)).to(dt)

    def _dynamic_short_conv(
        self, x: torch.Tensor, dyn_in: torch.Tensor, static_w: torch.Tensor, proj_w: torch.Tensor, num_heads: int
    ) -> torch.Tensor:
        """Exact mirror of `Inkling2LoopDynamicShortConvolution` (prefill, no padding)."""
        dt = x.dtype
        bsz, seq_len, hdim = x.shape
        k = self.sconv_k
        dyn = F.linear(dyn_in.to(proj_w.dtype), proj_w).float()
        dyn = dyn.view(bsz, seq_len, num_heads, 1, k)
        w = static_w.float().T.view(num_heads, -1, k) + dyn
        xf = x.float()
        ctx = F.pad(xf.transpose(1, 2), (k - 1, 0))[..., -(seq_len + k - 1):]
        windows = ctx.unfold(-1, k, 1).flip(-1).transpose(1, 2).reshape(bsz, seq_len, num_heads, -1, k)
        out = (windows * w).sum(-1).reshape(bsz, seq_len, hdim)
        return ((out + xf) / math.sqrt(2 * k + 1)).to(dt)

    def _project_q_or_k(self, x: torch.Tensor, li: int, side: str) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Runs either stock linear projection OR exact Goodfire `QKNeuronProjection`."""
        if self._qk_st is None:
            key = f"model.llm.layers.{li}.attn.{'wq_du' if side == 'q' else 'wk_dv'}.weight"
            w = self._get(key, self.dtype)
            return F.linear(x.to(w.dtype), w).to(x.dtype), None
        nh = self.num_heads if side == "q" else self.num_kv_heads
        w = self._qk_st.get_tensor(f"layers.{li}.w{side}").to(device=self.device, dtype=self.dtype)
        b = self._qk_st.get_tensor(f"layers.{li}.b{side}").to(device=self.device, dtype=self.dtype)
        dec = self._qk_st.get_tensor(f"layers.{li}.dec_{side}").to(device=self.device, dtype=self.dtype)
        proj = QKNeuronLinear(w, b, dec, nh, self.neurons_per_head, self.head_dim)
        return proj.forward_with_neurons(x)

    def _run_layer(
        self,
        li: int,
        visit_idx: int,
        loop_pass: int,
        hidden_states: torch.Tensor,   # [1, T, H]
        block_states: torch.Tensor,    # [1, T, n_blocks, H]
        position_ids: torch.Tensor,    # [1, T]
        rel_dist: torch.Tensor,        # [T, T]
        messages: torch.Tensor | None, # [1, T, 4, H]
        xloop_w: torch.Tensor | None,  # [1, T, 4, 2]
        capture_qk: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, LSATraceRecord]:
        dtype = hidden_states.dtype
        is_sliding = li in self.local_layer_ids
        is_boundary = (li % self.block_size) == 0
        block_residual = hidden_states
        p = f"model.llm.layers.{li}"

        # 1. Block Attention Residual input
        if li > 0:
            aq = self._get(f"model.llm.attn_res.attn_queries.{li - 1}", torch.float32)
            outs, attn_res_w = self._block_attn_res(block_states, hidden_states, aq)
            if is_sliding:
                q_h = k_h = v_h = outs[0]
            else:
                q_h, k_h, v_h = outs[0], outs[1], outs[2]
            ar_weights_last = attn_res_w[0, -1, 0].tolist()
        else:
            q_h = k_h = v_h = hidden_states
            ar_weights_last = [1.0]

        # 2. Cross-pass message gating (passes >= 2 in looped core)
        if messages is not None:
            mq, mk, mv, mmlp = messages.unbind(-2)
            q_h = self._message_gate(q_h, mq, li, "attn")
            k_h = self._message_gate(k_h, mk, li, "k")
            v_h = self._message_gate(v_h, mv, li, "v")

        # 3. Input RMSNorms
        if is_sliding:
            wn = self._get(f"{p}.attn_norm.weight", self.dtype)
            if messages is None:
                q_in = k_in = v_in = rms_norm(q_h, wn, self.rms_eps).to(dtype)
            else:
                q_in = rms_norm(q_h, wn, self.rms_eps).to(dtype)
                k_in = rms_norm(k_h, wn, self.rms_eps).to(dtype)
                v_in = rms_norm(v_h, wn, self.rms_eps).to(dtype)
        else:
            q_in = rms_norm(q_h, self._get(f"{p}.q_input_norm.weight", self.dtype), self.rms_eps).to(dtype)
            k_in = rms_norm(k_h, self._get(f"{p}.k_input_norm.weight", self.dtype), self.rms_eps).to(dtype)
            v_in = rms_norm(v_h, self._get(f"{p}.v_input_norm.weight", self.dtype), self.rms_eps).to(dtype)

        # 4. Self-attention (Q/K stock or QK-neurons)
        q_raw, z_q = self._project_q_or_k(q_in, li, "q")
        k_raw, z_k = self._project_q_or_k(k_in, li, "k")
        v_raw = F.linear(v_in.to(self.dtype), self._get(f"{p}.attn.wv_dv.weight", self.dtype))

        if is_sliding:
            k_conv = self._short_conv(k_raw, self._get(f"{p}.attn.k_sconv.weight", torch.float32))
            v_conv = self._short_conv(v_raw, self._get(f"{p}.attn.v_sconv.weight", torch.float32))
        else:
            k_conv = self._dynamic_short_conv(
                k_raw, k_in,
                self._get(f"{p}.attn.k_sconv.static_w", self.dtype),
                self._get(f"{p}.attn.k_sconv.weight_proj", self.dtype),
                self.num_kv_heads,
            )
            v_conv = self._dynamic_short_conv(
                v_raw, v_in,
                self._get(f"{p}.attn.v_sconv.static_w", self.dtype),
                self._get(f"{p}.attn.v_sconv.weight_proj", self.dtype),
                self.num_kv_heads,
            )

        q_scale = self._get(f"{p}.attn.q_l2_clip.scale", torch.float32)
        q_st = l2_clip(q_raw.view(1, -1, self.num_heads, self.head_dim).float() * q_scale, self.qk_clip).to(dtype)
        if not is_sliding:
            tau = 1.0 + self.log_alpha * torch.log(((position_ids + 1).float() / self.log_floor).clamp(min=1.0))
            q_st = (q_st.float() * tau[..., None, None]).to(dtype)
        q_st = q_st.transpose(1, 2)  # [1, Hq, T, D]
        k_st = l2_clip(k_conv.view(1, -1, self.num_kv_heads, self.head_dim), self.qk_clip).transpose(1, 2)
        v_st = rms_norm_unweighted(v_conv.view(1, -1, self.num_kv_heads, self.head_dim), self.rms_eps).transpose(1, 2)

        # Relative position bias
        r_raw = F.linear(q_in.to(self.dtype), self._get(f"{p}.attn.wr_du.weight", self.dtype))
        r_scale = self._get(f"{p}.attn.rel_l2_clip.scale", torch.float32)
        r_st = l2_clip(r_raw.view(1, -1, self.num_heads, self.d_rel).float() * r_scale, self.rel_clip).to(dtype)
        if not is_sliding:
            r_st = (r_st.float() * tau[..., None, None]).to(dtype)
        rel_ext = self.sliding_window if is_sliding else self.rel_extent
        rel_proj = self._get(f"{p}.attn.rel_logits_proj.proj", self.dtype)
        rel_logits = (r_st @ rel_proj).transpose(1, 2)  # [1, Hq, T, rel_ext]
        g_idx = rel_dist.clamp(0, rel_ext - 1).expand(1, self.num_heads, -1, -1)
        pos_bias = rel_logits.gather(-1, g_idx).masked_fill((rel_dist < 0) | (rel_dist >= rel_ext), 0.0)

        # Causal + optional SWA mask + learned sinks
        T = hidden_states.shape[1]
        causal_bad = rel_dist < 0
        if is_sliding:
            causal_bad = causal_bad | (rel_dist >= self.sliding_window)
        attn_mask = torch.zeros((1, 1, T, T), dtype=dtype, device=self.device).masked_fill(causal_bad, float("-inf"))
        sinks = F.linear(q_in.to(self.dtype), self._get(f"{p}.attn.attn_sink_proj.weight", self.dtype)).transpose(1, 2).unsqueeze(-1)

        k_rep = k_st.repeat_interleave(self.n_kv_groups, dim=1)
        v_rep = v_st.repeat_interleave(self.n_kv_groups, dim=1)
        scores = torch.matmul(q_st, k_rep.transpose(2, 3)) * (self.head_dim ** -0.5) + pos_bias + attn_mask
        attn_w = F.softmax(torch.cat([scores, sinks], dim=-1).float(), dim=-1)[..., :-1].to(dtype)
        attn_out = torch.matmul(attn_w, v_rep).transpose(1, 2).contiguous().reshape(1, T, -1)

        # Gated O projection + post-attn conv
        gate = torch.sigmoid(F.linear(q_in.to(self.dtype), self._get(f"{p}.attn.gate_attn.weight", self.dtype)).float())
        attn_out = (attn_out.float() * gate).to(dtype)
        attn_out = F.linear(attn_out, self._get(f"{p}.attn.wo_ud.weight", self.dtype))
        attn_out = self._short_conv(attn_out, self._get(f"{p}.attn_sconv.weight", torch.float32))

        # 5. Block residual update
        res = h_cur = attn_out.float()
        if is_boundary:
            block_states_mlp = torch.cat([block_states, block_residual.unsqueeze(-2)], dim=-2)
        else:
            block_states_mlp = block_states
            res = h_cur = block_residual.float() + h_cur

        # 6. Sparse MoE FFN (zero-copy single-active-expert slicing!)
        mq_mlp = self._get(f"model.llm.attn_res.mlp_queries.{li}", torch.float32)
        h_mlp = self._block_attn_res(block_states_mlp, h_cur, mq_mlp)[0][0]
        if messages is not None:
            h_mlp = self._message_gate(h_mlp, mmlp, li, "mlp")
        h_mlp_in = rms_norm(h_mlp, self._get(f"{p}.mlp_norm.weight", self.dtype), self.rms_eps).to(dtype)

        flat = h_mlp_in.reshape(-1, self.hidden_size)
        r_logits = F.linear(flat.float(), self._get(f"{p}.mlp.gate.weight", torch.float32))
        r_scores = torch.sigmoid(r_logits)
        r_bias = self._get(f"{p}.mlp.gate.bias", torch.float32) if f"{p}.mlp.gate.bias" in self._keys else 0.0
        topk_idx = torch.topk(r_scores + r_bias, self.top_k, dim=-1, sorted=False).indices
        topk_w = r_scores.gather(1, topk_idx)
        topk_w = (topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)) * self.route_scale

        moe_out = torch.zeros_like(flat, dtype=torch.float32)
        for e_id in torch.unique(topk_idx).tolist():
            tok_pos, slot_pos = torch.where(topk_idx == e_id)
            w13, w2 = self._get_expert_weights(li, e_id)
            gu = F.linear(flat[tok_pos], w13)
            # Original checkpoint interleaves gate (even rows) and up (odd rows): Interleave(dim=1)
            g_part, u_part = gu[..., 0::2], gu[..., 1::2]
            act = (softcap(g_part.float(), self.gate_softcap) * torch.sigmoid(g_part.float()) * softcap(u_part.float(), self.up_softcap)).to(dtype)
            down = F.linear(act, w2).float()
            moe_out.index_add_(0, tok_pos, down * topk_w[tok_pos, slot_pos, None])

        h_mlp_out = moe_out.reshape(1, T, self.hidden_size).to(dtype)
        h_mlp_out = self._short_conv(h_mlp_out, self._get(f"{p}.mlp_sconv.weight", torch.float32))
        new_h = (res + h_mlp_out).to(dtype)

        # Outer loop updates block_states on block boundaries
        next_block_states = block_states_mlp if is_boundary else block_states

        block_id = (li // self.block_size) + 1
        rec = LSATraceRecord(
            visit_idx=visit_idx,
            physical_layer=li,
            block_id=block_id,
            loop_pass=loop_pass,
            is_global=(not is_sliding),
            resid_post_last=new_h[0, -1].detach().float().cpu(),
            attn_res_weights_last=[round(float(x), 6) for x in ar_weights_last],
            cross_loop_weights_last=[round(float(x), 6) for x in xloop_w[0, -1, 0].tolist()] if xloop_w is not None else None,
            qk_mode="qk_neurons" if self._qk_st is not None else "stock",
            q_last=(z_q[0, -1].detach().float().cpu() if z_q is not None else q_raw[0, -1].detach().float().cpu()) if capture_qk else None,
            k_last=(z_k[0, -1].detach().float().cpu() if z_k is not None else k_raw[0, -1].detach().float().cpu()) if capture_qk else None,
            q_active_frac=float((z_q > 0).float().mean().item()) if z_q is not None else None,
            k_active_frac=float((z_k > 0).float().mean().item()) if z_k is not None else None,
        )
        return new_h, next_block_states, rec

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor, capture_qk: bool = False) -> StreamingForwardOutput:
        assert input_ids.ndim == 2 and input_ids.shape[0] == 1
        T = input_ids.shape[1]
        pos_ids = torch.arange(T, device=self.device).unsqueeze(0)
        rel_dist = pos_ids[0][:, None] - pos_ids[0][None, :]

        # Embed + embed_norm
        emb_w = self._st.get_slice("model.llm.embed.weight")
        # Slice only token rows needed (saves reading entire 926 MB embedding table!)
        ids_list = input_ids[0].tolist()
        emb_rows = torch.stack([emb_w[i].to(self.device, self.dtype) for i in ids_list], dim=0).unsqueeze(0)
        h = rms_norm(emb_rows, self._get("model.llm.embed_norm.weight", self.dtype), self.rms_eps).to(self.dtype)
        block_states = h.new_zeros(1, T, 0, self.hidden_size)

        # Build message query table [num_loop_layers, 4, H] matching Inkling2LoopMergeMessageQueries
        mc_q = self._get("model.llm.middle_cycle_cross_pass_queries", torch.float32)       # [2*L_loop, H] -> (attn, mlp) interleaved
        mc_kv = self._get("model.llm.middle_cycle_cross_pass_kv_queries", torch.float32)   # [2*L_loop, H] -> (k, v) interleaved
        n_loop = self.loop_end - self.loop_start
        msg_queries = torch.stack([
            mc_q[0::2],   # query (attn)
            mc_kv[0::2],  # key
            mc_kv[1::2],  # value
            mc_q[1::2],   # mlp
        ], dim=1)  # [n_loop, 4, H]

        traces: list[LSATraceRecord] = []
        v_idx = 0

        # Prelude (Block 1: L0..loop_start-1)
        for li in range(0, self.loop_start):
            h, block_states, rec = self._run_layer(li, v_idx, 0, h, block_states, pos_ids, rel_dist, None, None, capture_qk)
            traces.append(rec)
            v_idx += 1

        pre_loop_h, pre_loop_blocks = h, block_states
        num_pre_blocks = pre_loop_blocks.shape[-2]

        # Pass 1 over looped core
        for li in range(self.loop_start, self.loop_end):
            h, block_states, rec = self._run_layer(li, v_idx, 1, h, block_states, pos_ids, rel_dist, None, None, capture_qk)
            traces.append(rec)
            v_idx += 1

        # Passes 2..num_passes over looped core with cross-pass messages
        for lp in range(2, self.num_passes + 1):
            prev_blocks = block_states[..., num_pre_blocks + 1:, :]
            prev_h = h
            h, block_states = pre_loop_h, pre_loop_blocks
            for j, li in enumerate(range(self.loop_start, self.loop_end)):
                msgs, xw = self._message_attn_res(prev_blocks, prev_h, msg_queries[j])
                h, block_states, rec = self._run_layer(li, v_idx, lp, h, block_states, pos_ids, rel_dist, msgs, xw, capture_qk)
                traces.append(rec)
                v_idx += 1

        # Coda (Block 4: loop_end..num_hidden_layers-1)
        for li in range(self.loop_end, self.num_hidden_layers):
            h, block_states, rec = self._run_layer(li, v_idx, 0, h, block_states, pos_ids, rel_dist, None, None, capture_qk)
            traces.append(rec)
            v_idx += 1

        # Final Block-AttnRes + RMSNorm + unembed + softcap
        h_fin = self._block_attn_res(block_states, h, self._get("model.llm.attn_res.output_query", torch.float32))[0][0]
        h_fin = rms_norm(h_fin, self._get("model.llm.norm.weight", self.dtype), self.rms_eps).to(self.dtype)
        last_h = h_fin[0, -1]
        unemb = self._st.get_slice("model.llm.unembed.weight")[:self.unpadded_vocab_size].to(self.device, self.dtype)
        logits_last = softcap(F.linear(last_h, unemb).float(), self.final_softcap)

        return StreamingForwardOutput(
            logits_last=logits_last.detach().cpu(),
            final_hidden_last=last_h.detach().float().cpu(),
            visits=traces,
        )
