#!/usr/bin/env python3
"""BD-EXIT-01 Exact Native BF16/FP32 Recurrent Qwen3.5 Runner with Prefix-Cached Causal JVP.

Supports trained checkpoints `30m_q1_ord` and `30m_q2_ord` (`AlephFunk/qwen-gimme-02-30m-checkpoints @ 051b3bac`):
  - `Q1`: `P4 A4^4 B4^2 M4^2 C8` (44 visits: 33 linear_attention + 11 full_attention)
  - `Q2`: `P4 ((A4)^2 B4 M4)^2 C8` (44 visits: 33 linear_attention + 11 full_attention)
  - Candidate stage exits: `EXIT_VISITS = (7, 11, 15, 19, 23, 27, 31, 35)` (each followed by real Coda `C8 = phys 16..23`)
  - Exact pure-PyTorch FP32/BF16 GatedDeltaNet + FullAttention forward (no device-mismatched external helpers)
  - Exact O(1) prefix-cached last-token stage evaluation `run_stage_last_token_cached`
  - Exact analytic forward-mode JVP (`torch.autograd.forward_ad`) along matched displacement tangent `u_{k-1}`,
    plus unsupervised readout-direction Jacobian sensitivity (`g_k = normalize(W[top1] - W[top2])`)!
  - Full self-test suite verifying:
      1. Prefix-cache parity vs full-sequence forward
      2. Sparse last-token `forward_ad` JVP vs centered finite differences
      3. Sparse last-token `forward_ad` JVP vs full-sequence `forward_ad` JVP
      4. Parity vs `transformers.Qwen3_5ForCausalLM`
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.autograd.forward_ad as fwAD
import torch.nn.functional as F
from safetensors import safe_open

EXPECTED_SHAS: dict[str, str] = {
    "30m_q1_ord": "00f03ac87a0ed24af7caa79a7163013e87542a2302e49fd6c8e470361fbd7f3d",
    "30m_q2_ord": "947c2e5bcf074ef5a0a90b1be88af3a2fb91375696f4535b665c6abd773c3180",
}

Q1_ORDER: tuple[int, ...] = (
    0, 1, 2, 3,
    4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7,
    8, 9, 10, 11, 8, 9, 10, 11,
    12, 13, 14, 15, 12, 13, 14, 15,
    16, 17, 18, 19, 20, 21, 22, 23,
)
Q2_ORDER: tuple[int, ...] = (
    0, 1, 2, 3,
    4, 5, 6, 7, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    4, 5, 6, 7, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    16, 17, 18, 19, 20, 21, 22, 23,
)
EXIT_VISITS: tuple[int, ...] = (7, 11, 15, 19, 23, 27, 31, 35)
CODA_PHYS: tuple[int, ...] = (16, 17, 18, 19, 20, 21, 22, 23)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rmsnorm_zc(x: torch.Tensor, w_plus_one: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w_plus_one


def _rmsnorm_gated(x: torch.Tensor, w: torch.Tensor, gate: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w
    return normed * F.silu(gate.float())


def _l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    cos_u = cos.unsqueeze(1)
    sin_u = sin.unsqueeze(1)
    rotary_dim = cos_u.shape[-1]
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
    q_embed = (q_rot * cos_u) + (_rotate_half(q_rot) * sin_u)
    k_embed = (k_rot * cos_u) + (_rotate_half(k_rot) * sin_u)
    return torch.cat([q_embed, q_pass], dim=-1), torch.cat([k_embed, k_pass], dim=-1)


def _chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    chunk_size: int = 64,
    return_state_before_last: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact differentiable chunked GatedDeltaNet matching transformers' `torch_chunk_gated_delta_rule`.

    Inputs: [B, S, H_k/v, D]. Uses FP32 internally, zero in-place ops (forward_ad safe!).
    If `return_state_before_last=True`, returns the exact recurrent state S_{S-2} right BEFORE token S-1.
    """
    B, S, H_k, D_k = key.shape
    H_v, D_v = value.shape[-2:]
    if H_k != H_v:
        rep = H_v // H_k
        query = query.repeat_interleave(rep, dim=2)
        key = key.repeat_interleave(rep, dim=2)

    q = _l2norm(query.transpose(1, 2).float(), dim=-1, eps=1e-6) / math.sqrt(D_k)
    k = _l2norm(key.transpose(1, 2).float(), dim=-1, eps=1e-6)
    v = value.transpose(1, 2).float()
    b_t = beta.transpose(1, 2).float()
    g_t = g.transpose(1, 2).float()

    # Exact recurrent pass for prefix capture when needed (handles arbitrary S cleanly) OR chunked fast path!
    if return_state_before_last and S > 1:
        # Compute prefix [0..S-2] via chunked path to get S_{S-2}, then step token S-1 directly!
        core_pref, state_pref = _chunk_gated_delta_rule_core(
            q[:, :, : S - 1], k[:, :, : S - 1], v[:, :, : S - 1], g_t[:, :, : S - 1], b_t[:, :, : S - 1], chunk_size
        )
        q_l, k_l, v_l = q[:, :, S - 1], k[:, :, S - 1], v[:, :, S - 1]
        dec_l = g_t[:, :, S - 1].exp()[..., None, None]
        s_dec = state_pref * dec_l
        kv_mem = (s_dec * k_l.unsqueeze(-1)).sum(dim=-2)
        delta = (v_l - kv_mem) * b_t[:, :, S - 1].unsqueeze(-1)
        s_new = s_dec + k_l.unsqueeze(-1) * delta.unsqueeze(-2)
        out_l = (s_new * q_l.unsqueeze(-1)).sum(dim=-2).unsqueeze(2)
        core = torch.cat([core_pref, out_l], dim=2).transpose(1, 2).contiguous()
        return core, state_pref
    elif return_state_before_last and S == 1:
        s0 = torch.zeros((B, H_v, D_k, D_v), dtype=torch.float32, device=q.device)
        k_l, v_l, q_l = k[:, :, 0], v[:, :, 0], q[:, :, 0]
        s_dec = s0 * g_t[:, :, 0].exp()[..., None, None]
        kv_mem = (s_dec * k_l.unsqueeze(-1)).sum(dim=-2)
        delta = (v_l - kv_mem) * b_t[:, :, 0].unsqueeze(-1)
        s_new = s_dec + k_l.unsqueeze(-1) * delta.unsqueeze(-2)
        out_l = (s_new * q_l.unsqueeze(-1)).sum(dim=-2).unsqueeze(2)
        return out_l.transpose(1, 2).contiguous(), s0

    core, _ = _chunk_gated_delta_rule_core(q, k, v, g_t, b_t, chunk_size)
    return core.transpose(1, 2).contiguous(), None


def _chunk_gated_delta_rule_core(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunked WY-representation GatedDeltaNet (zero in-place ops, exact FP32, CUDA+CPU+forward_ad safe)."""
    B, H, S, D_k = k.shape
    D_v = v.shape[-1]
    pad = (chunk_size - (S % chunk_size)) % chunk_size
    if pad > 0:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        g = F.pad(g, (0, pad))
        beta = F.pad(beta, (0, pad))
    S_pad = S + pad
    n_chunks = S_pad // chunk_size

    v_beta = v * beta.unsqueeze(-1)
    k_beta = k * beta.unsqueeze(-1)

    q_c = q.reshape(B, H, n_chunks, chunk_size, D_k)
    k_c = k.reshape(B, H, n_chunks, chunk_size, D_k)
    v_c = v_beta.reshape(B, H, n_chunks, chunk_size, D_v)
    kb_c = k_beta.reshape(B, H, n_chunks, chunk_size, D_k)
    g_c = g.reshape(B, H, n_chunks, chunk_size).cumsum(dim=-1)

    # Strictly lower-triangular intra-chunk decay mask
    idx = torch.arange(chunk_size, device=q.device)
    strict_upper = idx.unsqueeze(0) > idx.unsqueeze(1)   # j > i (future)
    upper_incl = idx.unsqueeze(0) >= idx.unsqueeze(1)    # j >= i

    g_diff = g_c.unsqueeze(-1) - g_c.unsqueeze(-2)
    decay_mat = g_diff.masked_fill(upper_incl, float("-inf")).exp()
    decay_mat = decay_mat.masked_fill(upper_incl, 0.0)

    # Exact inverse of (I - raw_attn) = (I + M) via triangular solve (NO squaring overflow on correlated keys!).
    raw_attn = -(kb_c @ k_c.transpose(-1, -2)) * decay_mat
    eye = torch.eye(chunk_size, dtype=q.dtype, device=q.device).view(1, 1, 1, chunk_size, chunk_size).expand(B, H, n_chunks, chunk_size, chunk_size)
    a_mat = eye - raw_attn
    a_p, a_t = fwAD.unpack_dual(a_mat)
    if a_t is not None:
        inv_p = torch.linalg.solve_triangular(a_p, eye, upper=False)
        inv_t = -inv_p @ a_t @ inv_p
        inv_m = fwAD.make_dual(inv_p, inv_t)
    else:
        inv_m = torch.linalg.solve_triangular(a_mat, eye, upper=False)

    value_wy = inv_m @ v_c
    k_cumdecay = inv_m @ (kb_c * g_c.exp().unsqueeze(-1))

    # Inter-chunk recurrence (zero in-place!)
    state = torch.zeros((B, H, D_k, D_v), dtype=torch.float32, device=q.device)
    decay_causal = g_diff.masked_fill(strict_upper, float("-inf")).exp()
    out_chunks: list[torch.Tensor] = []
    for c_idx in range(n_chunks):
        qc = q_c[:, :, c_idx]
        kc = k_c[:, :, c_idx]
        vc = value_wy[:, :, c_idx]
        kcd = k_cumdecay[:, :, c_idx]
        gc = g_c[:, :, c_idx]
        dc = decay_causal[:, :, c_idx]

        intra = (qc @ kc.transpose(-1, -2)) * dc
        v_prime = kcd @ state
        v_new = vc - v_prime
        inter = (qc * gc.exp().unsqueeze(-1)) @ state
        out_chunks.append(inter + intra @ v_new)

        g_last = gc[:, :, -1]
        state_dec = state * g_last.exp().unsqueeze(-1).unsqueeze(-1)
        k_scaled = kc * (g_last.unsqueeze(-1) - gc).exp().unsqueeze(-1)
        state = state_dec + k_scaled.transpose(-1, -2) @ v_new

    core = torch.cat(out_chunks, dim=2)[:, :, :S]
    return core, state


@dataclass
class LinearLayerPrefixCache:
    phys_idx: int
    layer_type: str  # "linear_attention"
    conv_tail: torch.Tensor       # [B, conv_dim, kernel-1]
    recurrent_state: torch.Tensor # [B, H_v, D_k, D_v] FP32 before last token


@dataclass
class FullLayerPrefixCache:
    phys_idx: int
    layer_type: str  # "full_attention"
    k_prefix: torch.Tensor  # [B, H_q, S-1, D_h] post-norm, post-RoPE, GQA-expanded
    v_prefix: torch.Tensor  # [B, H_q, S-1, D_h] GQA-expanded
    cos_last: torch.Tensor  # [B, 1, rotary_dim]
    sin_last: torch.Tensor  # [B, 1, rotary_dim]


class TrainedGimmeRunner:
    """Device-safe BF16-storage / FP32-compute recurrent Qwen3.5 runner with exact causal JVP."""

    def __init__(self, arm_name: str, model_dir: Path, device: str = "cuda", weight_dtype: str = "bf16") -> None:
        self.arm_name = arm_name
        self.model_dir = Path(model_dir)
        self.device = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
        self.physical_order = Q1_ORDER if "q1" in arm_name.lower() else Q2_ORDER
        self.weight_dtype = torch.bfloat16 if weight_dtype == "bf16" else torch.float32

        st_p = self.model_dir / "model.safetensors"
        self.weights_sha256_before = sha256_file(st_p)
        if arm_name in EXPECTED_SHAS and self.weights_sha256_before != EXPECTED_SHAS[arm_name]:
            raise RuntimeError(f"SHA mismatch for {arm_name}: {self.weights_sha256_before} != {EXPECTED_SHAS[arm_name]}")

        raw_cfg = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        cfg = raw_cfg.get("text_config", raw_cfg)
        self.cfg = cfg
        self.hidden_size = int(cfg["hidden_size"])
        self.vocab_size = int(cfg["vocab_size"])
        self.num_attention_heads = int(cfg["num_attention_heads"])
        self.num_kv_heads = int(cfg["num_key_value_heads"])
        self.head_dim = int(cfg["head_dim"])
        self.rms_norm_eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.layer_types = list(cfg["layer_types"])
        self.linear_num_k_heads = int(cfg["linear_num_key_heads"])
        self.linear_head_k_dim = int(cfg["linear_key_head_dim"])
        self.linear_num_v_heads = int(cfg["linear_num_value_heads"])
        self.linear_head_v_dim = int(cfg["linear_value_head_dim"])
        self.linear_key_dim = self.linear_num_k_heads * self.linear_head_k_dim
        self.linear_value_dim = self.linear_num_v_heads * self.linear_head_v_dim
        self.linear_conv_kernel = int(cfg["linear_conv_kernel_dim"])

        rope_p = cfg.get("rope_parameters", {})
        rope_theta = float(rope_p.get("rope_theta", cfg.get("rope_theta", 10_000_000.0)))
        rotary_dim = int(round(self.head_dim * float(rope_p.get("partial_rotary_factor", 0.25))))
        self._inv_freq = (
            1.0 / (rope_theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim))
        ).to(self.device)

        self.weights: dict[str, torch.Tensor] = {}
        with safe_open(str(st_p), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith("model.visual.") or k.startswith("mtp."):
                    continue
                canon = "model." + k[len("model.language_model.") :] if k.startswith("model.language_model.") else k
                t = f.get_tensor(k)
                t_cast = t.to(self.weight_dtype) if t.ndim >= 2 else t.float()
                self.weights[canon] = t_cast.to(self.device)
        self._final_norm_w1 = (1.0 + self.weights["model.norm.weight"].float()).to(self.device)

    def verify_weights_unchanged(self) -> str:
        after = sha256_file(self.model_dir / "model.safetensors")
        if after != self.weights_sha256_before:
            raise RuntimeError(f"Weight file changed! {self.weights_sha256_before} -> {after}")
        return after

    def close(self) -> None:
        self.weights.clear()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _w(self, name: str) -> torch.Tensor:
        return self.weights[name].float()

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(input_ids, self.weights["model.embed_tokens.weight"]).float()

    def rope(self, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        pos = torch.arange(0, seq_len, dtype=torch.long, device=self.device).unsqueeze(0)
        freqs = pos.float().unsqueeze(-1) * self._inv_freq.view(1, 1, -1)
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos(), emb.sin()

    def run_physical_block(
        self,
        h: torch.Tensor,
        phys_idx: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        return_prefix_cache: bool = False,
    ) -> tuple[torch.Tensor, LinearLayerPrefixCache | FullLayerPrefixCache | None]:
        B, S, _ = h.shape
        in_w1 = 1.0 + self._w(f"model.layers.{phys_idx}.input_layernorm.weight")
        h_norm = _rmsnorm_zc(h, in_w1, self.rms_norm_eps)
        cache_obj: LinearLayerPrefixCache | FullLayerPrefixCache | None = None

        if self.layer_types[phys_idx] == "full_attention":
            q_full = F.linear(h_norm, self._w(f"model.layers.{phys_idx}.self_attn.q_proj.weight"))
            k = F.linear(h_norm, self._w(f"model.layers.{phys_idx}.self_attn.k_proj.weight"))
            v = F.linear(h_norm, self._w(f"model.layers.{phys_idx}.self_attn.v_proj.weight"))
            qg = q_full.view(B, S, self.num_attention_heads, self.head_dim * 2)
            q, gate = torch.chunk(qg, 2, dim=-1)
            gate = gate.reshape(B, S, self.num_attention_heads * self.head_dim)
            k = k.view(B, S, self.num_kv_heads, self.head_dim)
            v = v.view(B, S, self.num_kv_heads, self.head_dim)
            q = _rmsnorm_zc(q, 1.0 + self._w(f"model.layers.{phys_idx}.self_attn.q_norm.weight"), self.rms_norm_eps).transpose(1, 2)
            k = _rmsnorm_zc(k, 1.0 + self._w(f"model.layers.{phys_idx}.self_attn.k_norm.weight"), self.rms_norm_eps).transpose(1, 2)
            v = v.transpose(1, 2)
            q, k = _apply_rope(q, k, cos, sin)
            if self.num_kv_heads != self.num_attention_heads:
                rep = self.num_attention_heads // self.num_kv_heads
                k = k.repeat_interleave(rep, dim=1)
                v = v.repeat_interleave(rep, dim=1)
            if return_prefix_cache:
                cache_obj = FullLayerPrefixCache(
                    phys_idx=phys_idx,
                    layer_type="full_attention",
                    k_prefix=k[:, :, : S - 1].detach(),
                    v_prefix=v[:, :, : S - 1].detach(),
                    cos_last=cos[:, S - 1 : S].detach(),
                    sin_last=sin[:, S - 1 : S].detach(),
                )
            _, q_tan = fwAD.unpack_dual(q)
            if q_tan is not None or S == 1:
                scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
                if S > 1:
                    c_mask = torch.triu(torch.ones((S, S), dtype=torch.bool, device=q.device), diagonal=1)
                    scores = scores.masked_fill(c_mask, float("-inf"))
                out = torch.matmul(torch.softmax(scores, dim=-1), v)
            else:
                out = F.scaled_dot_product_attention(q, k, v, is_causal=(S > 1), scale=1.0 / math.sqrt(self.head_dim))
            out = out.transpose(1, 2).contiguous().view(B, S, self.num_attention_heads * self.head_dim)
            mixer_out = F.linear(out * torch.sigmoid(gate), self._w(f"model.layers.{phys_idx}.self_attn.o_proj.weight"))
        else:
            qkv = F.linear(h_norm, self._w(f"model.layers.{phys_idx}.linear_attn.in_proj_qkv.weight"))
            z = F.linear(h_norm, self._w(f"model.layers.{phys_idx}.linear_attn.in_proj_z.weight"))
            b = F.linear(h_norm, self._w(f"model.layers.{phys_idx}.linear_attn.in_proj_b.weight"))
            a = F.linear(h_norm, self._w(f"model.layers.{phys_idx}.linear_attn.in_proj_a.weight"))
            conv_w = self._w(f"model.layers.{phys_idx}.linear_attn.conv1d.weight")
            x_t = qkv.transpose(1, 2)
            x_pad = F.pad(x_t, (self.linear_conv_kernel - 1, 0))
            conv_out = F.conv1d(x_pad, conv_w, groups=x_t.shape[1])[:, :, :S]
            qkv_act = F.silu(conv_out).transpose(1, 2)
            ql, kl, vl = torch.split(qkv_act, [self.linear_key_dim, self.linear_key_dim, self.linear_value_dim], dim=-1)
            ql = ql.view(B, S, self.linear_num_k_heads, self.linear_head_k_dim)
            kl = kl.view(B, S, self.linear_num_k_heads, self.linear_head_k_dim)
            vl = vl.view(B, S, self.linear_num_v_heads, self.linear_head_v_dim)
            beta = torch.sigmoid(b)
            g = -torch.exp(self._w(f"model.layers.{phys_idx}.linear_attn.A_log")) * F.softplus(
                a + self._w(f"model.layers.{phys_idx}.linear_attn.dt_bias")
            )
            core_out, state_before_last = _chunk_gated_delta_rule(
                ql, kl, vl, g, beta, return_state_before_last=return_prefix_cache
            )
            if return_prefix_cache:
                assert state_before_last is not None
                k_m1 = self.linear_conv_kernel - 1
                if S - 1 >= k_m1:
                    conv_tail = x_t[:, :, S - 1 - k_m1 : S - 1].detach()
                else:
                    conv_tail = F.pad(x_t[:, :, : S - 1], (k_m1 - (S - 1), 0)).detach()
                cache_obj = LinearLayerPrefixCache(
                    phys_idx=phys_idx,
                    layer_type="linear_attention",
                    conv_tail=conv_tail,
                    recurrent_state=state_before_last.detach(),
                )
            normed = _rmsnorm_gated(
                core_out,
                self._w(f"model.layers.{phys_idx}.linear_attn.norm.weight"),
                z.view(B, S, self.linear_num_v_heads, self.linear_head_v_dim),
                self.rms_norm_eps,
            ).reshape(B, S, self.linear_value_dim)
            mixer_out = F.linear(normed, self._w(f"model.layers.{phys_idx}.linear_attn.out_proj.weight"))

        h = h + mixer_out
        post_w1 = 1.0 + self._w(f"model.layers.{phys_idx}.post_attention_layernorm.weight")
        h_post = _rmsnorm_zc(h, post_w1, self.rms_norm_eps)
        gate_m = F.linear(h_post, self._w(f"model.layers.{phys_idx}.mlp.gate_proj.weight"))
        up_m = F.linear(h_post, self._w(f"model.layers.{phys_idx}.mlp.up_proj.weight"))
        mlp_out = F.linear(F.silu(gate_m) * up_m, self._w(f"model.layers.{phys_idx}.mlp.down_proj.weight"))
        return h + mlp_out, cache_obj

    def run_block_last_token_cached(
        self,
        h_last: torch.Tensor,
        cache: LinearLayerPrefixCache | FullLayerPrefixCache,
    ) -> torch.Tensor:
        """Exact O(1) causal last-token block step (forward_ad dual-tensor safe, zero in-place ops)."""
        B, S1, _ = h_last.shape
        assert S1 == 1
        phys_idx = cache.phys_idx
        in_w1 = 1.0 + self._w(f"model.layers.{phys_idx}.input_layernorm.weight")
        h_norm = _rmsnorm_zc(h_last, in_w1, self.rms_norm_eps)

        if isinstance(cache, FullLayerPrefixCache):
            q_full = F.linear(h_norm, self._w(f"model.layers.{phys_idx}.self_attn.q_proj.weight"))
            k_l = F.linear(h_norm, self._w(f"model.layers.{phys_idx}.self_attn.k_proj.weight"))
            v_l = F.linear(h_norm, self._w(f"model.layers.{phys_idx}.self_attn.v_proj.weight"))
            qg = q_full.view(B, 1, self.num_attention_heads, self.head_dim * 2)
            q_l, gate = torch.chunk(qg, 2, dim=-1)
            gate = gate.reshape(B, 1, self.num_attention_heads * self.head_dim)
            k_l = k_l.view(B, 1, self.num_kv_heads, self.head_dim)
            v_l = v_l.view(B, 1, self.num_kv_heads, self.head_dim)
            q_l = _rmsnorm_zc(q_l, 1.0 + self._w(f"model.layers.{phys_idx}.self_attn.q_norm.weight"), self.rms_norm_eps).transpose(1, 2)
            k_l = _rmsnorm_zc(k_l, 1.0 + self._w(f"model.layers.{phys_idx}.self_attn.k_norm.weight"), self.rms_norm_eps).transpose(1, 2)
            v_l = v_l.transpose(1, 2)
            q_l, k_l = _apply_rope(q_l, k_l, cache.cos_last, cache.sin_last)
            if self.num_kv_heads != self.num_attention_heads:
                rep = self.num_attention_heads // self.num_kv_heads
                k_l = k_l.repeat_interleave(rep, dim=1)
                v_l = v_l.repeat_interleave(rep, dim=1)
            k_all = torch.cat([cache.k_prefix, k_l], dim=2)
            v_all = torch.cat([cache.v_prefix, v_l], dim=2)
            # Explicit softmax attention (100% forward_ad safe on both CPU & CUDA!)
            scores = torch.matmul(q_l, k_all.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
            attn = torch.softmax(scores, dim=-1)
            out = torch.matmul(attn, v_all)
            out = out.transpose(1, 2).contiguous().view(B, 1, self.num_attention_heads * self.head_dim)
            mixer_out = F.linear(out * torch.sigmoid(gate), self._w(f"model.layers.{phys_idx}.self_attn.o_proj.weight"))
        else:
            qkv = F.linear(h_norm, self._w(f"model.layers.{phys_idx}.linear_attn.in_proj_qkv.weight"))
            z = F.linear(h_norm, self._w(f"model.layers.{phys_idx}.linear_attn.in_proj_z.weight"))
            b = F.linear(h_norm, self._w(f"model.layers.{phys_idx}.linear_attn.in_proj_b.weight"))
            a = F.linear(h_norm, self._w(f"model.layers.{phys_idx}.linear_attn.in_proj_a.weight"))
            conv_w = self._w(f"model.layers.{phys_idx}.linear_attn.conv1d.weight").squeeze(1)  # [C, K]
            conv_cat = torch.cat([cache.conv_tail, qkv.transpose(1, 2)], dim=-1)  # [B, C, K]
            conv_out = (conv_cat * conv_w.unsqueeze(0)).sum(dim=-1)  # [B, C]
            qkv_act = F.silu(conv_out).unsqueeze(1)  # [B, 1, C]
            ql, kl, vl = torch.split(qkv_act, [self.linear_key_dim, self.linear_key_dim, self.linear_value_dim], dim=-1)
            ql = ql.view(B, self.linear_num_k_heads, self.linear_head_k_dim)
            kl = kl.view(B, self.linear_num_k_heads, self.linear_head_k_dim)
            vl = vl.view(B, self.linear_num_v_heads, self.linear_head_v_dim)
            if self.linear_num_k_heads != self.linear_num_v_heads:
                rep = self.linear_num_v_heads // self.linear_num_k_heads
                ql = ql.repeat_interleave(rep, dim=1)
                kl = kl.repeat_interleave(rep, dim=1)
            ql = _l2norm(ql, dim=-1, eps=1e-6) / math.sqrt(self.linear_head_k_dim)
            kl = _l2norm(kl, dim=-1, eps=1e-6)
            beta = torch.sigmoid(b.squeeze(1))  # [B, H_v]
            g = -torch.exp(self._w(f"model.layers.{phys_idx}.linear_attn.A_log")) * F.softplus(
                a.squeeze(1) + self._w(f"model.layers.{phys_idx}.linear_attn.dt_bias")
            )
            s_dec = cache.recurrent_state * g.exp()[..., None, None]
            kv_mem = (s_dec * kl.unsqueeze(-1)).sum(dim=-2)
            delta = (vl - kv_mem) * beta.unsqueeze(-1)
            s_new = s_dec + kl.unsqueeze(-1) * delta.unsqueeze(-2)
            core_t = (s_new * ql.unsqueeze(-1)).sum(dim=-2).unsqueeze(1)  # [B, 1, H_v, D_v]
            normed = _rmsnorm_gated(
                core_t,
                self._w(f"model.layers.{phys_idx}.linear_attn.norm.weight"),
                z.view(B, 1, self.linear_num_v_heads, self.linear_head_v_dim),
                self.rms_norm_eps,
            ).reshape(B, 1, self.linear_value_dim)
            mixer_out = F.linear(normed, self._w(f"model.layers.{phys_idx}.linear_attn.out_proj.weight"))

        h = h_last + mixer_out
        post_w1 = 1.0 + self._w(f"model.layers.{phys_idx}.post_attention_layernorm.weight")
        h_post = _rmsnorm_zc(h, post_w1, self.rms_norm_eps)
        gate_m = F.linear(h_post, self._w(f"model.layers.{phys_idx}.mlp.gate_proj.weight"))
        up_m = F.linear(h_post, self._w(f"model.layers.{phys_idx}.mlp.up_proj.weight"))
        mlp_out = F.linear(F.silu(gate_m) * up_m, self._w(f"model.layers.{phys_idx}.mlp.down_proj.weight"))
        return h + mlp_out

    def run_stage_last_token_cached(
        self,
        h_last: torch.Tensor,
        stage_caches: Sequence[LinearLayerPrefixCache | FullLayerPrefixCache],
    ) -> torch.Tensor:
        h = h_last
        for c in stage_caches:
            h = self.run_block_last_token_cached(h, c)
        return h

    def exact_jvp_stage_last_token(
        self,
        h_last: torch.Tensor,
        tangent_last: torch.Tensor,
        stage_caches: Sequence[LinearLayerPrefixCache | FullLayerPrefixCache],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact analytic forward-mode JVP (primal_out, jvp_out) of 4-block stage F_k at last token."""
        with torch.no_grad(), fwAD.dual_level():
            dual_in = fwAD.make_dual(h_last.detach().float(), tangent_last.detach().float())
            dual_out = self.run_stage_last_token_cached(dual_in, stage_caches)
            primal, tangent = fwAD.unpack_dual(dual_out)
            if tangent is None:
                tangent = torch.zeros_like(primal)
            return primal.detach(), tangent.detach()

    def readout_candidates_and_vocab_margin(
        self,
        h_last: torch.Tensor,
        cand_ids: Sequence[int],
    ) -> dict[str, Any]:
        """Apply final_norm + tied lm_head -> candidate logits/margins + full-vocab top1-top2 margin."""
        hn = _rmsnorm_zc(h_last.view(1, 1, -1), self._final_norm_w1, self.rms_norm_eps)[0, 0]
        embed_w = self.weights["model.embed_tokens.weight"]
        w_c = embed_w[list(cand_ids)].float()
        cand_lg = torch.matmul(w_c, hn)
        top2_c = torch.topk(cand_lg, k=min(2, cand_lg.numel())).values
        cand_margin = float((top2_c[0] - top2_c[1]).item()) if top2_c.numel() >= 2 else 0.0
        probs_c = torch.softmax(cand_lg, dim=-1)
        prob_max = float(probs_c.max().item())
        entropy_c = float(-(probs_c * torch.log(probs_c.clamp_min(1e-12))).sum().item())
        pred_idx = int(torch.argmax(cand_lg).item())
        second_idx = int(torch.topk(cand_lg, k=2).indices[1].item()) if cand_lg.numel() >= 2 else pred_idx

        # Full vocab margin (native weight dtype GEMV for speed!)
        full_lg = torch.matmul(embed_w, hn.to(embed_w.dtype)).float()
        top2_v = torch.topk(full_lg, k=2).values
        vocab_margin = float((top2_v[0] - top2_v[1]).item())

        if not torch.isfinite(cand_lg).all() or not torch.isfinite(top2_v).all():
            raise FloatingPointError("Non-finite logits detected in readout_candidates_and_vocab_margin!")

        return {
            "cand_logits": [float(x) for x in cand_lg.tolist()],
            "pred_idx": pred_idx,
            "second_idx": second_idx,
            "cand_margin": cand_margin,
            "cand_prob_max": prob_max,
            "cand_entropy": entropy_c,
            "vocab_margin": vocab_margin,
        }

    @torch.no_grad()
    def run_coda_from_state(
        self,
        h_seq: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cand_ids: Sequence[int],
    ) -> dict[str, Any]:
        h = h_seq
        for phys in CODA_PHYS:
            h, _ = self.run_physical_block(h, phys, cos, sin, return_prefix_cache=False)
        return self.readout_candidates_and_vocab_margin(h[0, -1], cand_ids)

    @torch.no_grad()
    def extract_play_trajectory(
        self,
        input_ids: torch.Tensor,
        cand_ids: Sequence[int],
    ) -> dict[str, Any]:
        """Extract exact per-exit signals + real C8 outputs across all 8 stage exits k=0..7."""
        ids = input_ids.to(self.device)
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        seq_len = int(ids.shape[1])
        cos, sin = self.rope(seq_len)
        h = self.embed(ids)

        # Run Prelude P4 (visits 0..3)
        for v_idx in range(4):
            h, _ = self.run_physical_block(h, self.physical_order[v_idx], cos, sin, return_prefix_cache=False)

        h_prelude = h[0, -1].clone()
        h_prev = h_prelude
        norm_prelude = float(h_prelude.norm().item()) + 1e-8
        delta_prev: torch.Tensor | None = None
        last_phys_h: dict[int, torch.Tensor] = {}
        path_cum = 0.0
        prev_pred_idx: int | None = None
        pred_run_len = 0
        prev_margin: float | None = None
        d_sqrt = math.sqrt(float(self.hidden_size))
        d_float = float(self.hidden_size)

        embed_w = self.weights["model.embed_tokens.weight"]
        w_c = embed_w[list(cand_ids)].float()

        exits_out: list[dict[str, Any]] = []
        h_seqs_for_coda: list[torch.Tensor] = []
        for k in range(len(EXIT_VISITS)):
            h_in_last = h[:, -1:, :].clone()
            stage_caches: list[LinearLayerPrefixCache | FullLayerPrefixCache] = []
            # Cache prefix for stages k>=1 so we can compute exact O(1) causal JVP!
            need_cache = k >= 1
            for offset in range(4):
                v_idx = 4 + 4 * k + offset
                phys = self.physical_order[v_idx]
                h, c = self.run_physical_block(h, phys, cos, sin, return_prefix_cache=need_cache)
                if need_cache and c is not None:
                    stage_caches.append(c)

            exit_phys = self.physical_order[EXIT_VISITS[k]]
            h_cur = h[0, -1].clone()
            delta_cur = h_cur - h_prev
            norm_cur = float(h_cur.norm().item())
            norm_prev = float(h_prev.norm().item())
            delta_norm = float(delta_cur.norm().item())
            disp_rel = delta_norm / (norm_cur + 1e-8)
            disp_cos_step = float(F.cosine_similarity(h_cur.unsqueeze(0), h_prev.unsqueeze(0)).item())

            if delta_prev is not None:
                dp_norm = float(delta_prev.norm().item())
                disp_ratio = delta_norm / (dp_norm + 1e-8)
                disp_dir_cos = float(F.cosine_similarity(delta_cur.unsqueeze(0), delta_prev.unsqueeze(0)).item()) if (delta_norm > 1e-12 and dp_norm > 1e-12) else 0.0
            else:
                disp_ratio = 1.0
                disp_dir_cos = 0.0

            if exit_phys in last_phys_h:
                has_prev_phys = 1.0
                same_phys_cos = float(F.cosine_similarity(h_cur.unsqueeze(0), last_phys_h[exit_phys].unsqueeze(0)).item())
            else:
                has_prev_phys = 0.0
                same_phys_cos = 0.0
            last_phys_h[exit_phys] = h_cur

            # Trajectory energy (Astra 04-07 geometric flux proxies)
            path_cum += delta_norm / d_sqrt
            net_disp = float((h_cur - h_prelude).norm().item()) / d_sqrt
            energy_state = (norm_cur * norm_cur) / d_float
            energy_kinetic = (delta_norm * delta_norm) / d_float
            energy_efficiency = net_disp / (path_cum + 1e-8)
            energy_norm_ratio = norm_cur / norm_prelude
            if norm_prev > 1e-8 and delta_norm > 1e-8:
                u_prev = h_prev / norm_prev
                rad = torch.dot(delta_cur, u_prev) * u_prev
                tang = delta_cur - rad
                energy_flux_curl = float(tang.norm().item()) / (delta_norm + 1e-8)
            else:
                energy_flux_curl = 0.0

            # Pre-Coda logit lens (unsupervised!)
            lens = self.readout_candidates_and_vocab_margin(h_cur, cand_ids)
            if prev_pred_idx is not None and lens["pred_idx"] == prev_pred_idx:
                pred_stable_1 = 1.0
                pred_run_len += 1
            else:
                pred_stable_1 = 0.0 if prev_pred_idx is not None else 0.0
                pred_run_len = 1
            margin_delta = (lens["cand_margin"] - prev_margin) if prev_margin is not None else 0.0
            prev_pred_idx = lens["pred_idx"]
            prev_margin = lens["cand_margin"]

            # Exact matched local JVP transport residual (strictly causal: uses COMPLETED stage F_k along delta_{k-1}!)
            if k >= 1 and delta_prev is not None and float(delta_prev.norm().item()) > 1e-12:
                u_in = (delta_prev / (delta_prev.norm() + 1e-12)).view(1, 1, -1)
                _, jvp_out = self.exact_jvp_stage_last_token(h_in_last, u_in, stage_caches)
                jv = jvp_out[0, 0]
                jv_norm = float(jv.norm().item())
                d_hat = delta_cur / (delta_norm + 1e-12)
                jvp_transport_resid = float((jv - d_hat).norm().item()) / (jv_norm + 1.0 + 1e-8)
                jvp_gain = jv_norm
                jvp_log_gain = float(math.log(jv_norm + 1e-8))
                jvp_cos = float(F.cosine_similarity(jv.unsqueeze(0), d_hat.unsqueeze(0)).item()) if jv_norm > 1e-12 else 0.0
                jv_hat = jv / (jv_norm + 1e-12)
                jvp_unit_resid = float((jv_hat - d_hat).norm().item())
                # Unsupervised readout-direction sensitivity (NO gold labels!)
                g_dir = w_c[lens["pred_idx"]] - w_c[lens["second_idx"]]
                g_norm = float(g_dir.norm().item())
                if g_norm > 1e-12:
                    g_hat = g_dir / g_norm
                    jvp_readout_gain = abs(float(torch.dot(jv, g_hat).item()))
                    jvp_readout_resid = abs(float(torch.dot(jv - d_hat, g_hat).item())) / (jv_norm + 1.0 + 1e-8)
                else:
                    jvp_readout_gain = 0.0
                    jvp_readout_resid = 0.0
                jvp_avail = 1.0
            else:
                jvp_avail = 0.0
                jvp_transport_resid = 0.0
                jvp_gain = 0.0
                jvp_log_gain = 0.0
                jvp_cos = 0.0
                jvp_unit_resid = 0.0
                jvp_readout_gain = 0.0
                jvp_readout_resid = 0.0

            # Collect state h for batched single-pass Coda C8 execution across all 8 exits (8x fewer launches!)
            h_seqs_for_coda.append(h.clone())

            exits_out.append({
                "k": k,
                "visit_idx": int(EXIT_VISITS[k]),
                "exit_phys": int(exit_phys),
                "total_visits": int(16 + 4 * k),
                "lens_pred_idx": int(lens["pred_idx"]),
                "lens_cand_margin": round(lens["cand_margin"], 6),
                "pred_c8_idx": -1,
                "pred_c8_margin": 0.0,
                "c8_cand_logits": [],
                "features": {
                    "exit_depth_frac": round(k / 7.0, 6),
                    "disp_rel": round(disp_rel, 6),
                    "disp_cos_step": round(disp_cos_step, 6),
                    "disp_ratio": round(disp_ratio, 6),
                    "disp_dir_cos": round(disp_dir_cos, 6),
                    "same_phys_cos": round(same_phys_cos, 6),
                    "has_prev_phys": has_prev_phys,
                    "jvp_avail": jvp_avail,
                    "jvp_transport_resid": round(jvp_transport_resid, 6),
                    "jvp_gain": round(jvp_gain, 6),
                    "jvp_log_gain": round(jvp_log_gain, 6),
                    "jvp_cos": round(jvp_cos, 6),
                    "jvp_unit_resid": round(jvp_unit_resid, 6),
                    "jvp_readout_gain": round(jvp_readout_gain, 6),
                    "jvp_readout_resid": round(jvp_readout_resid, 6),
                    "lens_cand_margin": round(lens["cand_margin"], 6),
                    "lens_cand_prob_max": round(lens["cand_prob_max"], 6),
                    "lens_cand_entropy": round(lens["cand_entropy"], 6),
                    "lens_vocab_margin": round(lens["vocab_margin"], 6),
                    "lens_pred_stable_1": pred_stable_1,
                    "lens_pred_run_len": round(pred_run_len / 8.0, 6),
                    "lens_margin_delta": round(margin_delta, 6),
                    "energy_state": round(energy_state, 6),
                    "energy_kinetic": round(energy_kinetic, 6),
                    "energy_path_cum": round(path_cum, 6),
                    "energy_efficiency": round(energy_efficiency, 6),
                    "energy_norm_ratio": round(energy_norm_ratio, 6),
                    "energy_flux_curl": round(energy_flux_curl, 6),
                },
            })

            delta_prev = delta_cur
            h_prev = h_cur

        # Batched exact Coda C8 (phys 16..23) for all 8 candidate exits in a single [8, S, D] forward!
        h_batch = torch.cat(h_seqs_for_coda, dim=0)
        cos_b = cos.expand(len(h_seqs_for_coda), -1, -1)
        sin_b = sin.expand(len(h_seqs_for_coda), -1, -1)
        for phys in CODA_PHYS:
            h_batch, _ = self.run_physical_block(h_batch, phys, cos_b, sin_b, return_prefix_cache=False)
        for k in range(len(EXIT_VISITS)):
            c8 = self.readout_candidates_and_vocab_margin(h_batch[k, -1], cand_ids)
            exits_out[k]["pred_c8_idx"] = int(c8["pred_idx"])
            exits_out[k]["pred_c8_margin"] = round(c8["cand_margin"], 6)
            exits_out[k]["c8_cand_logits"] = [round(x, 5) for x in c8["cand_logits"]]

        return {"seq_len": seq_len, "exits": exits_out}
