#!/usr/bin/env python3
"""BD-EXIT-01 Exact CUDA/CPU BF16/FP32 Runner for Trained 30m_q1_ord & 30m_q2_ord.

Supports:
  1. Bit-exact SHA-256 verification of `30m_q1_ord` (`00f03ac8...`) and `30m_q2_ord` (`947c2e5b...`)
     from `AlephFunk/qwen-gimme-02-30m-checkpoints @ 051b3bac`.
  2. Device-safe (`cuda` or `cpu`) exact Qwen3.5 hybrid GatedDeltaNet + FullAttention forward math,
     matching `deli_overlay/instrumented_runner.py` (`BF16Qwen35GimmeRefRunner`) to < 1e-4.
  3. Prefix-cached single-token stage evaluation `run_stage_last_token_from_cache(h_last, cache)`
     so local JVP probes on the final token `S-1` through any 4-layer core stage `F_k` run in
     exact O(1) causal time (`4 / S` sequence-equivalent visits per single-sided probe).
  4. Real live truncated-loop + Coda `C8` execution at every candidate exit `v_k in (7,11,15,19,23,27,31,35)`.
  5. Zero base-weight modification (`weights_sha256_before == weights_sha256_after`).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open

import sys

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
DELI_DIR = REPO_ROOT / "research" / "deli-overlay-01"
if str(DELI_DIR) not in sys.path:
    sys.path.insert(0, str(DELI_DIR))

from deli_overlay.resources import sha256_file  # noqa: E402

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
TOTAL_VISITS: int = 44

STAGE_LABEL_BY_PHYS: dict[int, str] = {
    **{i: "P4" for i in range(0, 4)},
    **{i: "A4" for i in range(4, 8)},
    **{i: "B4" for i in range(8, 12)},
    **{i: "M4" for i in range(12, 16)},
    **{i: "C8" for i in range(16, 24)},
}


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


def chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    chunk_size: int = 64,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Device-safe exact FP32 chunked GatedDeltaNet rule (works identically on CUDA and CPU)."""
    batch_size, seq_len, num_k_heads, head_k_dim = key.shape
    num_v_heads, head_v_dim = value.shape[-2:]
    dev = key.device
    if num_k_heads != num_v_heads:
        rep = num_v_heads // num_k_heads
        query = query.repeat_interleave(rep, dim=2)
        key = key.repeat_interleave(rep, dim=2)

    q = query.transpose(1, 2).float().contiguous()
    k = key.transpose(1, 2).float().contiguous()
    v = value.transpose(1, 2).float().contiguous()
    b = beta.transpose(1, 2).float().contiguous()
    decay = g.transpose(1, 2).float().contiguous()

    q = _l2norm(q, dim=-1, eps=1e-6) * (head_k_dim ** -0.5)
    k = _l2norm(k, dim=-1, eps=1e-6)

    pad_size = (chunk_size - seq_len % chunk_size) % chunk_size
    if pad_size > 0:
        q = F.pad(q, (0, 0, 0, pad_size))
        k = F.pad(k, (0, 0, 0, pad_size))
        v = F.pad(v, (0, 0, 0, pad_size))
        b = F.pad(b, (0, pad_size))
        decay = F.pad(decay, (0, pad_size))

    total_len = seq_len + pad_size
    num_chunks = total_len // chunk_size

    v_beta = v * b.unsqueeze(-1)
    k_beta = k * b.unsqueeze(-1)

    q = q.reshape(batch_size, num_v_heads, num_chunks, chunk_size, head_k_dim)
    k = k.reshape(batch_size, num_v_heads, num_chunks, chunk_size, head_k_dim)
    k_beta = k_beta.reshape(batch_size, num_v_heads, num_chunks, chunk_size, head_k_dim)
    v_beta = v_beta.reshape(batch_size, num_v_heads, num_chunks, chunk_size, head_v_dim)
    decay = decay.reshape(batch_size, num_v_heads, num_chunks, chunk_size)

    strictly_upper = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=dev).triu(1)
    cum_decay = decay.cumsum(dim=3)
    pairwise_decay = cum_decay.unsqueeze(4) - cum_decay.unsqueeze(3)
    pairwise_decay = pairwise_decay.masked_fill(strictly_upper, float("-inf")).exp()

    ut_system = (k_beta @ k.transpose(-1, -2)) * pairwise_decay
    intra_chunk_attn = (q @ k.transpose(-1, -2)) * pairwise_decay
    decayed_k_beta = k_beta * cum_decay.exp().unsqueeze(-1)

    new_values = torch.linalg.solve_triangular(ut_system, v_beta, upper=False, unitriangular=True)
    k_cumdecay = torch.linalg.solve_triangular(ut_system, decayed_k_beta, upper=False, unitriangular=True)

    if initial_state is None:
        state = torch.zeros((batch_size, num_v_heads, head_k_dim, head_v_dim), dtype=torch.float32, device=dev)
    else:
        state = initial_state.float().to(dev).clone()
    out = torch.empty_like(new_values)

    q = q * cum_decay.exp().unsqueeze(-1)
    k = k * (cum_decay[..., -1:] - cum_decay).exp().unsqueeze(-1)
    chunk_decay = cum_decay[..., -1].exp()[..., None, None]

    for i in range(num_chunks):
        v_new = new_values[:, :, i] - k_cumdecay[:, :, i] @ state
        inter_chunk = q[:, :, i] @ state
        out[:, :, i] = inter_chunk + intra_chunk_attn[:, :, i] @ v_new
        state = state * chunk_decay[:, :, i] + k[:, :, i].transpose(-1, -2) @ v_new

    out = out.reshape(batch_size, num_v_heads, total_len, head_v_dim)[:, :, :seq_len]
    out = out.transpose(1, 2).contiguous()
    if output_final_state and pad_size > 0:
        # Note: if padded, state after chunk loop already included zero-padded positions with decay=0 (exp(0)=1)
        # and k=0, v=0, so state is STILL exact! Let's verify: pad has g=0, beta=0, k=0, v=0 -> no state update.
        pass
    return out, (state if output_final_state else None)


def step_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Device-safe exact single-token (`S == 1`) GatedDeltaNet step (non-mutating on input state)."""
    batch_size, _, num_k_heads, head_k_dim = key.shape
    num_v_heads, head_v_dim = value.shape[-2:]
    dev = key.device
    q_t = query[:, 0].float()
    k_t = key[:, 0].float()
    v_t = value[:, 0].float()
    if num_k_heads != num_v_heads:
        rep = num_v_heads // num_k_heads
        q_t = q_t.repeat_interleave(rep, dim=1)
        k_t = k_t.repeat_interleave(rep, dim=1)

    q_t = _l2norm(q_t, dim=-1, eps=1e-6) * (head_k_dim ** -0.5)
    k_t = _l2norm(k_t, dim=-1, eps=1e-6)
    decay_t = g[:, 0].float().exp()[..., None, None]
    beta_t = beta[:, 0].float().unsqueeze(-1)

    if state is None:
        st = torch.zeros((batch_size, num_v_heads, head_k_dim, head_v_dim), dtype=torch.float32, device=dev)
    else:
        st = state.float().to(dev).clone()

    st = st * decay_t
    kv_mem = torch.matmul(k_t.unsqueeze(-2), st).squeeze(-2)
    delta = (v_t - kv_mem) * beta_t
    st = st + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
    out_t = torch.matmul(q_t.unsqueeze(-2), st).squeeze(-2)
    return out_t.unsqueeze(1), st


@dataclass
class LayerPrefixCache:
    """Prefix state at tokens `0 .. S-2` for exact single-token causal evaluation at token `S-1`."""
    phys_idx: int
    layer_type: str
    # For linear_attention:
    conv_prefix: torch.Tensor | None = None    # [1, D_qkv, K-1]
    gdr_state_prefix: torch.Tensor | None = None  # [1, Hv, K_head, V_head]
    # For full_attention:
    k_prefix: torch.Tensor | None = None       # [1, H_attn, S-1, D]
    v_prefix: torch.Tensor | None = None       # [1, H_attn, S-1, D]
    cos_last: torch.Tensor | None = None       # [1, 1, rotary_dim]
    sin_last: torch.Tensor | None = None       # [1, 1, rotary_dim]


class TrainedGimmeBF16Runner:
    """Exact BF16-stored / FP32-compute runner for trained 30m_q1_ord & 30m_q2_ord (~1.6 GB VRAM)."""

    def __init__(self, arm_name: str, model_dir: Path, device: str = "cuda") -> None:
        self.arm_name = arm_name
        self.model_dir = Path(model_dir)
        self.device = torch.device(device)
        self.physical_order = Q1_ORDER if "q1" in arm_name.lower() else Q2_ORDER

        st_p = self.model_dir / "model.safetensors"
        self.weights_sha256 = sha256_file(st_p)
        if arm_name in EXPECTED_SHAS and self.weights_sha256 != EXPECTED_SHAS[arm_name]:
            raise RuntimeError(f"SHA mismatch for {arm_name}: {self.weights_sha256} != {EXPECTED_SHAS[arm_name]}")

        raw_cfg = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        cfg = raw_cfg.get("text_config", raw_cfg)
        self.hidden_size = int(cfg["hidden_size"])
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
        self._inv_freq = (1.0 / (rope_theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim))).to(self.device)

        # Keep 2D weights BF16 (~1.5 GB total VRAM!) and 1D norms/A_log/dt_bias FP32
        self.weights: dict[str, torch.Tensor] = {}
        with safe_open(str(st_p), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith("model.visual.") or k.startswith("mtp."):
                    continue
                canon = "model." + k[len("model.language_model."):] if k.startswith("model.language_model.") else k
                t = f.get_tensor(k)
                t_cast = t.to(torch.bfloat16) if (t.ndim >= 2) else t.float()
                self.weights[canon] = t_cast.to(self.device)
        self._final_norm_w1 = (1.0 + self.weights["model.norm.weight"].float()).to(self.device)

    def _w(self, name: str) -> torch.Tensor:
        t = self.weights[name]
        return t if t.dtype == torch.float32 else t.float()

    def verify_weights_unchanged(self) -> str:
        """Re-hash on-disk safetensors to verify zero base-weight modification."""
        cur = sha256_file(self.model_dir / "model.safetensors")
        if cur != self.weights_sha256:
            raise RuntimeError(f"Base weights changed! before={self.weights_sha256} after={cur}")
        return cur

    def rope(self, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        pos = torch.arange(0, seq_len, dtype=torch.long, device=self.device).unsqueeze(0)
        freqs = pos.float().unsqueeze(-1) * self._inv_freq.view(1, 1, -1)
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos(), emb.sin()

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(input_ids, self.weights["model.embed_tokens.weight"]).float()

    def run_physical_block(
        self,
        h: torch.Tensor,
        phys_idx: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        return_prefix_cache: bool = False,
    ) -> tuple[torch.Tensor, LayerPrefixCache | None]:
        """Run one physical block over full sequence `[1, S, H]`, optionally returning S-1 prefix cache."""
        B, S, _ = h.shape
        in_w1 = 1.0 + self._w(f"model.layers.{phys_idx}.input_layernorm.weight")
        h_norm = _rmsnorm_zc(h, in_w1, self.rms_norm_eps)
        cache: LayerPrefixCache | None = None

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
                cache = LayerPrefixCache(
                    phys_idx=phys_idx,
                    layer_type="full_attention",
                    k_prefix=k[:, :, :-1, :].detach(),
                    v_prefix=v[:, :, :-1, :].detach(),
                    cos_last=cos[:, -1:, :].detach(),
                    sin_last=sin[:, -1:, :].detach(),
                )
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
            if return_prefix_cache and S > 1:
                out_pref, state_pref = chunk_gated_delta_rule(
                    ql[:, :-1], kl[:, :-1], vl[:, :-1], g[:, :-1], beta[:, :-1],
                    initial_state=None, output_final_state=True,
                )
                out_last, _ = step_gated_delta_rule(
                    ql[:, -1:], kl[:, -1:], vl[:, -1:], g[:, -1:], beta[:, -1:], state_pref,
                )
                core_out = torch.cat([out_pref, out_last], dim=1)
                # x_pad has length S + K - 1; window for last token (index S-1) is x_pad[..., S-1 : S-1+K]
                # So the K-1 prefix columns immediately preceding token S-1 are x_pad[..., S-1 : S-1+K-1]
                conv_pref = x_pad[:, :, S - 1 : S - 1 + self.linear_conv_kernel - 1].detach()
                cache = LayerPrefixCache(
                    phys_idx=phys_idx,
                    layer_type="linear_attention",
                    conv_prefix=conv_pref,
                    gdr_state_prefix=state_pref.detach(),
                )
            else:
                core_out, _ = chunk_gated_delta_rule(ql, kl, vl, g, beta, initial_state=None, output_final_state=False)
                if return_prefix_cache:
                    conv_pref = torch.zeros(
                        (B, x_t.shape[1], self.linear_conv_kernel - 1), dtype=torch.float32, device=self.device
                    )
                    cache = LayerPrefixCache(
                        phys_idx=phys_idx,
                        layer_type="linear_attention",
                        conv_prefix=conv_pref,
                        gdr_state_prefix=None,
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
        gate = F.linear(h_post, self._w(f"model.layers.{phys_idx}.mlp.gate_proj.weight"))
        up = F.linear(h_post, self._w(f"model.layers.{phys_idx}.mlp.up_proj.weight"))
        mlp_out = F.linear(F.silu(gate) * up, self._w(f"model.layers.{phys_idx}.mlp.down_proj.weight"))
        return h + mlp_out, cache

    @torch.no_grad()
    def run_physical_block_last_token_cached(
        self,
        h_last: torch.Tensor,
        cache: LayerPrefixCache,
    ) -> torch.Tensor:
        """Exact O(1) causal evaluation of a batched perturbed last token `[B_p, 1, H]` against cached prefix `[1, ...]`."""
        B_p = h_last.shape[0]
        phys_idx = cache.phys_idx
        in_w1 = 1.0 + self._w(f"model.layers.{phys_idx}.input_layernorm.weight")
        h_norm = _rmsnorm_zc(h_last, in_w1, self.rms_norm_eps)

        if cache.layer_type == "full_attention":
            q_full = F.linear(h_norm, self._w(f"model.layers.{phys_idx}.self_attn.q_proj.weight"))
            k_new = F.linear(h_norm, self._w(f"model.layers.{phys_idx}.self_attn.k_proj.weight"))
            v_new = F.linear(h_norm, self._w(f"model.layers.{phys_idx}.self_attn.v_proj.weight"))
            qg = q_full.view(B_p, 1, self.num_attention_heads, self.head_dim * 2)
            q, gate = torch.chunk(qg, 2, dim=-1)
            gate = gate.reshape(B_p, 1, self.num_attention_heads * self.head_dim)
            k_new = k_new.view(B_p, 1, self.num_kv_heads, self.head_dim)
            v_new = v_new.view(B_p, 1, self.num_kv_heads, self.head_dim)
            q = _rmsnorm_zc(q, 1.0 + self._w(f"model.layers.{phys_idx}.self_attn.q_norm.weight"), self.rms_norm_eps).transpose(1, 2)
            k_new = _rmsnorm_zc(k_new, 1.0 + self._w(f"model.layers.{phys_idx}.self_attn.k_norm.weight"), self.rms_norm_eps).transpose(1, 2)
            v_new = v_new.transpose(1, 2)
            assert cache.cos_last is not None and cache.sin_last is not None
            q, k_new = _apply_rope(q, k_new, cache.cos_last.expand(B_p, -1, -1), cache.sin_last.expand(B_p, -1, -1))
            if self.num_kv_heads != self.num_attention_heads:
                rep = self.num_attention_heads // self.num_kv_heads
                k_new = k_new.repeat_interleave(rep, dim=1)
                v_new = v_new.repeat_interleave(rep, dim=1)
            assert cache.k_prefix is not None and cache.v_prefix is not None
            k_all = torch.cat([cache.k_prefix.expand(B_p, -1, -1, -1), k_new], dim=2)
            v_all = torch.cat([cache.v_prefix.expand(B_p, -1, -1, -1), v_new], dim=2)
            out = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=False, scale=1.0 / math.sqrt(self.head_dim))
            out = out.transpose(1, 2).contiguous().view(B_p, 1, self.num_attention_heads * self.head_dim)
            mixer_out = F.linear(out * torch.sigmoid(gate), self._w(f"model.layers.{phys_idx}.self_attn.o_proj.weight"))
        else:
            qkv = F.linear(h_norm, self._w(f"model.layers.{phys_idx}.linear_attn.in_proj_qkv.weight"))
            z = F.linear(h_norm, self._w(f"model.layers.{phys_idx}.linear_attn.in_proj_z.weight"))
            b = F.linear(h_norm, self._w(f"model.layers.{phys_idx}.linear_attn.in_proj_b.weight"))
            a = F.linear(h_norm, self._w(f"model.layers.{phys_idx}.linear_attn.in_proj_a.weight"))
            conv_w = self._w(f"model.layers.{phys_idx}.linear_attn.conv1d.weight")  # [D_qkv, 1, K]
            assert cache.conv_prefix is not None
            conv_win = torch.cat([cache.conv_prefix.expand(B_p, -1, -1), qkv.transpose(1, 2)], dim=-1)  # [B_p, D_qkv, K]
            conv_out = (conv_win * conv_w.squeeze(1).unsqueeze(0)).sum(dim=-1, keepdim=True)
            qkv_act = F.silu(conv_out).transpose(1, 2)  # [B_p, 1, D_qkv]
            ql, kl, vl = torch.split(qkv_act, [self.linear_key_dim, self.linear_key_dim, self.linear_value_dim], dim=-1)
            ql = ql.view(B_p, 1, self.linear_num_k_heads, self.linear_head_k_dim)
            kl = kl.view(B_p, 1, self.linear_num_k_heads, self.linear_head_k_dim)
            vl = vl.view(B_p, 1, self.linear_num_v_heads, self.linear_head_v_dim)
            beta = torch.sigmoid(b)
            g = -torch.exp(self._w(f"model.layers.{phys_idx}.linear_attn.A_log")) * F.softplus(
                a + self._w(f"model.layers.{phys_idx}.linear_attn.dt_bias")
            )
            st_pref = None if cache.gdr_state_prefix is None else cache.gdr_state_prefix.expand(B_p, -1, -1, -1)
            core_out, _ = step_gated_delta_rule(ql, kl, vl, g, beta, st_pref)
            normed = _rmsnorm_gated(
                core_out,
                self._w(f"model.layers.{phys_idx}.linear_attn.norm.weight"),
                z.view(B_p, 1, self.linear_num_v_heads, self.linear_head_v_dim),
                self.rms_norm_eps,
            ).reshape(B_p, 1, self.linear_value_dim)
            mixer_out = F.linear(normed, self._w(f"model.layers.{phys_idx}.linear_attn.out_proj.weight"))

        h = h_last + mixer_out
        post_w1 = 1.0 + self._w(f"model.layers.{phys_idx}.post_attention_layernorm.weight")
        h_post = _rmsnorm_zc(h, post_w1, self.rms_norm_eps)
        gate = F.linear(h_post, self._w(f"model.layers.{phys_idx}.mlp.gate_proj.weight"))
        up = F.linear(h_post, self._w(f"model.layers.{phys_idx}.mlp.up_proj.weight"))
        mlp_out = F.linear(F.silu(gate) * up, self._w(f"model.layers.{phys_idx}.mlp.down_proj.weight"))
        return h + mlp_out

    @torch.no_grad()
    def run_stage_last_token_cached(
        self,
        h_last_batch: torch.Tensor,
        stage_caches: list[LayerPrefixCache],
    ) -> torch.Tensor:
        """Evaluate a batch of perturbed last-token states `[B_p, 1, H]` through an entire 4-layer stage."""
        h = h_last_batch
        for c in stage_caches:
            h = self.run_physical_block_last_token_cached(h, c)
        return h

    def candidate_contrast_dir(self, cand_ids: tuple[int, int]) -> torch.Tensor:
        """Label-free unit contrast vector `embed(ACTIVE) - embed(VOID)`."""
        w_c = self.weights["model.embed_tokens.weight"][list(cand_ids)].float()
        d = w_c[0] - w_c[1]
        return d / (d.norm() + 1e-8)

    def readout_candidate_margins(self, h_last: torch.Tensor, cand_ids: tuple[int, int]) -> tuple[float, float, float]:
        hn = _rmsnorm_zc(h_last.view(1, 1, -1), self._final_norm_w1, self.rms_norm_eps)[0, 0]
        w_c = self.weights["model.embed_tokens.weight"][list(cand_ids)].float()
        lg = torch.matmul(w_c, hn)
        return float((lg[0] - lg[1]).item()), float(lg[0].item()), float(lg[1].item())

    @torch.no_grad()
    def run_coda_from_state(
        self,
        h_seq: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cand_ids: tuple[int, int],
    ) -> tuple[float, float, float]:
        """Execute REAL live Coda C8 (phys 16..23) + final_norm + tied lm_head -> (margin, logit_act, logit_void)."""
        h = h_seq
        for phys in CODA_PHYS:
            h, _ = self.run_physical_block(h, phys, cos, sin, return_prefix_cache=False)
        return self.readout_candidate_margins(h[0, -1], cand_ids)
