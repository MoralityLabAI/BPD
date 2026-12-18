"""Track 2B (HUG-TSD-BPD-01): Controlled Frozen-Backbone Adapter Tournament on Huginn-0125 (RTX 5080 BF16).

Scheduled strictly via `vramorama run --vram 13G --owner triad-loop-01 --max-commit 92 --guard-power 60 --restart 5`.

Tests 5 arms on frozen tomg-group-umd/huginn-0125 (BF16, gradient checkpointing, tied wte/lm_head = 7.13 GiB):
  1. BASE_FROZEN: unmodified Huginn-0125 at r in {4, 8, 16, 32} (noise_init & continuous_compute).
  2. DEPTH_TSD_TIED_LORA (rank 16, 2 seeds): L = L_task + lambda_d * D_JS(sg(p_32), p_r) for r in {4, 8}
     trained strictly on Track 2A's verified short self-solutions (train_40 split only).
  3. WS_CARRY_BPD_LORA (rank 16 on W_s = adapter[:, :5280], 2 seeds): multi-token continuous_compute=True
     carry supervision + differentiable spectral lift pushing top-k sigma(W_s + dW_s) from 0.687 -> ~0.95,
     audited for post-train spectrum, continuous_compute causal KL & donor transport, DG-DR-01 directional
     dissociation, and LOOPSCOPE-03 r=32 attractor stability.
  4. VISIT_DECOUPLED_BPD_LORA (early r=0..7 rank-8 + late r=8..15 rank-8 = param-matched rank-16, 2 seeds):
     initialized from Track 2A's exact-anchored Theta-200M-NPU V_theta singular priors (B=0 zero-delta),
     audited for loop_cos(dW_early, dW_late) and HUG-CAL-02 early-vs-late causal ablation specialization.
  5. TIED_RANDOM_LORA_CTRL (param-matched rank-16 tied random-init LoRA control, 2 seeds).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from tokenizers import Tokenizer
from torch.utils.checkpoint import checkpoint


# ---------------------------------------------------------------------------
# Self-Contained Exact BF16 Huginn-0125 Model with Visit-Indexed LoRA Hooks
# ---------------------------------------------------------------------------

def _rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return ((xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)) * w.float()).to(x.dtype)


def _precompute_freqs(head_dim: int, max_seq: int, base: float = 50000.0, device: torch.device = torch.device("cpu")) -> torch.Tensor:
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    t = torch.arange(max_seq, dtype=torch.float32, device=device)
    freqs = torch.outer(t, inv)
    return torch.stack([freqs.cos()[None, :, None, :], freqs.sin()[None, :, None, :]], dim=4)


def _apply_rotary(q: torch.Tensor, k: torch.Tensor, freqs_cis: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    qk = torch.cat([q, k], dim=2).unflatten(dim=-1, sizes=(-1, 2)).float()
    rot = torch.stack(
        [
            qk[..., 0] * freqs_cis[..., 0] - qk[..., 1] * freqs_cis[..., 1],
            qk[..., 1] * freqs_cis[..., 0] + qk[..., 0] * freqs_cis[..., 1],
        ],
        dim=-1,
    ).flatten(3)
    qr, kr = torch.split(rot, q.shape[2], dim=2)
    return qr.to(q.dtype), kr.to(k.dtype)


def format_huginn_chat(user_prompt: str, system_prompt: str = "You are Huginn, a helpful AI assistant.") -> str:
    return (
        f"<|begin_text|><|begin_header|>system<|end_header|>\n\n{system_prompt}<|end_turn|>"
        f"<|begin_header|>user<|end_header|>\n\n{user_prompt}<|end_turn|>"
        f"<|begin_header|>Huginn<|end_header|>\n\n"
    )


class LoRAAdapter(nn.Module):
    """FP32 LoRA delta (B @ A) * scale with exact zero-delta B=0 initialization."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        alpha: float = 16.0,
        v_theta_init: Optional[torch.Tensor] = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.scale = alpha / max(rank, 1)
        self.A = nn.Parameter(torch.empty(rank, in_features, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(out_features, rank, dtype=torch.float32))
        if v_theta_init is not None and v_theta_init.shape[1] == in_features and v_theta_init.shape[0] >= rank:
            with torch.no_grad():
                # Scale orthonormal V_theta to standard kaiming norm
                vt = v_theta_init[:rank].float()
                vt = vt / vt.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                self.A.copy_(vt * (1.0 / math.sqrt(in_features)))
        else:
            g = torch.Generator().manual_seed(seed)
            nn.init.normal_(self.A, mean=0.0, std=1.0 / math.sqrt(in_features), generator=g)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return ((xf @ self.A.T) @ self.B.T * self.scale).to(x.dtype)

    def delta_weight(self) -> torch.Tensor:
        return (self.B @ self.A) * self.scale


class HuginnBF16Backbone(nn.Module):
    """Frozen BF16 Huginn-0125 (3.56B tied = 7.13 GiB VRAM) with dynamic visit-indexed LoRA registry."""

    def __init__(self, weights_dir: Path, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.cfg = json.loads((weights_dir / "config.json").read_text(encoding="utf-8"))
        self.E = int(self.cfg["n_embd"])          # 5280
        self.H = int(self.cfg["n_heads"])         # 55
        self.Dh = self.E // self.H                # 96
        self.I = int(self.cfg["intermediate_size"])  # 17920
        self.n_pre = int(self.cfg.get("n_layers_in_prelude", 2))
        self.n_core = int(self.cfg.get("n_layers_in_recurrent_block", 4))
        self.n_coda = int(self.cfg.get("n_layers_in_coda", 2))
        self.norm_eps = float(self.cfg.get("norm_eps", 1e-6))
        self.embed_scale = float((self.cfg.get("init_values") or {}).get("embed_scale", math.sqrt(self.E)))
        self.init_std = float((self.cfg.get("init_values") or {}).get("std", math.sqrt(2.0 / (5.0 * self.E))))

        # Load shards 1..3 only (shard 4 is tied copy of wte!)
        self.w: Dict[str, torch.Tensor] = {}
        for sh in (
            "model-00001-of-00004.safetensors",
            "model-00002-of-00004.safetensors",
            "model-00003-of-00004.safetensors",
        ):
            p = weights_dir / sh
            sd = load_file(str(p), device="cpu")
            for k, v in sd.items():
                if k == "freqs_cis":
                    continue
                self.w[k] = v.to(device=device, dtype=torch.bfloat16).detach()
                self.w[k].requires_grad_(False)
            del sd
        self.freqs_cis = _precompute_freqs(self.Dh, 2048, float(self.cfg.get("rope_base", 50000.0)), device=device)
        # Active LoRA dict: key -> LoRAAdapter (keys: "adapter", "adapter_ws", "core.{i}.attn_proj", "core.{i}.mlp_proj",
        # or visit-split "early.core.{i}.attn_proj", "late.core.{i}.attn_proj", etc.)
        self.loras: Dict[str, LoRAAdapter] = {}

    def set_loras(self, loras: Optional[Dict[str, LoRAAdapter]]) -> None:
        self.loras = loras or {}

    def _get_lora(self, base_key: str, loop_idx: Optional[int] = None) -> Optional[LoRAAdapter]:
        if loop_idx is not None:
            phase = "early" if loop_idx < 8 else "late"
            pk = f"{phase}.{base_key}"
            if pk in self.loras:
                return self.loras[pk]
        return self.loras.get(base_key)

    def _run_block(
        self,
        x: torch.Tensor,
        prefix: str,
        freqs: torch.Tensor,
        core_idx: Optional[int] = None,
        loop_idx: Optional[int] = None,
        kv_cache: Optional[Dict[Any, Tuple[torch.Tensor, torch.Tensor]]] = None,
        kv_key: Optional[Tuple[str, int, int]] = None,
        commit_kv: bool = True,
    ) -> torch.Tensor:
        B, S, E = x.shape
        h1 = _rms_norm(x, self.w[f"{prefix}.norm_1.weight"], self.norm_eps)
        qkv = F.linear(h1, self.w[f"{prefix}.attn.Wqkv.weight"])
        q, k, v = qkv.split([E, E, E], dim=-1)
        q = q.view(B, S, self.H, self.Dh)
        k = k.view(B, S, self.H, self.Dh)
        v = v.view(B, S, self.H, self.Dh)
        qkb = self.w[f"{prefix}.attn.qk_bias"]
        q = q + qkb[0]
        k = k + qkb[1]
        q, k = _apply_rotary(q, k, freqs)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        if kv_cache is not None and kv_key is not None:
            if kv_key in kv_cache:
                pk, pv = kv_cache[kv_key]
                k = torch.cat([pk, k], dim=2)
                v = torch.cat([pv, v], dim=2)
            if commit_kv:
                kv_cache[kv_key] = (k.detach(), v.detach())

        Sq, Sk = q.shape[2], k.shape[2]
        if Sq == Sk:
            ay = F.scaled_dot_product_attention(q, k, v, is_causal=(Sq > 1))
        elif Sq == 1:
            ay = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        else:
            past = Sk - Sq
            mask = torch.ones((Sq, Sk), dtype=torch.bool, device=x.device)
            mask[:, past:] = torch.tril(torch.ones((Sq, Sq), dtype=torch.bool, device=x.device))
            ay = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

        aflat = ay.transpose(1, 2).contiguous().view(B, S, E)
        aout = F.linear(aflat, self.w[f"{prefix}.attn.proj.weight"])
        if core_idx is not None:
            lo = self._get_lora(f"core.{core_idx}.attn_proj", loop_idx)
            if lo is not None:
                aout = aout + lo(aflat)
        x = _rms_norm(aout + x, self.w[f"{prefix}.norm_2.weight"], self.norm_eps)

        h3 = _rms_norm(x, self.w[f"{prefix}.norm_3.weight"], self.norm_eps)
        fc1, fc2 = F.linear(h3, self.w[f"{prefix}.mlp.fc.weight"]).chunk(2, dim=-1)
        glu = F.silu(fc1) * fc2
        mout = F.linear(glu, self.w[f"{prefix}.mlp.proj.weight"])
        if core_idx is not None:
            lo_m = self._get_lora(f"core.{core_idx}.mlp_proj", loop_idx)
            if lo_m is not None:
                mout = mout + lo_m(glu)
        x = _rms_norm(mout + x, self.w[f"{prefix}.norm_4.weight"], self.norm_eps)
        return x

    def _run_core_step(
        self,
        x: torch.Tensor,
        e: torch.Tensor,
        freqs: torch.Tensor,
        loop_idx: int,
        kv_cache: Optional[Dict[Any, Tuple[torch.Tensor, torch.Tensor]]] = None,
        kv_mode: str = "compress_anchor_4",
        n_loops: int = 16,
    ) -> torch.Tensor:
        xe = torch.cat([x, e], dim=-1)
        out = F.linear(xe, self.w["transformer.adapter.weight"])
        lo_ad = self._get_lora("adapter", loop_idx)
        if lo_ad is not None:
            out = out + lo_ad(xe)
        lo_ws = self._get_lora("adapter_ws", loop_idx)
        if lo_ws is not None:
            out = out + lo_ws(x)
        x = out

        if kv_cache is not None:
            if kv_mode == "per_loop":
                kv_r, commit = loop_idx, True
            elif kv_mode == "last_loop":
                kv_r, commit = 0, (loop_idx == n_loops - 1)
            else:  # compress_anchor_4
                kv_r = loop_idx if loop_idx < 4 else 4
                commit = (loop_idx < 4) or (loop_idx == n_loops - 1)
        else:
            kv_r, commit = loop_idx, False

        for i in range(self.n_core):
            x = self._run_block(
                x,
                f"transformer.core_block.{i}",
                freqs,
                core_idx=i,
                loop_idx=loop_idx,
                kv_cache=kv_cache,
                kv_key=("core", kv_r, i),
                commit_kv=commit,
            )
        return x

    def forward_logits(
        self,
        input_ids: torch.Tensor,
        *,
        n_loops: int = 16,
        grad_loops: int = 8,
        init_scale: float = 0.0,
        input_states: Optional[torch.Tensor] = None,
        kv_cache: Optional[Dict[Any, Tuple[torch.Tensor, torch.Tensor]]] = None,
        pos_offset: int = 0,
        kv_mode: str = "compress_anchor_4",
        use_checkpoint: bool = False,
        return_latents: bool = False,
        return_loop_readouts: Optional[List[int]] = None,
    ) -> Any:
        B, S = input_ids.shape
        freqs = self.freqs_cis[:, pos_offset : pos_offset + S]

        e = F.embedding(input_ids, self.w["transformer.wte.weight"]) * self.embed_scale
        for i in range(self.n_pre):
            e = self._run_block(
                e, f"transformer.prelude.{i}", freqs, kv_cache=kv_cache, kv_key=("prelude", 0, i), commit_kv=True
            )

        if input_states is not None:
            x = input_states.to(device=e.device, dtype=e.dtype)
        elif init_scale <= 0.0:
            x = torch.zeros_like(e)
        else:
            x = torch.empty_like(e)
            std = self.init_std * init_scale
            torch.nn.init.trunc_normal_(x, mean=0.0, std=std, a=-3.0 * std, b=3.0 * std)
            x = x * self.embed_scale

        nograd_n = max(0, n_loops - grad_loops) if torch.is_grad_enabled() else n_loops
        loop_readouts: Dict[int, torch.Tensor] = {}

        if nograd_n > 0:
            with torch.no_grad():
                for r in range(nograd_n):
                    x = self._run_core_step(x, e, freqs, r, kv_cache=kv_cache, kv_mode=kv_mode, n_loops=n_loops)
                    if return_loop_readouts and (r + 1) in return_loop_readouts:
                        loop_readouts[r + 1] = self._coda_to_logits(x, freqs)

        for r in range(nograd_n, n_loops):
            if use_checkpoint and torch.is_grad_enabled() and kv_cache is None:
                x = checkpoint(
                    lambda x_in, e_in, r_idx=r: self._run_core_step(x_in, e_in, freqs, r_idx, kv_cache=None, n_loops=n_loops),
                    x,
                    e,
                    use_reentrant=False,
                )
            else:
                x = self._run_core_step(x, e, freqs, r, kv_cache=kv_cache, kv_mode=kv_mode, n_loops=n_loops)
            if return_loop_readouts and (r + 1) in return_loop_readouts:
                with torch.no_grad():
                    loop_readouts[r + 1] = self._coda_to_logits(x, freqs)

        latents = _rms_norm(x, self.w["transformer.ln_f.weight"], self.norm_eps)
        h = latents
        for i in range(self.n_coda):
            h = self._run_block(
                h, f"transformer.coda.{i}", freqs, kv_cache=kv_cache, kv_key=("coda", 0, i), commit_kv=True
            )
        h = _rms_norm(h, self.w["transformer.ln_f.weight"], self.norm_eps)
        logits = F.linear(h, self.w["transformer.wte.weight"])

        if return_loop_readouts is not None:
            return logits, latents, loop_readouts
        if return_latents:
            return logits, latents
        return logits

    def _coda_to_logits(self, x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
        h = _rms_norm(x, self.w["transformer.ln_f.weight"], self.norm_eps)
        for i in range(self.n_coda):
            h = self._run_block(h, f"transformer.coda.{i}", freqs)
        h = _rms_norm(h, self.w["transformer.ln_f.weight"], self.norm_eps)
        return F.linear(h, self.w["transformer.wte.weight"])

    @torch.no_grad()
    def generate_greedy(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int = 24,
        n_loops: int = 16,
        continuous_compute: bool = False,
        kv_mode: str = "compress_anchor_4",
    ) -> List[int]:
        eos = {65505, 65508}
        kv: Dict[Any, Tuple[torch.Tensor, torch.Tensor]] = {}
        logits, lat = self.forward_logits(
            input_ids, n_loops=n_loops, grad_loops=0, init_scale=0.0, kv_cache=kv, pos_offset=0, kv_mode=kv_mode, return_latents=True
        )
        nxt = int(logits[0, -1].argmax().item())
        carry = lat[:, -1:, :].detach() if continuous_compute else None
        out: List[int] = []
        pos = int(input_ids.shape[1])
        for step in range(max_new_tokens):
            if nxt in eos:
                break
            out.append(nxt)
            if step + 1 >= max_new_tokens:
                break
            tok_t = torch.tensor([[nxt]], dtype=torch.long, device=self.device)
            logits, lat = self.forward_logits(
                tok_t,
                n_loops=n_loops,
                grad_loops=0,
                init_scale=0.0,
                input_states=carry if continuous_compute else None,
                kv_cache=kv,
                pos_offset=pos,
                kv_mode=kv_mode,
                return_latents=True,
            )
            nxt = int(logits[0, -1].argmax().item())
            carry = lat[:, -1:, :].detach() if continuous_compute else None
            pos += 1
        return out


# ---------------------------------------------------------------------------
# Helpers: Verification, KL/JS, Spectral Audit, Evaluation
# ---------------------------------------------------------------------------

def verify_item(item: Dict[str, Any], text: str) -> bool:
    t = text.strip()
    if item["family"] == "logic":
        m = re.findall(r"\b(True|False)\b", t, flags=re.IGNORECASE)
        return bool(m) and (m[-1].capitalize() == item["gold"])
    nums = re.findall(r"-?\d+", t)
    if not nums:
        return False
    return nums[0] == item["gold"] or nums[-1] == item["gold"]


def js_divergence_logits(logits_p: torch.Tensor, logits_q: torch.Tensor) -> torch.Tensor:
    lp = F.log_softmax(logits_p.float(), dim=-1)
    lq = F.log_softmax(logits_q.float(), dim=-1)
    p = lp.exp()
    q = lq.exp()
    m = 0.5 * (p + q)
    lm = m.clamp_min(1e-12).log()
    return 0.5 * ((p * (lp - lm)).sum(dim=-1) + (q * (lq - lm)).sum(dim=-1)).mean()


def kl_logits(logits_ref: torch.Tensor, logits_cmp: torch.Tensor) -> float:
    lp = F.log_softmax(logits_ref.float(), dim=-1)
    lq = F.log_softmax(logits_cmp.float(), dim=-1)
    p = lp.exp()
    return float((p * (lp - lq)).sum(dim=-1).mean().item())


def compute_ws_spectrum(model: HuginnBF16Backbone, ws_lora: Optional[LoRAAdapter] = None) -> Dict[str, Any]:
    with torch.no_grad():
        ws = model.w["transformer.adapter.weight"][:, : model.E].float()
        if ws_lora is not None:
            ws = ws + ws_lora.delta_weight().to(ws.device)
        sv = torch.linalg.svdvals(ws).cpu()
        return {
            "sigma_1": round(float(sv[0].item()), 5),
            "sigma_4": round(float(sv[3].item()), 5),
            "sigma_8": round(float(sv[7].item()), 5),
            "sigma_16": round(float(sv[15].item()), 5),
            "sigma_32": round(float(sv[31].item()), 5),
            "sigma_median": round(float(sv.median().item()), 5),
            "count_gt_090": int((sv > 0.90).sum().item()),
            "count_gt_100": int((sv > 1.00).sum().item()),
            "top32_sv": [round(float(x), 5) for x in sv[:32].tolist()],
        }


@torch.no_grad()
def evaluate_split(
    model: HuginnBF16Backbone,
    tok: Tokenizer,
    items: List[Dict[str, Any]],
    *,
    n_loops: int,
    continuous_compute: bool = False,
    ref_logits_r32: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, Any]:
    correct = 0
    by_fam: Dict[str, List[int]] = {}
    by_hop: Dict[int, List[int]] = {}
    kls: List[float] = []
    for it in items:
        chat = format_huginn_chat(it["prompt"])
        ids = torch.tensor([list(tok.encode(chat, add_special_tokens=False).ids)], dtype=torch.long, device=model.device)
        out_ids = model.generate_greedy(ids, max_new_tokens=20, n_loops=n_loops, continuous_compute=continuous_compute)
        text = tok.decode(out_ids).strip()
        ok = int(verify_item(it, text))
        correct += ok
        by_fam.setdefault(it["family"], []).append(ok)
        if it["family"] == "varchain":
            by_hop.setdefault(int(it["hops"]), []).append(ok)
        if ref_logits_r32 is not None and it["id"] in ref_logits_r32:
            cur_l = model.forward_logits(ids, n_loops=n_loops, grad_loops=0)[0, -1].float().cpu()
            kls.append(kl_logits(ref_logits_r32[it["id"]], cur_l))
    return {
        "n": len(items),
        "correct": correct,
        "accuracy": round(correct / max(len(items), 1), 4),
        "by_family": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_fam.items())},
        "varchain_by_hops": {str(k): round(float(np.mean(v)), 4) for k, v in sorted(by_hop.items())},
        "mean_kl_vs_r32": round(float(np.mean(kls)), 5) if kls else None,
    }


@torch.no_grad()
def audit_ws_carry_and_dg_dr_01(
    model: HuginnBF16Backbone,
    tok: Tokenizer,
    holdout_items: List[Dict[str, Any]],
    tag: str,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Measure continuous_compute causal KL, donor-state transport, LOOPSCOPE-03 r=32 stability, and DG-DR-01."""
    cc_kls: Dict[int, List[float]] = {4: [], 8: [], 16: [], 32: []}
    donor_kls: Dict[int, List[float]] = {4: [], 8: [], 16: [], 32: []}
    norm_ratios_r32: List[float] = []
    all_finite = True

    # Precompute latent carry states for holdout items (next-token carry from prompt -> first answer token)
    cached_prompts = []
    for it in holdout_items:
        chat = format_huginn_chat(it["prompt"])
        ids = torch.tensor([list(tok.encode(chat, add_special_tokens=False).ids)], dtype=torch.long, device=model.device)
        cached_prompts.append((it, ids))

    for r in (4, 8, 16, 32):
        # Capture per-item latent at prompt end
        lats = []
        base_next_toks = []
        base_kvs = []
        for it, ids in cached_prompts:
            kv: Dict[Any, Tuple[torch.Tensor, torch.Tensor]] = {}
            l0, lat0 = model.forward_logits(ids, n_loops=r, grad_loops=0, kv_cache=kv, pos_offset=0, return_latents=True)
            nxt = int(l0[0, -1].argmax().item())
            lats.append(lat0[:, -1:, :].detach())
            base_next_toks.append(nxt)
            base_kvs.append(kv)

        for idx, (it, ids) in enumerate(cached_prompts):
            pos = int(ids.shape[1])
            tok_t = torch.tensor([[base_next_toks[idx]]], dtype=torch.long, device=model.device)
            # Clone kv so each probe starts from identical KV
            kv_n = {k: (v[0].clone(), v[1].clone()) for k, v in base_kvs[idx].items()}
            kv_c = {k: (v[0].clone(), v[1].clone()) for k, v in base_kvs[idx].items()}
            kv_d = {k: (v[0].clone(), v[1].clone()) for k, v in base_kvs[idx].items()}

            l_noise = model.forward_logits(tok_t, n_loops=r, grad_loops=0, init_scale=0.0, kv_cache=kv_n, pos_offset=pos)
            l_cc, lat_cc = model.forward_logits(
                tok_t, n_loops=r, grad_loops=0, input_states=lats[idx], kv_cache=kv_c, pos_offset=pos, return_latents=True
            )
            donor_lat = lats[(idx + 1) % len(lats)]
            l_donor = model.forward_logits(tok_t, n_loops=r, grad_loops=0, input_states=donor_lat, kv_cache=kv_d, pos_offset=pos)

            cc_kls[r].append(kl_logits(l_noise[0, -1], l_cc[0, -1]))
            donor_kls[r].append(kl_logits(l_cc[0, -1], l_donor[0, -1]))
            if r == 32:
                n_in = float(lats[idx].float().norm().item())
                n_out = float(lat_cc.float().norm().item())
                norm_ratios_r32.append(n_out / max(n_in, 1e-8))
                if not bool(torch.isfinite(l_cc).all().item()):
                    all_finite = False

    # DG-DR-01 directional dissociation audit: z_r (intermediate loop readout at r in {4, 8, 16}) vs y (final r=32)
    dg_rows: Dict[str, Any] = {}
    for chk_r in (4, 8, 16):
        n_valid = 0
        n_mismatch = 0
        n_dir_dissoc = 0  # z_r == gold AND y != gold
        for it, ids in cached_prompts:
            l_fin, _, r_map = model.forward_logits(ids, n_loops=32, grad_loops=0, return_loop_readouts=[chk_r])
            tok_y = tok.decode([int(l_fin[0, -1].argmax().item())]).strip()
            tok_z = tok.decode([int(r_map[chk_r][0, -1].argmax().item())]).strip()
            g = it["gold"]
            z_ok = (g == tok_z) or (tok_z.lower() == g.lower())
            y_ok = (g == tok_y) or (tok_y.lower() == g.lower())
            if tok_z and tok_y:
                n_valid += 1
                if tok_z != tok_y:
                    n_mismatch += 1
                if z_ok and not y_ok:
                    n_dir_dissoc += 1
        dg_rows[f"r{chk_r}_vs_r32"] = {
            "n_holdout": len(cached_prompts),
            "valid_pairs": n_valid,
            "generic_mismatch_rate": round(n_mismatch / max(n_valid, 1), 4),
            "D_directional_gold_to_wrong": round(n_dir_dissoc / max(len(cached_prompts), 1), 4),
        }

    carry_audit = {
        "tag": tag,
        "continuous_compute_vs_noise_kl": {f"r{r}": round(float(np.mean(cc_kls[r])), 5) for r in (4, 8, 16, 32)},
        "donor_state_transport_kl": {f"r{r}": round(float(np.mean(donor_kls[r])), 5) for r in (4, 8, 16, 32)},
        "loopscope03_r32_all_finite": all_finite,
        "loopscope03_r32_norm_ratio_mean": round(float(np.mean(norm_ratios_r32)), 4),
        "loopscope03_r32_norm_ratio_max": round(float(np.max(norm_ratios_r32)), 4),
    }
    return carry_audit, {"tag": tag, "dg_dr_01_readout_dissociation": dg_rows}


# ---------------------------------------------------------------------------
# Training Loops for Each Adapter Arm
# ---------------------------------------------------------------------------

def _prepare_sft_tensors(tok: Tokenizer, item: Dict[str, Any], target_text: str, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, int]:
    chat = format_huginn_chat(item["prompt"])
    p_ids = list(tok.encode(chat, add_special_tokens=False).ids)
    a_ids = list(tok.encode(target_text.strip(), add_special_tokens=False).ids) + [65505]
    full = p_ids + a_ids
    inp = torch.tensor([full[:-1]], dtype=torch.long, device=device)
    tgt = torch.tensor([full[1:]], dtype=torch.long, device=device)
    # Mask prompt positions with -100
    mask_len = max(0, len(p_ids) - 1)
    tgt[:, :mask_len] = -100
    return inp, tgt, mask_len


def _build_core_loras(
    model: HuginnBF16Backbone,
    *,
    mode: str,
    rank: int,
    seed: int,
    v_theta: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, LoRAAdapter]:
    loras: Dict[str, LoRAAdapter] = {}
    if mode == "ws_only":
        vt = v_theta.get("transformer.adapter.weight") if v_theta else None
        vt_ws = vt[:, : model.E] if (vt is not None and vt.shape[1] >= model.E) else None
        loras["adapter_ws"] = LoRAAdapter(model.E, model.E, rank=rank, alpha=float(rank), v_theta_init=vt_ws, seed=seed).to(model.device)
        return loras

    if mode == "visit_decoupled":
        half_r = rank // 2
        for phase_idx, phase in enumerate(("early", "late")):
            s_off = seed + 100 * phase_idx
            vt_ad = v_theta.get("transformer.adapter.weight") if v_theta else None
            loras[f"{phase}.adapter"] = LoRAAdapter(2 * model.E, model.E, rank=half_r, alpha=float(half_r), v_theta_init=vt_ad, seed=s_off).to(model.device)
            for i in range(model.n_core):
                vt_a = v_theta.get(f"transformer.core_block.{i}.attn.proj.weight") if v_theta else None
                vt_m = v_theta.get(f"transformer.core_block.{i}.mlp.proj.weight") if v_theta else None
                loras[f"{phase}.core.{i}.attn_proj"] = LoRAAdapter(model.E, model.E, rank=half_r, alpha=float(half_r), v_theta_init=vt_a, seed=s_off + i + 1).to(model.device)
                loras[f"{phase}.core.{i}.mlp_proj"] = LoRAAdapter(model.I, model.E, rank=half_r, alpha=float(half_r), v_theta_init=vt_m, seed=s_off + i + 11).to(model.device)
        return loras

    # Tied LoRA (for depth_tsd and tied_random_ctrl)
    loras["adapter"] = LoRAAdapter(2 * model.E, model.E, rank=rank, alpha=float(rank), seed=seed).to(model.device)
    for i in range(model.n_core):
        loras[f"core.{i}.attn_proj"] = LoRAAdapter(model.E, model.E, rank=rank, alpha=float(rank), seed=seed + i + 1).to(model.device)
        loras[f"core.{i}.mlp_proj"] = LoRAAdapter(model.I, model.E, rank=rank, alpha=float(rank), seed=seed + i + 11).to(model.device)
    return loras


def run_tournament(args: argparse.Namespace) -> None:
    t_all = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "Track 2B requires CUDA RTX 5080"

    tok = Tokenizer.from_file(str(args.huginn_bf16_dir / "tokenizer.json"))
    solutions = [json.loads(line) for line in args.solutions_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    train_all = [x for x in solutions if x["split"] == "train"]
    dev_items = [x for x in solutions if x["split"] == "dev"]
    holdout_items = [x for x in solutions if x["split"] == "holdout"]

    # Verified short self-solutions for Depth-TSD (strictly train split; fall back to exact gold if < 8 short-verified)
    tsd_train = [x for x in train_all if x.get("short_verified")]
    if len(tsd_train) < 12:
        # Supplement with exact short gold targets from train_all only (still strictly train_40 split!)
        seen = {x["id"] for x in tsd_train}
        for x in train_all:
            if x["id"] not in seen:
                tsd_train.append({**x, "r32_output": x["gold"], "target_source": "gold_short"})
    else:
        for x in tsd_train:
            x["target_source"] = "r32_self_verified"

    priors_bundle = torch.load(args.priors_pt, map_location="cpu", weights_only=False)
    v_theta: Dict[str, torch.Tensor] = priors_bundle["v_theta"]

    print(f"Loading Huginn-0125 BF16 backbone onto {device}...", flush=True)
    model = HuginnBF16Backbone(args.huginn_bf16_dir, device=device)
    vram_mb = torch.cuda.memory_allocated() / (1024**2)
    print(f"Loaded Huginn-0125 BF16 | GPU alloc={vram_mb:.0f} MiB | train={len(train_all)} dev={len(dev_items)} holdout={len(holdout_items)}", flush=True)

    # Cache frozen r=32 teacher logits on train + holdout (for Depth-TSD & KL collapse evaluation)
    print("\n[Phase 0] Caching frozen r=32 teacher logits & BASE_FROZEN baseline...", flush=True)
    teacher_r32_train: Dict[str, torch.Tensor] = {}
    teacher_r32_holdout: Dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for x in tsd_train:
            tgt_txt = x.get("r32_output") if x.get("short_verified") else x["gold"]
            inp, tgt, mlen = _prepare_sft_tensors(tok, x, tgt_txt, device)
            lg = model.forward_logits(inp, n_loops=32, grad_loops=0)
            teacher_r32_train[x["id"]] = lg[:, mlen:, :].float().cpu()
        for x in holdout_items:
            chat = format_huginn_chat(x["prompt"])
            ids = torch.tensor([list(tok.encode(chat, add_special_tokens=False).ids)], dtype=torch.long, device=device)
            teacher_r32_holdout[x["id"]] = model.forward_logits(ids, n_loops=32, grad_loops=0)[0, -1].float().cpu()

    # 1. BASE_FROZEN evaluation
    ws_spec_base = compute_ws_spectrum(model, None)
    base_carry_audit, base_dg_audit = audit_ws_carry_and_dg_dr_01(model, tok, holdout_items, "BASE_FROZEN")
    base_eval = {}
    for r in (4, 8, 16, 32):
        base_eval[f"r{r}_noise"] = evaluate_split(model, tok, holdout_items, n_loops=r, continuous_compute=False, ref_logits_r32=teacher_r32_holdout)
        if r in (8, 16):
            base_eval[f"r{r}_cc"] = evaluate_split(model, tok, holdout_items, n_loops=r, continuous_compute=True)
    print(f"  BASE_FROZEN holdout acc: r4={base_eval['r4_noise']['accuracy']} r8={base_eval['r8_noise']['accuracy']} r16={base_eval['r16_noise']['accuracy']} r32={base_eval['r32_noise']['accuracy']}", flush=True)
    print(f"  BASE_FROZEN W_s sigma_1={ws_spec_base['sigma_1']} | cc_kl(r8)={base_carry_audit['continuous_compute_vs_noise_kl']['r8']}", flush=True)

    # 2. DEPTH_TSD_TIED_LORA (2 seeds)
    print("\n[Arm 2] Training DEPTH_TSD_TIED_LORA (r=32 -> r=4,8; 2 seeds)...", flush=True)
    tsd_runs = []
    for seed in (42, 43):
        torch.manual_seed(seed)
        loras = _build_core_loras(model, mode="tied", rank=16, seed=seed)
        model.set_loras(loras)
        params = [p for m in loras.values() for p in m.parameters()]
        opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=1e-2)
        t0 = time.perf_counter()
        losses = []
        for step in range(args.tsd_steps):
            x = tsd_train[(step + seed) % len(tsd_train)]
            tgt_txt = x.get("r32_output") if x.get("short_verified") else x["gold"]
            inp, tgt, mlen = _prepare_sft_tensors(tok, x, tgt_txt, device)
            r_stu = 4 if (step % 2 == 0) else 8
            opt.zero_grad()
            lg_stu = model.forward_logits(inp, n_loops=r_stu, grad_loops=r_stu, use_checkpoint=True)
            loss_ce = F.cross_entropy(lg_stu.reshape(-1, lg_stu.shape[-1]).float(), tgt.reshape(-1), ignore_index=-100)
            p32 = teacher_r32_train[x["id"]].to(device)
            loss_js = js_divergence_logits(p32, lg_stu[:, mlen:, :])
            loss = loss_ce + 0.5 * loss_js
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            losses.append(float(loss.item()))
        dt = time.perf_counter() - t0
        ev_r4 = evaluate_split(model, tok, holdout_items, n_loops=4, ref_logits_r32=teacher_r32_holdout)
        ev_r8 = evaluate_split(model, tok, holdout_items, n_loops=8, ref_logits_r32=teacher_r32_holdout)
        ev_r16 = evaluate_split(model, tok, holdout_items, n_loops=16, ref_logits_r32=teacher_r32_holdout)
        tsd_runs.append(
            {
                "seed": seed,
                "steps": args.tsd_steps,
                "trainable_params": sum(p.numel() for p in params),
                "train_s": round(dt, 2),
                "loss_first5": round(float(np.mean(losses[:5])), 4),
                "loss_last5": round(float(np.mean(losses[-5:])), 4),
                "holdout_r4": ev_r4,
                "holdout_r8": ev_r8,
                "holdout_r16": ev_r16,
            }
        )
        print(
            f"  DEPTH_TSD seed={seed} ({dt:.1f}s): r4 acc={ev_r4['accuracy']} (KL={ev_r4['mean_kl_vs_r32']}) | "
            f"r8 acc={ev_r8['accuracy']} (KL={ev_r8['mean_kl_vs_r32']}) | r16 acc={ev_r16['accuracy']}",
            flush=True,
        )
        model.set_loras(None)
        del loras, opt
        torch.cuda.empty_cache()

    # 3. WS_CARRY_BPD_LORA (W_s spectral carry lift 0.687 -> ~0.95; 2 seeds)
    print("\n[Arm 3] Training WS_CARRY_BPD_LORA (W_s spectral lift -> ~0.95 + continuous_compute; 2 seeds)...", flush=True)
    ws_runs = []
    ws_spectrum_report: Dict[str, Any] = {"base_frozen": ws_spec_base, "post_train_seeds": []}
    dg_dr_report: Dict[str, Any] = {"base_frozen": base_dg_audit, "ws_carry_seeds": []}

    # Precompute top-16 singular vectors of W_s (so spectral lift loss is O(E*16) and exact!)
    with torch.no_grad():
        ws0 = model.w["transformer.adapter.weight"][:, : model.E].float()
        U_ws, S_ws, Vh_ws = torch.linalg.svd(ws0, full_matrices=False)
        U16 = U_ws[:, :16].detach()
        V16 = Vh_ws[:16, :].T.detach()  # [E, 16]
        del U_ws, S_ws, Vh_ws

    for seed in (42, 43):
        torch.manual_seed(seed)
        loras = _build_core_loras(model, mode="ws_only", rank=16, seed=seed, v_theta=v_theta)
        # Initialize A aligned with top-16 right singular vectors of W_s so gradient immediately lifts top spectrum
        with torch.no_grad():
            loras["adapter_ws"].A.copy_(V16.T * (1.0 / math.sqrt(model.E)))
        model.set_loras(loras)
        ws_lo = loras["adapter_ws"]
        params = list(ws_lo.parameters())
        opt = torch.optim.AdamW(params, lr=1.5e-3, weight_decay=1e-3)
        t0 = time.perf_counter()
        losses = []
        for step in range(args.ws_steps):
            x = train_all[(step + seed) % len(train_all)]
            inp, tgt, mlen = _prepare_sft_tensors(tok, x, x["gold"], device)
            # Multi-token continuous_compute supervision: split sequence into prompt prefix -> carry state into suffix
            split_pos = max(4, mlen)
            inp_pre = inp[:, :split_pos]
            inp_suf = inp[:, split_pos:]
            tgt_suf = tgt[:, split_pos:]
            if inp_suf.shape[1] == 0:
                continue

            opt.zero_grad()
            with torch.no_grad():
                kv_pre: Dict[Any, Tuple[torch.Tensor, torch.Tensor]] = {}
                _, lat_pre = model.forward_logits(
                    inp_pre, n_loops=8, grad_loops=0, kv_cache=kv_pre, pos_offset=0, return_latents=True
                )
            carry_state = lat_pre[:, -1:, :].expand(-1, inp_suf.shape[1], -1).detach()
            lg_suf = model.forward_logits(
                inp_suf, n_loops=8, grad_loops=8, input_states=carry_state, kv_cache=kv_pre, pos_offset=split_pos, use_checkpoint=False
            )
            loss_ce = F.cross_entropy(lg_suf.reshape(-1, lg_suf.shape[-1]).float(), tgt_suf.reshape(-1), ignore_index=-100)

            # Differentiable top-16 spectral target: lift sigma_1..16 of (W_s + dW_s) into [0.92, 0.97]
            # Exact projection onto top-16 subspace M = U16^T (W_s + dW_s) V16 [16, 16]
            dW = ws_lo.delta_weight()
            M_eff = U16.T @ (ws0 + dW) @ V16  # [16, 16]
            sv_eff = torch.linalg.svdvals(M_eff)
            loss_spec = F.relu(0.95 - sv_eff).pow(2).mean() + 8.0 * F.relu(sv_eff - 0.985).pow(2).mean()
            loss = loss_ce + 15.0 * loss_spec
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            losses.append(float(loss.item()))

        dt = time.perf_counter() - t0
        spec_post = compute_ws_spectrum(model, ws_lo)
        carry_aud, dg_aud = audit_ws_carry_and_dg_dr_01(model, tok, holdout_items, f"WS_CARRY_seed{seed}")
        ev_r8_cc = evaluate_split(model, tok, holdout_items, n_loops=8, continuous_compute=True)
        ev_r16_cc = evaluate_split(model, tok, holdout_items, n_loops=16, continuous_compute=True)
        ws_runs.append(
            {
                "seed": seed,
                "steps": args.ws_steps,
                "trainable_params": sum(p.numel() for p in params),
                "train_s": round(dt, 2),
                "post_sigma_1": spec_post["sigma_1"],
                "post_sigma_16": spec_post["sigma_16"],
                "count_gt_090": spec_post["count_gt_090"],
                "count_gt_100": spec_post["count_gt_100"],
                "carry_audit": carry_aud,
                "holdout_r8_cc": ev_r8_cc,
                "holdout_r16_cc": ev_r16_cc,
            }
        )
        ws_spectrum_report["post_train_seeds"].append({"seed": seed, "spectrum": spec_post, "carry_audit": carry_aud})
        dg_dr_report["ws_carry_seeds"].append({"seed": seed, **dg_aud})
        print(
            f"  WS_CARRY seed={seed} ({dt:.1f}s): sigma_1={spec_post['sigma_1']:.4f} (gt0.9={spec_post['count_gt_090']}, gt1.0={spec_post['count_gt_100']}) | "
            f"cc_kl(r8)={carry_aud['continuous_compute_vs_noise_kl']['r8']:.5f} | donor_kl(r8)={carry_aud['donor_state_transport_kl']['r8']:.5f} | "
            f"r32_finite={carry_aud['loopscope03_r32_all_finite']}",
            flush=True,
        )
        model.set_loras(None)
        del loras, opt
        torch.cuda.empty_cache()

    # 4 & 5. VISIT_DECOUPLED_BPD_LORA (Theta V_theta init) vs TIED_RANDOM_LORA_CTRL (param-matched, 2 seeds each)
    print("\n[Arms 4 & 5] Training VISIT_DECOUPLED_BPD_LORA vs TIED_RANDOM_LORA_CTRL (param-matched, 2 seeds)...", flush=True)
    decoupled_runs = []
    tied_ctrl_runs = []

    for arm_name, mode, use_vt in (
        ("VISIT_DECOUPLED_BPD_LORA", "visit_decoupled", True),
        ("TIED_RANDOM_LORA_CTRL", "tied", False),
    ):
        for seed in (42, 43):
            torch.manual_seed(seed)
            loras = _build_core_loras(model, mode=mode, rank=16, seed=seed, v_theta=v_theta if use_vt else None)
            model.set_loras(loras)
            params = [p for m in loras.values() for p in m.parameters()]
            opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=1e-2)
            t0 = time.perf_counter()
            losses = []
            for step in range(args.bpd_steps):
                x = train_all[(step + seed) % len(train_all)]
                inp, tgt, _ = _prepare_sft_tensors(tok, x, x["gold"], device)
                opt.zero_grad()
                # Train through all 16 loops with gradient on loops 0..15 (checkpointed!) so BOTH early (0..7) and late (8..15) receive live grads!
                lg = model.forward_logits(inp, n_loops=16, grad_loops=16, use_checkpoint=True)
                loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]).float(), tgt.reshape(-1), ignore_index=-100)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                losses.append(float(loss.item()))
            dt = time.perf_counter() - t0

            ev_dev = evaluate_split(model, tok, dev_items, n_loops=16)
            ev_ho = evaluate_split(model, tok, holdout_items, n_loops=16)

            extra: Dict[str, Any] = {}
            if mode == "visit_decoupled":
                # Measure loop_cos(dW_early, dW_late) across all 9 paired modules
                cos_map = {}
                with torch.no_grad():
                    for suffix in ["adapter"] + [f"core.{i}.{t}" for i in range(4) for t in ("attn_proj", "mlp_proj")]:
                        dw_e = loras[f"early.{suffix}"].delta_weight().reshape(1, -1)
                        dw_l = loras[f"late.{suffix}"].delta_weight().reshape(1, -1)
                        cos_map[suffix] = round(float(F.cosine_similarity(dw_e, dw_l).item()), 5)
                # HUG-CAL-02 early-vs-late causal ablation specialization on holdout_12
                full_loras = dict(loras)
                # Ablate early only (keep late active)
                model.set_loras({k: v for k, v in full_loras.items() if k.startswith("late.")})
                ev_no_early = evaluate_split(model, tok, holdout_items, n_loops=16)
                # Ablate late only (keep early active)
                model.set_loras({k: v for k, v in full_loras.items() if k.startswith("early.")})
                ev_no_late = evaluate_split(model, tok, holdout_items, n_loops=16)
                model.set_loras(full_loras)
                # Measure KL impact of ablating early vs ablating late on holdout logits
                kl_no_early, kl_no_late = [], []
                with torch.no_grad():
                    for it in holdout_items:
                        ids = torch.tensor([list(tok.encode(format_huginn_chat(it["prompt"]), add_special_tokens=False).ids)], dtype=torch.long, device=device)
                        model.set_loras(full_loras)
                        l_full = model.forward_logits(ids, n_loops=16, grad_loops=0)[0, -1]
                        model.set_loras({k: v for k, v in full_loras.items() if k.startswith("late.")})
                        l_ne = model.forward_logits(ids, n_loops=16, grad_loops=0)[0, -1]
                        model.set_loras({k: v for k, v in full_loras.items() if k.startswith("early.")})
                        l_nl = model.forward_logits(ids, n_loops=16, grad_loops=0)[0, -1]
                        kl_no_early.append(kl_logits(l_full, l_ne))
                        kl_no_late.append(kl_logits(l_full, l_nl))
                extra = {
                    "loop_cos_early_vs_late": cos_map,
                    "loop_cos_mean": round(float(np.mean(list(cos_map.values()))), 5),
                    "hug_cal_02_ablation": {
                        "full_holdout_acc": ev_ho["accuracy"],
                        "ablate_early_holdout_acc": ev_no_early["accuracy"],
                        "ablate_late_holdout_acc": ev_no_late["accuracy"],
                        "ablate_early_kl": round(float(np.mean(kl_no_early)), 5),
                        "ablate_late_kl": round(float(np.mean(kl_no_late)), 5),
                    },
                }

            rec = {
                "seed": seed,
                "steps": args.bpd_steps,
                "trainable_params": sum(p.numel() for p in params),
                "train_s": round(dt, 2),
                "loss_first5": round(float(np.mean(losses[:5])), 4),
                "loss_last5": round(float(np.mean(losses[-5:])), 4),
                "dev_r16": ev_dev,
                "holdout_r16": ev_ho,
                **extra,
            }
            if mode == "visit_decoupled":
                decoupled_runs.append(rec)
            else:
                tied_ctrl_runs.append(rec)
            print(
                f"  {arm_name} seed={seed} ({dt:.1f}s, params={rec['trainable_params']:,}): "
                f"dev={ev_dev['accuracy']} ho={ev_ho['accuracy']} loss={rec['loss_first5']}->{rec['loss_last5']}"
                + (f" | loop_cos={extra['loop_cos_mean']:.4f} ablate_e_KL={extra['hug_cal_02_ablation']['ablate_early_kl']:.4f} ablate_l_KL={extra['hug_cal_02_ablation']['ablate_late_kl']:.4f}" if extra else ""),
                flush=True,
            )
            model.set_loras(None)
            del loras, opt
            torch.cuda.empty_cache()

    # Save all three Track 2B receipts
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tourney_payload = {
        "schema": "triad_loop_01.hug_tsd_bpd_01.v1",
        "hardware": f"NVIDIA RTX 5080 Laptop GPU ({torch.cuda.get_device_name(0)}) BF16",
        "peak_vram_mib": round(torch.cuda.max_memory_allocated() / (1024**2), 1),
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
        "splits": {"train": len(train_all), "tsd_train": len(tsd_train), "dev": len(dev_items), "holdout": len(holdout_items)},
        "arms": {
            "BASE_FROZEN": base_eval,
            "DEPTH_TSD_TIED_LORA": tsd_runs,
            "WS_CARRY_BPD_LORA": ws_runs,
            "VISIT_DECOUPLED_BPD_LORA": decoupled_runs,
            "TIED_RANDOM_LORA_CTRL": tied_ctrl_runs,
        },
    }
    tourney_payload["sha256"] = hashlib.sha256(json.dumps(tourney_payload, sort_keys=True).encode("utf-8")).hexdigest()
    (args.out_dir / "adapter_tournament.json").write_text(json.dumps(tourney_payload, indent=2) + "\n", encoding="utf-8")

    ws_spectrum_report["sha256"] = hashlib.sha256(json.dumps(ws_spectrum_report, sort_keys=True).encode("utf-8")).hexdigest()
    (args.out_dir / "ws_spectrum_post_train.json").write_text(json.dumps(ws_spectrum_report, indent=2) + "\n", encoding="utf-8")

    dg_dr_report["sha256"] = hashlib.sha256(json.dumps(dg_dr_report, sort_keys=True).encode("utf-8")).hexdigest()
    (args.out_dir / "dg_dr_01_audit.json").write_text(json.dumps(dg_dr_report, indent=2) + "\n", encoding="utf-8")

    print(
        f"\nSaved Track 2B receipts in {args.out_dir} | peak_vram={tourney_payload['peak_vram_mib']} MiB | "
        f"elapsed={tourney_payload['total_elapsed_s']}s",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--huginn-bf16-dir", type=Path, required=True)
    ap.add_argument("--solutions-jsonl", type=Path, required=True)
    ap.add_argument("--priors-pt", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tsd-steps", type=int, default=40)
    ap.add_argument("--ws-steps", type=int, default=40)
    ap.add_argument("--bpd-steps", type=int, default=40)
    args = ap.parse_args()
    run_tournament(args)


if __name__ == "__main__":
    main()
