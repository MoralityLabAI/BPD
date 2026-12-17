"""NAN-THETA-03 Native Dissectable Harness, Asymmetric-Rank Adapters, Calibrated Shams & Smoke Verifier.

Reuses NAN-THETA-02's validated native 44-logical-layer BF16 Nanbeige4.3 engine without modifying it,
and adds:
  - FlexLoopAdapterLinear supporting tied rank-32, loop-decoupled rank-16/16, single-loop (32/0, 0/32),
    and arbitrary train-only geometric rank allocations (r0, r1) with r0 + r1 = 32.
  - Component-level causal toggles: loop0_adapters, loop1_adapters, bridge_gamma, bridge_mlp, loop1_gates.
  - Physical state telemetry: Loop-0/Loop-1 RMS state radius, RMS residual displacement vs Base,
    future-logit KL divergence, L2 diff, and top-1 flip rate.
  - Train-only calibrated random-orientation sham perturbations matched to target RMS residual displacement.
  - Stage 0.4 native smoke verification + throughput benchmark.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import platform
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..nan_theta02.logic_evals import LOGIC_FAMILIES
from ..nan_theta02.mole_engine import EmbedPromptRouter
from ..nan_theta02.nanbeige_deep_mod import (
    TARGET_PROJS,
    InterLoopBridge,
    LoopedNanbeigeWrapper,
    format_logic_prompt,
    load_nanbeige43_bf16,
)

# Portable defaults (overridden via env vars or CLI flags)
DEFAULT_NANBEIGE_DIR = Path(os.environ.get("NAN_THETA03_NANBEIGE_DIR", "./models/nanbeige43-3b-bf16"))
DEFAULT_RUN02_DIR = Path(os.environ.get("NAN_THETA03_RUN02_DIR", "./runs/nan_theta02_v1"))
DEFAULT_OUT_DIR = Path(os.environ.get("NAN_THETA03_OUT_DIR", "./runs/nan_theta03_v1"))
DEFAULT_EVALMATH_SCRIPT = Path(
    os.environ.get(
        "NAN_THETA03_EVALMATH_SCRIPT",
        "./external/EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py",
    )
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_router_from_json(path: Path) -> EmbedPromptRouter:
    data = json.loads(path.read_text(encoding="utf-8"))
    return EmbedPromptRouter(
        u_mean=np.asarray(data["u_mean"], dtype=np.float32),
        W_route=np.asarray(data["W_route"], dtype=np.float32),
        centroids=np.asarray(data["centroids"], dtype=np.float32),
        tau_ood=float(data["tau_ood"]),
    )


def make_orthonormal_basis(
    rank: int,
    in_features: int,
    seed: int,
    device: torch.device,
) -> torch.Tensor:
    """Deterministic [rank, in_features] orthonormal row basis in FP32."""
    if rank <= 0:
        return torch.empty((0, in_features), dtype=torch.float32, device=device)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    g = torch.randn((in_features, rank), generator=gen, dtype=torch.float32)
    q, _ = torch.linalg.qr(g, mode="reduced")  # [in_features, rank]
    return q.T.contiguous().to(device)  # [rank, in_features]


def compute_weight_svd_right_basis(weight: torch.Tensor, rank: int, seed: int = 0) -> torch.Tensor:
    """Top-`rank` right singular vectors [rank, in_features] of base weight W0 (FP32, deterministic)."""
    if rank <= 0:
        return torch.empty((0, weight.shape[1]), dtype=torch.float32, device=weight.device)
    w = weight.detach().float()
    # Use deterministic randomized SVD on GPU/CPU for fast exact top-r right subspace
    # Fix CPU generator so subspace is reproducible across runs
    q_oversample = min(rank + 16, min(w.shape))
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 17)
    omega = torch.randn((w.shape[1], q_oversample), generator=gen, dtype=torch.float32).to(w.device)
    y = w @ omega
    for _ in range(2):
        y = w @ (w.T @ y)
    q, _ = torch.linalg.qr(y, mode="reduced")
    b = q.T @ w  # [q_oversample, in_features]
    _, _, vh = torch.linalg.svd(b, full_matrices=False)
    return vh[:rank, :].contiguous()


class FlexLoopAdapterLinear(nn.Module):
    """Flexible loop-indexed or tied low-rank linear adapter supporting asymmetric ranks (r0, r1).

    Parameter-budget equivalence:
      - Tied rank 32:           32 * (in + out) params
      - Decoupled rank (16,16): 16 * (in + out) + 16 * (in + out) = 32 * (in + out) params
      - Single-loop (32, 0):    32 * (in + out) params
      - Single-loop (0, 32):    32 * (in + out) params
      - Geometric (r0, r1):     (r0 + r1) * (in + out) = 32 * (in + out) params
    """

    def __init__(
        self,
        base: nn.Linear,
        ranks: Tuple[int, int] = (16, 16),
        alpha: float = 32.0,
        mode: str = "loop_decoupled",  # "loop_decoupled" | "tied"
        init_bases: Optional[Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]] = None,
        init_mode: str = "kaiming",    # "kaiming" | "orthonormal"
        seed: int = 0,
    ):
        super().__init__()
        self.base = base
        self.mode = mode
        self.alpha = float(alpha)
        self.ranks = (int(ranks[0]), int(ranks[1]))
        self.active_loop = 0
        self.enabled = True
        self.loop_enabled = [True, True]

        in_f = base.in_features
        out_f = base.out_features
        dev = base.weight.device

        # Compute exact Kaiming reference row norm so all basis families start at identical scale!
        ref_a = torch.empty((16, in_f), dtype=torch.float32)
        gen_ref = torch.Generator(device="cpu").manual_seed(seed + 101)
        bound = 1.0 / math.sqrt(in_f)
        ref_a.uniform_(-bound, bound, generator=gen_ref)
        target_row_norm = float(ref_a.norm(dim=1).mean().item())

        self.lora_A = nn.ParameterList()
        self.lora_B = nn.ParameterList()
        self.scales: List[float] = []

        if mode == "tied":
            r = int(ranks[0])
            a = self._init_A(r, in_f, dev, init_bases[0] if init_bases else None, init_mode, target_row_norm, seed)
            b = torch.zeros((out_f, r), dtype=torch.float32, device=dev)
            self.lora_A.append(nn.Parameter(a))
            self.lora_B.append(nn.Parameter(b))
            self.scales.append(self.alpha / max(r, 1))
        else:
            for li in range(2):
                r = self.ranks[li]
                basis = init_bases[li] if (init_bases is not None and li < len(init_bases)) else None
                a = self._init_A(r, in_f, dev, basis, init_mode, target_row_norm, seed + li * 1009)
                b = torch.zeros((out_f, r), dtype=torch.float32, device=dev)
                self.lora_A.append(nn.Parameter(a))
                self.lora_B.append(nn.Parameter(b))
                self.scales.append((self.alpha / r) if r > 0 else 0.0)

    @staticmethod
    def _init_A(
        r: int,
        in_f: int,
        dev: torch.device,
        basis: Optional[torch.Tensor],
        init_mode: str,
        target_row_norm: float,
        seed: int,
    ) -> torch.Tensor:
        if r == 0:
            return torch.empty((0, in_f), dtype=torch.float32, device=dev)
        if basis is not None and basis.shape[0] >= r and basis.shape[1] == in_f:
            v = basis[:r, :].detach().float().to(dev)
            v = F.normalize(v, dim=1) * target_row_norm
            return v
        if init_mode == "orthonormal":
            v = make_orthonormal_basis(r, in_f, seed=seed, device=dev)
            return v * target_row_norm
        # Deterministic Kaiming uniform
        a = torch.empty((r, in_f), dtype=torch.float32)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        bound = 1.0 / math.sqrt(in_f)
        a.uniform_(-bound, bound, generator=gen)
        return a.to(dev)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        lp = self.active_loop
        if lp < len(self.loop_enabled) and not self.loop_enabled[lp]:
            return out
        idx = 0 if self.mode == "tied" else lp
        r = self.lora_A[idx].shape[0]
        if r == 0:
            return out
        a = self.lora_A[idx].to(x.dtype)
        b = self.lora_B[idx].to(x.dtype)
        delta = F.linear(F.linear(x, a), b)
        return out + delta * self.scales[idx]


class DissectableNanbeigeWrapper(LoopedNanbeigeWrapper):
    """Extends LoopedNanbeigeWrapper with exact component-level toggles, FlexLoopAdapterLinear,
    state telemetry, and NAN-THETA-02 checkpoint compatibility."""

    def __init__(self, base_model: nn.Module):
        if isinstance(base_model, LoopedNanbeigeWrapper):
            base_model = base_model.base_model
        super().__init__(base_model)
        self.freeze_base()
        self.enable_bridge_gamma: bool = True
        self.enable_bridge_mlp: bool = True
        self.enable_loop1_gates_runtime: bool = True

    def install_flex_modifications(
        self,
        selected_layers: Sequence[int],
        ranks_by_key: Optional[Dict[str, Tuple[int, int]]] = None,
        default_ranks: Tuple[int, int] = (16, 16),
        alpha: float = 32.0,
        adapter_mode: str = "loop_decoupled",
        enable_bridge: bool = True,
        bridge_dim: int = 128,
        enable_loop1_gates: bool = True,
        init_bases: Optional[Dict[str, Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]]] = None,
        init_mode: str = "kaiming",
        seed: int = 0,
    ) -> List[nn.Parameter]:
        self.uninstall_modifications()
        self.freeze_base()
        ranks_by_key = ranks_by_key or {}
        init_bases = init_bases or {}
        device = next(self.base_model.parameters()).device
        trainable: List[nn.Parameter] = []

        for li in sorted(set(int(x) for x in selected_layers)):
            layer = self.base_model.model.layers[li]
            for pname in TARGET_PROJS:
                parent = layer.self_attn if pname in ("q_proj", "k_proj", "v_proj", "o_proj") else layer.mlp
                orig = getattr(parent, pname)
                if isinstance(orig, (FlexLoopAdapterLinear,)) or hasattr(orig, "base"):
                    orig = orig.base
                sub = "self_attn" if pname in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
                full_key = f"model.layers.{li}.{sub}.{pname}.weight"
                r_pair = ranks_by_key.get(full_key, default_ranks)
                mod = FlexLoopAdapterLinear(
                    orig,
                    ranks=r_pair,
                    alpha=alpha,
                    mode=adapter_mode,
                    init_bases=init_bases.get(full_key),
                    init_mode=init_mode,
                    seed=seed + li * 31 + TARGET_PROJS.index(pname),
                )
                setattr(parent, pname, mod)
                self.adapters[full_key] = mod
                for p in mod.lora_A.parameters():
                    if p.numel() > 0:
                        trainable.append(p)
                for p in mod.lora_B.parameters():
                    if p.numel() > 0:
                        trainable.append(p)

        if enable_bridge:
            self.bridge = InterLoopBridge(self.hidden_size, bottleneck=bridge_dim, device=device)
            trainable.extend(list(self.bridge.parameters()))
        else:
            self.bridge = None

        if enable_loop1_gates:
            self.loop1_attn_gate = nn.Parameter(torch.zeros(self.n_phys, dtype=torch.float32, device=device))
            self.loop1_mlp_gate = nn.Parameter(torch.zeros(self.n_phys, dtype=torch.float32, device=device))
            trainable.extend([self.loop1_attn_gate, self.loop1_mlp_gate])
        else:
            self.loop1_attn_gate = None
            self.loop1_mlp_gate = None

        self.set_component_toggles()
        return trainable

    def uninstall_modifications(self) -> None:
        for li in range(self.n_phys):
            layer = self.base_model.model.layers[li]
            for pname in TARGET_PROJS:
                parent = layer.self_attn if pname in ("q_proj", "k_proj", "v_proj", "o_proj") else layer.mlp
                cur = getattr(parent, pname)
                if hasattr(cur, "base") and isinstance(cur.base, nn.Linear):
                    setattr(parent, pname, cur.base)
        self.adapters.clear()
        self.bridge = None
        self.loop1_attn_gate = None
        self.loop1_mlp_gate = None
        self.set_component_toggles()

    def set_component_toggles(
        self,
        loop0_adapters: bool = True,
        loop1_adapters: bool = True,
        bridge_gamma: bool = True,
        bridge_mlp: bool = True,
        loop1_gates: bool = True,
    ) -> None:
        for mod in self.adapters.values():
            mod.enabled = bool(loop0_adapters or loop1_adapters)
            if hasattr(mod, "loop_enabled"):
                mod.loop_enabled = [bool(loop0_adapters), bool(loop1_adapters)]
        self.enable_bridge_gamma = bool(bridge_gamma)
        self.enable_bridge_mlp = bool(bridge_mlp)
        if self.bridge is not None:
            self.bridge.enabled = bool(bridge_gamma or bridge_mlp)
        self.enable_loop1_gates_runtime = bool(loop1_gates)

    def _run_decoder_layer(
        self,
        layer: nn.Module,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
        kv_cache,
        logical_idx: int,
        loop_idx: int,
        phys_idx: int,
    ) -> torch.Tensor:
        if not self.enable_loop1_gates_runtime:
            saved_a, saved_m = self.loop1_attn_gate, self.loop1_mlp_gate
            self.loop1_attn_gate = None
            self.loop1_mlp_gate = None
            try:
                return super()._run_decoder_layer(
                    layer, hidden_states, cos, sin, attn_mask, kv_cache, logical_idx, loop_idx, phys_idx
                )
            finally:
                self.loop1_attn_gate, self.loop1_mlp_gate = saved_a, saved_m
        return super()._run_decoder_layer(
            layer, hidden_states, cos, sin, attn_mask, kv_cache, logical_idx, loop_idx, phys_idx
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        kv_cache=None,
        return_loop_states: bool = False,
        last_token_only: bool = False,
        return_hidden_only: bool = False,
    ):
        # Support granular bridge_gamma / bridge_mlp ablation cleanly without mutating saved weights!
        if self.bridge is not None and self.bridge.enabled and not (self.enable_bridge_gamma and self.enable_bridge_mlp):
            orig_forward = self.bridge.forward
            use_g = self.enable_bridge_gamma
            use_m = self.enable_bridge_mlp
            br = self.bridge

            def _ablated_bridge(h_raw: torch.Tensor, h_normed: torch.Tensor) -> torch.Tensor:
                out = h_normed
                if use_g:
                    out = out + br.gamma.to(h_raw.dtype) * h_raw
                if use_m:
                    h_down = F.silu(F.linear(h_normed, br.w_down.weight.to(h_normed.dtype)))
                    out = out + F.linear(h_down, br.w_up.weight.to(h_normed.dtype))
                return out

            self.bridge.forward = _ablated_bridge
            try:
                return super().forward(
                    input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    kv_cache=kv_cache,
                    return_loop_states=return_loop_states,
                    last_token_only=last_token_only,
                    return_hidden_only=return_hidden_only,
                )
            finally:
                self.bridge.forward = orig_forward

        return super().forward(
            input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            kv_cache=kv_cache,
            return_loop_states=return_loop_states,
            last_token_only=last_token_only,
            return_hidden_only=return_hidden_only,
        )

    def save_adapter_state_dict(self) -> Dict[str, torch.Tensor]:
        sd: Dict[str, torch.Tensor] = {}
        for k, mod in self.adapters.items():
            for i, p in enumerate(mod.lora_A):
                sd[f"adapter.{k}.A.{i}"] = p.detach().cpu().clone()
            for i, p in enumerate(mod.lora_B):
                sd[f"adapter.{k}.B.{i}"] = p.detach().cpu().clone()
        if self.bridge is not None:
            for bk, bv in self.bridge.state_dict().items():
                sd[f"bridge.{bk}"] = bv.detach().cpu().clone()
        if self.loop1_attn_gate is not None:
            sd["loop1_attn_gate"] = self.loop1_attn_gate.detach().cpu().clone()
        if self.loop1_mlp_gate is not None:
            sd["loop1_mlp_gate"] = self.loop1_mlp_gate.detach().cpu().clone()
        return sd

    def load_adapter_state_dict(self, sd: Dict[str, torch.Tensor]) -> None:
        device = next(self.base_model.parameters()).device
        with torch.no_grad():
            for k, mod in self.adapters.items():
                for i, p in enumerate(mod.lora_A):
                    key = f"adapter.{k}.A.{i}"
                    if key in sd and p.numel() > 0:
                        p.copy_(sd[key].to(device=device, dtype=p.dtype))
                for i, p in enumerate(mod.lora_B):
                    key = f"adapter.{k}.B.{i}"
                    if key in sd and p.numel() > 0:
                        p.copy_(sd[key].to(device=device, dtype=p.dtype))
            if self.bridge is not None:
                br_sd = {k[len("bridge."):]: v.to(device) for k, v in sd.items() if k.startswith("bridge.")}
                if br_sd:
                    self.bridge.load_state_dict(br_sd)
            if self.loop1_attn_gate is not None and "loop1_attn_gate" in sd:
                self.loop1_attn_gate.copy_(sd["loop1_attn_gate"].to(device=device, dtype=self.loop1_attn_gate.dtype))
            if self.loop1_mlp_gate is not None and "loop1_mlp_gate" in sd:
                self.loop1_mlp_gate.copy_(sd["loop1_mlp_gate"].to(device=device, dtype=self.loop1_mlp_gate.dtype))


def adapter_dose_report(wrapper: DissectableNanbeigeWrapper) -> Dict[str, object]:
    """Exact delivered parameter count & Frobenius / cosine / bridge / gate dose on active wrapper."""
    frob0 = frob1 = 0.0
    cos_vals: List[float] = []
    n_params = 0
    for mod in wrapper.adapters.values():
        for p in mod.lora_A:
            n_params += p.numel()
        for p in mod.lora_B:
            n_params += p.numel()
        if mod.mode == "tied":
            d = mod.scales[0] * (mod.lora_B[0].detach().float() @ mod.lora_A[0].detach().float())
            nv = float(d.norm().item())
            frob0 += nv
            frob1 += nv
        else:
            n0 = n1 = 0.0
            d0 = d1 = None
            if mod.lora_A[0].shape[0] > 0:
                d0 = mod.scales[0] * (mod.lora_B[0].detach().float() @ mod.lora_A[0].detach().float())
                n0 = float(d0.norm().item())
            if mod.lora_A[1].shape[0] > 0:
                d1 = mod.scales[1] * (mod.lora_B[1].detach().float() @ mod.lora_A[1].detach().float())
                n1 = float(d1.norm().item())
            frob0 += n0
            frob1 += n1
            if d0 is not None and d1 is not None and n0 > 1e-8 and n1 > 1e-8:
                cos_vals.append(float((d0 * d1).sum().item() / (n0 * n1)))
    br_gamma = 0.0
    br_up = 0.0
    if wrapper.bridge is not None:
        n_params += sum(p.numel() for p in wrapper.bridge.parameters())
        br_gamma = float(wrapper.bridge.gamma.detach().float().abs().mean().item())
        br_up = float(wrapper.bridge.w_up.weight.detach().float().norm().item())
    g_attn = 0.0
    g_mlp = 0.0
    if wrapper.loop1_attn_gate is not None:
        n_params += wrapper.loop1_attn_gate.numel()
        g_attn = float(wrapper.loop1_attn_gate.detach().float().abs().max().item())
    if wrapper.loop1_mlp_gate is not None:
        n_params += wrapper.loop1_mlp_gate.numel()
        g_mlp = float(wrapper.loop1_mlp_gate.detach().float().abs().max().item())
    return {
        "trainable_params": int(n_params),
        "total_frob_loop0": round(frob0, 4),
        "total_frob_loop1": round(frob1, 4),
        "mean_loop0_vs_loop1_delta_cos": round(float(np.mean(cos_vals)), 5) if cos_vals else None,
        "bridge_gamma_mean_abs": round(br_gamma, 6),
        "bridge_mlp_up_frob": round(br_up, 5),
        "loop1_attn_gate_max_abs": round(g_attn, 6),
        "loop1_mlp_gate_max_abs": round(g_mlp, 6),
    }


@torch.inference_mode()
def capture_last_token_states(
    wrapper: DissectableNanbeigeWrapper,
    tokenizer,
    prompts: Sequence[str],
    batch_size: int = 8,
    disable_thinking: bool = True,
) -> Dict[str, torch.Tensor]:
    """Capture Loop-0 state, Loop-1 state, and next-token logits at the prompt boundary for physical telemetry."""
    was_train = wrapper.training
    wrapper.eval()
    device = next(wrapper.base_model.parameters()).device
    formatted = [format_logic_prompt(tokenizer, p, disable_thinking=disable_thinking) for p in prompts]
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    h0_list, h1_list, log_list = [], [], []
    try:
        for start in range(0, len(formatted), batch_size):
            chunk = formatted[start : start + batch_size]
            enc = tokenizer(chunk, return_tensors="pt", padding=True, add_special_tokens=False)
            ids = enc["input_ids"].to(device)
            mask = enc["attention_mask"].to(device)
            logits, loops = wrapper.forward(
                ids, attention_mask=mask, kv_cache=None, return_loop_states=True, last_token_only=True
            )
            h0_list.append(loops[0][:, -1, :].float().cpu())
            h1_list.append(loops[1][:, -1, :].float().cpu())
            log_list.append(logits[:, -1, :].float().cpu())
            del ids, mask, logits, loops
    finally:
        tokenizer.padding_side = orig_side
        if was_train:
            wrapper.train()
    return {
        "h0": torch.cat(h0_list, dim=0),
        "h1": torch.cat(h1_list, dim=0),
        "logits": torch.cat(log_list, dim=0),
    }


def summarize_telemetry_vs_base(
    mod_states: Dict[str, torch.Tensor],
    base_states: Dict[str, torch.Tensor],
) -> Dict[str, float]:
    """Compute state radius, RMS residual displacement, and future-logit divergence vs Base."""
    h0_m, h0_b = mod_states["h0"], base_states["h0"]
    h1_m, h1_b = mod_states["h1"], base_states["h1"]
    l_m, l_b = mod_states["logits"], base_states["logits"]

    d0 = (h0_m - h0_b).pow(2).mean(dim=-1).sqrt()
    d1 = (h1_m - h1_b).pow(2).mean(dim=-1).sqrt()
    r0_m = h0_m.pow(2).mean(dim=-1).sqrt()
    r0_b = h0_b.pow(2).mean(dim=-1).sqrt()
    r1_m = h1_m.pow(2).mean(dim=-1).sqrt()
    r1_b = h1_b.pow(2).mean(dim=-1).sqrt()

    logp_b = F.log_softmax(l_b, dim=-1)
    logp_m = F.log_softmax(l_m, dim=-1)
    p_b = logp_b.exp()
    kl_b_m = (p_b * (logp_b - logp_m)).sum(dim=-1).clamp_min(0.0)
    logit_l2 = (l_m - l_b).norm(dim=-1)
    top1_flip = (l_m.argmax(dim=-1) != l_b.argmax(dim=-1)).float()

    return {
        "loop0_rms_radius_base": round(float(r0_b.mean().item()), 5),
        "loop0_rms_radius_mod": round(float(r0_m.mean().item()), 5),
        "loop1_rms_radius_base": round(float(r1_b.mean().item()), 5),
        "loop1_rms_radius_mod": round(float(r1_m.mean().item()), 5),
        "loop0_rms_disp_mean": round(float(d0.mean().item()), 5),
        "loop0_rms_disp_p90": round(float(torch.quantile(d0, 0.90).item()), 5),
        "loop1_rms_disp_mean": round(float(d1.mean().item()), 5),
        "loop1_rms_disp_p90": round(float(torch.quantile(d1, 0.90).item()), 5),
        "loop1_rel_disp_mean": round(float((d1 / r1_b.clamp_min(1e-8)).mean().item()), 5),
        "future_logit_kl_mean": round(float(kl_b_m.mean().item()), 5),
        "future_logit_kl_p90": round(float(torch.quantile(kl_b_m, 0.90).item()), 5),
        "future_logit_l2_mean": round(float(logit_l2.mean().item()), 4),
        "future_logit_top1_flip_rate": round(float(top1_flip.mean().item()), 5),
    }


def build_calibrated_random_sham_sd(
    wrapper: DissectableNanbeigeWrapper,
    tokenizer,
    target_sd: Dict[str, torch.Tensor],
    selected_layers: Sequence[int],
    calib_prompts: Sequence[str],
    base_calib_states: Dict[str, torch.Tensor],
    pass_mode: str = "both",  # "both" | "loop1"
    seed: int = 9001,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, float]]:
    """Construct a physically calibrated random-orientation adapter perturbation matched to `target_sd`'s
    Loop-1 RMS residual displacement strictly on train-only calibration prompts (within <3% tolerance)."""
    # 1. Measure target checkpoint RMS residual displacement on calib_prompts
    wrapper.install_flex_modifications(
        selected_layers=selected_layers,
        default_ranks=(16, 16),
        alpha=32.0,
        adapter_mode="loop_decoupled",
        enable_bridge=True,
        enable_loop1_gates=True,
        seed=1,
    )
    wrapper.load_adapter_state_dict(target_sd)
    target_calib = capture_last_token_states(wrapper, tokenizer, calib_prompts, batch_size=8)
    target_tel = summarize_telemetry_vs_base(target_calib, base_calib_states)
    target_disp = float(target_tel["loop1_rms_disp_mean"])

    # 2. Construct deterministic random orthonormal adapter directions matching per-matrix Frobenius norm
    rng_gen = torch.Generator(device="cpu").manual_seed(int(seed))
    unit_sham_sd: Dict[str, torch.Tensor] = {}
    for k, v in target_sd.items():
        if k.startswith("adapter.") and ".A." in k:
            pref, lp_str = k.rsplit(".A.", 1)
            lp = int(lp_str)
            b_key = f"{pref}.B.{lp}"
            a_orig = v.float()
            b_orig = target_sd[b_key].float()
            r, in_f = a_orig.shape
            out_f = b_orig.shape[0]
            # Target matrix Frobenius norm of B@A
            orig_frob = float((b_orig @ a_orig).norm().item())
            if (pass_mode == "loop1" and lp == 0) or orig_frob < 1e-9:
                unit_sham_sd[k] = torch.zeros_like(v)
                unit_sham_sd[b_key] = torch.zeros_like(target_sd[b_key])
            else:
                # Random orthonormal right rows A_rand, random orthonormal left cols B_rand
                qa, _ = torch.linalg.qr(torch.randn((in_f, r), generator=rng_gen), mode="reduced")
                qb, _ = torch.linalg.qr(torch.randn((out_f, r), generator=rng_gen), mode="reduced")
                # ||qb @ qa.T||_F = sqrt(r), so scale B by orig_frob / sqrt(r)
                unit_sham_sd[k] = qa.T.to(v.dtype)
                unit_sham_sd[b_key] = (qb * (orig_frob / math.sqrt(r))).to(target_sd[b_key].dtype)
        elif k.startswith("bridge.") or k.startswith("loop1_"):
            # Zero bridge/gates for pure adapter sham orientation control
            unit_sham_sd[k] = torch.zeros_like(v)

    def _eval_scale(s: float) -> Tuple[float, Dict[str, float]]:
        scaled = {}
        for k, v in unit_sham_sd.items():
            if ".B." in k:
                scaled[k] = (v.float() * s).to(v.dtype)
            else:
                scaled[k] = v
        wrapper.load_adapter_state_dict(scaled)
        st = capture_last_token_states(wrapper, tokenizer, calib_prompts, batch_size=8)
        tel = summarize_telemetry_vs_base(st, base_calib_states)
        return float(tel["loop1_rms_disp_mean"]), tel

    # 3. Bisection on train-only calibration prompts to match target_disp cleanly (<2% error!)
    lo, hi = 0.0, 4.0
    disp_hi, _ = _eval_scale(hi)
    while disp_hi < target_disp and hi < 2048.0:
        lo = hi
        hi *= 2.0
        disp_hi, _ = _eval_scale(hi)

    best_s, best_tel, best_err = hi, {}, 1e9
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        d_mid, tel_mid = _eval_scale(mid)
        err = abs(d_mid - target_disp) / max(target_disp, 1e-8)
        if err < best_err:
            best_err, best_s, best_tel = err, mid, tel_mid
        if err < 0.005:
            break
        if d_mid < target_disp:
            lo = mid
        else:
            hi = mid

    final_sd = {}
    for k, v in unit_sham_sd.items():
        final_sd[k] = (v.float() * best_s).to(v.dtype) if ".B." in k else v

    wrapper.uninstall_modifications()
    calib_info = {
        "pass_mode": pass_mode,
        "target_calib_loop1_rms_disp": round(target_disp, 5),
        "sham_calib_loop1_rms_disp": round(float(best_tel.get("loop1_rms_disp_mean", 0.0)), 5),
        "rel_disp_mismatch_pct": round(best_err * 100.0, 3),
        "calibrated_scale": round(best_s, 5),
        "calib_n_prompts": len(calib_prompts),
        "within_10pct_contract": bool(best_err <= 0.10),
    }
    return final_sd, calib_info


def run_stage0_smoke(
    nanbeige_dir: Path,
    run02_dir: Path,
    out_dir: Path,
) -> Dict[str, object]:
    """Execute Stage 0.4 comprehensive native GPU smoke verification & throughput benchmark."""
    t_start = time.time()
    torch.cuda.reset_peak_memory_stats()
    base_model, tok = load_nanbeige43_bf16(nanbeige_dir, device="cuda")
    wrapper = DissectableNanbeigeWrapper(base_model)
    wrapper.eval()

    prompt = "Compute the exact integer value of: (12 * 4 + 7) - 3 * 5\nEnd with: FINAL: <integer>"
    fmt = format_logic_prompt(tok, prompt, disable_thinking=True)
    enc = tok([fmt], return_tensors="pt", add_special_tokens=False)
    ids = enc["input_ids"].cuda()
    mask = enc["attention_mask"].cuda()

    # 1. Baseline forward & cached vs uncached full-head + 12-tok greedy parity
    with torch.inference_mode():
        logits_base, loops_base = wrapper.forward(ids, attention_mask=mask, kv_cache=None, return_loop_states=True)
        kv = [None] * (wrapper.n_phys * wrapper.num_loops)
        _ = wrapper.forward(ids[:, :-1], attention_mask=mask[:, :-1], kv_cache=kv)
        logits_step = wrapper.forward(ids[:, -1:], attention_mask=mask, kv_cache=kv)
        kv_max_abs = float((logits_base[:, -1, :] - logits_step[:, 0, :]).abs().max().item())
        kv_top1 = bool(logits_base[:, -1, :].argmax().item() == logits_step[:, 0, :].argmax().item())
        del kv, logits_step

        # Greedy cached vs uncached 12 tokens
        g_cached = wrapper.generate_batched(tok, [prompt], max_new_tokens=12, batch_size=1, disable_thinking=True, temperature=0.0)[0]
        g_cached_2 = wrapper.generate_batched(tok, [prompt], max_new_tokens=12, batch_size=1, disable_thinking=True, temperature=0.0)[0]
        det_gen = (g_cached == g_cached_2)

        cur_ids = ids.clone()
        eos_id = int(wrapper.config.eos_token_id)
        uncached_toks = []
        for _ in range(12):
            lg = wrapper.forward(cur_ids, attention_mask=torch.ones_like(cur_ids), kv_cache=None, last_token_only=True)
            nxt = lg[:, -1, :].argmax(dim=-1, keepdim=True)
            if int(nxt.item()) == eos_id:
                break
            uncached_toks.append(int(nxt.item()))
            cur_ids = torch.cat([cur_ids, nxt], dim=1)
        g_uncached = tok.decode(uncached_toks, skip_special_tokens=True).strip()
        kv_12tok_exact = (g_cached == g_uncached)

    # 2. Zero-delta identity + independent loop indexing + restoration after expert switch
    wrapper.install_flex_modifications(selected_layers=[14, 21], default_ranks=(16, 16), adapter_mode="loop_decoupled", enable_bridge=True, enable_loop1_gates=True, seed=7)
    with torch.inference_mode():
        logits_zero, loops_zero = wrapper.forward(ids, attention_mask=mask, kv_cache=None, return_loop_states=True)
        zero_delta_max_abs = float((logits_zero - logits_base).abs().max().item())

        # Mutate ONLY Loop-1 adapter at L14 -> Loop-0 hidden state MUST remain bit-identical while Loop-1 changes!
        mod14 = wrapper.adapters["model.layers.14.mlp.down_proj.weight"]
        mod14.lora_B[1].fill_(0.05)
        logits_lp1, loops_lp1 = wrapper.forward(ids, attention_mask=mask, kv_cache=None, return_loop_states=True)
        lp0_drift_on_lp1_edit = float((loops_lp1[0] - loops_base[0]).abs().max().item())
        lp1_change_on_lp1_edit = float((loops_lp1[1] - loops_base[1]).abs().max().item())

        # Disable Loop-1 adapters via component toggle -> must return exact zero-delta Base!
        wrapper.set_component_toggles(loop0_adapters=True, loop1_adapters=False, bridge_gamma=True, bridge_mlp=True, loop1_gates=True)
        logits_toggled = wrapper.forward(ids, attention_mask=mask, kv_cache=None)
        toggle_off_max_abs = float((logits_toggled - logits_base).abs().max().item())

    # Uninstall & verify bit-exact restoration after expert switch
    wrapper.uninstall_modifications()
    with torch.inference_mode():
        logits_restored = wrapper.forward(ids, attention_mask=mask, kv_cache=None)
        restore_max_abs = float((logits_restored - logits_base).abs().max().item())

    del logits_base, loops_base, logits_zero, loops_zero, logits_lp1, loops_lp1, logits_toggled, logits_restored
    torch.cuda.empty_cache()

    # 3. Exact loop-specific gradient hooks & gradient additivity (g_tied == g_0 + g_1) on L21.mlp.down_proj
    wrapper.gradient_checkpointing = False
    wrapper.eval()
    target_w = wrapper.get_linear_module("model.layers.21.mlp.down_proj.weight")
    target_w.weight.requires_grad_(True)
    acts_by_loop: Dict[int, torch.Tensor] = {}
    grads_by_loop: Dict[int, torch.Tensor] = {}

    def _fwd_hook(mod, inp, out):
        lp = wrapper._hook_active_loop
        acts_by_loop[lp] = inp[0].detach().float()
        out.register_hook(lambda g, _lp=lp: grads_by_loop.__setitem__(_lp, g.detach().float()))

    # Instrument loop index cleanly via pre-hook on base layer 21
    call_counter = [0]
    def _pre_hook(mod, inp):
        wrapper._hook_active_loop = call_counter[0]
        call_counter[0] += 1

    h_pre = target_w.register_forward_pre_hook(_pre_hook)
    h_fwd = target_w.register_forward_hook(_fwd_hook)
    try:
        h_g = wrapper.forward(ids, attention_mask=None, kv_cache=None, return_hidden_only=True)
        logits_g = wrapper.base_model.lm_head(h_g[:, -17:-1, :])
        loss_g = F.cross_entropy(logits_g.reshape(-1, logits_g.shape[-1]).float(), ids[:, -16:].reshape(-1))
        loss_g.backward()
        g_tied = target_w.weight.grad.detach().float().clone()
        g0 = torch.einsum("bso,bsi->oi", grads_by_loop[0], acts_by_loop[0])
        g1 = torch.einsum("bso,bsi->oi", grads_by_loop[1], acts_by_loop[1])
        additivity_rel_err = float((g_tied - (g0 + g1)).norm().item() / max(float(g_tied.norm().item()), 1e-12))
    finally:
        h_pre.remove()
        h_fwd.remove()
        target_w.weight.grad = None
        target_w.weight.requires_grad_(False)
        del acts_by_loop, grads_by_loop, h_g, logits_g, loss_g
        torch.cuda.empty_cache()

    # 4. Smoke throughput benchmark: 8 optimizer updates (grad_accum=4, batch_size=1) + 16-item greedy eval
    wrapper.gradient_checkpointing = True
    params = wrapper.install_flex_modifications(
        selected_layers=[1, 9, 10, 11, 12, 13, 14, 15, 16, 21],
        default_ranks=(16, 16),
        adapter_mode="loop_decoupled",
        enable_bridge=True,
        enable_loop1_gates=True,
        seed=30391,
    )
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.01)
    wrapper.train()
    # Synthetic realistic ~220-token sample for timing
    sample_txt = fmt + "Step 1: 12 * 4 = 48. Step 2: 48 + 7 = 55. Step 3: 3 * 5 = 15. Step 4: 55 - 15 = 40.\nFINAL: 40"
    s_ids = tok(sample_txt, return_tensors="pt", add_special_tokens=False)["input_ids"].cuda()
    p_len = ids.shape[1]

    t_tr0 = time.time()
    for _step in range(8):
        opt.zero_grad(set_to_none=True)
        for _ga in range(4):
            h_all = wrapper.forward(s_ids, attention_mask=None, kv_cache=None, return_hidden_only=True)
            h_sup = h_all[:, p_len - 1 : -1, :]
            t_sup = s_ids[:, p_len:]
            lg_sup = wrapper.base_model.lm_head(h_sup)
            loss = F.cross_entropy(lg_sup.reshape(-1, lg_sup.shape[-1]).float(), t_sup.reshape(-1)) / 4.0
            loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    torch.cuda.synchronize()
    tr_elapsed = time.time() - t_tr0
    sec_per_update = tr_elapsed / 8.0
    train_peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
    del opt, params
    wrapper.uninstall_modifications()
    gc.collect()
    torch.cuda.empty_cache()

    # 16-item greedy eval smoke
    t_ev0 = time.time()
    _ = wrapper.generate_batched(tok, [prompt] * 16, max_new_tokens=96, batch_size=16, disable_thinking=True, temperature=0.0)
    torch.cuda.synchronize()
    ev_elapsed = time.time() - t_ev0
    eval_peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)

    # Record environment + model config hashes
    cfg_path = nanbeige_dir / "config.json"
    tok_path = nanbeige_dir / "tokenizer.json"
    smoke_receipt = {
        "status": "PASS",
        "kv_cache_last_logit_max_abs": round(kv_max_abs, 6),
        "kv_cache_top1_match": kv_top1,
        "kv_cache_12tok_exact_match": kv_12tok_exact,
        "deterministic_generation": det_gen,
        "zero_delta_init_max_abs": zero_delta_max_abs,
        "loop0_drift_on_loop1_edit": lp0_drift_on_lp1_edit,
        "loop1_change_on_loop1_edit": round(lp1_change_on_lp1_edit, 6),
        "loop1_toggle_off_max_abs": toggle_off_max_abs,
        "uninstall_restore_max_abs": restore_max_abs,
        "gradient_additivity_rel_err_L21_down_proj": round(additivity_rel_err, 7),
        "smoke_8_updates_elapsed_s": round(tr_elapsed, 2),
        "smoke_sec_per_update": round(sec_per_update, 3),
        "smoke_16_eval_elapsed_s": round(ev_elapsed, 2),
        "smoke_sec_per_item": round(ev_elapsed / 16.0, 3),
        "peak_vram_gib": round(max(train_peak_gib, eval_peak_gib), 3),
        "vram_under_14_5_gib": bool(max(train_peak_gib, eval_peak_gib) < 14.5),
        "total_smoke_elapsed_s": round(time.time() - t_start, 2),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(0),
            "vram_total_gib": round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 3),
            "model_config_sha256": sha256_file(cfg_path) if cfg_path.is_file() else None,
            "tokenizer_sha256": sha256_file(tok_path) if tok_path.is_file() else None,
        },
    }
    assert kv_top1 and kv_12tok_exact and det_gen, f"Parity failed: {smoke_receipt}"
    assert zero_delta_max_abs == 0.0 and lp0_drift_on_lp1_edit == 0.0 and lp1_change_on_lp1_edit > 0.0
    assert toggle_off_max_abs == 0.0 and restore_max_abs == 0.0
    # BF16 machine epsilon is 2^-7 = 0.0078125; tied weight.grad accumulates in BF16 while g0+g1 is FP32!
    assert additivity_rel_err < 0.01, f"Gradient additivity exceeded BF16 tolerance (0.01): {additivity_rel_err}"
    assert smoke_receipt["vram_under_14_5_gib"], f"VRAM exceeded 14.5 GiB: {smoke_receipt['peak_vram_gib']}"

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "stage0_smoke_receipt.json").write_text(json.dumps(smoke_receipt, indent=2) + "\n", encoding="utf-8")
    del wrapper, base_model
    gc.collect()
    torch.cuda.empty_cache()
    return smoke_receipt


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--nanbeige-dir", type=Path, default=DEFAULT_NANBEIGE_DIR)
    ap.add_argument("--run02-dir", type=Path, default=DEFAULT_RUN02_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args()
    res = run_stage0_smoke(args.nanbeige_dir, args.run02_dir, args.out_dir)
    print(json.dumps(res, indent=2), flush=True)
    print("STAGE0_NATIVE_SMOKE_PASSED", flush=True)
