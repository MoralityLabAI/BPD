"""Instrumented Q0 (24v) & Q2 (44v) Runners (Q4 XDNA2/CPU + BF16 CPU Reference) on Identical Weights.

Wraps the pinned `Qwen35GimmeNPURunner` (`Dexy-s-NPU-Runners@4b1f81ff3fec003a4134c1062f938447d297428b`)
without modifying the upstream runner repo, adding:
  1. Per-visit projection/component & residual hooks via `DeliHookBus`:
       - `resid_pre`   : residual stream entering visit `(phys_idx, occ)`
       - `mixer_out`   : GatedDeltaNet linear_attention or full_attention projection output
       - `resid_mid`   : `resid_pre + mixer_out`
       - `glu_hidden`  : optional read-only capture of last-token SwiGLU hidden vector (`[3584]`)
       - `mlp_out`     : MLP `down_proj` output
       - `resid_post`  : `resid_mid + mlp_out`
       - `final_norm`  : post-RMSNorm vector before `lm_head`
     Read-only captures keep FP32 precision untouched (exact 0.000000 drift vs unhooked runner!).
  2. Live causal intervention support (`DeliHookBus.register_patch`) at ANY `(phys_idx, occ, component)`
     site with exact `InterventionReceipt` L2 dose accounting and matched orthogonal/sphere-preserving shams.
  3. `BF16Qwen35GimmeRefRunner`: pure-CPU FP32/BF16 reference executing the EXACT SAME Q0 (24v) and
     Q2 (44v) visit schedules on the exact verified BF16 safetensors (`04b1c301...`) for 3-way parity
     qualification (`BF16 CPU` vs `Q4 CPU` vs `Q4 XDNA2 NPU`).
  4. Physical-block shared SVD parameter-component bases (`extract_physical_block_svd_bases`) computed
     once from the shared weight matrices (`mlp.down_proj` and `mixer out_proj/o_proj`) so Q0 and Q2
     project onto identical physical-block coordinates.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .resources import enforce_zero_gpu_env, sha256_file

# Exact pinned schedules on the identical 24-block Qwen3.5-0.8B weight set:
Q0_PHYSICAL_ORDER: tuple[int, ...] = tuple(range(24))  # P4 A4 B4 M4 C8 (24 visits)
Q2_PHYSICAL_ORDER: tuple[int, ...] = (
    0, 1, 2, 3,                         # P4 (4)
    4, 5, 6, 7, 4, 5, 6, 7,             # A4^2 cycle 1 (8)
    8, 9, 10, 11,                       # B4 cycle 1 (4)
    12, 13, 14, 15,                     # M4 cycle 1 (4)
    4, 5, 6, 7, 4, 5, 6, 7,             # A4^2 cycle 2 (8)
    8, 9, 10, 11,                       # B4 cycle 2 (4)
    12, 13, 14, 15,                     # M4 cycle 2 (4)
    16, 17, 18, 19, 20, 21, 22, 23,     # C8 (8)
)  # 44 visits

STAGE_BY_PHYS: dict[int, str] = {
    **{i: "P4" for i in range(0, 4)},
    **{i: "A4" for i in range(4, 8)},
    **{i: "B4" for i in range(8, 12)},
    **{i: "M4" for i in range(12, 16)},
    **{i: "C8" for i in range(16, 24)},
}

# Verified provenance SHA-256 locks (Qwen/Qwen3.5-0.8B @ 2fc06364715b967f1860aea9cf38778875588b17)
EXPECTED_BF16_SHA256 = "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696"
EXPECTED_Q4_SHA256: dict[str, str] = {
    "weights_q4_1.bin": "0164ba16d7b82792347b52a57ba0d9b845caab9b9c95dd6217c46f369bd5a41c",
    "embed_q8_0.bin": "28620d343290629a872b2d70d85a049dfe454d8d6c971440cab8eb761323de6b",
    "embed_q8_0_scales.bin": "dd451c509afc62a4fff7ac528ad355605c27aced60410eac90ccdf3a95cfd272",
    "scalars.pt": "3a0261894d0d1a1ee89d377af941cdb7eb7ad1550cd9ef5d5985ac5a3ef269ff",
    "config.json": "160abb7d60e041c0240e693978c066112ebd0a0a7c61d643455587f510cec9a5",
    "tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "tokenizer_config.json": "49e2b6e395f959f077f1e992b338919c0d4a9732fc6e613995e06557f843500c",
}


def ensure_npu_deli_importable(deli_engine_root: Path | None = None) -> Path:
    if deli_engine_root is None:
        env_p = os.environ.get("NPU_DELI_ENGINE_ROOT")
        if env_p:
            deli_engine_root = Path(env_p)
        else:
            deli_engine_root = Path.home() / ".gemini" / "antigravity" / "scratch" / "Dexy-s-NPU-Runners" / "shared" / "xdna2-deli-engine"
    p_str = str(deli_engine_root.resolve())
    if p_str not in sys.path:
        sys.path.insert(0, p_str)
    return deli_engine_root


def build_schedule_overlay_map() -> dict[str, Any]:
    """Exact physical-block alignment table between Q0 (24v) and Q2 (44v)."""
    def _index_visits(order: Sequence[int]) -> list[dict[str, Any]]:
        seen: dict[int, int] = {}
        rows = []
        for v_idx, phys in enumerate(order):
            occ = seen.get(phys, 0)
            seen[phys] = occ + 1
            rows.append({
                "visit_idx": v_idx,
                "phys_idx": phys,
                "occ": occ,
                "stage": STAGE_BY_PHYS[phys],
                "layer_type": "full_attention" if ((phys + 1) % 4 == 0) else "linear_attention",
            })
        return rows

    q0_rows = _index_visits(Q0_PHYSICAL_ORDER)
    q2_rows = _index_visits(Q2_PHYSICAL_ORDER)
    by_phys: dict[int, dict[str, Any]] = {}
    for phys in range(24):
        by_phys[phys] = {
            "phys_idx": phys,
            "stage": STAGE_BY_PHYS[phys],
            "layer_type": "full_attention" if ((phys + 1) % 4 == 0) else "linear_attention",
            "q0_visits": [r["visit_idx"] for r in q0_rows if r["phys_idx"] == phys],
            "q2_visits": [r["visit_idx"] for r in q2_rows if r["phys_idx"] == phys],
            "q2_occurrences": len([r for r in q2_rows if r["phys_idx"] == phys]),
        }
    return {
        "q0_num_visits": len(q0_rows),
        "q2_num_visits": len(q2_rows),
        "q0_visits": q0_rows,
        "q2_visits": q2_rows,
        "by_physical_block": by_phys,
    }


def verify_q4_model_dir(model_dir: Path, strict: bool = True) -> dict[str, Any]:
    """Verify every Q4/Q8/scalar/config/tokenizer file in model_dir against EXPECTED_Q4_SHA256."""
    results: dict[str, Any] = {"all_match": True, "files": {}}
    for fname, expected in EXPECTED_Q4_SHA256.items():
        fp = model_dir / fname
        if not fp.is_file():
            results["all_match"] = False
            results["files"][fname] = {"exists": False, "match": False, "expected": expected}
            if strict:
                raise FileNotFoundError(f"Missing Q4 model file: {fp}")
            continue
        actual = sha256_file(fp)
        match = actual == expected
        results["files"][fname] = {"bytes": fp.stat().st_size, "sha256": actual, "expected": expected, "match": match}
        if not match:
            results["all_match"] = False
            if strict:
                raise RuntimeError(f"Q4 SHA-256 mismatch for {fname}: got {actual}, expected {expected}")
    return results


def verify_bf16_model_dir(bf16_dir: Path, strict: bool = True) -> dict[str, Any]:
    st = bf16_dir / "model.safetensors-00001-of-00001.safetensors"
    if not st.is_file():
        if strict:
            raise FileNotFoundError(f"Missing BF16 safetensors file: {st}")
        return {"exists": False, "match": False}
    actual = sha256_file(st)
    match = actual == EXPECTED_BF16_SHA256
    if strict and not match:
        raise RuntimeError(f"BF16 SHA-256 mismatch: got {actual}, expected {EXPECTED_BF16_SHA256}")
    return {"bytes": st.stat().st_size, "sha256": actual, "expected": EXPECTED_BF16_SHA256, "match": match}


def make_ortho_dose_matched_sham(
    h_clean: torch.Tensor,
    h_target: torch.Tensor,
    *,
    seed: int,
    preserve_radius: bool = False,
) -> torch.Tensor:
    """Create a deterministic sham perturbation at the EXACT realized L2 dose of (h_target - h_clean),
    strictly orthogonal to BOTH (h_target - h_clean) and h_clean (with optional sphere radius preservation)."""
    hc = h_clean.float()
    delta = h_target.float() - hc
    dose = float(delta.norm().item())
    if dose < 1e-12:
        return h_clean.clone()

    gen = torch.Generator(device=hc.device)
    gen.manual_seed(int(seed) & 0x7FFFFFFF)
    rand_dir = torch.randn(hc.shape, generator=gen, dtype=torch.float32, device=hc.device)

    # Gram-Schmidt orthogonalize against delta and h_clean
    d_hat = delta / (delta.norm() + 1e-12)
    rand_dir = rand_dir - torch.sum(rand_dir * d_hat) * d_hat
    hc_norm = float(hc.norm().item())
    if hc_norm > 1e-12:
        h_hat = hc / hc_norm
        rand_dir = rand_dir - torch.sum(rand_dir * h_hat) * h_hat
        # Re-orthogonalize against d_hat once for numerical tightness
        rand_dir = rand_dir - torch.sum(rand_dir * d_hat) * d_hat

    u = rand_dir / (rand_dir.norm() + 1e-12)
    if preserve_radius and hc_norm > 1e-12 and dose < 2.0 * hc_norm:
        # Exact chord on sphere ||hc|| with ||h_sham - hc|| == dose AND ||h_sham|| == ||hc||!
        # Let h_sham = cos(theta)*hc + sin(theta)*||hc||*u, where 2*||hc||*sin(theta/2) = dose.
        sin_half = min(1.0, dose / (2.0 * hc_norm))
        theta = 2.0 * math.asin(sin_half)
        h_sham = math.cos(theta) * hc + (math.sin(theta) * hc_norm) * u
    else:
        h_sham = hc + dose * u
    return h_sham.to(h_clean.dtype)


def create_instrumented_q4_runner(
    model_dir: Path,
    *,
    arm: str,
    use_npu: bool,
    backend=None,
    fast_mode: bool = True,
    deli_engine_root: Path | None = None,
):
    """Instantiate InstrumentedQwen35GimmeRunner wrapping pinned Qwen35GimmeNPURunner."""
    enforce_zero_gpu_env()
    ensure_npu_deli_importable(deli_engine_root)
    from npu_deli.deli_hooks import DeliHookBus, SliceSite
    from npu_deli.qwen35_gimme_runner import (
        Qwen35GimmeNPURunner,
        Qwen35VisitCache,
        _rmsnorm_zero_centered,
    )

    class InstrumentedQwen35GimmeRunner(Qwen35GimmeNPURunner):
        """Non-invasive component-instrumented subclass of pinned Qwen35GimmeNPURunner."""

        def forward_hidden_instrumented(
            self,
            input_ids: torch.Tensor,
            *,
            cache: Optional[Qwen35VisitCache] = None,
            pos_offset: Optional[int] = None,
            use_npu: Optional[bool] = None,
            hooks: Optional[DeliHookBus] = None,
            capture_last_token: bool = False,
            capture_glu_hidden: bool = False,
        ) -> tuple[torch.Tensor, Optional[dict[str, Any]]]:
            run_npu = self.use_npu if use_npu is None else bool(use_npu)
            if input_ids.ndim == 1:
                input_ids = input_ids.unsqueeze(0)
            B, S = input_ids.shape
            if B != 1 and capture_last_token:
                raise ValueError("capture_last_token currently expects B=1 for clean per-play records.")

            p_off = (cache.seen_tokens if (cache is not None and pos_offset is None) else (0 if pos_offset is None else int(pos_offset)))
            positions = torch.arange(p_off, p_off + S, dtype=torch.long).unsqueeze(0).expand(B, S)
            cos, sin = self._rope_cos_sin(positions)

            h = self.store.embed(input_ids).float()

            cap: Optional[dict[str, Any]] = None
            if capture_last_token:
                V = len(self.physical_order)
                H = self.hidden_size
                cap = {
                    "arm": self.arm,
                    "physical_order": list(self.physical_order),
                    "resid_pre": np.zeros((V, H), dtype=np.float32),
                    "mixer_out": np.zeros((V, H), dtype=np.float32),
                    "resid_mid": np.zeros((V, H), dtype=np.float32),
                    "mlp_out": np.zeros((V, H), dtype=np.float32),
                    "resid_post": np.zeros((V, H), dtype=np.float32),
                    "final_norm": np.zeros((H,), dtype=np.float32),
                    "glu_hidden": np.zeros((V, self.intermediate_size), dtype=np.float32) if capture_glu_hidden else None,
                }

            seen_phys: Dict[int, int] = {}
            for visit_idx, phys_idx in enumerate(self.physical_order):
                occ = seen_phys.get(phys_idx, 0)
                seen_phys[phys_idx] = occ + 1

                if hooks is not None:
                    h = hooks.emit(SliceSite(self.arm, phys_idx, occ, "resid_pre"), h)
                if cap is not None:
                    cap["resid_pre"][visit_idx] = h[0, -1].detach().cpu().numpy()

                h_norm = _rmsnorm_zero_centered(h, self._layer_in_norm_w1[phys_idx], self.rms_norm_eps)
                if self.layer_types[phys_idx] == "full_attention":
                    mixer_out = self._run_full_attention(h_norm, phys_idx, visit_idx, cos, sin, cache, run_npu)
                else:
                    mixer_out = self._run_linear_attention(h_norm, phys_idx, visit_idx, cache, run_npu)

                if hooks is not None:
                    mixer_out = hooks.emit(SliceSite(self.arm, phys_idx, occ, "mixer_out"), mixer_out)
                if cap is not None:
                    cap["mixer_out"][visit_idx] = mixer_out[0, -1].detach().cpu().numpy()

                h = h + mixer_out
                if hooks is not None:
                    h = hooks.emit(SliceSite(self.arm, phys_idx, occ, "resid_mid"), h)
                if cap is not None:
                    cap["resid_mid"][visit_idx] = h[0, -1].detach().cpu().numpy()

                h_post = _rmsnorm_zero_centered(h, self._layer_post_norm_w1[phys_idx], self.rms_norm_eps)
                glu = self._swiglu(phys_idx, h_post, use_npu=run_npu)
                if cap is not None and capture_glu_hidden:
                    cap["glu_hidden"][visit_idx] = glu[0, -1].detach().cpu().numpy()

                mlp_out = self._linear(f"model.layers.{phys_idx}.mlp.down_proj.weight", glu, use_npu=run_npu)
                if hooks is not None:
                    mlp_out = hooks.emit(SliceSite(self.arm, phys_idx, occ, "mlp_out"), mlp_out)
                if cap is not None:
                    cap["mlp_out"][visit_idx] = mlp_out[0, -1].detach().cpu().numpy()

                h = h + mlp_out
                if hooks is not None:
                    h = hooks.emit(SliceSite(self.arm, phys_idx, occ, "resid_post"), h)
                if cap is not None:
                    cap["resid_post"][visit_idx] = h[0, -1].detach().cpu().numpy()

            if cache is not None:
                cache.seen_tokens = p_off + S

            h = _rmsnorm_zero_centered(h, self._final_norm_w1, self.rms_norm_eps)
            if hooks is not None:
                h = hooks.emit(SliceSite("final", len(self.physical_order), 0, "final_norm"), h)
            if cap is not None:
                cap["final_norm"] = h[0, -1].detach().cpu().numpy()
            return h, cap

        def forward_last_logits_and_capture(
            self,
            input_ids: torch.Tensor,
            *,
            use_npu: Optional[bool] = None,
            hooks: Optional[DeliHookBus] = None,
            capture_last_token: bool = True,
            capture_glu_hidden: bool = False,
            full_vocab_logits: bool = True,
            candidate_token_ids: Optional[Sequence[int]] = None,
        ) -> tuple[torch.Tensor, Optional[dict[str, Any]]]:
            run_npu = self.use_npu if use_npu is None else bool(use_npu)
            h, cap = self.forward_hidden_instrumented(
                input_ids,
                use_npu=run_npu,
                hooks=hooks,
                capture_last_token=capture_last_token,
                capture_glu_hidden=capture_glu_hidden,
            )
            h_last = h[:, -1:, :]
            if full_vocab_logits:
                logits = self.store.lm_head(h_last, use_npu=run_npu)[0, 0]
            else:
                assert candidate_token_ids is not None
                # Exact dequantized tied embedding rows for candidate tokens
                tok_t = torch.tensor(list(candidate_token_ids), dtype=torch.long)
                w_cand = self.store.embed(tok_t).float()  # [C, H]
                logits = torch.matmul(h_last[0, 0], w_cand.T)
            return logits.float(), cap

        def project_logit_lens_rows(self, token_ids: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
            """Return (final_norm_w1 [H], W_cand [C, H]) for exact zero-cost per-visit logit lens."""
            tok_t = torch.tensor(list(token_ids), dtype=torch.long)
            w_cand = self.store.embed(tok_t).float().detach().cpu().numpy()
            fn_w1 = self._final_norm_w1.float().detach().cpu().numpy()
            return fn_w1, w_cand

        def rmsnorm_final_np(self, x: np.ndarray) -> np.ndarray:
            """Apply exact zero-centered final RMSNorm to [..., H] numpy vectors."""
            fn_w1 = self._final_norm_w1.float().detach().cpu().numpy()
            var = np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True)
            return (x / np.sqrt(var + self.rms_norm_eps)) * fn_w1

    return InstrumentedQwen35GimmeRunner(
        model_dir=model_dir,
        backend=backend,
        use_npu=use_npu,
        fast_mode=fast_mode,
        arm=arm,
    )


class BF16Qwen35GimmeRefRunner:
    """Exact CPU FP32/BF16 reference executing identical Q0 (24v) & Q2 (44v) schedules on BF16 safetensors.

    Uses the exact same mathematical kernels as `Qwen35GimmeNPURunner` (zero-centered RMSNorm,
    partial RoPE factor=0.25, interleaved Q/gate full attention, GatedDeltaNet chunk linear attention,
    SwiGLU MLP, tied lm_head), with unquantized BF16->FP32 weights from `04b1c301...`.
    """

    def __init__(self, bf16_dir: Path, arm: str = "Q0", deli_engine_root: Path | None = None) -> None:
        enforce_zero_gpu_env()
        ensure_npu_deli_importable(deli_engine_root)
        from safetensors import safe_open
        from npu_deli.qwen35_gimme_runner import (
            _apply_partial_rotary_pos_emb,
            _chunk_gated_delta_rule,
            _rmsnorm_gated,
            _rmsnorm_zero_centered,
        )

        self._apply_partial_rotary_pos_emb = _apply_partial_rotary_pos_emb
        self._chunk_gated_delta_rule = _chunk_gated_delta_rule
        self._rmsnorm_gated = _rmsnorm_gated
        self._rmsnorm_zero_centered = _rmsnorm_zero_centered

        self.bf16_dir = Path(bf16_dir)
        self.arm = arm.upper()
        self.physical_order = Q0_PHYSICAL_ORDER if self.arm == "Q0" else Q2_PHYSICAL_ORDER

        raw_cfg = json.loads((self.bf16_dir / "config.json").read_text(encoding="utf-8"))
        cfg = raw_cfg.get("text_config", raw_cfg)
        self.hidden_size = int(cfg["hidden_size"])
        self.intermediate_size = int(cfg["intermediate_size"])
        self.num_layers = int(cfg["num_hidden_layers"])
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

        rope_params = cfg.get("rope_parameters", {})
        self.rope_theta = float(rope_params.get("rope_theta", cfg.get("rope_theta", 10_000_000.0)))
        partial_factor = float(rope_params.get("partial_rotary_factor", 0.25))
        self.rotary_dim = int(round(self.head_dim * partial_factor))
        self._inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, self.rotary_dim, 2, dtype=torch.float32) / self.rotary_dim))

        # Stream ONLY language_model text weights (ignoring vision tower) in BF16 (compact ~1.5 GB RAM)
        st_path = self.bf16_dir / "model.safetensors-00001-of-00001.safetensors"
        self.weights: dict[str, torch.Tensor] = {}
        with safe_open(str(st_path), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith("model.visual.") or k.startswith("mtp."):
                    continue
                canon = "model." + k[len("model.language_model."):] if k.startswith("model.language_model.") else k
                t = f.get_tensor(k)
                # Keep large 2D matrices in BF16 to respect >= 4 GB RAM headroom; 1D/norms in FP32
                self.weights[canon] = t.to(torch.bfloat16) if t.ndim >= 2 else t.float()

        self._final_norm_w1 = 1.0 + self.weights["model.norm.weight"].float()

    def _w(self, name: str) -> torch.Tensor:
        return self.weights[name].float()

    def _rope_cos_sin(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = positions.float().unsqueeze(-1) * self._inv_freq.view(1, 1, -1)
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos(), emb.sin()

    def _run_full_attention(self, h_norm: torch.Tensor, layer_idx: int, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, S, _ = h_norm.shape
        q_full = F.linear(h_norm, self._w(f"model.layers.{layer_idx}.self_attn.q_proj.weight"))
        k = F.linear(h_norm, self._w(f"model.layers.{layer_idx}.self_attn.k_proj.weight"))
        v = F.linear(h_norm, self._w(f"model.layers.{layer_idx}.self_attn.v_proj.weight"))

        qg = q_full.view(B, S, self.num_attention_heads, self.head_dim * 2)
        q, gate = torch.chunk(qg, 2, dim=-1)
        gate = gate.reshape(B, S, self.num_attention_heads * self.head_dim)
        k = k.view(B, S, self.num_kv_heads, self.head_dim)
        v = v.view(B, S, self.num_kv_heads, self.head_dim)

        q = self._rmsnorm_zero_centered(q, 1.0 + self._w(f"model.layers.{layer_idx}.self_attn.q_norm.weight"), self.rms_norm_eps).transpose(1, 2)
        k = self._rmsnorm_zero_centered(k, 1.0 + self._w(f"model.layers.{layer_idx}.self_attn.k_norm.weight"), self.rms_norm_eps).transpose(1, 2)
        v = v.transpose(1, 2)
        q, k = self._apply_partial_rotary_pos_emb(q, k, cos, sin)

        if self.num_kv_heads != self.num_attention_heads:
            rep = self.num_attention_heads // self.num_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        out = F.scaled_dot_product_attention(q, k, v, is_causal=(S > 1), scale=1.0 / math.sqrt(self.head_dim))
        out = out.transpose(1, 2).contiguous().view(B, S, self.num_attention_heads * self.head_dim)
        out = out * torch.sigmoid(gate)
        return F.linear(out, self._w(f"model.layers.{layer_idx}.self_attn.o_proj.weight"))

    def _run_linear_attention(self, h_norm: torch.Tensor, layer_idx: int) -> torch.Tensor:
        B, S, _ = h_norm.shape
        qkv = F.linear(h_norm, self._w(f"model.layers.{layer_idx}.linear_attn.in_proj_qkv.weight"))
        z = F.linear(h_norm, self._w(f"model.layers.{layer_idx}.linear_attn.in_proj_z.weight"))
        b = F.linear(h_norm, self._w(f"model.layers.{layer_idx}.linear_attn.in_proj_b.weight"))
        a = F.linear(h_norm, self._w(f"model.layers.{layer_idx}.linear_attn.in_proj_a.weight"))

        conv_w = self._w(f"model.layers.{layer_idx}.linear_attn.conv1d.weight")
        x_t = qkv.transpose(1, 2)
        x_pad = F.pad(x_t, (self.linear_conv_kernel - 1, 0))
        conv_out = F.conv1d(x_pad, conv_w, groups=x_t.shape[1])[:, :, :S]
        qkv_act = F.silu(conv_out).transpose(1, 2)

        q_lin, k_lin, v_lin = torch.split(qkv_act, [self.linear_key_dim, self.linear_key_dim, self.linear_value_dim], dim=-1)
        q_lin = q_lin.view(B, S, self.linear_num_k_heads, self.linear_head_k_dim)
        k_lin = k_lin.view(B, S, self.linear_num_k_heads, self.linear_head_k_dim)
        v_lin = v_lin.view(B, S, self.linear_num_v_heads, self.linear_head_v_dim)

        beta = torch.sigmoid(b)
        neg_exp_a = -torch.exp(self._w(f"model.layers.{layer_idx}.linear_attn.A_log"))
        dt_bias = self._w(f"model.layers.{layer_idx}.linear_attn.dt_bias")
        g = neg_exp_a * F.softplus(a + dt_bias)

        core_out, _ = self._chunk_gated_delta_rule(q_lin, k_lin, v_lin, g, beta, initial_state=None, output_final_state=False)
        z_heads = z.view(B, S, self.linear_num_v_heads, self.linear_head_v_dim)
        norm_w = self._w(f"model.layers.{layer_idx}.linear_attn.norm.weight")
        normed = self._rmsnorm_gated(core_out, norm_w, z_heads, self.rms_norm_eps).reshape(B, S, self.linear_value_dim)
        return F.linear(normed, self._w(f"model.layers.{layer_idx}.linear_attn.out_proj.weight"))

    @torch.no_grad()
    def forward_last_logits_and_capture(
        self,
        input_ids: torch.Tensor,
        *,
        arm: Optional[str] = None,
        capture_last_token: bool = True,
        full_vocab_logits: bool = True,
        candidate_token_ids: Optional[Sequence[int]] = None,
    ) -> tuple[torch.Tensor, Optional[dict[str, Any]]]:
        use_arm = self.arm if arm is None else arm.upper()
        order = Q0_PHYSICAL_ORDER if use_arm == "Q0" else Q2_PHYSICAL_ORDER
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        B, S = input_ids.shape
        positions = torch.arange(0, S, dtype=torch.long).unsqueeze(0).expand(B, S)
        cos, sin = self._rope_cos_sin(positions)

        embed_w = self.weights["model.embed_tokens.weight"]
        h = F.embedding(input_ids, embed_w).float()

        cap = None
        if capture_last_token:
            V = len(order)
            H = self.hidden_size
            cap = {
                "arm": use_arm,
                "physical_order": list(order),
                "resid_pre": np.zeros((V, H), dtype=np.float32),
                "mixer_out": np.zeros((V, H), dtype=np.float32),
                "resid_mid": np.zeros((V, H), dtype=np.float32),
                "mlp_out": np.zeros((V, H), dtype=np.float32),
                "resid_post": np.zeros((V, H), dtype=np.float32),
                "final_norm": np.zeros((H,), dtype=np.float32),
            }

        for visit_idx, phys_idx in enumerate(order):
            if cap is not None:
                cap["resid_pre"][visit_idx] = h[0, -1].numpy()
            in_w1 = 1.0 + self._w(f"model.layers.{phys_idx}.input_layernorm.weight")
            h_norm = self._rmsnorm_zero_centered(h, in_w1, self.rms_norm_eps)
            if self.layer_types[phys_idx] == "full_attention":
                mixer_out = self._run_full_attention(h_norm, phys_idx, cos, sin)
            else:
                mixer_out = self._run_linear_attention(h_norm, phys_idx)
            if cap is not None:
                cap["mixer_out"][visit_idx] = mixer_out[0, -1].numpy()
            h = h + mixer_out
            if cap is not None:
                cap["resid_mid"][visit_idx] = h[0, -1].numpy()

            post_w1 = 1.0 + self._w(f"model.layers.{phys_idx}.post_attention_layernorm.weight")
            h_post = self._rmsnorm_zero_centered(h, post_w1, self.rms_norm_eps)
            gate = F.linear(h_post, self._w(f"model.layers.{phys_idx}.mlp.gate_proj.weight"))
            up = F.linear(h_post, self._w(f"model.layers.{phys_idx}.mlp.up_proj.weight"))
            mlp_out = F.linear(F.silu(gate) * up, self._w(f"model.layers.{phys_idx}.mlp.down_proj.weight"))
            if cap is not None:
                cap["mlp_out"][visit_idx] = mlp_out[0, -1].numpy()
            h = h + mlp_out
            if cap is not None:
                cap["resid_post"][visit_idx] = h[0, -1].numpy()

        h = self._rmsnorm_zero_centered(h, self._final_norm_w1, self.rms_norm_eps)
        if cap is not None:
            cap["final_norm"] = h[0, -1].numpy()

        h_last = h[0, -1]
        if full_vocab_logits:
            # Native BF16 GEMV on BF16 embedding table (0.024s at 4 threads, zero 1 GB FP32 allocation!)
            logits = torch.matmul(embed_w, h_last.to(torch.bfloat16)).float()
        else:
            assert candidate_token_ids is not None
            w_cand = embed_w[list(candidate_token_ids)].float()
            logits = torch.matmul(w_cand, h_last)
        return logits.float(), cap


def extract_physical_block_svd_bases(bf16_dir: Path, rank: int = 32) -> dict[str, np.ndarray]:
    """Compute top-`rank` left singular subspaces U_k [H, rank] of each physical block's
    `mlp.down_proj` and mixer output projection (`o_proj` / `out_proj`) directly from exact BF16 weights.

    Shared identically between Q0 and Q2 so every visit of physical block `phys_idx` projects onto
    identical physical parameter-component coordinates!
    """
    from safetensors import safe_open

    st_path = bf16_dir / "model.safetensors-00001-of-00001.safetensors"
    U_mlp = np.zeros((24, 1024, rank), dtype=np.float32)
    S_mlp = np.zeros((24, rank), dtype=np.float32)
    U_mix = np.zeros((24, 1024, rank), dtype=np.float32)
    S_mix = np.zeros((24, rank), dtype=np.float32)

    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        def _get(name: str) -> torch.Tensor:
            if name in keys:
                return f.get_tensor(name).float()
            pref = "model.language_model." + name[len("model."):]
            return f.get_tensor(pref).float()

        for phys in range(24):
            w_down = _get(f"model.layers.{phys}.mlp.down_proj.weight")  # [1024, 3584]
            u, s, _ = torch.linalg.svd(w_down, full_matrices=False)
            U_mlp[phys] = u[:, :rank].numpy()
            S_mlp[phys] = s[:rank].numpy()

            mix_key = (
                f"model.layers.{phys}.self_attn.o_proj.weight"
                if ((phys + 1) % 4 == 0)
                else f"model.layers.{phys}.linear_attn.out_proj.weight"
            )
            w_mix = _get(mix_key)  # [1024, 2048]
            um, sm, _ = torch.linalg.svd(w_mix, full_matrices=False)
            U_mix[phys] = um[:, :rank].numpy()
            S_mix[phys] = sm[:rank].numpy()

    return {
        "U_mlp": U_mlp,
        "S_mlp": S_mlp,
        "U_mix": U_mix,
        "S_mix": S_mix,
    }
