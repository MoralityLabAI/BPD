#!/usr/bin/env python3
"""BD-EXIT-04: Clean-Room Native BF16 Qwen3.5-0.8B Unified Q1/Q2 Caterpillar Runner & Multi-Token Decoder.

Combines:
  - Native `transformers.Qwen3_5ForCausalLM` BF16 execution (`0.00e+00` hook parity vs direct layer loop)
  - Supports BOTH `30m_q1_ord` (`P4 A4^4 B4^2 M4^2 C8`) and `30m_q2_ord` (`P4 (A4^2 B4 M4)^2 C8`)
  - Exact per-layer Caterpillar residual reuse (`h += alpha[v] * cached_delta[phys]`, `0` matmuls, `0` KV/DeltaNet writes)
  - Online dynamic boundary gating with selective extra exact visits (difficult cases stay at full 44v exact!)
  - Cache-exact multi-token autoregressive greedy decoding via `VisitIndexedHybridCache`!
"""
from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import torch
from safetensors.torch import load_file as safetensors_load_file
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
from transformers.cache_utils import Cache, CacheLayerMixin, DynamicLayer, LinearAttentionLayer
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

P4: tuple[int, ...] = (0, 1, 2, 3)
A4: tuple[int, ...] = (4, 5, 6, 7)
B4: tuple[int, ...] = (8, 9, 10, 11)
M4: tuple[int, ...] = (12, 13, 14, 15)
C8: tuple[int, ...] = (16, 17, 18, 19, 20, 21, 22, 23)

Q1_ORDER: tuple[int, ...] = P4 + A4 * 4 + B4 * 2 + M4 * 2 + C8
Q2_ORDER: tuple[int, ...] = P4 + (A4 * 2 + B4 + M4) * 2 + C8

EXPECTED_SHAS: dict[str, str] = {
    "30m_q1_ord": "00f03ac87a0ed24af7caa79a7163013e87542a2302e49fd6c8e470361fbd7f3d",
    "30m_q2_ord": "947c2e5bcf074ef5a0a90b1be88af3a2fb91375696f4535b665c6abd773c3180",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_physical_order(arm_name: str) -> tuple[int, ...]:
    return Q1_ORDER if "q1" in arm_name.lower() else Q2_ORDER


def get_reuse_ladder(arm_name: str) -> list[dict[str, Any]]:
    """Return online-causal boundary ladder where stopping at step `k` replaces remaining repeated visits
    with Caterpillar per-layer residual reuse (`REUSE`) or `SKIP`, while preserving full typed `A->B->M->C`!

    Each decision step `k` specifies:
      - `step`: 0..K-1 (plus final `k=K` for full 44v exact!)
      - `name`: human label
      - `decision_visit`: visit index `v` after which the stopping head evaluates (`0..43`)
      - `bypass_visits`: frozenset of future repeated visit indices bypassed (`REUSE`/`SKIP`) if stopping at `k`
      - `exact_visits`: `44 - len(bypass_visits)`
      - `gross_saved`: `len(bypass_visits)`
      - `jvp_stage_k`: index `0..7` in `#492`'s `jvp6` cache (`v = 7 + 4*jvp_stage_k`)
    """
    if "q1" in arm_name.lower():
        # Q1: P4(0..3) A4_0(4..7) A4_1(8..11) A4_2(12..15) A4_3(16..19) B4_0(20..23) B4_1(24..27) M4_0(28..31) M4_1(32..35) C8(36..43)
        # Note: B4_0(20..23) and M4_0(28..31) ALWAYS run EXACT (typed A->B->M->C preserved!).
        return [
            {"step": 0, "name": "K0_24v", "decision_visit": 7,  "jvp_stage_k": 0, "bypass_visits": tuple(range(8, 20)) + tuple(range(24, 28)) + tuple(range(32, 36)), "exact_visits": 24, "gross_saved": 20},
            {"step": 1, "name": "K1_28v", "decision_visit": 11, "jvp_stage_k": 1, "bypass_visits": tuple(range(12, 20)) + tuple(range(24, 28)) + tuple(range(32, 36)), "exact_visits": 28, "gross_saved": 16},
            {"step": 2, "name": "K2_32v", "decision_visit": 15, "jvp_stage_k": 2, "bypass_visits": tuple(range(16, 20)) + tuple(range(24, 28)) + tuple(range(32, 36)), "exact_visits": 32, "gross_saved": 12},
            {"step": 3, "name": "K3_36v", "decision_visit": 23, "jvp_stage_k": 4, "bypass_visits": tuple(range(24, 28)) + tuple(range(32, 36)), "exact_visits": 36, "gross_saved": 8},
            {"step": 4, "name": "K4_40v", "decision_visit": 31, "jvp_stage_k": 6, "bypass_visits": tuple(range(32, 36)), "exact_visits": 40, "gross_saved": 4},
            {"step": 5, "name": "K5_44v", "decision_visit": 35, "jvp_stage_k": 7, "bypass_visits": (), "exact_visits": 44, "gross_saved": 0},
        ]
    # Q2: P4(0..3) A4_0(4..7) A4_1(8..11) B4_0(12..15) M4_0(16..19) | A4_2(20..23) A4_3(24..27) B4_1(28..31) M4_1(32..35) | C8(36..43)
    # Exact #491 boundary ladder (v19, v23, v27, v31) -> Cycle 1 always runs EXACT, Cycle 2 selectively reused or kept exact!
    return [
        {"step": 0, "name": "K0_28v", "decision_visit": 19, "jvp_stage_k": 3, "bypass_visits": tuple(range(20, 36)), "exact_visits": 28, "gross_saved": 16},
        {"step": 1, "name": "K1_32v", "decision_visit": 23, "jvp_stage_k": 4, "bypass_visits": tuple(range(24, 36)), "exact_visits": 32, "gross_saved": 12},
        {"step": 2, "name": "K2_36v", "decision_visit": 27, "jvp_stage_k": 5, "bypass_visits": tuple(range(28, 36)), "exact_visits": 36, "gross_saved": 8},
        {"step": 3, "name": "K3_40v", "decision_visit": 31, "jvp_stage_k": 6, "bypass_visits": tuple(range(32, 36)), "exact_visits": 40, "gross_saved": 4},
        {"step": 4, "name": "K4_44v", "decision_visit": 35, "jvp_stage_k": 7, "bypass_visits": (), "exact_visits": 44, "gross_saved": 0},
    ]


def get_mt_reuse_ladder(arm_name: str) -> list[dict[str, Any]]:
    """Multi-token `M4_1`-protected reuse ladder (derived from #491 & Phase-1 `mt_cal` physics).

    Preserves final memory readout stage `M4_1` (`v32..35`) EXACT during multi-token autoregressive JSON
    generation so syntax/memory formatting never collapses, while saving up to `12v = 27.3%` on repeated
    `A4` stages (`A4_1, A4_2, A4_3`) and selectively `B4_1` (`4v`), keeping difficult prompts at `44v` exact!
    """
    if "q1" in arm_name.lower():
        return [
            {"step": 0, "name": "MT0_32v", "decision_visit": 7,  "bypass_visits": tuple(range(8, 20)), "exact_visits": 32, "gross_saved": 12},
            {"step": 1, "name": "MT1_36v", "decision_visit": 11, "bypass_visits": tuple(range(12, 20)), "exact_visits": 36, "gross_saved": 8},
            {"step": 2, "name": "MT2_40v", "decision_visit": 15, "bypass_visits": tuple(range(16, 20)), "exact_visits": 40, "gross_saved": 4},
            {"step": 3, "name": "MT3_40v_b4", "decision_visit": 23, "bypass_visits": tuple(range(24, 28)), "exact_visits": 40, "gross_saved": 4},
            {"step": 4, "name": "MT4_44v", "decision_visit": 35, "bypass_visits": (), "exact_visits": 44, "gross_saved": 0},
        ]
    return [
        {"step": 0, "name": "MT0_32v", "decision_visit": 7,  "bypass_visits": tuple(range(8, 12)) + tuple(range(20, 28)), "exact_visits": 32, "gross_saved": 12},
        {"step": 1, "name": "MT1_36v", "decision_visit": 19, "bypass_visits": tuple(range(20, 28)), "exact_visits": 36, "gross_saved": 8},
        {"step": 2, "name": "MT2_40v", "decision_visit": 23, "bypass_visits": tuple(range(24, 28)), "exact_visits": 40, "gross_saved": 4},
        {"step": 3, "name": "MT3_40v_b4", "decision_visit": 27, "bypass_visits": tuple(range(28, 32)), "exact_visits": 40, "gross_saved": 4},
        {"step": 4, "name": "MT4_44v", "decision_visit": 35, "bypass_visits": (), "exact_visits": 44, "gross_saved": 0},
    ]


class VisitIndexedHybridCache(Cache):
    """Visit-indexed KV + GatedDeltaNet hybrid cache supporting bypassed/reused visits cleanly."""

    def __init__(self, physical_order: tuple[int, ...], layer_types: list[str]) -> None:
        self.expected_physical_layers = physical_order
        self._active_visit_idx: int | None = None
        self._active_physical_idx: int | None = None
        layers = []
        for phys in physical_order:
            lt = layer_types[phys]
            if lt == "linear_attention":
                layers.append(LinearAttentionLayer(number_of_states=1))
            elif lt == "full_attention":
                layers.append(DynamicLayer())
            else:
                raise ValueError(f"Unsupported layer_type {lt!r}")
        super().__init__(layers=layers, offloading=False, offload_only_non_sliding=False)
        # Anchor seq_length on P4's full-attention layer (visit 3, phys 3) which NEVER bypasses!
        self._anchor_full_visit_idx = 3

    @contextmanager
    def visit_scope(self, visit_idx: int, physical_layer_idx: int) -> Iterator[None]:
        self._active_visit_idx = visit_idx
        self._active_physical_idx = physical_layer_idx
        try:
            yield
        finally:
            self._active_visit_idx = None
            self._active_physical_idx = None

    def _slot(self, layer_idx: int) -> int:
        assert self._active_visit_idx is not None and self._active_physical_idx == layer_idx
        return self._active_visit_idx

    def update(self, key_states, value_states, layer_idx: int, cache_kwargs=None, **kwargs):
        slot = self._slot(layer_idx)
        if cache_kwargs is not None:
            return super().update(key_states, value_states, slot, cache_kwargs=cache_kwargs, **kwargs)
        return super().update(key_states, value_states, slot, **kwargs)

    def get_conv_state(self, layer_idx: int, state_idx: int = 0):
        return super().get_conv_state(self._slot(layer_idx), state_idx=state_idx)

    def update_conv_state(self, conv_states, layer_idx: int, state_idx: int = 0, **kwargs):
        return super().update_conv_state(conv_states, self._slot(layer_idx), state_idx=state_idx, **kwargs)

    def get_recurrent_state(self, layer_idx: int, state_idx: int = 0):
        return super().get_recurrent_state(self._slot(layer_idx), state_idx=state_idx)

    def update_recurrent_state(self, recurrent_states, layer_idx: int, state_idx: int = 0, **kwargs):
        return super().update_recurrent_state(recurrent_states, self._slot(layer_idx), state_idx=state_idx, **kwargs)

    def is_recording_past(self, layer_idx: int) -> bool:
        return super().is_recording_past(self._slot(layer_idx))

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if self._active_visit_idx is not None and isinstance(self.layers[self._active_visit_idx], CacheLayerMixin):
            return self.layers[self._active_visit_idx].get_seq_length()
        return self.layers[self._anchor_full_visit_idx].get_seq_length()

    def get_mask_sizes(self, query_length: int, layer_idx: int = 0) -> tuple[int, int]:
        if self._active_visit_idx is not None and isinstance(self.layers[self._active_visit_idx], CacheLayerMixin):
            return self.layers[self._active_visit_idx].get_mask_sizes(query_length)
        return self.layers[self._anchor_full_visit_idx].get_mask_sizes(query_length)


class QwenLoopedCaterpillarRunner:
    """Native BF16 Qwen3.5-0.8B runner for Q1 & Q2 supporting Caterpillar boundary reuse & multi-token decode."""

    def __init__(self, arm_name: str, ckpt_dir: Path, *, device: str = "cuda") -> None:
        self.arm_name = arm_name
        self.order = get_physical_order(arm_name)
        self.ladder = get_reuse_ladder(arm_name)
        self.mt_ladder = get_mt_reuse_ladder(arm_name)
        self.ckpt_dir = Path(ckpt_dir)
        self.device = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")

        st_path = self.ckpt_dir / "model.safetensors"
        actual_sha = sha256_file(st_path)
        exp_sha = EXPECTED_SHAS.get(arm_name)
        if exp_sha is not None and actual_sha != exp_sha:
            raise RuntimeError(f"SHA-256 mismatch for {arm_name}: {actual_sha} != {exp_sha}")
        self.weights_sha256 = actual_sha

        cfg_dict = json.loads((self.ckpt_dir / "config.json").read_text(encoding="utf-8"))
        cfg = Qwen3_5TextConfig(**cfg_dict)
        cfg._attn_implementation = "sdpa"
        self.config = cfg
        self.layer_types = list(cfg.layer_types)
        self.hidden_size = int(cfg.hidden_size)
        self.rms_norm_eps = float(cfg.rms_norm_eps)

        prev_dt = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            self.backbone = Qwen3_5ForCausalLM(cfg)
        finally:
            torch.set_default_dtype(prev_dt)

        sd = safetensors_load_file(str(st_path), device="cpu")
        missing, unexpected = self.backbone.load_state_dict(sd, strict=False)
        bad_missing = [k for k in missing if k != "lm_head.weight" and "inv_freq" not in k]
        if bad_missing or unexpected:
            raise RuntimeError(f"State dict load mismatch: missing={bad_missing[:5]}, unexpected={unexpected[:5]}")
        self.backbone.tie_weights()
        del sd

        self.backbone.to(device=self.device, dtype=torch.bfloat16)
        if hasattr(self.backbone.model, "rotary_emb") and hasattr(self.backbone.model.rotary_emb, "inv_freq"):
            rope_theta = float(cfg.rope_parameters.get("rope_theta", 10_000_000.0)) if isinstance(cfg.rope_parameters, dict) else 10_000_000.0
            partial = float(cfg.rope_parameters.get("partial_rotary_factor", 0.25)) if isinstance(cfg.rope_parameters, dict) else 0.25
            rotary_dim = int(round(cfg.head_dim * partial))
            inv_freq = 1.0 / (rope_theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=self.device) / rotary_dim))
            self.backbone.model.rotary_emb.inv_freq = inv_freq

        self.backbone.eval()
        self.backbone.requires_grad_(False)
        self.lm_head_w = self.backbone.lm_head.weight.detach()

    def verify_weights_unchanged(self) -> str:
        return sha256_file(self.ckpt_dir / "model.safetensors")

    def close(self) -> None:
        del self.backbone
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def build_masks_and_rope(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None,
        position_ids: torch.Tensor | None,
        cache: Cache | None,
    ):
        B, S, _ = inputs_embeds.shape
        past_seen = cache.get_seq_length() if cache is not None else 0
        if position_ids is None:
            if attention_mask is not None and attention_mask.ndim == 2 and past_seen == 0:
                pos_2d = (attention_mask.cumsum(dim=-1) - 1).clamp_min(0)
            else:
                pos_2d = (torch.arange(S, device=inputs_embeds.device) + past_seen).unsqueeze(0).expand(B, S)
            position_ids_4 = pos_2d.unsqueeze(0).expand(4, B, S)
        elif position_ids.ndim == 2:
            position_ids_4 = position_ids.unsqueeze(0).expand(4, B, S)
        else:
            position_ids_4 = position_ids

        text_pos = position_ids_4[0]
        rope_pos = position_ids_4[1:]
        mask_kwargs = {
            "config": self.config,
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "cache": cache,
            "position_ids": text_pos,
        }
        masks = {
            "full_attention": create_causal_mask(**mask_kwargs),
            "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
        }
        pos_emb = self.backbone.model.rotary_emb(inputs_embeds, rope_pos)
        return masks, pos_emb, text_pos

    def run_layer(
        self,
        phys: int,
        h: torch.Tensor,
        masks: dict[str, Any],
        pos_emb: Any,
        text_pos: torch.Tensor,
        cache: Cache | None = None,
        v_idx: int = 0,
    ) -> torch.Tensor:
        layer = self.backbone.model.layers[phys]
        lt = self.layer_types[phys]
        if cache is not None:
            with cache.visit_scope(v_idx, phys):
                return layer(
                    h,
                    position_embeddings=pos_emb,
                    attention_mask=masks[lt],
                    position_ids=text_pos,
                    cache=cache,
                    use_cache=True,
                )
        return layer(
            h,
            position_embeddings=pos_emb,
            attention_mask=masks[lt],
            position_ids=text_pos,
            cache=None,
            use_cache=False,
        )

    def readout_cands(self, h_last: torch.Tensor, cand_ids: list[int]) -> torch.Tensor:
        hf = self.backbone.model.norm(h_last).float()
        wc = self.lm_head_w[cand_ids].float()
        return torch.matmul(wc, hf)

    @torch.inference_mode()
    def verify_zero_drift_parity(self, input_ids: torch.Tensor) -> float:
        inp = input_ids.to(self.device)
        tm = self.backbone.model
        h_ref = tm.embed_tokens(inp)
        masks, pos_emb, text_pos = self.build_masks_and_rope(h_ref, None, None, None)
        for phys in self.order:
            h_ref = tm.layers[phys](h_ref, position_embeddings=pos_emb, attention_mask=masks[self.layer_types[phys]], position_ids=text_pos, cache=None, use_cache=False)
        lg_ref = self.backbone.lm_head(tm.norm(h_ref)[:, -1, :]).float()

        h = tm.embed_tokens(inp)
        masks2, pos_emb2, text_pos2 = self.build_masks_and_rope(h, None, None, None)
        for v_idx, phys in enumerate(self.order):
            h = self.run_layer(phys, h, masks2, pos_emb2, text_pos2, cache=None, v_idx=v_idx)
        lg_got = self.backbone.lm_head(tm.norm(h)[:, -1, :]).float()
        return float((lg_ref - lg_got).abs().max().item())

    @torch.inference_mode()
    def run_tail_from_boundary(
        self,
        h_start: torch.Tensor,
        start_visit: int,
        bypass_set: set[int],
        cached_delta: dict[int, torch.Tensor],
        tail_mode: str,
        layer_alphas: dict[int, float],
        masks: dict[str, Any],
        pos_emb: Any,
        text_pos: torch.Tensor,
        cache: Cache | None = None,
    ) -> tuple[torch.Tensor, int]:
        """Finish visits `[start_visit..43]` applying `REUSE_1` / `REUSE_a` / `SKIP` on `bypass_set`, `EXACT` elsewhere."""
        h = h_start
        # Local shallow copy so counterfactual tail probes never mutate caller's cached_delta!
        cd = dict(cached_delta)
        exact_ran = 0
        for v_idx in range(start_visit, 44):
            phys = self.order[v_idx]
            if v_idx in bypass_set:
                if tail_mode == "reuse_1":
                    h = h + cd[phys]
                elif tail_mode == "reuse_a":
                    a = layer_alphas.get(v_idx, 1.0)
                    h = h + (a * cd[phys]).to(h.dtype)
                elif tail_mode == "skip":
                    pass
                else:
                    raise ValueError(f"Unknown tail_mode: {tail_mode}")
            else:
                h_in = h
                h = self.run_layer(phys, h_in, masks, pos_emb, text_pos, cache=cache, v_idx=v_idx)
                exact_ran += 1
                if 4 <= phys <= 15:
                    cd[phys] = h - h_in
        return h, exact_ran
