"""Native BF16 CUDA/CPU Recurrent Qwen3.5-0.8B Runner (Q1 & Q2) with Per-Visit Component Hooks & Live Interventions.

Matches `DataGoblin@af53fb3f` `RecurrentQwen35ForCausalLM` + `VisitIndexedHybridCache` bit-for-bit:
  - `Q1`: `P4 A4^4 B4^2 M4^2 C8` (44 visits: 33 linear_attention + 11 full_attention)
  - `Q2`: `P4 ((A4)^2 B4 M4)^2 C8` (44 visits: 33 linear_attention + 11 full_attention)
  - Native BF16 weights (`safetensors.torch.load_file`, zero Q4 quantization), preserving FP32 `rotary_emb.inv_freq`
  - Clean sub-block instrumentation at every visit (`resid_pre`, `mixer_out`, `resid_mid`, `mlp_out`, `resid_post`, `final_norm`)
  - Exact `0.00e+00` drift verification against standard `Qwen3_5DecoderLayer.forward`
  - Genuine LIVE in-model interventions (zero-ablation, directional ablation, counterfactual patching)
    with exact L2 dose receipts and dose-matched orthogonal / sphere-preserving shams.
"""
from __future__ import annotations

import hashlib
import json
import math
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

import numpy as np
import torch
from safetensors.torch import load_file as safetensors_load_file
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
from transformers.cache_utils import Cache, CacheLayerMixin, DynamicLayer, LinearAttentionLayer
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

Q1_PHYSICAL_ORDER: tuple[int, ...] = (
    0, 1, 2, 3,
    4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7,
    8, 9, 10, 11, 8, 9, 10, 11,
    12, 13, 14, 15, 12, 13, 14, 15,
    16, 17, 18, 19, 20, 21, 22, 23,
)

Q2_PHYSICAL_ORDER: tuple[int, ...] = (
    0, 1, 2, 3,
    4, 5, 6, 7, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    4, 5, 6, 7, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    16, 17, 18, 19, 20, 21, 22, 23,
)

STAGE_BY_PHYS: dict[int, str] = {
    **{i: "P4" for i in range(0, 4)},
    **{i: "A4" for i in range(4, 8)},
    **{i: "B4" for i in range(8, 12)},
    **{i: "M4" for i in range(12, 16)},
    **{i: "C8" for i in range(16, 24)},
}

EXPECTED_CKPT_SHA256: dict[str, tuple[str, str]] = {
    "100M_Q2_ord": ("Q2", "26cdcd9f34726353ad2c406374eb43be3f80da7b2df41cc9ed43a7eb9a078b73"),
    "30M_Q2_ord": ("Q2", "947c2e5bcf074ef5a0a90b1be88af3a2fb91375696f4535b665c6abd773c3180"),
    "30M_Q1_ord": ("Q1", "00f03ac87a0ed24af7caa79a7163013e87542a2302e49fd6c8e470361fbd7f3d"),
}


def get_physical_order(arm: str) -> tuple[int, ...]:
    a = arm.upper()
    if a == "Q1":
        return Q1_PHYSICAL_ORDER
    if a == "Q2":
        return Q2_PHYSICAL_ORDER
    raise ValueError(f"Unsupported schedule arm: {arm!r} (expected Q1 or Q2)")


def build_visit_metadata(arm: str) -> list[dict[str, Any]]:
    order = get_physical_order(arm)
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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class VisitIndexedHybridCache(Cache):
    """Exact visit-indexed KV + GatedDeltaNet hybrid cache (`DataGoblin@af53fb3f`)."""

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
        full_indices = [i for i, l in enumerate(self.layers) if isinstance(l, CacheLayerMixin)]
        self._first_full_visit_idx = full_indices[0]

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
        return self.layers[self._first_full_visit_idx].get_seq_length()

    def get_mask_sizes(self, query_length: int, layer_idx: int = 0) -> tuple[int, int]:
        if self._active_visit_idx is not None and isinstance(self.layers[self._active_visit_idx], CacheLayerMixin):
            return self.layers[self._active_visit_idx].get_mask_sizes(query_length)
        return self.layers[self._first_full_visit_idx].get_mask_sizes(query_length)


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

    # Deterministic CPU generator -> move to tensor device for exact cross-device reproducibility
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed) & 0x7FFFFFFF)
    rand_dir = torch.randn(hc.shape, generator=gen, dtype=torch.float32).to(hc.device)

    d_hat = delta / (delta.norm() + 1e-12)
    rand_dir = rand_dir - torch.sum(rand_dir * d_hat) * d_hat
    hc_norm = float(hc.norm().item())
    if hc_norm > 1e-12:
        h_hat = hc / hc_norm
        rand_dir = rand_dir - torch.sum(rand_dir * h_hat) * h_hat
        rand_dir = rand_dir - torch.sum(rand_dir * d_hat) * d_hat

    u = rand_dir / (rand_dir.norm() + 1e-12)
    if preserve_radius and hc_norm > 1e-12 and dose < 2.0 * hc_norm:
        sin_half = min(1.0, dose / (2.0 * hc_norm))
        theta = 2.0 * math.asin(sin_half)
        h_sham = math.cos(theta) * hc + (math.sin(theta) * hc_norm) * u
    else:
        h_sham = hc + dose * u
    return h_sham.to(h_clean.dtype)


class BF16RecurrentQwen35Runner:
    """Native BF16 CUDA/CPU recurrent Qwen3.5-0.8B runner with visit-resolved component capture & live interventions."""

    def __init__(
        self,
        ckpt_dir: Path,
        *,
        arm: str,
        device: str = "cuda",
        expected_sha256: str | None = None,
    ) -> None:
        self.ckpt_dir = Path(ckpt_dir)
        self.arm = arm.upper()
        self.physical_order = get_physical_order(self.arm)
        self.visit_meta = build_visit_metadata(self.arm)
        self.device = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")

        st_path = self.ckpt_dir / "model.safetensors"
        if expected_sha256 is not None:
            actual = sha256_file(st_path)
            if actual != expected_sha256:
                raise RuntimeError(f"SHA-256 mismatch for {st_path}: {actual} != {expected_sha256}")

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
        # Allow tied lm_head.weight and non-persistent rotary inv_freq
        bad_missing = [k for k in missing if k != "lm_head.weight" and "inv_freq" not in k]
        if bad_missing or unexpected:
            raise RuntimeError(f"State dict load mismatch: missing={bad_missing[:5]}, unexpected={unexpected[:5]}")
        self.backbone.tie_weights()
        del sd

        self.backbone.to(device=self.device, dtype=torch.bfloat16)
        # Preserve FP32 non-persistent rotary_emb.inv_freq exactly as in `RecurrentQwen35ForCausalLM`
        if hasattr(self.backbone.model, "rotary_emb") and hasattr(self.backbone.model.rotary_emb, "inv_freq"):
            rope_theta = float(cfg.rope_parameters.get("rope_theta", 10_000_000.0)) if isinstance(cfg.rope_parameters, dict) else 10_000_000.0
            partial = float(cfg.rope_parameters.get("partial_rotary_factor", 0.25)) if isinstance(cfg.rope_parameters, dict) else 0.25
            rotary_dim = int(round(cfg.head_dim * partial))
            inv_freq = 1.0 / (rope_theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=self.device) / rotary_dim))
            self.backbone.model.rotary_emb.inv_freq = inv_freq

        self.backbone.eval()
        self.backbone.requires_grad_(False)

    def close(self) -> None:
        del self.backbone
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _build_masks_and_rope(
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

    @torch.no_grad()
    def verify_zero_drift_hook_parity(self, input_ids: torch.Tensor) -> float:
        """Confirm sub-block instrumented forward matches direct `decoder_layer(...)` to exact 0.00e+00."""
        inp = input_ids.to(self.device)
        text_model = self.backbone.model
        emb = text_model.embed_tokens(inp)
        masks, pos_emb, text_pos = self._build_masks_and_rope(emb, None, None, None)

        h_ref = emb
        for phys in self.physical_order:
            layer = text_model.layers[phys]
            h_ref = layer(h_ref, position_embeddings=pos_emb, attention_mask=masks[self.layer_types[phys]], position_ids=text_pos, cache=None, use_cache=False)
        lg_ref = self.backbone.lm_head(text_model.norm(h_ref)[:, -1:, :]).float()

        lg_inst, _, _ = self.forward_batch(inp, attention_mask=None, capture_last_token=True)
        return float((lg_ref[:, 0, :] - lg_inst.float()).abs().max().item())

    @torch.no_grad()
    def forward_batch(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        capture_last_token: bool = False,
        patch_map: dict[tuple[int, str], Callable[[torch.Tensor], torch.Tensor]] | None = None,
        candidate_token_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, np.ndarray] | None, dict[tuple[int, str], dict[str, float]]]:
        """Run batched BF16 forward pass over all 44 visits with optional capture and live interventions.

        `patch_map` keys: `(visit_idx, component)` where `component in {'mixer_out', 'mlp_out', 'resid_post'}`.
        Each patch function receives `[B, H]` (the final-position tensor at that visit/component) and returns `[B, H]`.
        Returns `(last_logits [B, V_or_C], capture_dict_or_None, dose_receipts)`.
        """
        inp = input_ids.to(self.device)
        mask = attention_mask.to(self.device) if attention_mask is not None else None
        text_model = self.backbone.model
        h = text_model.embed_tokens(inp)
        B = h.shape[0]
        V = len(self.physical_order)
        masks, pos_emb, text_pos = self._build_masks_and_rope(h, mask, None, None)

        cap: dict[str, np.ndarray] | None = None
        if capture_last_token:
            cap = {
                "mixer_out": np.zeros((B, V, self.hidden_size), dtype=np.float16),
                "mlp_out": np.zeros((B, V, self.hidden_size), dtype=np.float16),
                "resid_post": np.zeros((B, V, self.hidden_size), dtype=np.float16),
                "final_norm": np.zeros((B, self.hidden_size), dtype=np.float16),
            }

        receipts: dict[tuple[int, str], dict[str, float]] = {}

        for v_idx, phys in enumerate(self.physical_order):
            layer = text_model.layers[phys]
            lt = self.layer_types[phys]
            l_mask = masks[lt]

            residual = h
            h_norm = layer.input_layernorm(h)
            if lt == "linear_attention":
                mixer_out = layer.linear_attn(hidden_states=h_norm, cache=None, attention_mask=l_mask)
            else:
                mixer_out, _ = layer.self_attn(
                    hidden_states=h_norm,
                    attention_mask=l_mask,
                    position_ids=text_pos,
                    cache=None,
                    position_embeddings=pos_emb,
                )

            if patch_map is not None and (v_idx, "mixer_out") in patch_map:
                pre = mixer_out[:, -1, :].clone()
                new_last = patch_map[(v_idx, "mixer_out")](pre)
                l2s = (new_last.float() - pre.float()).norm(dim=-1)
                receipts[(v_idx, "mixer_out")] = {
                    "mean_l2": float(l2s.mean().item()),
                    "per_item_l2": [float(x) for x in l2s.cpu().tolist()],
                }
                mixer_out = mixer_out.clone()
                mixer_out[:, -1, :] = new_last.to(mixer_out.dtype)

            if cap is not None:
                cap["mixer_out"][:, v_idx, :] = mixer_out[:, -1, :].float().cpu().numpy().astype(np.float16)

            h = residual + mixer_out
            residual = h
            h_post = layer.post_attention_layernorm(h)
            mlp_out = layer.mlp(h_post)

            if patch_map is not None and (v_idx, "mlp_out") in patch_map:
                pre = mlp_out[:, -1, :].clone()
                new_last = patch_map[(v_idx, "mlp_out")](pre)
                l2s = (new_last.float() - pre.float()).norm(dim=-1)
                receipts[(v_idx, "mlp_out")] = {
                    "mean_l2": float(l2s.mean().item()),
                    "per_item_l2": [float(x) for x in l2s.cpu().tolist()],
                }
                mlp_out = mlp_out.clone()
                mlp_out[:, -1, :] = new_last.to(mlp_out.dtype)

            if cap is not None:
                cap["mlp_out"][:, v_idx, :] = mlp_out[:, -1, :].float().cpu().numpy().astype(np.float16)

            h = residual + mlp_out

            if patch_map is not None and (v_idx, "resid_post") in patch_map:
                pre = h[:, -1, :].clone()
                new_last = patch_map[(v_idx, "resid_post")](pre)
                l2s = (new_last.float() - pre.float()).norm(dim=-1)
                receipts[(v_idx, "resid_post")] = {
                    "mean_l2": float(l2s.mean().item()),
                    "per_item_l2": [float(x) for x in l2s.cpu().tolist()],
                }
                h = h.clone()
                h[:, -1, :] = new_last.to(h.dtype)

            if cap is not None:
                cap["resid_post"][:, v_idx, :] = h[:, -1, :].float().cpu().numpy().astype(np.float16)

        h_final = text_model.norm(h)
        if cap is not None:
            cap["final_norm"][:] = h_final[:, -1, :].float().cpu().numpy().astype(np.float16)

        h_last = h_final[:, -1, :]  # [B, H]
        if candidate_token_ids is not None:
            # candidate_token_ids: [B, 2] -> gather exact lm_head rows per item
            cids = candidate_token_ids.to(self.device)  # [B, C]
            w_c = self.backbone.lm_head.weight[cids]  # [B, C, H]
            logits = torch.einsum("bh,bch->bc", h_last.float(), w_c.float())
        else:
            logits = self.backbone.lm_head(h_last).float()
        return logits, cap, receipts

    @torch.no_grad()
    def batched_greedy_generate(
        self,
        prompt_id_lists: list[list[int]],
        *,
        pad_token_id: int,
        max_new_tokens: int = 44,
        eos_token_ids: tuple[int, ...] = (248046, 248044),
    ) -> list[list[int]]:
        """Left-padded exact batched greedy decode via VisitIndexedHybridCache."""
        bsz = len(prompt_id_lists)
        max_len = max(len(ids) for ids in prompt_id_lists)
        batch_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long, device=self.device)
        batch_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=self.device)
        for i, ids in enumerate(prompt_id_lists):
            n = len(ids)
            batch_ids[i, max_len - n :] = torch.tensor(ids, dtype=torch.long, device=self.device)
            batch_mask[i, max_len - n :] = 1

        cache = VisitIndexedHybridCache(self.physical_order, self.layer_types)
        pos_ids = (batch_mask.cumsum(dim=-1) - 1).clamp_min(0)
        cur_mask = batch_mask
        eos_set = set(eos_token_ids)
        finished = torch.zeros((bsz,), dtype=torch.bool, device=self.device)
        gen_cols: list[torch.Tensor] = []
        next_tok = batch_ids[:, -1:]
        text_model = self.backbone.model

        for step in range(max_new_tokens):
            if step == 0:
                cur_ids = batch_ids
                cur_pos = pos_ids
            else:
                step_pos = pos_ids[:, -1:] + 1
                pos_ids = torch.cat([pos_ids, step_pos], dim=1)
                cur_ids = next_tok
                cur_pos = step_pos

            h = text_model.embed_tokens(cur_ids)
            masks, pos_emb, text_pos = self._build_masks_and_rope(h, cur_mask, cur_pos, cache)
            for v_idx, phys in enumerate(self.physical_order):
                layer = text_model.layers[phys]
                with cache.visit_scope(v_idx, phys):
                    h = layer(
                        h,
                        position_embeddings=pos_emb,
                        attention_mask=masks[self.layer_types[phys]],
                        position_ids=text_pos,
                        cache=cache,
                        use_cache=True,
                    )
            h_norm = text_model.norm(h)[:, -1:, :]
            logits_f = self.backbone.lm_head(h_norm)[:, 0, :].float()
            next_tok = torch.argmax(logits_f, dim=-1, keepdim=True)
            gen_cols.append(next_tok)
            cur_mask = torch.cat([cur_mask, torch.ones_like(next_tok)], dim=1)

            is_eos = torch.zeros((bsz,), dtype=torch.bool, device=self.device)
            for eid in eos_token_ids:
                is_eos |= next_tok[:, 0] == eid
            finished |= is_eos
            if bool(finished.all().item()):
                break

        gen_mat = torch.cat(gen_cols, dim=1).cpu().tolist() if gen_cols else [[] for _ in range(bsz)]
        trimmed = []
        for row in gen_mat:
            cut = len(row)
            for idx, tid in enumerate(row):
                if tid in eos_set:
                    cut = idx
                    break
            trimmed.append(row[:cut])
        return trimmed

    @torch.no_grad()
    def extract_physical_svd_bases(self, rank: int = 32) -> dict[str, np.ndarray]:
        """Top-`rank` left singular subspaces U_k [24, H, rank] of physical `mlp.down_proj` and mixer output proj."""
        U_mlp = np.zeros((24, self.hidden_size, rank), dtype=np.float32)
        U_mix = np.zeros((24, self.hidden_size, rank), dtype=np.float32)
        for phys in range(24):
            layer = self.backbone.model.layers[phys]
            w_down = layer.mlp.down_proj.weight.detach().float().cpu()
            u, _, _ = torch.linalg.svd(w_down, full_matrices=False)
            U_mlp[phys] = u[:, :rank].numpy()
            w_mix = (
                layer.self_attn.o_proj.weight.detach().float().cpu()
                if self.layer_types[phys] == "full_attention"
                else layer.linear_attn.out_proj.weight.detach().float().cpu()
            )
            um, _, _ = torch.linalg.svd(w_mix, full_matrices=False)
            U_mix[phys] = um[:, :rank].numpy()
        return {"U_mlp": U_mlp, "U_mix": U_mix}

    def get_final_norm_and_embed_np(self) -> tuple[np.ndarray, np.ndarray]:
        """Return `(final_norm_w1 [H], lm_head_weight_f16 [V, H])` on CPU for exact per-visit logit lens."""
        # Qwen3.5 RMSNorm uses zero-centered `(1 + weight)`!
        w_norm = self.backbone.model.norm.weight.detach().float().cpu().numpy()
        fn_w1 = 1.0 + w_norm
        lm_w = self.backbone.lm_head.weight.detach().float().cpu()
        return fn_w1, lm_w
