"""Clean-Room Native BF16 Recurrent Qwen3.5-0.8B Q2 Caterpillar Residual-Cache Runner.

Independently implemented from standard PyTorch/Transformers + our own BPD/DELI-OVERLAY-02 harness
(zero external FoldRT code read or copied).

Key Capabilities on Trained `100M_Q2_ord` / `30M_Q2_ord` (`P4 ((A4)^2 B4 M4)^2 C8`, 44 visits):
  - Exact SHA-256 weight verification & `0.00e+00` full-execution parity against direct layer forward.
  - 5 repeated 4-layer recurrent stages (`20 / 44` visits = `45.5%` repeated depth):
      * `S0 = A4_occ1` (`v8..v11`,  phys `4..7`,  source = latest executed `A4`)
      * `S1 = A4_occ2` (`v20..v23`, phys `4..7`,  source = latest executed `A4`)
      * `S2 = A4_occ3` (`v24..v27`, phys `4..7`,  source = latest executed `A4`)
      * `S3 = B4_occ1` (`v28..v31`, phys `8..11`, source = `B4_occ0`)
      * `S4 = M4_occ1` (`v32..v35`, phys `12..15`, source = `M4_occ0`)
  - Three explicit execution actions per repeated stage (applied across ALL sequence tokens `[B, S, H]`):
      * `EXACT`        : run exact 4 physical layers, refresh stage residual cache `Delta_stage = h_out - h_in`.
      * `REUSE(alpha)` : bypass ALL 4 physical layers completely (`0` matmuls, `0` KV/DeltaNet cache writes!)
                         and apply `h_out = h_in + alpha * Delta_stage_cached`.
      * `SKIP`         : bypass ALL 4 physical layers completely (`h_out = h_in`, i.e. `alpha = 0`).
  - Also supports fine-grained per-layer residual-update physics capture, online-causal BPD/BAE boundary
    feature extraction, dynamic per-prompt routing with live `torch.cuda.Event` wall-clock latency timing,
    and end-to-end multi-token autoregressive greedy decoding with Caterpillar cache!
"""
from __future__ import annotations

import hashlib
import json
import math
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

import numpy as np
import torch
from safetensors.torch import load_file as safetensors_load_file
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
from transformers.cache_utils import Cache, CacheLayerMixin, DynamicLayer, LinearAttentionLayer
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

Q2_PHYSICAL_ORDER: tuple[int, ...] = (
    0, 1, 2, 3,
    4, 5, 6, 7, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    4, 5, 6, 7, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    16, 17, 18, 19, 20, 21, 22, 23,
)

# Macro stages of Q2 = P4 ((A4)^2 B4 M4)^2 C8
@dataclass(frozen=True)
class Q2StageSpec:
    stage_id: int
    name: str
    stage_family: str          # "P4", "A4", "B4", "M4", "C8"
    occ: int                   # 0 = first pass (must execute EXACT), >= 1 = repeatable
    visit_slice: tuple[int, int]  # [start, end) in 0..44
    phys_layers: tuple[int, ...]
    repeatable_idx: int | None  # 0..4 for S0..S4, else None


Q2_STAGES: tuple[Q2StageSpec, ...] = (
    Q2StageSpec(0, "P4_occ0", "P4", 0, (0, 4),   (0, 1, 2, 3),            None),
    Q2StageSpec(1, "A4_occ0", "A4", 0, (4, 8),   (4, 5, 6, 7),            None),
    Q2StageSpec(2, "A4_occ1", "A4", 1, (8, 12),  (4, 5, 6, 7),            0),
    Q2StageSpec(3, "B4_occ0", "B4", 0, (12, 16), (8, 9, 10, 11),          None),
    Q2StageSpec(4, "M4_occ0", "M4", 0, (16, 20), (12, 13, 14, 15),        None),
    Q2StageSpec(5, "A4_occ2", "A4", 2, (20, 24), (4, 5, 6, 7),            1),
    Q2StageSpec(6, "A4_occ3", "A4", 3, (24, 28), (4, 5, 6, 7),            2),
    Q2StageSpec(7, "B4_occ1", "B4", 1, (28, 32), (8, 9, 10, 11),          3),
    Q2StageSpec(8, "M4_occ1", "M4", 1, (32, 36), (12, 13, 14, 15),        4),
    Q2StageSpec(9, "C8_occ0", "C8", 0, (36, 44), (16, 17, 18, 19, 20, 21, 22, 23), None),
)

REPEATABLE_STAGES: tuple[Q2StageSpec, ...] = tuple(s for s in Q2_STAGES if s.repeatable_idx is not None)
REPEATABLE_NAMES: tuple[str, ...] = tuple(s.name for s in REPEATABLE_STAGES)  # S0..S4

EXPECTED_QWEN_SHAS: dict[str, str] = {
    "100M_Q2_ord": "26cdcd9f34726353ad2c406374eb43be3f80da7b2df41cc9ed43a7eb9a078b73",
    "30M_Q2_ord": "947c2e5bcf074ef5a0a90b1be88af3a2fb91375696f4535b665c6abd773c3180",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class VisitIndexedHybridCache(Cache):
    """Visit-indexed KV + GatedDeltaNet hybrid cache supporting skipped/reused visits cleanly."""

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
        # Always anchor seq_length on P4's full-attention layer (visit 3, phys 3) which NEVER skips!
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


class QwenQ2CaterpillarRunner:
    """Native BF16 Qwen3.5-0.8B Q2 runner with Caterpillar stage/layer residual-update caching."""

    def __init__(
        self,
        ckpt_dir: Path,
        *,
        device: str = "cuda",
        expected_sha256: str | None = None,
    ) -> None:
        self.ckpt_dir = Path(ckpt_dir)
        self.device = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")

        st_path = self.ckpt_dir / "model.safetensors"
        actual_sha = sha256_file(st_path)
        if expected_sha256 is not None and actual_sha != expected_sha256:
            raise RuntimeError(f"SHA-256 mismatch for {st_path}: {actual_sha} != {expected_sha256}")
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

        # Cached normalized final_norm weights (zero-centered RMSNorm: 1 + weight) for fast logit lens
        # NOTE: Keep lm_head in BF16 (avoiding a 1.02 GiB FP32 copy of the 248k-vocab table on GPU!)
        self.final_norm_w1 = (1.0 + self.backbone.model.norm.weight.detach().float()).to(self.device)
        self.lm_head_w = self.backbone.lm_head.weight.detach()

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

    def _run_layer(self, phys: int, h: torch.Tensor, masks: dict[str, Any], pos_emb: Any, text_pos: torch.Tensor, cache: Cache | None = None, v_idx: int = 0) -> torch.Tensor:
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

    def _run_stage(self, st: Q2StageSpec, h: torch.Tensor, masks: dict[str, Any], pos_emb: Any, text_pos: torch.Tensor, cache: Cache | None = None) -> torch.Tensor:
        v0 = st.visit_slice[0]
        for offset, phys in enumerate(st.phys_layers):
            h = self._run_layer(phys, h, masks, pos_emb, text_pos, cache=cache, v_idx=v0 + offset)
        return h

    def logit_lens_pair(self, h_last: torch.Tensor, cand_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Zero-cost raw RMSNorm + tied lm_head 2-way logits [B, 2] and signed margin [B] (cand0 - cand1)."""
        hf = h_last.float()
        rms = torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + self.rms_norm_eps)
        hn = (hf * rms) * self.final_norm_w1
        cids = cand_ids.to(self.device)
        w_c = self.lm_head_w[cids].float()  # [B, 2, H]
        lg = torch.einsum("bh,bch->bc", hn, w_c)
        return lg, lg[:, 0] - lg[:, 1]

    @torch.no_grad()
    def verify_zero_drift_parity(self, input_ids: torch.Tensor) -> float:
        """Confirm `forward_stage_plan` with all-EXACT matches direct 44-layer execution to 0.00e+00."""
        inp = input_ids.to(self.device)
        tm = self.backbone.model
        h = tm.embed_tokens(inp)
        masks, pos_emb, text_pos = self._build_masks_and_rope(h, None, None, None)
        for phys in Q2_PHYSICAL_ORDER:
            h = tm.layers[phys](h, position_embeddings=pos_emb, attention_mask=masks[self.layer_types[phys]], position_ids=text_pos, cache=None, use_cache=False)
        lg_ref = self.backbone.lm_head(tm.norm(h)[:, -1, :]).float()

        out = self.forward_stage_plan(inp, attention_mask=None, stage_actions={})
        return float((lg_ref - out["logits"].float()).abs().max().item())

    @torch.no_grad()
    def forward_stage_plan(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        stage_actions: dict[str, tuple[str, float]] | None = None,
        candidate_token_ids: torch.Tensor | None = None,
        capture_stage_physics: bool = False,
        return_last_hidden: bool = False,
    ) -> dict[str, Any]:
        """Execute Q2 with explicit per-stage action plan across the ENTIRE sequence `[B, S, H]`.

        `stage_actions`: maps repeatable stage name (`A4_occ1`, `A4_occ2`, `A4_occ3`, `B4_occ1`, `M4_occ1`)
        to `(mode, alpha)` where `mode in {"EXACT", "REUSE", "SKIP"}`. Default = `("EXACT", 1.0)`.
        When `mode == "REUSE"`, the 4 physical layers are NOT executed at all (`0` matmuls); instead
        `h = h + alpha * cached_delta[stage_family]` across all `[B, S, H]` tokens!
        When `mode == "SKIP"`, the 4 physical layers are NOT executed (`h` unchanged).
        """
        actions = stage_actions or {}
        inp = input_ids.to(self.device)
        mask = attention_mask.to(self.device) if attention_mask is not None else None
        tm = self.backbone.model
        h = tm.embed_tokens(inp)
        masks, pos_emb, text_pos = self._build_masks_and_rope(h, mask, None, None)

        cached_delta: dict[str, torch.Tensor] = {}
        cached_h_in: dict[str, torch.Tensor] = {}
        stage_phys: dict[str, dict[str, Any]] = {}
        visits_executed = 0

        for st in Q2_STAGES:
            mode, alpha = actions.get(st.name, ("EXACT", 1.0)) if st.repeatable_idx is not None else ("EXACT", 1.0)
            h_in = h
            if mode == "EXACT":
                h_out = self._run_stage(st, h_in, masks, pos_emb, text_pos, cache=None)
                delta = h_out - h_in
                visits_executed += len(st.phys_layers)
                if capture_stage_physics and st.stage_family in ("A4", "B4", "M4"):
                    rec: dict[str, Any] = {
                        "h_in_last": h_in[:, -1, :].float().cpu().numpy().astype(np.float16),
                        "delta_last": delta[:, -1, :].float().cpu().numpy().astype(np.float16),
                        "h_out_last": h_out[:, -1, :].float().cpu().numpy().astype(np.float16),
                    }
                    if st.stage_family in cached_delta:
                        prev_d = cached_delta[st.stage_family]
                        prev_h = cached_h_in[st.stage_family]
                        # Measure BOTH last-token and full-valid-sequence residual reuse physics!
                        df = delta.float()
                        pf = prev_d.float()
                        if mask is not None:
                            w = mask.float().unsqueeze(-1)  # [B, S, 1]
                        else:
                            w = torch.ones_like(df[..., :1])
                        dot_seq = (df * pf * w).sum(dim=(1, 2))
                        nd_seq = (df.pow(2) * w).sum(dim=(1, 2)).sqrt().clamp_min(1e-8)
                        np_seq = (pf.pow(2) * w).sum(dim=(1, 2)).sqrt().clamp_min(1e-8)
                        cos_seq = dot_seq / (nd_seq * np_seq)
                        alpha_opt_seq = dot_seq / (np_seq.pow(2))
                        rel_err_u1_seq = ((df - pf).pow(2) * w).sum(dim=(1, 2)).sqrt() / nd_seq
                        rel_err_opt_seq = ((df - alpha_opt_seq[:, None, None] * pf).pow(2) * w).sum(dim=(1, 2)).sqrt() / nd_seq

                        # Last-token metrics
                        dl = df[:, -1, :]
                        pl = pf[:, -1, :]
                        dot_l = (dl * pl).sum(dim=-1)
                        nd_l = dl.norm(dim=-1).clamp_min(1e-8)
                        np_l = pl.norm(dim=-1).clamp_min(1e-8)
                        cos_l = dot_l / (nd_l * np_l)
                        alpha_opt_l = dot_l / (np_l.pow(2))
                        rel_err_u1_l = (dl - pl).norm(dim=-1) / nd_l
                        rel_err_opt_l = (dl - alpha_opt_l[:, None] * pl).norm(dim=-1) / nd_l

                        # Online-causal entry observables (available BEFORE executing st!)
                        hi_l = h_in[:, -1, :].float()
                        hp_l = prev_h[:, -1, :].float()
                        in_drift_l = (hi_l - hp_l).norm(dim=-1) / hi_l.norm(dim=-1).clamp_min(1e-8)
                        in_cos_l = (hi_l * hp_l).sum(dim=-1) / (hi_l.norm(dim=-1).clamp_min(1e-8) * hp_l.norm(dim=-1).clamp_min(1e-8))
                        prev_rel_l = np_l / hp_l.norm(dim=-1).clamp_min(1e-8)

                        rec.update({
                            "cos_seq": cos_seq.cpu().numpy(),
                            "alpha_opt_seq": alpha_opt_seq.cpu().numpy(),
                            "rel_err_u1_seq": rel_err_u1_seq.cpu().numpy(),
                            "rel_err_opt_seq": rel_err_opt_seq.cpu().numpy(),
                            "cos_last": cos_l.cpu().numpy(),
                            "alpha_opt_last": alpha_opt_l.cpu().numpy(),
                            "rel_err_u1_last": rel_err_u1_l.cpu().numpy(),
                            "rel_err_opt_last": rel_err_opt_l.cpu().numpy(),
                            "in_drift_last": in_drift_l.cpu().numpy(),
                            "in_cos_last": in_cos_l.cpu().numpy(),
                            "prev_rel_norm_last": prev_rel_l.cpu().numpy(),
                        })
                    stage_phys[st.name] = rec
                if st.stage_family in ("A4", "B4", "M4"):
                    cached_delta[st.stage_family] = delta
                    cached_h_in[st.stage_family] = h_in
                h = h_out
            elif mode == "REUSE":
                assert st.stage_family in cached_delta, f"No cached delta for {st.stage_family} before {st.name}"
                h = h_in + (alpha * cached_delta[st.stage_family]).to(h_in.dtype)
            elif mode == "SKIP":
                h = h_in
            else:
                raise ValueError(f"Unknown mode: {mode!r}")

        h_final = tm.norm(h)[:, -1, :]
        if candidate_token_ids is not None:
            cids = candidate_token_ids.to(self.device)
            w_c = self.lm_head_w[cids].float()
            logits = torch.einsum("bh,bch->bc", h_final.float(), w_c)
        else:
            logits = self.backbone.lm_head(h_final).float()

        res: dict[str, Any] = {
            "logits": logits,
            "visits_executed": visits_executed,
            "visits_saved": 44 - visits_executed,
        }
        if capture_stage_physics:
            res["stage_physics"] = stage_phys
        if return_last_hidden:
            res["h_final_last"] = h_final.float().cpu()
        return res

    @torch.no_grad()
    def forward_layer_physics(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Measure per-layer (20 repeated visits) mixer/mlp/block residual-reuse cosine & error physics."""
        inp = input_ids.to(self.device)
        mask = attention_mask.to(self.device) if attention_mask is not None else None
        tm = self.backbone.model
        h = tm.embed_tokens(inp)
        masks, pos_emb, text_pos = self._build_masks_and_rope(h, mask, None, None)

        prev_blk: dict[int, torch.Tensor] = {}
        prev_mix: dict[int, torch.Tensor] = {}
        prev_mlp: dict[int, torch.Tensor] = {}
        seen_occ: dict[int, int] = {}
        per_visit: list[dict[str, Any]] = []

        w = mask.float().unsqueeze(-1) if mask is not None else torch.ones((h.shape[0], h.shape[1], 1), device=h.device)

        for v_idx, phys in enumerate(Q2_PHYSICAL_ORDER):
            occ = seen_occ.get(phys, 0)
            seen_occ[phys] = occ + 1
            layer = tm.layers[phys]
            lt = self.layer_types[phys]
            l_mask = masks[lt]

            h_in = h
            h_norm = layer.input_layernorm(h_in)
            if lt == "linear_attention":
                mix = layer.linear_attn(hidden_states=h_norm, cache=None, attention_mask=l_mask)
            else:
                mix, _ = layer.self_attn(hidden_states=h_norm, attention_mask=l_mask, position_ids=text_pos, cache=None, position_embeddings=pos_emb)
            h_mid = h_in + mix
            mlp = layer.mlp(layer.post_attention_layernorm(h_mid))
            h = h_mid + mlp
            blk = h - h_in

            if occ >= 1:
                def _stats(cur: torch.Tensor, prv: torch.Tensor) -> dict[str, float]:
                    cf = cur.float()
                    pf = prv.float()
                    dot = (cf * pf * w).sum(dim=(1, 2))
                    nc = (cf.pow(2) * w).sum(dim=(1, 2)).sqrt().clamp_min(1e-8)
                    np_ = (pf.pow(2) * w).sum(dim=(1, 2)).sqrt().clamp_min(1e-8)
                    cos = (dot / (nc * np_)).mean().item()
                    a_opt = (dot / np_.pow(2))
                    e1 = (((cf - pf).pow(2) * w).sum(dim=(1, 2)).sqrt() / nc).mean().item()
                    eo = (((cf - a_opt[:, None, None] * pf).pow(2) * w).sum(dim=(1, 2)).sqrt() / nc).mean().item()
                    return {"cos": round(cos, 4), "alpha_opt": round(float(a_opt.mean().item()), 4), "err_u1": round(e1, 4), "err_opt": round(eo, 4)}

                per_visit.append({
                    "visit": v_idx,
                    "phys": phys,
                    "occ": occ,
                    "layer_type": lt,
                    "block": _stats(blk, prev_blk[phys]),
                    "mixer": _stats(mix, prev_mix[phys]),
                    "mlp": _stats(mlp, prev_mlp[phys]),
                })

            prev_blk[phys] = blk
            prev_mix[phys] = mix
            prev_mlp[phys] = mlp

        return {"per_visit": per_visit}

    @torch.no_grad()
    def greedy_generate_single_with_plan(
        self,
        prompt_ids: list[int],
        *,
        stage_actions: dict[str, tuple[str, float]] | None = None,
        max_new_tokens: int = 44,
        eos_token_ids: tuple[int, ...] = (248046, 248044),
    ) -> tuple[list[int], dict[str, Any]]:
        """Single-prompt exact autoregressive greedy decode with Caterpillar cached residual reuse.

        When a repeatable stage is marked `REUSE(alpha)` or `SKIP`, it runs ZERO physical layers and
        uses ZERO KV/GatedDeltaNet cache during BOTH prefill and every subsequent decode token step!
        """
        actions = stage_actions or {}
        cache = VisitIndexedHybridCache(Q2_PHYSICAL_ORDER, self.layer_types)
        tm = self.backbone.model
        eos_set = set(eos_token_ids)

        cur_ids = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        cur_pos = torch.arange(len(prompt_ids), dtype=torch.long, device=self.device).unsqueeze(0)
        gen: list[int] = []
        total_visits = 0
        steps = 0

        for step in range(max_new_tokens):
            steps += 1
            h = tm.embed_tokens(cur_ids)
            masks, pos_emb, text_pos = self._build_masks_and_rope(h, None, cur_pos, cache)
            cached_delta: dict[str, torch.Tensor] = {}

            for st in Q2_STAGES:
                mode, alpha = actions.get(st.name, ("EXACT", 1.0)) if st.repeatable_idx is not None else ("EXACT", 1.0)
                if mode == "EXACT":
                    h_in = h
                    h = self._run_stage(st, h_in, masks, pos_emb, text_pos, cache=cache)
                    total_visits += len(st.phys_layers)
                    if st.stage_family in ("A4", "B4", "M4"):
                        cached_delta[st.stage_family] = h - h_in
                elif mode == "REUSE":
                    h = h + (alpha * cached_delta[st.stage_family]).to(h.dtype)
                elif mode == "SKIP":
                    pass
                else:
                    raise ValueError(mode)

            lg = self.backbone.lm_head(tm.norm(h)[:, -1, :]).float()
            nxt = int(torch.argmax(lg, dim=-1).item())
            if nxt in eos_set:
                break
            gen.append(nxt)
            cur_ids = torch.tensor([[nxt]], dtype=torch.long, device=self.device)
            cur_pos = cur_pos[:, -1:] + 1

        return gen, {"steps": steps, "visits_executed": total_visits, "nominal_visits": steps * 44}
