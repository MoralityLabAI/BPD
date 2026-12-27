#!/usr/bin/env python3
"""BAE-05-NANBEIGE Live Prospective BF16 Execution Runner (Nanbeige/Nanbeige4.2-3B @ b82e54bd).

Executes the complete prospective WP2 -> WP3 -> WP4 protocol inside ONE exclusive measured
VRAMorama lease on RTX 5080 BF16:
  - Phase 0: Fail-closed Astra lock + 12-file SHA-256 check + VRAMorama exclusive gate +
             measured BF16 forward/backward headroom gate (emits bf16_feasibility_blocker.json
             on OOM; NEVER silently falls back to quantized gradients!).
  - Phase 1 (WP2): Readout-blind calibration geometry (`36` roots = `18` chart + `18` derivative)
             on `Nanbeige4.2-3B` native 2 full stack exits (`v=21_norm`, `v=43_norm`) & 4 macro-visits
             (`v=10, 21_norm, 32, 43_norm`). Computes exact dual-metric central-difference Pass-1
             Jacobian conformal distortion (separating rotation `Q` from anisotropy `S` & Astra's
             `delta`, `rank_loss`), exact analytic inter-loop `NanbeigeRMSNorm` Jacobian, Astra's
             bounded reuse `U, V, C, K`, and evaluates Astra's frozen prior forecast (`Dense@256B`,
             `PCA@512B`) + frozen ordinal rule + defect-suppressed ablation BEFORE fitting observers!
  - Phase 2 (Harvest): Streaming frozen-weight activation + exact BF16 VJP adjoint harvest on
             `train` (`60` roots / `240` plays) and `dev` (`32` roots / `128` plays + `32` decoy probes),
             then (after locking dev) `confirmation` (`32` roots / `128` plays + `32` decoy probes).
  - Phase 3 (WP3): Full observer tournament at `256 B` & `512 B` exact wire bytes (`sae_per_visit`,
             `pca_traj`, `pca_per_visit`, `bae_dense`, `bae_dense_nogramian`, Astra's separately
             preregistered `c_bae_experimental`, `sct_bae`, `bae_looped_fwd_only`, `looped_bibae`,
             `positron_flat_lin`, `sae_topk_vjp_head`, cross-root `ctrl_shuffled_visit`,
             `ctrl_random_haar`, `ctrl_random_k_sham`), PLUS separate Tier-B matched-parameter/FLOP
             iso-compute suite, PLUS `R=4` macro-visit Inkling transfer suite!
  - Phase 4 (WP4): Live frozen BF16 verification (`torch.no_grad()`, ZERO test-time backward!):
             simultaneous 2-exit replay TV, Pass-0 single-site continuation TV, tangent fidelity
             (`R^2(H)`, `R^2(lam)`, `cos`, `Fc`), live top-k (`k=1,2,4,8`) counterfactual margin
             recovery vs full-state ceiling, true semantic flips on BOTH original & meaning-preserving
             rewrites, rewrite invariance, off-target decoy specificity, and strictly separate GAUGE-05
             classification competence & output-confidence controls (`conf_margin_top12`, `conf_p_top1`,
             `conf_neg_entropy`). Never infers general reliability or safety from intervention fidelity!
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from checkpoint_and_lsa_lock import (
    CANONICAL_HF_REPO,
    CANONICAL_HF_REVISION,
    NANBEIGE_ARCH,
    RECEIPTS_DIR,
    validate_astra_prediction_gate,
    verify_checkpoint_directory,
)
from codecs_and_observers import (
    ConformalBAEExperimental,
    DenseTrajBAE,
    FlatPositron,
    LoopedBiBAE,
    LoopedForwardBAE,
    TopKSAE,
    TopKSAEVJPHead,
    budget_layout_nanbeige,
    count_params,
    fp16_roundtrip_torch,
    holm_bonferroni,
    observer_flops_and_params,
    output_confidence_controls_np,
    pack_dense_fp16,
    pack_sparse_u16_fp16,
    paired_root_test,
    unpack_dense_fp16,
)
from geometry_and_conformal import (
    astra_defect_ablation_predict,
    astra_describe_trajectory,
    astra_ordinal_predict,
    astra_polar_metric,
    empirical_transition_jacobian_conformal,
    jacobian_conformal_metrics,
    predict_observer_regime,
    rmsnorm_jacobian_conformal,
    trajectory_redundancy_np,
)
from nanbeige_bf16_harness import check_vramorama_and_resource_gate
from stagecraft_roots import flatten_quad_plays, generate_bae05_stagecraft_cohort

TRUE_ID = int(NANBEIGE_ARCH["true_token_id"])    # 5702 ("True")
FALSE_ID = int(NANBEIGE_ARCH["false_token_id"])  # 8457 ("False")
D_HIDDEN = int(NANBEIGE_ARCH["hidden_size"])     # 3072
N_LAYERS = int(NANBEIGE_ARCH["num_hidden_layers_physical"])  # 22
N_LOOPS = int(NANBEIGE_ARCH["num_loops"])        # 2


def _write_json(path: Path, obj: dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(obj, indent=2, sort_keys=True) + "\n"
    path.write_text(txt, encoding="utf-8", newline="\n")
    return hashlib.sha256(txt.encode("utf-8")).hexdigest()


def _hash_model_weights(model: nn.Module) -> str:
    """Deterministic SHA-256 over all frozen model parameters (reads BF16 raw bytes in streaming chunks)."""
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters(), key=lambda kv: kv[0]):
        h.update(name.encode("utf-8"))
        # Read raw bytes cleanly via uint8 view on CPU in chunks to avoid RAM spike
        t_cpu = p.detach().cpu().contiguous().view(torch.uint8)
        h.update(t_cpu.numpy().tobytes())
    return h.hexdigest()


# =============================================================================
# 1. Exact 2-Pass Nanbeige4.2-3B Forward / Splice / Continuation / Adjoint Wrapper
# =============================================================================

def _prepare_batch(tok: Any, prompts: list[str], device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pad_id = int(tok.pad_token_id or 0)
    pids = [tok.encode(p, add_special_tokens=False) for p in prompts]
    S = max(len(p) for p in pids)
    B = len(prompts)
    input_ids = torch.full((B, S), pad_id, dtype=torch.long, device=device)
    attn_mask = torch.zeros((B, S), dtype=torch.long, device=device)
    for bi, p in enumerate(pids):
        L = len(p)
        input_ids[bi, S - L :] = torch.tensor(p, dtype=torch.long, device=device)
        attn_mask[bi, S - L :] = 1
    pos_ids = (attn_mask.long().cumsum(-1) - 1).clamp_min(0)
    return input_ids, attn_mask, pos_ids


def _nanbeige_causal_mask(model: Any, attn_mask: torch.Tensor, inputs_embeds: torch.Tensor, cache_pos: torch.Tensor) -> Any:
    return model.model._update_causal_mask(attn_mask, inputs_embeds, cache_pos, None, False)


def nanbeige_exact_2pass_forward(
    model: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    position_ids: torch.Tensor,
    *,
    splices_last_tok: dict[str, torch.Tensor] | None = None,
    leaf_perturb_last_tok: bool = False,
    use_checkpoint: bool = False,
    return_p0_seq: bool = False,
) -> dict[str, Any]:
    """Exact replica of Nanbeige4.2-3B `NanbeigeForCausalLM.forward(use_cache=False)` with surgical
    out-of-place last-token capture, splicing, exact BF16 gradient checkpointing, and leaf adjoints.

    Sites (last token position `[:, -1, :]`):
      - `p0_L10`      : loop 0, layer 10 output
      - `p0_L21_pre`  : loop 0, layer 21 output (pre-InterLoopRMSNorm)
      - `p0_L21_norm` : loop 0, `model.norm` output (exact Markovian boundary entering loop 1!)
      - `p1_L10`      : loop 1, layer 10 output
      - `p1_L21_pre`  : loop 1, layer 21 output (pre-final RMSNorm)
      - `p1_L21_norm` : loop 1, `model.norm` output (exact `lm_head` input!)
    """
    m = model.model
    B, S = input_ids.shape
    inputs_embeds = m.embed_tokens(input_ids)
    cache_pos = torch.arange(0, S, device=input_ids.device)
    causal_mask = _nanbeige_causal_mask(model, attention_mask, inputs_embeds, cache_pos)

    sp = splices_last_tok or {}
    leaves: dict[str, torch.Tensor] = {}
    caps: dict[str, torch.Tensor] = {}
    p0_norm_seq_out: torch.Tensor | None = None

    def _inject_last(hs: torch.Tensor, name: str) -> torch.Tensor:
        if name in sp:
            rep = sp[name].to(device=hs.device, dtype=hs.dtype)
            # Out-of-place splice at last token only
            hs = torch.cat([hs[:, :-1, :], rep.unsqueeze(1)], dim=1)
        if leaf_perturb_last_tok:
            delta = torch.zeros((B, D_HIDDEN), dtype=hs.dtype, device=hs.device, requires_grad=True)
            leaves[name] = delta
            pad_zero = torch.zeros_like(hs[:, :-1, :])
            hs = hs + torch.cat([pad_zero, delta.unsqueeze(1)], dim=1)
        return hs

    def _run_layer(layer: nn.Module, hs: torch.Tensor, loop_idx: int) -> torch.Tensor:
        if use_checkpoint and torch.is_grad_enabled() and hs.requires_grad:
            def _fn(x: torch.Tensor) -> torch.Tensor:
                out = layer(
                    x,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    past_key_value=None,
                    output_attentions=False,
                    use_cache=False,
                    cache_position=cache_pos,
                    loop_idx=loop_idx,
                )
                return out[0]
            return torch.utils.checkpoint.checkpoint(_fn, hs, use_reentrant=False)
        out = layer(
            hs,
            attention_mask=causal_mask,
            position_ids=position_ids,
            past_key_value=None,
            output_attentions=False,
            use_cache=False,
            cache_position=cache_pos,
            loop_idx=loop_idx,
        )
        return out[0]

    hidden_states = inputs_embeds
    for loop_idx in range(N_LOOPS):
        for layer_idx, layer in enumerate(m.layers):
            hidden_states = _run_layer(layer, hidden_states, loop_idx)
            if layer_idx == 10:
                key = f"p{loop_idx}_L10"
                hidden_states = _inject_last(hidden_states, key)
                caps[key] = hidden_states[:, -1, :]
            elif layer_idx == N_LAYERS - 1:
                caps[f"p{loop_idx}_L21_pre"] = hidden_states[:, -1, :]
        hidden_states = m.norm(hidden_states)
        norm_key = f"p{loop_idx}_L21_norm"
        hidden_states = _inject_last(hidden_states, norm_key)
        caps[norm_key] = hidden_states[:, -1, :]
        if loop_idx == 0 and return_p0_seq:
            p0_norm_seq_out = hidden_states.detach()

    logits_last = model.lm_head(hidden_states[:, -1, :]).float()
    margin = logits_last[:, TRUE_ID] - logits_last[:, FALSE_ID]
    res: dict[str, Any] = {
        "caps": caps,
        "leaves": leaves,
        "logits_last": logits_last,
        "margin": margin,
    }
    if return_p0_seq:
        res["p0_norm_seq"] = p0_norm_seq_out
        res["causal_mask"] = causal_mask
        res["cache_pos"] = cache_pos
    return res


def nanbeige_pass1_continuation_from_p0_seq(
    model: Any,
    p0_norm_seq: torch.Tensor,
    causal_mask: Any,
    position_ids: torch.Tensor,
    cache_pos: torch.Tensor,
    new_last_tok: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run ONLY Pass 1 (22 layers + norm) from a modified loop-0 exit state at last token.

    Because Nanbeige4.2-3B is Markovian across loops (use_cache=False, zero cross-pass skip states),
    this is exact for both single-site Pass-0 continuation TV AND exact central-difference Pass-1
    Jacobians (p0_L21_norm -> p1_L21_norm) at 2x speed!
    """
    m = model.model
    hs = torch.cat([p0_norm_seq[:, :-1, :], new_last_tok.to(p0_norm_seq.dtype).unsqueeze(1)], dim=1)
    for layer in m.layers:
        hs = layer(
            hs,
            attention_mask=causal_mask,
            position_ids=position_ids,
            past_key_value=None,
            output_attentions=False,
            use_cache=False,
            cache_position=cache_pos,
            loop_idx=1,
        )[0]
    hs = m.norm(hs)
    p1_last = hs[:, -1, :].float()
    logits_last = model.lm_head(hs[:, -1, :]).float()
    return p1_last, logits_last


# =============================================================================
# 2. Phase 0 — Feasibility & Parity Gate (Fail-Closed BF16, No Quantized Fallback)
# =============================================================================

def run_phase0_feasibility_and_parity(
    model: Any,
    tok: Any,
    sample_prompt: str,
    device: torch.device,
) -> dict[str, Any]:
    """Verify RoPE, exact 2-pass wrapper parity, identity splice, ablation, and BF16 backward VRAM."""
    # 1. RoPE inv_freq exactness across all 22 layers (rope_theta = 70_000_000)
    expected_inv = 1.0 / (
        float(model.config.rope_theta)
        ** (torch.arange(0, int(model.config.head_dim), 2, dtype=torch.float64) / float(model.config.head_dim))
    )
    max_rope_err = 0.0
    for layer in model.model.layers:
        layer.self_attn._init_rope()
        layer.self_attn.rotary_emb.to(device)
        inv = layer.self_attn.rotary_emb.inv_freq.detach().cpu().double()
        max_rope_err = max(max_rope_err, float(torch.max(torch.abs(inv - expected_inv)).item()))
    assert max_rope_err <= 1e-6, f"RoPE inv_freq mismatch: {max_rope_err}"

    input_ids, attn_mask, pos_ids = _prepare_batch(tok, [sample_prompt], device)
    seq_len = int(input_ids.shape[1])

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    vram_weights_mib = round(torch.cuda.memory_allocated() / (1024**2), 2)

    # 2. Stock vs wrapper parity & identity splice parity & Pass-1 continuation parity
    with torch.no_grad():
        stock_base = model.model(
            input_ids=input_ids,
            attention_mask=attn_mask,
            position_ids=pos_ids,
            use_cache=False,
        )
        stock_h_last = stock_base.last_hidden_state[:, -1, :]
        stock_logits_2d = model.lm_head(stock_h_last).float()
        stock_logits_3d = model.lm_head(stock_base.last_hidden_state)[:, -1, :].float()
        wrap_out = nanbeige_exact_2pass_forward(
            model, input_ids, attn_mask, pos_ids, return_p0_seq=True
        )
        wrapper_hidden_max_diff = float(torch.max(torch.abs(stock_h_last.float() - wrap_out["caps"]["p1_L21_norm"].float())).item())
        wrapper_max_diff = float(torch.max(torch.abs(stock_logits_2d - wrap_out["logits_last"])).item())
        gemm3d_vs_gemv2d_max_diff = float(torch.max(torch.abs(stock_logits_3d - stock_logits_2d)).item())
        p_3d = F.softmax(stock_logits_3d, dim=-1)
        p_2d = F.softmax(stock_logits_2d, dim=-1)
        gemm3d_vs_gemv2d_tv = float(0.5 * torch.abs(p_3d - p_2d).sum().item())

        # Identity splice at all 4 locked sites
        id_splices = {k: wrap_out["caps"][k].detach() for k in ("p0_L10", "p0_L21_norm", "p1_L10", "p1_L21_norm")}
        id_out = nanbeige_exact_2pass_forward(model, input_ids, attn_mask, pos_ids, splices_last_tok=id_splices)
        identity_splice_diff = float(torch.max(torch.abs(wrap_out["logits_last"] - id_out["logits_last"])).item())

        # Pass-1 continuation parity
        p1_cont, logits_cont = nanbeige_pass1_continuation_from_p0_seq(
            model, wrap_out["p0_norm_seq"], wrap_out["causal_mask"], pos_ids, wrap_out["cache_pos"], wrap_out["caps"]["p0_L21_norm"]
        )
        pass1_cont_diff = float(torch.max(torch.abs(wrap_out["logits_last"] - logits_cont)).item())

        # Exact C_0 causal invariance check: simultaneous last-token splice of [p0_L21_norm, p1_L21_norm]
        # equals direct lm_head(p1_L21_norm) because causal attention prevents last-token p0 from reaching earlier tokens!
        pert_p0 = wrap_out["caps"]["p0_L21_norm"] * 0.7
        pert_p1 = wrap_out["caps"]["p1_L21_norm"] * 0.9
        sim_full = nanbeige_exact_2pass_forward(
            model, input_ids, attn_mask, pos_ids,
            splices_last_tok={"p0_L21_norm": pert_p0, "p1_L21_norm": pert_p1},
        )["logits_last"]
        sim_direct = model.lm_head(pert_p1).float()
        sim2exit_vs_lm_head_diff = float(torch.max(torch.abs(sim_full - sim_direct)).item())

        # Zero-ablation efficacy at p0_L21_norm
        zero_out = nanbeige_exact_2pass_forward(
            model, input_ids, attn_mask, pos_ids,
            splices_last_tok={"p0_L21_norm": torch.zeros_like(wrap_out["caps"]["p0_L21_norm"])},
        )
        zero_ablation_max_shift = float(torch.max(torch.abs(wrap_out["logits_last"] - zero_out["logits_last"])).item())
        vram_fwd_peak_mib = round(torch.cuda.max_memory_allocated() / (1024**2), 2)

    assert wrapper_hidden_max_diff <= 1e-4, f"Wrapper hidden parity failed: {wrapper_hidden_max_diff}"
    assert wrapper_max_diff <= 1e-4, f"Wrapper 2D-lm_head parity failed: {wrapper_max_diff}"
    assert gemm3d_vs_gemv2d_tv <= 1e-2, f"BF16 3D-vs-2D lm_head TV unexpectedly large: {gemm3d_vs_gemv2d_tv}"
    assert identity_splice_diff <= 1e-4, f"Identity splice parity failed: {identity_splice_diff}"
    assert pass1_cont_diff <= 1e-4, f"Pass-1 continuation parity failed: {pass1_cont_diff}"
    assert sim2exit_vs_lm_head_diff <= 1e-4, f"C_0 simultaneous-2exit causal invariance check failed: {sim2exit_vs_lm_head_diff}"
    assert zero_ablation_max_shift > 0.5, f"Zero ablation hook ineffective: {zero_ablation_max_shift}"

    # 3. BF16 exact activation-adjoint backward feasibility gate (try exact gradient checkpointing!)
    use_ckpt = True
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        with torch.enable_grad():
            b_out = nanbeige_exact_2pass_forward(
                model, input_ids, attn_mask, pos_ids, leaf_perturb_last_tok=True, use_checkpoint=True
            )
            leaf_keys = ("p0_L10", "p0_L21_norm", "p1_L10", "p1_L21_norm")
            grads = torch.autograd.grad(b_out["margin"].sum(), [b_out["leaves"][k] for k in leaf_keys])
            grad_norms = {k: round(float(g.float().norm().item()), 6) for k, g in zip(leaf_keys, grads)}
            vram_bwd_ckpt_peak_mib = round(torch.cuda.max_memory_allocated() / (1024**2), 2)
    except torch.cuda.OutOfMemoryError as oom:
        blocker = {
            "schema": "bae05-bf16-feasibility-blocker-v1",
            "status": "MEASURED_BF16_BACKWARD_FEASIBILITY_BLOCKER",
            "model": CANONICAL_HF_REPO,
            "revision": CANONICAL_HF_REVISION,
            "seq_len_tested": seq_len,
            "batch_size_tested": 1,
            "exact_bf16_checkpointing_attempted": True,
            "quantized_gradient_fallback_attempted": False,
            "vram_weights_mib": vram_weights_mib,
            "vram_fwd_peak_mib": vram_fwd_peak_mib,
            "peak_allocated_at_oom_mib": round(torch.cuda.max_memory_allocated() / (1024**2), 2),
            "error": str(oom),
        }
        _write_json(RECEIPTS_DIR / "bf16_feasibility_blocker.json", blocker)
        raise SystemExit(3)

    # Check directional FD vs BF16 VJP cosine at p0_L21_norm (scale step to BF16-safe 2% of state norm!)
    g_p0 = grads[1][0].detach().float()
    v_dir = g_p0 / g_p0.norm().clamp_min(1e-8)
    p0_norm_val = float(wrap_out["caps"]["p0_L21_norm"].float().norm().item())
    eps_fd = max(0.02 * p0_norm_val, 0.25)
    with torch.no_grad():
        _, lg_p = nanbeige_pass1_continuation_from_p0_seq(
            model, wrap_out["p0_norm_seq"], wrap_out["causal_mask"], pos_ids, wrap_out["cache_pos"],
            wrap_out["caps"]["p0_L21_norm"] + eps_fd * v_dir.to(torch.bfloat16).unsqueeze(0),
        )
        _, lg_m = nanbeige_pass1_continuation_from_p0_seq(
            model, wrap_out["p0_norm_seq"], wrap_out["causal_mask"], pos_ids, wrap_out["cache_pos"],
            wrap_out["caps"]["p0_L21_norm"] - eps_fd * v_dir.to(torch.bfloat16).unsqueeze(0),
        )
        fd_slope = float(((lg_p[0, TRUE_ID] - lg_p[0, FALSE_ID]) - (lg_m[0, TRUE_ID] - lg_m[0, FALSE_ID])) / (2 * eps_fd))
        an_slope = float((g_p0 @ v_dir).item())
        vjp_fd_rel_err = abs(fd_slope - an_slope) / max(abs(an_slope), 1e-6)

    del b_out, grads
    torch.cuda.empty_cache()

    feas = {
        "schema": "bae05-bf16-feasibility-receipt-v1",
        "status": "BF16_FORWARD_AND_BACKWARD_FEASIBLE",
        "model": CANONICAL_HF_REPO,
        "revision": CANONICAL_HF_REVISION,
        "dtype": "bfloat16",
        "quantized_gradients_used": False,
        "use_exact_bf16_checkpointing": use_ckpt,
        "seq_len_probe": seq_len,
        "rope_inv_freq_max_abs_err": max_rope_err,
        "wrapper_hidden_vs_stock_max_diff": wrapper_hidden_max_diff,
        "wrapper_vs_stock_max_logit_diff": wrapper_max_diff,
        "bf16_3d_gemm_vs_2d_gemv_lm_head_max_diff": gemm3d_vs_gemv2d_max_diff,
        "bf16_3d_gemm_vs_2d_gemv_lm_head_tv": round(gemm3d_vs_gemv2d_tv, 6),
        "identity_splice_max_logit_diff": identity_splice_diff,
        "pass1_continuation_max_logit_diff": pass1_cont_diff,
        "c0_sim2exit_vs_lm_head_max_logit_diff": sim2exit_vs_lm_head_diff,
        "zero_ablation_p0_max_logit_shift": round(zero_ablation_max_shift, 4),
        "vram_weights_mib": vram_weights_mib,
        "vram_fwd_peak_mib": vram_fwd_peak_mib,
        "vram_bwd_ckpt_peak_mib": vram_bwd_ckpt_peak_mib,
        "probe_adjoint_norms": grad_norms,
        "vjp_vs_fd_slope_analytic": round(an_slope, 5),
        "vjp_vs_fd_slope_fd": round(fd_slope, 5),
        "vjp_vs_fd_rel_err": round(vjp_fd_rel_err, 5),
    }
    _write_json(RECEIPTS_DIR / "wp0_bf16_feasibility.json", feas)
    return feas


# =============================================================================
# 3. Streaming Activation & Adjoint Harvest
# =============================================================================

def harvest_plays(
    model: Any,
    tok: Any,
    plays: list[dict[str, Any]],
    device: torch.device,
    *,
    compute_adjoints: bool,
    fwd_batch_size: int = 1,
) -> dict[str, Any]:
    """Harvest 4 locked sites (`p0_L10, p0_L21_norm, p1_L10, p1_L21_norm`), `p0_L21_pre`,
    optional exact BF16 VJP adjoints (`batch_size=1`), and clean full-vocab confidence telemetry.
    """
    n = len(plays)
    H_4v = np.empty((n, 4, D_HIDDEN), dtype=np.float32)
    H_p0_pre = np.empty((n, D_HIDDEN), dtype=np.float32)
    G_4v = np.empty((n, 4, D_HIDDEN), dtype=np.float32) if compute_adjoints else None
    margins = np.empty(n, dtype=np.float32)
    logits_tf = np.empty((n, 2), dtype=np.float32)
    conf_m12 = np.empty(n, dtype=np.float32)
    conf_pt1 = np.empty(n, dtype=np.float32)
    conf_nent = np.empty(n, dtype=np.float32)
    top1_ids = np.empty(n, dtype=np.int64)

    site_keys = ("p0_L10", "p0_L21_norm", "p1_L10", "p1_L21_norm")
    bs = 1 if compute_adjoints else fwd_batch_size

    for start in range(0, n, bs):
        chunk = plays[start : start + bs]
        prompts = [c["prompt"] for c in chunk]
        input_ids, attn_mask, pos_ids = _prepare_batch(tok, prompts, device)
        B = len(chunk)

        if compute_adjoints:
            with torch.enable_grad():
                out = nanbeige_exact_2pass_forward(
                    model, input_ids, attn_mask, pos_ids, leaf_perturb_last_tok=True, use_checkpoint=True
                )
                grads = torch.autograd.grad(out["margin"].sum(), [out["leaves"][k] for k in site_keys])
                for si, g in enumerate(grads):
                    G_4v[start : start + B, si, :] = g.detach().float().cpu().numpy()
        else:
            with torch.no_grad():
                out = nanbeige_exact_2pass_forward(model, input_ids, attn_mask, pos_ids)

        for si, k in enumerate(site_keys):
            H_4v[start : start + B, si, :] = out["caps"][k].detach().float().cpu().numpy()
        H_p0_pre[start : start + B, :] = out["caps"]["p0_L21_pre"].detach().float().cpu().numpy()

        lg = out["logits_last"].detach().float()
        margins[start : start + B] = out["margin"].detach().float().cpu().numpy()
        logits_tf[start : start + B, 0] = lg[:, TRUE_ID].cpu().numpy()
        logits_tf[start : start + B, 1] = lg[:, FALSE_ID].cpu().numpy()
        top2 = torch.topk(lg, k=2, dim=-1)
        top1_ids[start : start + B] = top2.indices[:, 0].cpu().numpy()
        conf_m12[start : start + B] = (top2.values[:, 0] - top2.values[:, 1]).cpu().numpy()
        probs = F.softmax(lg, dim=-1)
        conf_pt1[start : start + B] = probs.max(dim=-1).values.cpu().numpy()
        conf_nent[start : start + B] = (probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1).cpu().numpy()

        del out, lg, probs
    torch.cuda.empty_cache()

    return {
        "H_4v": H_4v,
        "H_2exit": H_4v[:, [1, 3], :].copy(),  # [N, 2, 3072]: [p0_L21_norm, p1_L21_norm]
        "H_p0_pre": H_p0_pre,
        "G_4v": G_4v,
        "G_2exit": G_4v[:, [1, 3], :].copy() if G_4v is not None else None,
        "margins": margins,
        "logits_tf": logits_tf,
        "top1_ids": top1_ids,
        "conf_margin_top12": conf_m12,
        "conf_p_top1": conf_pt1,
        "conf_neg_entropy": conf_nent,
    }


# =============================================================================
# 4. Phase 1 (WP2) — Blind Calibration Geometry & Dual-Metric Pass-1 Jacobian
# =============================================================================

def run_wp2_nanbeige_geometry(
    model: Any,
    tok: Any,
    cal_roots: list[dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    """Run WP2 strictly on readout-blind `calibration` (`36` roots: 18 chart + 18 derivative)."""
    t0 = time.perf_counter()
    # Canonical original play per root (36 roots -> 18 cal_a chart + 18 cal_b derivative)
    cal_orig_plays = [
        {"prompt": r["plays"]["orig_true"]["prompt"], "root_id": r["root_id"]} for r in cal_roots
    ]
    cal_quad_plays = flatten_quad_plays(cal_roots, include_rewrites=True)  # 144 plays for matched stats

    harv_orig = harvest_plays(model, tok, cal_orig_plays, device, compute_adjoints=True)
    harv_quad = harvest_plays(model, tok, cal_quad_plays, device, compute_adjoints=False)

    # 1. Matched-convention state geometry (on both 36 canonical originals AND 144 quad plays!)
    geom_2exit_orig = trajectory_redundancy_np(harv_orig["H_2exit"])
    geom_4v_orig = trajectory_redundancy_np(harv_orig["H_4v"])
    geom_2exit_quad = trajectory_redundancy_np(harv_quad["H_2exit"])
    geom_4v_quad = trajectory_redundancy_np(harv_quad["H_4v"])

    astra_desc_2exit_256 = astra_describe_trajectory(harv_orig["H_2exit"], budget=256)
    astra_desc_2exit_512 = astra_describe_trajectory(harv_orig["H_2exit"], budget=512)
    astra_desc_4v_256 = astra_describe_trajectory(harv_orig["H_4v"], budget=256)
    astra_desc_4v_512 = astra_describe_trajectory(harv_orig["H_4v"], budget=512)

    # 2. Astra PREDICTIONS.md §3-4 split-half dual-metric Pass-1 Jacobian (p0_L21_norm -> p1_L21_norm)
    #    First 18 roots (`cal_a`): freeze excited subspace E (top r=8 centered covariance) & calibration metric M_cal.
    #    Second 18 roots (`cal_b`): measure exact central differences at h1=1e-3*R and h2=5e-4*R!
    H_p0_a = harv_orig["H_2exit"][:18, 0, :].astype(np.float64)
    H_p1_a = harv_orig["H_2exit"][:18, 1, :].astype(np.float64)
    H_p0_ac = H_p0_a - H_p0_a.mean(axis=0, keepdims=True)
    _, s_a, Vt_a = np.linalg.svd(H_p0_ac, full_matrices=False)
    r_sub = min(8, int(np.sum((s_a**2) > 1e-4 * (s_a[0] ** 2))))
    r_sub = max(r_sub, 2)
    E_in = Vt_a[:r_sub, :].T  # [3072, r_sub] orthonormal excited input basis

    # Shared pooled basis on cal_a for rotation-vs-anisotropy polar decomposition in same frame
    H_pool_a = np.vstack([H_p0_ac, H_p1_a - H_p1_a.mean(axis=0, keepdims=True)])
    _, _, Vt_pool = np.linalg.svd(H_pool_a, full_matrices=False)
    E_shared = Vt_pool[:r_sub, :].T  # [3072, r_sub]

    # Independently estimated calibration metric on cal_a: scalar inverse mean squared block RMS
    rms_p0_a = float(np.sqrt(np.mean(H_p0_a**2)))
    rms_p1_a = float(np.sqrt(np.mean(H_p1_a**2)))
    M_phys_in = np.eye(r_sub, dtype=np.float64)
    N_phys_out = np.eye(r_sub, dtype=np.float64)
    M_cal_in = (1.0 / max(rms_p0_a**2, 1e-6)) * np.eye(r_sub, dtype=np.float64)
    N_cal_out = (1.0 / max(rms_p1_a**2, 1e-6)) * np.eye(r_sub, dtype=np.float64)

    # Measure exact central differences on cal_b (18 disjoint roots) at two step sizes
    rad_ref = float(np.mean(np.linalg.norm(H_p0_a, axis=1)))
    # Use BF16-safe central difference steps (4% & 2% of block norm so per-coord shift >> BF16 ULP 7.8e-3!)
    h_big = 0.04 * rad_ref
    h_small = 0.02 * rad_ref

    E_in_t = torch.from_numpy(E_in.astype(np.float32)).to(device)
    E_sh_t = torch.from_numpy(E_shared.astype(np.float32)).to(device)

    per_root_jac: list[dict[str, Any]] = []
    step_agreements: list[float] = []
    deltas_phys: list[float] = []
    deltas_cal: list[float] = []
    lost_phys: list[float] = []
    rot_angles_shared: list[float] = []
    conf_log_stds_shared: list[float] = []
    c_ag_shared: list[float] = []

    with torch.no_grad():
        for idx in range(18, len(cal_orig_plays)):
            p_str = cal_orig_plays[idx]["prompt"]
            input_ids, attn_mask, pos_ids = _prepare_batch(tok, [p_str], device)
            base = nanbeige_exact_2pass_forward(model, input_ids, attn_mask, pos_ids, return_p0_seq=True)
            h0_vec = base["caps"]["p0_L21_norm"].float()  # [1, 3072]

            def _jac_at_step(step_h: float, basis_t: torch.Tensor) -> np.ndarray:
                # Returns J_full [3072, r_sub] where column j = (Phi_1(h0 + h*e_j) - Phi_1(h0 - h*e_j)) / (2h)
                cols = []
                for j in range(r_sub):
                    ej = basis_t[:, j].unsqueeze(0)
                    y_p, _ = nanbeige_pass1_continuation_from_p0_seq(
                        model, base["p0_norm_seq"], base["causal_mask"], pos_ids, base["cache_pos"], h0_vec + step_h * ej
                    )
                    y_m, _ = nanbeige_pass1_continuation_from_p0_seq(
                        model, base["p0_norm_seq"], base["causal_mask"], pos_ids, base["cache_pos"], h0_vec - step_h * ej
                    )
                    cols.append(((y_p - y_m) / (2.0 * step_h)).squeeze(0).cpu().numpy().astype(np.float64))
                return np.stack(cols, axis=1)  # [3072, r_sub]

            # Unprojected output image J_unproj in R^{3072 x r_sub} (Astra PREDICTIONS.md §3-4!)
            J_big = _jac_at_step(h_big, E_in_t)
            J_sml = _jac_at_step(h_small, E_in_t)
            rel_frob_diff = float(np.linalg.norm(J_big - J_sml, ord="fro") / max(np.linalg.norm(J_big, ord="fro"), 1e-12))
            step_agreements.append(rel_frob_diff)

            # Spectral discrepancy cutoff per Astra PREDICTIONS.md §4
            s_big = np.linalg.svd(J_big, compute_uv=False)
            s_sml = np.linalg.svd(J_sml, compute_uv=False)
            spec_disc = float(np.max(np.abs(s_big - s_sml)))
            atol_cut = 2.0 * spec_disc

            ap_phys = astra_polar_metric(J_big, M=M_phys_in, N=np.eye(D_HIDDEN), rtol=1e-6, atol=atol_cut)
            # For M_cal on unprojected output: N_cal = (1/rms_p1_a^2) * I_3072 -> equivalently scale J by rms_p0/rms_p1!
            scale_cal = rms_p0_a / max(rms_p1_a, 1e-6)
            ap_cal = astra_polar_metric(J_big * scale_cal, M=M_phys_in, N=np.eye(D_HIDDEN), rtol=1e-6, atol=atol_cut * scale_cal)

            if ap_phys["astra_conformal_defect_delta"] is not None:
                deltas_phys.append(ap_phys["astra_conformal_defect_delta"])
            if ap_cal["astra_conformal_defect_delta"] is not None:
                deltas_cal.append(ap_cal["astra_conformal_defect_delta"])
            lost_phys.append(ap_phys["fractional_rank_loss"])

            # Shared-frame square operator J_sq = E_shared^T J_shared for pure rotation Q vs anisotropy S!
            J_sh_full = _jac_at_step(h_big, E_sh_t)
            J_sq = E_shared.T @ J_sh_full  # [r_sub, r_sub] in identical input/output frame!
            pol_sq = jacobian_conformal_metrics(J_sq)
            rot_angles_shared.append(pol_sq["rot_mean_angle_deg"])
            conf_log_stds_shared.append(pol_sq["conformal_log_std"])
            c_ag_shared.append(pol_sq["conformal_ag_ratio"])

            per_root_jac.append({
                "root_id": cal_orig_plays[idx]["root_id"],
                "step_rel_frob_diff": round(rel_frob_diff, 5),
                "astra_phys": ap_phys,
                "astra_cal_delta": ap_cal["astra_conformal_defect_delta"],
                "shared_frame_polar": pol_sq,
            })
            del base
        torch.cuda.empty_cache()

    # 3. Empirical subspace transition Jacobian (same convention as Inkling BAE-04 baseline!)
    emp_polar_2exit = empirical_transition_jacobian_conformal(
        harv_quad["H_2exit"][:, 0, :], harv_quad["H_2exit"][:, 1, :], subspace_rank=16
    )

    # 4. Exact analytic Inter-Loop NanbeigeRMSNorm Jacobian at v=21 (using real frozen model.model.norm.weight!)
    norm_w = model.model.norm.weight.detach().float().cpu().numpy().astype(np.float64)
    # Project into top-16 pre-norm subspace so it runs in milliseconds while capturing full weight anisotropy
    H_pre_c = harv_orig["H_p0_pre"].astype(np.float64)
    _, _, Vt_pre = np.linalg.svd(H_pre_c - H_pre_c.mean(axis=0, keepdims=True), full_matrices=False)
    U_pre16 = Vt_pre[:16, :].T
    rn_metrics = [
        rmsnorm_jacobian_conformal(H_pre_c[i], norm_w, eps=float(model.config.rms_norm_eps), subspace_U=U_pre16)
        for i in range(min(18, len(H_pre_c)))
    ]
    rmsnorm_summary = {
        "rmsnorm_weight_max_over_min": rn_metrics[0]["rmsnorm_weight_max_over_min"],
        "mean_input_rms": round(float(np.mean([m["rmsnorm_input_rms"] for m in rn_metrics])), 5),
        "mean_rot_angle_deg": round(float(np.mean([m["rot_mean_angle_deg"] for m in rn_metrics])), 4),
        "mean_conformal_log_std": round(float(np.mean([m["conformal_log_std"] for m in rn_metrics])), 5),
        "mean_conformal_cond_90_10": round(float(np.mean([m["conformal_cond_90_10"] for m in rn_metrics])), 4),
        "mean_conformal_ag_ratio": round(float(np.mean([m["conformal_ag_ratio"] for m in rn_metrics])), 5),
        "note": "Exact analytic Jacobian of NanbeigeRMSNorm at loop-0 exit v=21 (rank-1 radial projection + diagonal weight anisotropy).",
    }

    # 5. Evaluate BOTH selectors (Astra frozen conditional rule + defect ablation + our baseline selector) BEFORE fitting!
    max_delta_phys = float(max(deltas_phys)) if deltas_phys else None
    med_delta_phys = float(np.median(deltas_phys)) if deltas_phys else None
    max_loss_phys = float(max(lost_phys)) if lost_phys else 1.0
    step_stable = bool(np.median(step_agreements) <= 0.15)

    astra_rule_256 = astra_ordinal_predict(astra_desc_2exit_256, 256, max_delta_phys, max_loss_phys, stable=step_stable)
    astra_rule_512 = astra_ordinal_predict(astra_desc_2exit_512, 512, max_delta_phys, max_loss_phys, stable=step_stable)
    astra_ablation_256 = astra_defect_ablation_predict(astra_desc_2exit_256, 256)
    astra_ablation_512 = astra_defect_ablation_predict(astra_desc_2exit_512, 512)

    baseline_sel = predict_observer_regime(
        kurt_ctrD=astra_desc_2exit_256["kurt_K"],
        trajectory_redundancy=geom_2exit_quad["trajectory_redundancy_ratio"],
        conformal_log_std=round(float(np.median(conf_log_stds_shared)), 5),
        rot_mean_angle_deg=round(float(np.median(rot_angles_shared)), 4),
    )

    wp2 = {
        "schema": "bae05-wp2-nanbeige42-geometry-and-conformal-v1",
        "model": CANONICAL_HF_REPO,
        "revision": CANONICAL_HF_REVISION,
        "calibration_roots": len(cal_roots),
        "rotation_kept_distinct_from_anisotropy": True,
        "state_geometry": {
            "native_2exit_cal_orig_36": geom_2exit_orig,
            "native_2exit_cal_quad_144": geom_2exit_quad,
            "macro_4visit_cal_orig_36": geom_4v_orig,
            "macro_4visit_cal_quad_144": geom_4v_quad,
            "astra_describe_2exit_256B": astra_desc_2exit_256,
            "astra_describe_2exit_512B": astra_desc_2exit_512,
            "astra_describe_4visit_256B": astra_desc_4v_256,
            "astra_describe_4visit_512B": astra_desc_4v_512,
        },
        "pass1_central_diff_jacobian_conformal": {
            "subspace_rank_r": r_sub,
            "n_derivative_roots": len(per_root_jac),
            "h_big": round(h_big, 5),
            "h_small": round(h_small, 5),
            "median_step_rel_frob_diff": round(float(np.median(step_agreements)), 5),
            "max_step_rel_frob_diff": round(float(np.max(step_agreements)), 5),
            "step_agreement_stable": step_stable,
            "astra_defect_delta_phys_median": round(med_delta_phys, 5) if med_delta_phys is not None else None,
            "astra_defect_delta_phys_max": round(max_delta_phys, 5) if max_delta_phys is not None else None,
            "astra_defect_delta_cal_median": round(float(np.median(deltas_cal)), 5) if deltas_cal else None,
            "astra_max_fractional_rank_loss": round(max_loss_phys, 5),
            "shared_frame_rot_mean_angle_deg_median": round(float(np.median(rot_angles_shared)), 4),
            "shared_frame_conformal_log_std_median": round(float(np.median(conf_log_stds_shared)), 5),
            "shared_frame_conformal_ag_ratio_median": round(float(np.median(c_ag_shared)), 5),
            "per_root_summary": per_root_jac,
        },
        "empirical_subspace_polar_2exit": emp_polar_2exit,
        "inter_loop_rmsnorm_jacobian_v21": rmsnorm_summary,
        "pre_fit_selector_predictions": {
            "astra_prior_forecast_3036475f": {"256B": "Dense", "512B": "PCA"},
            "astra_conditional_rule_256B": astra_rule_256,
            "astra_conditional_rule_512B": astra_rule_512,
            "astra_defect_ablation_256B": astra_ablation_256,
            "astra_defect_ablation_512B": astra_ablation_512,
            "bae05_baseline_selector": baseline_sel,
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    _write_json(RECEIPTS_DIR / "wp2_nanbeige42_geometry.json", wp2)
    return wp2


# =============================================================================
# 5. WP3 Observer Training & WP4 Live Evaluation Helpers
# =============================================================================

def _fit_closed_form_dense_or_pca(
    H_tr: np.ndarray,
    G_tr: np.ndarray | None,
    k_lat: int,
    *,
    use_gramian: bool,
) -> dict[str, np.ndarray]:
    """Exact closed-form centered trajectory PCA or Gramian-weighted Dense BAE (Woodbury/SVD)."""
    X = np.asarray(H_tr, dtype=np.float64)
    n, r, d = X.shape
    rd = r * d
    mu = X.mean(axis=0)
    A = (X - mu[None, :, :]).reshape(n, rd)

    if (not use_gramian) or G_tr is None:
        _, _, Vt = np.linalg.svd(A, full_matrices=False)
        k_eff = min(k_lat, Vt.shape[0])
        enc = np.zeros((rd, k_lat), dtype=np.float64)
        enc[:, :k_eff] = Vt[:k_eff, :].T
        dec = enc.T.copy()
        return {"mu": mu, "enc": enc, "dec": dec, "k_eff": np.array([k_eff])}

    G_flat = np.asarray(G_tr, dtype=np.float64).reshape(n, rd)
    alpha = float(rd) / max(float(np.sum(G_flat * G_flat)), 1e-12)
    _, sg, Vgt = np.linalg.svd(G_flat, full_matrices=False)
    lam_g = alpha * (sg**2)
    s_plus = np.sqrt(1.0 + lam_g) - 1.0
    s_minus = (1.0 / np.sqrt(1.0 + lam_g)) - 1.0

    A_w = A + ((A @ Vgt.T) * s_plus[None, :]) @ Vgt
    _, _, Vt_aw = np.linalg.svd(A_w, full_matrices=False)
    k_eff = min(k_lat, Vt_aw.shape[0])
    V = np.zeros((rd, k_lat), dtype=np.float64)
    V[:, :k_eff] = Vt_aw[:k_eff, :].T
    VgtV = Vgt @ V
    enc = V + Vgt.T @ (s_plus[:, None] * VgtV)
    dec = (V + Vgt.T @ (s_minus[:, None] * VgtV)).T
    return {"mu": mu, "enc": enc, "dec": dec, "k_eff": np.array([k_eff])}


def _apply_linear_codec_fp16(H: np.ndarray, params: dict[str, np.ndarray], budget_bytes: int) -> np.ndarray:
    """Bit-exact fp16 encode -> pack -> unpack -> decode for PCA / Dense BAE / Haar."""
    X = np.asarray(H, dtype=np.float64)
    n, r, d = X.shape
    mu = params["mu"]
    enc = params["enc"]
    dec = params["dec"]
    A = (X - mu[None, :, :]).reshape(n, r * d)
    Z = A @ enc
    X_hat = np.empty_like(X)
    k = enc.shape[1]
    for i in range(n):
        pkt = pack_dense_fp16(np.clip(Z[i], -65000.0, 65000.0), budget_bytes)
        z_rt = unpack_dense_fp16(pkt, k).astype(np.float64)
        X_hat[i] = (z_rt @ dec).reshape(r, d) + mu
    return X_hat


def _train_torch_observer(
    mod: nn.Module,
    kind: str,
    H_tr_c: torch.Tensor,
    G_tr_n: torch.Tensor,
    device: torch.device,
    *,
    steps: int = 320,
    lr: float = 2e-3,
    batch_size: int = 48,
) -> None:
    """Train PyTorch observer strictly on training activations/adjoints (GPU-accelerated, frozen base!)."""
    mod.to(device).train()
    opt = torch.optim.AdamW(mod.parameters(), lr=lr, weight_decay=1e-4)
    H_d = H_tr_c.to(device)
    G_d = G_tr_n.to(device)
    N = H_d.shape[0]
    g_gen = torch.Generator(device=device).manual_seed(42)

    for _ in range(steps):
        idx = torch.randint(0, N, (min(batch_size, N),), generator=g_gen, device=device)
        hb = H_d[idx]
        gb = G_d[idx]
        opt.zero_grad(set_to_none=True)
        if kind == "looped_bibae":
            _, hh, lh, _ = mod(hb)
            loss = F.mse_loss(hh, hb) + 2.0 * F.mse_loss(lh, gb)
        elif kind == "bae_looped_fwd_only":
            _, hh = mod(hb)
            loss = F.mse_loss(hh, hb)
        elif kind == "positron_flat_lin":
            xf = hb.reshape(hb.shape[0], -1)
            gf = gb.reshape(gb.shape[0], -1)
            _, hh, lh = mod(xf)
            loss = F.mse_loss(hh, xf) + 2.0 * F.mse_loss(lh, gf)
        elif kind == "sae_unsup":
            xf = hb.reshape(-1, hb.shape[-1])
            hh, _, _ = mod(xf)
            loss = F.mse_loss(hh, xf)
        elif kind == "sae_vjp":
            xf = hb.reshape(-1, hb.shape[-1])
            gf = gb.reshape(-1, gb.shape[-1])
            _, hh, lh, _ = mod(xf)
            loss = F.mse_loss(hh, xf) + 2.0 * F.mse_loss(lh, gf)
        elif kind == "bae_dense_nogramian":
            xf = hb.reshape(hb.shape[0], -1)
            hh, _ = mod(xf)
            loss = F.mse_loss(hh, xf)
        else:
            raise ValueError(kind)
        loss.backward()
        opt.step()
        if kind == "sae_unsup":
            mod.normalize_decoder_()
        elif kind == "sae_vjp":
            mod.sae.normalize_decoder_()
    mod.eval()


def _tangent_metrics_np(H_true: np.ndarray, H_hat: np.ndarray, G_true: np.ndarray, G_hat: np.ndarray | None) -> dict[str, float]:
    """Compute R^2(H), R^2(lambda), cos(lam_hat, lam), and tangent fidelity Fc."""
    ht = H_true.reshape(H_true.shape[0], -1).astype(np.float64)
    hh = H_hat.reshape(H_hat.shape[0], -1).astype(np.float64)
    hc = ht - ht.mean(axis=0, keepdims=True)
    r2_h = float(1.0 - np.sum((ht - hh) ** 2) / max(float(np.sum(hc**2)), 1e-12))
    nmse = float(np.sum((ht - hh) ** 2) / max(float(np.sum(hc**2)), 1e-12))
    # Increment NMSE across visits (H[:, 1:] - H[:, :-1])
    if H_true.ndim == 3 and H_true.shape[1] >= 2:
        dt = (H_true[:, 1:, :] - H_true[:, :-1, :]).astype(np.float64)
        dh = (H_hat[:, 1:, :] - H_hat[:, :-1, :]).astype(np.float64)
        inc_nmse = float(np.sum((dt - dh) ** 2) / max(float(np.sum((dt - dt.mean(axis=0, keepdims=True)) ** 2)), 1e-12))
    else:
        inc_nmse = nmse

    if G_hat is None:
        return {"r2_h": round(r2_h, 5), "nmse": round(nmse, 5), "inc_nmse": round(inc_nmse, 5), "r2_lam": 0.0, "cos_lam": 0.0, "fc_tangent": 0.0}

    gt = G_true.reshape(G_true.shape[0], -1).astype(np.float64)
    gh = G_hat.reshape(G_hat.shape[0], -1).astype(np.float64)
    r2_l = float(1.0 - np.sum((gt - gh) ** 2) / max(float(np.sum((gt - gt.mean(axis=0, keepdims=True)) ** 2)), 1e-12))
    cos_l = float(np.mean(np.sum(gt * gh, axis=1) / (np.linalg.norm(gt, axis=1) * np.linalg.norm(gh, axis=1)).clip(1e-12)))
    # Tangent directional fidelity Fc = corr(<lam_true, dh_pair>, <lam_hat, dh_pair>) across counterfactual pairs
    dh_pair = ht[1::2] - ht[0::2]
    g_mid = 0.5 * (gt[0::2] + gt[1::2])
    gh_mid = 0.5 * (gh[0::2] + gh[1::2])
    y_true = np.sum(g_mid * dh_pair, axis=1)
    y_pred = np.sum(gh_mid * dh_pair, axis=1)
    fc = float(np.dot(y_true, y_pred) / max(np.linalg.norm(y_true) * np.linalg.norm(y_pred), 1e-12))
    return {
        "r2_h": round(r2_h, 5),
        "nmse": round(nmse, 5),
        "inc_nmse": round(inc_nmse, 5),
        "r2_lam": round(r2_l, 5),
        "cos_lam": round(cos_l, 5),
        "fc_tangent": round(fc, 5),
    }


def _eval_live_replay_2exit(
    model: Any,
    tok: Any,
    plays: list[dict[str, Any]],
    clean_logits_cache: list[torch.Tensor],
    clean_p0_seq_cache: list[tuple[torch.Tensor, Any, torch.Tensor, torch.Tensor]],
    H_hat_2exit: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    """Live frozen BF16 evaluation (`torch.no_grad()` — ZERO test-time backward!):
      1. Simultaneous 2-exit replacement (`p0_L21_norm` + `p1_L21_norm`): mathematically bit-identical to
         `model.lm_head(H_hat[:, 1, :])` under causal `C_0` architecture (verified in Phase 0!)
      2. Single-site Pass-0 recurrent continuation (`p0_L21_norm` ONLY -> runs ALL 22 layers of Pass 1 +
         `model.norm` + `lm_head`!): true deep recurrent dynamical fidelity!
    """
    n = len(plays)
    tv_sim = np.empty(n, dtype=np.float64)
    kl_sim = np.empty(n, dtype=np.float64)
    dm_sim = np.empty(n, dtype=np.float64)
    acc_sim = np.empty(n, dtype=np.float64)
    flip_sim = np.empty(n, dtype=np.float64)
    tv_cont = np.empty(n, dtype=np.float64)
    kl_cont = np.empty(n, dtype=np.float64)
    acc_cont = np.empty(n, dtype=np.float64)
    flip_cont = np.empty(n, dtype=np.float64)

    with torch.no_grad():
        h1_all = torch.from_numpy(H_hat_2exit[:, 1, :]).to(device=device, dtype=torch.bfloat16)

        for i in range(n):
            lg_clean = clean_logits_cache[i].to(device)
            p_clean = F.softmax(lg_clean, dim=-1)
            m_clean = float((lg_clean[0, TRUE_ID] - lg_clean[0, FALSE_ID]).item())
            gt_lbl = int(plays[i]["gt_label"])
            pred_clean = 1 if m_clean > 0.0 else 0

            # 1. Simultaneous 2-exit splice (= exact 2D lm_head(p1_L21_norm) matching clean_logits kernel!)
            lg_s = model.lm_head(h1_all[i : i + 1]).float()
            p_s = F.softmax(lg_s, dim=-1)
            m_s = float((lg_s[0, TRUE_ID] - lg_s[0, FALSE_ID]).item())
            tv_sim[i] = float(0.5 * torch.abs(p_clean - p_s).sum().item())
            kl_sim[i] = float((p_clean * (torch.log(p_clean.clamp_min(1e-12)) - torch.log(p_s.clamp_min(1e-12)))).sum().item())
            dm_sim[i] = abs(m_s - m_clean)
            pred_s = 1 if m_s > 0.0 else 0
            acc_sim[i] = 1.0 if pred_s == gt_lbl else 0.0
            flip_sim[i] = 1.0 if pred_s != pred_clean else 0.0

            # 2. Pass-0 single-site recurrent continuation (p0_L21_norm ONLY -> all 22 layers of Pass 1 + norm!)
            p0_seq, cmask, pos_c, cpos = clean_p0_seq_cache[i]
            _, lg_c = nanbeige_pass1_continuation_from_p0_seq(
                model,
                p0_seq.to(device),
                cmask.to(device) if cmask is not None else None,
                pos_c.to(device),
                cpos.to(device),
                torch.from_numpy(H_hat_2exit[i, 0:1, :]).to(device=device, dtype=torch.bfloat16),
            )
            p_c = F.softmax(lg_c, dim=-1)
            m_c = float((lg_c[0, TRUE_ID] - lg_c[0, FALSE_ID]).item())
            tv_cont[i] = float(0.5 * torch.abs(p_clean - p_c).sum().item())
            kl_cont[i] = float((p_clean * (torch.log(p_clean.clamp_min(1e-12)) - torch.log(p_c.clamp_min(1e-12)))).sum().item())
            pred_c = 1 if m_c > 0.0 else 0
            acc_cont[i] = 1.0 if pred_c == gt_lbl else 0.0
            flip_cont[i] = 1.0 if pred_c != pred_clean else 0.0

    # Aggregate to root level (4 plays/root -> mean per root!)
    n_roots = n // 4
    root_tv_sim = tv_sim.reshape(n_roots, 4).mean(axis=1)
    root_tv_cont = tv_cont.reshape(n_roots, 4).mean(axis=1)
    return {
        "tv_sim_mean": round(float(tv_sim.mean()), 6),
        "tv_sim_p95": round(float(np.percentile(tv_sim, 95)), 6),
        "kl_sim_mean": round(float(kl_sim.mean()), 6),
        "abs_dmargin_sim_mean": round(float(dm_sim.mean()), 5),
        "acc_sim": round(float(acc_sim.mean()), 5),
        "flip_sim": round(float(flip_sim.mean()), 5),
        "tv_p0_cont_mean": round(float(tv_cont.mean()), 6),
        "tv_p0_cont_p95": round(float(np.percentile(tv_cont, 95)), 6),
        "kl_p0_cont_mean": round(float(kl_cont.mean()), 6),
        "acc_p0_cont": round(float(acc_cont.mean()), 5),
        "flip_p0_cont": round(float(flip_cont.mean()), 5),
        "root_tv_sim": [round(float(x), 6) for x in root_tv_sim],
        "root_tv_cont": [round(float(x), 6) for x in root_tv_cont],
    }


def _eval_live_counterfactual_swap(
    model: Any,
    roots: list[dict[str, Any]],
    H_clean_2exit: np.ndarray,
    margins_clean: np.ndarray,
    clean_p0_seq_cache: list[tuple[torch.Tensor, Any, torch.Tensor, torch.Tensor]],
    decoy_clean_cache: list[tuple[torch.Tensor, np.ndarray, np.ndarray, torch.Tensor, Any, torch.Tensor, torch.Tensor]],
    swap_delta_fn: Any,
    *,
    mode: str = "pass0_recurrent",
    ks: tuple[int, ...] = (1, 2, 4, 8),
    device: torch.device = torch.device("cuda"),
) -> dict[str, Any]:
    """Live WP4 counterfactual top-k swap on clean host states (ZERO test-time backward!).

    Supports TWO strictly distinct intervention modes:
      - `pass0_recurrent`: Intervene ONLY at loop-0 exit `p0_L21_norm` and run ALL 22 nonlinear layers
        of Pass 1 + `model.norm` + `lm_head`! True deep recurrent causal test (ZERO linear readout shortcut!).
      - `sim_2exit`: Intervene simultaneously at `[p0_L21_norm, p1_L21_norm]` (exact `lm_head` readout under `C_0`).
    """
    n_roots = len(roots)
    results_by_k: dict[str, Any] = {}

    def _run_patched_logits(play_idx: int, delta_2: np.ndarray) -> torch.Tensor:
        if mode == "sim_2exit":
            h1 = torch.from_numpy((H_clean_2exit[play_idx, 1] + delta_2[1])[None, :]).to(device=device, dtype=torch.bfloat16)
            return model.lm_head(h1).float()
        p0_seq, cmask, pos_c, cpos = clean_p0_seq_cache[play_idx]
        h0 = torch.from_numpy((H_clean_2exit[play_idx, 0] + delta_2[0])[None, :]).to(device=device, dtype=torch.bfloat16)
        _, lg = nanbeige_pass1_continuation_from_p0_seq(
            model, p0_seq.to(device), cmask.to(device) if cmask is not None else None, pos_c.to(device), cpos.to(device), h0
        )
        return lg

    def _run_decoy_logits(r_idx: int, delta_2: np.ndarray) -> torch.Tensor:
        _, d_h0, d_h1, p0_seq, cmask, pos_c, cpos = decoy_clean_cache[r_idx]
        if mode == "sim_2exit":
            h1 = torch.from_numpy((d_h1 + delta_2[1])[None, :]).to(device=device, dtype=torch.bfloat16)
            return model.lm_head(h1).float()
        h0 = torch.from_numpy((d_h0 + delta_2[0])[None, :]).to(device=device, dtype=torch.bfloat16)
        _, lg = nanbeige_pass1_continuation_from_p0_seq(
            model, p0_seq.to(device), cmask.to(device) if cmask is not None else None, pos_c.to(device), cpos.to(device), h0
        )
        return lg

    with torch.no_grad():
        for k_val in ks:
            rec_orig_root = np.zeros(n_roots, dtype=np.float64)
            flip_orig_root = np.zeros(n_roots, dtype=np.float64)
            rec_rew_root = np.zeros(n_roots, dtype=np.float64)
            flip_rew_root = np.zeros(n_roots, dtype=np.float64)
            rew_inv_spurious = np.zeros(n_roots, dtype=np.float64)
            decoy_spurious_flip = np.zeros(n_roots, dtype=np.float64)
            decoy_tv = np.zeros(n_roots, dtype=np.float64)

            for r_idx in range(n_roots):
                base_i = r_idx * 4
                # Indices: 0=orig_true, 1=orig_false, 2=rew_true, 3=rew_false
                pairs_orig = [(base_i + 0, base_i + 1), (base_i + 1, base_i + 0)]
                pairs_rew = [(base_i + 2, base_i + 3), (base_i + 3, base_i + 2)]

                # Original counterfactual twins
                r_o, f_o = [], []
                for src_i, dst_i in pairs_orig:
                    delta_2 = swap_delta_fn(src_i, dst_i, k_val)  # [2, D]
                    lg_p = _run_patched_logits(src_i, delta_2)
                    m_src = float(margins_clean[src_i])
                    m_dst = float(margins_clean[dst_i])
                    m_new = float((lg_p[0, TRUE_ID] - lg_p[0, FALSE_ID]).item())
                    denom = m_dst - m_src
                    rec = float(np.clip((m_new - m_src) / denom, -1.0, 1.5)) if abs(denom) > 0.1 else 0.0
                    dst_sign = 1.0 if (dst_i % 2 == 0) else -1.0
                    flipped = 1.0 if (m_new * dst_sign > 0.0 and m_src * dst_sign < 0.0) else 0.0
                    r_o.append(rec)
                    f_o.append(flipped)
                rec_orig_root[r_idx] = float(np.mean(r_o))
                flip_orig_root[r_idx] = float(np.mean(f_o))

                # Meaning-preserving rewrites + rewrite invariance + off-target decoy specificity at k=max(ks)
                if k_val == max(ks):
                    r_w, f_w = [], []
                    for src_i, dst_i in pairs_rew:
                        delta_2 = swap_delta_fn(src_i, dst_i, k_val)
                        lg_p = _run_patched_logits(src_i, delta_2)
                        m_src = float(margins_clean[src_i])
                        m_dst = float(margins_clean[dst_i])
                        m_new = float((lg_p[0, TRUE_ID] - lg_p[0, FALSE_ID]).item())
                        denom = m_dst - m_src
                        rec = float(np.clip((m_new - m_src) / denom, -1.0, 1.5)) if abs(denom) > 0.1 else 0.0
                        dst_sign = 1.0 if (dst_i % 2 == 0) else -1.0
                        flipped = 1.0 if (m_new * dst_sign > 0.0 and m_src * dst_sign < 0.0) else 0.0
                        r_w.append(rec)
                        f_w.append(flipped)
                    rec_rew_root[r_idx] = float(np.mean(r_w))
                    flip_rew_root[r_idx] = float(np.mean(f_w))

                    # Rewrite invariance: swap k=8 from rew_true into orig_true (same truth value -> should NOT flip!)
                    delta_inv = swap_delta_fn(base_i + 0, base_i + 2, k_val)
                    lg_inv = _run_patched_logits(base_i + 0, delta_inv)
                    m_inv = float((lg_inv[0, TRUE_ID] - lg_inv[0, FALSE_ID]).item())
                    rew_inv_spurious[r_idx] = 1.0 if m_inv <= 0.0 else 0.0

                    # Off-target decoy specificity: apply orig_true->orig_false k=8 delta on decoy_probe!
                    delta_cf = swap_delta_fn(base_i + 0, base_i + 1, k_val)
                    lg_d = _run_decoy_logits(r_idx, delta_cf)
                    p_dc = F.softmax(decoy_clean_cache[r_idx][0].to(device), dim=-1)
                    p_dp = F.softmax(lg_d, dim=-1)
                    decoy_tv[r_idx] = float(0.5 * torch.abs(p_dc - p_dp).sum().item())
                    decoy_spurious_flip[r_idx] = 1.0 if float((lg_d[0, TRUE_ID] - lg_d[0, FALSE_ID]).item()) <= 0.0 else 0.0

            entry: dict[str, Any] = {
                "orig_margin_recovery_mean": round(float(rec_orig_root.mean()), 5),
                "orig_true_semantic_flip_rate": round(float(flip_orig_root.mean()), 5),
                "root_orig_recovery": [round(float(x), 5) for x in rec_orig_root],
            }
            if k_val == max(ks):
                entry.update({
                    "rew_margin_recovery_mean": round(float(rec_rew_root.mean()), 5),
                    "rew_true_semantic_flip_rate": round(float(flip_rew_root.mean()), 5),
                    "rewrite_invariance_spurious_flip_rate": round(float(rew_inv_spurious.mean()), 5),
                    "decoy_specificity_spurious_flip_rate": round(float(decoy_spurious_flip.mean()), 5),
                    "decoy_specificity_off_target_tv_mean": round(float(decoy_tv.mean()), 5),
                })
            results_by_k[f"k{k_val}"] = entry
    return results_by_k


# =============================================================================
# 6. Full Prospective Campaign Orchestrator
# =============================================================================

def run_full_prospective_campaign(
    *,
    model_dir: Path,
    cache_dir: Path,
    lease_id: str | None,
    open_confirmation: bool = True,
) -> None:
    t_start = time.perf_counter()
    # Gate 1: Astra frozen lock
    astra_ok, astra_info = validate_astra_prediction_gate(RECEIPTS_DIR / "ASTRA_CONFORMAL_PREDICTION_SLOT.json")
    if not astra_ok:
        print(f"[BAE-05 ASTRA GATE] REFUSED (exit 2): {astra_info['reason']}", file=sys.stderr)
        raise SystemExit(2)

    # Gate 2: Canonical 12-file SHA-256 verification (Nanbeige4.2-3B @ b82e54bd)
    ckpt_ok = verify_checkpoint_directory(model_dir, verify_weight_shards=True)
    if not ckpt_ok["all_files_verified"]:
        print(f"[BAE-05 CHECKPOINT GATE] REFUSED (exit 2): {ckpt_ok['mismatches']}", file=sys.stderr)
        raise SystemExit(2)

    # Gate 3: Exclusive VRAMorama lease check
    eff_lease = os.environ.get("VRAMORAMA_LEASE") if (lease_id in (None, "auto")) else lease_id
    res_ok, gate_rec = check_vramorama_and_resource_gate(requested_lease_id=eff_lease)
    # Allow active admitted/holding lease matching eff_lease with 0 spill & commit < 92%
    holding_ids = {r["lease_id"] for r in gate_rec["gpu_telemetry"]["holding_or_admitted_leases"]}
    lease_active = bool(
        eff_lease
        and eff_lease in holding_ids
        and gate_rec["gpu_telemetry"]["vram_spilled_mib"] == 0
        and gate_rec["host_memory_telemetry"].get("commit_under_92_gate", False)
    )
    if not lease_active:
        print(
            f"[BAE-05 VRAMORAMA GATE] REFUSED (exit 2): lease={eff_lease!r} not active/clean. "
            f"holding={holding_ids}, spill={gate_rec['gpu_telemetry']['vram_spilled_mib']}",
            file=sys.stderr,
        )
        raise SystemExit(2)

    print(f"[BAE-05] ALL PREFLIGHT GATES PASSED! Lease={eff_lease}, Model={CANONICAL_HF_REPO}@{CANONICAL_HF_REVISION[:12]}", flush=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False)
    assert tok.decode([TRUE_ID]) == "True" and tok.decode([FALSE_ID]) == "False"

    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        local_files_only=True,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
    )
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    sha_before = _hash_model_weights(model)
    print(f"[BAE-05] Frozen BF16 weights loaded. sha_before={sha_before[:16]}", flush=True)

    # Generate deterministic 4-way Stagecraft splits
    cohort = generate_bae05_stagecraft_cohort()
    cal_roots = cohort["splits"]["calibration"]
    train_roots = cohort["splits"]["train"]
    dev_roots = cohort["splits"]["dev"]
    conf_roots = cohort["splits"]["confirmation"]

    # Phase 0: BF16 feasibility & exact parity gate
    feas = run_phase0_feasibility_and_parity(model, tok, cal_roots[0]["plays"]["orig_true"]["prompt"], device)
    print(
        f"[BAE-05 Phase 0] PASS: weights={feas['vram_weights_mib']} MiB, "
        f"fwd={feas['vram_fwd_peak_mib']} MiB, bwd_ckpt={feas['vram_bwd_ckpt_peak_mib']} MiB, "
        f"id_splice={feas['identity_splice_max_logit_diff']:.1e}",
        flush=True,
    )

    # Phase 1 (WP2): Blind calibration geometry & dual-metric conformal distortion
    wp2 = run_wp2_nanbeige_geometry(model, tok, cal_roots, device)
    print(
        f"[BAE-05 Phase 1 WP2] DONE in {wp2['elapsed_seconds']}s: "
        f"U_2exit={wp2['state_geometry']['astra_describe_2exit_256B']['reuse_U']}, "
        f"K={wp2['state_geometry']['astra_describe_2exit_256B']['kurt_K']}, "
        f"C={wp2['state_geometry']['astra_describe_2exit_256B']['concentration_C']}, "
        f"delta_med={wp2['pass1_central_diff_jacobian_conformal']['astra_defect_delta_phys_median']}, "
        f"rot_med={wp2['pass1_central_diff_jacobian_conformal']['shared_frame_rot_mean_angle_deg_median']}deg, "
        f"astra_256={wp2['pre_fit_selector_predictions']['astra_conditional_rule_256B'][0]}, "
        f"astra_512={wp2['pre_fit_selector_predictions']['astra_conditional_rule_512B'][0]}",
        flush=True,
    )

    # Phase 2: Harvest train (with exact BF16 VJP adjoints) & dev (with offline grading VJP adjoints)
    train_plays = flatten_quad_plays(train_roots, include_rewrites=True)  # 240 plays
    dev_plays = flatten_quad_plays(dev_roots, include_rewrites=True)      # 128 plays
    conf_plays = flatten_quad_plays(conf_roots, include_rewrites=True)    # 128 plays

    print(f"[BAE-05 Phase 2] Harvesting train ({len(train_plays)} plays w/ exact BF16 VJP)...", flush=True)
    tr_harv = harvest_plays(model, tok, train_plays, device, compute_adjoints=True)
    print(f"[BAE-05 Phase 2] Harvesting dev ({len(dev_plays)} plays)...", flush=True)
    dv_harv = harvest_plays(model, tok, dev_plays, device, compute_adjoints=True)

    # Clean competence & separate GAUGE-05 output-confidence controls on dev
    def _clean_competence_and_conf(plays_list: list[dict[str, Any]], harv: dict[str, Any]) -> dict[str, Any]:
        gt = np.array([p["gt_label"] for p in plays_list], dtype=np.int64)
        pred = (harv["margins"] > 0.0).astype(np.int64)
        corr = (pred == gt).astype(np.int64)
        is_rew = np.array([p["is_rewrite"] for p in plays_list], dtype=bool)
        out: dict[str, Any] = {
            "n_plays": len(plays_list),
            "overall_accuracy": round(float(corr.mean()), 5),
            "orig_accuracy": round(float(corr[~is_rew].mean()), 5),
            "rewrite_accuracy": round(float(corr[is_rew].mean()), 5),
            "mean_abs_margin": round(float(np.mean(np.abs(harv["margins"]))), 5),
            "conf_margin_top12_mean": round(float(np.mean(harv["conf_margin_top12"])), 5),
            "conf_p_top1_mean": round(float(np.mean(harv["conf_p_top1"])), 5),
            "conf_neg_entropy_mean": round(float(np.mean(harv["conf_neg_entropy"])), 5),
        }
        if 0 < int(corr.sum()) < len(corr):
            from sklearn.metrics import roc_auc_score
            out["auroc_conf_margin_top12"] = round(float(roc_auc_score(corr, harv["conf_margin_top12"])), 5)
            out["auroc_conf_p_top1"] = round(float(roc_auc_score(corr, harv["conf_p_top1"])), 5)
            out["auroc_conf_neg_entropy"] = round(float(roc_auc_score(corr, harv["conf_neg_entropy"])), 5)
        else:
            out["auroc_note"] = "All items single class (perfect or zero accuracy)"
        return out

    # Phase 3: Train ALL WP3 observers on `train` (2-exit primary target `[N, 2, 3072]` @ 256B & 512B + Tier-B iso-param!)
    H_tr = tr_harv["H_2exit"]  # [240, 2, 3072]
    G_tr = tr_harv["G_2exit"]  # [240, 2, 3072]
    mu_tr = H_tr.mean(axis=0)  # [2, 3072]
    H_tr_c = torch.from_numpy((H_tr - mu_tr[None, :, :]).astype(np.float32))
    g_rms = float(np.sqrt(np.mean(G_tr**2))) + 1e-8
    G_tr_n = torch.from_numpy((G_tr / g_rms).astype(np.float32))

    saved_weights: dict[str, Any] = {"mu_2exit": torch.from_numpy(mu_tr.astype(np.float32)), "g_rms": g_rms}
    trained_models: dict[str, Any] = {}

    for budget_b in (256, 512):
        print(f"[BAE-05 Phase 3] Training WP3 observers for budget={budget_b}B (R=2 full stack exits)...", flush=True)
        k_d = budget_b // 2         # 128 @ 256B, 256 @ 512B
        k_pass = k_d // 2           # 64  @ 256B, 128 @ 512B
        k_sp_tot = budget_b // 4    # 64  @ 256B, 128 @ 512B
        k_sp_exit = k_sp_tot // 2   # 32  @ 256B, 64  @ 512B
        bkey = f"B{budget_b}"
        trained_models[bkey] = {}

        # 1. Closed-form PCA (coupled & per-exit), Dense BAE (Gramian & unweighted), C-BAE (Astra), SCT-BAE, Haar, Shuffled
        trained_models[bkey]["pca_traj"] = _fit_closed_form_dense_or_pca(H_tr, None, k_d, use_gramian=False)
        trained_models[bkey]["bae_dense"] = _fit_closed_form_dense_or_pca(H_tr, G_tr, k_d, use_gramian=True)
        # Per-exit PCA
        trained_models[bkey]["pca_per_visit"] = [
            _fit_closed_form_dense_or_pca(H_tr[:, p : p + 1, :], None, k_pass, use_gramian=False) for p in range(2)
        ]
        # Astra C-BAE (separately preregistered experimental arm) & SCT-BAE
        cbae = ConformalBAEExperimental(n_visits=2, d_unit=D_HIDDEN, budget_bytes=budget_b, astra_qualified=True, sct_mode=False)
        cbae.fit_closed_form(H_tr, G_tr)
        sct = ConformalBAEExperimental(n_visits=2, d_unit=D_HIDDEN, budget_bytes=budget_b, sct_mode=True)
        sct.fit_closed_form(H_tr, G_tr)
        trained_models[bkey]["c_bae_experimental"] = cbae
        trained_models[bkey]["sct_bae"] = sct

        # Random Haar orthogonal projection (equal wire bytes)
        rng_h = np.random.default_rng(1000 + budget_b)
        Q_h, _ = np.linalg.qr(rng_h.normal(size=(2 * D_HIDDEN, k_d)))
        trained_models[bkey]["ctrl_random_haar"] = {"mu": mu_tr, "enc": Q_h, "dec": Q_h.T}

        # Independently cross-root permuted visits null (Astra REPORT.md §3 control fix!)
        rng_sh = np.random.default_rng(2000 + budget_b)
        perm_p1 = rng_sh.permutation(H_tr.shape[0])
        H_tr_shuf = np.stack([H_tr[:, 0, :], H_tr[perm_p1, 1, :]], axis=1)
        trained_models[bkey]["ctrl_shuffled_visit"] = _fit_closed_form_dense_or_pca(H_tr_shuf, None, k_d, use_gramian=False)

        # 2. PyTorch trained observers (DenseTrajBAE nogramian, SAE per-visit M=4096, SAE+VJP M=4096, LoopedForwardBAE, LoopedBiBAE, FlatPositron)
        torch.manual_seed(42 + budget_b)
        dense_ng = DenseTrajBAE(2 * D_HIDDEN, k_d)
        _train_torch_observer(dense_ng, "bae_dense_nogramian", H_tr_c, G_tr_n, device, steps=320, lr=2e-3)
        trained_models[bkey]["bae_dense_nogramian"] = dense_ng

        sae_pv = [TopKSAE(D_HIDDEN, 4096, k_sp_exit) for _ in range(2)]
        for p_i in range(2):
            _train_torch_observer(sae_pv[p_i], "sae_unsup", H_tr_c[:, p_i : p_i + 1, :], G_tr_n[:, p_i : p_i + 1, :], device, steps=300, lr=2e-3)
        trained_models[bkey]["sae_per_visit"] = sae_pv

        sae_vjp = TopKSAEVJPHead(D_HIDDEN, 4096, k_sp_exit, r_vjp=32)
        _train_torch_observer(sae_vjp, "sae_vjp", H_tr_c, G_tr_n, device, steps=320, lr=2e-3)
        trained_models[bkey]["sae_topk_vjp_head"] = sae_vjp

        fwd_bae = LoopedForwardBAE(D_HIDDEN, k_pass)
        _train_torch_observer(fwd_bae, "bae_looped_fwd_only", H_tr_c, G_tr_n, device, steps=350, lr=2e-3)
        trained_models[bkey]["bae_looped_fwd_only"] = fwd_bae

        bibae = LoopedBiBAE(D_HIDDEN, k_pass)
        _train_torch_observer(bibae, "looped_bibae", H_tr_c, G_tr_n, device, steps=350, lr=2e-3)
        trained_models[bkey]["looped_bibae"] = bibae

        positron = FlatPositron(2 * D_HIDDEN, k_d)
        _train_torch_observer(positron, "positron_flat_lin", H_tr_c, G_tr_n, device, steps=350, lr=2e-3)
        trained_models[bkey]["positron_flat_lin"] = positron

        # Save lightweight weights for reproducibility (LoopedBiBAE, FwdBAE, Positron, C-BAE, SCT-BAE)
        saved_weights[bkey] = {
            "looped_bibae": {k: v.detach().cpu().half() for k, v in bibae.state_dict().items()},
            "bae_looped_fwd_only": {k: v.detach().cpu().half() for k, v in fwd_bae.state_dict().items()},
            "positron_flat_lin": {k: v.detach().cpu().half() for k, v in positron.state_dict().items()},
            "c_bae_experimental": {k: v.detach().cpu().half() for k, v in cbae.state_dict().items()},
            "sct_bae": {k: v.detach().cpu().half() for k, v in sct.state_dict().items()},
        }

    # Tier-B Iso-Parameter / Iso-FLOP Cohort at 256 B (~626K params matched to LoopedBiBAE @ 256B on R=2!)
    print("[BAE-05 Phase 3] Training Tier-B iso-parameter / iso-FLOP matched cohort (~626K params)...", flush=True)
    # LoopedBiBAE(d_pass=3072, k_pass=64) has 626,112 params!
    # Match SAE shared M=102 (~629,850 params) & SAE+VJP M=92, r=16 (~623,300 params) & Positron flat k=34 (~632,866 params)!
    iso_models: dict[str, Any] = {}
    sae_iso = TopKSAE(D_HIDDEN, 102, 32)
    _train_torch_observer(sae_iso, "sae_unsup", H_tr_c, G_tr_n, device, steps=320, lr=2e-3)
    iso_models["sae_shared_iso_param"] = sae_iso

    sae_vjp_iso = TopKSAEVJPHead(D_HIDDEN, 92, 32, r_vjp=16)
    _train_torch_observer(sae_vjp_iso, "sae_vjp", H_tr_c, G_tr_n, device, steps=320, lr=2e-3)
    iso_models["sae_vjp_iso_param"] = sae_vjp_iso

    pos_iso = FlatPositron(2 * D_HIDDEN, 34)
    _train_torch_observer(pos_iso, "positron_flat_lin", H_tr_c, G_tr_n, device, steps=350, lr=2e-3)
    iso_models["positron_flat_iso_param"] = pos_iso

    # Secondary R=4 Macro-Visit Inkling Transfer Suite at 256 B (`[p0_L10, p0_L21_norm, p1_L10, p1_L21_norm]`, D_pass=6144!)
    print("[BAE-05 Phase 3] Training Secondary R=4 Macro-Visit (Inkling [B1,B2] analog) suite @ 256B...", flush=True)
    H4_tr = tr_harv["H_4v"]  # [240, 4, 3072]
    G4_tr = tr_harv["G_4v"]
    mu4_tr = H4_tr.mean(axis=0)  # [4, 3072]
    g4_rms = float(np.sqrt(np.mean(G4_tr**2))) + 1e-8
    H4_tr_2p = torch.from_numpy((H4_tr - mu4_tr[None, :, :]).reshape(-1, 2, 2 * D_HIDDEN).astype(np.float32))
    G4_tr_2p = torch.from_numpy((G4_tr / g4_rms).reshape(-1, 2, 2 * D_HIDDEN).astype(np.float32))
    H4_tr_v = torch.from_numpy((H4_tr - mu4_tr[None, :, :]).astype(np.float32))
    G4_tr_v = torch.from_numpy((G4_tr / g4_rms).astype(np.float32))

    r4_models: dict[str, Any] = {}
    r4_models["pca_traj"] = _fit_closed_form_dense_or_pca(H4_tr, None, 128, use_gramian=False)
    r4_models["bae_dense"] = _fit_closed_form_dense_or_pca(H4_tr, G4_tr, 128, use_gramian=True)
    r4_cbae = ConformalBAEExperimental(n_visits=4, d_unit=D_HIDDEN, budget_bytes=256, astra_qualified=True, sct_mode=False)
    r4_cbae.fit_closed_form(H4_tr, G4_tr)
    r4_sct = ConformalBAEExperimental(n_visits=4, d_unit=D_HIDDEN, budget_bytes=256, sct_mode=True)
    r4_sct.fit_closed_form(H4_tr, G4_tr)
    r4_models["c_bae_experimental"] = r4_cbae
    r4_models["sct_bae"] = r4_sct

    torch.manual_seed(4204)
    r4_bibae = LoopedBiBAE(2 * D_HIDDEN, 64)
    _train_torch_observer(r4_bibae, "looped_bibae", H4_tr_2p, G4_tr_2p, device, steps=350, lr=2e-3)
    r4_models["looped_bibae"] = r4_bibae

    r4_fwd = LoopedForwardBAE(2 * D_HIDDEN, 64)
    _train_torch_observer(r4_fwd, "bae_looped_fwd_only", H4_tr_2p, G4_tr_2p, device, steps=350, lr=2e-3)
    r4_models["bae_looped_fwd_only"] = r4_fwd

    r4_pos = FlatPositron(4 * D_HIDDEN, 128)
    _train_torch_observer(r4_pos, "positron_flat_lin", H4_tr_2p, G4_tr_2p, device, steps=350, lr=2e-3)
    r4_models["positron_flat_lin"] = r4_pos

    r4_sae_vjp = TopKSAEVJPHead(D_HIDDEN, 4096, 16, r_vjp=32)
    _train_torch_observer(r4_sae_vjp, "sae_vjp", H4_tr_v, G4_tr_v, device, steps=320, lr=2e-3)
    r4_models["sae_topk_vjp_head"] = r4_sae_vjp

    r4_sae_pv = [TopKSAE(D_HIDDEN, 4096, 16) for _ in range(4)]
    for vi in range(4):
        _train_torch_observer(r4_sae_pv[vi], "sae_unsup", H4_tr_v[:, vi : vi + 1, :], G4_tr_v[:, vi : vi + 1, :], device, steps=260, lr=2e-3)
    r4_models["sae_per_visit"] = r4_sae_pv
    saved_weights["R4_B256_looped_bibae"] = {k: v.detach().cpu().half() for k, v in r4_bibae.state_dict().items()}

    # Helper to reconstruct H_hat & G_hat (zero test-time backward!) and build swap_delta_fn
    def _reconstruct_arm(arm_name: str, obj: Any, H_ev: np.ndarray, budget_b: int) -> tuple[np.ndarray, np.ndarray | None]:
        if arm_name in ("pca_traj", "bae_dense", "ctrl_random_haar", "ctrl_shuffled_visit"):
            return _apply_linear_codec_fp16(H_ev, obj, budget_b), None
        if arm_name == "pca_per_visit":
            h0 = _apply_linear_codec_fp16(H_ev[:, 0:1, :], obj[0], budget_b // 2)
            h1 = _apply_linear_codec_fp16(H_ev[:, 1:2, :], obj[1], budget_b // 2)
            return np.concatenate([h0, h1], axis=1), None
        if arm_name in ("c_bae_experimental", "sct_bae"):
            _, xh = obj.encode_decode_packets(H_ev)
            return xh, None
        Hc = torch.from_numpy((H_ev - mu_tr[None, :, :]).astype(np.float32)).to(device)
        with torch.no_grad():
            if arm_name == "bae_dense_nogramian":
                hh, _ = obj(Hc.reshape(Hc.shape[0], -1), quantize_fp16=True)
                return hh.reshape(H_ev.shape).cpu().numpy() + mu_tr[None, :, :], None
            if arm_name == "sae_per_visit":
                p0, _, _ = obj[0](Hc[:, 0, :], quantize_fp16=True)
                p1, _, _ = obj[1](Hc[:, 1, :], quantize_fp16=True)
                hh = torch.stack([p0, p1], dim=1).cpu().numpy() + mu_tr[None, :, :]
                return hh, None
            if arm_name == "sae_shared_iso_param":
                hh, _, _ = obj(Hc.reshape(-1, D_HIDDEN), quantize_fp16=True)
                return hh.reshape(H_ev.shape).cpu().numpy() + mu_tr[None, :, :], None
            if arm_name in ("sae_topk_vjp_head", "sae_vjp_iso_param"):
                _, hh, lh, _ = obj(Hc.reshape(-1, D_HIDDEN), quantize_fp16=True)
                return (
                    hh.reshape(H_ev.shape).cpu().numpy() + mu_tr[None, :, :],
                    lh.reshape(H_ev.shape).cpu().numpy() * g_rms,
                )
            if arm_name == "bae_looped_fwd_only":
                _, hh = obj(Hc, quantize_fp16=True)
                return hh.cpu().numpy() + mu_tr[None, :, :], None
            if arm_name == "looped_bibae":
                _, hh, lh, _ = obj(Hc, quantize_fp16=True)
                return hh.cpu().numpy() + mu_tr[None, :, :], lh.cpu().numpy() * g_rms
            if arm_name in ("positron_flat_lin", "positron_flat_iso_param"):
                _, hh, lh = obj(Hc.reshape(Hc.shape[0], -1), quantize_fp16=True)
                return (
                    hh.reshape(H_ev.shape).cpu().numpy() + mu_tr[None, :, :],
                    lh.reshape(H_ev.shape).cpu().numpy() * g_rms,
                )
        raise ValueError(arm_name)

    def _make_swap_fn(arm_name: str, obj: Any, H_ev: np.ndarray, *, target_exit: int | None = None) -> Any:
        """Build zero-backward top-k counterfactual swap delta function `[2, D]` for a given arm.

        When `target_exit=0` (`pass0_recurrent` mode), ranks and selects ALL `k` coordinates specifically
        within Pass-0 (`p0_L21_norm`) using the observer's Pass-0 latent/adjoint so all `k` edits act on
        the 22-layer recurrent boundary! When `target_exit=1` (`sim_2exit`), acts on Pass-1 (`p1_L21_norm`).
        """
        Hc = torch.from_numpy((H_ev - mu_tr[None, :, :]).astype(np.float32)).to(device)
        ex = 0 if target_exit is None else int(target_exit)
        with torch.no_grad():
            if arm_name == "looped_bibae":
                Z_all, _, lam_all, _ = obj(Hc, quantize_fp16=True)  # [N, 2, k_pass]
                def _fn(src_i: int, dst_i: int, k: int) -> np.ndarray:
                    dz = Z_all[dst_i, ex] - Z_all[src_i, ex]            # [k_pass]
                    lam_mid = 0.5 * (lam_all[src_i, ex] + lam_all[dst_i, ex])  # [D]
                    proj = torch.matmul(lam_mid, obj.dec_h.weight)      # [k_pass]
                    score = torch.abs(dz * proj)
                    top_idx = torch.topk(score, k=min(k, score.numel())).indices
                    dz_m = torch.zeros_like(dz)
                    dz_m[top_idx] = dz[top_idx]
                    out = np.zeros((2, D_HIDDEN), dtype=np.float32)
                    out[ex] = torch.matmul(dz_m, obj.dec_h.weight.T).cpu().numpy()
                    return out
                return _fn

            if arm_name == "bae_looped_fwd_only":
                Z_all, _ = obj(Hc, quantize_fp16=True)
                col_n = obj.dec_h.weight.norm(dim=0)
                def _fn(src_i: int, dst_i: int, k: int) -> np.ndarray:
                    dz = Z_all[dst_i, ex] - Z_all[src_i, ex]
                    score = torch.abs(dz * col_n)
                    top_idx = torch.topk(score, k=min(k, score.numel())).indices
                    dz_m = torch.zeros_like(dz)
                    dz_m[top_idx] = dz[top_idx]
                    out = np.zeros((2, D_HIDDEN), dtype=np.float32)
                    out[ex] = torch.matmul(dz_m, obj.dec_h.weight.T).cpu().numpy()
                    return out
                return _fn

            if arm_name in ("positron_flat_lin", "positron_flat_iso_param"):
                Z_all, _, lam_all = obj(Hc.reshape(Hc.shape[0], -1), quantize_fp16=True)
                sl = slice(ex * D_HIDDEN, (ex + 1) * D_HIDDEN)
                W_sl = obj.dec_h.weight[sl, :]  # [D, k_lat]
                def _fn(src_i: int, dst_i: int, k: int) -> np.ndarray:
                    dz = Z_all[dst_i] - Z_all[src_i]
                    lam_mid = 0.5 * (lam_all[src_i, sl] + lam_all[dst_i, sl])
                    proj = torch.matmul(lam_mid, W_sl)
                    score = torch.abs(dz * proj)
                    top_idx = torch.topk(score, k=min(k, score.numel())).indices
                    dz_m = torch.zeros_like(dz)
                    dz_m[top_idx] = dz[top_idx]
                    out = np.zeros((2, D_HIDDEN), dtype=np.float32)
                    out[ex] = torch.matmul(dz_m, W_sl.T).cpu().numpy()
                    return out
                return _fn

            if arm_name in ("sae_topk_vjp_head", "sae_vjp_iso_param"):
                f_all, _, lam_all, _ = obj(Hc.reshape(-1, D_HIDDEN), quantize_fp16=True)
                f_all = f_all.reshape(H_ev.shape[0], 2, -1)
                lam_all = lam_all.reshape(H_ev.shape[0], 2, -1)
                W_dec = obj.sae.W_dec
                def _fn(src_i: int, dst_i: int, k: int) -> np.ndarray:
                    df = f_all[dst_i, ex] - f_all[src_i, ex]  # [M]
                    lam_mid = 0.5 * (lam_all[src_i, ex] + lam_all[dst_i, ex])  # [D]
                    proj = torch.matmul(lam_mid, W_dec)  # [M]
                    score = torch.abs(df * proj)
                    top_idx = torch.topk(score, k=min(k, score.numel())).indices
                    df_m = torch.zeros_like(df)
                    df_m[top_idx] = df[top_idx]
                    out = np.zeros((2, D_HIDDEN), dtype=np.float32)
                    out[ex] = torch.matmul(df_m, W_dec.T).cpu().numpy()
                    return out
                return _fn

            if arm_name == "sae_per_visit":
                _, vals, idx = obj[ex](Hc[:, ex, :], quantize_fp16=True)
                fm = torch.zeros((Hc.shape[0], obj[ex].m_atoms), device=device)
                fm.scatter_(-1, idx, vals)
                W_dec = obj[ex].W_dec
                def _fn(src_i: int, dst_i: int, k: int) -> np.ndarray:
                    df = fm[dst_i] - fm[src_i]
                    top_idx = torch.topk(torch.abs(df), k=min(k, df.numel())).indices
                    df_m = torch.zeros_like(df)
                    df_m[top_idx] = df[top_idx]
                    out = np.zeros((2, D_HIDDEN), dtype=np.float32)
                    out[ex] = torch.matmul(df_m, W_dec.T).cpu().numpy()
                    return out
                return _fn

            if arm_name == "sae_shared_iso_param":
                _, vals, idx = obj(Hc.reshape(-1, D_HIDDEN), quantize_fp16=True)
                fm = torch.zeros((Hc.shape[0] * 2, obj.m_atoms), device=device)
                fm.scatter_(-1, idx, vals)
                fm = fm.reshape(Hc.shape[0], 2, -1)
                W_dec = obj.W_dec
                def _fn(src_i: int, dst_i: int, k: int) -> np.ndarray:
                    df = fm[dst_i, ex] - fm[src_i, ex]
                    top_idx = torch.topk(torch.abs(df), k=min(k, df.numel())).indices
                    df_m = torch.zeros_like(df)
                    df_m[top_idx] = df[top_idx]
                    out = np.zeros((2, D_HIDDEN), dtype=np.float32)
                    out[ex] = torch.matmul(df_m, W_dec.T).cpu().numpy()
                    return out
                return _fn

            if arm_name == "full_state_swap_ceiling":
                def _fn(src_i: int, dst_i: int, k: int) -> np.ndarray:
                    return H_ev[dst_i] - H_ev[src_i]
                return _fn

            if arm_name == "ctrl_random_k_sham":
                Z_all, _, _, _ = obj(Hc, quantize_fp16=True)
                rng_s = np.random.default_rng(777 + ex)
                def _fn(src_i: int, dst_i: int, k: int) -> np.ndarray:
                    dz = Z_all[dst_i, ex] - Z_all[src_i, ex]
                    idx_r = rng_s.choice(dz.numel(), size=min(k, dz.numel()), replace=False)
                    dz_m = torch.zeros_like(dz)
                    dz_m[idx_r] = dz[idx_r]
                    out = np.zeros((2, D_HIDDEN), dtype=np.float32)
                    out[ex] = torch.matmul(dz_m, obj.dec_h.weight.T).cpu().numpy()
                    return out
                return _fn
        raise ValueError(arm_name)

    def _evaluate_split_live(split_name: str, roots_sp: list[dict[str, Any]], plays_sp: list[dict[str, Any]], harv_sp: dict[str, Any]) -> dict[str, Any]:
        print(f"[BAE-05 WP4] Running live frozen BF16 evaluation on split={split_name} ({len(roots_sp)} roots / {len(plays_sp)} plays, ZERO test-time backward!)...", flush=True)
        # Pre-cache clean logits & p0_norm_seq (on CPU to keep VRAM clean!)
        clean_logits: list[torch.Tensor] = []
        clean_p0_seq: list[tuple[torch.Tensor, Any, torch.Tensor, torch.Tensor]] = []
        decoy_clean_cache: list[tuple[torch.Tensor, np.ndarray, np.ndarray, torch.Tensor, Any, torch.Tensor, torch.Tensor]] = []
        with torch.no_grad():
            for p in plays_sp:
                inp, am, pi = _prepare_batch(tok, [p["prompt"]], device)
                co = nanbeige_exact_2pass_forward(model, inp, am, pi, return_p0_seq=True)
                clean_logits.append(co["logits_last"].cpu())
                clean_p0_seq.append((
                    co["p0_norm_seq"].cpu(),
                    co["causal_mask"].cpu() if co["causal_mask"] is not None else None,
                    pi.cpu(),
                    co["cache_pos"].cpu(),
                ))
            for r in roots_sp:
                inp_d, am_d, pi_d = _prepare_batch(tok, [r["plays"]["decoy_probe"]["prompt"]], device)
                cd = nanbeige_exact_2pass_forward(model, inp_d, am_d, pi_d, return_p0_seq=True)
                decoy_clean_cache.append((
                    cd["logits_last"].cpu(),
                    cd["caps"]["p0_L21_norm"].squeeze(0).float().cpu().numpy(),
                    cd["caps"]["p1_L21_norm"].squeeze(0).float().cpu().numpy(),
                    cd["p0_norm_seq"].cpu(),
                    cd["causal_mask"].cpu() if cd["causal_mask"] is not None else None,
                    pi_d.cpu(),
                    cd["cache_pos"].cpu(),
                ))

        H_ev = harv_sp["H_2exit"]
        G_ev = harv_sp["G_2exit"]

        # 1. Tier A Representation Frontier (256 B & 512 B exact wire bytes)
        rep_frontier: dict[str, Any] = {}
        for budget_b in (256, 512):
            bkey = f"B{budget_b}"
            arm_names = [
                "bae_dense",
                "bae_dense_nogramian",
                "pca_traj",
                "c_bae_experimental",
                "sct_bae",
                "pca_per_visit",
                "sae_per_visit",
                "looped_bibae",
                "bae_looped_fwd_only",
                "positron_flat_lin",
                "sae_topk_vjp_head",
                "ctrl_shuffled_visit",
                "ctrl_random_haar",
            ]
            rep_arms: dict[str, Any] = {}
            for a_name in arm_names:
                h_hat, g_hat = _reconstruct_arm(a_name, trained_models[bkey][a_name], H_ev, budget_b)
                tang = _tangent_metrics_np(H_ev, h_hat, G_ev, g_hat)
                live = _eval_live_replay_2exit(model, tok, plays_sp, clean_logits, clean_p0_seq, h_hat, device)
                rep_arms[a_name] = {**tang, **live}
                print(
                    f"  [{split_name} {bkey}] {a_name:22s}: TV_sim={live['tv_sim_mean']:.5f} "
                    f"TV_p0cont={live['tv_p0_cont_mean']:.5f} incNMSE={tang['inc_nmse']:.4f} acc_sim={live['acc_sim']:.4f} acc_p0={live['acc_p0_cont']:.4f}",
                    flush=True,
                )

            # Paired root TV tests against primary Astra forecast & SAE baseline (BOTH simultaneous AND Pass-0 continuation!)
            paired_tv = {
                "bae_dense_vs_sae_per_visit_sim": paired_root_test(rep_arms["bae_dense"]["root_tv_sim"], rep_arms["sae_per_visit"]["root_tv_sim"]),
                "pca_traj_vs_sae_per_visit_sim": paired_root_test(rep_arms["pca_traj"]["root_tv_sim"], rep_arms["sae_per_visit"]["root_tv_sim"]),
                "bae_dense_vs_pca_traj_sim": paired_root_test(rep_arms["bae_dense"]["root_tv_sim"], rep_arms["pca_traj"]["root_tv_sim"]),
                "c_bae_vs_bae_dense_sim": paired_root_test(rep_arms["c_bae_experimental"]["root_tv_sim"], rep_arms["bae_dense"]["root_tv_sim"]),
                "c_bae_vs_sct_bae_sim": paired_root_test(rep_arms["c_bae_experimental"]["root_tv_sim"], rep_arms["sct_bae"]["root_tv_sim"]),
                "bae_dense_vs_ctrl_shuffled_visit_sim": paired_root_test(rep_arms["bae_dense"]["root_tv_sim"], rep_arms["ctrl_shuffled_visit"]["root_tv_sim"]),
                "bae_dense_vs_ctrl_random_haar_sim": paired_root_test(rep_arms["bae_dense"]["root_tv_sim"], rep_arms["ctrl_random_haar"]["root_tv_sim"]),
                "bae_dense_vs_sae_p0_cont": paired_root_test(rep_arms["bae_dense"]["root_tv_cont"], rep_arms["sae_per_visit"]["root_tv_cont"]),
                "pca_traj_vs_sae_p0_cont": paired_root_test(rep_arms["pca_traj"]["root_tv_cont"], rep_arms["sae_per_visit"]["root_tv_cont"]),
                "bae_dense_vs_pca_traj_p0_cont": paired_root_test(rep_arms["bae_dense"]["root_tv_cont"], rep_arms["pca_traj"]["root_tv_cont"]),
                "c_bae_vs_bae_dense_p0_cont": paired_root_test(rep_arms["c_bae_experimental"]["root_tv_cont"], rep_arms["bae_dense"]["root_tv_cont"]),
            }
            holm_tv = holm_bonferroni({k: v["wilcoxon_p"] for k, v in paired_tv.items()})
            for k in paired_tv:
                paired_tv[k]["holm_p"] = holm_tv[k]

            rep_frontier[bkey] = {
                "arms": {k: {mk: mv for mk, mv in v.items() if not mk.startswith("root_")} for k, v in rep_arms.items()},
                "paired_root_tv_tests": paired_tv,
            }

        # 2. Causal Frontier (256 B): BOTH (a) Pass-0 Recurrent Continuation Swap (22 layers!) AND (b) Sim-2Exit Swap!
        causal_arms_spec = [
            ("looped_bibae", trained_models["B256"]["looped_bibae"]),
            ("sae_topk_vjp_head", trained_models["B256"]["sae_topk_vjp_head"]),
            ("positron_flat_lin", trained_models["B256"]["positron_flat_lin"]),
            ("bae_looped_fwd_only", trained_models["B256"]["bae_looped_fwd_only"]),
            ("sae_per_visit", trained_models["B256"]["sae_per_visit"]),
            ("ctrl_random_k_sham", trained_models["B256"]["looped_bibae"]),
            # Tier-B iso-parameter/iso-FLOP causal arms (~626K params!)
            ("sae_vjp_iso_param", iso_models["sae_vjp_iso_param"]),
            ("sae_shared_iso_param", iso_models["sae_shared_iso_param"]),
            ("positron_flat_iso_param", iso_models["positron_flat_iso_param"]),
        ]

        # Precompute Tier-B iso-param tangent/replay metrics once
        iso_tang_cache: dict[str, Any] = {}
        for iso_name in ("sae_vjp_iso_param", "sae_shared_iso_param", "positron_flat_iso_param"):
            hh_i, gh_i = _reconstruct_arm(iso_name, iso_models[iso_name], H_ev, 256)
            tang_i = _tangent_metrics_np(H_ev, hh_i, G_ev, gh_i)
            live_i = _eval_live_replay_2exit(model, tok, plays_sp, clean_logits, clean_p0_seq, hh_i, device)
            iso_tang_cache[iso_name] = {
                **tang_i,
                "tv_sim_mean": live_i["tv_sim_mean"],
                "tv_p0_cont_mean": live_i["tv_p0_cont_mean"],
                "params": count_params(iso_models[iso_name]),
            }

        causal_modes_out: dict[str, Any] = {}
        for sw_mode, target_ex in (("pass0_recurrent", 0), ("sim_2exit", 1)):
            print(f"  [{split_name}] Evaluating Causal Frontier mode={sw_mode} (256 B live top-k swaps + rewrites + specificity)...", flush=True)
            ceil_res = _eval_live_counterfactual_swap(
                model, roots_sp, H_ev, harv_sp["margins"], clean_p0_seq, decoy_clean_cache,
                _make_swap_fn("full_state_swap_ceiling", None, H_ev, target_exit=target_ex),
                mode=sw_mode, ks=(8,), device=device,
            )
            ceil_rec = ceil_res["k8"]["orig_margin_recovery_mean"]
            print(f"    [{split_name} {sw_mode}] FULL-STATE CEILING: rec={ceil_rec:.4f}, flip_orig={ceil_res['k8']['orig_true_semantic_flip_rate']:.3f}", flush=True)

            c_arms: dict[str, Any] = {}
            root_rec_k8: dict[str, list[float]] = {}
            for a_name, a_obj in causal_arms_spec:
                sw = _eval_live_counterfactual_swap(
                    model, roots_sp, H_ev, harv_sp["margins"], clean_p0_seq, decoy_clean_cache,
                    _make_swap_fn(a_name, a_obj, H_ev, target_exit=target_ex),
                    mode=sw_mode, ks=(1, 2, 4, 8), device=device,
                )
                root_rec_k8[a_name] = sw["k8"]["root_orig_recovery"]
                clean_sw = {}
                for kk, kv in sw.items():
                    d_k = {mk: mv for mk, mv in kv.items() if mk != "root_orig_recovery"}
                    d_k["orig_pct_of_ceiling"] = round(d_k["orig_margin_recovery_mean"] / max(abs(ceil_rec), 1e-6), 5)
                    clean_sw[kk] = d_k
                if a_name in iso_tang_cache:
                    clean_sw["tangent_and_recon"] = iso_tang_cache[a_name]
                c_arms[a_name] = clean_sw
                print(
                    f"    [{split_name} {sw_mode} k8] {a_name:24s}: rec={clean_sw['k8']['orig_margin_recovery_mean']:.4f} "
                    f"({100*clean_sw['k8']['orig_pct_of_ceiling']:.1f}% ceil) flip_orig={clean_sw['k8']['orig_true_semantic_flip_rate']:.3f} "
                    f"flip_rew={clean_sw['k8']['rew_true_semantic_flip_rate']:.3f} "
                    f"rew_spur={clean_sw['k8']['rewrite_invariance_spurious_flip_rate']:.3f} "
                    f"decoy_spur={clean_sw['k8']['decoy_specificity_spurious_flip_rate']:.3f}",
                    flush=True,
                )

            paired_causal = {
                "looped_bibae_vs_sae_per_visit_k8": paired_root_test(root_rec_k8["looped_bibae"], root_rec_k8["sae_per_visit"]),
                "looped_bibae_vs_sae_topk_vjp_head_k8": paired_root_test(root_rec_k8["looped_bibae"], root_rec_k8["sae_topk_vjp_head"]),
                "looped_bibae_vs_bae_looped_fwd_only_k8": paired_root_test(root_rec_k8["looped_bibae"], root_rec_k8["bae_looped_fwd_only"]),
                "looped_bibae_vs_positron_flat_lin_k8": paired_root_test(root_rec_k8["looped_bibae"], root_rec_k8["positron_flat_lin"]),
                "looped_bibae_vs_ctrl_random_k_sham_k8": paired_root_test(root_rec_k8["looped_bibae"], root_rec_k8["ctrl_random_k_sham"]),
                "looped_bibae_vs_sae_vjp_iso_param_k8": paired_root_test(root_rec_k8["looped_bibae"], root_rec_k8["sae_vjp_iso_param"]),
                "looped_bibae_vs_positron_flat_iso_param_k8": paired_root_test(root_rec_k8["looped_bibae"], root_rec_k8["positron_flat_iso_param"]),
            }
            holm_c = holm_bonferroni({k: v["wilcoxon_p"] for k, v in paired_causal.items()})
            for k in paired_causal:
                paired_causal[k]["holm_p"] = holm_c[k]

            causal_modes_out[sw_mode] = {
                "full_state_swap_ceiling": {k: v for k, v in ceil_res["k8"].items() if k != "root_orig_recovery"},
                "arms": c_arms,
                "paired_root_k8_tests": paired_causal,
            }

        # 3. Secondary R=4 Macro-Visit Inkling Transfer Check @ 256 B (representation + tangent fidelity!)
        H4_ev = harv_sp["H_4v"]
        G4_ev = harv_sp["G_4v"]
        H4_c2p = torch.from_numpy((H4_ev - mu4_tr[None, :, :]).reshape(-1, 2, 2 * D_HIDDEN).astype(np.float32)).to(device)
        H4_cv = torch.from_numpy((H4_ev - mu4_tr[None, :, :]).astype(np.float32)).to(device)
        r4_summary: dict[str, Any] = {}
        with torch.no_grad():
            for r4_name in ("bae_dense", "pca_traj", "c_bae_experimental", "sct_bae", "looped_bibae", "bae_looped_fwd_only", "positron_flat_lin", "sae_topk_vjp_head", "sae_per_visit"):
                obj = r4_models[r4_name]
                g4_hat = None
                if r4_name in ("bae_dense", "pca_traj"):
                    h4_hat = _apply_linear_codec_fp16(H4_ev, obj, 256)
                elif r4_name in ("c_bae_experimental", "sct_bae"):
                    _, h4_hat = obj.encode_decode_packets(H4_ev)
                elif r4_name == "looped_bibae":
                    _, hh, lh, _ = obj(H4_c2p, quantize_fp16=True)
                    h4_hat = hh.reshape(-1, 4, D_HIDDEN).cpu().numpy() + mu4_tr[None, :, :]
                    g4_hat = lh.reshape(-1, 4, D_HIDDEN).cpu().numpy() * g4_rms
                elif r4_name == "bae_looped_fwd_only":
                    _, hh = obj(H4_c2p, quantize_fp16=True)
                    h4_hat = hh.reshape(-1, 4, D_HIDDEN).cpu().numpy() + mu4_tr[None, :, :]
                elif r4_name == "positron_flat_lin":
                    _, hh, lh = obj(H4_c2p.reshape(H4_c2p.shape[0], -1), quantize_fp16=True)
                    h4_hat = hh.reshape(-1, 4, D_HIDDEN).cpu().numpy() + mu4_tr[None, :, :]
                    g4_hat = lh.reshape(-1, 4, D_HIDDEN).cpu().numpy() * g4_rms
                elif r4_name == "sae_topk_vjp_head":
                    _, hh, lh, _ = obj(H4_cv.reshape(-1, D_HIDDEN), quantize_fp16=True)
                    h4_hat = hh.reshape(-1, 4, D_HIDDEN).cpu().numpy() + mu4_tr[None, :, :]
                    g4_hat = lh.reshape(-1, 4, D_HIDDEN).cpu().numpy() * g4_rms
                elif r4_name == "sae_per_visit":
                    parts = [obj[vi](H4_cv[:, vi, :], quantize_fp16=True)[0] for vi in range(4)]
                    h4_hat = torch.stack(parts, dim=1).cpu().numpy() + mu4_tr[None, :, :]
                tang4 = _tangent_metrics_np(H4_ev, h4_hat, G4_ev, g4_hat)
                # Live replay of the two stack-exit slices `[1, 3]` (`p0_L21_norm, p1_L21_norm`) from the 4-visit reconstruction!
                live4 = _eval_live_replay_2exit(model, tok, plays_sp, clean_logits, clean_p0_seq, h4_hat[:, [1, 3], :], device)
                r4_summary[r4_name] = {
                    **tang4,
                    "tv_sim_mean": live4["tv_sim_mean"],
                    "tv_p0_cont_mean": live4["tv_p0_cont_mean"],
                    "acc_sim": live4["acc_sim"],
                    "acc_p0_cont": live4["acc_p0_cont"],
                }
                print(
                    f"  [{split_name} R4_B256] {r4_name:22s}: TV_sim={live4['tv_sim_mean']:.5f} "
                    f"TV_p0cont={live4['tv_p0_cont_mean']:.5f} R2_H={tang4['r2_h']:.4f} R2_lam={tang4['r2_lam']:.4f} Fc={tang4['fc_tangent']:.4f}",
                    flush=True,
                )

        # Separate clean decoy accuracy & GAUGE-05 competence/confidence controls
        decoy_acc = float(np.mean([(float((dc[0][0, TRUE_ID] - dc[0][0, FALSE_ID]).item()) > 0.0) for dc in decoy_clean_cache]))
        comp_conf = _clean_competence_and_conf(plays_sp, harv_sp)
        comp_conf["clean_decoy_probe_accuracy"] = round(decoy_acc, 5)

        return {
            "split": split_name,
            "n_roots": len(roots_sp),
            "n_quad_plays": len(plays_sp),
            "test_time_backward_used": False,
            "representation_frontier": rep_frontier,
            "causal_frontier_256B_pass0_recurrent": causal_modes_out["pass0_recurrent"],
            "causal_frontier_256B_sim_2exit": causal_modes_out["sim_2exit"],
            "secondary_r4_macro_visit_256B": r4_summary,
            "separate_competence_and_output_confidence_controls": comp_conf,
            "epistemic_non_extrapolation_note": (
                "Intervention fidelity and counterfactual recovery measure circuit controllability on "
                "fresh benign Stagecraft pairs ONLY; never infer general reliability or safety from them."
            ),
        }

    # Evaluate DEV first and stream receipt!
    dev_receipt = _evaluate_split_live("dev", dev_roots, dev_plays, dv_harv)
    _write_json(RECEIPTS_DIR / "wp4_live_dev_receipt.json", dev_receipt)

    # Evaluate SEALED CONFIRMATION once dev is locked!
    conf_receipt = None
    if open_confirmation:
        print(f"[BAE-05 Phase 4] Opening SEALED confirmation split ({len(conf_plays)} plays)...", flush=True)
        cf_harv = harvest_plays(model, tok, conf_plays, device, compute_adjoints=True)
        conf_receipt = _evaluate_split_live("confirmation", conf_roots, conf_plays, cf_harv)
        _write_json(RECEIPTS_DIR / "wp4_live_confirmation_receipt.json", conf_receipt)

    # Verify frozen weights bit-identical!
    sha_after = _hash_model_weights(model)
    assert sha_before == sha_after, "FATAL: Frozen Nanbeige4.2-3B weights mutated!"

    # Save reproducible observer weights bundle & manifest
    weights_path = cache_dir / "bae05_nanbeige42_observers_fp16.pt"
    torch.save(saved_weights, weights_path)
    w_bytes = weights_path.stat().st_size
    w_sha = hashlib.sha256(weights_path.read_bytes()).hexdigest()
    w_manifest = {
        "schema": "bae05-observer-weights-manifest-v1",
        "model": CANONICAL_HF_REPO,
        "revision": CANONICAL_HF_REVISION,
        "base_weights_sha256_before": sha_before,
        "base_weights_sha256_after": sha_after,
        "base_weight_updates": 0,
        "weights_filename": weights_path.name,
        "weights_bytes": w_bytes,
        "weights_mb": round(w_bytes / (1024**2), 3),
        "weights_sha256": w_sha,
        "vramorama_lease_id": eff_lease,
        "peak_gpu_vram_mib": round(torch.cuda.max_memory_allocated() / (1024**2), 2),
        "total_wallclock_seconds": round(time.perf_counter() - t_start, 2),
        "confirmation_opened": bool(open_confirmation),
    }
    _write_json(RECEIPTS_DIR / "observer_weights_manifest.json", w_manifest)
    print(
        f"[BAE-05 COMPLETE] wallclock={w_manifest['total_wallclock_seconds']}s "
        f"base_weight_updates=0 weights_bundle={w_manifest['weights_mb']} MB sha={w_sha[:16]}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, default=Path("./bae05_local_cache"))
    ap.add_argument("--lease-id", type=str, default="auto")
    ap.add_argument("--skip-confirmation", action="store_true")
    args = ap.parse_args()
    run_full_prospective_campaign(
        model_dir=args.model_dir,
        cache_dir=args.cache_dir,
        lease_id=args.lease_id,
        open_confirmation=not args.skip_confirmation,
    )


if __name__ == "__main__":
    main()
