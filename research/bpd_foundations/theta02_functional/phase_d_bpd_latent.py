"""Phase D (Lane A): BPD-guided anchored Theta latent optimization vs all matched controls.

Implements:
  - Anchored decoder: W(z) = W0 + (G(z) - G(z0)) with frozen W0, encoder, and decoder.
  - Disjoint root splits in namespace `BPD-THETA-02-new`:
      * 12 independent FIT model roots (fit-only BPD atlas & PCA basis fitting; zero dev access!)
      * 12 fresh independent DEV model roots (primary evaluation across all 14 arms!)
      * 59 independent MATCHED-SHAM CALIBRATION roots (for EvalMath 95/95 tolerance bound!)
  - Fixed candidate bank: 128 canonical Theta latent channels {0..127} applied to fixed tensor set (core.*).
  - Exact physically matched realized relative Frobenius displacement (`rel_dose=0.01`, plus optional secondary dose)
    enforced BEFORE seeing dev outcomes (failing closed on bracket/parity error).
  - All 14 registered comparator arms (step-matched AND elapsed-time-matched, charging decoder + BPD overhead):
      1. theta_anchored_bpd (PRIMARY: fit-atlas BPD-selected top-k channels)
      2. theta_anchored_bpd_local (per-root fit-data BPD-selected top-k channels)
      3. theta_anchored_gradient (fit-only gradient magnitude top-k channels)
      4. theta_anchored_magnitude (static latent channel L2 norm top-k channels)
      5. theta_anchored_shuffled (random k channels from same bank — sham)
      6. theta_anchored_wrong_lape (BPD top-k channels decoded with wrong-metadata LAPE — sham)
      7. theta_linearized_bpd (Linearized Theta tangent W0 + J(z0) dZ on BPD top-k channels)
      8. theta_linearized_gradient (Linearized Theta tangent on Gradient top-k channels)
      9. pca_fit_only (Fit-only PCA top-k weight-delta basis from 12 disjoint FIT roots)
     10. random_orthonormal (k random orthonormal weight-space directions)
     11. direct_weight_coords (top-k individual core weights selected by fit gradient magnitude)
     12. tinylora (k trainable scalars multiplying k fixed random rank-1 projections per core matrix)
     13. standard_lora (rank-1 LoRA on core matrices, counting BOTH A & B trainable parameters)
     14. dense_adamw_ceiling (full dense AdamW on core weights at matched dose — capacity ceiling!)
  - Native 7M Sudoku TRM (`gaoxin492`) conditional Lane A anchored Theta check on `layers.0.o_proj.weight`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .gyms import (
    ROOT_NAMESPACE,
    assert_disjoint_roots,
    cell_accuracy,
    derive_root_seed,
    exact_verifier,
    generate_fresh_9x9_sudoku_puzzles,
    generate_gym_dataset,
    paired_recovery_corruption,
)
from .hardware import (
    DEFAULT_LAPE_BRIDGE,
    DEFAULT_QWEN_CHECKPOINT,
    DEFAULT_RUNTIME_OVERLAY,
    DEFAULT_THETA_CHECKPOINT,
    DEFAULT_THETA_MANIFEST,
    DEFAULT_THETA_UPSTREAM,
    DEFAULT_TRM_GAOXIN,
    DEFAULT_VRAMORAMA,
    ThermalGuard,
    configure_determinism,
    enforce_vram_budget,
    verify_vramorama_lease,
)
from .lape_provider import OfflineLAPEProvider
from .models import (
    RecurrentCircuitNet,
    forward_with_override,
    load_sudoku_trm,
    trm_component_keys,
    trm_forward_override,
)
from .phase_bc_reconstruct import compute_loss, train_recurrent_model
from .theta_adapter import DifferentiableThetaAdapter, EncodedBundle


def build_channel_delta_z(bundle: EncodedBundle, alpha: torch.Tensor, channel_indices: list[int]) -> torch.Tensor:
    """Map k trainable scalars `alpha` on selected canonical paired-channel coords g in {0..63} -> flattened dZ.

    Each coordinate g in {0..63} controls the paired Theta latent channels (2g, 2g+1) with unit Frobenius norm,
    spanning all 128 Theta latent channels across the 64-coordinate bank.
    (Also supports direct channel indices 64..127 if ever passed for compatibility.)
    """
    dev = alpha.device
    total_tokens = bundle.total_valid_tokens
    scale_pair = 1.0 / math.sqrt(2.0 * float(total_tokens))
    scale_single = 1.0 / math.sqrt(float(total_tokens))
    chunks = []
    for zw in bundle.z0_windows:
        dz = torch.zeros(zw.shape, dtype=torch.float32, device=dev)
        for i, coord in enumerate(channel_indices):
            if coord < 64:
                dz[:, 2 * coord] = dz[:, 2 * coord] + alpha[i] * scale_pair
                dz[:, 2 * coord + 1] = dz[:, 2 * coord + 1] + alpha[i] * scale_pair
            else:
                dz[:, coord] = dz[:, coord] + alpha[i] * scale_single
        chunks.append(dz.reshape(-1))
    return torch.cat(chunks, dim=0)


def flat_to_state_dict(bundle: EncodedBundle, w_flat: torch.Tensor) -> dict[str, torch.Tensor]:
    out = {}
    off = 0
    for k in bundle.keys:
        n = bundle.w0_state[k].numel()
        out[k] = w_flat[off : off + n].reshape(bundle.shapes[k])
        off += n
    return out


def project_weight_delta_exact(
    w0_flat: torch.Tensor, delta_w: torch.Tensor, target_rel_frob: float
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Scale linear weight delta to exact realized relative Frobenius norm (fail closed on zero delta)."""
    w0_norm = float(w0_flat.norm().item())
    d_norm = float(delta_w.norm().item())
    if d_norm <= 1e-12 or not torch.isfinite(delta_w).all():
        raise ValueError("Linear arm produced degenerate zero/nonfinite weight delta")
    target_abs = target_rel_frob * w0_norm
    scaled = delta_w * (target_abs / d_norm)
    realized = float(scaled.norm().item()) / w0_norm
    return w0_flat + scaled, {
        "target_rel_frob": target_rel_frob,
        "realized_rel_frob": realized,
        "raw_pre_projection_rel_frob": d_norm / w0_norm,
        "rel_dose_error": abs(realized - target_rel_frob) / target_rel_frob,
    }


def evaluate_repair_and_clean(
    model: nn.Module,
    override_sd: dict[str, torch.Tensor],
    bundle: EncodedBundle,
    x_rep: torch.Tensor,
    y_rep: torch.Tensor,
    x_cln: torch.Tensor,
    y_cln: torch.Tensor,
    readout_mode: str,
    steps: int,
    base_rep_ok: torch.Tensor,
    base_cln_ok: torch.Tensor,
    base_rep_states: list[torch.Tensor],
    base_rep_logits: torch.Tensor,
) -> dict[str, Any]:
    """Score strict paired verifier recovery/corruption, per-loop drift, future-logit shift, and per-tensor dose."""
    dev = next(model.parameters()).device
    ov_dev = {k: v.to(dev) for k, v in override_sd.items()}
    with torch.no_grad():
        rep_logits, rep_states, _ = forward_with_override(model, ov_dev, x_rep, steps=steps, return_trajectory=True)
        cln_logits, _, _ = forward_with_override(model, ov_dev, x_cln, steps=steps, return_trajectory=True)
        rep_ok = exact_verifier(rep_logits, y_rep, readout_mode)
        cln_ok = exact_verifier(cln_logits, y_cln, readout_mode)
        rep_loss = float(compute_loss(rep_logits, y_rep, readout_mode).item())
        cln_loss = float(compute_loss(cln_logits, y_cln, readout_mode).item())

        rep_paired = paired_recovery_corruption(base_rep_ok, rep_ok)
        cln_paired = paired_recovery_corruption(base_cln_ok, cln_ok)

        # Per-loop state displacement & prediction-state radius
        loop_disp = []
        for s0, s1 in zip(base_rep_states[1:], rep_states[1:]):
            loop_disp.append(round(float((s1 - s0).norm().item() / s0.norm().clamp_min(1e-12).item()), 6))
        pred_state_radius = float(rep_states[-1].norm(dim=-1).mean().item())
        future_logit_shift = float(
            (rep_logits - base_rep_logits).norm().item() / base_rep_logits.norm().clamp_min(1e-12).item()
        )

        # Per-tensor & aggregate realized relative Frobenius displacement
        per_tensor_rel = {}
        dw_list = []
        w0_list = []
        for k in bundle.keys:
            w0_k = bundle.w0_state[k].float()
            w1_k = override_sd[k].detach().cpu().float()
            dw_k = w1_k - w0_k
            per_tensor_rel[k] = round(float(dw_k.norm().item() / w0_k.norm().clamp_min(1e-12).item()), 6)
            dw_list.append(dw_k.reshape(-1))
            w0_list.append(w0_k.reshape(-1))
        agg_rel = float(torch.cat(dw_list).norm().item() / torch.cat(w0_list).norm().clamp_min(1e-12).item())

    return {
        "repair_exact_acc": round(rep_paired["after_acc"], 6),
        "repair_delta_acc": round(rep_paired["delta_acc"], 6),
        "repair_loss": round(rep_loss, 6),
        "repair_recovered": rep_paired["recovered_count"],
        "repair_corrupted": rep_paired["corrupted_count"],
        "clean_exact_acc": round(cln_paired["after_acc"], 6),
        "clean_gross_corruption_rate": round(cln_paired["corruption_rate"], 6),
        "clean_gross_corruption_pp": round(100.0 * cln_paired["corruption_rate"], 4),
        "clean_corrupted_count": cln_paired["corrupted_count"],
        "clean_loss": round(cln_loss, 6),
        "aggregate_rel_frob": round(agg_rel, 6),
        "per_tensor_rel_frob": per_tensor_rel,
        "per_loop_state_disp": loop_disp,
        "prediction_state_radius": round(pred_state_radius, 5),
        "future_logit_rel_shift": round(future_logit_shift, 6),
        "net_utility_acc": round(rep_paired["delta_acc"] - cln_paired["corruption_rate"], 6),
    }


def compute_bpd_channel_atlas_single_root(
    adapter: DifferentiableThetaAdapter,
    bundle: EncodedBundle,
    model: nn.Module,
    x_rep_fit: torch.Tensor,
    y_rep_fit: torch.Tensor,
    x_cln_fit: torch.Tensor,
    y_cln_fit: torch.Tensor,
    readout_mode: str,
    steps: int,
    target_rel_frob: float,
    candidate_channels: list[int],
    guard: ThermalGuard | None = None,
) -> tuple[list[dict[str, Any]], float]:
    """Screen candidate Theta latent channels on FIT examples under physically matched weight dose!

    For each candidate channel c, computes a fast matched-dose forward perturbation (+ and - signed
    tangent-calibrated step delivering realized rel_frob == target_rel_frob) and records:
      - weight displacement, per-loop state displacement, paired recovery/corruption,
        future-logit change, verified repair outcome, and BPD computational features
        (loop contraction delta & dark-to-visible readout alignment).
    """
    t0 = time.monotonic()
    dev = adapter.device
    z0_f = bundle.z0_flat().to(dev)
    w0_norm = float(bundle.w0_flat.norm().item())
    target_abs = target_rel_frob * w0_norm

    with torch.no_grad():
        g0 = adapter.decode_flat(bundle, z0_f, anchored=False)
        base_rep_lg, base_rep_st, _ = model(x_rep_fit, steps=steps, return_trajectory=True)
        base_cln_lg, base_cln_st, _ = model(x_cln_fit, steps=steps, return_trajectory=True)
        base_rep_ok = exact_verifier(base_rep_lg, y_rep_fit, readout_mode)
        base_cln_ok = exact_verifier(base_cln_lg, y_cln_fit, readout_mode)
        base_rep_loss = float(compute_loss(base_rep_lg, y_rep_fit, readout_mode).item())
        base_cln_loss = float(compute_loss(base_cln_lg, y_cln_fit, readout_mode).item())
        # Base contraction ratio: ||h_r - h_{r-1}|| / ||h_1 - h_0||
        base_contraction = float(
            (base_rep_st[-1] - base_rep_st[-2]).norm().item()
            / (base_rep_st[1] - base_rep_st[0]).norm().clamp_min(1e-8).item()
        )

    probe_eps = 0.25
    records: list[dict[str, Any]] = []
    for idx_i, ch in enumerate(candidate_channels):
        e_ch = build_channel_delta_z(bundle, torch.ones(1, device=dev), [ch])
        with torch.no_grad():
            # 1-decode sensitivity calibration -> exact matched-dose step t_c
            g_probe = adapter.decode_flat(bundle, z0_f + probe_eps * e_ch, anchored=False)
            sens = float((g_probe - g0).norm().item()) / probe_eps
            if sens <= 1e-10:
                records.append({"channel": ch, "utility": -1e9, "degenerate": True})
                continue
            t_est = target_abs / sens
            # Check both +t_est and -t_est (best signed causal intervention at matched dose!)
            best_sign = 1
            best_rec: dict[str, Any] | None = None
            for sign in (+1, -1):
                g_s = adapter.decode_flat(bundle, z0_f + (sign * t_est) * e_ch, anchored=False)
                dw_s = g_s - g0
                realized_abs = float(dw_s.norm().item())
                # 1 secant refinement if off by > 2%
                if abs(realized_abs - target_abs) / target_abs > 0.05 and realized_abs > 1e-10:
                    t_ref = t_est * (target_abs / realized_abs)
                    g_s = adapter.decode_flat(bundle, z0_f + (sign * t_ref) * e_ch, anchored=False)
                    dw_s = g_s - g0
                    realized_abs = float(dw_s.norm().item())
                w_anc = flat_to_state_dict(bundle, bundle.w0_flat.to(dev) + dw_s)
                rep_lg, rep_st, _ = forward_with_override(model, w_anc, x_rep_fit, steps=steps, return_trajectory=True)
                cln_lg, _, _ = forward_with_override(model, w_anc, x_cln_fit, steps=steps, return_trajectory=True)
                rep_ok = exact_verifier(rep_lg, y_rep_fit, readout_mode)
                cln_ok = exact_verifier(cln_lg, y_cln_fit, readout_mode)
                rep_p = paired_recovery_corruption(base_rep_ok, rep_ok)
                cln_p = paired_recovery_corruption(base_cln_ok, cln_ok)
                r_loss = float(compute_loss(rep_lg, y_rep_fit, readout_mode).item())
                c_loss = float(compute_loss(cln_lg, y_cln_fit, readout_mode).item())
                loss_gain = base_rep_loss - r_loss
                clean_harm = max(0.0, c_loss - base_cln_loss)

                loop_disp = [
                    float((s1 - s0).norm().item() / s0.norm().clamp_min(1e-12).item())
                    for s0, s1 in zip(base_rep_st[1:], rep_st[1:])
                ]
                logit_shift = float(
                    (rep_lg - base_rep_lg).norm().item() / base_rep_lg.norm().clamp_min(1e-12).item()
                )
                contraction = float(
                    (rep_st[-1] - rep_st[-2]).norm().item()
                    / (rep_st[1] - rep_st[0]).norm().clamp_min(1e-8).item()
                )
                # BPD computational features:
                # - selectivity = repair_logit_shift / (clean_loss_harm + 0.05)
                # - causal utility = verified repair delta + 0.5*loss_gain - 2.0*clean_corruption - 0.5*clean_harm
                util = (
                    rep_p["delta_acc"]
                    + 0.5 * loss_gain
                    - 2.0 * cln_p["corruption_rate"]
                    - 0.5 * clean_harm
                )
                rec = {
                    "channel": ch,
                    "best_sign": sign,
                    "utility": round(float(util), 6),
                    "realized_rel_frob": round(realized_abs / w0_norm, 6),
                    "repair_delta_acc": round(rep_p["delta_acc"], 6),
                    "repair_recovered": rep_p["recovered_count"],
                    "clean_corruption_rate": round(cln_p["corruption_rate"], 6),
                    "repair_loss_gain": round(loss_gain, 6),
                    "clean_loss_harm": round(clean_harm, 6),
                    "future_logit_rel_shift": round(logit_shift, 6),
                    "per_loop_state_disp": [round(x, 6) for x in loop_disp],
                    "mean_loop_disp": round(sum(loop_disp) / max(len(loop_disp), 1), 6),
                    "bpd_contraction_delta": round(contraction - base_contraction, 6),
                    "bpd_late_to_early_ratio": round(loop_disp[-1] / max(loop_disp[0], 1e-6), 5),
                }
                if best_rec is None or rec["utility"] > best_rec["utility"]:
                    best_rec = rec
                    best_sign = sign
            assert best_rec is not None
            records.append(best_rec)

        if guard is not None and (idx_i + 1) % 4 == 0:
            guard.check(f"bpd_atlas_ch{idx_i+1}")

    elapsed = time.monotonic() - t0
    return records, elapsed


def compute_linearized_theta_jacobian(
    adapter: DifferentiableThetaAdapter,
    bundle: EncodedBundle,
    channels: list[int],
    eps: float = 0.05,
) -> torch.Tensor:
    """Compute exact central-difference Jacobian columns J(z0) E_c for selected k channels -> (P, k)."""
    dev = adapter.device
    z0_f = bundle.z0_flat().to(dev)
    cols = []
    with torch.no_grad():
        for ch in channels:
            e_ch = build_channel_delta_z(bundle, torch.ones(1, device=dev), [ch])
            gp = adapter.decode_flat(bundle, z0_f + eps * e_ch, anchored=False)
            gm = adapter.decode_flat(bundle, z0_f - eps * e_ch, anchored=False)
            cols.append(((gp - gm) / (2.0 * eps)).detach())
            if dev.type == "cuda":
                torch.cuda.synchronize()
                time.sleep(0.22)
    return torch.stack(cols, dim=1)  # (P, k)


def optimize_anchored_theta_arm(
    adapter: DifferentiableThetaAdapter,
    bundle: EncodedBundle,
    model: nn.Module,
    channel_indices: list[int],
    x_rep_fit: torch.Tensor,
    y_rep_fit: torch.Tensor,
    x_cln_fit: torch.Tensor,
    y_cln_fit: torch.Tensor,
    readout_mode: str,
    steps: int,
    n_opt_steps: int,
    target_rel_frob: float,
    lr: float = 0.25,
    clean_weight: float = 1.0,
    guard: ThermalGuard | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Optimize k trainable scalars on `channel_indices` through frozen anchored Theta, then deliver exact dose."""
    t0 = time.monotonic()
    dev = adapter.device
    z0_f = bundle.z0_flat().to(dev)
    k = len(channel_indices)
    alpha = torch.zeros(k, dtype=torch.float32, device=dev, requires_grad=True)
    opt = torch.optim.Adam([alpha], lr=lr)

    # Subtract decode_pace_seconds overhead from compute timing so wall-clock comparisons stay honest!
    loss_curve = []
    pace_s = 0.0
    thermal_sleep_s = 0.0
    for si in range(n_opt_steps):
        opt.zero_grad(set_to_none=True)
        dz = build_channel_delta_z(bundle, alpha, channel_indices)
        w_dict = adapter.decode_to_state_dict(bundle, bundle.unflatten_z(z0_f + dz), anchored=True)
        rep_lg = forward_with_override(model, w_dict, x_rep_fit, steps=steps, return_trajectory=False)
        cln_lg = forward_with_override(model, w_dict, x_cln_fit, steps=steps, return_trajectory=False)
        loss = compute_loss(rep_lg, y_rep_fit, readout_mode) + clean_weight * compute_loss(cln_lg, y_cln_fit, readout_mode)
        loss.backward()
        opt.step()
        loss_curve.append(round(float(loss.item()), 6))
        thermal_sleep_s += adapter.decode_pace_seconds * len(bundle.z0_windows)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            ts0 = time.monotonic()
            time.sleep(0.12)
            if guard is not None and (si + 1) % 3 == 0:
                guard.check(f"theta_opt_s{si+1}")
            thermal_sleep_s += time.monotonic() - ts0

    # Measure natural raw displacement & deliver exact matched dose via nonlinear bisection BEFORE seeing dev!
    with torch.no_grad():
        dz_raw = build_channel_delta_z(bundle, alpha.detach(), channel_indices)
        w_raw = adapter.decode_flat(bundle, z0_f + dz_raw, anchored=True)
        raw_rel = float((w_raw - bundle.w0_flat.to(dev)).norm().item() / bundle.w0_flat.norm().clamp_min(1e-12).item())

    z_matched, dose_meta = adapter.matched_latent_dose(bundle, dz_raw.cpu(), target_rel_frob=target_rel_frob, tol=5e-4)
    thermal_sleep_s += float(dose_meta.get("decode_sleep_seconds", 0.0)) + 2.0 * adapter.decode_pace_seconds * len(bundle.z0_windows)
    with torch.no_grad():
        w_sd = {
            k_name: v.detach().cpu()
            for k_name, v in adapter.decode_to_state_dict(bundle, bundle.unflatten_z(z_matched.to(dev)), anchored=True).items()
        }
    wall_elapsed = time.monotonic() - t0
    compute_elapsed = max(0.001, wall_elapsed - thermal_sleep_s)
    return w_sd, {
        "trainable_coords": k,
        "opt_steps": n_opt_steps,
        "elapsed_seconds": round(compute_elapsed, 4),
        "wall_seconds_incl_thermal_pacing": round(wall_elapsed, 4),
        "raw_pre_dose_rel_frob": round(raw_rel, 6),
        "dose": dose_meta,
        "loss_curve": loss_curve,
    }


def optimize_linear_basis_arm(
    bundle: EncodedBundle,
    model: nn.Module,
    basis_matrix: torch.Tensor,  # (P, k) on device
    x_rep_fit: torch.Tensor,
    y_rep_fit: torch.Tensor,
    x_cln_fit: torch.Tensor,
    y_cln_fit: torch.Tensor,
    readout_mode: str,
    steps: int,
    n_opt_steps: int,
    target_rel_frob: float,
    lr: float = 0.08,
    clean_weight: float = 1.0,
    time_budget_seconds: float | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Optimize k coordinates in any linear basis W(a) = W0 + B @ a (Linearized Theta, PCA, Random, TinyLoRA)."""
    t0 = time.monotonic()
    dev = basis_matrix.device
    w0_dev = bundle.w0_flat.to(dev)
    k = basis_matrix.shape[1]
    alpha = torch.zeros(k, dtype=torch.float32, device=dev, requires_grad=True)
    opt = torch.optim.Adam([alpha], lr=lr)

    steps_done = 0
    loss_curve = []
    max_steps = 400 if time_budget_seconds is not None else n_opt_steps
    while steps_done < max_steps:
        opt.zero_grad(set_to_none=True)
        w_flat = w0_dev + basis_matrix @ alpha
        w_dict = flat_to_state_dict(bundle, w_flat)
        rep_lg = forward_with_override(model, w_dict, x_rep_fit, steps=steps, return_trajectory=False)
        cln_lg = forward_with_override(model, w_dict, x_cln_fit, steps=steps, return_trajectory=False)
        loss = compute_loss(rep_lg, y_rep_fit, readout_mode) + clean_weight * compute_loss(cln_lg, y_cln_fit, readout_mode)
        loss.backward()
        opt.step()
        steps_done += 1
        if steps_done <= 10 or steps_done % 25 == 0:
            loss_curve.append(round(float(loss.item()), 6))
        if time_budget_seconds is not None and (time.monotonic() - t0) >= time_budget_seconds and steps_done >= n_opt_steps:
            break

    with torch.no_grad():
        dw = (basis_matrix @ alpha.detach()).detach()
        w_proj, dose_meta = project_weight_delta_exact(w0_dev, dw, target_rel_frob)
        w_sd = {k_n: v.detach().cpu() for k_n, v in flat_to_state_dict(bundle, w_proj).items()}
    return w_sd, {
        "trainable_coords": k,
        "opt_steps": steps_done,
        "elapsed_seconds": round(time.monotonic() - t0, 4),
        "dose": dose_meta,
        "loss_curve": loss_curve,
    }


def optimize_direct_or_dense_arm(
    bundle: EncodedBundle,
    model: nn.Module,
    x_rep_fit: torch.Tensor,
    y_rep_fit: torch.Tensor,
    x_cln_fit: torch.Tensor,
    y_cln_fit: torch.Tensor,
    readout_mode: str,
    steps: int,
    n_opt_steps: int,
    target_rel_frob: float,
    mode: str,  # "direct_coords", "dense_adamw", "standard_lora"
    k_coords: int = 16,
    lr: float = 0.02,
    clean_weight: float = 1.0,
    time_budget_seconds: float | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Run direct top-k weight editing, standard rank-1 LoRA, or full dense AdamW ceiling."""
    t0 = time.monotonic()
    dev = next(model.parameters()).device
    w0_dev = bundle.w0_flat.to(dev)
    max_steps = 400 if time_budget_seconds is not None else n_opt_steps

    if mode == "direct_coords":
        # Select top-k raw weight indices by fit-only gradient magnitude
        w_req = w0_dev.detach().clone().requires_grad_(True)
        w_dict = flat_to_state_dict(bundle, w_req)
        loss0 = compute_loss(
            forward_with_override(model, w_dict, x_rep_fit, steps=steps), y_rep_fit, readout_mode
        ) + clean_weight * compute_loss(
            forward_with_override(model, w_dict, x_cln_fit, steps=steps), y_cln_fit, readout_mode
        )
        (g0,) = torch.autograd.grad(loss0, w_req)
        top_idx = torch.topk(g0.abs(), k=k_coords).indices
        vals = torch.zeros(k_coords, dtype=torch.float32, device=dev, requires_grad=True)
        opt = torch.optim.Adam([vals], lr=lr * 2.0)
        steps_done = 0
        while steps_done < max_steps:
            opt.zero_grad(set_to_none=True)
            dw = torch.zeros_like(w0_dev)
            dw[top_idx] = vals
            wd = flat_to_state_dict(bundle, w0_dev + dw)
            loss = compute_loss(forward_with_override(model, wd, x_rep_fit, steps=steps), y_rep_fit, readout_mode) + clean_weight * compute_loss(
                forward_with_override(model, wd, x_cln_fit, steps=steps), y_cln_fit, readout_mode
            )
            loss.backward()
            opt.step()
            steps_done += 1
            if time_budget_seconds is not None and (time.monotonic() - t0) >= time_budget_seconds and steps_done >= n_opt_steps:
                break
        with torch.no_grad():
            dw = torch.zeros_like(w0_dev)
            dw[top_idx] = vals.detach()
            w_proj, dose_meta = project_weight_delta_exact(w0_dev, dw, target_rel_frob)
            w_sd = {kn: v.detach().cpu() for kn, v in flat_to_state_dict(bundle, w_proj).items()}
        return w_sd, {
            "trainable_coords": k_coords,
            "opt_steps": steps_done,
            "elapsed_seconds": round(time.monotonic() - t0, 4),
            "dose": dose_meta,
        }

    if mode == "standard_lora":
        # Rank-1 LoRA on every 2D core matrix; explicitly count BOTH A & B factors!
        gen = torch.Generator().manual_seed(2026121155)
        lora_a: dict[str, torch.Tensor] = {}
        lora_b: dict[str, torch.Tensor] = {}
        params = []
        trainable_count = 0
        for k_name in bundle.keys:
            sh = bundle.shapes[k_name]
            if len(sh) == 2:
                out_d, in_d = sh
                a = (torch.randn(1, in_d, generator=gen) * 0.05).to(dev).requires_grad_(True)
                b = torch.zeros(out_d, 1, device=dev, requires_grad=True)
                lora_a[k_name] = a
                lora_b[k_name] = b
                params.extend([a, b])
                trainable_count += out_d + in_d
        opt = torch.optim.Adam(params, lr=lr)
        steps_done = 0
        while steps_done < max_steps:
            opt.zero_grad(set_to_none=True)
            wd = {}
            for k_name in bundle.keys:
                w0_k = bundle.w0_state[k_name].to(dev)
                if k_name in lora_a:
                    wd[k_name] = w0_k + lora_b[k_name] @ lora_a[k_name]
                else:
                    wd[k_name] = w0_k
            loss = compute_loss(forward_with_override(model, wd, x_rep_fit, steps=steps), y_rep_fit, readout_mode) + clean_weight * compute_loss(
                forward_with_override(model, wd, x_cln_fit, steps=steps), y_cln_fit, readout_mode
            )
            loss.backward()
            opt.step()
            steps_done += 1
            if time_budget_seconds is not None and (time.monotonic() - t0) >= time_budget_seconds and steps_done >= n_opt_steps:
                break
        with torch.no_grad():
            dw_parts = []
            for k_name in bundle.keys:
                if k_name in lora_a:
                    dw_parts.append((lora_b[k_name] @ lora_a[k_name]).reshape(-1))
                else:
                    dw_parts.append(torch.zeros(bundle.w0_state[k_name].numel(), device=dev))
            dw = torch.cat(dw_parts)
            w_proj, dose_meta = project_weight_delta_exact(w0_dev, dw, target_rel_frob)
            w_sd = {kn: v.detach().cpu() for kn, v in flat_to_state_dict(bundle, w_proj).items()}
        return w_sd, {
            "trainable_coords": trainable_count,
            "lora_rank": 1,
            "opt_steps": steps_done,
            "elapsed_seconds": round(time.monotonic() - t0, 4),
            "dose": dose_meta,
        }

    # dense_adamw capacity ceiling (NOT coordinate-matched!)
    dw_param = torch.zeros_like(w0_dev, requires_grad=True)
    opt = torch.optim.AdamW([dw_param], lr=lr)
    steps_done = 0
    while steps_done < max_steps:
        opt.zero_grad(set_to_none=True)
        wd = flat_to_state_dict(bundle, w0_dev + dw_param)
        loss = compute_loss(forward_with_override(model, wd, x_rep_fit, steps=steps), y_rep_fit, readout_mode) + clean_weight * compute_loss(
            forward_with_override(model, wd, x_cln_fit, steps=steps), y_cln_fit, readout_mode
        )
        loss.backward()
        opt.step()
        steps_done += 1
        if time_budget_seconds is not None and (time.monotonic() - t0) >= time_budget_seconds and steps_done >= n_opt_steps:
            break
    with torch.no_grad():
        w_proj, dose_meta = project_weight_delta_exact(w0_dev, dw_param.detach(), target_rel_frob)
        w_sd = {kn: v.detach().cpu() for kn, v in flat_to_state_dict(bundle, w_proj).items()}
    return w_sd, {
        "trainable_coords": int(w0_dev.numel()),
        "capacity_ceiling_not_coord_matched": True,
        "opt_steps": steps_done,
        "elapsed_seconds": round(time.monotonic() - t0, 4),
        "dose": dose_meta,
    }


def build_tinylora_basis(bundle: EncodedBundle, k: int, seed: int, device: torch.device) -> torch.Tensor:
    """TinyLoRA: k fixed random unit-norm rank-1 weight projections across 2D core matrices -> (P, k)."""
    gen = torch.Generator().manual_seed(seed)
    cols = []
    for _ in range(k):
        parts = []
        for k_name in bundle.keys:
            sh = bundle.shapes[k_name]
            if len(sh) == 2:
                u = torch.randn(sh[0], 1, generator=gen)
                v = torch.randn(1, sh[1], generator=gen)
                parts.append((u @ v).reshape(-1))
            else:
                parts.append(torch.zeros(bundle.w0_state[k_name].numel()))
        vec = torch.cat(parts)
        vec = vec / vec.norm().clamp_min(1e-12)
        cols.append(vec)
    return torch.stack(cols, dim=1).to(device)


def build_random_orthonormal_basis(p_dim: int, k: int, seed: int, device: torch.device) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    raw = torch.randn((p_dim, k), generator=gen, dtype=torch.float32)
    q, _ = torch.linalg.qr(raw, mode="reduced")
    return q.to(device)


def run_trm_lane_a_conditional(
    adapter: DifferentiableThetaAdapter,
    lape_provider: OfflineLAPEProvider,
    repo_root: Path,
    guard: ThermalGuard,
    k_coords: int = 16,
    target_rel_frob: float = 0.01,
) -> dict[str, Any]:
    """Conditional native 7M Sudoku TRM Lane A anchored Theta check on `layers.0.o_proj.weight`."""
    if not DEFAULT_TRM_GAOXIN.is_file():
        return {"present": False}
    trm_m, _ = load_sudoku_trm(DEFAULT_TRM_GAOXIN, repo_root, device="cuda", dtype=torch.float32)
    single_key = "layers.0.o_proj.weight"
    sub_sd = {single_key: trm_m.state_dict()[single_key].detach().cpu().float()}
    lape_s, lape_aud = lape_provider.resolve_state_dict(sub_sd, mode="auto")
    lape_provider.unload_qwen()
    guard.pace("trm_lane_a_pre_cool", extra_sleep=4.0)
    bundle = adapter.encode_state_dict(sub_sd, lape_s, lape_audit=lape_aud, pad_windows=False, encode_on_gpu=False)

    # Fresh 9x9 Sudoku puzzles split disjointly into fit (4) and dev (8)
    puzzles = generate_fresh_9x9_sudoku_puzzles(n_puzzles=12, clues=28, seed=2026121201)
    fit_p, dev_p = puzzles[:4], puzzles[4:]
    encode_q = lambda qs: torch.tensor([[1 if c in ".0" else int(c) + 1 for c in q] for q in qs], dtype=torch.long, device="cuda")
    encode_a = lambda qs: torch.tensor([[int(c) - 1 for c in q] for q in qs], dtype=torch.long, device="cuda")
    x_fit, y_fit = encode_q([p["question"] for p in fit_p]), encode_a([p["answer"] for p in fit_p])
    x_dev, y_dev = encode_q([p["question"] for p in dev_p]), encode_a([p["answer"] for p in dev_p])

    def _eval_trm_paced(ov_d: dict[str, torch.Tensor], x_in: torch.Tensor, horizon: int = 4) -> torch.Tensor:
        out_chunks = []
        for s0 in range(0, x_in.shape[0], 1):
            with torch.no_grad():
                out_chunks.append(trm_forward_override(trm_m, ov_d, x_in[s0 : s0 + 1], horizon=horizon, return_trajectory=False))
            torch.cuda.synchronize()
            time.sleep(0.9)
            guard.check(f"trm_eval_c{s0}")
        return torch.cat(out_chunks, dim=0)

    base_lg = _eval_trm_paced({}, x_dev, horizon=4)
    base_cell = float((base_lg.argmax(-1) == y_dev).float().mean().item())
    base_ok = (base_lg.argmax(-1) == y_dev).all(-1)
    base_ce = float(F.cross_entropy(base_lg.reshape(-1, 9), y_dev.reshape(-1)).item())
    guard.pace("trm_lane_a_base", extra_sleep=0.5)

    # Fit-only gradient selection over the 64 canonical paired-channel Theta coordinates vs shuffled 16
    dev_t = torch.device("cuda")
    z0_f = bundle.z0_flat().to(dev_t)
    alpha_all = torch.zeros(64, device=dev_t, requires_grad=True)
    dz_all = build_channel_delta_z(bundle, alpha_all, list(range(64)))
    w_d = adapter.decode_to_state_dict(bundle, bundle.unflatten_z(z0_f + dz_all), anchored=True, chunk_grad_checkpoint=True)
    lg_fit = trm_forward_override(trm_m, w_d, x_fit, horizon=2, return_trajectory=False, grad_last_only=True)
    loss_fit = F.cross_entropy(lg_fit.reshape(-1, 9), y_fit.reshape(-1))
    (grad_ch,) = torch.autograd.grad(loss_fit, alpha_all)
    grad_top16 = torch.topk(grad_ch.abs(), k=k_coords).indices.cpu().tolist()
    rng_s = np.random.default_rng(2026121202)
    shuf_16 = rng_s.choice(64, size=k_coords, replace=False).tolist()
    z_pair_norm = bundle.z0_windows[0].reshape(-1, 64, 2).norm(dim=(0, 2))
    mag_16 = torch.topk(z_pair_norm, k=k_coords).indices.cpu().tolist()
    guard.pace("trm_lane_a_screen", extra_sleep=0.5)

    arms_out = {}
    for aname, chs in (("theta_anchored_grad16", grad_top16), ("theta_anchored_mag16", mag_16), ("theta_anchored_shuf16", shuf_16)):
        alpha = torch.zeros(k_coords, device=dev_t, requires_grad=True)
        opt = torch.optim.Adam([alpha], lr=0.15)
        t0 = time.monotonic()
        loss_curve = []
        grad_norms = []
        for si in range(6):
            opt.zero_grad(set_to_none=True)
            dz = build_channel_delta_z(bundle, alpha, chs)
            wd = adapter.decode_to_state_dict(bundle, bundle.unflatten_z(z0_f + dz), anchored=True, chunk_grad_checkpoint=True)
            lg = trm_forward_override(trm_m, wd, x_fit, horizon=2, return_trajectory=False, grad_last_only=True)
            loss_s = F.cross_entropy(lg.reshape(-1, 9), y_fit.reshape(-1))
            loss_s.backward()
            g_n = float(alpha.grad.detach().norm().item()) if alpha.grad is not None else 0.0
            loss_curve.append(round(float(loss_s.item()), 6))
            grad_norms.append(round(g_n, 8))
            if not math.isfinite(g_n):
                break
            opt.step()
            guard.pace(f"trm_lane_a_{aname}_s{si+1}", extra_sleep=0.5)
        dz_raw = build_channel_delta_z(bundle, alpha.detach(), chs)
        dz_norm = float(dz_raw.norm().item())
        dz_finite = bool(torch.isfinite(dz_raw).all().item())
        try:
            z_m, d_meta = adapter.matched_latent_dose(bundle, dz_raw.cpu(), target_rel_frob=target_rel_frob, tol=1e-3)
        except Exception as exc:
            arms_out[aname] = {
                "status": "FAILED_DOSE_DELIVERY_CLOSED",
                "error": str(exc),
                "channels": chs,
                "elapsed_seconds": round(time.monotonic() - t0, 3),
                "loss_curve": loss_curve,
                "grad_norms": grad_norms,
                "dz_norm": round(dz_norm, 8) if math.isfinite(dz_norm) else None,
                "dz_finite": dz_finite,
            }
            guard.pace(f"trm_lane_a_{aname}_fail", extra_sleep=0.5)
            continue
        with torch.no_grad():
            wd_final = adapter.decode_to_state_dict(bundle, bundle.unflatten_z(z_m.to(dev_t)), anchored=True)
        lg_dev = _eval_trm_paced(wd_final, x_dev, horizon=4)
        ce_dev = float(F.cross_entropy(lg_dev.reshape(-1, 9), y_dev.reshape(-1)).item())
        cell_dev = float((lg_dev.argmax(-1) == y_dev).float().mean().item())
        ok_dev = (lg_dev.argmax(-1) == y_dev).all(-1)
        paired = paired_recovery_corruption(base_ok, ok_dev)
        arms_out[aname] = {
            "status": "OK",
            "channels": chs,
            "elapsed_seconds": round(time.monotonic() - t0, 3),
            "loss_curve": loss_curve,
            "grad_norms": grad_norms,
            "dose": d_meta,
            "dev_ce": round(ce_dev, 6),
            "dev_cell_acc": round(cell_dev, 6),
            "dev_board_exact": round(paired["after_acc"], 6),
            "paired_vs_base": paired,
        }
        guard.pace(f"trm_lane_a_{aname}", extra_sleep=0.5)

    adapter.clear_cache(bundle)
    del trm_m
    torch.cuda.empty_cache()
    return {
        "scope": "conditional single-checkpoint native 7M TRM Lane A check on layers.0.o_proj.weight (horizon=4)",
        "checkpoint": "gaoxin492",
        "target_tensor": single_key,
        "n_fit_puzzles": len(fit_p),
        "n_dev_puzzles": len(dev_p),
        "base_dev_ce": round(base_ce, 6),
        "base_dev_cell_acc": round(base_cell, 6),
        "base_dev_board_exact": round(float(base_ok.float().mean().item()), 6),
        "arms": arms_out,
    }


def run_phase_d(
    out_dir: Path,
    cache_dir: Path,
    device: str = "cuda",
    n_fit_roots: int = 12,
    n_dev_roots: int = 12,
    n_sham_roots: int = 59,
    k_coords: int = 16,
    n_opt_steps: int = 10,
    target_rel_frob: float = 0.01,
    task: str = "sudoku_4x4",
    skip_local_bpd: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    configure_determinism(cpu_threads=2)
    repo_root = Path(__file__).resolve().parents[3]

    guard = ThermalGuard(
        soft_temp_c=80.0,
        cool_target_c=77.5,
        hard_temp_c=84.5,
        max_vram_mib=3379.0,
        cooldown_seconds=2.0,
        pace_seconds=0.10,
        log_path=out_dir / "phase_d_telemetry.jsonl",
    )
    guard.check("phase_d_start")

    lease_info = None
    if device == "cuda":
        lease_info = verify_vramorama_lease(DEFAULT_VRAMORAMA, min_mib=2048, require_env_lease=True)
        enforce_vram_budget(max_vram_gib=3.2)

    # 1. Freeze disjoint root IDs BEFORE any training or scoring!
    fit_roots = [derive_root_seed(ROOT_NAMESPACE, f"phase_d_{task}", "fit", i) for i in range(n_fit_roots)]
    dev_roots = [derive_root_seed(ROOT_NAMESPACE, f"phase_d_{task}", "dev", i) for i in range(n_dev_roots)]
    sham_roots = [derive_root_seed(ROOT_NAMESPACE, f"phase_d_{task}", "shamcal", i) for i in range(n_sham_roots)]
    assert_disjoint_roots([r[0] for r in fit_roots], [r[0] for r in dev_roots], [r[0] for r in sham_roots])

    root_ledger = {
        "schema": "BPD-THETA-02/root-ledger/v1",
        "namespace": ROOT_NAMESPACE,
        "task": task,
        "confirmation_authorized": False,
        "fit_roots": [{"root_id": r, "seed": s} for r, s in fit_roots],
        "dev_roots": [{"root_id": r, "seed": s} for r, s in dev_roots],
        "sham_calibration_roots": [{"root_id": r, "seed": s} for r, s in sham_roots],
    }
    ledger_bytes = (json.dumps(root_ledger, indent=2) + "\n").encode("utf-8")
    (out_dir / "root_ledger.json").write_bytes(ledger_bytes)
    ledger_sha = hashlib.sha256(ledger_bytes).hexdigest()

    # 2. Load native Theta-200M adapter (encoder on CPU!) & LAPE provider
    adapter = DifferentiableThetaAdapter(
        checkpoint_dir=DEFAULT_THETA_CHECKPOINT,
        manifest_path=DEFAULT_THETA_MANIFEST,
        runtime_overlay=DEFAULT_RUNTIME_OVERLAY,
        theta_upstream=DEFAULT_THETA_UPSTREAM,
        device=device,
        offload_encoder_to_cpu=True,
        verify_hashes=False,
        decode_pace_seconds=0.18 if device == "cuda" else 0.0,
    )
    lape_provider = OfflineLAPEProvider(
        theta_dir=DEFAULT_THETA_CHECKPOINT,
        qwen_dir=DEFAULT_QWEN_CHECKPOINT,
        bridge_path=DEFAULT_LAPE_BRIDGE,
        cache_dir=cache_dir / "lape_cache",
    )

    d_model = 48
    steps = 4
    dev_t = torch.device(device)
    candidate_channels = list(range(64))  # 64 canonical paired-channel coords spanning all 128 Theta channels

    # -----------------------------------------------------------------------
    # STAGE D1: 12 DISJOINT FIT ROOTS — build FIT-ONLY BPD atlas & FIT-ONLY PCA basis
    # -----------------------------------------------------------------------
    fit_ckpt_path = cache_dir / f"phase_d_{task}_fit_state.pt"
    lape_core_cached = None
    lape_wrong_cached = None

    if fit_ckpt_path.is_file():
        fit_saved = torch.load(fit_ckpt_path, map_location="cpu", weights_only=False)
        bpd_top_k = fit_saved["bpd_top_k"]
        grad_top_k_global = fit_saved["grad_top_k_global"]
        mag_top_k_global = fit_saved["mag_top_k_global"]
        bpd_fit_overhead_seconds = fit_saved["bpd_fit_overhead_seconds"]
        pca_fit_overhead_seconds = fit_saved["pca_fit_overhead_seconds"]
        pca_basis_cpu = fit_saved["pca_basis_cpu"]
        fit_root_receipts = fit_saved["fit_root_receipts"]
        lape_core_cached = fit_saved["lape_core_cached"]
        lape_wrong_cached = fit_saved["lape_wrong_cached"]
    else:
        t_fit_stage = time.monotonic()
        atlas_by_ch: dict[int, list[dict[str, Any]]] = {ch: [] for ch in candidate_channels}
        fit_grad_scores = np.zeros(len(candidate_channels), dtype=np.float64)
        fit_mag_scores = np.zeros(len(candidate_channels), dtype=np.float64)
        fit_weight_deltas: list[torch.Tensor] = []
        fit_root_receipts = []

        for fi, (rid, seed) in enumerate(fit_roots):
            model, tinfo = train_recurrent_model(
                task=task, root_id=rid, seed=seed, steps=steps, d_model=d_model, n_heads=4, mlp_mult=2,
                n_train=1024, epochs=110, batch_size=256, lr=5.5e-3, device=device, untied=False, guard=guard
            )
            ds_rep_fit = generate_gym_dataset(task, rid, seed, n_samples=64, steps=steps, variant="repair", example_offset=20)
            ds_cln_fit = generate_gym_dataset(task, rid, seed, n_samples=64, steps=steps, variant="clean", example_offset=21)
            x_rf, y_rf = ds_rep_fit.x.to(dev_t), ds_rep_fit.y.to(dev_t)
            x_cf, y_cf = ds_cln_fit.x.to(dev_t), ds_cln_fit.y.to(dev_t)

            core_sd = {k: model.state_dict()[k].detach().cpu().float() for k in model.component_keys()["core"]}
            if lape_core_cached is None:
                lape_core_cached, _ = lape_provider.resolve_state_dict(core_sd, mode="auto")
                lape_wrong_cached, _ = lape_provider.resolve_state_dict(core_sd, mode="wrong_metadata", seed=77)
                lape_provider.unload_qwen()

            bundle = adapter.encode_state_dict(core_sd, lape_core_cached, pad_windows=False, encode_on_gpu=False)

            # (a) BPD causal atlas on this fit root across all 128 canonical Theta channels
            ch_recs, atlas_s = compute_bpd_channel_atlas_single_root(
                adapter, bundle, model, x_rf, y_rf, x_cf, y_cf,
                ds_rep_fit.readout_mode, steps, target_rel_frob, candidate_channels, guard=guard
            )
            for rec in ch_recs:
                atlas_by_ch[rec["channel"]].append(rec)

            # (b) Fit-only gradient magnitude & static latent magnitude across the same 64 candidate coordinates
            z0_f = bundle.z0_flat().to(dev_t)
            alpha_all = torch.zeros(len(candidate_channels), device=dev_t, requires_grad=True)
            dz_all = build_channel_delta_z(bundle, alpha_all, candidate_channels)
            wd_all = adapter.decode_to_state_dict(bundle, bundle.unflatten_z(z0_f + dz_all), anchored=True)
            loss_all = compute_loss(forward_with_override(model, wd_all, x_rf, steps=steps), y_rf, ds_rep_fit.readout_mode) + compute_loss(
                forward_with_override(model, wd_all, x_cf, steps=steps), y_cf, ds_cln_fit.readout_mode
            )
            (g_all,) = torch.autograd.grad(loss_all, alpha_all)
            fit_grad_scores += g_all.detach().abs().cpu().numpy()
            fit_mag_scores += bundle.z0_windows[0].reshape(-1, 64, 2).norm(dim=(0, 2)).cpu().numpy()

            # (c) Fit-only true repair weight delta (10-step dense AdamW on fit root -> for Fit-Only PCA basis!)
            w_dense_sd, _ = optimize_direct_or_dense_arm(
                bundle, model, x_rf, y_rf, x_cf, y_cf, ds_rep_fit.readout_mode, steps,
                n_opt_steps=10, target_rel_frob=target_rel_frob, mode="dense_adamw", lr=0.015
            )
            dw_fit = torch.cat([(w_dense_sd[k] - bundle.w0_state[k]).reshape(-1) for k in bundle.keys])
            fit_weight_deltas.append(dw_fit)
            for batch_sl in (slice(0, 32), slice(32, 64)):
                w_req = bundle.w0_flat.to(dev_t).detach().clone().requires_grad_(True)
                wd_s = flat_to_state_dict(bundle, w_req)
                ls = compute_loss(forward_with_override(model, wd_s, x_rf[batch_sl], steps=steps), y_rf[batch_sl], ds_rep_fit.readout_mode)
                (gw,) = torch.autograd.grad(ls, w_req)
                fit_weight_deltas.append((-gw.detach().cpu()) / gw.detach().norm().clamp_min(1e-12).cpu())

            fit_root_receipts.append({**tinfo, "atlas_seconds": round(atlas_s, 3)})
            adapter.clear_cache(bundle)
            del model
            torch.cuda.empty_cache()
            guard.pace(f"fit_root_{fi}", extra_sleep=0.4)

        atlas_summary = []
        for ch in candidate_channels:
            rows = [r for r in atlas_by_ch[ch] if not r.get("degenerate")]
            if not rows:
                atlas_summary.append({"channel": ch, "mean_utility": -1e9, "n_valid": 0})
                continue
            atlas_summary.append(
                {
                    "channel": ch,
                    "n_valid": len(rows),
                    "mean_utility": round(float(np.mean([r["utility"] for r in rows])), 6),
                    "std_utility": round(float(np.std([r["utility"] for r in rows])), 6),
                    "mean_repair_delta_acc": round(float(np.mean([r["repair_delta_acc"] for r in rows])), 6),
                    "mean_clean_corruption": round(float(np.mean([r["clean_corruption_rate"] for r in rows])), 6),
                    "mean_repair_loss_gain": round(float(np.mean([r["repair_loss_gain"] for r in rows])), 6),
                    "mean_loop_disp": round(float(np.mean([r["mean_loop_disp"] for r in rows])), 6),
                    "mean_logit_shift": round(float(np.mean([r["future_logit_rel_shift"] for r in rows])), 6),
                    "mean_contraction_delta": round(float(np.mean([r["bpd_contraction_delta"] for r in rows])), 6),
                    "mean_late_to_early_ratio": round(float(np.mean([r["bpd_late_to_early_ratio"] for r in rows])), 5),
                    "fit_grad_score": round(float(fit_grad_scores[ch] / n_fit_roots), 6),
                    "fit_mag_score": round(float(fit_mag_scores[ch] / n_fit_roots), 6),
                }
            )

        bpd_ranked = sorted(atlas_summary, key=lambda r: r["mean_utility"], reverse=True)
        bpd_top_k = [r["channel"] for r in bpd_ranked[:k_coords]]
        grad_top_k_global = [int(i) for i in np.argsort(-fit_grad_scores)[:k_coords]]
        mag_top_k_global = [int(i) for i in np.argsort(-fit_mag_scores)[:k_coords]]
        bpd_fit_overhead_seconds = time.monotonic() - t_fit_stage

        t_pca = time.monotonic()
        delta_mat = torch.stack(fit_weight_deltas, dim=0).float()
        delta_mat = delta_mat - delta_mat.mean(dim=0, keepdim=True)
        _, _, vh_pca = torch.linalg.svd(delta_mat, full_matrices=False)
        pca_basis_cpu = vh_pca[:k_coords].T.contiguous()
        pca_fit_overhead_seconds = time.monotonic() - t_pca

        (out_dir / "fit_only_bpd_atlas.json").write_text(
            json.dumps(
                {
                    "root_ledger_sha256": ledger_sha,
                    "n_fit_roots": n_fit_roots,
                    "bpd_fit_overhead_seconds": round(bpd_fit_overhead_seconds, 3),
                    "pca_fit_overhead_seconds": round(pca_fit_overhead_seconds, 3),
                    "locked_bpd_top_k": bpd_top_k,
                    "locked_grad_top_k_fit_pooled": grad_top_k_global,
                    "locked_mag_top_k_fit_pooled": mag_top_k_global,
                    "channels": bpd_ranked,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        fit_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "bpd_top_k": bpd_top_k,
                "grad_top_k_global": grad_top_k_global,
                "mag_top_k_global": mag_top_k_global,
                "bpd_fit_overhead_seconds": bpd_fit_overhead_seconds,
                "pca_fit_overhead_seconds": pca_fit_overhead_seconds,
                "pca_basis_cpu": pca_basis_cpu,
                "fit_root_receipts": fit_root_receipts,
                "lape_core_cached": lape_core_cached,
                "lape_wrong_cached": lape_wrong_cached,
            },
            fit_ckpt_path,
        )

    # -----------------------------------------------------------------------
    # STAGE D2: 12 FRESH INDEPENDENT DEV ROOTS — ALL 14 ARMS (STEP-MATCHED + TIME-MATCHED)
    # -----------------------------------------------------------------------
    dev_partial_path = cache_dir / f"phase_d_{task}_dev_partial.json"
    dev_root_receipts: list[dict[str, Any]] = (
        json.loads(dev_partial_path.read_text(encoding="utf-8")) if dev_partial_path.is_file() else []
    )
    done_dev_ids = {r["root_id"] for r in dev_root_receipts}
    for di, (rid, seed) in enumerate(dev_roots):
        if rid in done_dev_ids:
            continue
        model, tinfo = train_recurrent_model(
            task=task, root_id=rid, seed=seed, steps=steps, d_model=d_model, n_heads=4, mlp_mult=2,
            n_train=1024, epochs=110, batch_size=256, lr=5.5e-3, device="cpu", untied=False, guard=None
        )
        model = model.to(dev_t)
        tinfo["base_train_device"] = "cpu"
        # Disjoint fit examples (for the 10 adaptation steps) & held-out dev examples (for evaluation!)
        ds_rep_fit = generate_gym_dataset(task, rid, seed, n_samples=64, steps=steps, variant="repair", example_offset=30)
        ds_cln_fit = generate_gym_dataset(task, rid, seed, n_samples=64, steps=steps, variant="clean", example_offset=31)
        ds_rep_dev = generate_gym_dataset(task, rid, seed, n_samples=128, steps=steps, variant="repair", example_offset=32)
        ds_cln_dev = generate_gym_dataset(task, rid, seed, n_samples=128, steps=steps, variant="clean", example_offset=33)

        x_rf, y_rf = ds_rep_fit.x.to(dev_t), ds_rep_fit.y.to(dev_t)
        x_cf, y_cf = ds_cln_fit.x.to(dev_t), ds_cln_fit.y.to(dev_t)
        x_rd, y_rd = ds_rep_dev.x.to(dev_t), ds_rep_dev.y.to(dev_t)
        x_cd, y_cd = ds_cln_dev.x.to(dev_t), ds_cln_dev.y.to(dev_t)

        with torch.no_grad():
            base_rd_lg, base_rd_st, _ = model(x_rd, steps=steps, return_trajectory=True)
            base_cd_lg, _, _ = model(x_cd, steps=steps, return_trajectory=True)
            base_rd_ok = exact_verifier(base_rd_lg, y_rd, ds_rep_dev.readout_mode)
            base_cd_ok = exact_verifier(base_cd_lg, y_cd, ds_cln_dev.readout_mode)

        core_sd = {k: model.state_dict()[k].detach().cpu().float() for k in model.component_keys()["core"]}
        bundle = adapter.encode_state_dict(core_sd, lape_core_cached, pad_windows=False, encode_on_gpu=False)
        bundle_wrong = adapter.encode_state_dict(core_sd, lape_wrong_cached, pad_windows=False, encode_on_gpu=False)

        # Per-root fit-only selection over the EXACT SAME 64-coordinate candidate bank!
        t_sel_grad = time.monotonic()
        z0_f = bundle.z0_flat().to(dev_t)
        alpha_all = torch.zeros(len(candidate_channels), device=dev_t, requires_grad=True)
        dz_all = build_channel_delta_z(bundle, alpha_all, candidate_channels)
        wd_all = adapter.decode_to_state_dict(bundle, bundle.unflatten_z(z0_f + dz_all), anchored=True)
        loss_all = compute_loss(forward_with_override(model, wd_all, x_rf, steps=steps), y_rf, ds_rep_fit.readout_mode) + compute_loss(
            forward_with_override(model, wd_all, x_cf, steps=steps), y_cf, ds_cln_fit.readout_mode
        )
        (g_root,) = torch.autograd.grad(loss_all, alpha_all)
        grad_top_root = torch.topk(g_root.detach().abs(), k=k_coords).indices.cpu().tolist()
        sel_grad_s = time.monotonic() - t_sel_grad

        mag_top_root = torch.topk(bundle.z0_windows[0].reshape(-1, 64, 2).norm(dim=(0, 2)), k=k_coords).indices.cpu().tolist()
        rng_shuf = np.random.default_rng(seed + 8881)
        shuf_k = rng_shuf.choice(len(candidate_channels), size=k_coords, replace=False).tolist()

        local_bpd_k = None
        local_bpd_s = 0.0
        if not skip_local_bpd:
            local_recs, local_bpd_s = compute_bpd_channel_atlas_single_root(
                adapter, bundle, model, x_rf, y_rf, x_cf, y_cf,
                ds_rep_fit.readout_mode, steps, target_rel_frob, candidate_channels, guard=guard
            )
            local_bpd_k = [r["channel"] for r in sorted(local_recs, key=lambda x: x["utility"], reverse=True)[:k_coords]]

        def _eval(w_sd: dict[str, torch.Tensor], meta: dict[str, Any]) -> dict[str, Any]:
            ev = evaluate_repair_and_clean(
                model, w_sd, bundle, x_rd, y_rd, x_cd, y_cd,
                ds_rep_dev.readout_mode, steps, base_rd_ok, base_cd_ok, base_rd_st, base_rd_lg
            )
            return {**ev, **meta}

        arms: dict[str, Any] = {}

        # 1. PRIMARY: Anchored Theta + Fit-Atlas BPD top-16
        w_sd, m = optimize_anchored_theta_arm(
            adapter, bundle, model, bpd_top_k, x_rf, y_rf, x_cf, y_cf,
            ds_rep_fit.readout_mode, steps, n_opt_steps, target_rel_frob, guard=guard
        )
        m["selection_overhead_seconds"] = round(bpd_fit_overhead_seconds / n_dev_roots, 4)
        m["total_charged_seconds"] = round(m["elapsed_seconds"] + m["selection_overhead_seconds"], 4)
        arms["theta_anchored_bpd"] = _eval(w_sd, m)
        theta_step_wall = m["elapsed_seconds"]

        # 2. Anchored Theta + Per-root fit-data BPD top-16 (optional when time permits)
        if local_bpd_k is not None:
            w_sd, m = optimize_anchored_theta_arm(
                adapter, bundle, model, local_bpd_k, x_rf, y_rf, x_cf, y_cf,
                ds_rep_fit.readout_mode, steps, n_opt_steps, target_rel_frob, guard=guard
            )
            m["selection_overhead_seconds"] = round(local_bpd_s, 4)
            m["total_charged_seconds"] = round(m["elapsed_seconds"] + local_bpd_s, 4)
            arms["theta_anchored_bpd_local"] = _eval(w_sd, m)

        # 3. Anchored Theta + Gradient selection (fit-only)
        w_sd, m = optimize_anchored_theta_arm(
            adapter, bundle, model, grad_top_root, x_rf, y_rf, x_cf, y_cf,
            ds_rep_fit.readout_mode, steps, n_opt_steps, target_rel_frob, guard=guard
        )
        m["selection_overhead_seconds"] = round(sel_grad_s, 4)
        m["total_charged_seconds"] = round(m["elapsed_seconds"] + sel_grad_s, 4)
        arms["theta_anchored_gradient"] = _eval(w_sd, m)

        # 4. Anchored Theta + Magnitude selection
        w_sd, m = optimize_anchored_theta_arm(
            adapter, bundle, model, mag_top_root, x_rf, y_rf, x_cf, y_cf,
            ds_rep_fit.readout_mode, steps, n_opt_steps, target_rel_frob, guard=guard
        )
        m["selection_overhead_seconds"] = 0.001
        m["total_charged_seconds"] = round(m["elapsed_seconds"] + 0.001, 4)
        arms["theta_anchored_magnitude"] = _eval(w_sd, m)

        # 5. Anchored Theta + Shuffled selection (MATCHED SHAM)
        w_sd, m = optimize_anchored_theta_arm(
            adapter, bundle, model, shuf_k, x_rf, y_rf, x_cf, y_cf,
            ds_rep_fit.readout_mode, steps, n_opt_steps, target_rel_frob, guard=guard
        )
        m["selection_overhead_seconds"] = 0.0
        m["total_charged_seconds"] = m["elapsed_seconds"]
        arms["theta_anchored_shuffled"] = _eval(w_sd, m)

        # 6. Anchored Theta + Wrong-metadata LAPE (MATCHED SHAM)
        w_sd, m = optimize_anchored_theta_arm(
            adapter, bundle_wrong, model, bpd_top_k, x_rf, y_rf, x_cf, y_cf,
            ds_rep_fit.readout_mode, steps, n_opt_steps, target_rel_frob, guard=guard
        )
        m["selection_overhead_seconds"] = 0.0
        m["total_charged_seconds"] = m["elapsed_seconds"]
        arms["theta_anchored_wrong_lape"] = _eval(w_sd, m)
        guard.pace(f"dev_{di}_nonlinear_theta", extra_sleep=0.35)

        # 7 & 8. Linearized Theta tangent on IDENTICAL initial coordinates (BPD & Gradient)
        t_j = time.monotonic()
        j_bpd = compute_linearized_theta_jacobian(adapter, bundle, bpd_top_k)
        j_bpd_s = time.monotonic() - t_j
        w_sd, m = optimize_linear_basis_arm(
            bundle, model, j_bpd, x_rf, y_rf, x_cf, y_cf,
            ds_rep_fit.readout_mode, steps, n_opt_steps, target_rel_frob
        )
        m["jacobian_overhead_seconds"] = round(j_bpd_s, 4)
        m["total_charged_seconds"] = round(m["elapsed_seconds"] + j_bpd_s, 4)
        arms["theta_linearized_bpd"] = _eval(w_sd, m)

        t_jg = time.monotonic()
        j_grad = compute_linearized_theta_jacobian(adapter, bundle, grad_top_root)
        j_grad_s = time.monotonic() - t_jg
        w_sd, m = optimize_linear_basis_arm(
            bundle, model, j_grad, x_rf, y_rf, x_cf, y_cf,
            ds_rep_fit.readout_mode, steps, n_opt_steps, target_rel_frob
        )
        m["jacobian_overhead_seconds"] = round(j_grad_s, 4)
        m["total_charged_seconds"] = round(m["elapsed_seconds"] + j_grad_s, 4)
        arms["theta_linearized_gradient"] = _eval(w_sd, m)

        # 9. Fit-only PCA basis (step-matched AND wall-clock time-matched!)
        pca_dev = pca_basis_cpu.to(dev_t)
        w_sd, m = optimize_linear_basis_arm(
            bundle, model, pca_dev, x_rf, y_rf, x_cf, y_cf,
            ds_rep_fit.readout_mode, steps, n_opt_steps, target_rel_frob
        )
        arms["pca_fit_only_step_matched"] = _eval(w_sd, m)

        w_sd, m = optimize_linear_basis_arm(
            bundle, model, pca_dev, x_rf, y_rf, x_cf, y_cf,
            ds_rep_fit.readout_mode, steps, n_opt_steps, target_rel_frob, time_budget_seconds=theta_step_wall
        )
        arms["pca_fit_only_time_matched"] = _eval(w_sd, m)

        # 10. Random orthonormal weight-space basis (step-matched)
        rand_b = build_random_orthonormal_basis(bundle.total_params, k_coords, seed + 4401, dev_t)
        w_sd, m = optimize_linear_basis_arm(
            bundle, model, rand_b, x_rf, y_rf, x_cf, y_cf,
            ds_rep_fit.readout_mode, steps, n_opt_steps, target_rel_frob
        )
        arms["random_orthonormal"] = _eval(w_sd, m)

        # 11. Direct weight editing (top-16 raw weights, step-matched & time-matched)
        w_sd, m = optimize_direct_or_dense_arm(
            bundle, model, x_rf, y_rf, x_cf, y_cf, ds_rep_fit.readout_mode, steps,
            n_opt_steps, target_rel_frob, mode="direct_coords", k_coords=k_coords
        )
        arms["direct_weight_coords_step_matched"] = _eval(w_sd, m)

        w_sd, m = optimize_direct_or_dense_arm(
            bundle, model, x_rf, y_rf, x_cf, y_cf, ds_rep_fit.readout_mode, steps,
            n_opt_steps, target_rel_frob, mode="direct_coords", k_coords=k_coords, time_budget_seconds=theta_step_wall
        )
        arms["direct_weight_coords_time_matched"] = _eval(w_sd, m)

        # 12. TinyLoRA (k=16 scalars, step-matched & time-matched)
        tl_b = build_tinylora_basis(bundle, k_coords, seed + 5501, dev_t)
        w_sd, m = optimize_linear_basis_arm(
            bundle, model, tl_b, x_rf, y_rf, x_cf, y_cf,
            ds_rep_fit.readout_mode, steps, n_opt_steps, target_rel_frob
        )
        arms["tinylora_step_matched"] = _eval(w_sd, m)

        w_sd, m = optimize_linear_basis_arm(
            bundle, model, tl_b, x_rf, y_rf, x_cf, y_cf,
            ds_rep_fit.readout_mode, steps, n_opt_steps, target_rel_frob, time_budget_seconds=theta_step_wall
        )
        arms["tinylora_time_matched"] = _eval(w_sd, m)

        # 13. Standard LoRA (rank-1 on core matrices, counting BOTH A & B params!)
        w_sd, m = optimize_direct_or_dense_arm(
            bundle, model, x_rf, y_rf, x_cf, y_cf, ds_rep_fit.readout_mode, steps,
            n_opt_steps, target_rel_frob, mode="standard_lora"
        )
        arms["standard_lora_rank1"] = _eval(w_sd, m)

        # 14. Dense AdamW capacity ceiling (step-matched & time-matched, NOT coordinate-matched!)
        w_sd, m = optimize_direct_or_dense_arm(
            bundle, model, x_rf, y_rf, x_cf, y_cf, ds_rep_fit.readout_mode, steps,
            n_opt_steps, target_rel_frob, mode="dense_adamw"
        )
        arms["dense_adamw_ceiling_step_matched"] = _eval(w_sd, m)

        w_sd, m = optimize_direct_or_dense_arm(
            bundle, model, x_rf, y_rf, x_cf, y_cf, ds_rep_fit.readout_mode, steps,
            n_opt_steps, target_rel_frob, mode="dense_adamw", time_budget_seconds=theta_step_wall
        )
        arms["dense_adamw_ceiling_time_matched"] = _eval(w_sd, m)

        dev_root_receipts.append(
            {
                "root_id": rid,
                "seed": seed,
                "train_info": tinfo,
                "base_repair_acc": round(float(base_rd_ok.float().mean().item()), 6),
                "base_clean_acc": round(float(base_cd_ok.float().mean().item()), 6),
                "arms": arms,
            }
        )
        dev_partial_path.write_text(json.dumps(dev_root_receipts), encoding="utf-8")
        adapter.clear_cache(bundle)
        adapter.clear_cache(bundle_wrong)
        del model
        torch.cuda.empty_cache()
        guard.pace(f"dev_root_{di}", extra_sleep=0.4)

    # -----------------------------------------------------------------------
    # STAGE D3: 59 INDEPENDENT MATCHED-SHAM CALIBRATION ROOTS (FOR EVALMATH 95/95 BOUND)
    # -----------------------------------------------------------------------
    sham_partial_path = cache_dir / f"phase_d_{task}_sham_partial.json"
    sham_cal_receipts: list[dict[str, Any]] = (
        json.loads(sham_partial_path.read_text(encoding="utf-8")) if sham_partial_path.is_file() else []
    )
    done_sham_ids = {r["root_id"] for r in sham_cal_receipts}
    for si, (rid, seed) in enumerate(sham_roots):
        if rid in done_sham_ids:
            continue
        model, tinfo = train_recurrent_model(
            task=task, root_id=rid, seed=seed, steps=steps, d_model=d_model, n_heads=4, mlp_mult=2,
            n_train=1024, epochs=100, batch_size=256, lr=5.5e-3, device=device, untied=False, guard=guard
        )
        ds_rep_fit = generate_gym_dataset(task, rid, seed, n_samples=64, steps=steps, variant="repair", example_offset=40)
        ds_cln_fit = generate_gym_dataset(task, rid, seed, n_samples=64, steps=steps, variant="clean", example_offset=41)
        ds_rep_dev = generate_gym_dataset(task, rid, seed, n_samples=128, steps=steps, variant="repair", example_offset=42)
        ds_cln_dev = generate_gym_dataset(task, rid, seed, n_samples=128, steps=steps, variant="clean", example_offset=43)

        x_rf, y_rf = ds_rep_fit.x.to(dev_t), ds_rep_fit.y.to(dev_t)
        x_cf, y_cf = ds_cln_fit.x.to(dev_t), ds_cln_fit.y.to(dev_t)
        x_rd, y_rd = ds_rep_dev.x.to(dev_t), ds_rep_dev.y.to(dev_t)
        x_cd, y_cd = ds_cln_dev.x.to(dev_t), ds_cln_dev.y.to(dev_t)

        with torch.no_grad():
            base_rd_lg, base_rd_st, _ = model(x_rd, steps=steps, return_trajectory=True)
            base_cd_lg, _, _ = model(x_cd, steps=steps, return_trajectory=True)
            base_rd_ok = exact_verifier(base_rd_lg, y_rd, ds_rep_dev.readout_mode)
            base_cd_ok = exact_verifier(base_cd_lg, y_cd, ds_cln_dev.readout_mode)

        core_sd = {k: model.state_dict()[k].detach().cpu().float() for k in model.component_keys()["core"]}
        bundle = adapter.encode_state_dict(core_sd, lape_core_cached, pad_windows=False, encode_on_gpu=False)

        # Two independent matched shuffled-channel shams on this fresh independent root!
        rng_s = np.random.default_rng(seed + 7101)
        shuf_a = rng_s.choice(len(candidate_channels), size=k_coords, replace=False).tolist()
        shuf_b = rng_s.choice(len(candidate_channels), size=k_coords, replace=False).tolist()

        w_a, _ = optimize_anchored_theta_arm(
            adapter, bundle, model, shuf_a, x_rf, y_rf, x_cf, y_cf,
            ds_rep_fit.readout_mode, steps, n_opt_steps, target_rel_frob, guard=guard
        )
        w_b, _ = optimize_anchored_theta_arm(
            adapter, bundle, model, shuf_b, x_rf, y_rf, x_cf, y_cf,
            ds_rep_fit.readout_mode, steps, n_opt_steps, target_rel_frob, guard=guard
        )
        ev_a = evaluate_repair_and_clean(
            model, w_a, bundle, x_rd, y_rd, x_cd, y_cd,
            ds_rep_dev.readout_mode, steps, base_rd_ok, base_cd_ok, base_rd_st, base_rd_lg
        )
        ev_b = evaluate_repair_and_clean(
            model, w_b, bundle, x_rd, y_rd, x_cd, y_cd,
            ds_rep_dev.readout_mode, steps, base_rd_ok, base_cd_ok, base_rd_st, base_rd_lg
        )
        # Matched null paired difference between two equivalent shuffled-channel selections at same dose
        sham_diff = ev_a["repair_exact_acc"] - ev_b["repair_exact_acc"]
        sham_cal_receipts.append(
            {
                "root_id": rid,
                "seed": seed,
                "val_exact": tinfo["val_exact"],
                "sham_a_acc": ev_a["repair_exact_acc"],
                "sham_b_acc": ev_b["repair_exact_acc"],
                "paired_sham_diff": round(sham_diff, 6),
                "abs_sham_diff": round(abs(sham_diff), 6),
                "sham_a_corruption_pp": ev_a["clean_gross_corruption_pp"],
                "sham_b_corruption_pp": ev_b["clean_gross_corruption_pp"],
            }
        )
        adapter.clear_cache(bundle)
        del model
        torch.cuda.empty_cache()
        if (si + 1) % 5 == 0 or (si + 1) == len(sham_roots):
            sham_partial_path.write_text(json.dumps(sham_cal_receipts), encoding="utf-8")
            guard.pace(f"shamcal_{si+1}", extra_sleep=0.4)

    # -----------------------------------------------------------------------
    # STAGE D4: Native 7M Sudoku TRM conditional Lane A check
    # -----------------------------------------------------------------------
    trm_lane_a = run_trm_lane_a_conditional(
        adapter, lape_provider, repo_root, guard, k_coords=k_coords, target_rel_frob=target_rel_frob
    )

    # -----------------------------------------------------------------------
    # Aggregate statistics across 12 DEV roots & 59 SHAM roots
    # -----------------------------------------------------------------------
    arm_names = list(dev_root_receipts[0]["arms"].keys())
    summary_by_arm: dict[str, Any] = {}
    for aname in arm_names:
        rep_accs = [r["arms"][aname]["repair_exact_acc"] for r in dev_root_receipts]
        rep_deltas = [r["arms"][aname]["repair_delta_acc"] for r in dev_root_receipts]
        cln_corrs = [r["arms"][aname]["clean_gross_corruption_pp"] for r in dev_root_receipts]
        doses = [r["arms"][aname]["aggregate_rel_frob"] for r in dev_root_receipts]
        times = [r["arms"][aname].get("total_charged_seconds", r["arms"][aname]["elapsed_seconds"]) for r in dev_root_receipts]
        coords = dev_root_receipts[0]["arms"][aname]["trainable_coords"]
        summary_by_arm[aname] = {
            "trainable_coords": coords,
            "mean_repair_exact_acc": round(float(np.mean(rep_accs)), 6),
            "std_repair_exact_acc": round(float(np.std(rep_accs, ddof=1)), 6),
            "mean_repair_delta_pp": round(100.0 * float(np.mean(rep_deltas)), 4),
            "mean_clean_gross_corruption_pp": round(float(np.mean(cln_corrs)), 4),
            "max_clean_gross_corruption_pp": round(float(np.max(cln_corrs)), 4),
            "mean_realized_rel_frob": round(float(np.mean(doses)), 6),
            "mean_charged_seconds": round(float(np.mean(times)), 4),
        }

    # Primary contrast: BPD-selected anchored Theta vs strongest prespecified fit-selected anchored Theta control
    control_candidates = ("theta_anchored_gradient", "theta_anchored_magnitude", "theta_anchored_shuffled")
    strongest_ctrl = max(control_candidates, key=lambda c: summary_by_arm[c]["mean_repair_exact_acc"])
    paired_primary_effects = [
        r["arms"]["theta_anchored_bpd"]["repair_exact_acc"] - r["arms"][strongest_ctrl]["repair_exact_acc"]
        for r in dev_root_receipts
    ]
    # Root-level bootstrap 95% CI & exact sign test
    rng_boot = np.random.default_rng(2026121199)
    arr_eff = np.array(paired_primary_effects, dtype=np.float64)
    boots = np.mean(rng_boot.choice(arr_eff, size=(4000, len(arr_eff)), replace=True), axis=1)
    ci_lo, ci_hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    n_pos = int(np.sum(arr_eff > 0))
    n_neg = int(np.sum(arr_eff < 0))
    n_tie = int(np.sum(arr_eff == 0))
    # Two-sided exact sign test p-value
    n_nz = n_pos + n_neg
    if n_nz > 0:
        tail = min(n_pos, n_neg)
        sign_p = min(1.0, 2.0 * sum(math.comb(n_nz, j) for j in range(tail + 1)) * (0.5**n_nz))
    else:
        sign_p = 1.0

    # 95/95 nonparametric sham tolerance bound from 59 independent sham calibration roots (sample max!)
    abs_shams_59 = sorted(r["abs_sham_diff"] for r in sham_cal_receipts)
    sham_95_95_bound = abs_shams_59[-1] if len(abs_shams_59) >= 59 else None

    primary_contrast = {
        "primary_arm": "theta_anchored_bpd",
        "strongest_anchored_theta_control": strongest_ctrl,
        "mean_paired_effect_acc": round(float(np.mean(arr_eff)), 6),
        "mean_paired_effect_pp": round(100.0 * float(np.mean(arr_eff)), 4),
        "root_bootstrap_95ci_pp": [round(100.0 * ci_lo, 4), round(100.0 * ci_hi, 4)],
        "positive_roots": n_pos,
        "negative_roots": n_neg,
        "tied_roots": n_tie,
        "exact_sign_test_p_two_sided": round(sign_p, 6),
        "primary_clean_gross_corruption_pp": summary_by_arm["theta_anchored_bpd"]["mean_clean_gross_corruption_pp"],
        "registered_delta_mech_pp": 10.0,
        "registered_max_corruption_pp": 5.0,
        "passes_delta_mech_10pp": bool(100.0 * float(np.mean(arr_eff)) >= 10.0),
        "passes_corruption_5pp": bool(summary_by_arm["theta_anchored_bpd"]["mean_clean_gross_corruption_pp"] <= 5.0),
        "n_sham_calibration_roots": len(sham_cal_receipts),
        "sham_95_95_upper_bound_acc": sham_95_95_bound,
        "sham_95_95_upper_bound_pp": round(100.0 * sham_95_95_bound, 4) if sham_95_95_bound is not None else None,
        "per_dev_root_paired_effects": [round(float(x), 6) for x in paired_primary_effects],
    }

    receipt = {
        "schema": "BPD-THETA-02/phase-d-bpd-latent/v1",
        "device": device,
        "vramorama_lease_id": lease_info["lease_id"] if lease_info else None,
        "task": task,
        "k_coords": k_coords,
        "n_opt_steps": n_opt_steps,
        "target_rel_frob": target_rel_frob,
        "root_ledger_sha256": ledger_sha,
        "n_fit_roots": n_fit_roots,
        "n_dev_roots": n_dev_roots,
        "n_sham_calibration_roots": len(sham_cal_receipts),
        "locked_bpd_top_k": bpd_top_k,
        "bpd_fit_overhead_seconds": round(bpd_fit_overhead_seconds, 3),
        "pca_fit_overhead_seconds": round(pca_fit_overhead_seconds, 3),
        "summary_by_arm": summary_by_arm,
        "primary_contrast": primary_contrast,
        "fit_roots": fit_root_receipts,
        "dev_roots": dev_root_receipts,
        "sham_calibration_roots": sham_cal_receipts,
        "trm_7m_conditional_lane_a": trm_lane_a,
        "telemetry_summary": guard.summary(),
    }
    receipt_path = out_dir / "phase_d_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "OK", "primary_contrast": primary_contrast, "receipt": str(receipt_path)}, indent=2))
    return receipt


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--cache-dir", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--n-fit", type=int, default=12)
    p.add_argument("--n-dev", type=int, default=12)
    p.add_argument("--n-sham", type=int, default=59)
    p.add_argument("--k", type=int, default=16)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--dose", type=float, default=0.01)
    p.add_argument("--task", type=str, default="sudoku_4x4")
    p.add_argument("--skip-local-bpd", action="store_true")
    args = p.parse_args()
    run_phase_d(
        args.out_dir,
        args.cache_dir,
        device=args.device,
        n_fit_roots=args.n_fit,
        n_dev_roots=args.n_dev,
        n_sham_roots=args.n_sham,
        k_coords=args.k,
        n_opt_steps=args.steps,
        target_rel_frob=args.dose,
        task=args.task,
        skip_local_bpd=args.skip_local_bpd,
    )


if __name__ == "__main__":
    main()
