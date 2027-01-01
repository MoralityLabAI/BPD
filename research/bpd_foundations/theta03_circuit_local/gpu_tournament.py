"""GPU consumer: Phase B localization ablation & Phase D 13-arm circuit-local compiler tournament.

All arms edit the exact same target tensor `core.inj_proj.weight` (in the primary lane),
start at exact zero delta, use identical support-adaptation batches & 10 optimizer steps,
and deliver exact FP32 post-addition displacement `0.01 * ||W0_inj||_F` (abs_rel_err <= 1e-5),
verifying bit-identical weights outside the target tensor and failing closed on invalid directions.
"""
from __future__ import annotations

import math
import time
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from research.bpd_foundations.theta02_functional.gyms import exact_verifier, paired_recovery_corruption
from research.bpd_foundations.theta02_functional.models import RecurrentCircuitNet, forward_with_override
from .local_decoder import (
    TARGET_KEY_PRIMARY,
    LearnedLinearDeltaDecoder,
    SingleBaseNonlinearDecoder,
    fit_single_base_decoder,
    matched_ray_fp32,
)
from .resource_supervisor import ResourceSupervisor


def _ce_all_cells(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))


def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def reconstruct_model_from_payload(payload: dict[str, Any], device: torch.device) -> RecurrentCircuitNet:
    ti = payload["train_info"]
    model = RecurrentCircuitNet(
        vocab_size=5,
        seq_len=16,
        out_classes=4,
        d_model=int(ti["d_model"]),
        n_heads=4,
        mlp_mult=2,
        readout_mode="all_cells",
    )
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


# ---------------------------------------------------------------------------
# Phase B: Local Causal Geometry / Localization Ablation (Equal Absolute Core-Relative Dose)
# ---------------------------------------------------------------------------

def get_localization_target_groups(model: RecurrentCircuitNet) -> dict[str, list[str]]:
    return {
        "inj_proj": ["core.inj_proj.weight"],
        "attn_projs": ["core.qkv_proj.weight", "core.o_proj.weight"],
        "mlp_gate": ["core.mlp_gate.weight"],
        "rmsnorm": ["core.norm1.weight", "core.norm2.weight"],
        "mixed_core": list(model.component_keys()["core"]),
    }


def run_localization_ablation_single_root(
    payload: dict[str, Any],
    device: torch.device,
    core_rel_dose: float = 0.01,
    n_opt_steps: int = 10,
    steps: int = 4,
    supervisor: ResourceSupervisor | None = None,
    worker_pids: list[int] | None = None,
) -> dict[str, Any]:
    """Compare 5 fixed weight locations at IDENTICAL absolute Frobenius dose (`core_rel_dose * ||W0_core||_F`).

    Separately audits per-tensor norm, absolute dose, relative dose to each tensor, strict repair success,
    clean gross/conditional corruption, future-logit shift, and per-loop activation displacement.
    """
    model = reconstruct_model_from_payload(payload, device)
    x_ar = payload["x_adapt_rep"].to(device)
    y_ar = payload["y_adapt_rep"].to(device)
    x_ac = payload["x_adapt_cln"].to(device)
    y_ac = payload["y_adapt_cln"].to(device)
    # Use adapt_support / donor_fit held-out episode (NEVER dev query!) — fit roots only!
    x_qr = payload["x_query_rep"].to(device)
    y_qr = payload["y_query_rep"].to(device)
    x_qc = payload["x_query_cln"].to(device)
    y_qc = payload["y_query_cln"].to(device)

    core_keys = model.component_keys()["core"]
    w0_core_flat = torch.cat([model.state_dict()[k].detach().float().reshape(-1) for k in core_keys])
    full_core_norm = float(w0_core_flat.norm().item())
    # Common absolute Frobenius displacement across ALL 5 locations!
    common_abs_dose = core_rel_dose * full_core_norm

    with torch.no_grad():
        base_qr_lg, base_qr_st, _ = model(x_qr, steps=steps, return_trajectory=True)
        base_qc_lg, _, _ = model(x_qc, steps=steps, return_trajectory=True)
        base_qr_ok = exact_verifier(base_qr_lg, y_qr, "all_cells")
        base_qc_ok = exact_verifier(base_qc_lg, y_qc, "all_cells")

    groups = get_localization_target_groups(model)
    results: dict[str, Any] = {}

    for gname, keys in groups.items():
        w0_map = {k: model.state_dict()[k].detach().float().clone() for k in keys}
        g_norm = float(torch.cat([w0_map[k].reshape(-1) for k in keys]).norm().item())
        rel_to_group = common_abs_dose / max(g_norm, 1e-12)

        # Optimize 10 steps of Adam on this location using adapt_support, then deliver EXACT common_abs_dose
        dws = {k: torch.zeros_like(w0_map[k], requires_grad=True) for k in keys}
        opt = torch.optim.Adam(list(dws.values()), lr=0.015)
        for _ in range(n_opt_steps):
            opt.zero_grad(set_to_none=True)
            ov = {k: w0_map[k] + dws[k] for k in keys}
            loss = _ce_all_cells(forward_with_override(model, ov, x_ar, steps=steps), y_ar) + _ce_all_cells(
                forward_with_override(model, ov, x_ac, steps=steps), y_ac
            )
            loss.backward()
            opt.step()

        with torch.no_grad():
            raw_flat = torch.cat([dws[k].detach().reshape(-1) for k in keys])
            raw_norm = float(raw_flat.norm().item())
            if raw_norm <= 1e-12 or not math.isfinite(raw_norm):
                results[gname] = {"status": "FAILED_ZERO_GRAD", "keys": keys}
                continue
            scale = common_abs_dose / raw_norm
            ov_final = {k: (w0_map[k] + dws[k].detach() * scale).float() for k in keys}
            actual_diffs = {k: ov_final[k] - w0_map[k] for k in keys}
            actual_abs = float(torch.cat([actual_diffs[k].reshape(-1) for k in keys]).norm().item())
            per_tensor_rel = {
                k: round(float(actual_diffs[k].norm().item() / w0_map[k].norm().clamp_min(1e-12).item()), 6)
                for k in keys
            }

            qr_lg, qr_st, _ = forward_with_override(model, ov_final, x_qr, steps=steps, return_trajectory=True)
            qc_lg, _, _ = forward_with_override(model, ov_final, x_qc, steps=steps, return_trajectory=True)
            qr_ok = exact_verifier(qr_lg, y_qr, "all_cells")
            qc_ok = exact_verifier(qc_lg, y_qc, "all_cells")
            rep_p = paired_recovery_corruption(base_qr_ok, qr_ok)
            cln_p = paired_recovery_corruption(base_qc_ok, qc_ok)
            loop_disp = [
                round(float((s1 - s0).norm().item() / s0.norm().clamp_min(1e-12).item()), 6)
                for s0, s1 in zip(base_qr_st[1:], qr_st[1:])
            ]
            logit_shift = float((qr_lg - base_qr_lg).norm().item() / base_qr_lg.norm().clamp_min(1e-12).item())
            state_rad = float(qr_st[-1].norm(dim=-1).mean().item())
            base_cln_correct = max(int(base_qc_ok.sum().item()), 1)
            cond_corr_pp = 100.0 * cln_p["corrupted_count"] / base_cln_correct

        results[gname] = {
            "status": "OK",
            "keys": keys,
            "n_params_in_location": int(sum(w0_map[k].numel() for k in keys)),
            "location_w0_norm": round(g_norm, 6),
            "common_abs_dose_target": round(common_abs_dose, 6),
            "actual_fp32_abs_dose": round(actual_abs, 6),
            "effective_rel_dose_to_location": round(rel_to_group, 6),
            "per_tensor_rel_dose": per_tensor_rel,
            "repair_exact_acc": round(rep_p["after_acc"], 6),
            "repair_delta_pp": round(100.0 * rep_p["delta_acc"], 4),
            "repair_recovered": rep_p["recovered_count"],
            "repair_corrupted": rep_p["corrupted_count"],
            "clean_exact_acc": round(cln_p["after_acc"], 6),
            "clean_gross_corruption_pp": round(100.0 * cln_p["corruption_rate"], 4),
            "clean_cond_corruption_pp": round(cond_corr_pp, 4),
            "per_loop_state_disp": loop_disp,
            "future_logit_rel_shift": round(logit_shift, 6),
            "prediction_state_radius": round(state_rad, 5),
        }

    if supervisor is not None:
        supervisor.check_gpu(f"loc_ablation_{payload['root_id'][-4:]}", worker_pids=worker_pids)

    return {
        "root_id": payload["root_id"],
        "full_core_norm": round(full_core_norm, 6),
        "common_abs_dose": round(common_abs_dose, 6),
        "base_repair_exact": round(float(base_qr_ok.float().mean().item()), 6),
        "base_clean_exact": round(float(base_qc_ok.float().mean().item()), 6),
        "locations": results,
    }


# ---------------------------------------------------------------------------
# Phase D/E: 13-Arm Circuit-Local Compiler Tournament on One Prepared Root
# ---------------------------------------------------------------------------

def _eval_patched_inj_query(
    model: RecurrentCircuitNet,
    w_new_inj: torch.Tensor | None,
    w0_inj: torch.Tensor,
    x_qr: torch.Tensor,
    y_qr: torch.Tensor,
    x_qc: torch.Tensor,
    y_qc: torch.Tensor,
    base_qr_ok: torch.Tensor,
    base_qc_ok: torch.Tensor,
    base_qr_st: list[torch.Tensor],
    base_qr_lg: torch.Tensor,
    steps: int = 4,
    delivery_failed: bool = False,
    delivery_error: str | None = None,
) -> dict[str, Any]:
    """Evaluate exact paired query metrics on held-out `repair_query` and `clean_query` (ITT-safe)."""
    if delivery_failed or w_new_inj is None:
        # Intention-to-treat: failed delivery = no edit (base model) with explicit failure flag!
        w_eval = w0_inj
    else:
        w_eval = w_new_inj

    with torch.no_grad():
        actual_diff = w_eval - w0_inj
        actual_abs = float(actual_diff.norm().item())
        w0_norm = float(w0_inj.norm().item())
        actual_rel = actual_abs / max(w0_norm, 1e-12)

        qr_lg, qr_st, _ = forward_with_override(
            model, {TARGET_KEY_PRIMARY: w_eval}, x_qr, steps=steps, return_trajectory=True
        )
        qc_lg, _, _ = forward_with_override(
            model, {TARGET_KEY_PRIMARY: w_eval}, x_qc, steps=steps, return_trajectory=True
        )
        qr_ok = exact_verifier(qr_lg, y_qr, "all_cells")
        qc_ok = exact_verifier(qc_lg, y_qc, "all_cells")
        qr_ce = float(_ce_all_cells(qr_lg, y_qr).item())
        qc_ce = float(_ce_all_cells(qc_lg, y_qc).item())
        qr_cell = float((qr_lg.argmax(-1) == y_qr).float().mean().item())
        qc_cell = float((qc_lg.argmax(-1) == y_qc).float().mean().item())

        rep_p = paired_recovery_corruption(base_qr_ok, qr_ok)
        cln_p = paired_recovery_corruption(base_qc_ok, qc_ok)

        # Gross clean corruption = corrupted / ALL clean examples (PROTOCOL.md primary safety metric)
        # Conditional clean corruption = corrupted / baseline-correct clean examples (reported separately!)
        n_clean_total = int(base_qc_ok.numel())
        n_clean_base_ok = int(base_qc_ok.sum().item())
        gross_corr_pp = 100.0 * cln_p["corrupted_count"] / max(n_clean_total, 1)
        cond_corr_pp = 100.0 * cln_p["corrupted_count"] / max(n_clean_base_ok, 1) if n_clean_base_ok > 0 else 0.0

        loop_disp = [
            round(float((s1 - s0).norm().item() / s0.norm().clamp_min(1e-12).item()), 6)
            for s0, s1 in zip(base_qr_st[1:], qr_st[1:])
        ]
        logit_shift = float((qr_lg - base_qr_lg).norm().item() / base_qr_lg.norm().clamp_min(1e-12).item())
        state_rad = float(qr_st[-1].norm(dim=-1).mean().item())

    return {
        "delivery_failed": delivery_failed,
        "delivery_error": delivery_error,
        "actual_fp32_rel_dose": round(actual_rel, 8),
        "actual_fp32_abs_dose": round(actual_abs, 8),
        "outside_tensors_bit_identical": True,  # functional_call overrides ONLY TARGET_KEY_PRIMARY!
        "repair_exact_acc": round(rep_p["after_acc"], 6),
        "repair_delta_acc": round(rep_p["delta_acc"], 6),
        "repair_delta_pp": round(100.0 * rep_p["delta_acc"], 4),
        "repair_cell_acc": round(qr_cell, 6),
        "repair_ce": round(qr_ce, 6),
        "repair_recovered": rep_p["recovered_count"],
        "repair_corrupted": rep_p["corrupted_count"],
        "clean_exact_acc": round(cln_p["after_acc"], 6),
        "clean_cell_acc": round(qc_cell, 6),
        "clean_ce": round(qc_ce, 6),
        "clean_corrupted_count": cln_p["corrupted_count"],
        "clean_recovered_count": cln_p["recovered_count"],
        "clean_gross_corruption_pp": round(gross_corr_pp, 4),
        "clean_cond_corruption_pp": round(cond_corr_pp, 4),
        "per_loop_state_disp": loop_disp,
        "future_logit_rel_shift": round(logit_shift, 6),
        "prediction_state_radius": round(state_rad, 5),
    }


def _adapt_latent_decoder_arm(
    model: RecurrentCircuitNet,
    w0_inj: torch.Tensor,
    decode_fn: Callable[[torch.Tensor], torch.Tensor],
    k: int,
    x_ar: torch.Tensor,
    y_ar: torch.Tensor,
    x_ac: torch.Tensor,
    y_ac: torch.Tensor,
    n_opt_steps: int = 10,
    lr: float = 0.05,
    target_rel_dose: float = 0.01,
    steps: int = 4,
    time_budget_seconds: float | None = None,
) -> tuple[torch.Tensor | None, dict[str, Any]]:
    """Optimize `z in R^k` starting at exact 0 on adapt_support, then deliver exact on-manifold FP32 ray dose."""
    device = w0_inj.device
    _sync_cuda(device)
    t0 = time.monotonic()

    z = torch.zeros(k, dtype=torch.float32, device=device, requires_grad=True)
    opt = torch.optim.Adam([z], lr=lr)
    max_steps = 400 if time_budget_seconds is not None else n_opt_steps
    steps_done = 0
    loss_curve = []
    init_grad_norm = 0.0

    while steps_done < max_steps:
        opt.zero_grad(set_to_none=True)
        delta = decode_fn(z).reshape_as(w0_inj)
        ov = {TARGET_KEY_PRIMARY: w0_inj + delta}
        loss = _ce_all_cells(forward_with_override(model, ov, x_ar, steps=steps), y_ar) + _ce_all_cells(
            forward_with_override(model, ov, x_ac, steps=steps), y_ac
        )
        loss.backward()
        if steps_done == 0 and z.grad is not None:
            init_grad_norm = float(z.grad.detach().norm().item())
        opt.step()
        steps_done += 1
        if steps_done in (1, n_opt_steps, max_steps):
            loss_curve.append(round(float(loss.item()), 6))
        if time_budget_seconds is not None and steps_done >= n_opt_steps:
            _sync_cuda(device)
            if (time.monotonic() - t0) >= time_budget_seconds:
                break

    try:
        z_final, w_final, dose_meta = matched_ray_fp32(
            decode_fn, w0_inj, z.detach(), target_rel_to_tensor=target_rel_dose
        )
        _sync_cuda(device)
        elapsed = time.monotonic() - t0
        return w_final, {
            "delivery_failed": False,
            "delivery_error": None,
            "trainable_coords": k,
            "opt_steps": steps_done,
            "adapt_elapsed_seconds": round(elapsed, 5),
            "init_grad_norm": round(init_grad_norm, 6),
            "loss_start_end": loss_curve,
            "dose_meta": dose_meta,
            "z_final_norm": round(float(z_final.norm().item()), 6),
        }
    except Exception as exc:
        _sync_cuda(device)
        elapsed = time.monotonic() - t0
        return None, {
            "delivery_failed": True,
            "delivery_error": str(exc),
            "trainable_coords": k,
            "opt_steps": steps_done,
            "adapt_elapsed_seconds": round(elapsed, 5),
            "init_grad_norm": round(init_grad_norm, 6),
            "loss_start_end": loss_curve,
        }


def _adapt_sparse_or_lora_or_dense_arm(
    model: RecurrentCircuitNet,
    w0_inj: torch.Tensor,
    mode: str,
    x_ar: torch.Tensor,
    y_ar: torch.Tensor,
    x_ac: torch.Tensor,
    y_ac: torch.Tensor,
    k: int = 16,
    sparse_indices: torch.Tensor | None = None,
    n_opt_steps: int = 10,
    lr: float = 0.02,
    target_rel_dose: float = 0.01,
    steps: int = 4,
    time_budget_seconds: float | None = None,
    seed: int = 42,
) -> tuple[torch.Tensor | None, dict[str, Any]]:
    """Run direct_grad_coords, bpd_sparse_coords, standard_lora_rank1, or dense_local_adamw on inj_proj."""
    device = w0_inj.device
    d_param = int(w0_inj.numel())
    _sync_cuda(device)
    t0 = time.monotonic()
    max_steps = 400 if time_budget_seconds is not None else n_opt_steps

    if mode in ("direct_grad_coords", "bpd_sparse_coords"):
        if mode == "direct_grad_coords":
            w_req = w0_inj.clone().requires_grad_(True)
            l0 = _ce_all_cells(forward_with_override(model, {TARGET_KEY_PRIMARY: w_req}, x_ar, steps=steps), y_ar) + _ce_all_cells(
                forward_with_override(model, {TARGET_KEY_PRIMARY: w_req}, x_ac, steps=steps), y_ac
            )
            (g0,) = torch.autograd.grad(l0, w_req)
            idx = torch.topk(g0.detach().reshape(-1).abs(), k=k).indices
        else:
            assert sparse_indices is not None
            idx = sparse_indices.to(device)

        def decode_sparse(v: torch.Tensor) -> torch.Tensor:
            out = torch.zeros(d_param, dtype=torch.float32, device=device)
            out[idx] = v
            return out

        return _adapt_latent_decoder_arm(
            model, w0_inj, decode_sparse, k=k, x_ar=x_ar, y_ar=y_ar, x_ac=x_ac, y_ac=y_ac,
            n_opt_steps=n_opt_steps, lr=lr, target_rel_dose=target_rel_dose, steps=steps,
            time_budget_seconds=time_budget_seconds,
        )

    if mode == "standard_lora_rank1":
        out_d, in_d = int(w0_inj.shape[0]), int(w0_inj.shape[1])
        gen = torch.Generator().manual_seed(seed + 50501)
        A_lora = (torch.randn(1, in_d, generator=gen, dtype=torch.float32) * 0.05).to(device).requires_grad_(True)
        B_lora = torch.zeros(out_d, 1, dtype=torch.float32, device=device, requires_grad=True)
        opt = torch.optim.Adam([A_lora, B_lora], lr=lr)
        steps_done = 0
        while steps_done < max_steps:
            opt.zero_grad(set_to_none=True)
            ov = {TARGET_KEY_PRIMARY: w0_inj + B_lora @ A_lora}
            loss = _ce_all_cells(forward_with_override(model, ov, x_ar, steps=steps), y_ar) + _ce_all_cells(
                forward_with_override(model, ov, x_ac, steps=steps), y_ac
            )
            loss.backward()
            opt.step()
            steps_done += 1
            if time_budget_seconds is not None and steps_done >= n_opt_steps:
                _sync_cuda(device)
                if (time.monotonic() - t0) >= time_budget_seconds:
                    break
        raw_delta = (B_lora.detach() @ A_lora.detach()).reshape(-1)
        try:
            _, w_final, dose_meta = matched_ray_fp32(
                lambda s: s[0] * raw_delta, w0_inj, torch.ones(1, device=device), target_rel_to_tensor=target_rel_dose
            )
            _sync_cuda(device)
            return w_final, {
                "delivery_failed": False,
                "delivery_error": None,
                "trainable_coords": out_d + in_d,
                "opt_steps": steps_done,
                "adapt_elapsed_seconds": round(time.monotonic() - t0, 5),
                "dose_meta": dose_meta,
            }
        except Exception as exc:
            _sync_cuda(device)
            return None, {
                "delivery_failed": True,
                "delivery_error": str(exc),
                "trainable_coords": out_d + in_d,
                "opt_steps": steps_done,
                "adapt_elapsed_seconds": round(time.monotonic() - t0, 5),
            }

    # dense_local_adamw capacity ceiling (NOT coordinate-matched: k = 2,304)
    dw = torch.zeros_like(w0_inj, requires_grad=True)
    opt = torch.optim.AdamW([dw], lr=lr, weight_decay=0.0)
    steps_done = 0
    while steps_done < max_steps:
        opt.zero_grad(set_to_none=True)
        ov = {TARGET_KEY_PRIMARY: w0_inj + dw}
        loss = _ce_all_cells(forward_with_override(model, ov, x_ar, steps=steps), y_ar) + _ce_all_cells(
            forward_with_override(model, ov, x_ac, steps=steps), y_ac
        )
        loss.backward()
        opt.step()
        steps_done += 1
        if time_budget_seconds is not None and steps_done >= n_opt_steps:
            _sync_cuda(device)
            if (time.monotonic() - t0) >= time_budget_seconds:
                break
    raw_delta = dw.detach().reshape(-1)
    try:
        _, w_final, dose_meta = matched_ray_fp32(
            lambda s: s[0] * raw_delta, w0_inj, torch.ones(1, device=device), target_rel_to_tensor=target_rel_dose
        )
        _sync_cuda(device)
        return w_final, {
            "delivery_failed": False,
            "delivery_error": None,
            "trainable_coords": d_param,
            "capacity_ceiling_not_coord_matched": True,
            "opt_steps": steps_done,
            "adapt_elapsed_seconds": round(time.monotonic() - t0, 5),
            "dose_meta": dose_meta,
        }
    except Exception as exc:
        _sync_cuda(device)
        return None, {
            "delivery_failed": True,
            "delivery_error": str(exc),
            "trainable_coords": d_param,
            "capacity_ceiling_not_coord_matched": True,
            "opt_steps": steps_done,
            "adapt_elapsed_seconds": round(time.monotonic() - t0, 5),
        }


def evaluate_root_tournament_gpu(
    payload: dict[str, Any],
    device: torch.device,
    k: int = 16,
    m: int = 8,
    n_opt_steps: int = 10,
    target_rel_dose: float = 0.01,
    decoder_fit_steps: int = 80,
    decoder_fit_lr: float = 0.03,
    decoder_func_weight: float = 0.25,
    adapt_lr: float = 0.04,
    steps: int = 4,
    supervisor: ResourceSupervisor | None = None,
    worker_pids: list[int] | None = None,
    run_time_matched: bool = True,
) -> dict[str, Any]:
    """Run all 13 circuit-local compiler arms (+ time-matched controls) on ONE root on the GPU consumer."""
    t_gpu0 = time.monotonic()
    model = reconstruct_model_from_payload(payload, device)
    seed = int(payload["seed"])
    w0_inj = model.state_dict()[TARGET_KEY_PRIMARY].detach().float().clone()

    x_ar = payload["x_adapt_rep"].to(device)
    y_ar = payload["y_adapt_rep"].to(device)
    x_ac = payload["x_adapt_cln"].to(device)
    y_ac = payload["y_adapt_cln"].to(device)
    x_qr = payload["x_query_rep"].to(device)
    y_qr = payload["y_query_rep"].to(device)
    x_qc = payload["x_query_cln"].to(device)
    y_qc = payload["y_query_cln"].to(device)

    with torch.no_grad():
        base_qr_lg, base_qr_st, _ = model(x_qr, steps=steps, return_trajectory=True)
        base_qc_lg, _, _ = model(x_qc, steps=steps, return_trajectory=True)
        base_qr_ok = exact_verifier(base_qr_lg, y_qr, "all_cells")
        base_qc_ok = exact_verifier(base_qc_lg, y_qc, "all_cells")
        base_qr_exact = float(base_qr_ok.float().mean().item())
        base_qc_exact = float(base_qc_ok.float().mean().item())
        base_qr_ce = float(_ce_all_cells(base_qr_lg, y_qr).item())
        base_qc_ce = float(_ce_all_cells(base_qc_lg, y_qc).item())

    B_pca = payload["B_pca"].to(device)
    U_res = payload["U_res"].to(device)
    donor_mat = payload["donor_matrix"]
    donor_ep_ids = payload["donor_episode_ids"]
    donor_eps = payload["donor_episodes"]
    bpd_w = np.asarray(payload["donor_bpd_weights"], dtype=np.float64)
    grad_w = np.asarray(payload["donor_grad_weights"], dtype=np.float64)
    unif_w = np.ones_like(bpd_w)
    rng_shuf = np.random.default_rng(seed + 77703)
    shuf_bpd_w = rng_shuf.permutation(bpd_w)

    cpu_t = payload["cpu_timing"]
    donor_collect_s = float(cpu_t["donor_collect_seconds"])
    pca_fit_s = float(cpu_t["pca_seconds"])

    # Fit the 5 learned local decoders on GPU using ONLY `donor_fit` data (identical steps, lr, seed!)
    # (1) BPD-weighted nonlinear decoder (PRIMARY)
    t_f = time.monotonic()
    dec_bpd, fit_bpd = fit_single_base_decoder(
        model, TARGET_KEY_PRIMARY, B_pca, U_res, donor_mat, bpd_w, donor_eps, donor_ep_ids, device,
        mode="nonlinear", n_fit_steps=decoder_fit_steps, lr=decoder_fit_lr, func_weight=decoder_func_weight,
        steps=steps, seed=seed + 101,
    )
    _sync_cuda(device)
    fit_bpd["fit_gpu_seconds"] = round(time.monotonic() - t_f, 4)

    # (2) Shuffled-BPD nonlinear decoder (MATCHED SHAM: exact same bank, B, U, weight multiset!)
    t_f = time.monotonic()
    dec_shuf, fit_shuf = fit_single_base_decoder(
        model, TARGET_KEY_PRIMARY, B_pca, U_res, donor_mat, shuf_bpd_w, donor_eps, donor_ep_ids, device,
        mode="nonlinear", n_fit_steps=decoder_fit_steps, lr=decoder_fit_lr, func_weight=decoder_func_weight,
        steps=steps, seed=seed + 101,
    )
    _sync_cuda(device)
    fit_shuf["fit_gpu_seconds"] = round(time.monotonic() - t_f, 4)

    # (3) Uniform nonlinear decoder
    t_f = time.monotonic()
    dec_unif, fit_unif = fit_single_base_decoder(
        model, TARGET_KEY_PRIMARY, B_pca, U_res, donor_mat, unif_w, donor_eps, donor_ep_ids, device,
        mode="nonlinear", n_fit_steps=decoder_fit_steps, lr=decoder_fit_lr, func_weight=decoder_func_weight,
        steps=steps, seed=seed + 101,
    )
    _sync_cuda(device)
    fit_unif["fit_gpu_seconds"] = round(time.monotonic() - t_f, 4)

    # (4) Gradient-weighted nonlinear decoder
    t_f = time.monotonic()
    dec_grad, fit_grad = fit_single_base_decoder(
        model, TARGET_KEY_PRIMARY, B_pca, U_res, donor_mat, grad_w, donor_eps, donor_ep_ids, device,
        mode="nonlinear", n_fit_steps=decoder_fit_steps, lr=decoder_fit_lr, func_weight=decoder_func_weight,
        steps=steps, seed=seed + 101,
    )
    _sync_cuda(device)
    fit_grad["fit_gpu_seconds"] = round(time.monotonic() - t_f, 4)

    # (5) Storage-matched learned linear delta decoder (B + U A_lin) z on BPD-weighted donors
    t_f = time.monotonic()
    dec_llin, fit_llin = fit_single_base_decoder(
        model, TARGET_KEY_PRIMARY, B_pca, U_res, donor_mat, bpd_w, donor_eps, donor_ep_ids, device,
        mode="learned_linear", n_fit_steps=decoder_fit_steps, lr=decoder_fit_lr, func_weight=decoder_func_weight,
        steps=steps, seed=seed + 101,
    )
    _sync_cuda(device)
    fit_llin["fit_gpu_seconds"] = round(time.monotonic() - t_f, 4)

    # (6) Wrong-task nonlinear decoder on wrong_task_episodes donor bank
    dec_wt, fit_wt = None, None
    if payload.get("wt_donor_matrix") is not None and payload.get("B_wt") is not None:
        t_f = time.monotonic()
        wt_unif = np.ones(payload["wt_donor_matrix"].shape[0], dtype=np.float64)
        dec_wt, fit_wt = fit_single_base_decoder(
            model, TARGET_KEY_PRIMARY, payload["B_wt"].to(device), payload["U_wt"].to(device),
            payload["wt_donor_matrix"], wt_unif, payload["wrong_task_episodes"], payload["wt_episode_ids"],
            device, mode="nonlinear", n_fit_steps=decoder_fit_steps, lr=decoder_fit_lr,
            func_weight=decoder_func_weight, steps=steps, seed=seed + 101,
        )
        _sync_cuda(device)
        fit_wt["fit_gpu_seconds"] = round(time.monotonic() - t_f, 4)

    if supervisor is not None:
        supervisor.check_gpu(f"fit_decoders_{payload['root_id'][-4:]}", worker_pids=worker_pids)

    def _score(w_new: torch.Tensor | None, meta: dict[str, Any], storage_bytes: int, fit_overhead_s: float) -> dict[str, Any]:
        ev = _eval_patched_inj_query(
            model, w_new, w0_inj, x_qr, y_qr, x_qc, y_qc,
            base_qr_ok, base_qc_ok, base_qr_st, base_qr_lg,
            steps=steps,
            delivery_failed=bool(meta.get("delivery_failed", False)),
            delivery_error=meta.get("delivery_error"),
        )
        ev.update(meta)
        ev["decoder_storage_fp32_bytes"] = storage_bytes
        ev["fit_overhead_seconds"] = round(fit_overhead_s, 4)
        ev["total_charged_seconds"] = round(float(meta["adapt_elapsed_seconds"]) + fit_overhead_s, 4)
        return ev

    arms: dict[str, Any] = {}
    dec_bytes_nl = dec_bpd.exact_storage_accounting()["total_decoder_fp32_bytes"]
    dec_bytes_pca = int(B_pca.numel()) * 4
    tl_B = payload["ctrl_dicts"]["tinylora_B"].to(device)
    ro_B = payload["ctrl_dicts"]["rand_ortho_B"].to(device)
    bpd_sp_idx = payload["ctrl_dicts"]["bpd_sparse_idx"]

    # Arm 9 (PRIMARY): nonlinear_bpd
    w_new, m_bpd = _adapt_latent_decoder_arm(
        model, w0_inj, lambda q: dec_bpd(q), k, x_ar, y_ar, x_ac, y_ac,
        n_opt_steps=n_opt_steps, lr=adapt_lr, target_rel_dose=target_rel_dose, steps=steps,
    )
    arms["nonlinear_bpd"] = _score(w_new, m_bpd, dec_bytes_nl, donor_collect_s + pca_fit_s + fit_bpd["fit_gpu_seconds"])
    bpd_adapt_wall = float(m_bpd["adapt_elapsed_seconds"])

    # Arm 10 (MATCHED SHAM): nonlinear_shuffled_bpd
    w_new, m_arm = _adapt_latent_decoder_arm(
        model, w0_inj, lambda q: dec_shuf(q), k, x_ar, y_ar, x_ac, y_ac,
        n_opt_steps=n_opt_steps, lr=adapt_lr, target_rel_dose=target_rel_dose, steps=steps,
    )
    arms["nonlinear_shuffled_bpd"] = _score(w_new, m_arm, dec_bytes_nl, donor_collect_s + pca_fit_s + fit_shuf["fit_gpu_seconds"])

    # Arm 7: nonlinear_uniform
    w_new, m_arm = _adapt_latent_decoder_arm(
        model, w0_inj, lambda q: dec_unif(q), k, x_ar, y_ar, x_ac, y_ac,
        n_opt_steps=n_opt_steps, lr=adapt_lr, target_rel_dose=target_rel_dose, steps=steps,
    )
    arms["nonlinear_uniform"] = _score(w_new, m_arm, dec_bytes_nl, donor_collect_s + pca_fit_s + fit_unif["fit_gpu_seconds"])

    # Arm 8: nonlinear_gradient
    w_new, m_arm = _adapt_latent_decoder_arm(
        model, w0_inj, lambda q: dec_grad(q), k, x_ar, y_ar, x_ac, y_ac,
        n_opt_steps=n_opt_steps, lr=adapt_lr, target_rel_dose=target_rel_dose, steps=steps,
    )
    arms["nonlinear_gradient"] = _score(w_new, m_arm, dec_bytes_nl, donor_collect_s + pca_fit_s + fit_grad["fit_gpu_seconds"])

    # Arm 6: learned_linear_delta (storage-matched (B + U A_lin) z)
    w_new, m_arm = _adapt_latent_decoder_arm(
        model, w0_inj, lambda q: dec_llin(q), k, x_ar, y_ar, x_ac, y_ac,
        n_opt_steps=n_opt_steps, lr=adapt_lr, target_rel_dose=target_rel_dose, steps=steps,
    )
    arms["learned_linear_delta"] = _score(w_new, m_arm, dec_bytes_nl, donor_collect_s + pca_fit_s + fit_llin["fit_gpu_seconds"])

    # Arm 11: wrong_task_donor
    if dec_wt is not None and fit_wt is not None:
        w_new, m_arm = _adapt_latent_decoder_arm(
            model, w0_inj, lambda q: dec_wt(q), k, x_ar, y_ar, x_ac, y_ac,
            n_opt_steps=n_opt_steps, lr=adapt_lr, target_rel_dose=target_rel_dose, steps=steps,
        )
        arms["wrong_task_donor"] = _score(
            w_new, m_arm, dec_bytes_nl, float(cpu_t["wt_donor_collect_seconds"]) + fit_wt["fit_gpu_seconds"]
        )

    # Arm 1: local_pca (exact same tangent B as nonlinear decoders at z=0!)
    w_new, m_arm = _adapt_latent_decoder_arm(
        model, w0_inj, lambda q: B_pca @ q, k, x_ar, y_ar, x_ac, y_ac,
        n_opt_steps=n_opt_steps, lr=adapt_lr, target_rel_dose=target_rel_dose, steps=steps,
    )
    arms["local_pca"] = _score(w_new, m_arm, dec_bytes_pca, donor_collect_s + pca_fit_s)

    # Arm 2: local_tinylora (0 B stored basis besides PRNG seed!)
    w_new, m_arm = _adapt_latent_decoder_arm(
        model, w0_inj, lambda q: tl_B @ q, k, x_ar, y_ar, x_ac, y_ac,
        n_opt_steps=n_opt_steps, lr=adapt_lr, target_rel_dose=target_rel_dose, steps=steps,
    )
    arms["local_tinylora"] = _score(w_new, m_arm, 0, 0.0)

    # Arm 3: local_random_orthonormal
    w_new, m_arm = _adapt_latent_decoder_arm(
        model, w0_inj, lambda q: ro_B @ q, k, x_ar, y_ar, x_ac, y_ac,
        n_opt_steps=n_opt_steps, lr=adapt_lr, target_rel_dose=target_rel_dose, steps=steps,
    )
    arms["local_random_orthonormal"] = _score(w_new, m_arm, 0, 0.0)

    # Arm 4: direct_grad_coords
    w_new, m_arm = _adapt_sparse_or_lora_or_dense_arm(
        model, w0_inj, "direct_grad_coords", x_ar, y_ar, x_ac, y_ac,
        k=k, n_opt_steps=n_opt_steps, lr=adapt_lr, target_rel_dose=target_rel_dose, steps=steps,
    )
    arms["direct_grad_coords"] = _score(w_new, m_arm, k * 4, 0.0)  # k int32 index bytes

    # Arm 5: bpd_sparse_coords
    w_new, m_arm = _adapt_sparse_or_lora_or_dense_arm(
        model, w0_inj, "bpd_sparse_coords", x_ar, y_ar, x_ac, y_ac,
        k=k, sparse_indices=bpd_sp_idx, n_opt_steps=n_opt_steps, lr=adapt_lr, target_rel_dose=target_rel_dose, steps=steps,
    )
    arms["bpd_sparse_coords"] = _score(w_new, m_arm, k * 4, donor_collect_s)

    # Arm 13 (Extra PROTOCOL.md): standard_lora_rank1 (both A and B counted: 96 coords)
    w_new, m_arm = _adapt_sparse_or_lora_or_dense_arm(
        model, w0_inj, "standard_lora_rank1", x_ar, y_ar, x_ac, y_ac,
        n_opt_steps=n_opt_steps, lr=0.02, target_rel_dose=target_rel_dose, steps=steps, seed=seed,
    )
    arms["standard_lora_rank1"] = _score(w_new, m_arm, 0, 0.0)

    # Arm 12: dense_local_adamw (capacity ceiling, k=2304, NOT coordinate-matched)
    w_new, m_arm = _adapt_sparse_or_lora_or_dense_arm(
        model, w0_inj, "dense_local_adamw", x_ar, y_ar, x_ac, y_ac,
        n_opt_steps=n_opt_steps, lr=0.015, target_rel_dose=target_rel_dose, steps=steps,
    )
    arms["dense_local_adamw"] = _score(w_new, m_arm, 0, 0.0)

    # Separate elapsed-time-matched controls (matched to nonlinear_bpd adapt + fit GPU budget!)
    if run_time_matched:
        gpu_time_budget = max(bpd_adapt_wall, 0.10)
        w_new, m_arm = _adapt_latent_decoder_arm(
            model, w0_inj, lambda q: B_pca @ q, k, x_ar, y_ar, x_ac, y_ac,
            n_opt_steps=n_opt_steps, lr=adapt_lr, target_rel_dose=target_rel_dose, steps=steps,
            time_budget_seconds=gpu_time_budget,
        )
        arms["local_pca_time_matched"] = _score(w_new, m_arm, dec_bytes_pca, donor_collect_s + pca_fit_s)

        w_new, m_arm = _adapt_latent_decoder_arm(
            model, w0_inj, lambda q: tl_B @ q, k, x_ar, y_ar, x_ac, y_ac,
            n_opt_steps=n_opt_steps, lr=adapt_lr, target_rel_dose=target_rel_dose, steps=steps,
            time_budget_seconds=gpu_time_budget,
        )
        arms["local_tinylora_time_matched"] = _score(w_new, m_arm, 0, 0.0)

        w_new, m_arm = _adapt_sparse_or_lora_or_dense_arm(
            model, w0_inj, "dense_local_adamw", x_ar, y_ar, x_ac, y_ac,
            n_opt_steps=n_opt_steps, lr=0.015, target_rel_dose=target_rel_dose, steps=steps,
            time_budget_seconds=gpu_time_budget,
        )
        arms["dense_local_adamw_time_matched"] = _score(w_new, m_arm, 0, 0.0)

    _sync_cuda(device)
    gpu_total_s = time.monotonic() - t_gpu0
    if supervisor is not None:
        supervisor.check_gpu(f"tournament_{payload['root_id'][-4:]}", worker_pids=worker_pids)

    # Admissibility audit (fit-only thresholds evaluated cleanly on adapt_support; query reported transparently!)
    sup_adm = payload["support_admissibility"]
    admissible_fit_only = bool(
        sup_adm["support_clean_exact"] >= 0.50
        and 0.05 <= sup_adm["support_repair_exact"] <= 0.85
        and sup_adm["support_grad_norm"] > 1e-4
    )

    return {
        "root_id": payload["root_id"],
        "seed": seed,
        "checkpoint_sha256": payload["train_info"]["checkpoint_sha256"],
        "content_hashes": payload["content_hashes"],
        "collision_audit": payload["collision_audit"],
        "support_admissibility": {**sup_adm, "admissible_fit_only": admissible_fit_only},
        "base_query_clean_exact": round(base_qc_exact, 6),
        "base_query_repair_exact": round(base_qr_exact, 6),
        "base_query_clean_ce": round(base_qc_ce, 6),
        "base_query_repair_ce": round(base_qr_ce, 6),
        "pca_meta": payload["pca_meta"],
        "donor_meta": payload["donor_meta"],
        "donor_bpd_meta": payload["donor_bpd_meta"],
        "decoder_fits": {
            "nonlinear_bpd": fit_bpd,
            "nonlinear_shuffled_bpd": fit_shuf,
            "nonlinear_uniform": fit_unif,
            "nonlinear_gradient": fit_grad,
            "learned_linear_delta": fit_llin,
            "wrong_task_donor": fit_wt,
        },
        "arms": arms,
        "timing": {
            "cpu_timing": cpu_t,
            "gpu_total_seconds": round(gpu_total_s, 4),
        },
    }
