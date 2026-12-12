"""DQC-LOOP-01 Sections 5 & 6: Weight-to-Trajectory Functional Geometry & Fidelity Recursive Complexity.

Section 5 (`delta y_T = K_T J_D delta z`):
  - Loads saved converged independent DEV root checkpoints (Prelude & Coda STRICTLY frozen, 0.0 bit-diff verified).
  - Compares layer-localized PCA, TinyLoRA, random orthonormal directions, and conditional native Anchored Theta-200M
    on `core.inj_proj.weight` (plus full-core diagnostic) at exact matched realized relative Frobenius dose (`0.01`).
  - Audits composed weight-to-trajectory JVP `delta y_T = K_T J_D delta z` against multi-eps central FD.
  - Tests whether individual weight directions preserve or destroy the sufficiency (`eps_hat`), closure (`eta_hat`),
    and closed-loop causal validity of previously fitted (`k=0`) `bpd_observer`, `coda_readout`, `coda_history`, `pca_observer`.

Section 6 (Fidelity Recursive Complexity & Empirical Confinement Frontier `W_V(d, T, k)`):
  - Applies `k = 1, 2, 3, 4` bounded ordinary supervised model updates on disjoint `frc_batches`.
  - Measures zero-refit decay of original `k=0` observers and causal controllers on fresh query puzzles.
  - Measures restoration cost `(n_refit, d, wall_clock_ms)` to recover target fidelity.
  - Maps the empirical confinement frontier `W_V(d, T, k)` across `d in {2, 8, 32}`, `T in {2, 4, 8, 16}`, `k in {0..4}`.
  - Explicitly distinguishes empirical maintenance costs from formal confinement-width guarantees.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from research.bpd_foundations.theta02_functional.gyms import exact_verifier, paired_recovery_corruption
from research.bpd_foundations.theta02_functional.lape_provider import OfflineLAPEProvider
from research.bpd_foundations.theta02_functional.models import RecurrentCircuitNet
from research.bpd_foundations.theta02_functional.theta_adapter import DifferentiableThetaAdapter
from .dqc_atlas_and_confinement import (
    apply_matched_state_actuation,
    fit_observation_interfaces,
    generate_benign_disturbance,
    project_observation,
)
from .gym import closure_errors, fit_closure
from .native_adapters import (
    DQCResourceGuard,
    RecurrentCircuitNetAdapter,
    configure_cpu_first_determinism,
)

FRC_D_GRID = (2, 8, 32)
FRC_T_GRID = (2, 4, 8, 16)
FRC_REFIT_SIZES = (16, 32, 64, 128)


def _load_model_from_sd(sd: dict[str, torch.Tensor], device: torch.device) -> RecurrentCircuitNet:
    m = RecurrentCircuitNet(
        vocab_size=5, seq_len=16, out_classes=4, d_model=48, n_heads=4, mlp_mult=2, readout_mode="all_cells"
    ).to(device)
    m.load_state_dict({k: v.to(device) for k, v in sd.items()})
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def _verify_frozen_prelude_coda(m_base: RecurrentCircuitNet, m_edit: RecurrentCircuitNet) -> dict[str, Any]:
    """Verify bit-identical Prelude and Coda weights before/after core-weight edits."""
    sd0 = m_base.state_dict()
    sd1 = m_edit.state_dict()
    max_pc = 0.0
    checked = 0
    for k in sd0:
        if k.startswith("prelude") or k.startswith("coda"):
            diff = float((sd0[k].float() - sd1[k].float()).abs().max().item())
            max_pc = max(max_pc, diff)
            checked += 1
    if max_pc != 0.0:
        raise RuntimeError(f"FROZEN_PRELUDE_CODA_VIOLATION: max_abs_diff={max_pc}")
    return {"prelude_coda_tensors_checked": checked, "prelude_coda_max_abs_diff": max_pc}


def _apply_exact_frob_weight_edit(
    model_base: RecurrentCircuitNet,
    param_deltas: dict[str, torch.Tensor],
    target_rel_frob: float = 0.01,
    rel_tol: float = 1e-4,
) -> tuple[RecurrentCircuitNet, dict[str, Any]]:
    """Return a cloned model with exact realized relative Frobenius displacement on `param_deltas`; fail closed."""
    m_new = copy.deepcopy(model_base)
    sd0 = model_base.state_dict()
    sd_new = m_new.state_dict()
    keys = sorted(param_deltas.keys())
    for k in keys:
        if k.startswith("prelude") or k.startswith("coda"):
            raise ValueError(f"Refusing to edit frozen Prelude/Coda parameter: {k}")

    w0_flat = torch.cat([sd0[k].detach().float().reshape(-1) for k in keys])
    d_flat = torch.cat([param_deltas[k].detach().float().reshape(-1) for k in keys])
    if not torch.isfinite(d_flat).all():
        raise ValueError("FAILED_WEIGHT_DOSE_CLOSED: nonfinite weight delta")
    w0_norm = float(w0_flat.norm().item())
    d_norm = float(d_flat.norm().item())
    if d_norm <= 1e-12 or w0_norm <= 1e-12:
        raise ValueError("FAILED_WEIGHT_DOSE_CLOSED: zero weight delta or base norm")

    scale = (target_rel_frob * w0_norm) / d_norm
    for k in keys:
        sd_new[k] = (sd0[k].float() + scale * param_deltas[k].to(sd0[k].device).float()).to(sd0[k].dtype)
    m_new.load_state_dict(sd_new)
    m_new.eval()
    for p in m_new.parameters():
        p.requires_grad_(False)

    actual_diff = torch.cat([(m_new.state_dict()[k].float() - sd0[k].float()).reshape(-1) for k in keys])
    realized_rel = float(actual_diff.norm().item()) / w0_norm
    rel_err = abs(realized_rel - target_rel_frob) / target_rel_frob
    if not math.isfinite(rel_err) or rel_err > rel_tol:
        raise ValueError(f"FAILED_WEIGHT_DOSE_CLOSED: realized={realized_rel:.6f}, target={target_rel_frob:.6f}")
    pc_audit = _verify_frozen_prelude_coda(model_base, m_new)
    return m_new, {
        "edited_keys": keys,
        "base_frob_norm": round(w0_norm, 6),
        "realized_rel_frob": round(realized_rel, 8),
        "dose_rel_error": rel_err,
        **pc_audit,
    }


def _fit_k0_observers_and_controllers(
    ad: RecurrentCircuitNetAdapter,
    bases: dict[str, Any],
    x_if: torch.Tensor,
    y_if: torch.Tensor,
    h2_if_d: torch.Tensor,
    d_obs: int = 8,
    actuation_rel_dose: float = 0.01,
) -> dict[str, Any]:
    """Fit frozen k=0 closure maps, sufficiency predictors, and causal controllers strictly on FIT."""
    N_if = x_if.shape[0]
    A_lib = bases["action_library"]
    n_act = int(A_lib.shape[0])
    with torch.no_grad():
        h0_if, xe_if = ad.prelude(x_if)
        st_if_cln, lg_if_cln = ad.rollout_from(h0_if, xe_if, 8)
        st_if_d, lg_if_d = ad.rollout_from(h2_if_d, xe_if, 6)
        ce_if_d = F.cross_entropy(lg_if_d[-1].reshape(-1, 4), y_if.reshape(-1), reduction="none").reshape(N_if, 16).mean(-1, keepdim=True).double()
        ok_if_d = exact_verifier(lg_if_d[-1], y_if, "all_cells").float()
        fail_if_d = (1.0 - ok_if_d).unsqueeze(-1).double()

        U_fit = torch.zeros(N_if, n_act, dtype=torch.float64, device=x_if.device)
        for a_i in range(n_act):
            dir_a = A_lib[a_i].unsqueeze(0).expand(N_if, -1).reshape_as(h2_if_d)
            h_act, _ = apply_matched_state_actuation(h2_if_d, dir_a, rel_dose=actuation_rel_dose)
            _, lg_a = ad.rollout_from(h_act, xe_if, 6)
            ok_a = exact_verifier(lg_a[-1], y_if, "all_cells").float()
            ce_a = F.cross_entropy(lg_a[-1].reshape(-1, 4), y_if.reshape(-1), reduction="none").reshape(N_if, 16).mean(-1)
            U_fit[:, a_i] = ((ok_a - ok_if_d) + 0.35 * (ce_if_d.squeeze(-1).float() - ce_a)).double()

        fitted: dict[str, Any] = {}
        for iface in ("bpd_carry", "coda_readout", "coda_history", "pca_carry"):
            z2 = project_observation(iface, d_obs, st_if_d[0], lg_if_d[0], lg_if_cln[1], bases).double()
            z3 = project_observation(iface, d_obs, st_if_d[1], lg_if_d[1], lg_if_d[0], bases).double()
            fitted[iface] = {
                "W_closure": fit_closure(z2, z3, ridge=1e-4),
                "W_suff_ce": fit_closure(z2, ce_if_d, ridge=1e-1),
                "W_suff_fail": fit_closure(z2, fail_if_d, ridge=1e-1),
                "W_ctrl": fit_closure(z2, U_fit, ridge=1.0),
            }
    return fitted


def _eval_observers_and_controllers(
    ad: RecurrentCircuitNetAdapter,
    bases: dict[str, Any],
    fitted: dict[str, Any],
    x_qu: torch.Tensor,
    y_qu: torch.Tensor,
    dist_basis: torch.Tensor,
    sample_seed: int,
    disturbance_rel_norm: float,
    x_qu5: torch.Tensor | None = None,
    y_qu5: torch.Tensor | None = None,
    d_obs: int = 8,
    actuation_rel_dose: float = 0.01,
) -> dict[str, Any]:
    """Evaluate given (possibly stale k=0!) observers & controllers on model `ad` fresh query puzzles."""
    A_lib = bases["action_library"]
    xc_in = x_qu5 if x_qu5 is not None else x_qu
    yc_in = y_qu5 if y_qu5 is not None else y_qu
    with torch.no_grad():
        h0_qu, xe_qu = ad.prelude(x_qu)
        st_qu_sh, lg_qu_sh = ad.rollout_from(h0_qu, xe_qu, 8)
        h0_c5, xe_c5 = ad.prelude(xc_in)
        st_qu_cln, lg_qu_cln = ad.rollout_from(h0_c5, xe_c5, 8)
        h2_qu_d, _, _ = generate_benign_disturbance(
            st_qu_sh[2], ad, xe_qu, y_qu, subspace_seed=sample_seed, sample_seed=sample_seed,
            disturbance_rel_norm=disturbance_rel_norm, basis_override=dist_basis,
        )
        st_qu_d, lg_qu_d = ad.rollout_from(h2_qu_d, xe_qu, 6)

        ok_cln = exact_verifier(lg_qu_cln[-1], yc_in, "all_cells")
        ok_dist = exact_verifier(lg_qu_d[-1], y_qu, "all_cells")
        ce_dist = F.cross_entropy(lg_qu_d[-1].reshape(-1, 4), y_qu.reshape(-1), reduction="none").reshape(-1, 16).mean(-1, keepdim=True).double()
        fail_dist = (~ok_dist).float().unsqueeze(-1).double()

        per_iface: dict[str, Any] = {}
        for iface, coefs in fitted.items():
            z2 = project_observation(iface, d_obs, st_qu_d[0], lg_qu_d[0], lg_qu_sh[1], bases).double()
            z3 = project_observation(iface, d_obs, st_qu_d[1], lg_qu_d[1], lg_qu_d[0], bases).double()
            z2_c = project_observation(iface, d_obs, st_qu_cln[2], lg_qu_cln[2], lg_qu_cln[1], bases).double()

            errs = closure_errors(z2, z3, coefs["W_closure"])
            eta_rel = float(errs.mean().item()) / float(z3.norm(dim=-1).mean().clamp_min(1e-8).item())

            z2_aug = torch.cat([z2, torch.ones_like(z2[:, :1])], dim=1)
            z2c_aug = torch.cat([z2_c, torch.ones_like(z2_c[:, :1])], dim=1)
            eps_ce = float((z2_aug @ coefs["W_suff_ce"] - ce_dist).abs().mean().item())
            fl_pred = (z2_aug @ coefs["W_suff_fail"]).clamp(0.0, 1.0)
            eps_fail = float(((fl_pred >= 0.5).double() != fail_dist).float().mean().item())

            # Closed-loop causal controller evaluation
            act_d = (z2_aug @ coefs["W_ctrl"]).argmax(dim=-1)
            act_c = (z2c_aug @ coefs["W_ctrl"]).argmax(dim=-1)
            h_d_act, _ = apply_matched_state_actuation(h2_qu_d, A_lib[act_d].reshape_as(h2_qu_d), rel_dose=actuation_rel_dose)
            _, lg_d_act = ad.rollout_from(h_d_act, xe_qu, 6)
            ok_d_act = exact_verifier(lg_d_act[-1], y_qu, "all_cells")

            h_c_act, _ = apply_matched_state_actuation(st_qu_cln[2], A_lib[act_c].reshape_as(st_qu_cln[2]), rel_dose=actuation_rel_dose)
            _, lg_c_act = ad.rollout_from(h_c_act, xe_c5, 6)
            ok_c_act = exact_verifier(lg_c_act[-1], yc_in, "all_cells")
            p_c = paired_recovery_corruption(ok_cln, ok_c_act)

            per_iface[iface] = {
                "closure_eta_rel_mean": round(eta_rel, 6),
                "sufficiency_ce_mae": round(eps_ce, 6),
                "sufficiency_fail_err": round(eps_fail, 6),
                "controller_disturbed_exact_acc": round(float(ok_d_act.float().mean().item()), 6),
                "controller_gain_vs_dist_pp": round(100.0 * float((ok_d_act.float().mean() - ok_dist.float().mean()).item()), 4),
                "controller_clean_gross_corr_pp": round(100.0 * p_c["corrupted_count"] / int(ok_cln.numel()), 4),
            }

    return {
        "clean_exact_acc": round(float(ok_cln.float().mean().item()), 6),
        "disturbed_exact_acc": round(float(ok_dist.float().mean().item()), 6),
        "final_logits_clean_flat": lg_qu_cln[-1].detach().reshape(-1),
        "per_interface": per_iface,
    }


# ---------------------------------------------------------------------------
# Section 5: Weight-to-Trajectory Geometry (delta y_T = K_T J_D delta z)
# ---------------------------------------------------------------------------

def _functional_rollout_winj(
    model_base: RecurrentCircuitNet,
    h_start: torch.Tensor,
    x_ctx: torch.Tensor,
    w_inj: torch.Tensor,
    n_steps: int,
) -> torch.Tensor:
    """Bit-exact functional rollout overriding ONLY `core.inj_proj.weight` (Prelude & Coda strictly frozen!)."""
    h = h_start
    core_params = {k: v for k, v in model_base.core.named_parameters()}
    core_params["inj_proj.weight"] = w_inj
    for _ in range(n_steps):
        h = torch.func.functional_call(model_base.core, core_params, (h, x_ctx))
    return model_base._readout(h)


def _weight_jvp_and_fd_audit(
    model_base: RecurrentCircuitNet,
    x_probe: torch.Tensor,
    delta_w_inj: torch.Tensor,
    steps: int = 8,
) -> dict[str, Any]:
    """Verify exact composed map `delta y_T = K_T J_D delta z` via torch.func.jvp vs multi-eps central FD."""
    w0 = model_base.core.inj_proj.weight.detach().clone()
    d_unit = delta_w_inj.detach().clone()
    d_unit = d_unit * (0.01 * float(w0.norm().item()) / float(d_unit.norm().clamp_min(1e-12).item()))

    with torch.no_grad():
        h0 = model_base.prelude_norm(model_base.prelude_embed(x_probe) + model_base.prelude_pos[:, : x_probe.shape[1], :])

    def fn_w(w_inj: torch.Tensor) -> torch.Tensor:
        return _functional_rollout_winj(model_base, h0, h0, w_inj, steps)

    with torch.no_grad():
        y0, dy_jvp = torch.func.jvp(fn_w, (w0,), (d_unit,))
        y_act = fn_w(w0 + d_unit)
        dy_nl = y_act - y0
        cos_nl = float(F.cosine_similarity(dy_jvp.reshape(1, -1), dy_nl.reshape(1, -1)).item())
        rel_nl_err = float((dy_nl - dy_jvp).norm().item() / max(float(dy_nl.norm().item()), 1e-12))

        fd_errs = {}
        for eps in (0.1, 0.05, 0.02):
            yp = fn_w(w0 + eps * d_unit)
            ym = fn_w(w0 - eps * d_unit)
            fd = (yp - ym) / (2.0 * eps)
            fd_errs[f"eps_{eps}"] = round(float((fd - dy_jvp).norm().item() / max(float(fd.norm().item()), 1e-12)), 6)

    return {
        "jvp_norm": round(float(dy_jvp.norm().item()), 6),
        "actual_nonlinear_dy_norm": round(float(dy_nl.norm().item()), 6),
        "linear_vs_nonlinear_cosine": round(cos_nl, 6),
        "linear_vs_nonlinear_rel_err": round(rel_nl_err, 6),
        "jvp_vs_central_fd_rel_err": fd_errs,
    }


def run_section5_single_root(
    ckpt_data: dict[str, Any],
    disturbance_rel_norm: float,
    actuation_rel_dose: float,
    theta_adapter: DifferentiableThetaAdapter | None,
    lape_provider: OfflineLAPEProvider | None,
    run_theta_on_this_root: bool,
    guard: DQCResourceGuard,
) -> dict[str, Any]:
    dev = torch.device("cpu")
    seed = int(ckpt_data["seed"])
    rid = str(ckpt_data["root_id"])
    splits = ckpt_data["splits"]
    bases = {k: v.to(dev) for k, v in ckpt_data["bases"].items()}

    model_base = _load_model_from_sd(ckpt_data["state_dict"], dev)
    ad_base = RecurrentCircuitNetAdapter(model_base)
    x_if, y_if = splits["x_ifit"].to(dev), splits["y_ifit"].to(dev)
    x_qu, y_qu = splits["x_query"].to(dev), splits["y_query"].to(dev)
    x_qu5, y_qu5 = splits["x_query_clean5"].to(dev), splits["y_query_clean5"].to(dev)
    dist_basis = ckpt_data["dist_basis"].to(dev)

    with torch.no_grad():
        h0_if, xe_if = ad_base.prelude(x_if)
        st_if, _ = ad_base.rollout_from(h0_if, xe_if, 2)
        h2_if_d, _, _ = generate_benign_disturbance(
            st_if[2], ad_base, xe_if, y_if, subspace_seed=seed, sample_seed=seed + 1001,
            disturbance_rel_norm=disturbance_rel_norm, basis_override=dist_basis,
        )

    fitted_k0 = _fit_k0_observers_and_controllers(ad_base, bases, x_if, y_if, h2_if_d, d_obs=8, actuation_rel_dose=actuation_rel_dose)
    base_eval = _eval_observers_and_controllers(
        ad_base, bases, fitted_k0, x_qu, y_qu, dist_basis, seed + 2002, disturbance_rel_norm,
        x_qu5=x_qu5, y_qu5=y_qu5, d_obs=8, actuation_rel_dose=actuation_rel_dose,
    )
    y_base_flat = base_eval.pop("final_logits_clean_flat")

    # Compute FIT-only per-sample gradients wrt core.inj_proj.weight (for layer-local PCA & functional directions!)
    m_grad = copy.deepcopy(model_base)
    for p in m_grad.parameters():
        p.requires_grad_(False)
    m_grad.core.inj_proj.weight.requires_grad_(True)
    # Run from disturbed pass-2 carry through pass 8 on FIT puzzles (functional repair gradient!)
    lg_if_d_all = []
    ad_g = RecurrentCircuitNetAdapter(m_grad)
    _, lseq_g = ad_g.rollout_from(h2_if_d, xe_if, 6)
    loss_vec = F.cross_entropy(lseq_g[-1].reshape(-1, 4), y_if.reshape(-1), reduction="none").reshape(-1, 16).mean(-1)
    # Collect chunked per-puzzle gradients (32 groups of 4 puzzles -> rich rank-32 FIT gradient bank!)
    grad_bank = []
    for g_i in range(0, len(loss_vec), 4):
        m_grad.core.inj_proj.weight.grad = None
        loss_vec[g_i : g_i + 4].mean().backward(retain_graph=(g_i + 4 < len(loss_vec)))
        grad_bank.append(m_grad.core.inj_proj.weight.grad.detach().clone().reshape(-1))
    G_w = torch.stack(grad_bank, dim=0)  # (32, 2304)
    g_mean = G_w.mean(dim=0)  # mean FIT gradient
    _, _, vh_w = torch.linalg.svd(G_w, full_matrices=False)  # (32, 2304)
    B_pca8 = vh_w[:8]  # (8, 2304)

    # 1. Layer-local PCA functional direction (negative FIT gradient projected onto top-8 PCA!)
    d_pca_func = (-g_mean @ B_pca8.T @ B_pca8).reshape_as(model_base.core.inj_proj.weight)
    # Individual principal directions pc1, pc2, pc4 (to test preservation vs destruction!)
    d_pc1 = (-vh_w[0] if float(torch.dot(vh_w[0], g_mean)) > 0 else vh_w[0]).reshape_as(model_base.core.inj_proj.weight)
    d_pc2 = vh_w[1].reshape_as(model_base.core.inj_proj.weight)
    d_pc4 = vh_w[3].reshape_as(model_base.core.inj_proj.weight)

    # 2. Layer-local TinyLoRA (rank-2 B@A trained 12 steps on FIT disturbed loss, Prelude & Coda frozen!)
    w0_inj = model_base.core.inj_proj.weight.detach().clone()
    gen_l = torch.Generator().manual_seed(seed + 3131)
    A_lora = (torch.randn(2, 48, generator=gen_l) * 0.02).requires_grad_(True)
    B_lora = torch.zeros(48, 2, requires_grad=True)
    opt_l = torch.optim.AdamW([A_lora, B_lora], lr=2e-2)
    for _ in range(12):
        opt_l.zero_grad()
        w_cur = w0_inj + B_lora @ A_lora
        lg_l = _functional_rollout_winj(model_base, h2_if_d, xe_if, w_cur, 6)
        loss_l = F.cross_entropy(lg_l.reshape(-1, 4), y_if.reshape(-1))
        loss_l.backward()
        opt_l.step()
    d_tinylora = (B_lora @ A_lora).detach()

    # 3. Random orthonormal weight direction in core.inj_proj.weight
    gen_r = torch.Generator().manual_seed(seed + 4141)
    d_rand_inj = torch.randn(w0_inj.shape, generator=gen_r, dtype=torch.float32)

    # 4. Full recurrent core diagnostic (random direction across ALL core.* weights, Prelude & Coda still frozen!)
    core_keys = [k for k in model_base.state_dict() if k.startswith("core.")]
    d_rand_core = {k: torch.randn(model_base.state_dict()[k].shape, generator=gen_r, dtype=torch.float32) for k in core_keys}

    # Audit JVP vs FD on layer-local PCA functional direction!
    jvp_fd_pca = _weight_jvp_and_fd_audit(model_base, x_qu[:4], d_pca_func, steps=8)

    candidates: list[tuple[str, dict[str, torch.Tensor], dict[str, Any]]] = [
        ("layer_local_pca_func", {"core.inj_proj.weight": d_pca_func}, {"scope": "core.inj_proj.weight", "trainable_coords": 8}),
        ("layer_local_pc1", {"core.inj_proj.weight": d_pc1}, {"scope": "core.inj_proj.weight", "trainable_coords": 1}),
        ("layer_local_pc2", {"core.inj_proj.weight": d_pc2}, {"scope": "core.inj_proj.weight", "trainable_coords": 1}),
        ("layer_local_pc4", {"core.inj_proj.weight": d_pc4}, {"scope": "core.inj_proj.weight", "trainable_coords": 1}),
        ("tinylora_rank2", {"core.inj_proj.weight": d_tinylora}, {"scope": "core.inj_proj.weight", "trainable_coords": 192}),
        ("random_inj_dir", {"core.inj_proj.weight": d_rand_inj}, {"scope": "core.inj_proj.weight", "trainable_coords": 1}),
        ("random_full_core", d_rand_core, {"scope": "core.*", "trainable_coords": 1}),
    ]

    # 5. Conditional Native Anchored Theta-200M (on core.inj_proj.weight, CPU FP32 zero-VRAM/zero-heat!)
    theta_audit: dict[str, Any] = {"executed": False}
    if run_theta_on_this_root and theta_adapter is not None and lape_provider is not None:
        t_th0 = time.monotonic()
        sub_sd = {"core.inj_proj.weight": w0_inj.detach().cpu()}
        lape, lape_info = lape_provider.resolve_state_dict(sub_sd, mode="auto", seed=seed)
        if getattr(lape_provider, "_qwen_model", None) is not None:
            lape_provider._qwen_model = None
            lape_provider._qwen_tokenizer = None
            gc.collect()
        bundle = theta_adapter.encode_state_dict(sub_sd, lape, lape_audit=lape_info, pad_windows=False, encode_on_gpu=False)
        # Verify exact z==z0 zero-anchoring!
        with torch.no_grad():
            sd_z0 = theta_adapter.decode_to_state_dict(bundle, bundle.z0_windows, anchored=True)
            anchor_err = float((sd_z0["core.inj_proj.weight"] - w0_inj.cpu()).abs().max().item())

        # Compute exact latent gradient dL_fit / dz through frozen Theta decoder!
        z_var = bundle.z0_flat().detach().clone().requires_grad_(True)
        sd_dec = theta_adapter.decode_to_state_dict(bundle, bundle.unflatten_z(z_var), anchored=True)
        w_dec = sd_dec["core.inj_proj.weight"]
        lg_th = _functional_rollout_winj(model_base, h2_if_d[:32], xe_if[:32], w_dec, 6)
        loss_th = F.cross_entropy(lg_th.reshape(-1, 4), y_if[:32].reshape(-1))
        (g_z,) = torch.autograd.grad(loss_th, z_var)
        g_z = g_z.detach()
        dz_bpd = -g_z / g_z.norm().clamp_min(1e-12)
        gen_th = torch.Generator().manual_seed(seed + 5151)
        dz_rnd = torch.randn(z_var.shape, generator=gen_th, dtype=torch.float32)
        dz_rnd = dz_rnd / dz_rnd.norm().clamp_min(1e-12)

        # Matched nonlinear latent dose (`0.01` realized relative Frobenius displacement on the Theta manifold!)
        z_bpd_dosed, dose_th_bpd = theta_adapter.matched_latent_dose(bundle, dz_bpd, target_rel_frob=0.01, tol=5e-4)
        z_rnd_dosed, dose_th_rnd = theta_adapter.matched_latent_dose(bundle, dz_rnd, target_rel_frob=0.01, tol=5e-4)
        with torch.no_grad():
            dw_th_bpd = theta_adapter.decode_to_state_dict(bundle, bundle.unflatten_z(z_bpd_dosed), anchored=True)["core.inj_proj.weight"] - w0_inj.cpu()
            dw_th_rnd = theta_adapter.decode_to_state_dict(bundle, bundle.unflatten_z(z_rnd_dosed), anchored=True)["core.inj_proj.weight"] - w0_inj.cpu()

        # Composed JVP-vs-FD check through Theta decoder + 8-pass recurrence: delta y_T = K_T J_D delta z!
        dz_step = z_bpd_dosed - bundle.z0_flat()
        z0_f = bundle.z0_flat()
        with torch.no_grad():
            h0_4 = model_base.prelude_norm(model_base.prelude_embed(x_qu[:4]) + model_base.prelude_pos[:, :16, :])

            def _e2e_y(zf: torch.Tensor) -> torch.Tensor:
                w_z = theta_adapter.decode_to_state_dict(bundle, bundle.unflatten_z(zf), anchored=True)["core.inj_proj.weight"]
                return _functional_rollout_winj(model_base, h0_4, h0_4, w_z, 8)

            y_zp = _e2e_y(z0_f + 0.05 * dz_step)
            y_zm = _e2e_y(z0_f - 0.05 * dz_step)
            fd_e2e = (y_zp - y_zm) / (2.0 * 0.05)
            dw_tan = (
                theta_adapter.decode_to_state_dict(bundle, bundle.unflatten_z(z0_f + 0.05 * dz_step), anchored=True)["core.inj_proj.weight"]
                - theta_adapter.decode_to_state_dict(bundle, bundle.unflatten_z(z0_f - 0.05 * dz_step), anchored=True)["core.inj_proj.weight"]
            ) / (2.0 * 0.05)

            def _fn_w4(w_i: torch.Tensor) -> torch.Tensor:
                return _functional_rollout_winj(model_base, h0_4, h0_4, w_i, 8)

            _, kt_jd_dz = torch.func.jvp(_fn_w4, (w0_inj,), (dw_tan,))
        composed_rel_err = float((fd_e2e - kt_jd_dz).norm().item() / max(float(fd_e2e.norm().item()), 1e-12))

        # Check gradient capture of Theta decoded direction vs true weight gradient g_mean!
        cos_grad_capture = float(F.cosine_similarity(dw_th_bpd.reshape(1, -1), (-g_mean).reshape(1, -1)).item())

        theta_audit = {
            "executed": True,
            "latent_dim": bundle.latent_numel,
            "anchor_z0_max_abs_err": anchor_err,
            "grad_norm_z": round(float(g_z.norm().item()), 6),
            "decoded_vs_neg_weight_grad_cosine": round(cos_grad_capture, 6),
            "composed_KT_JD_dz_vs_e2e_fd_rel_err": round(composed_rel_err, 6),
            "dose_bpd": dose_th_bpd,
            "dose_rand": dose_th_rnd,
            "elapsed_seconds": round(time.monotonic() - t_th0, 2),
        }
        candidates.append(("anchored_theta_bpd", {"core.inj_proj.weight": dw_th_bpd}, {"scope": "core.inj_proj.weight", "trainable_coords": bundle.latent_numel}))
        candidates.append(("anchored_theta_random", {"core.inj_proj.weight": dw_th_rnd}, {"scope": "core.inj_proj.weight", "trainable_coords": bundle.latent_numel}))
        guard.check(f"sec5_theta_{rid[:8]}", check_gpu=False)

    # Evaluate every weight edit on task accuracy, trajectory shift, AND observer preservation!
    methods_res: dict[str, Any] = {}
    for mname, p_deltas, meta in candidates:
        m_ed, dose_audit = _apply_exact_frob_weight_edit(model_base, p_deltas, target_rel_frob=0.01)
        ad_ed = RecurrentCircuitNetAdapter(m_ed)
        ev = _eval_observers_and_controllers(
            ad_ed, bases, fitted_k0, x_qu, y_qu, dist_basis, seed + 2002, disturbance_rel_norm,
            x_qu5=x_qu5, y_qu5=y_qu5, d_obs=8, actuation_rel_dose=actuation_rel_dose,
        )
        y_ed_flat = ev.pop("final_logits_clean_flat")
        dy_rel = float((y_ed_flat - y_base_flat).norm().item() / y_base_flat.norm().clamp_min(1e-12).item())

        # Compute delta sufficiency, delta closure, and delta controller accuracy relative to base_eval!
        obs_delta = {}
        for iface in ("bpd_carry", "coda_readout", "coda_history", "pca_carry"):
            b0 = base_eval["per_interface"][iface]
            b1 = ev["per_interface"][iface]
            obs_delta[iface] = {
                "eta_after": b1["closure_eta_rel_mean"],
                "delta_eta": round(b1["closure_eta_rel_mean"] - b0["closure_eta_rel_mean"], 6),
                "eps_ce_after": b1["sufficiency_ce_mae"],
                "delta_eps_ce": round(b1["sufficiency_ce_mae"] - b0["sufficiency_ce_mae"], 6),
                "ctrl_acc_after": b1["controller_disturbed_exact_acc"],
                "delta_ctrl_acc_pp": round(100.0 * (b1["controller_disturbed_exact_acc"] - b0["controller_disturbed_exact_acc"]), 4),
            }
        methods_res[mname] = {
            **meta,
            "dose_audit": dose_audit,
            "trajectory_rel_shift_dyT": round(dy_rel, 6),
            "clean_exact_acc": ev["clean_exact_acc"],
            "disturbed_exact_acc": ev["disturbed_exact_acc"],
            "delta_clean_pp": round(100.0 * (ev["clean_exact_acc"] - base_eval["clean_exact_acc"]), 4),
            "delta_disturbed_pp": round(100.0 * (ev["disturbed_exact_acc"] - base_eval["disturbed_exact_acc"]), 4),
            "observer_preservation_vs_k0": obs_delta,
        }

    return {
        "root_id": rid,
        "seed": seed,
        "base_eval": base_eval,
        "jvp_vs_fd_layer_local_pca": jvp_fd_pca,
        "theta_200m_audit": theta_audit,
        "methods": methods_res,
    }


# ---------------------------------------------------------------------------
# Section 6: Fidelity Recursive Complexity & Empirical Frontier W_V(d, T, k)
# ---------------------------------------------------------------------------

def _measure_frontier_grid(
    ad: RecurrentCircuitNetAdapter,
    bases_obs: dict[str, Any],
    fitted_grid: dict[tuple[str, int, int], dict[str, torch.Tensor]],
    x_qu: torch.Tensor,
    y_qu: torch.Tensor,
    dist_basis: torch.Tensor,
    sample_seed: int,
    disturbance_rel_norm: float,
) -> list[dict[str, Any]]:
    """Evaluate W_V(d, T, k) across d in {2, 8, 32} and T in {2, 4, 8, 16} using supplied fitted probes."""
    rows = []
    with torch.no_grad():
        h0_qu, xe_qu = ad.prelude(x_qu)
        st_qu_cln, lg_qu_cln = ad.rollout_from(h0_qu, xe_qu, max(FRC_T_GRID))
        h2_qu_d, _, _ = generate_benign_disturbance(
            st_qu_cln[2], ad, xe_qu, y_qu, subspace_seed=sample_seed, sample_seed=sample_seed,
            disturbance_rel_norm=disturbance_rel_norm, basis_override=dist_basis,
        )
        st_qu_d, lg_qu_d = ad.rollout_from(h2_qu_d, xe_qu, max(FRC_T_GRID) - 2)

        for T in FRC_T_GRID:
            idx_d = T - 2
            lg_T = lg_qu_d[idx_d]
            ce_T = F.cross_entropy(lg_T.reshape(-1, 4), y_qu.reshape(-1), reduction="none").reshape(-1, 16).mean(-1, keepdim=True).double()
            fail_T = (~exact_verifier(lg_T, y_qu, "all_cells")).double().unsqueeze(-1)
            for iface in ("bpd_carry", "coda_readout", "coda_history", "pca_carry"):
                for d in FRC_D_GRID:
                    coefs = fitted_grid[(iface, d, T)]
                    z2 = project_observation(iface, d, st_qu_d[0], lg_qu_d[0], lg_qu_cln[1], bases_obs).double()
                    z3 = project_observation(iface, d, st_qu_d[1], lg_qu_d[1], lg_qu_d[0], bases_obs).double()
                    errs = closure_errors(z2, z3, coefs["W_cl"])
                    eta = float(errs.mean().item()) / float(z3.norm(dim=-1).mean().clamp_min(1e-8).item())
                    z2a = torch.cat([z2, torch.ones_like(z2[:, :1])], dim=1)
                    eps_ce = float((z2a @ coefs["W_ce"] - ce_T).abs().mean().item())
                    fl_p = (z2a @ coefs["W_fl"]).clamp(0.0, 1.0)
                    eps_fl = float(((fl_p >= 0.5).double() != fail_T).float().mean().item())
                    rows.append({
                        "interface": iface, "d": d, "T": T,
                        "closure_eta_rel_mean": round(eta, 6),
                        "sufficiency_ce_mae": round(eps_ce, 6),
                        "verifier_fidelity_1_minus_fail_err": round(1.0 - eps_fl, 6),
                        "empirical_margin_proxy": round(0.50 - eps_fl - eta, 6),
                    })
    return rows


def _fit_frontier_grid(
    ad: RecurrentCircuitNetAdapter,
    bases_obs: dict[str, Any],
    x_if: torch.Tensor,
    y_if: torch.Tensor,
    dist_basis: torch.Tensor,
    sample_seed: int,
    disturbance_rel_norm: float,
) -> dict[tuple[str, int, int], dict[str, torch.Tensor]]:
    out: dict[tuple[str, int, int], dict[str, torch.Tensor]] = {}
    with torch.no_grad():
        h0_if, xe_if = ad.prelude(x_if)
        st_if_cln, lg_if_cln = ad.rollout_from(h0_if, xe_if, max(FRC_T_GRID))
        h2_if_d, _, _ = generate_benign_disturbance(
            st_if_cln[2], ad, xe_if, y_if, subspace_seed=sample_seed, sample_seed=sample_seed,
            disturbance_rel_norm=disturbance_rel_norm, basis_override=dist_basis,
        )
        st_if_d, lg_if_d = ad.rollout_from(h2_if_d, xe_if, max(FRC_T_GRID) - 2)
        for T in FRC_T_GRID:
            lg_T = lg_if_d[T - 2]
            ce_T = F.cross_entropy(lg_T.reshape(-1, 4), y_if.reshape(-1), reduction="none").reshape(-1, 16).mean(-1, keepdim=True).double()
            fail_T = (~exact_verifier(lg_T, y_if, "all_cells")).double().unsqueeze(-1)
            for iface in ("bpd_carry", "coda_readout", "coda_history", "pca_carry"):
                for d in FRC_D_GRID:
                    z2 = project_observation(iface, d, st_if_d[0], lg_if_d[0], lg_if_cln[1], bases_obs).double()
                    z3 = project_observation(iface, d, st_if_d[1], lg_if_d[1], lg_if_d[0], bases_obs).double()
                    out[(iface, d, T)] = {
                        "W_cl": fit_closure(z2, z3, ridge=1e-3),
                        "W_ce": fit_closure(z2, ce_T, ridge=1e-1),
                        "W_fl": fit_closure(z2, fail_T, ridge=1e-1),
                    }
    return out


def run_section6_frc_single_root(
    ckpt_data: dict[str, Any],
    disturbance_rel_norm: float,
    actuation_rel_dose: float,
    guard: DQCResourceGuard,
) -> dict[str, Any]:
    dev = torch.device("cpu")
    seed = int(ckpt_data["seed"])
    rid = str(ckpt_data["root_id"])
    splits = ckpt_data["splits"]
    bases_k0 = {k: v.to(dev) for k, v in ckpt_data["bases"].items()}

    model_k = _load_model_from_sd(ckpt_data["state_dict"], dev)
    w0_all = torch.cat([p.detach().float().reshape(-1) for p in model_k.parameters()])
    w0_norm = float(w0_all.norm().item())

    x_if, y_if = splits["x_ifit"].to(dev), splits["y_ifit"].to(dev)
    x_qu, y_qu = splits["x_query"].to(dev), splits["y_query"].to(dev)
    x_qu5, y_qu5 = splits["x_query_clean5"].to(dev), splits["y_query_clean5"].to(dev)
    dist_basis = ckpt_data["dist_basis"].to(dev)
    frc_batches = splits["frc_batches"]

    ad0 = RecurrentCircuitNetAdapter(model_k)
    with torch.no_grad():
        h0_if, xe_if = ad0.prelude(x_if)
        st_if0, _ = ad0.rollout_from(h0_if, xe_if, 2)
        h2_if0_d, _, _ = generate_benign_disturbance(
            st_if0[2], ad0, xe_if, y_if, subspace_seed=seed, sample_seed=seed + 1001,
            disturbance_rel_norm=disturbance_rel_norm, basis_override=dist_basis,
        )

    fitted_k0 = _fit_k0_observers_and_controllers(ad0, bases_k0, x_if, y_if, h2_if0_d, d_obs=8, actuation_rel_dose=actuation_rel_dose)
    grid_k0 = _fit_frontier_grid(ad0, bases_k0, x_if, y_if, dist_basis, seed + 1001, disturbance_rel_norm)

    rounds_out: list[dict[str, Any]] = []
    for k in range(len(frc_batches) + 1):
        update_secs = 0.0
        if k > 0:
            # Apply one bounded ordinary supervised fine-tuning update on disjoint frc_batches[k-1]!
            t_u0 = time.monotonic()
            xf, yf = frc_batches[k - 1][0].to(dev), frc_batches[k - 1][1].to(dev)
            model_k.train()
            for p in model_k.parameters():
                p.requires_grad_(True)
            opt = torch.optim.AdamW(model_k.parameters(), lr=2.0e-3, weight_decay=1e-4)
            for _ep in range(12):
                opt.zero_grad(set_to_none=True)
                lg = model_k(xf, steps=8)
                loss = F.cross_entropy(lg.reshape(-1, 4), yf.reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model_k.parameters(), 1.0)
                opt.step()
            model_k.eval()
            for p in model_k.parameters():
                p.requires_grad_(False)
            update_secs = round(time.monotonic() - t_u0, 3)

        wk_all = torch.cat([p.detach().float().reshape(-1) for p in model_k.parameters()])
        cum_weight_drift = float((wk_all - w0_all).norm().item()) / w0_norm
        ad_k = RecurrentCircuitNetAdapter(model_k)

        # 1. Zero-refit persistence of STALE k=0 observers & controllers
        stale_ev = _eval_observers_and_controllers(
            ad_k, bases_k0, fitted_k0, x_qu, y_qu, dist_basis, seed + 2002, disturbance_rel_norm,
            x_qu5=x_qu5, y_qu5=y_qu5, d_obs=8, actuation_rel_dose=actuation_rel_dose,
        )
        stale_ev.pop("final_logits_clean_flat")

        # 2. Stale W_V(d, T, k) frontier
        frontier_stale = _measure_frontier_grid(ad_k, bases_k0, grid_k0, x_qu, y_qu, dist_basis, seed + 2002, disturbance_rel_norm)

        # 3. Maintenance / Refit cost sweep (n_refit in {16, 32, 64, 128}, refitting bases + controller on inner_fit[:n_refit]!)
        refit_curve = []
        bases_refit64 = bases_k0
        grid_refit64 = grid_k0
        for n_ref in FRC_REFIT_SIZES:
            t_r0 = time.monotonic()
            x_r, y_r = x_if[:n_ref], y_if[:n_ref]
            with torch.no_grad():
                h0_r, xe_r = ad_k.prelude(x_r)
                st_r, _ = ad_k.rollout_from(h0_r, xe_r, 2)
                h2_r_d, _, _ = generate_benign_disturbance(
                    st_r[2], ad_k, xe_r, y_r, subspace_seed=seed, sample_seed=seed + 1001,
                    disturbance_rel_norm=disturbance_rel_norm, basis_override=dist_basis,
                )
            b_ref = fit_observation_interfaces(ad_k, x_r, y_r, st_r[2], h2_r_d, st_r[1], xe_r, seed=seed + k * 100)
            f_ref = _fit_k0_observers_and_controllers(ad_k, b_ref, x_r, y_r, h2_r_d, d_obs=8, actuation_rel_dose=actuation_rel_dose)
            refit_ms = round(1000.0 * (time.monotonic() - t_r0), 2)
            ev_ref = _eval_observers_and_controllers(
                ad_k, b_ref, f_ref, x_qu, y_qu, dist_basis, seed + 2002, disturbance_rel_norm,
                x_qu5=x_qu5, y_qu5=y_qu5, d_obs=8, actuation_rel_dose=actuation_rel_dose,
            )
            ev_ref.pop("final_logits_clean_flat")
            refit_curve.append({
                "n_refit": n_ref,
                "refit_wall_ms": refit_ms,
                "bpd_eta": ev_ref["per_interface"]["bpd_carry"]["closure_eta_rel_mean"],
                "bpd_eps_ce": ev_ref["per_interface"]["bpd_carry"]["sufficiency_ce_mae"],
                "bpd_ctrl_acc": ev_ref["per_interface"]["bpd_carry"]["controller_disturbed_exact_acc"],
                "coda_ctrl_acc": ev_ref["per_interface"]["coda_readout"]["controller_disturbed_exact_acc"],
                "chist_ctrl_acc": ev_ref["per_interface"]["coda_history"]["controller_disturbed_exact_acc"],
            })
            if n_ref == 64:
                bases_refit64 = b_ref
                grid_refit64 = _fit_frontier_grid(ad_k, b_ref, x_r, y_r, dist_basis, seed + 1001, disturbance_rel_norm)

        frontier_maintained = _measure_frontier_grid(ad_k, bases_refit64, grid_refit64, x_qu, y_qu, dist_basis, seed + 2002, disturbance_rel_norm)

        rounds_out.append({
            "k": k,
            "update_seconds": update_secs,
            "cumulative_weight_drift_rel_frob": round(cum_weight_drift, 6),
            "stale_k0_eval": stale_ev,
            "refit_maintenance_curve": refit_curve,
            "frontier_W_V_stale": frontier_stale,
            "frontier_W_V_maintained_n64": frontier_maintained,
        })
        guard.check(f"sec6_frc_{rid[:8]}_k{k}", check_gpu=False)

    return {"root_id": rid, "seed": seed, "rounds": rounds_out}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--disturbance", type=float, required=True)
    p.add_argument("--dose", type=float, default=0.01)
    p.add_argument("--max-roots", type=int, default=6)
    p.add_argument("--theta-roots", type=int, default=3, help="Number of dev roots to evaluate native Anchored Theta-200M on (CPU FP32)")
    args = p.parse_args()

    configure_cpu_first_determinism(2)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    guard = DQCResourceGuard(log_path=args.out_dir / "sec56_telemetry.jsonl")
    guard.check("sec56_start", check_gpu=False)

    ckpts = sorted(args.ckpt_dir.glob("dev_root_*.pt"))[: args.max_roots]
    if not ckpts:
        raise FileNotFoundError(f"No dev_root_*.pt checkpoints found in {args.ckpt_dir}")

    # Load Theta-200M cleanly on CPU FP32 (0 MiB VRAM, zero GPU thermal load!)
    theta_adapter: DifferentiableThetaAdapter | None = None
    lape_provider: OfflineLAPEProvider | None = None
    theta_load_status: dict[str, Any] = {"loaded": False}
    if args.theta_roots > 0:
        try:
            theta_adapter = DifferentiableThetaAdapter(device="cpu", offload_encoder_to_cpu=True, verify_hashes=True)
            lape_provider = OfflineLAPEProvider(cache_dir=args.ckpt_dir / "lape_cache")
            theta_load_status = {
                "loaded": True,
                "device": "cpu",
                "total_parameters": theta_adapter.total_parameters,
                "load_seconds": round(theta_adapter.load_seconds, 2),
                "checkpoint_manifest_sha256": theta_adapter.checkpoint_audit.get("manifest_sha256"),
            }
        except Exception as exc:
            theta_load_status = {"loaded": False, "error": f"{type(exc).__name__}: {exc}"}
    guard.check("theta_loaded", check_gpu=False)

    sec5_roots = []
    sec6_roots = []
    for idx, cp in enumerate(ckpts):
        cdata = torch.load(cp, map_location="cpu", weights_only=False)
        s5 = run_section5_single_root(
            cdata, args.disturbance, args.dose, theta_adapter, lape_provider,
            run_theta_on_this_root=(idx < args.theta_roots), guard=guard,
        )
        sec5_roots.append(s5)
        s6 = run_section6_frc_single_root(cdata, args.disturbance, args.dose, guard=guard)
        sec6_roots.append(s6)

    # Aggregate Section 5 across roots
    all_methods = sorted({m for r in sec5_roots for m in r["methods"].keys()})
    sec5_agg: dict[str, Any] = {}
    for m in all_methods:
        sub = [r["methods"][m] for r in sec5_roots if m in r["methods"]]
        sec5_agg[m] = {
            "n_roots": len(sub),
            "scope": sub[0]["scope"],
            "trainable_coords": sub[0]["trainable_coords"],
            "mean_realized_rel_frob": round(float(np.mean([x["dose_audit"]["realized_rel_frob"] for x in sub])), 6),
            "max_prelude_coda_diff": float(np.max([x["dose_audit"]["prelude_coda_max_abs_diff"] for x in sub])),
            "mean_trajectory_rel_shift_dyT": round(float(np.mean([x["trajectory_rel_shift_dyT"] for x in sub])), 6),
            "mean_delta_clean_pp": round(float(np.mean([x["delta_clean_pp"] for x in sub])), 4),
            "mean_delta_disturbed_pp": round(float(np.mean([x["delta_disturbed_pp"] for x in sub])), 4),
            "observer_preservation_mean": {
                iface: {
                    "mean_delta_eta": round(float(np.mean([x["observer_preservation_vs_k0"][iface]["delta_eta"] for x in sub])), 6),
                    "mean_delta_eps_ce": round(float(np.mean([x["observer_preservation_vs_k0"][iface]["delta_eps_ce"] for x in sub])), 6),
                    "mean_delta_ctrl_acc_pp": round(float(np.mean([x["observer_preservation_vs_k0"][iface]["delta_ctrl_acc_pp"] for x in sub])), 4),
                }
                for iface in ("bpd_carry", "coda_readout", "coda_history", "pca_carry")
            },
        }

    # Aggregate Section 6 FRC & W_V(d, T, k) frontier across roots
    n_k = len(sec6_roots[0]["rounds"])
    sec6_by_k = []
    frontier_stale_agg = []
    frontier_maint_agg = []
    for k in range(n_k):
        rk = [r["rounds"][k] for r in sec6_roots]
        sec6_by_k.append({
            "k": k,
            "mean_cum_weight_drift_rel_frob": round(float(np.mean([x["cumulative_weight_drift_rel_frob"] for x in rk])), 6),
            "mean_clean_exact_acc": round(float(np.mean([x["stale_k0_eval"]["clean_exact_acc"] for x in rk])), 6),
            "mean_disturbed_exact_acc": round(float(np.mean([x["stale_k0_eval"]["disturbed_exact_acc"] for x in rk])), 6),
            "stale_k0_observers": {
                iface: {
                    "mean_eta": round(float(np.mean([x["stale_k0_eval"]["per_interface"][iface]["closure_eta_rel_mean"] for x in rk])), 6),
                    "mean_eps_ce": round(float(np.mean([x["stale_k0_eval"]["per_interface"][iface]["sufficiency_ce_mae"] for x in rk])), 6),
                    "mean_ctrl_acc": round(float(np.mean([x["stale_k0_eval"]["per_interface"][iface]["controller_disturbed_exact_acc"] for x in rk])), 6),
                    "mean_clean_corr_pp": round(float(np.mean([x["stale_k0_eval"]["per_interface"][iface]["controller_clean_gross_corr_pp"] for x in rk])), 4),
                }
                for iface in ("bpd_carry", "coda_readout", "coda_history", "pca_carry")
            },
            "refit_maintenance_mean": [
                {
                    "n_refit": FRC_REFIT_SIZES[j],
                    "mean_refit_wall_ms": round(float(np.mean([x["refit_maintenance_curve"][j]["refit_wall_ms"] for x in rk])), 2),
                    "mean_bpd_eta": round(float(np.mean([x["refit_maintenance_curve"][j]["bpd_eta"] for x in rk])), 6),
                    "mean_bpd_eps_ce": round(float(np.mean([x["refit_maintenance_curve"][j]["bpd_eps_ce"] for x in rk])), 6),
                    "mean_bpd_ctrl_acc": round(float(np.mean([x["refit_maintenance_curve"][j]["bpd_ctrl_acc"] for x in rk])), 6),
                    "mean_coda_ctrl_acc": round(float(np.mean([x["refit_maintenance_curve"][j]["coda_ctrl_acc"] for x in rk])), 6),
                }
                for j in range(len(FRC_REFIT_SIZES))
            ],
        })
        for key_tag, target_list in (("frontier_W_V_stale", frontier_stale_agg), ("frontier_W_V_maintained_n64", frontier_maint_agg)):
            for iface in ("bpd_carry", "coda_readout", "coda_history", "pca_carry"):
                for d in FRC_D_GRID:
                    for T in FRC_T_GRID:
                        cells = [c for x in rk for c in x[key_tag] if c["interface"] == iface and c["d"] == d and c["T"] == T]
                        target_list.append({
                            "k": k, "interface": iface, "d": d, "T": T,
                            "closure_eta_rel_mean": round(float(np.mean([c["closure_eta_rel_mean"] for c in cells])), 6),
                            "sufficiency_ce_mae": round(float(np.mean([c["sufficiency_ce_mae"] for c in cells])), 6),
                            "verifier_fidelity_1_minus_fail_err": round(float(np.mean([c["verifier_fidelity_1_minus_fail_err"] for c in cells])), 6),
                            "empirical_margin_proxy": round(float(np.mean([c["empirical_margin_proxy"] for c in cells])), 6),
                        })

    receipt = {
        "schema": "DQC-LOOP-01/weight-geometry-and-frc/v1",
        "evidence_tier": "native_developmental_pilot",
        "confirmation_authorized": False,
        "heldout_sealed": False,
        "n_dev_roots": len(ckpts),
        "disturbance_rel_norm": args.disturbance,
        "actuation_rel_dose": args.dose,
        "theta_200m_status": theta_load_status,
        "section5_weight_geometry": {
            "summary_by_method": sec5_agg,
            "per_root": sec5_roots,
        },
        "section6_frc_confinement_frontier": {
            "epistemic_note": "Empirical maintenance cost and sampled frontier W_V(d, T, k) on fresh development roots; NOT a formal worst-case confinement-width certificate.",
            "summary_by_update_round_k": sec6_by_k,
            "frontier_W_V_stale_mean": frontier_stale_agg,
            "frontier_W_V_maintained_n64_mean": frontier_maint_agg,
            "per_root": sec6_roots,
        },
        "telemetry": guard.summary(),
    }
    out_p = args.out_dir / "dqc_weight_geometry_and_frc_receipt.json"
    out_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": "OK",
        "out": str(out_p),
        "theta_loaded": theta_load_status["loaded"],
        "n_methods": len(sec5_agg),
        "frc_rounds": n_k,
        "telemetry": guard.summary(),
    }, indent=2))


if __name__ == "__main__":
    main()
