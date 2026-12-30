#!/usr/bin/env python3
"""Multi-Level Centipede Verified Transitions, Spectral/Schur/Kreiss/Psi_p Diagnostics,
Certified Early-Exit, Paired Root Statistics, MAM-02 Frontier & EvalMath Preflight.

Consolidates exact mathematical verifiers from:
  - `NESTED-REGIME-01`: `centipede.verified_transition.v1`, `MAM-02`, paired root bootstrap + Holm-Bonferroni
  - `TGR-RAMANUJAN-REAL-02`: complex Schur departure Delta_F, Henrici bound, 0-error Schur-Kreiss early-exit
  - `NB-EBR-GLN-TRANSIENT-01`: exact local Jacobian non-normality, Kreiss overshoot, discrete p-curvature Psi_p
  - `EvalMath`: unmodified `preflight.py --report --strict` read-only subprocess execution (pinned SHA-256)
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from scipy.linalg import schur

from models_nth_nest import StagecraftNthModel
from stagecraft_nth import CORE_VISITS, NUM_CLASSES

TAU_MARGIN = 0.25
STATE_UNCERTAIN = 0
STATE_VERIFIED_OK = 1
STATE_VERIFIED_WRONG = 2

TRANS_UNKNOWN = 0
TRANS_RESOLUTION = 1
TRANS_PRESERVATION = 2
TRANS_REGRESSION = 3

PINNED_EVALMATH_PREFLIGHT_SHA256 = (
    "5cf20e37bafba5e17f8c33d92108d903a29660b968f73f857ecdf1ccb9e08e14"
)
PINNED_EVALMATH_PREFLIGHT_GIT_BLOB = "9c9b8bf2cd042c86cde34dfa2032adbeecbcd33d"


def round6(x: float) -> float:
    return float(round(float(x), 6))


# =============================================================================
# 1. Multi-Level Centipede Verified Transition Protocol (L1..L4)
# =============================================================================

def classify_verified_state_np(
    logits: np.ndarray, targets: np.ndarray, tau: float = TAU_MARGIN
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    z = np.asarray(logits, dtype=np.float64)
    z_shift = z - np.max(z, axis=-1, keepdims=True)
    probs = np.exp(z_shift)
    probs = probs / np.sum(probs, axis=-1, keepdims=True)
    sorted_p = np.sort(probs, axis=-1)
    margins = sorted_p[..., -1] - sorted_p[..., -2]
    preds = np.argmax(probs, axis=-1)
    correct = preds == np.asarray(targets, dtype=np.int64)
    states = np.full(preds.shape, STATE_UNCERTAIN, dtype=np.int64)
    confident = margins >= tau
    states[confident & correct] = STATE_VERIFIED_OK
    states[confident & (~correct)] = STATE_VERIFIED_WRONG
    return states, margins, preds


def classify_verified_state_torch(
    logits: torch.Tensor, targets: torch.Tensor, tau: float = TAU_MARGIN
) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        probs = torch.softmax(logits.detach().float(), dim=-1)
        top2 = torch.topk(probs, k=2, dim=-1).values
        margins = top2[..., 0] - top2[..., 1]
        preds = probs.argmax(dim=-1)
        confident = margins >= tau
        correct = preds == targets
        states = torch.full_like(targets, STATE_UNCERTAIN)
        states[confident & correct] = STATE_VERIFIED_OK
        states[confident & (~correct)] = STATE_VERIFIED_WRONG
    return states, margins


def label_transition_np(s_prev: np.ndarray, s_curr: np.ndarray) -> np.ndarray:
    prev_ok = s_prev == STATE_VERIFIED_OK
    curr_ok = s_curr == STATE_VERIFIED_OK
    out = np.full(s_prev.shape, TRANS_UNKNOWN, dtype=np.int64)
    out[(~prev_ok) & curr_ok] = TRANS_RESOLUTION
    out[prev_ok & curr_ok] = TRANS_PRESERVATION
    out[prev_ok & (~curr_ok)] = TRANS_REGRESSION
    return out


def label_transition_torch(s_prev: torch.Tensor, s_curr: torch.Tensor) -> torch.Tensor:
    prev_ok = s_prev == STATE_VERIFIED_OK
    curr_ok = s_curr == STATE_VERIFIED_OK
    out = torch.full_like(s_prev, TRANS_UNKNOWN)
    out[(~prev_ok) & curr_ok] = TRANS_RESOLUTION
    out[prev_ok & curr_ok] = TRANS_PRESERVATION
    out[prev_ok & (~curr_ok)] = TRANS_REGRESSION
    return out


def compute_nth_centipede_transition_loss(
    visit_logits: list[torch.Tensor],   # len 32, each [B, 4, 4]
    level_targets: torch.Tensor,        # [B, 30, 4] -> (y_L1, y_L2, y_L3, y_L4) at core steps 0..29
    core_levels: torch.Tensor,          # [B, 30] in {1, 2, 3, 4}
    *,
    tau: float = TAU_MARGIN,
    shuffle_targets: bool = False,
    shuffle_perm: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Multi-level Centipede verified-transition loss across all 30 core visits & 4 nesting levels.

    Vectorized across all 30 core visits for crisp CPU speed while keeping exact non-compensatory
    event-specific weights:
      * REGRESSION (OK -> WRONG/UNC):   w = 2.0
      * PREMATURE  (WRONG -> WRONG):    w = 1.6
      * UNKNOWN    (UNC -> WRONG/UNC):  w = 1.25
      * RESOLUTION (WRONG/UNC -> OK):   w = 1.0
      * PRESERVATION (OK -> OK):        w = 0.25
    Plus retention anchor across all 4 semantic registers at every higher-order boundary (L2, L3, L4).
    """
    targs = level_targets
    if shuffle_targets:
        if shuffle_perm is None:
            bsz = targs.shape[0]
            shuffle_perm = torch.roll(torch.arange(bsz, device=targs.device), shifts=1)
        targs = targs[shuffle_perm]

    # Stack visits: prev is v=0..29, curr is v=1..30 -> shape [B, 30, 4, 4]
    logits_prev_all = torch.stack(visit_logits[0:CORE_VISITS], dim=1)
    logits_curr_all = torch.stack(visit_logits[1 : CORE_VISITS + 1], dim=1)
    bsz = logits_curr_all.shape[0]

    # Active-level index in 0..3 -> gather [B, 30, 4]
    act_idx = (core_levels - 1).clamp(0, 3)  # [B, 30]
    gather_idx = act_idx.unsqueeze(-1).unsqueeze(-1).expand(bsz, CORE_VISITS, 1, NUM_CLASSES)
    lp_act = logits_prev_all.gather(2, gather_idx).squeeze(2)  # [B, 30, 4]
    lc_act = logits_curr_all.gather(2, gather_idx).squeeze(2)  # [B, 30, 4]
    t_act = targs.gather(2, act_idx.unsqueeze(-1)).squeeze(-1)  # [B, 30]

    s_prev, _ = classify_verified_state_torch(lp_act, t_act, tau=tau)
    s_curr, _ = classify_verified_state_torch(lc_act, t_act, tau=tau)
    tr = label_transition_torch(s_prev, s_curr)

    weights = torch.full_like(t_act, 1.25, dtype=torch.float32)
    weights[tr == TRANS_RESOLUTION] = 1.0
    weights[tr == TRANS_PRESERVATION] = 0.25
    weights[tr == TRANS_REGRESSION] = 2.0
    weights[(s_prev == STATE_VERIFIED_WRONG) & (s_curr == STATE_VERIFIED_WRONG)] = 1.6

    # Emphasize rarer higher-order boundary visits (L2: 1.4x, L3: 2.0x, L4: 2.8x) so deep nesting gets balanced signal
    lvl_boost = torch.ones_like(weights)
    lvl_boost[core_levels == 2] = 1.4
    lvl_boost[core_levels == 3] = 2.0
    lvl_boost[core_levels == 4] = 2.8
    weights = weights * lvl_boost

    ce_act = F.cross_entropy(lc_act.reshape(-1, NUM_CLASSES), t_act.reshape(-1), reduction="none").view(bsz, CORE_VISITS)

    # Progress-margin hinge
    tc_logit = lc_act.gather(-1, t_act.unsqueeze(-1)).squeeze(-1)
    masked_c = lc_act.clone()
    masked_c.scatter_(-1, t_act.unsqueeze(-1), -1e4)
    margin_c = tc_logit - masked_c.max(dim=-1).values
    with torch.no_grad():
        tp_logit = lp_act.gather(-1, t_act.unsqueeze(-1)).squeeze(-1)
        masked_p = lp_act.detach().clone()
        masked_p.scatter_(-1, t_act.unsqueeze(-1), -1e4)
        margin_p = tp_logit - masked_p.max(dim=-1).values
    desired = torch.clamp(margin_p + 0.35, min=0.5, max=1.5)
    hinge = F.relu(desired - margin_c)
    active_loss = (weights * (ce_act + 0.25 * hinge)).mean()

    # Retention anchor across ALL 4 registers at every step (anti-forgetting guard)
    sp_all, _ = classify_verified_state_torch(logits_prev_all, targs, tau=tau)
    sc_all, _ = classify_verified_state_torch(logits_curr_all, targs, tau=tau)
    tr_all = label_transition_torch(sp_all, sc_all)
    ret_w = torch.where(tr_all == TRANS_REGRESSION, 2.0, 0.70)
    ce_all = F.cross_entropy(
        logits_curr_all.reshape(-1, NUM_CLASSES), targs.reshape(-1), reduction="none"
    ).view(bsz, CORE_VISITS, 4)
    ret_loss = (ret_w * ce_all).mean()

    total_loss = active_loss + 0.85 * ret_loss
    with torch.no_grad():
        tot = float(tr.numel())
        stats = {
            "resolution_rate": float((tr == TRANS_RESOLUTION).sum().item()) / max(1.0, tot),
            "preservation_rate": float((tr == TRANS_PRESERVATION).sum().item()) / max(1.0, tot),
            "regression_rate": float((tr == TRANS_REGRESSION).sum().item()) / max(1.0, tot),
            "unknown_rate": float((tr == TRANS_UNKNOWN).sum().item()) / max(1.0, tot),
        }
    return total_loss, stats


def audit_nth_trajectory_transitions(
    visit_logits_np: np.ndarray,   # [N, V, 4, 4] (V=32 for recurrent, V=4 for output_only)
    level_targets_np: np.ndarray,  # [N, 30, 4]
    core_levels_np: np.ndarray,    # [N, 30] in 1..4
    *,
    tau: float = TAU_MARGIN,
) -> dict[str, Any]:
    """Audit non-compensatory Centipede verified transitions across all 4 semantic levels."""
    n_ex, n_visits, _, _ = visit_logits_np.shape
    final_targets = level_targets_np[:, -1, 3]
    final_states, _, _ = classify_verified_state_np(visit_logits_np[:, -1, 3, :], final_targets, tau=tau)

    if n_visits < CORE_VISITS + 2:
        early_wrong = final_states == STATE_VERIFIED_WRONG
        return {
            "schema": "centipede.nth_verified_transition.v1",
            "tau": tau,
            "has_intermediate_recurrence": False,
            "overall_resolution_rate": 0.0,
            "overall_preservation_rate": 0.0,
            "overall_regression_rate": 0.0,
            "overall_unknown_rate": 1.0,
            "retention_all_reg_preservation_rate": 0.0,
            "net_progress_res_minus_reg": 0.0,
            "per_level_resolution_rate": {f"L{k}": 0.0 for k in (1, 2, 3, 4)},
            "premature_convergence_rate": round6(float(early_wrong.mean())),
            "per_example_premature_convergence": early_wrong.astype(np.float64),
            "per_example_net_progress": np.zeros(n_ex, dtype=np.float64),
            "per_example_preservation": np.zeros(n_ex, dtype=np.float64),
        }

    # Active-register transitions across core visits v=1..30
    prev_all = visit_logits_np[:, 0:CORE_VISITS, :, :]
    curr_all = visit_logits_np[:, 1 : CORE_VISITS + 1, :, :]
    act_idx = core_levels_np - 1  # [N, 30] in 0..3
    rows = np.arange(n_ex)[:, None]
    steps = np.arange(CORE_VISITS)[None, :]
    lp_act = prev_all[rows, steps, act_idx, :]
    lc_act = curr_all[rows, steps, act_idx, :]
    t_act = level_targets_np[rows, steps, act_idx]

    sp, _, _ = classify_verified_state_np(lp_act, t_act, tau=tau)
    sc, _, _ = classify_verified_state_np(lc_act, t_act, tau=tau)
    tr = label_transition_np(sp, sc)  # [N, 30]

    # All-register retention audit
    sp_all, _, _ = classify_verified_state_np(prev_all, level_targets_np, tau=tau)
    sc_all, _, _ = classify_verified_state_np(curr_all, level_targets_np, tau=tau)
    tr_all = label_transition_np(sp_all, sc_all)

    per_lvl_res: dict[str, float] = {}
    for k in (1, 2, 3, 4):
        mask = core_levels_np == k
        per_lvl_res[f"L{k}"] = round6(float((tr[mask] == TRANS_RESOLUTION).mean())) if mask.any() else 0.0

    # Premature convergence: confident VERIFIED_WRONG relative to final_ruling at v=15 or v=22 that fails to revise at v=31
    s_mid, _, _ = classify_verified_state_np(visit_logits_np[:, 15, 3, :], final_targets, tau=tau)
    s_late, _, _ = classify_verified_state_np(visit_logits_np[:, 22, 3, :], final_targets, tau=tau)
    early_wrong = (s_mid == STATE_VERIFIED_WRONG) | (s_late == STATE_VERIFIED_WRONG)
    failed_final = final_states != STATE_VERIFIED_OK
    prem_conv = early_wrong & failed_final

    per_ex_res = (tr == TRANS_RESOLUTION).mean(axis=1)
    per_ex_pres = (tr == TRANS_PRESERVATION).mean(axis=1)
    per_ex_reg = (tr == TRANS_REGRESSION).mean(axis=1)

    return {
        "schema": "centipede.nth_verified_transition.v1",
        "tau": tau,
        "has_intermediate_recurrence": True,
        "overall_resolution_rate": round6(float((tr == TRANS_RESOLUTION).mean())),
        "overall_preservation_rate": round6(float((tr == TRANS_PRESERVATION).mean())),
        "overall_regression_rate": round6(float((tr == TRANS_REGRESSION).mean())),
        "overall_unknown_rate": round6(float((tr == TRANS_UNKNOWN).mean())),
        "retention_all_reg_preservation_rate": round6(float((tr_all == TRANS_PRESERVATION).mean())),
        "retention_all_reg_regression_rate": round6(float((tr_all == TRANS_REGRESSION).mean())),
        "net_progress_res_minus_reg": round6(float((tr == TRANS_RESOLUTION).mean() - (tr == TRANS_REGRESSION).mean())),
        "per_level_resolution_rate": per_lvl_res,
        "premature_convergence_rate": round6(float(prem_conv.mean())),
        "per_example_premature_convergence": prem_conv.astype(np.float64),
        "per_example_net_progress": (per_ex_res - per_ex_reg).astype(np.float64),
        "per_example_preservation": per_ex_pres.astype(np.float64),
    }


# =============================================================================
# 2. Exact Spectral, Schur, Henrici, Kreiss, Discrete p-Curvature & Early-Exit
# =============================================================================

def complex_schur_metrics(W: np.ndarray, horizon: int = 16) -> dict[str, Any]:
    """Exact complex Schur decomposition W = Q T Q^* -> rho, ||W||_2, Henrici Delta_F, eta, Kreiss peak."""
    M = np.asarray(W, dtype=np.float64)
    d = M.shape[0]
    T, _Q = schur(M, output="complex")
    diag_vals = np.diag(T)
    rho = float(np.max(np.abs(diag_vals)))
    U = np.triu(T, k=1)
    delta_f = float(np.linalg.norm(U, ord="fro"))
    u_norm2 = float(np.linalg.norm(U, ord=2))
    comm = M.T @ M - M @ M.T
    comm_f = float(np.linalg.norm(comm, ord="fro"))
    op_norm = float(np.linalg.norm(M, ord=2))
    frob_m = float(np.linalg.norm(M, ord="fro"))

    cur = np.eye(d, dtype=np.float64)
    pow_norms: list[float] = []
    overshoot_ratios: list[float] = []
    rho_safe = max(rho, 1e-8)
    for t in range(1, horizon + 1):
        cur = cur @ M
        nt = float(np.linalg.norm(cur, ord=2))
        pow_norms.append(nt)
        overshoot_ratios.append(nt / (rho_safe ** t))

    return {
        "rho": round6(rho),
        "op_norm": round6(op_norm),
        "op_minus_rho": round6(op_norm - rho),
        "henrici_delta_f": round6(delta_f),
        "rel_schur_shear": round6(delta_f / max(frob_m, 1e-12)),
        "schur_upper_norm2": round6(u_norm2),
        "commutator_fro": round6(comm_f),
        "peak_norm": round6(max(pow_norms)),
        "peak_norm_step": int(np.argmax(pow_norms)) + 1,
        "peak_overshoot_ratio": round6(max(overshoot_ratios)),
        "peak_overshoot_step": int(np.argmax(overshoot_ratios)) + 1,
        "pow_norms": pow_norms,
    }


def project_spectral_radius_preserving_shear(W: np.ndarray, rho_cap: float = 0.85) -> np.ndarray:
    """Cap ONLY the spectral radius rho(W) <= rho_cap via complex Schur diagonal clamping,
    leaving the strictly upper-triangular non-normal Schur shear U 100% untouched.
    """
    M = np.asarray(W, dtype=np.float64)
    eigs = np.linalg.eigvals(M)
    rho = float(np.max(np.abs(eigs)))
    if rho <= rho_cap:
        return M.copy()
    T, Q = schur(M, output="complex")
    diag_vals = np.diag(T)
    rho = float(np.max(np.abs(diag_vals)))
    if rho <= rho_cap:
        return M.copy()
    scale = rho_cap / rho
    D = np.diag(diag_vals)
    U = T - D
    return np.real(Q @ (scale * D + U) @ Q.conj().T)


def henrici_schur_power_upper_bound(rho: float, u_norm2: float, d: int, k: int) -> float:
    """Exact Henrici (1962) / SchurPowerBound upper bound on ||W^k||_2 for W = Q(D+U)Q^*."""
    max_j = min(k, d - 1)
    total = 0.0
    for j in range(max_j + 1):
        total += math.comb(k, j) * (rho ** (k - j)) * (u_norm2 ** j)
    return total


def evaluate_schur_kreiss_early_exit(
    W_learned: np.ndarray,
    B_drives: np.ndarray,   # [N_eval, S] real dev-set driving vectors
    r_readout: np.ndarray,  # [S] real readout direction
    *,
    horizon: int = 16,
    rho_cap: float = 0.85,
) -> dict[str, Any]:
    """Certified Schur-Kreiss vs Naive Normal early-exit audit on the model's learned operator W.

    Runs the damped autonomous refinement rollout `h_{t+1} = W_proj h_t + B_drive`, `y_t = r^T h_t`
    driven by REAL dev-set clause encodings, verifying:
      - `schur_corrected` & `exact_kreiss` certificates achieve **0 mismatches** and **0 bound violations**.
      - Measures exact `steps_saved_pct` and `coverage`, plus `naive_normal` violation/mismatch exposure!
    """
    W = project_spectral_radius_preserving_shear(W_learned, rho_cap=rho_cap)
    d = W.shape[0]
    sm = complex_schur_metrics(W, horizon=horizon)
    rho = sm["rho"]
    op_norm = sm["op_norm"]
    u_norm2 = sm["schur_upper_norm2"]
    pow_W_norms = [1.0] + sm["pow_norms"]
    r = np.asarray(r_readout, dtype=np.float64)
    r_norm = float(np.linalg.norm(r))

    N = B_drives.shape[0]
    H_traj = np.zeros((N, horizon, d), dtype=np.float64)
    Y_pred = np.zeros((N, horizon), dtype=np.float64)
    h = np.zeros((N, d), dtype=np.float64)
    for t in range(horizon):
        h = h @ W.T + B_drives
        H_traj[:, t, :] = h
        Y_pred[:, t] = h @ r

    def _run_gate(mode: str) -> dict[str, Any]:
        mults: dict[int, float] = {}
        for t_obs in range(1, horizon - 1):
            rem = (horizon - 1) - t_obs
            if mode == "naive_normal":
                mults[t_obs] = sum(rho ** k for k in range(1, rem + 1))
            elif mode == "schur_corrected":
                mults[t_obs] = sum(
                    min(op_norm ** k, henrici_schur_power_upper_bound(rho, u_norm2, d, k))
                    for k in range(1, rem + 1)
                )
            elif mode == "exact_kreiss":
                mults[t_obs] = sum(pow_W_norms[k] for k in range(1, rem + 1))
            else:
                raise ValueError(mode)

        exited = 0
        mismatches = 0
        bound_viols_exit = 0
        bound_viols_all = 0
        total_checks = 0
        total_steps = 0

        for i in range(N):
            y_term = float(Y_pred[i, horizon - 1])
            s_term = 1 if y_term >= 0.0 else 0
            did_exit = False
            for t_obs in range(1, horizon - 1):
                delta = float(np.linalg.norm(H_traj[i, t_obs] - H_traj[i, t_obs - 1]))
                y_cur = float(Y_pred[i, t_obs])
                actual_err = abs(y_term - y_cur)
                cert_rad = r_norm * mults[t_obs] * delta

                total_checks += 1
                if actual_err > cert_rad + 1e-9:
                    bound_viols_all += 1

                if (not did_exit) and (abs(y_cur) > cert_rad + 1e-12):
                    did_exit = True
                    exited += 1
                    total_steps += (t_obs + 1)
                    if (1 if y_cur >= 0.0 else 0) != s_term:
                        mismatches += 1
                    if actual_err > cert_rad + 1e-9:
                        bound_viols_exit += 1
            if not did_exit:
                total_steps += horizon

        mean_steps = total_steps / float(N)
        steps_saved_pct = 100.0 * (horizon - mean_steps) / float(horizon)
        return {
            "coverage": round6(exited / float(N)),
            "exited_count": exited,
            "mismatches": mismatches,
            "bound_violations_at_exit": bound_viols_exit,
            "bound_violations_all_steps": bound_viols_all,
            "all_steps_violation_rate": round6(bound_viols_all / max(1, total_checks)),
            "mean_steps_executed": round6(mean_steps),
            "steps_saved_pct": round6(steps_saved_pct),
        }

    naive_res = _run_gate("naive_normal")
    schur_res = _run_gate("schur_corrected")
    kreiss_res = _run_gate("exact_kreiss")
    assert schur_res["mismatches"] == 0, f"Schur early-exit had mismatch: {schur_res}"
    assert schur_res["bound_violations_all_steps"] == 0, f"Schur bound violated: {schur_res}"
    assert kreiss_res["mismatches"] == 0, f"Kreiss early-exit had mismatch: {kreiss_res}"
    assert kreiss_res["bound_violations_all_steps"] == 0, f"Kreiss bound violated: {kreiss_res}"

    return {
        "projected_operator_metrics": {k: v for k, v in sm.items() if k != "pow_norms"},
        "naive_normal": naive_res,
        "schur_corrected": schur_res,
        "exact_kreiss": kreiss_res,
    }


def audit_model_geometry_and_early_exit(
    model: StagecraftNthModel,
    dev_tokens_sample: torch.Tensor,  # [B_probe, 32, 8]
    *,
    p_steps: tuple[int, ...] = (1, 2, 4, 8),
) -> dict[str, Any]:
    """Comprehensive spectral, Schur/Henrici, live Jacobian, discrete p-curvature Psi_p,
    gate geometry, and certified Schur-Kreiss early-exit audit on a trained StagecraftNthModel.
    """
    model.eval()
    cfg = model.cfg
    s = cfg.state_dim

    with torch.no_grad():
        W_list, fc1_list, fc2_list, G_list = model.materialize_level_operators()
        ops = model.effective_linear_operators()

        # 1. Per-level linear operator T_k = state_decay*I + M_k & gate geometry
        eye_s = np.eye(s, dtype=np.float64)
        per_level_ops: list[dict[str, Any]] = []
        n_blk = len(model.block_names)
        for k in range(n_blk):
            M_k = ops[k].detach().cpu().numpy().astype(np.float64)
            T_k = cfg.state_decay * eye_s + M_k
            G_k = G_list[k].detach().cpu().numpy().astype(np.float64)
            sm = complex_schur_metrics(T_k, horizon=16)
            per_level_ops.append(
                {
                    "level": k + 1,
                    "block": model.block_names[k],
                    "rho": sm["rho"],
                    "op_norm": sm["op_norm"],
                    "henrici_delta_f": sm["henrici_delta_f"],
                    "rel_schur_shear": sm["rel_schur_shear"],
                    "schur_upper_norm2": sm["schur_upper_norm2"],
                    "commutator_fro": sm["commutator_fro"],
                    "peak_norm_16": sm["peak_norm"],
                    "peak_overshoot_ratio_16": sm["peak_overshoot_ratio"],
                    "gate_mean_abs": round6(float(np.mean(np.abs(G_k)))),
                    "gate_std": round6(float(np.std(G_k))),
                    "gate_neg_channel_frac": round6(float(np.mean(G_k < 0.0))),
                }
            )

        # Composed cross-level boundary operator T_comp = prod_{k=N-1..0} (state_decay*I + M_k)
        T_comp = eye_s.copy()
        for k in range(n_blk):
            T_comp = (cfg.state_decay * eye_s + ops[k].detach().cpu().numpy().astype(np.float64)) @ T_comp
        sm_comp = complex_schur_metrics(T_comp, horizon=12)

        # 2. Live dev states & exact local Jacobian + discrete p-curvature Psi_p on outermost block
        fwd = model(dev_tokens_sample, return_all_visits=False, return_states=True)
        ctx_all = model.encode_clauses(dev_tokens_sample)  # [B, 32, d]

    # Take midpoint real states (after visit 15) and outermost block (lvl = n_blk - 1)
    n_probe = min(12, dev_tokens_sample.shape[0])
    state_idx = min(15, len(fwd["visit_states"]) - 2)
    h0 = fwd["visit_states"][state_idx][:n_probe].detach().clone()  # [n_probe, S]
    inp0 = ctx_all[:n_probe, min(16, ctx_all.shape[1] - 1), :].detach().clone()

    outer_k = n_blk - 1
    W_o = W_list[outer_k].detach()
    f1_o = fc1_list[outer_k].detach()
    f2_o = fc2_list[outer_k].detach()
    G_o = G_list[outer_k].detach()

    def _single_step(h_vec: torch.Tensor, x_vec: torch.Tensor) -> torch.Tensor:
        return model.core_step(h_vec.unsqueeze(0), x_vec.unsqueeze(0), W_o, f1_o, f2_o, G_o, lvl_idx=outer_k).squeeze(0)

    # Exact local Jacobians J(h_0) via torch.func.jacrev
    jac_rhos, jac_ops, jac_henricis, jac_etas, jac_kreiss, jac_overs = [], [], [], [], [], []
    J_list: list[np.ndarray] = []
    for i in range(n_probe):
        hi = h0[i]
        xi = inp0[i]
        J_i = torch.func.jacrev(lambda z: _single_step(z, xi))(hi).detach().cpu().numpy().astype(np.float64)
        J_list.append(J_i)
        jm = complex_schur_metrics(J_i, horizon=12)
        jac_rhos.append(jm["rho"])
        jac_ops.append(jm["op_norm"])
        jac_henricis.append(jm["henrici_delta_f"])
        jac_etas.append(jm["rel_schur_shear"])
        jac_kreiss.append(jm["peak_norm"])
        jac_overs.append(jm["peak_overshoot_ratio"])

    # Exact multi-step discrete p-curvature Psi_p(h) (BPD #459 / NB-EBR-GLN-TRANSIENT-01)
    max_p = max(p_steps)
    eps = 1e-8
    psi_by_p: dict[int, list[float]] = {p: [] for p in p_steps}
    bulge_8: list[float] = []
    step_contract_8: list[float] = []

    with torch.no_grad():
        for i in range(n_probe):
            xi = inp0[i]
            hs = [h0[i].clone()]
            cur = h0[i].clone()
            for _ in range(max_p):
                cur = _single_step(cur, xi)
                hs.append(cur)

            h0_np = hs[0].cpu().numpy().astype(np.float64)
            hs_np = [z.cpu().numpy().astype(np.float64) for z in hs]
            dh0 = hs_np[1] - h0_np
            dh0_nrm = float(np.linalg.norm(dh0))
            J_i = J_list[i]

            lin_sum = h0_np.copy()
            vj = dh0.copy()
            disps = [float(np.linalg.norm(hs_np[t] - h0_np)) for t in range(1, max_p + 1)]
            snorms = [float(np.linalg.norm(hs_np[t] - hs_np[t - 1])) for t in range(1, max_p + 1)]

            for p in range(1, max_p + 1):
                lin_sum = lin_sum + vj
                if p in psi_by_p:
                    err = float(np.linalg.norm(hs_np[p] - lin_sum))
                    psi_by_p[p].append(err / (dh0_nrm + eps))
                if p < max_p:
                    vj = J_i @ vj

            bulge_8.append(max(disps) / (disps[-1] + eps))
            step_contract_8.append(snorms[-1] / (snorms[0] + eps))

    # 3. Certified Schur-Kreiss Early-Exit Audit driven by real dev clause embeddings
    with torch.no_grad():
        # Construct driving vectors B_drives [N_ee, S] from real dev clauses (mean over 4 segments -> 4 registers)
        n_ee = min(144, dev_tokens_sample.shape[0])
        c_ee = ctx_all[:n_ee].cpu().numpy().astype(np.float64)  # [N_ee, 32, d]
        B_drives = np.concatenate(
            [c_ee[:, 0:8, :].mean(axis=1), c_ee[:, 8:16, :].mean(axis=1), c_ee[:, 16:24, :].mean(axis=1), c_ee[:, 24:32, :].mean(axis=1)],
            axis=1,
        )  # [N_ee, S]
        # Readout contrast vector on final L4 register: w_class0 - w_class1
        r_vec = np.zeros(s, dtype=np.float64)
        w_oh = model.out_head.weight.detach().cpu().numpy().astype(np.float64)  # [4, d]
        r_vec[3 * cfg.d_model : 4 * cfg.d_model] = w_oh[0] - w_oh[1]
        if np.linalg.norm(r_vec) < 1e-8:
            r_vec[3 * cfg.d_model] = 1.0
        r_vec = r_vec / np.linalg.norm(r_vec)
        # Full learned level-k transition operator T_outer = decay*I + M_outer
        # (preserving exact learned Schur shear U while bounding spectral radius <= 0.88)
        M_outer = ops[outer_k].detach().cpu().numpy().astype(np.float64)
        T_outer = cfg.state_decay * np.eye(s, dtype=np.float64) + M_outer

    early_exit_res = evaluate_schur_kreiss_early_exit(T_outer, B_drives, r_vec, horizon=16, rho_cap=0.88)

    return {
        "per_level_operators": per_level_ops,
        "mean_operator_henrici_delta_f": round6(float(np.mean([x["henrici_delta_f"] for x in per_level_ops]))),
        "mean_operator_commutator_fro": round6(float(np.mean([x["commutator_fro"] for x in per_level_ops]))),
        "mean_gate_neg_channel_frac": round6(float(np.mean([x["gate_neg_channel_frac"] for x in per_level_ops]))),
        "mean_gate_std": round6(float(np.mean([x["gate_std"] for x in per_level_ops]))),
        "composed_cycle_operator": {k: v for k, v in sm_comp.items() if k != "pow_norms"},
        "live_outer_jacobian": {
            "n_probe_states": n_probe,
            "mean_rho": round6(float(np.mean(jac_rhos))),
            "mean_op_norm": round6(float(np.mean(jac_ops))),
            "mean_henrici_delta_f": round6(float(np.mean(jac_henricis))),
            "mean_rel_schur_shear": round6(float(np.mean(jac_etas))),
            "mean_kreiss_peak_12": round6(float(np.mean(jac_kreiss))),
            "mean_overshoot_ratio_12": round6(float(np.mean(jac_overs))),
        },
        "discrete_p_curvature": {
            f"psi_{p}_mean": round6(float(np.mean(psi_by_p[p]))) for p in p_steps
        }
        | {
            "orbit_bulge_8_mean": round6(float(np.mean(bulge_8))),
            "step_contraction_8_mean": round6(float(np.mean(step_contract_8))),
        },
        "schur_kreiss_early_exit": early_exit_res,
    }


# =============================================================================
# 3. Independent-Root Statistics, MAM-02 3D Frontier & EvalMath Preflight
# =============================================================================

def exact_two_sided_sign_p(diffs: Sequence[float], tol: float = 1e-12) -> tuple[int, int, int, float]:
    wins = sum(1 for d in diffs if d > tol)
    losses = sum(1 for d in diffs if d < -tol)
    ties = len(diffs) - wins - losses
    n = wins + losses
    if n == 0:
        return wins, ties, losses, 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, j) for j in range(k + 1)) / (2.0 ** n)
    return wins, ties, losses, float(min(1.0, 2.0 * tail))


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p_values[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(p_values[idx]) * (m - rank))
        running = max(running, val)
        adj[idx] = running
    return adj


def bootstrap_mean_ci(values: Sequence[float], n_boot: int = 10000, seed: int = 1409001) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    n = arr.shape[0]
    if n == 0:
        return 0.0, 0.0
    if n == 1:
        return float(arr[0]), float(arr[0])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def summarize_paired_contrast(
    name: str,
    treatment_per_root: Sequence[float],
    control_per_root: Sequence[float],
    *,
    treatment_per_seed: Sequence[float] | None = None,
    control_per_seed: Sequence[float] | None = None,
    n_boot: int = 10000,
    seed: int = 1409001,
) -> dict[str, Any]:
    diffs = [float(a - b) for a, b in zip(treatment_per_root, control_per_root, strict=True)]
    wins, ties, losses, sign_p = exact_two_sided_sign_p(diffs)
    ci_lo, ci_hi = bootstrap_mean_ci(diffs, n_boot=n_boot, seed=seed)
    out: dict[str, Any] = {
        "contrast": name,
        "n_roots": len(diffs),
        "treatment_mean": round6(float(np.mean(treatment_per_root))),
        "control_mean": round6(float(np.mean(control_per_root))),
        "mean_diff": round6(float(np.mean(diffs))),
        "world_bootstrap_95_ci": [round6(ci_lo), round6(ci_hi)],
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "two_sided_sign_p": float(sign_p),
    }
    if treatment_per_seed is not None and control_per_seed is not None:
        sdiffs = [round6(float(a - b)) for a, b in zip(treatment_per_seed, control_per_seed, strict=True)]
        out["per_seed_diffs"] = sdiffs
    return out


def simultaneous_paired_diff_intervals(
    y_mat: np.ndarray,
    x_mat: np.ndarray,
    *,
    alpha: float = 0.05,
    n_boot: int = 10000,
    seed: int = 1409001,
) -> dict[str, Any]:
    diffs = np.asarray(y_mat, dtype=np.float64) - np.asarray(x_mat, dtype=np.float64)
    n, k = diffs.shape
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs[idx].mean(axis=1)
    q_lo = alpha / (2.0 * k)
    q_hi = 1.0 - q_lo
    los = np.quantile(boot_means, q_lo, axis=0)
    his = np.quantile(boot_means, q_hi, axis=0)
    means = diffs.mean(axis=0)
    tol = 1e-12
    if bool(np.all(los >= -tol) and np.any(los > tol)):
        status = "CERTIFIED_DOMINATES"
    elif bool(np.any(his < -tol)):
        status = "CANNOT_DOMINATE"
    else:
        status = "UNRESOLVED"
    return {
        "n_roots": int(n),
        "mean_diff": [round6(v) for v in means],
        "simultaneous_ci_low": [round6(v) for v in los],
        "simultaneous_ci_high": [round6(v) for v in his],
        "dominance_status": status,
    }


def analyze_mam02_frontier(
    candidates: dict[str, np.ndarray],  # arm -> [N_roots, 3]: (Quad Exact, Assurance, -CPU ms/quad)
    *,
    coord_names: tuple[str, str, str] = ("quad_exact_utility", "assurance", "neg_cpu_ms_per_quad"),
    alpha: float = 0.05,
    n_boot: int = 10000,
    seed: int = 1409001,
) -> dict[str, Any]:
    names = sorted(candidates.keys())
    mats = {m: np.asarray(candidates[m], dtype=np.float64) for m in names}
    means = {m: mats[m].mean(axis=0) for m in names}

    def _pdom(a: str, b: str, tol: float = 1e-12) -> bool:
        va, vb = means[a], means[b]
        return bool(np.all(va >= vb - tol) and np.any(va > vb + tol))

    point_front = [m for m in names if not any(_pdom(o, m) for o in names if o != m)]
    pairwise: dict[str, dict[str, Any]] = {}
    pidx = 0
    for y in names:
        for x in names:
            if y == x:
                continue
            pidx += 1
            pairwise[f"{y}__vs__{x}"] = simultaneous_paired_diff_intervals(
                mats[y], mats[x], alpha=alpha, n_boot=n_boot, seed=seed + pidx * 13
            )

    cert_dom_by: dict[str, list[str]] = {m: [] for m in names}
    for m in names:
        for o in names:
            if o != m and pairwise[f"{o}__vs__{m}"]["dominance_status"] == "CERTIFIED_DOMINATES":
                cert_dom_by[m].append(o)

    cert_front = [m for m in names if not cert_dom_by[m]]
    summary = {
        m: {
            "mean_F": {coord_names[j]: round6(means[m][j]) for j in range(3)},
            "point_nondominated": m in point_front,
            "certified_nondominated": m in cert_front,
            "certified_dominated_by": cert_dom_by[m],
        }
        for m in names
    }
    return {
        "schema": "nth_nest_wire20_01.mam02_frontier.v1",
        "coord_names": list(coord_names),
        "alpha_simultaneous": alpha,
        "point_global_frontier": point_front,
        "certified_global_frontier": cert_front,
        "candidates": summary,
    }


def _to_rational_str(x: float, denom_limit: int = 1000000) -> str:
    clamped = max(-1.0, min(1.0, float(x)))
    f = Fraction(clamped).limit_denominator(denom_limit)
    return f"{f.numerator}/{f.denominator}" if f.denominator != 1 else str(f.numerator)


def locate_unmodified_evalmath_preflight() -> Path:
    """Locate the read-only unmodified EvalMath `preflight.py` script and verify its exact SHA-256."""
    env_override = os.environ.get("EVALMATH_PREFLIGHT_PATH")
    candidates: list[Path] = []
    if env_override:
        candidates.append(Path(env_override))
    # Relative search up to scratch parent without hardcoding any local user path string
    here = Path(__file__).resolve()
    for anc in here.parents:
        cand = anc / "EvalMath-confirmation-split" / "skills" / "evalmath-mechinterp-power" / "scripts" / "preflight.py"
        if cand.exists():
            candidates.append(cand)
            break
    for c in candidates:
        if c.exists():
            sha = hashlib.sha256(c.read_bytes()).hexdigest()
            assert sha == PINNED_EVALMATH_PREFLIGHT_SHA256, (
                f"EvalMath preflight.py SHA-256 mismatch: {sha} != {PINNED_EVALMATH_PREFLIGHT_SHA256}"
            )
            return c
    raise FileNotFoundError("Could not locate unmodified EvalMath preflight.py")


def run_unmodified_evalmath_preflight(
    experiment_id: str,
    independent_unit: str,
    unit_ids: Sequence[str],
    paired_effects: Sequence[float],
    sham_pairs: Sequence[Sequence[float]],
    *,
    out_dir: Path,
    slug: str,
    scientific_min_effect: str = "0.05",
    target_effect: str = "0.10",
    measurement_resolution: str = "0.005",
    planned_comparisons: int = 6,
    confirm_units_planned: int = 144,
) -> dict[str, Any]:
    """Invoke unmodified EvalMath `preflight.py --report --strict` as a read-only subprocess."""
    preflight_script = locate_unmodified_evalmath_preflight()
    out_dir.mkdir(parents=True, exist_ok=True)
    pilot_rows = [
        {
            "unit_id": uid,
            "paired_effect": _to_rational_str(eff),
            "sham_effects": [_to_rational_str(z) for z in shams],
        }
        for uid, eff, shams in zip(unit_ids, paired_effects, sham_pairs, strict=True)
    ]
    spec = {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "independent_unit": independent_unit,
        "pilot_from_development_only": True,
        "heldout_sealed": True,
        "units_independent": True,
        "alpha": "0.05",
        "scientific_min_effect": scientific_min_effect,
        "target_effect": target_effect,
        "measurement_resolution": measurement_resolution,
        "sham_quantile": "0.95",
        "sham_confidence": "0.95",
        "planned_comparisons": planned_comparisons,
        "confirm_units_planned": confirm_units_planned,
        "pilot": pilot_rows,
    }
    pilot_path = out_dir / f"{slug}_pilot.json"
    report_path = out_dir / f"{slug}_preflight.json"
    pilot_path.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")

    proc = subprocess.run(
        [
            sys.executable,
            str(preflight_script),
            "--pilot",
            str(pilot_path),
            "--strict",
            "--report",
            "--out",
            str(report_path),
        ],
        capture_output=True,
        text=True,
    )
    raw = report_path.read_text(encoding="utf-8")
    report_path.write_text(raw.replace("\r\n", "\n"), encoding="utf-8", newline="\n")
    rep = json.loads(raw)
    return {
        "pilot_file": pilot_path.name,
        "preflight_file": report_path.name,
        "preflight_script_sha256": PINNED_EVALMATH_PREFLIGHT_SHA256,
        "preflight_script_git_blob": PINNED_EVALMATH_PREFLIGHT_GIT_BLOB,
        "strict_exit_code": int(proc.returncode),
        "verdict": rep.get("verdict"),
        "pilot_observation": rep.get("pilot_observation"),
        "statistical_gate": rep.get("statistical_gate"),
        "compute_allocation_verdict": rep.get("compute_allocation_verdict"),
        "mean_pilot_effect": rep.get("mean_pilot_effect"),
        "pilot_world_sigma": rep.get("pilot_world_sigma"),
        "observed_worst_sham": rep.get("observed_worst_sham"),
        "upper_sham_quantile": rep.get("upper_sham_quantile"),
        "mechanistic_variation_floor": rep.get("mechanistic_variation_floor"),
        "target_effect": rep.get("target_effect"),
        "approx_worlds_for_80pct_power": rep.get("approx_worlds_for_80pct_power"),
        "reasons": rep.get("reasons"),
        "confirmation_authorized": rep.get("confirmation_authorized"),
    }


def assert_hygiene_no_local_paths(text: str) -> None:
    """Assert zero Windows/Unix local absolute paths or secrets leak into committed files."""
    forbidden = [
        r"(?<![A-Za-z0-9_])[A-Za-z]:\\",
        r"(?<![A-Za-z0-9_])[A-Za-z]:/",
        r"Users[/\\][A-Za-z0-9._-]+[/\\]",
        r"(^|[\s\"'])/home/",
        r"hf_[A-Za-z0-9]{20,}",
        r"ghp_[A-Za-z0-9]{20,}",
    ]
    for pat in forbidden:
        m = re.search(pat, text)
        assert m is None, f"Hygiene violation: pattern {pat!r} matched {m.group(0)!r}"
