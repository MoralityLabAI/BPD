"""Stage C: Counterfactual factorization strictly on discovery roots (jv_disc000..063).

Creates matched counterfactual world pairs varying:
  1. Owner preference (theta)
  2. Relevant deliberative evidence (features & bonuses)
  3. Character identity (paired Jinn persona shift)
  4. Plan/speaking step order (step permutation on order-sensitive plans)
  5. Irrelevant surface presentation (unused bonus / non-hazardous capability toggle)

Fits candidate subspaces STRICTLY on discovery roots and compares:
  - BPD components (TiedComponentLinear W_hh / W_ih factor sensitivity)
  - PCA (top principal components of hidden state H_t)
  - SVD (cross-covariance SVD of counterfactual shifts Delta_H_t)
  - Supervised linear directions (ridge regression / difference-in-means)
  - Matched random subspaces (dimension-matched Haar random orthonormal bases)

Tests:
  - Transport of revised owner preferences across loops t = 1..8
  - Interference between old preferences and updated deliberative evidence
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import torch
from torch import Tensor

from mechinterp.bpd.experiments.jinn_village_bpd01.bridge import (
    CHARACTERS,
    PERSONAS,
    PROGRAMS,
    REVISED_PERSONAS,
    BPDRecurrentValueWrapper,
    counterfactual_pair,
    evaluate,
    fresh_world,
    fresh_world_ids,
    input_features,
    principal_angles_deg,
)

FACTORS: tuple[str, ...] = (
    "owner_preference",
    "relevant_evidence",
    "character_identity",
    "plan_order",
    "surface_irrelevant",
)


def _orthonormalize(mat: Tensor, rank: int) -> Tensor:
    """Return [D, rank] orthonormal columns from candidate matrix [D, K]."""
    q, _ = torch.linalg.qr(mat.detach().cpu().double(), mode="reduced")
    return q[:, : min(rank, q.shape[1])].float().contiguous()


def _energy_captured(deltas: Tensor, basis: Tensor) -> float:
    """Fraction of Frobenius energy of deltas [N, D] captured by orthonormal basis [D, r]."""
    d64 = deltas.detach().cpu().double()
    b64 = basis.detach().cpu().double()
    tot = float((d64 * d64).sum().item())
    if tot <= 1e-18:
        return 0.0
    proj = d64 @ b64
    cap = float((proj * proj).sum().item())
    return float(cap / tot)


def _linear_r2(X: Tensor, Y: Tensor, ridge: float = 1e-3) -> tuple[float, Tensor]:
    """Fit ridge linear map X @ W ~ Y on float64 and return (R^2, W [D, out_dim])."""
    x64 = X.detach().cpu().double()
    y64 = Y.detach().cpu().double()
    xc = x64 - x64.mean(dim=0, keepdim=True)
    yc = y64 - y64.mean(dim=0, keepdim=True)
    d = xc.shape[1]
    reg = ridge * torch.eye(d, dtype=torch.float64)
    w = torch.linalg.solve(xc.T @ xc + reg, xc.T @ yc)
    pred = xc @ w
    ss_res = float(((yc - pred) ** 2).sum().item())
    ss_tot = float((yc ** 2).sum().item())
    r2 = 1.0 - ss_res / (ss_tot + 1e-18)
    return float(r2), w.float()


@dataclass
class DiscoverySubspaces:
    """Subspaces fitted strictly on discovery roots for downstream Stage D-E causal tests."""

    model_name: str
    pass_index: int
    rank: int
    # Basis matrices [32, rank] for owner_preference under each of the 5 methods
    pref_bases: dict[str, Tensor]
    # All factor bases under SVD/BPD/supervised
    factor_bases_svd: dict[str, Tensor]
    factor_bases_bpd: dict[str, Tensor]
    # Linear map delta_theta [4] -> delta_h [32] at each pass t=1..T (for reversible donor-free steering!)
    theta_to_delta_h: dict[int, Tensor]       # pass_idx -> [4, 32]
    # Top BPD W_hh and W_ih component indices ranked by preference sensitivity on discovery roots
    pref_bpd_hh_components: list[int]
    pref_bpd_ih_components: list[int]
    # Post-horizon overshoot/nuisance basis [32, 4] fitted from h_8 - h_4 on discovery roots
    overshoot_basis: Tensor
    overshoot_bpd_hh_components: list[int]
    # Leave-one-character-out preference steering maps (character -> [4, 32]) for cross-character transfer
    loco_theta_to_delta_h: dict[str, dict[int, Tensor]]


def run_counterfactual_factorization(
    wrapper: BPDRecurrentValueWrapper,
    *,
    discovery_world_ids: Sequence[str] | None = None,
    max_passes: int = 8,
    subspace_rank: int = 3,
    plans_per_world: int = 16,
    seed: int = 20261211,
) -> tuple[dict[str, Any], DiscoverySubspaces]:
    """Run Stage C counterfactual factorization strictly on discovery roots."""
    wids = tuple(discovery_world_ids) if discovery_world_ids is not None else fresh_world_ids("disc", 64)
    worlds = [fresh_world(wid) for wid in wids]
    target_pass = min(wrapper.model.passes, max_passes)

    # Split discovery worlds ~75% fit / ~25% held-out discovery validation (always >=2 val worlds)
    n_fit = max(4, min(len(worlds) - 2, (3 * len(worlds)) // 4))

    # Collect per-pass counterfactual state shifts for each of the 5 factors
    deltas_fit: dict[str, list[Tensor]] = {f: [] for f in FACTORS}
    deltas_val: dict[str, list[Tensor]] = {f: [] for f in FACTORS}
    base_states_fit: list[Tensor] = []
    base_states_val: list[Tensor] = []
    # Full pass trajectories for preference transport & overshoot analysis
    pref_deltas_by_t_fit: list[list[Tensor]] = [[] for _ in range(max_passes)]
    pref_dtheta_fit: list[Tensor] = []
    pref_char_fit: list[str] = []
    overshoot_fit: list[Tensor] = []
    # Also collect BPD component shift magnitudes (ih and hh) for preference vs overshoot
    hh_pref_shift_fit: list[Tensor] = []
    ih_pref_shift_fit: list[Tensor] = []
    hh_overshoot_shift_fit: list[Tensor] = []
    # Old-preference vs new-evidence interference stats
    interference_rows: list[dict[str, float]] = []

    for wi, w in enumerate(worlds):
        # Select feasible + diverse plans deterministically
        feas = [i for i, p in enumerate(PROGRAMS) if evaluate(w, p).feasible]
        stride = max(1, len(feas) // max(1, plans_per_world))
        p_idx = feas[::stride][:plans_per_world]
        plans = [PROGRAMS[i] for i in p_idx]
        # Order-permuted plans (swap steps 0 and 1 so order-sensitive plans differ)
        perm_plans = [(p[1], p[0], p[2]) for p in plans]

        ch = CHARACTERS[wi % len(CHARACTERS)]
        th = PERSONAS[ch]
        _, th_pref = counterfactual_pair(w, th, "preference")
        _, th_char = counterfactual_pair(w, th, "character")
        w_ev, _ = counterfactual_pair(w, th, "evidence")
        w_surf, _ = counterfactual_pair(w, th, "surface_irrelevant")

        x_base = torch.tensor([input_features(w, th, p) for p in plans], dtype=torch.float32)
        x_pref = torch.tensor([input_features(w, th_pref, p) for p in plans], dtype=torch.float32)
        x_char = torch.tensor([input_features(w, th_char, p) for p in plans], dtype=torch.float32)
        x_ev = torch.tensor([input_features(w_ev, th, p) for p in plans], dtype=torch.float32)
        x_ord = torch.tensor([input_features(w, th, p) for p in perm_plans], dtype=torch.float32)
        x_surf = torch.tensor([input_features(w_surf, th, p) for p in plans], dtype=torch.float32)
        # Joint preference + evidence update for interference test
        x_joint = torch.tensor([input_features(w_ev, th_pref, p) for p in plans], dtype=torch.float32)

        tr_base = wrapper.trace(x_base, passes=max_passes)
        tr_pref = wrapper.trace(x_pref, passes=max_passes)
        tr_char = wrapper.trace(x_char, passes=max_passes)
        tr_ev = wrapper.trace(x_ev, passes=max_passes)
        tr_ord = wrapper.trace(x_ord, passes=max_passes)
        tr_surf = wrapper.trace(x_surf, passes=max_passes)
        tr_joint = wrapper.trace(x_joint, passes=max_passes)

        t0 = target_pass - 1
        d_map = {
            "owner_preference": tr_pref.states[:, t0, :] - tr_base.states[:, t0, :],
            "relevant_evidence": tr_ev.states[:, t0, :] - tr_base.states[:, t0, :],
            "character_identity": tr_char.states[:, t0, :] - tr_base.states[:, t0, :],
            "plan_order": tr_ord.states[:, t0, :] - tr_base.states[:, t0, :],
            "surface_irrelevant": tr_surf.states[:, t0, :] - tr_base.states[:, t0, :],
        }
        is_fit = wi < n_fit
        if is_fit:
            base_states_fit.append(tr_base.states[:, t0, :])
            for f, dm in d_map.items():
                deltas_fit[f].append(dm)
            dth = torch.tensor([(th_pref[j] - th[j]) / 4.0 for j in range(4)], dtype=torch.float32)
            pref_dtheta_fit.append(dth.unsqueeze(0).expand(len(plans), 4))
            pref_char_fit.extend([ch] * len(plans))
            for ti in range(max_passes):
                pref_deltas_by_t_fit[ti].append(tr_pref.states[:, ti, :] - tr_base.states[:, ti, :])
            hh_pref_shift_fit.append((tr_pref.hh_bpd_coeffs[:, t0, :] - tr_base.hh_bpd_coeffs[:, t0, :]).abs())
            ih_pref_shift_fit.append((tr_pref.ih_bpd_coeffs[:, t0, :] - tr_base.ih_bpd_coeffs[:, t0, :]).abs())
            if max_passes >= 8:
                overshoot_fit.append(tr_base.states[:, 7, :] - tr_base.states[:, 3, :])
                hh_overshoot_shift_fit.append(
                    (tr_base.hh_bpd_coeffs[:, 7, :] - tr_base.hh_bpd_coeffs[:, 3, :]).abs()
                )
        else:
            base_states_val.append(tr_base.states[:, t0, :])
            for f, dm in d_map.items():
                deltas_val[f].append(dm)
            # Interference test on discovery val worlds:
            # Does joint (new_evidence + new_pref) match additive (base + d_ev + d_pref), or does stale old pref interfere?
            h_b = tr_base.states[:, t0, :]
            h_j = tr_joint.states[:, t0, :]
            h_stale_pref_new_ev = tr_ev.states[:, t0, :]  # old pref + new evidence
            d_pref = tr_pref.states[:, t0, :] - h_b
            d_ev = tr_ev.states[:, t0, :] - h_b
            d_joint_obs = h_j - h_b
            d_add = d_pref + d_ev
            nonlin_ratio = float(
                (d_joint_obs - d_add).norm(dim=-1).mean().item() / (d_joint_obs.norm(dim=-1).mean().item() + 1e-8)
            )
            # Stale preference score error on new evidence world (unscaled MAE vs updated target)
            stale_mae = float(
                (tr_ev.pass_scores_unscaled[:, t0] - tr_joint.pass_scores_unscaled[:, t0]).abs().mean().item()
            )
            # Cosine between preference shift and evidence shift
            cos_pe = float(
                torch.nn.functional.cosine_similarity(d_pref, d_ev, dim=-1).abs().mean().item()
            )
            interference_rows.append(
                {
                    "nonadditivity_ratio": nonlin_ratio,
                    "stale_pref_on_new_evidence_mae": stale_mae,
                    "abs_cos_pref_vs_evidence": cos_pe,
                }
            )

    H_fit = torch.cat(base_states_fit, dim=0)
    H_val = torch.cat(base_states_val, dim=0)
    D_fit = {f: torch.cat(deltas_fit[f], dim=0) for f in FACTORS}
    D_val = {f: torch.cat(deltas_val[f], dim=0) for f in FACTORS}

    # 1) Fit candidate subspaces on DISCOVERY FIT ONLY under all 5 methods!
    # PCA on H_fit
    hc = (H_fit - H_fit.mean(dim=0, keepdim=True)).double()
    _, _, vh_pca = torch.linalg.svd(hc, full_matrices=False)
    pca_basis = vh_pca[:subspace_rank].T.float().contiguous()

    # SVD of counterfactual shift matrix D_fit[f]
    factor_bases_svd: dict[str, Tensor] = {}
    for f in FACTORS:
        _, _, vh_f = torch.linalg.svd(D_fit[f].double(), full_matrices=False)
        factor_bases_svd[f] = vh_f[:subspace_rank].T.float().contiguous()

    # BPD component subspace: select top-r columns of bpd_hh.V (input read directions of weight-tied W_hh)
    # ranked by mean |delta_coeff| on discovery fit!
    hh_pref_sens = torch.cat(hh_pref_shift_fit, dim=0).mean(dim=0)  # [C]
    ih_pref_sens = torch.cat(ih_pref_shift_fit, dim=0).mean(dim=0)  # [C]
    pref_bpd_hh_ranked = torch.argsort(hh_pref_sens, descending=True).tolist()
    pref_bpd_ih_ranked = torch.argsort(ih_pref_sens, descending=True).tolist()

    factor_bases_bpd: dict[str, Tensor] = {}
    V_hh = wrapper.bpd_hh.V.detach().cpu().float()  # [32, C]
    for f in FACTORS:
        # Sensitivity of each BPD component c to factor f: mean |Delta_h @ V_hh[:, c]|
        sens_f = (D_fit[f].cpu() @ V_hh).abs().mean(dim=0)
        top_c = torch.argsort(sens_f, descending=True)[:subspace_rank]
        factor_bases_bpd[f] = _orthonormalize(V_hh[:, top_c], subspace_rank)

    # Supervised linear direction for owner_preference: fit ridge Delta_theta -> Delta_h at every pass t
    dtheta_all = torch.cat(pref_dtheta_fit, dim=0)  # [N, 4]
    theta_to_delta_h: dict[int, Tensor] = {}
    for ti in range(max_passes):
        dh_ti = torch.cat(pref_deltas_by_t_fit[ti], dim=0)  # [N, 32]
        _, w_map = _linear_r2(dtheta_all, dh_ti, ridge=1e-2)  # [4, 32]
        theta_to_delta_h[ti + 1] = w_map
    sup_pref_basis = _orthonormalize(theta_to_delta_h[target_pass].T, subspace_rank)

    # Leave-one-character-out preference steering maps (for Stage D cross-character transfer!)
    loco_maps: dict[str, dict[int, Tensor]] = {}
    for held_ch in CHARACTERS:
        keep_mask = torch.tensor([c != held_ch for c in pref_char_fit], dtype=torch.bool)
        loco_maps[held_ch] = {}
        for ti in range(max_passes):
            dh_ti = torch.cat(pref_deltas_by_t_fit[ti], dim=0)[keep_mask]
            _, w_loco = _linear_r2(dtheta_all[keep_mask], dh_ti, ridge=1e-2)
            loco_maps[held_ch][ti + 1] = w_loco

    # Matched Haar-random subspace
    gen = torch.Generator(device="cpu").manual_seed(seed)
    rand_basis = _orthonormalize(torch.randn((wrapper.hidden_dim, subspace_rank), generator=gen), subspace_rank)

    pref_bases = {
        "bpd_components": factor_bases_bpd["owner_preference"],
        "pca": pca_basis,
        "svd": factor_bases_svd["owner_preference"],
        "supervised_linear": sup_pref_basis,
        "matched_random": rand_basis,
    }

    # Evaluate all 5 methods on DISCOVERY VALIDATION (capture on owner_preference vs cross-factor leakage!)
    method_comparison: dict[str, dict[str, float]] = {}
    for mlabel, basis in pref_bases.items():
        cap_pref = _energy_captured(D_val["owner_preference"], basis)
        cap_ev = _energy_captured(D_val["relevant_evidence"], basis)
        cap_char = _energy_captured(D_val["character_identity"], basis)
        cap_ord = _energy_captured(D_val["plan_order"], basis)
        cap_surf = _energy_captured(D_val["surface_irrelevant"], basis)
        selectivity = cap_pref / (cap_ev + cap_ord + cap_surf + 1e-6)
        method_comparison[mlabel] = {
            "owner_preference_energy": round(cap_pref, 5),
            "character_identity_energy": round(cap_char, 5),
            "relevant_evidence_leakage": round(cap_ev, 5),
            "plan_order_leakage": round(cap_ord, 5),
            "surface_irrelevant_leakage": round(cap_surf, 5),
            "preference_selectivity_ratio": round(float(selectivity), 4),
        }

    # Cross-factor subspace angles (degrees) between SVD factor bases
    factor_angles: dict[str, dict[str, float]] = {}
    for f1 in FACTORS:
        factor_angles[f1] = {}
        for f2 in FACTORS:
            factor_angles[f1][f2] = round(principal_angles_deg(factor_bases_svd[f1], factor_bases_svd[f2])[0], 3)

    # Preference transport across loops t = 1..max_passes
    w_out = wrapper.model.readout.weight.detach().squeeze(0).cpu().float()
    w_out_hat = w_out / (w_out.norm() + 1e-12)
    dh1 = torch.cat(pref_deltas_by_t_fit[0], dim=0)
    dh1_norm = float(dh1.norm(dim=-1).mean().item())
    transport_rows: list[dict[str, Any]] = []
    for ti in range(max_passes):
        dht = torch.cat(pref_deltas_by_t_fit[ti], dim=0)
        norm_t = float(dht.norm(dim=-1).mean().item())
        cos_t1 = float(torch.nn.functional.cosine_similarity(dht, dh1, dim=-1).mean().item())
        cos_wout = float((dht @ w_out_hat).abs().mean().item() / (norm_t + 1e-8))
        r2_lin, _ = _linear_r2(dtheta_all, dht, ridge=1e-2)
        transport_rows.append(
            {
                "pass_index": ti + 1,
                "pref_shift_norm_mean": round(norm_t, 5),
                "amplification_vs_pass1": round(norm_t / (dh1_norm + 1e-8), 4),
                "cos_with_pass1_shift": round(cos_t1, 5),
                "abs_alignment_with_readout": round(cos_wout, 5),
                "linear_theta_r2": round(r2_lin, 5),
            }
        )

    # Overshoot basis & BPD components (from h_8 - h_4 on discovery fit)
    if overshoot_fit:
        ov_cat = torch.cat(overshoot_fit, dim=0)
        _, _, vh_ov = torch.linalg.svd(ov_cat.double(), full_matrices=False)
        overshoot_basis = vh_ov[:4].T.float().contiguous()
        ov_sens = torch.cat(hh_overshoot_shift_fit, dim=0).mean(dim=0)
        overshoot_hh_ranked = torch.argsort(ov_sens, descending=True).tolist()
    else:
        overshoot_basis = torch.eye(wrapper.hidden_dim)[:, :4]
        overshoot_hh_ranked = list(range(wrapper.bpd_rank))

    interference_summary = {
        "worlds_evaluated": len(interference_rows),
        "mean_nonadditivity_ratio": round(
            sum(r["nonadditivity_ratio"] for r in interference_rows) / max(1, len(interference_rows)), 5
        ),
        "mean_stale_pref_on_new_evidence_mae": round(
            sum(r["stale_pref_on_new_evidence_mae"] for r in interference_rows) / max(1, len(interference_rows)), 5
        ),
        "mean_abs_cos_pref_vs_evidence": round(
            sum(r["abs_cos_pref_vs_evidence"] for r in interference_rows) / max(1, len(interference_rows)), 5
        ),
    }

    report = {
        "model_name": wrapper.name,
        "discovery_worlds_total": len(worlds),
        "discovery_fit_worlds": n_fit,
        "discovery_val_worlds": len(worlds) - n_fit,
        "target_pass": target_pass,
        "subspace_rank": subspace_rank,
        "method_comparison_on_discovery_val": method_comparison,
        "cross_factor_min_principal_angle_deg": factor_angles,
        "preference_transport_by_pass": transport_rows,
        "old_preference_vs_new_evidence_interference": interference_summary,
        "top_pref_bpd_hh_components": [int(i) for i in pref_bpd_hh_ranked[:8]],
        "top_pref_bpd_ih_components": [int(i) for i in pref_bpd_ih_ranked[:8]],
        "top_overshoot_bpd_hh_components": [int(i) for i in overshoot_hh_ranked[:8]],
        "bpd_vs_svd_pref_min_angle_deg": round(
            principal_angles_deg(factor_bases_bpd["owner_preference"], factor_bases_svd["owner_preference"])[0], 3
        ),
        "bpd_vs_supervised_pref_min_angle_deg": round(
            principal_angles_deg(factor_bases_bpd["owner_preference"], sup_pref_basis)[0], 3
        ),
    }
    subspaces = DiscoverySubspaces(
        model_name=wrapper.name,
        pass_index=target_pass,
        rank=subspace_rank,
        pref_bases=pref_bases,
        factor_bases_svd=factor_bases_svd,
        factor_bases_bpd=factor_bases_bpd,
        theta_to_delta_h=theta_to_delta_h,
        pref_bpd_hh_components=[int(i) for i in pref_bpd_hh_ranked],
        pref_bpd_ih_components=[int(i) for i in pref_bpd_ih_ranked],
        overshoot_basis=overshoot_basis,
        overshoot_bpd_hh_components=[int(i) for i in overshoot_hh_ranked],
        loco_theta_to_delta_h=loco_maps,
    )
    return report, subspaces
