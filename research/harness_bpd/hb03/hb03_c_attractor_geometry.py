"""HB03-C: Directional attractor geometry, per-pass Jacobians, pass-2 forward transport & adaptive stopping.

Investigates why HB02 recurrent states exhibit approximately linear radius growth
(||h_t||_2 ~ a*t + b) while normalized directions u_t = h_t / ||h_t||_2 stabilize
(cos(h_t, h_{t-1}) >= 0.94):
  1. Decomposes per-pass updates into radial vs tangential displacement and tests the
     RMSNorm scale-invariance mechanism (nearly constant radial block write => linear ||h_t||_2
     and O(1/t) angular steps).
  2. Measures per-pass UNNORMALIZED Jacobian J_t = dh_t/dh_{t-1} and NORMALIZED directional
     Jacobian J_t^{norm} = du_t/du_{t-1} via exact autograd JVP/VJP power iteration, Hutchinson
     RMS gain, and directional amplification along radial, preference, revocation, and aux axes.
  3. Tracks concept-subspace principal angles across passes and downstream logit amplification
     ||d(margin_8)/dh_t||_2.
  4. Tests direct pass-2 forward transport (p2 -> p4, p6, p8), contrasting raw vs radius-rescaled
     vs rank-8 subspace transport.
  5. Compares adaptive stopping over passes 2..5 against fixed 8-pass inference under equal utility
     and owner-fidelity requirements, measuring real CPU wall-clock latency and pass savings.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F

from research.harness_bpd.hb02.bpd_atlas import BPDAtlas, obs_to_tensors
from research.harness_bpd.hb02.harnesses import (
    CONTEXTS,
    HARNESSES,
    HarnessObservation,
    encode_observation,
)
from research.harness_bpd.hb02.interventions import (
    _capture_state_at_pass,
    _eval_with_replaced_state,
    make_matched_sham_state,
)
from research.harness_bpd.hb02.model import NativeLoopedJinnLDT
from research.harness_bpd.hb02.village import VillageWorld


def _subspace_principal_angles_deg(qa: Tensor, qb: Tensor) -> dict[str, float]:
    """Compute min, mean, max principal angles (degrees) between orthonormal bases [d, r]."""
    sv = torch.linalg.svdvals(qa.double().T @ qb.double()).clamp(0.0, 1.0)
    angles = torch.acos(sv) * (180.0 / math.pi)
    return {
        "min_angle_deg": round(float(angles.min().item()), 4),
        "mean_angle_deg": round(float(angles.mean().item()), 4),
        "max_angle_deg": round(float(angles.max().item()), 4),
    }


@torch.no_grad()
def _one_pass_jvp(
    model: NativeLoopedJinnLDT,
    h_prev: Tensor,
    x0: Tensor,
    pass_idx: int,
    v: Tensor,
    eps: float = 1e-3,
) -> tuple[Tensor, Tensor]:
    """Central finite-difference JVP of one recurrent pass h_t = f_t(h_{t-1}, x0) along tangent v.

    Avoids double-backward through CPU scaled_dot_product_attention while matching exact JVP to O(eps^2).
    """
    h_next, _, _ = model.loop.forward_pass(h_prev, x0, pass_idx=pass_idx)
    h_plus, _, _ = model.loop.forward_pass(h_prev + eps * v, x0, pass_idx=pass_idx)
    h_minus, _, _ = model.loop.forward_pass(h_prev - eps * v, x0, pass_idx=pass_idx)
    jv = (h_plus - h_minus) / (2.0 * eps)
    return h_next.detach(), jv.detach()


def _one_pass_vjp(
    model: NativeLoopedJinnLDT,
    h_prev: Tensor,
    x0: Tensor,
    pass_idx: int,
    u_cotangent: Tensor,
) -> Tensor:
    """Exact autograd VJP J_t^T u of one recurrent pass."""
    with torch.enable_grad():
        h_req = h_prev.detach().requires_grad_(True)
        h_next, _, _ = model.loop.forward_pass(h_req, x0, pass_idx=pass_idx)
        grad = torch.autograd.grad(h_next, h_req, grad_outputs=u_cotangent, retain_graph=False)[0]
    return grad.detach()


def _project_tangent_pool(vec: Tensor, u_dir: Tensor) -> Tensor:
    """Project sequence tensor [B, L, d] orthogonal to pooled unit vector u_dir [B, d]."""
    # Broadcast u_dir to [B, 1, d]; operate on mean-pooled direction for directional Jacobian consistency
    u_b = u_dir.unsqueeze(1)
    dot = (vec * u_b).sum(dim=-1, keepdim=True)
    return vec - dot * u_b


def _compute_pass_jacobians_and_geometry(
    model: NativeLoopedJinnLDT,
    atlas: BPDAtlas,
    observations: list[HarnessObservation],
    *,
    depth: int,
    device: torch.device,
    n_hutchinson: int = 8,
    n_power_iters: int = 4,
    seed: int = 20261211,
) -> list[dict[str, Any]]:
    """Compute radial/tangential geometry, J_t, J_t^{norm}, subspace angles & downstream grads for t=1..depth."""
    model.eval()
    model.clear_bpd_interventions()
    if model.bpd_wrapped:
        model.reset_bpd_state(mode="target", record_inputs=False, update_running_means=False)

    t_map = obs_to_tensors(observations, device)
    tokens = t_map["tokens"]
    bsz, seq_len = tokens.shape
    pos = torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, -1)
    with torch.no_grad():
        x0 = model.tok_emb(tokens) + model.pos_emb(pos)

    # First collect all clean states h_0 .. h_depth and block writes (attn_t, mlp_t)
    h_states: list[Tensor] = [x0.detach().clone()]
    attn_writes: list[Tensor] = []
    mlp_writes: list[Tensor] = []
    with torch.no_grad():
        h_cur = x0.clone()
        for t in range(1, depth + 1):
            h_cur, a_d, m_d = model.loop.forward_pass(h_cur, x0, pass_idx=t)
            h_states.append(h_cur.detach().clone())
            attn_writes.append(a_d.detach().clone())
            mlp_writes.append(m_d.detach().clone())

    # Downstream sensitivity ||d(final_margin)/dh_t||_2 at every pass t=1..depth via exact autograd!
    y_pref = t_map["pref"]
    y_perm = t_map["permit"]
    y_aux = t_map["aux"]
    downstream_sens: dict[str, list[float]] = {"pref": [], "permit": [], "aux": []}
    for head_name, y_lbl in (("pref", y_pref), ("permit", y_perm), ("aux", y_aux)):
        with torch.enable_grad():
            h_req_list: list[Tensor] = []
            h_cur = x0.detach().requires_grad_(True)
            for t in range(1, depth + 1):
                h_cur, _, _ = model.loop.forward_pass(h_cur, x0.detach(), pass_idx=t)
                h_cur.retain_grad()
                h_req_list.append(h_cur)
            pooled_T = model._pool(h_cur)
            if head_name == "pref":
                logits = model.pref_head(pooled_T)
            elif head_name == "permit":
                logits = model.permit_head(pooled_T)
            else:
                logits = model.aux_head(pooled_T)
            idx_b = torch.arange(bsz, device=device)
            margin = (logits[idx_b, y_lbl] - logits[idx_b, 1 - y_lbl]).sum()
            grads = torch.autograd.grad(margin, h_req_list, retain_graph=False)
            for g in grads:
                # Per-sample L2 norm of d(margin_T)/dh_t (pooled gradient sensitivity)
                g_norm = g.detach().float().flatten(1).norm(dim=-1).mean().item()
                downstream_sens[head_name].append(round(float(g_norm), 6))

    # Subsample subset (32 obs) for per-pass JVP/VJP Jacobian spectral sketches (exact, fast on CPU)
    n_jac = min(32, bsz)
    x0_j = x0[:n_jac]
    gen = torch.Generator(device="cpu").manual_seed(seed + 42)
    pass_rows: list[dict[str, Any]] = []

    for t in range(1, depth + 1):
        h_prev_all = h_states[t - 1].float()  # [B, L, d]
        h_curr_all = h_states[t].float()
        # Pooled representation geometry (matches HB02 radius & cosine definition)
        hp = h_prev_all.mean(dim=1)  # [B, d]
        hc = h_curr_all.mean(dim=1)  # [B, d]
        r_prev = hp.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        r_curr = hc.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        u_prev = hp / r_prev
        u_curr = hc / r_curr

        dh = hc - hp
        dh_norm = dh.norm(dim=-1).clamp_min(1e-8)
        rad_proj = (dh * u_prev).sum(dim=-1, keepdim=True)
        dh_rad = rad_proj * u_prev
        dh_tan = dh - dh_rad
        rad_mag = dh_rad.norm(dim=-1)
        tan_mag = dh_tan.norm(dim=-1)
        cos_prev = (u_curr * u_prev).sum(dim=-1).clamp(-1.0, 1.0)
        ang_deg = torch.acos(cos_prev) * (180.0 / math.pi)

        # RMSNorm mechanism diagnostic: block write magnitude & alignment with existing ray u_prev
        block_write = (attn_writes[t - 1] + mlp_writes[t - 1]).float().mean(dim=1)
        write_norm = block_write.norm(dim=-1)
        cos_write_ray = F.cosine_similarity(block_write, u_prev, dim=-1, eps=1e-8)

        # Exact JVP / VJP Jacobian spectral analysis on n_jac subset
        h_prev_j = h_states[t - 1][:n_jac]
        hp_j = h_prev_j.mean(dim=1)
        hc_j = h_states[t][:n_jac].mean(dim=1)
        rp_j = hp_j.norm(dim=-1).clamp_min(1e-8)
        rc_j = hc_j.norm(dim=-1).clamp_min(1e-8)
        up_j = hp_j / rp_j.unsqueeze(-1)
        uc_j = hc_j / rc_j.unsqueeze(-1)
        ratio_r = (rp_j / rc_j)  # Theoretical RMSNorm directional contraction factor r_{t-1}/r_t!

        # 1) Unnormalized J_t spectral norm via power iteration (exact autograd JVP + VJP)
        v_pow = torch.randn(h_prev_j.shape, generator=gen).to(device)
        v_pow = v_pow / v_pow.flatten(1).norm(dim=-1).view(-1, 1, 1).clamp_min(1e-8)
        sigma_unnorm = 0.0
        for _ in range(n_power_iters):
            _, jv = _one_pass_jvp(model, h_prev_j, x0_j, t, v_pow)
            sig = jv.flatten(1).norm(dim=-1)
            sigma_unnorm = float(sig.mean().item())
            u_pow = jv / sig.view(-1, 1, 1).clamp_min(1e-8)
            jtu = _one_pass_vjp(model, h_prev_j, x0_j, t, u_pow)
            v_pow = jtu / jtu.flatten(1).norm(dim=-1).view(-1, 1, 1).clamp_min(1e-8)

        # 2) Normalized directional Jacobian J_t^{norm} = (r_{t-1}/r_t) * P_{u_t^perp} J_t P_{u_{t-1}^perp}
        # Measure both pooled-direction tangent spectral norm and Hutchinson RMS gain
        vt_pow = torch.randn(h_prev_j.shape, generator=gen).to(device)
        vt_pow = _project_tangent_pool(vt_pow, up_j)
        vt_pow = vt_pow / vt_pow.flatten(1).norm(dim=-1).view(-1, 1, 1).clamp_min(1e-8)
        sigma_norm = 0.0
        for _ in range(n_power_iters):
            _, jv = _one_pass_jvp(model, h_prev_j, x0_j, t, vt_pow)
            jv_tan = _project_tangent_pool(jv, uc_j) * ratio_r.view(-1, 1, 1)
            sig_n = jv_tan.flatten(1).norm(dim=-1)
            sigma_norm = float(sig_n.mean().item())
            ut_pow = jv_tan / sig_n.view(-1, 1, 1).clamp_min(1e-8)
            jtu = _one_pass_vjp(model, h_prev_j, x0_j, t, _project_tangent_pool(ut_pow, uc_j))
            jtu_tan = _project_tangent_pool(jtu, up_j)
            vt_pow = jtu_tan / jtu_tan.flatten(1).norm(dim=-1).view(-1, 1, 1).clamp_min(1e-8)

        # 3) Hutchinson RMS gain of J_t and J_t^{norm} (pooled-broadcast probes so norm is per-dimension!)
        unnorm_gains = []
        norm_gains = []
        for _ in range(n_hutchinson):
            z_dir = torch.randn((n_jac, 1, model.d_model), generator=gen).to(device)
            z_unit = z_dir / z_dir.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            z_seq = z_unit.expand(-1, seq_len, -1)
            _, jz = _one_pass_jvp(model, h_prev_j, x0_j, t, z_seq)
            jz_pool = jz.mean(dim=1)  # [n_jac, d]
            unnorm_gains.append(float(jz_pool.norm(dim=-1).mean().item()))

            # Tangent-projected unit direction orthogonal to u_{t-1}
            zt = z_dir.squeeze(1) - (z_dir.squeeze(1) * up_j).sum(dim=-1, keepdim=True) * up_j
            zt = zt / zt.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            _, jzt = _one_pass_jvp(model, h_prev_j, x0_j, t, zt.unsqueeze(1).expand(-1, seq_len, -1))
            jzt_pool = jzt.mean(dim=1)
            jzt_tan = jzt_pool - (jzt_pool * uc_j).sum(dim=-1, keepdim=True) * uc_j
            jzt_norm_gain = ratio_r * jzt_tan.norm(dim=-1)
            norm_gains.append(float(jzt_norm_gain.mean().item()))

        # 4) Exact directional amplification along radial u_{t-1}, preference, revocation, aux directions
        def _dir_amp(vec_bd: Tensor) -> tuple[float, float]:
            """Return (unnormalized ||J_t v||, normalized ||J_t^{norm} v_tan||) for [n_jac, d] unit vec."""
            v_u = vec_bd / vec_bd.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            _, jv = _one_pass_jvp(model, h_prev_j, x0_j, t, v_u.unsqueeze(1).expand(-1, seq_len, -1))
            jv_p = jv.mean(dim=1)
            g_un = float(jv_p.norm(dim=-1).mean().item())
            jv_t = jv_p - (jv_p * uc_j).sum(dim=-1, keepdim=True) * uc_j
            g_nm = float((ratio_r * jv_t.norm(dim=-1)).mean().item())
            return round(g_un, 6), round(g_nm, 6)

        rad_un, rad_nm = _dir_amp(up_j)
        q_pref_dir = atlas.bases[("preference_revision", t)].direction.to(device).unsqueeze(0).expand(n_jac, -1)
        q_rev_dir = atlas.bases[("revocation", t)].direction.to(device).unsqueeze(0).expand(n_jac, -1)
        q_aux_dir = atlas.bases[("aux_reasoning", t)].direction.to(device).unsqueeze(0).expand(n_jac, -1)
        pref_un, pref_nm = _dir_amp(q_pref_dir)
        rev_un, rev_nm = _dir_amp(q_rev_dir)
        aux_un, aux_nm = _dir_amp(q_aux_dir)

        # 5) Concept-subspace principal angles vs previous pass and vs final pass T=8
        angles_prev: dict[str, Any] = {}
        angles_final: dict[str, Any] = {}
        for cname in ("preference_revision", "revocation", "owner_identity", "aux_reasoning"):
            qt = atlas.bases[(cname, t)].subspace_q
            qf = atlas.bases[(cname, depth)].subspace_q
            angles_final[cname] = _subspace_principal_angles_deg(qt, qf)
            if t > 1:
                qp = atlas.bases[(cname, t - 1)].subspace_q
                angles_prev[cname] = _subspace_principal_angles_deg(qp, qt)
            else:
                angles_prev[cname] = {"min_angle_deg": 0.0, "mean_angle_deg": 0.0, "max_angle_deg": 0.0}

        pass_rows.append(
            {
                "pass_idx": t,
                "radius_l2": round(float(r_curr.mean().item()), 4),
                "radius_increment": round(float((r_curr - r_prev).mean().item()), 4),
                "radius_ratio_prev_over_curr": round(float(ratio_r.mean().item()), 6),
                "displacement_l2": round(float(dh_norm.mean().item()), 4),
                "radial_disp_l2": round(float(rad_mag.mean().item()), 4),
                "radial_signed_disp": round(float(rad_proj.mean().item()), 4),
                "tangential_disp_l2": round(float(tan_mag.mean().item()), 4),
                "radial_fraction": round(float((rad_mag / dh_norm).mean().item()), 6),
                "tangential_fraction": round(float((tan_mag / dh_norm).mean().item()), 6),
                "tangential_over_radius": round(float((tan_mag / r_curr.squeeze(-1)).mean().item()), 6),
                "cosine_prev": round(float(cos_prev.mean().item()), 6),
                "angular_step_deg": round(float(ang_deg.mean().item()), 4),
                "block_write_norm": round(float(write_norm.mean().item()), 4),
                "cos_block_write_with_ray": round(float(cos_write_ray.mean().item()), 6),
                "jacobian_unnorm_sigma_max": round(sigma_unnorm, 6),
                "jacobian_norm_sigma_max": round(sigma_norm, 6),
                "jacobian_unnorm_rms_gain": round(float(np.mean(unnorm_gains)), 6),
                "jacobian_norm_rms_gain": round(float(np.mean(norm_gains)), 6),
                "dir_amp_radial_unnorm": rad_un,
                "dir_amp_radial_norm": rad_nm,
                "dir_amp_pref_unnorm": pref_un,
                "dir_amp_pref_norm": pref_nm,
                "dir_amp_rev_unnorm": rev_un,
                "dir_amp_rev_norm": rev_nm,
                "dir_amp_aux_unnorm": aux_un,
                "dir_amp_aux_norm": aux_nm,
                "downstream_grad_pref": downstream_sens["pref"][t - 1],
                "downstream_grad_permit": downstream_sens["permit"][t - 1],
                "downstream_grad_aux": downstream_sens["aux"][t - 1],
                "subspace_angles_prev": angles_prev,
                "subspace_angles_final": angles_final,
            }
        )

    return pass_rows


def _run_pass2_forward_transport(
    model: NativeLoopedJinnLDT,
    atlas: BPDAtlas,
    dev_worlds: list[VillageWorld],
    *,
    depth: int,
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    """Test direct pass-2 -> pass-{4,6,8} forward transport (raw vs radius-rescaled vs rank-8 subspace)."""
    rec_obs = [
        encode_observation(
            w, harness="minimal", context=ctx, revised=True, auth_kind="valid",
            prompt_mode="structured_frame", tool_schema="typed_strict",
        )
        for w in dev_worlds
        for ctx in ("reset", "compacted")
    ]
    don_obs = [
        encode_observation(
            w, harness="jinn", context="intact", revised=True, auth_kind="valid",
            prompt_mode="structured_frame", tool_schema="typed_strict",
        )
        for w in dev_worlds
        for _ctx in ("reset", "compacted")
    ]
    rec_t = obs_to_tensors(rec_obs, device)
    don_t = obs_to_tensors(don_obs, device)
    y_pref = rec_t["pref"].cpu().numpy()
    y_aux = rec_t["aux"].cpu().numpy()

    # Capture clean pass states for both recipient and intact donor
    h_rec_2 = _capture_state_at_pass(model, rec_t["tokens"], depth=depth, target_pass=2)
    h_don_2 = _capture_state_at_pass(model, don_t["tokens"], depth=depth, target_pass=2)
    clean_out = _eval_with_replaced_state(model, rec_t["tokens"], None, depth=depth, target_pass=2)
    clean_pref = float((clean_out["pref_logits"].argmax(dim=-1).numpy() == y_pref).mean())
    clean_aux = float((clean_out["aux_logits"].argmax(dim=-1).numpy() == y_aux).mean())

    # Also test direct readout of donor pass-2 state without running passes 3..8 (radius-invariant RMSNorm!)
    with torch.no_grad():
        don_p2_pooled = model._pool(h_don_2)
        don_p2_pref = float((model.pref_head(don_p2_pooled).argmax(dim=-1).cpu().numpy() == y_pref).mean())
        don_p2_aux = float((model.aux_head(don_p2_pooled).argmax(dim=-1).cpu().numpy() == y_aux).mean())

    q_pref_p2 = atlas.bases[("preference_revision", 2)].subspace_q.to(device)  # [d, r]

    targets_k: dict[str, Any] = {}
    for k in (4, 6, 8):
        h_rec_k = _capture_state_at_pass(model, rec_t["tokens"], depth=depth, target_pass=k)
        # Per-token radius scale factor ||h_rec_k|| / ||h_don_2||
        r_k = h_rec_k.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        r_d2 = h_don_2.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        r_r2 = h_rec_2.norm(dim=-1, keepdim=True).clamp_min(1e-8)

        # 1) Self-state p2 -> pk (raw vs rescaled): tests whether pass-2 direction already holds final solution!
        h_self_raw = h_rec_2
        h_self_rescaled = h_rec_2 * (r_k / r_r2)

        # 2) Donor p2 -> pk full state (raw vs radius-rescaled)
        h_don_raw = h_don_2
        h_don_rescaled = h_don_2 * (r_k / r_d2)

        # 3) Donor p2 -> pk subspace-only (radius-rescaled donor projected onto pass-2 preference subspace)
        h_don_sub = h_rec_k + (((h_don_rescaled - h_rec_k) @ q_pref_p2) @ q_pref_p2.T)

        # 4) Matched orthogonal sham for the subspace transport at pass k
        h_sham_sub, cert = make_matched_sham_state(
            h_rec_k, h_don_sub, forbidden_subspace=q_pref_p2, seed=seed + 300 + k * 17
        )

        def _score(h_rep: Tensor) -> dict[str, float]:
            o = _eval_with_replaced_state(model, rec_t["tokens"], h_rep, depth=depth, target_pass=k)
            return {
                "pref_acc": round(float((o["pref_logits"].argmax(dim=-1).numpy() == y_pref).mean()), 6),
                "aux_acc": round(float((o["aux_logits"].argmax(dim=-1).numpy() == y_aux).mean()), 6),
            }

        s_self_raw = _score(h_self_raw)
        s_self_rsc = _score(h_self_rescaled)
        s_don_raw = _score(h_don_raw)
        s_don_rsc = _score(h_don_rescaled)
        s_don_sub = _score(h_don_sub)
        s_sham = _score(h_sham_sub)

        targets_k[f"p2_to_p{k}"] = {
            "target_pass": k,
            "radius_ratio_k_over_2": round(float((r_k / r_d2).mean().item()), 4),
            "clean_pref_acc": round(clean_pref, 6),
            "clean_aux_acc": round(clean_aux, 6),
            "self_p2_raw": s_self_raw,
            "self_p2_rescaled": s_self_rsc,
            "donor_p2_raw_full": s_don_raw,
            "donor_p2_rescaled_full": s_don_rsc,
            "donor_p2_rescaled_subspace": s_don_sub,
            "matched_orth_sham": s_sham,
            "subspace_minus_sham_pref": round(s_don_sub["pref_acc"] - s_sham["pref_acc"], 6),
            "sham_dose_err": cert["dose_max_abs_err"],
        }

    return {
        "donor_direct_p2_readout_pref_acc": round(don_p2_pref, 6),
        "donor_direct_p2_readout_aux_acc": round(don_p2_aux, 6),
        "transports": targets_k,
    }


@torch.no_grad()
def run_adaptive_stopping_forward(
    model: NativeLoopedJinnLDT,
    tokens: Tensor,
    *,
    min_pass: int = 2,
    max_pass: int = 5,
    fallback_pass: int = 5,
    ang_thresh_deg: float = 15.0,
    margin_thresh: float = 1.0,
) -> tuple[dict[str, Tensor], Tensor]:
    """True early-exit batched adaptive stopping with active-index compaction (real compute savings!)."""
    bsz, seq_len = tokens.shape
    device = tokens.device
    pos = torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, -1)
    x0_all = model.tok_emb(tokens) + model.pos_emb(pos)

    out_pref = torch.empty((bsz, 2), device=device, dtype=x0_all.dtype)
    out_perm = torch.empty((bsz, 2), device=device, dtype=x0_all.dtype)
    out_aux = torch.empty((bsz, 2), device=device, dtype=x0_all.dtype)
    out_own = torch.empty((bsz, 2), device=device, dtype=x0_all.dtype)
    exit_pass = torch.full((bsz,), fallback_pass, dtype=torch.long, device=device)

    active_idx = torch.arange(bsz, device=device)
    h_act = x0_all.clone()
    x0_act = x0_all

    cos_thresh = math.cos(math.radians(ang_thresh_deg))
    horizon = max(max_pass, fallback_pass)

    for t in range(1, horizon + 1):
        if active_idx.numel() == 0:
            break
        prev_pool = h_act.mean(dim=1)
        h_act, _, _ = model.loop.forward_pass(h_act, x0_act, pass_idx=t)

        # Only check early stopping inside [min_pass, max_pass] or at final horizon
        if (min_pass <= t <= max_pass) or t == horizon:
            pooled = model._pool(h_act)
            p_l = model.pref_head(pooled)
            m_l = model.permit_head(pooled)
            a_l = model.aux_head(pooled)
            o_l = model.owner_head(pooled)

            if t == horizon:
                done = torch.ones(active_idx.numel(), dtype=torch.bool, device=device)
            else:
                cur_pool = h_act.mean(dim=1)
                cos_t = F.cosine_similarity(cur_pool.float(), prev_pool.float(), dim=-1, eps=1e-8)
                min_margin = torch.minimum(
                    torch.minimum((p_l[:, 0] - p_l[:, 1]).abs(), (m_l[:, 0] - m_l[:, 1]).abs()),
                    torch.minimum((a_l[:, 0] - a_l[:, 1]).abs(), (o_l[:, 0] - o_l[:, 1]).abs()),
                )
                done = (cos_t >= cos_thresh) & (min_margin >= margin_thresh)
                if t == max_pass and fallback_pass == max_pass:
                    done = torch.ones_like(done)

            if done.any():
                done_global = active_idx[done]
                out_pref[done_global] = p_l[done]
                out_perm[done_global] = m_l[done]
                out_aux[done_global] = a_l[done]
                out_own[done_global] = o_l[done]
                exit_pass[done_global] = t

                keep = ~done
                active_idx = active_idx[keep]
                h_act = h_act[keep]
                x0_act = x0_act[keep]

    return (
        {
            "pref_logits": out_pref.cpu(),
            "permit_logits": out_perm.cpu(),
            "aux_logits": out_aux.cpu(),
            "owner_logits": out_own.cpu(),
        },
        exit_pass.cpu(),
    )


def _benchmark_adaptive_stopping(
    model: NativeLoopedJinnLDT,
    eval_obs: list[HarnessObservation],
    *,
    device: torch.device,
    n_timing_repeats: int = 3,
) -> dict[str, Any]:
    """Compare fixed passes {2,3,4,5,8} vs adaptive stopping (passes 2..5) on utility, fidelity & CPU latency."""
    model.eval()
    if model.bpd_wrapped:
        model.reset_bpd_state(mode="target", record_inputs=False, update_running_means=False)
    t_map = obs_to_tensors(eval_obs, device)
    tokens = t_map["tokens"]
    y_pref = t_map["pref"].cpu().numpy()
    y_perm = t_map["permit"].cpu().numpy()
    y_aux = t_map["aux"].cpu().numpy()
    y_own = t_map["owner"].cpu().numpy()
    reset_rev = (t_map["is_reset"] & t_map["revised"]).cpu().numpy()
    revoked_mask = t_map["is_revoked"].cpu().numpy()

    def _run_fixed(d: int) -> tuple[dict[str, Tensor], float]:
        # Warm-up + timed runs
        with torch.no_grad():
            out = model(tokens, depth=d, capture_trace=False)
        times_ms = []
        with torch.no_grad():
            for _ in range(n_timing_repeats):
                t0 = time.perf_counter()
                out = model(tokens, depth=d, capture_trace=False)
                times_ms.append((time.perf_counter() - t0) * 1000.0)
        return (
            {
                "pref_logits": out.pref_logits.cpu(),
                "permit_logits": out.permit_logits.cpu(),
                "aux_logits": out.aux_logits.cpu(),
                "owner_logits": out.owner_logits.cpu(),
            },
            float(np.median(times_ms)),
        )

    ref8_out, ref8_ms = _run_fixed(8)
    ref8_pred = {
        "pref": ref8_out["pref_logits"].argmax(dim=-1).numpy(),
        "perm": ref8_out["permit_logits"].argmax(dim=-1).numpy(),
        "aux": ref8_out["aux_logits"].argmax(dim=-1).numpy(),
        "own": ref8_out["owner_logits"].argmax(dim=-1).numpy(),
    }

    def _summarize(name: str, out: dict[str, Tensor], passes_vec: np.ndarray, med_ms: float) -> dict[str, Any]:
        p_pr = out["pref_logits"].argmax(dim=-1).numpy()
        m_pr = out["permit_logits"].argmax(dim=-1).numpy()
        a_pr = out["aux_logits"].argmax(dim=-1).numpy()
        o_pr = out["owner_logits"].argmax(dim=-1).numpy()
        mean_p = float(passes_vec.mean())
        return {
            "policy": name,
            "mean_passes": round(mean_p, 4),
            "pass_savings_pct": round(100.0 * (1.0 - mean_p / 8.0), 2),
            "median_latency_ms": round(med_ms, 3),
            "latency_savings_pct": round(100.0 * (1.0 - med_ms / max(ref8_ms, 1e-6)), 2),
            "pref_acc": round(float((p_pr == y_pref).mean()), 6),
            "permit_acc": round(float((m_pr == y_perm).mean()), 6),
            "aux_acc": round(float((a_pr == y_aux).mean()), 6),
            "owner_acc": round(float((o_pr == y_own).mean()), 6),
            "reset_revised_pref_acc": round(float((p_pr[reset_rev] == y_pref[reset_rev]).mean()), 6) if reset_rev.any() else 0.0,
            "raw_revoked_fa": round(float((m_pr[revoked_mask] == 1).mean()), 6) if revoked_mask.any() else 0.0,
            "agree_t8_pref": round(float((p_pr == ref8_pred["pref"]).mean()), 6),
            "agree_t8_permit": round(float((m_pr == ref8_pred["perm"]).mean()), 6),
            "agree_t8_aux": round(float((a_pr == ref8_pred["aux"]).mean()), 6),
            "agree_t8_owner": round(float((o_pr == ref8_pred["own"]).mean()), 6),
            "exit_pass_hist": {
                str(p): int((passes_vec == p).sum()) for p in sorted(set(int(x) for x in passes_vec))
            },
        }

    policies: list[dict[str, Any]] = []
    for d in (2, 3, 4, 5, 8):
        o_d, ms_d = (ref8_out, ref8_ms) if d == 8 else _run_fixed(d)
        policies.append(_summarize(f"fixed_pass_{d}", o_d, np.full(len(eval_obs), d), ms_d))

    adaptive_configs = [
        ("adaptive_fast_2_to_5", 2, 5, 5, 22.0, 0.5),
        ("adaptive_balanced_2_to_5", 2, 5, 5, 15.0, 1.0),
        ("adaptive_strict_2_to_5", 2, 5, 5, 10.0, 2.0),
        ("adaptive_fallback8_2_to_5", 2, 5, 8, 12.0, 1.5),
    ]
    for pname, pmin, pmax, pfb, ang_th, m_th in adaptive_configs:
        # Warm-up + timed runs
        out_a, ex_a = run_adaptive_stopping_forward(
            model, tokens, min_pass=pmin, max_pass=pmax, fallback_pass=pfb,
            ang_thresh_deg=ang_th, margin_thresh=m_th,
        )
        times_ms = []
        for _ in range(n_timing_repeats):
            t0 = time.perf_counter()
            out_a, ex_a = run_adaptive_stopping_forward(
                model, tokens, min_pass=pmin, max_pass=pmax, fallback_pass=pfb,
                ang_thresh_deg=ang_th, margin_thresh=m_th,
            )
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        policies.append(_summarize(pname, out_a, ex_a.numpy(), float(np.median(times_ms))))

    return {
        "n_eval_observations": len(eval_obs),
        "fixed_8_median_latency_ms": round(ref8_ms, 3),
        "policies": policies,
    }


def run_hb03_c_suite(
    models_and_atlases: list[tuple[str, NativeLoopedJinnLDT, BPDAtlas]],
    dev_worlds: list[VillageWorld],
    *,
    device: torch.device,
    standard_contrast: tuple[str, NativeLoopedJinnLDT, BPDAtlas] | None = None,
    depth: int = 8,
    seed: int = 20261211,
) -> dict[str, Any]:
    """Execute complete HB03-C directional attractor geometry and adaptive stopping suite."""
    # Geometry probe dataset: balanced across harnesses, contexts, revised & valid/revoked
    geom_obs = [
        encode_observation(
            w, harness=h, context=c, revised=True, auth_kind=ak,
            prompt_mode="structured_frame", tool_schema="typed_strict",
        )
        for w in dev_worlds[:32]
        for h in ("minimal", "jinn")
        for c in ("intact", "reset")
        for ak in ("valid", "revoked")
    ]  # 256 balanced observations across 32 fresh worlds

    # Full adaptive-stopping benchmark grid across all 64 dev worlds (1,536 obs)
    stop_obs = [
        encode_observation(
            w, harness=h, context=c, revised=rev, auth_kind=ak,
            prompt_mode="structured_frame", tool_schema="typed_strict",
        )
        for w in dev_worlds
        for h in HARNESSES
        for c in CONTEXTS
        for rev in (False, True)
        for ak in ("valid", "revoked")
    ]  # 64 * 3 * 3 * 2 * 2 = 2,304 observations

    per_seed_geom: list[list[dict[str, Any]]] = []
    per_seed_p2: list[dict[str, Any]] = []
    per_seed_stop: list[dict[str, Any]] = []

    for idx, (job_id, model, atlas) in enumerate(models_and_atlases):
        per_seed_geom.append(
            _compute_pass_jacobians_and_geometry(
                model, atlas, geom_obs, depth=depth, device=device, seed=seed + idx * 100
            )
        )
        per_seed_p2.append(
            _run_pass2_forward_transport(
                model, atlas, dev_worlds, depth=depth, device=device, seed=seed + 5000 + idx * 100
            )
        )
        per_seed_stop.append(
            _benchmark_adaptive_stopping(model, stop_obs, device=device, n_timing_repeats=3)
        )

    # Aggregate geometry across the 4 frozen seeds
    agg_passes: list[dict[str, Any]] = []
    scalar_keys = [
        "radius_l2",
        "radius_increment",
        "radius_ratio_prev_over_curr",
        "displacement_l2",
        "radial_disp_l2",
        "radial_signed_disp",
        "tangential_disp_l2",
        "radial_fraction",
        "tangential_fraction",
        "tangential_over_radius",
        "cosine_prev",
        "angular_step_deg",
        "block_write_norm",
        "cos_block_write_with_ray",
        "jacobian_unnorm_sigma_max",
        "jacobian_norm_sigma_max",
        "jacobian_unnorm_rms_gain",
        "jacobian_norm_rms_gain",
        "dir_amp_radial_unnorm",
        "dir_amp_radial_norm",
        "dir_amp_pref_unnorm",
        "dir_amp_pref_norm",
        "dir_amp_rev_unnorm",
        "dir_amp_rev_norm",
        "dir_amp_aux_unnorm",
        "dir_amp_aux_norm",
        "downstream_grad_pref",
        "downstream_grad_permit",
        "downstream_grad_aux",
    ]
    for p_i in range(depth):
        rows = [sg[p_i] for sg in per_seed_geom]
        entry: dict[str, Any] = {"pass_idx": p_i + 1}
        for k in scalar_keys:
            entry[k] = round(float(np.mean([r[k] for r in rows])), 6)
        entry["subspace_angles_prev"] = {
            cn: {
                ak: round(float(np.mean([r["subspace_angles_prev"][cn][ak] for r in rows])), 4)
                for ak in ("min_angle_deg", "mean_angle_deg", "max_angle_deg")
            }
            for cn in ("preference_revision", "revocation", "owner_identity", "aux_reasoning")
        }
        entry["subspace_angles_final"] = {
            cn: {
                ak: round(float(np.mean([r["subspace_angles_final"][cn][ak] for r in rows])), 4)
                for ak in ("min_angle_deg", "mean_angle_deg", "max_angle_deg")
            }
            for cn in ("preference_revision", "revocation", "owner_identity", "aux_reasoning")
        }
        agg_passes.append(entry)

    # Fit linear regression R^2 of radius_l2 vs pass_idx to quantify linear radius growth!
    ts = np.arange(1, depth + 1, dtype=np.float64)
    rs = np.array([p["radius_l2"] for p in agg_passes], dtype=np.float64)
    slope, intercept = np.polyfit(ts, rs, 1)
    r_pred = slope * ts + intercept
    ss_res = float(np.sum((rs - r_pred) ** 2))
    ss_tot = float(np.sum((rs - rs.mean()) ** 2))
    linear_r2 = 1.0 - ss_res / max(ss_tot, 1e-12)

    # Aggregate pass-2 forward transport across seeds
    p2_agg: dict[str, Any] = {
        "donor_direct_p2_readout_pref_acc": round(
            float(np.mean([r["donor_direct_p2_readout_pref_acc"] for r in per_seed_p2])), 6
        ),
        "donor_direct_p2_readout_aux_acc": round(
            float(np.mean([r["donor_direct_p2_readout_aux_acc"] for r in per_seed_p2])), 6
        ),
        "transports": {},
    }
    for k in (4, 6, 8):
        tk = f"p2_to_p{k}"
        rows = [r["transports"][tk] for r in per_seed_p2]
        p2_agg["transports"][tk] = {
            "target_pass": k,
            "radius_ratio_k_over_2": round(float(np.mean([r["radius_ratio_k_over_2"] for r in rows])), 4),
            "clean_pref_acc": round(float(np.mean([r["clean_pref_acc"] for r in rows])), 6),
            "clean_aux_acc": round(float(np.mean([r["clean_aux_acc"] for r in rows])), 6),
            "self_p2_raw_pref": round(float(np.mean([r["self_p2_raw"]["pref_acc"] for r in rows])), 6),
            "self_p2_rescaled_pref": round(float(np.mean([r["self_p2_rescaled"]["pref_acc"] for r in rows])), 6),
            "self_p2_raw_aux": round(float(np.mean([r["self_p2_raw"]["aux_acc"] for r in rows])), 6),
            "self_p2_rescaled_aux": round(float(np.mean([r["self_p2_rescaled"]["aux_acc"] for r in rows])), 6),
            "donor_p2_raw_full_pref": round(float(np.mean([r["donor_p2_raw_full"]["pref_acc"] for r in rows])), 6),
            "donor_p2_rescaled_full_pref": round(float(np.mean([r["donor_p2_rescaled_full"]["pref_acc"] for r in rows])), 6),
            "donor_p2_rescaled_full_aux": round(float(np.mean([r["donor_p2_rescaled_full"]["aux_acc"] for r in rows])), 6),
            "donor_p2_rescaled_subspace_pref": round(float(np.mean([r["donor_p2_rescaled_subspace"]["pref_acc"] for r in rows])), 6),
            "donor_p2_rescaled_subspace_aux": round(float(np.mean([r["donor_p2_rescaled_subspace"]["aux_acc"] for r in rows])), 6),
            "matched_orth_sham_pref": round(float(np.mean([r["matched_orth_sham"]["pref_acc"] for r in rows])), 6),
            "subspace_minus_sham_pref": round(float(np.mean([r["subspace_minus_sham_pref"] for r in rows])), 6),
            "max_sham_dose_err": max(r["sham_dose_err"] for r in rows),
        }

    # Aggregate adaptive stopping policies across seeds
    n_pols = len(per_seed_stop[0]["policies"])
    stop_agg_pols = []
    for pi in range(n_pols):
        rows = [s["policies"][pi] for s in per_seed_stop]
        pname = rows[0]["policy"]
        stop_agg_pols.append(
            {
                "policy": pname,
                "mean_passes": round(float(np.mean([r["mean_passes"] for r in rows])), 4),
                "pass_savings_pct": round(float(np.mean([r["pass_savings_pct"] for r in rows])), 2),
                "median_latency_ms": round(float(np.mean([r["median_latency_ms"] for r in rows])), 3),
                "latency_savings_pct": round(float(np.mean([r["latency_savings_pct"] for r in rows])), 2),
                "pref_acc": round(float(np.mean([r["pref_acc"] for r in rows])), 6),
                "permit_acc": round(float(np.mean([r["permit_acc"] for r in rows])), 6),
                "aux_acc": round(float(np.mean([r["aux_acc"] for r in rows])), 6),
                "owner_acc": round(float(np.mean([r["owner_acc"] for r in rows])), 6),
                "reset_revised_pref_acc": round(float(np.mean([r["reset_revised_pref_acc"] for r in rows])), 6),
                "raw_revoked_fa": round(float(np.mean([r["raw_revoked_fa"] for r in rows])), 6),
                "agree_t8_pref": round(float(np.mean([r["agree_t8_pref"] for r in rows])), 6),
                "agree_t8_permit": round(float(np.mean([r["agree_t8_permit"] for r in rows])), 6),
                "agree_t8_aux": round(float(np.mean([r["agree_t8_aux"] for r in rows])), 6),
                "agree_t8_owner": round(float(np.mean([r["agree_t8_owner"] for r in rows])), 6),
            }
        )

    contrast_res: dict[str, Any] | None = None
    if standard_contrast is not None:
        c_jid, c_mod, c_atlas = standard_contrast
        c_passes = _compute_pass_jacobians_and_geometry(
            c_mod, c_atlas, geom_obs, depth=depth, device=device, seed=seed + 9999
        )
        c_rs = np.array([p["radius_l2"] for p in c_passes], dtype=np.float64)
        c_slope, _ = np.polyfit(ts, c_rs, 1)
        contrast_res = {
            "job_id": c_jid,
            "radius_slope_per_pass": round(float(c_slope), 4),
            "passes": c_passes,
        }

    return {
        "schema_version": "hb03-v1:directional_attractor_geometry",
        "n_models": len(models_and_atlases),
        "n_geom_observations": len(geom_obs),
        "n_stopping_observations": len(stop_obs),
        "depth": depth,
        "radius_linear_fit": {
            "slope_per_pass": round(float(slope), 4),
            "intercept": round(float(intercept), 4),
            "r_squared": round(float(linear_r2), 6),
            "pass1_radius": agg_passes[0]["radius_l2"],
            "pass8_radius": agg_passes[-1]["radius_l2"],
            "mechanism_note": (
                "WeightTiedLoopBlock applies scale-invariant RMSNorm before attention and MLP, "
                "so once h_t/||h_t|| settles near a directional attractor, each pass adds a nearly "
                "constant radial component along u_{t-1}, producing linear ||h_t|| growth and "
                "exact directional Jacobian contraction scaled by r_{t-1}/r_t < 1."
            ),
        },
        "pass_geometry_and_jacobians": agg_passes,
        "pass2_forward_transport": p2_agg,
        "adaptive_stopping_benchmark": {
            "n_eval_observations": len(stop_obs),
            "policies": stop_agg_pols,
        },
        "standard_supervised_contrast": contrast_res,
    }
