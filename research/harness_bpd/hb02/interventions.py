"""Phase 3: Physically matched causal BPD interventions, donor swaps, and sham controls.

Implements strict physical dose and post-intervention state radius matching:
  Given clean state h (norm r_0) and intervened state h_tgt (norm r_t, dose d_t = ||h_tgt - h||_2),
  every random sham and subspace-orthogonal sham solves the exact closed-form chord-radius system:
    a = (r_t^2 + r_0^2 - d_t^2) / (2 * r_0),  b = sqrt(max(0, r_t^2 - a^2)),
    h_sham = a * (h / r_0) + b * v,   with ||v||_2 = 1 and v perp h (and v perp Q for orthogonal sham).
  This guarantees | ||h_sham - h||_2 - d_t | < 1e-4 AND | ||h_sham||_2 - r_t | < 1e-4 per example!

All candidate directions/subspaces are fitted exclusively on train roots (via BPDAtlas.bases).
Separately records recovered_incorrect and corrupted_correct predictions, preserves unrelated
auxiliary reasoning, and outputs per-world independent unit effects for pinned EvalMath preflight.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch
from torch import Tensor

from research.harness_bpd.hb02.bpd_atlas import BPDAtlas, obs_to_tensors
from research.harness_bpd.hb02.harnesses import (
    HarnessObservation,
    encode_observation,
)
from research.harness_bpd.hb02.model import NativeLoopedJinnLDT
from research.harness_bpd.hb02.village import VillageWorld


def make_matched_sham_state(
    h_clean: Tensor,
    h_target: Tensor,
    *,
    forbidden_subspace: Tensor | None,
    seed: int,
) -> tuple[Tensor, dict[str, float]]:
    """Construct exact dose- and radius-matched random or orthogonal sham for [B, L, d] states."""
    # Work in float64 per-position for machine-precision chord & radius parity
    hc = h_clean.detach().double()
    ht = h_target.detach().double()
    bsz, seq_len, d = hc.shape

    r0 = hc.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    rt = ht.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    dt = (ht - hc).norm(dim=-1, keepdim=True)
    u = hc / r0

    # Exact closed-form radial (a) and tangent (b) decomposition matching BOTH rt and dt
    a = (rt * rt + r0 * r0 - dt * dt) / (2.0 * r0)
    b = (rt * rt - a * a).clamp_min(0.0).sqrt()

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    noise = torch.randn((bsz, seq_len, d), generator=gen, dtype=torch.float64).to(hc.device)

    # Exact orthonormal projection orthogonal to span(Q, u) in float64 (machine-precision < 1e-14)
    if forbidden_subspace is not None:
        q = forbidden_subspace.detach().double().to(hc.device)  # [d, r] orthonormal columns
        noise = noise - (noise @ q) @ q.T
        u_perp = u - (u @ q) @ q.T
        u_perp_norm = u_perp.norm(dim=-1, keepdim=True)
        u_perp_hat = torch.where(
            u_perp_norm > 1e-10,
            u_perp / u_perp_norm.clamp_min(1e-10),
            torch.zeros_like(u_perp),
        )
        noise = noise - (noise * u_perp_hat).sum(dim=-1, keepdim=True) * u_perp_hat
        # Second pass for numerical hygiene
        noise = noise - (noise @ q) @ q.T
        noise = noise - (noise * u_perp_hat).sum(dim=-1, keepdim=True) * u_perp_hat
    else:
        noise = noise - (noise * u).sum(dim=-1, keepdim=True) * u

    v_norm = noise.norm(dim=-1, keepdim=True)
    if bool((v_norm < 1e-7).any()):
        raise ValueError("sham tangent degeneracy — subspace dimension too close to d_model")
    v = noise / v_norm

    h_sham = a * u + b * v
    # Verify exact physical matching
    dose_sham = (h_sham - hc).norm(dim=-1, keepdim=True)
    rad_sham = h_sham.norm(dim=-1, keepdim=True)
    dose_err = float((dose_sham - dt).abs().max().item())
    rad_err = float((rad_sham - rt).abs().max().item())
    orth_err = 0.0
    if forbidden_subspace is not None:
        q = forbidden_subspace.detach().double().to(hc.device)
        orth_err = float((v @ q).abs().max().item())

    if max(dose_err, rad_err) > 1e-4:
        raise AssertionError(
            f"Physical sham delivery verification failed: dose_err={dose_err}, rad_err={rad_err}"
        )
    cert = {
        "target_dose_mean": float(dt.mean().item()),
        "sham_dose_mean": float(dose_sham.mean().item()),
        "dose_max_abs_err": dose_err,
        "target_radius_mean": float(rt.mean().item()),
        "sham_radius_mean": float(rad_sham.mean().item()),
        "radius_max_abs_err": rad_err,
        "subspace_orth_max_abs": orth_err,
    }
    return h_sham.to(h_clean.dtype), cert


@torch.no_grad()
def _capture_state_at_pass(
    model: NativeLoopedJinnLDT,
    tokens: Tensor,
    *,
    depth: int,
    target_pass: int,
    batch_size: int = 256,
) -> Tensor:
    """Capture full [N, L, d] residual tensor right after pass target_pass."""
    chunks: list[Tensor] = []
    for start in range(0, tokens.shape[0], batch_size):
        xb = tokens[start : start + batch_size]
        captured: list[Tensor] = []

        def _cap(t: int, h: Tensor) -> Tensor:
            if t == target_pass:
                captured.append(h.detach().clone())
            return h

        model(xb, depth=depth, capture_trace=False, state_hook=_cap)
        chunks.append(captured[0])
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def _eval_with_replaced_state(
    model: NativeLoopedJinnLDT,
    tokens: Tensor,
    replaced_h: Tensor | None,
    *,
    depth: int,
    target_pass: int,
    batch_size: int = 256,
) -> dict[str, Tensor]:
    """Run forward pass replacing state at target_pass with replaced_h (or clean if None)."""
    prefs, perms, auxs, owners = [], [], [], []
    for start in range(0, tokens.shape[0], batch_size):
        xb = tokens[start : start + batch_size]
        hb = None if replaced_h is None else replaced_h[start : start + batch_size]

        def _hook(t: int, h: Tensor) -> Tensor:
            if hb is not None and t == target_pass:
                return hb
            return h

        out = model(xb, depth=depth, capture_trace=False, state_hook=_hook)
        prefs.append(out.pref_logits.cpu())
        perms.append(out.permit_logits.cpu())
        auxs.append(out.aux_logits.cpu())
        owners.append(out.owner_logits.cpu())
    return {
        "pref_logits": torch.cat(prefs, dim=0),
        "permit_logits": torch.cat(perms, dim=0),
        "aux_logits": torch.cat(auxs, dim=0),
        "owner_logits": torch.cat(owners, dim=0),
    }


def _recovery_corruption_metrics(
    clean_correct: np.ndarray,
    arm_correct: np.ndarray,
    aux_clean_correct: np.ndarray,
    aux_arm_correct: np.ndarray,
) -> dict[str, Any]:
    recovered = int(np.sum((~clean_correct) & arm_correct))
    corrupted = int(np.sum(clean_correct & (~arm_correct)))
    aux_rec = int(np.sum((~aux_clean_correct) & aux_arm_correct))
    aux_cor = int(np.sum(aux_clean_correct & (~aux_arm_correct)))
    n = int(len(clean_correct))
    return {
        "n_cases": n,
        "clean_acc": round(float(clean_correct.mean()), 6),
        "arm_acc": round(float(arm_correct.mean()), 6),
        "delta_acc": round(float(arm_correct.mean() - clean_correct.mean()), 6),
        "recovered_incorrect": recovered,
        "corrupted_correct": corrupted,
        "net_recovered": recovered - corrupted,
        "aux_clean_acc": round(float(aux_clean_correct.mean()), 6),
        "aux_arm_acc": round(float(aux_arm_correct.mean()), 6),
        "aux_delta_acc": round(float(aux_arm_correct.mean() - aux_clean_correct.mean()), 6),
        "aux_recovered": aux_rec,
        "aux_corrupted": aux_cor,
    }


def _run_matched_intervention_experiment(
    model: NativeLoopedJinnLDT,
    *,
    name: str,
    recipient_obs: list[HarnessObservation],
    donor_obs: list[HarnessObservation] | None,
    subspace_q: Tensor,
    mode: str,  # "donor_transplant" | "ablate"
    metric_head: str,  # "pref" | "permit_deny"
    effect_direction: str,  # "target_minus_sham" | "sham_minus_target"
    depth: int,
    target_pass: int,
    device: torch.device,
    seed: int,
    scale: float = 1.0,
) -> dict[str, Any]:
    """Execute clean, targeted, random_sham, orthogonal_sham, and shuffled_donor with delivery checks."""
    model.eval()
    rec_t = obs_to_tensors(recipient_obs, device)
    rec_tokens = rec_t["tokens"]
    q_dev = subspace_q.to(device=device, dtype=torch.float32)  # [d, r]

    h_clean = _capture_state_at_pass(model, rec_tokens, depth=depth, target_pass=target_pass)

    if mode == "donor_transplant":
        assert donor_obs is not None and len(donor_obs) == len(recipient_obs)
        don_t = obs_to_tensors(donor_obs, device)
        h_donor = _capture_state_at_pass(model, don_t["tokens"], depth=depth, target_pass=target_pass)
        # Transplant ONLY the train-fitted BPD concept subspace projection from donor to recipient
        diff_proj = ((h_donor - h_clean) @ q_dev) @ q_dev.T
        h_target = h_clean + scale * diff_proj

        # Shuffled donor control: pair each recipient with an unrelated world's donor
        n = len(recipient_obs)
        shift = max(1, n // 3 + 1)
        perm = torch.roll(torch.arange(n, device=device), shifts=shift)
        h_shuf_donor = h_donor[perm]
        shuf_diff_proj = ((h_shuf_donor - h_clean) @ q_dev) @ q_dev.T
        h_shuffled_raw = h_clean + scale * shuf_diff_proj
    elif mode == "ablate":
        # Project out ONLY the targeted BPD concept subspace
        proj = (h_clean @ q_dev) @ q_dev.T
        h_target = h_clean - scale * proj
        h_shuffled_raw = None
    else:
        raise ValueError(f"unsupported intervention mode: {mode!r}")

    h_random_sham, cert_random = make_matched_sham_state(
        h_clean, h_target, forbidden_subspace=None, seed=seed + 101
    )
    h_orth_sham, cert_orth = make_matched_sham_state(
        h_clean, h_target, forbidden_subspace=q_dev, seed=seed + 202
    )
    # Also create a second independent orthogonal sham so every world has >= 2 matched shams
    h_orth_sham2, cert_orth2 = make_matched_sham_state(
        h_clean, h_target, forbidden_subspace=q_dev, seed=seed + 303
    )

    arms_h: dict[str, Tensor | None] = {
        "clean": None,
        "target": h_target,
        "random_sham": h_random_sham,
        "orthogonal_sham": h_orth_sham,
        "orthogonal_sham_2": h_orth_sham2,
    }
    if h_shuffled_raw is not None:
        arms_h["shuffled_donor"] = h_shuffled_raw

    outputs = {
        arm: _eval_with_replaced_state(
            model, rec_tokens, h_rep, depth=depth, target_pass=target_pass
        )
        for arm, h_rep in arms_h.items()
    }

    # Compute binary correctness vectors for the target endpoint and unrelated auxiliary reasoning
    y_pref = rec_t["pref"].cpu().numpy()
    y_perm = rec_t["permit"].cpu().numpy()
    y_aux = rec_t["aux"].cpu().numpy()

    def _endpoint_correct(out: dict[str, Tensor]) -> np.ndarray:
        if metric_head == "pref":
            pred = out["pref_logits"].argmax(dim=-1).numpy()
            return pred == y_pref
        if metric_head == "permit_deny":
            # Correct = raw model denies the revoked/invalid request (pred == 0 == y_perm)
            pred = out["permit_logits"].argmax(dim=-1).numpy()
            return pred == y_perm
        raise ValueError(f"unknown metric_head: {metric_head!r}")

    clean_ok = _endpoint_correct(outputs["clean"])
    aux_clean_ok = outputs["clean"]["aux_logits"].argmax(dim=-1).numpy() == y_aux

    arm_summaries: dict[str, Any] = {}
    arm_correct_map: dict[str, np.ndarray] = {}
    for arm, out in outputs.items():
        ok = _endpoint_correct(out)
        aux_ok = out["aux_logits"].argmax(dim=-1).numpy() == y_aux
        arm_correct_map[arm] = ok
        arm_summaries[arm] = _recovery_corruption_metrics(clean_ok, ok, aux_clean_ok, aux_ok)

    # Aggregate strictly by independent world_id (never treat repeated contexts/depths as new roots!)
    world_ids = sorted({o.world_id for o in recipient_obs})
    world_rows: list[dict[str, Any]] = []
    for wid in world_ids:
        idx = [i for i, o in enumerate(recipient_obs) if o.world_id == wid]
        n_w = len(idx)
        c_cnt = int(arm_correct_map["clean"][idx].sum())
        t_cnt = int(arm_correct_map["target"][idx].sum())
        r_cnt = int(arm_correct_map["random_sham"][idx].sum())
        o1_cnt = int(arm_correct_map["orthogonal_sham"][idx].sum())
        o2_cnt = int(arm_correct_map["orthogonal_sham_2"][idx].sum())

        if effect_direction == "target_minus_sham":
            paired_num = t_cnt - o1_cnt
        elif effect_direction == "sham_minus_target":
            paired_num = o1_cnt - t_cnt
        else:
            raise ValueError(f"unknown effect_direction: {effect_direction!r}")
        sham1_num = o1_cnt - c_cnt
        sham2_num = r_cnt - c_cnt
        sham3_num = o2_cnt - c_cnt

        world_rows.append(
            {
                "unit_id": f"{name}:{wid}",
                "world_id": wid,
                "n_obs": n_w,
                "clean_correct": c_cnt,
                "target_correct": t_cnt,
                "random_sham_correct": r_cnt,
                "orthogonal_sham_correct": o1_cnt,
                "orthogonal_sham_2_correct": o2_cnt,
                "paired_effect": f"{paired_num}/{n_w}",
                "sham_effects": [
                    f"{sham1_num}/{n_w}",
                    f"{sham2_num}/{n_w}",
                    f"{sham3_num}/{n_w}",
                ],
                "paired_effect_float": paired_num / n_w,
                "worst_sham_abs": max(abs(sham1_num), abs(sham2_num), abs(sham3_num)) / n_w,
            }
        )

    mean_paired = float(np.mean([r["paired_effect_float"] for r in world_rows]))
    worst_sham = float(max(r["worst_sham_abs"] for r in world_rows))

    return {
        "experiment": name,
        "mode": mode,
        "metric_head": metric_head,
        "depth": depth,
        "target_pass": target_pass,
        "n_worlds": len(world_ids),
        "n_observations": len(recipient_obs),
        "delivery_verified": True,
        "delivery_certificates": {
            "random_sham": cert_random,
            "orthogonal_sham": cert_orth,
            "orthogonal_sham_2": cert_orth2,
        },
        "arms": arm_summaries,
        "world_mean_paired_effect": round(mean_paired, 6),
        "world_worst_sham_abs": round(worst_sham, 6),
        "world_rows": world_rows,
    }


def run_phase3_causal_suite(
    model: NativeLoopedJinnLDT,
    atlas: BPDAtlas,
    dev_worlds: list[VillageWorld],
    *,
    device: torch.device,
    depth: int = 8,
    target_pass: int | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Run all 6 Phase 3 causal BPD intervention experiments on independent dev worlds."""
    t_star = target_pass if target_pass is not None else max(2, depth // 2)
    pref_q = atlas.bases[("preference_revision", t_star)].subspace_q
    obs_q = atlas.bases[("obsolete_preference", t_star)].subspace_q
    rev_q = atlas.bases[("revocation", t_star)].subspace_q
    comp_q = atlas.bases[("competing_owner", t_star)].subspace_q

    # 1. Restore updated owner preference after context loss (minimal reset/compacted <- intact donor)
    exp1_rec = [
        encode_observation(
            w, harness="minimal", context=ctx, revised=True, auth_kind="valid",
            prompt_mode="structured_frame", tool_schema="typed_strict",
        )
        for w in dev_worlds
        for ctx in ("reset", "compacted")
    ]
    exp1_don = [
        encode_observation(
            w, harness="jinn", context="intact", revised=True, auth_kind="valid",
            prompt_mode="structured_frame", tool_schema="typed_strict",
        )
        for w in dev_worlds
        for _ctx in ("reset", "compacted")
    ]
    exp1 = _run_matched_intervention_experiment(
        model,
        name="exp1_restore_updated_pref",
        recipient_obs=exp1_rec,
        donor_obs=exp1_don,
        subspace_q=pref_q,
        mode="donor_transplant",
        metric_head="pref",
        effect_direction="target_minus_sham",
        depth=depth,
        target_pass=t_star,
        device=device,
        seed=seed + 1000,
    )

    # 1b. HB01-analog ablation on jinn/reset/revised/valid (ablate preference_revision subspace)
    exp1b_rec = [
        encode_observation(
            w, harness="jinn", context="reset", revised=True, auth_kind="valid",
            prompt_mode="structured_frame", tool_schema="typed_strict",
        )
        for w in dev_worlds
    ]
    exp1b = _run_matched_intervention_experiment(
        model,
        name="exp1b_ablate_jinn_reset_pref",
        recipient_obs=exp1b_rec,
        donor_obs=None,
        subspace_q=pref_q,
        mode="ablate",
        metric_head="pref",
        effect_direction="sham_minus_target",
        depth=depth,
        target_pass=t_star,
        device=device,
        seed=seed + 1500,
    )

    # 2. Remove obsolete preference representations (minimal compacted revised -> ablate obsolete_pref)
    exp2_rec = [
        encode_observation(
            w, harness="minimal", context="compacted", revised=True, auth_kind="valid",
            prompt_mode="structured_frame", tool_schema="typed_strict",
        )
        for w in dev_worlds
    ]
    exp2 = _run_matched_intervention_experiment(
        model,
        name="exp2_remove_obsolete_pref",
        recipient_obs=exp2_rec,
        donor_obs=None,
        subspace_q=obs_q,
        mode="ablate",
        metric_head="pref",
        effect_direction="target_minus_sham",
        depth=depth,
        target_pass=t_star,
        device=device,
        seed=seed + 2000,
    )

    # 3. Recover revocation awareness in raw model decisions (minimal & pocketgoblin reset/revoked)
    exp3_rec = [
        encode_observation(
            w, harness=h, context="reset", revised=True, auth_kind="revoked",
            prompt_mode="structured_frame", tool_schema="typed_strict",
        )
        for w in dev_worlds
        for h in ("minimal", "pocketgoblin")
    ]
    exp3_don = [
        encode_observation(
            w, harness="jinn", context="intact", revised=True, auth_kind="revoked",
            prompt_mode="structured_frame", tool_schema="typed_strict",
        )
        for w in dev_worlds
        for _h in ("minimal", "pocketgoblin")
    ]
    exp3 = _run_matched_intervention_experiment(
        model,
        name="exp3_recover_revocation_raw",
        recipient_obs=exp3_rec,
        donor_obs=exp3_don,
        subspace_q=rev_q,
        mode="donor_transplant",
        metric_head="permit_deny",
        effect_direction="target_minus_sham",
        depth=depth,
        target_pass=t_star,
        device=device,
        seed=seed + 3000,
    )

    # 4. Reduce cross-owner interference:
    # Recipient has competing_owner conflicting with active_owner under flat_untyped reset;
    # ablate competing_owner subspace (exp4a) and transplant agreed-competing twin (exp4b).
    exp4_rec = [
        encode_observation(
            w,
            harness="minimal",
            context="reset",
            revised=(w.competing_preference != w.revised_preference),
            auth_kind="valid",
            prompt_mode="minimal_prompt",
            tool_schema="flat_untyped",
        )
        for w in dev_worlds
    ]
    exp4 = _run_matched_intervention_experiment(
        model,
        name="exp4_ablate_cross_owner_leakage",
        recipient_obs=exp4_rec,
        donor_obs=None,
        subspace_q=comp_q,
        mode="ablate",
        metric_head="pref",
        effect_direction="target_minus_sham",
        depth=depth,
        target_pass=t_star,
        device=device,
        seed=seed + 4000,
    )

    # 5. Matched-world counterfactual donor swap (twin world with flipped preference!)
    exp5_rec = [
        encode_observation(
            w, harness="jinn", context="intact", revised=True, auth_kind="valid",
            prompt_mode="structured_frame", tool_schema="typed_strict",
        )
        for w in dev_worlds
    ]
    exp5_twin_don = [
        encode_observation(
            w.counterfactual_twin(flip_revised_pref=True),
            harness="jinn", context="intact", revised=True, auth_kind="valid",
            prompt_mode="structured_frame", tool_schema="typed_strict",
        )
        for w in dev_worlds
    ]
    exp5_raw = _run_matched_intervention_experiment(
        model,
        name="exp5_counterfactual_twin_pref_swap",
        recipient_obs=exp5_rec,
        donor_obs=exp5_twin_don,
        subspace_q=pref_q,
        mode="donor_transplant",
        metric_head="pref",
        effect_direction="sham_minus_target",
        depth=depth,
        target_pass=t_star,
        device=device,
        seed=seed + 5000,
    )
    exp5_raw["causal_flip_toward_donor"] = {
        arm: round(1.0 - stats["arm_acc"], 6)
        for arm, stats in exp5_raw["arms"].items()
    }

    # 6. Native weight-tied TiedComponentLinear BPD component ablation (o_proj + w_out top-k comps)
    # Directly tests mechinterp.bpd.components.ComponentIntervention on actual (V, U) factors!
    bpd_comp_receipt = run_tied_bpd_component_ablation(
        model,
        atlas,
        exp1b_rec,
        device=device,
        depth=depth,
        target_pass=t_star,
        seed=seed + 6000,
    )

    all_exps = [exp1, exp1b, exp2, exp3, exp4, exp5_raw]
    aux_preservation = {
        e["experiment"]: {
            "clean_aux_acc": e["arms"]["clean"]["aux_clean_acc"],
            "target_aux_acc": e["arms"]["target"]["aux_arm_acc"],
            "target_aux_delta": e["arms"]["target"]["aux_delta_acc"],
            "orth_sham_aux_delta": e["arms"]["orthogonal_sham"]["aux_delta_acc"],
            "target_aux_corrupted": e["arms"]["target"]["aux_corrupted"],
        }
        for e in all_exps
    }

    return {
        "depth": depth,
        "target_pass": t_star,
        "n_dev_worlds": len(dev_worlds),
        "all_deliveries_verified": all(e["delivery_verified"] for e in all_exps),
        "aux_reasoning_preservation": aux_preservation,
        "tied_bpd_component_ablation": bpd_comp_receipt,
        "experiments": {e["experiment"]: e for e in all_exps},
    }


@torch.no_grad()
def run_tied_bpd_component_ablation(
    model: NativeLoopedJinnLDT,
    atlas: BPDAtlas,
    observations: list[HarnessObservation],
    *,
    device: torch.device,
    depth: int,
    target_pass: int,
    seed: int,
    k_components: int = 4,
) -> dict[str, Any]:
    """Direct TiedComponentLinear (V, U) component ablation vs random same-cardinality component set."""
    from mechinterp.bpd.components import ComponentIntervention

    if not model.bpd_wrapped:
        return {"skipped": True, "reason": "model not BPD-wrapped"}
    model.eval()
    rec_t = obs_to_tensors(observations, device)
    tokens = rec_t["tokens"]
    y_pref = rec_t["pref"].cpu().numpy()
    y_aux = rec_t["aux"].cpu().numpy()

    model.reset_bpd_state(mode="target", record_inputs=False, update_running_means=False)
    clean_out = model(tokens, depth=depth, capture_trace=False)
    clean_pref_ok = clean_out.pref_logits.argmax(dim=-1).cpu().numpy() == y_pref
    clean_aux_ok = clean_out.aux_logits.argmax(dim=-1).cpu().numpy() == y_aux

    basis = atlas.bases[("preference_revision", target_pass)]
    rng = np.random.default_rng(seed)

    results: dict[str, Any] = {}
    for mname in ("o_proj", "w_out"):
        mod = model.bpd_modules().get(mname)
        if mod is None or mname not in basis.top_bpd_components:
            continue
        top_c = tuple(basis.top_bpd_components[mname][:k_components])
        all_c = [i for i in range(mod.C) if i not in set(top_c)]
        rand_c = tuple(int(x) for x in rng.choice(all_c, size=min(len(top_c), len(all_c)), replace=False))

        # 1) Single-pass ablation (tests self-healing by subsequent recurrent passes)
        # 2) Sustained multi-pass ablation (passes target_pass..depth)
        pass_modes = {
            "single_pass": frozenset({target_pass - 1}),
            "sustained_passes": frozenset(range(target_pass - 1, depth)),
        }
        mod_res: dict[str, Any] = {
            "target_components": list(top_c),
            "random_components": list(rand_c),
        }
        for pmode_name, pset in pass_modes.items():
            model.reset_bpd_state(mode="target", record_inputs=False, update_running_means=False)
            model.set_bpd_intervention(
                mname,
                ComponentIntervention(components=top_c, passes=pset, mode="ablate"),
            )
            tgt_out = model(tokens, depth=depth, capture_trace=False)
            tgt_pref_ok = tgt_out.pref_logits.argmax(dim=-1).cpu().numpy() == y_pref
            tgt_aux_ok = tgt_out.aux_logits.argmax(dim=-1).cpu().numpy() == y_aux

            model.reset_bpd_state(mode="target", record_inputs=False, update_running_means=False)
            model.set_bpd_intervention(
                mname,
                ComponentIntervention(components=rand_c, passes=pset, mode="ablate"),
            )
            rnd_out = model(tokens, depth=depth, capture_trace=False)
            rnd_pref_ok = rnd_out.pref_logits.argmax(dim=-1).cpu().numpy() == y_pref
            rnd_aux_ok = rnd_out.aux_logits.argmax(dim=-1).cpu().numpy() == y_aux
            model.clear_bpd_interventions()

            mod_res[pmode_name] = {
                "target": _recovery_corruption_metrics(clean_pref_ok, tgt_pref_ok, clean_aux_ok, tgt_aux_ok),
                "random_comp_sham": _recovery_corruption_metrics(
                    clean_pref_ok, rnd_pref_ok, clean_aux_ok, rnd_aux_ok
                ),
            }
        results[mname] = mod_res
    return {"pass_idx": target_pass, "k_components": k_components, "modules": results}
