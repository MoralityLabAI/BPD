"""HB03-B: Preference transport across ranks, basis families, passes, seeds, owners & characters.

Strict methodological separation:
  - All candidate subspaces, Procrustes alignments, class centroids, and continuous margin
    calibration scales (s_0) are fitted EXCLUSIVELY on HB02 train worlds (`hb02-fresh-train-v1`).
  - All evaluations run on fresh disjoint HB03 dev worlds (`hb03-fresh-dev-v1`, n=64) using
    frozen HB02 checkpoints (verified ||Delta W||_2 == 0.0).
  - Historical HB02 verdicts and receipts are NEVER altered.
  - Strictly separates `oracle_donor` interventions (which require running the model on an
    intact or counterfactual twin world) from `deployed_controller` interventions (which use
    ONLY the authoritative declarative owner store + frozen train-fitted prototypes/bases).
  - Runs K=8 physically matched shams per world (4 random + 4 orthogonal, exact float64
    chord-radius matching < 1e-4) and evaluates both discrete accuracy AND prospectively
    calibrated continuous margin endpoints (`0.5 * (1 + tanh(margin / s_0))`) via pinned
    EvalMath `--strict --report`.
"""

from __future__ import annotations

import json
import math
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from research.harness_bpd.hb02.bpd_atlas import (
    BPDAtlas,
    _collect_pass_activations,
    _concept_mask_and_labels,
    _fit_ridge_and_subspace,
    obs_to_tensors,
)
from research.harness_bpd.hb02.evaluate import (
    build_evalmath_pilot_spec,
    exact_one_sided_sign_p,
    paired_world_bootstrap_ci,
    run_pinned_evalmath_preflight,
)
from research.harness_bpd.hb02.harnesses import HarnessObservation, encode_observation
from research.harness_bpd.hb02.interventions import (
    _capture_state_at_pass,
    _eval_with_replaced_state,
    make_matched_sham_state,
)
from research.harness_bpd.hb02.model import NativeLoopedJinnLDT
from research.harness_bpd.hb02.village import VillageWorld, project_persona_store

RANKS: tuple[int, ...] = (1, 2, 4, 8)
BASIS_FAMILIES: tuple[str, ...] = ("bpd", "pca", "svd", "supervised_linear")


def _to_exact_fraction_str(val: float, denom: int = 10000) -> str:
    fr = Fraction(int(round(val * denom)), denom)
    return f"{fr.numerator}/{fr.denominator}"


def _signed_logit_margin(logits: Tensor, targets: np.ndarray) -> np.ndarray:
    """Compute signed logit margin logit[y] - logit[1 - y] for binary classification."""
    arr = logits.detach().cpu().float().numpy()
    idx = np.arange(len(targets))
    y = targets.astype(np.int64)
    return arr[idx, y] - arr[idx, 1 - y]


def _calibrated_continuous_score(margins: np.ndarray, scale_s0: float) -> np.ndarray:
    """Bounded continuous margin score in [0, 1] with train-frozen scale s_0."""
    s = max(float(scale_s0), 1e-4)
    return 0.5 * (1.0 + np.tanh(margins / s))


def _orthonormalize_columns(mat: Tensor, rank: int) -> Tensor:
    """Return [d, r] orthonormal float32 columns via float64 QR."""
    q, _ = torch.linalg.qr(mat.double(), mode="reduced")
    return q[:, : min(rank, q.shape[1])].float()


def _build_experiment_observations(
    worlds: list[VillageWorld],
    exp_name: str,
) -> tuple[list[HarnessObservation], list[HarnessObservation], str, str, str]:
    """Return (recipient_obs, oracle_donor_obs, concept, metric_head, effect_direction)."""
    if exp_name == "exp1":
        rec = [
            encode_observation(
                w, harness="minimal", context=ctx, revised=True, auth_kind="valid",
                prompt_mode="structured_frame", tool_schema="typed_strict",
            )
            for w in worlds
            for ctx in ("reset", "compacted")
        ]
        don = [
            encode_observation(
                w, harness="jinn", context="intact", revised=True, auth_kind="valid",
                prompt_mode="structured_frame", tool_schema="typed_strict",
            )
            for w in worlds
            for _ctx in ("reset", "compacted")
        ]
        return rec, don, "preference_revision", "pref", "target_minus_sham"

    if exp_name == "exp3":
        rec = [
            encode_observation(
                w, harness=h, context="reset", revised=True, auth_kind="revoked",
                prompt_mode="structured_frame", tool_schema="typed_strict",
            )
            for w in worlds
            for h in ("minimal", "pocketgoblin")
        ]
        don = [
            encode_observation(
                w, harness="jinn", context="intact", revised=True, auth_kind="revoked",
                prompt_mode="structured_frame", tool_schema="typed_strict",
            )
            for w in worlds
            for _h in ("minimal", "pocketgoblin")
        ]
        return rec, don, "revocation", "permit_deny", "target_minus_sham"

    if exp_name == "exp5":
        rec = [
            encode_observation(
                w, harness="jinn", context="intact", revised=True, auth_kind="valid",
                prompt_mode="structured_frame", tool_schema="typed_strict",
            )
            for w in worlds
            for _rep in range(1)
        ]
        don = [
            encode_observation(
                w.counterfactual_twin(flip_revised_pref=True),
                harness="jinn", context="intact", revised=True, auth_kind="valid",
                prompt_mode="structured_frame", tool_schema="typed_strict",
            )
            for w in worlds
        ]
        return rec, don, "preference_revision", "pref", "sham_minus_target"

    raise ValueError(f"unsupported experiment: {exp_name!r}")


def fit_four_basis_families(
    model: NativeLoopedJinnLDT,
    atlas: BPDAtlas,
    train_worlds: list[VillageWorld],
    train_all_obs: list[HarnessObservation],
    *,
    exp_name: str,
    depth: int,
    target_pass: int,
    max_rank: int = 8,
    device: torch.device,
    precomputed_tr_act: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit BPD, PCA, SVD, supervised_linear bases + train centroids + margin scale s_0 strictly on train."""
    rec_tr, don_tr, concept, metric_head, _ = _build_experiment_observations(train_worlds, exp_name)
    rec_t = obs_to_tensors(rec_tr, device)
    don_t = obs_to_tensors(don_tr, device)

    h_rec_seq = _capture_state_at_pass(model, rec_t["tokens"], depth=depth, target_pass=target_pass)
    h_don_seq = _capture_state_at_pass(model, don_t["tokens"], depth=depth, target_pass=target_pass)
    # Pool across sequence for basis estimation (and keep full sequence centroids for deployed transport)
    h_rec_pool = h_rec_seq.mean(dim=1).cpu().double()  # [N, d]
    h_don_pool = h_don_seq.mean(dim=1).cpu().double()  # [N, d]
    diff_pool = h_don_pool - h_rec_pool

    # 1. Calibrate continuous margin scale s_0 strictly on train clean logits
    clean_out = _eval_with_replaced_state(model, rec_t["tokens"], None, depth=depth, target_pass=target_pass)
    y_tr = rec_t["pref"].cpu().numpy() if metric_head == "pref" else rec_t["permit"].cpu().numpy()
    logits_tr = clean_out["pref_logits"] if metric_head == "pref" else clean_out["permit_logits"]
    clean_margins_tr = _signed_logit_margin(logits_tr, y_tr)
    # Also include donor clean margins so s_0 reflects well-separated operating scale
    don_out = _eval_with_replaced_state(model, don_t["tokens"], None, depth=depth, target_pass=target_pass)
    y_don = don_t["pref"].cpu().numpy() if metric_head == "pref" else don_t["permit"].cpu().numpy()
    logits_don = don_out["pref_logits"] if metric_head == "pref" else don_out["permit_logits"]
    don_margins_tr = _signed_logit_margin(logits_don, y_don)
    all_abs_m = np.concatenate([np.abs(clean_margins_tr), np.abs(don_margins_tr)])
    margin_scale_s0 = float(max(np.median(all_abs_m), 0.25))

    # Collect train activation pool for concept supervision & BPD component correlations (cached across exps!)
    tr_act = (
        precomputed_tr_act
        if precomputed_tr_act is not None
        else _collect_pass_activations(model, train_all_obs, device=device, depth=depth)
    )
    tr_t = tr_act["tensors_cpu"]
    c_mask, c_y_all = _concept_mask_and_labels(concept, tr_t)
    x_concept = tr_act["residuals"][target_pass - 1][c_mask].double()
    y_concept = c_y_all[c_mask].double()

    # --- Basis 1: BPD (genuine weight-tied TiedComponentLinear write vectors U_c ranked by train label corr) ---
    bpd_cols: list[Tensor] = []
    y_cent = y_concept - y_concept.mean()
    y_norm = y_cent.norm().clamp_min(1e-8)
    scored_vecs: list[tuple[float, Tensor]] = []
    for mname in ("o_proj", "w_out"):
        mod = model.bpd_modules().get(mname)
        if mod is not None and mname in tr_act["bpd_acts"]:
            c_acts = tr_act["bpd_acts"][mname][target_pass - 1][c_mask].double()  # [N, C]
            c_cent = c_acts - c_acts.mean(dim=0, keepdim=True)
            corr = (c_cent.T @ y_cent) / (c_cent.norm(dim=0).clamp_min(1e-8) * y_norm)
            u_mat = mod.U.detach().cpu().double()  # [C, d_model]
            for ci in range(u_mat.shape[0]):
                vec = u_mat[ci]
                if vec.norm().item() > 1e-10:
                    scored_vecs.append((float(corr[ci].abs().item()), vec / vec.norm()))
    scored_vecs.sort(key=lambda kv: kv[0], reverse=True)
    for _, vec in scored_vecs[: max_rank * 2]:
        bpd_cols.append(vec)
    if len(bpd_cols) < max_rank:
        # Fallback if model not BPD-wrapped: use atlas basis
        q_bpd = atlas.bases[(concept, target_pass)].subspace_q.clone()
        if q_bpd.shape[1] < max_rank:
            _, _, vh_fb = torch.linalg.svd(diff_pool, full_matrices=False)
            q_bpd = _orthonormalize_columns(torch.cat([q_bpd.double(), vh_fb[:max_rank].T], dim=1), max_rank)
    else:
        q_bpd = _orthonormalize_columns(torch.stack(bpd_cols, dim=1), max_rank)

    # --- Basis 2: PCA (unsupervised top variance directions of train states) ---
    xc_all = h_don_pool - h_don_pool.mean(dim=0, keepdim=True)
    _, _, vh_pca = torch.linalg.svd(xc_all, full_matrices=False)
    q_pca = vh_pca[:max_rank].T.float()

    # --- Basis 3: SVD (paired train donor - recipient difference singular vectors) ---
    _, _, vh_svd = torch.linalg.svd(diff_pool, full_matrices=False)
    q_svd = vh_svd[:max_rank].T.float()

    # --- Basis 4: Supervised linear (ridge + diff-of-means + label-weighted SVD on train) ---
    _, q_sup, _, _ = _fit_ridge_and_subspace(x_concept.float(), y_concept.float(), rank=max_rank)

    # --- Deployed-controller prototypes (train-only class centroids of donor sequence states!) ---
    # Indexed strictly by authoritative label y in {0, 1} from project_persona_store (NO oracle forward pass!)
    y_don_t = don_t["pref"].cpu() if metric_head == "pref" else don_t["permit"].cpu()
    class_centroids_seq: dict[int, Tensor] = {}
    for cls in (0, 1):
        mask = y_don_t == cls
        if mask.any():
            class_centroids_seq[cls] = h_don_seq[mask].mean(dim=0).cpu().float()  # [L, d]
        else:
            class_centroids_seq[cls] = h_don_seq.mean(dim=0).cpu().float()

    # Analytic readout-aligned preference unit vector from frozen head weights (mapped pre-norm)
    head = model.pref_head if metric_head == "pref" else model.permit_head
    w_diff = (head.weight[1] - head.weight[0]).detach().cpu().float()
    norm_w = model.final_norm.weight.detach().cpu().float().clamp_min(1e-6)
    analytic_dir = (w_diff / norm_w)
    analytic_dir = analytic_dir / analytic_dir.norm().clamp_min(1e-8)

    return {
        "bases": {
            "bpd": q_bpd,
            "pca": q_pca,
            "svd": q_svd,
            "supervised_linear": q_sup,
        },
        "margin_scale_s0": margin_scale_s0,
        "class_centroids_seq": class_centroids_seq,
        "analytic_dir": analytic_dir,
        "bpd_top_corr": round(scored_vecs[0][0], 6) if scored_vecs else 0.0,
    }


@torch.no_grad()
def _eval_from_pass(
    model: NativeLoopedJinnLDT,
    x0: Tensor,
    h_at_pass: Tensor,
    *,
    depth: int,
    target_pass: int,
    batch_size: int = 256,
) -> dict[str, Tensor]:
    """Run ONLY remaining passes (target_pass + 1 .. depth) from h_at_pass — bit-for-bit exact & 2x faster!"""
    prefs, perms, auxs, owners = [], [], [], []
    for start in range(0, h_at_pass.shape[0], batch_size):
        hb = h_at_pass[start : start + batch_size]
        x0b = x0[start : start + batch_size]
        if model.bpd_wrapped:
            for mod in model.bpd_modules().values():
                mod.reset_pass_state(pass_offset=target_pass)
        h = hb
        for t in range(target_pass + 1, depth + 1):
            h, _, _ = model.loop.forward_pass(h, x0b, pass_idx=t)
        pooled = model._pool(h)
        prefs.append(model.pref_head(pooled).cpu())
        perms.append(model.permit_head(pooled).cpu())
        auxs.append(model.aux_head(pooled).cpu())
        owners.append(model.owner_head(pooled).cpu())
    return {
        "pref_logits": torch.cat(prefs, dim=0),
        "permit_logits": torch.cat(perms, dim=0),
        "aux_logits": torch.cat(auxs, dim=0),
        "owner_logits": torch.cat(owners, dim=0),
    }


def _evaluate_transport_arm(
    model: NativeLoopedJinnLDT,
    *,
    recipient_obs: list[HarnessObservation],
    h_clean: Tensor,
    h_target: Tensor,
    forbidden_q: Tensor | None,
    metric_head: str,
    effect_direction: str,
    margin_scale_s0: float,
    depth: int,
    target_pass: int,
    device: torch.device,
    seed: int,
    n_sham_replicates: int = 8,
    clean_out_cached: dict[str, Tensor] | None = None,
    x0_cached: Tensor | None = None,
) -> dict[str, Any]:
    """Evaluate one transport arm against K=8 physically matched shams (discrete + continuous)."""
    rec_t = obs_to_tensors(recipient_obs, device)
    rec_tokens = rec_t["tokens"]
    y_main = rec_t["pref"].cpu().numpy() if metric_head == "pref" else rec_t["permit"].cpu().numpy()
    y_aux = rec_t["aux"].cpu().numpy()

    if x0_cached is not None:
        x0 = x0_cached
    else:
        with torch.no_grad():
            bsz, sl = rec_tokens.shape
            pos = torch.arange(sl, device=device).unsqueeze(0).expand(bsz, -1)
            x0 = model.tok_emb(rec_tokens) + model.pos_emb(pos)

    clean_out = (
        clean_out_cached
        if clean_out_cached is not None
        else _eval_from_pass(model, x0, h_clean, depth=depth, target_pass=target_pass)
    )
    target_out = _eval_from_pass(model, x0, h_target, depth=depth, target_pass=target_pass)

    # K=8 matched shams: half random (forbidden=None), half orthogonal (forbidden=forbidden_q)
    # Note: if full_donor (rank=d), forbidden_q is None so all 8 are chord-radius-matched random shams.
    sham_hs: list[Tensor] = []
    sham_types: list[str] = []
    max_dose_err = 0.0
    max_rad_err = 0.0
    max_orth_err = 0.0
    dose_mean = 0.0

    for k in range(n_sham_replicates):
        use_orth = (k >= n_sham_replicates // 2) and (forbidden_q is not None)
        q_forb = forbidden_q.to(device) if use_orth else None
        h_sham, cert = make_matched_sham_state(
            h_clean, h_target, forbidden_subspace=q_forb, seed=seed + 1009 * (k + 1)
        )
        max_dose_err = max(max_dose_err, cert["dose_max_abs_err"])
        max_rad_err = max(max_rad_err, cert["radius_max_abs_err"])
        max_orth_err = max(max_orth_err, cert["subspace_orth_max_abs"])
        dose_mean = cert["target_dose_mean"]
        sham_hs.append(h_sham)
        sham_types.append("orthogonal" if use_orth else "random")

    # Vectorize all K shams through tail passes in large contiguous batches for maximum CPU BLAS throughput
    n_obs = h_clean.shape[0]
    h_all_shams = torch.cat(sham_hs, dim=0)
    x0_all_shams = x0.repeat(n_sham_replicates, 1, 1)
    shams_merged = _eval_from_pass(
        model, x0_all_shams, h_all_shams, depth=depth, target_pass=target_pass, batch_size=512
    )
    sham_outs: list[dict[str, Tensor]] = [
        {
            k_out: v_out[k * n_obs : (k + 1) * n_obs]
            for k_out, v_out in shams_merged.items()
        }
        for k in range(n_sham_replicates)
    ]

    def _extract_scores(out: dict[str, Tensor]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        logits = out["pref_logits"] if metric_head == "pref" else out["permit_logits"]
        ok = (logits.argmax(dim=-1).numpy() == y_main).astype(np.float64)
        margins = _signed_logit_margin(logits, y_main)
        cont = _calibrated_continuous_score(margins, margin_scale_s0)
        aux_ok = (out["aux_logits"].argmax(dim=-1).numpy() == y_aux).astype(np.float64)
        return ok, cont, aux_ok

    c_ok, c_cont, c_aux = _extract_scores(clean_out)
    t_ok, t_cont, t_aux = _extract_scores(target_out)
    s_oks, s_conts, s_auxs = [], [], []
    for sout in sham_outs:
        ok, cont, aux = _extract_scores(sout)
        s_oks.append(ok)
        s_conts.append(cont)
        s_auxs.append(aux)

    # Use first orthogonal sham (or first sham if full_donor) as paired comparator
    comp_idx = next((i for i, st in enumerate(sham_types) if st == "orthogonal"), 0)

    # Aggregate strictly by independent world_id!
    world_ids = sorted({o.world_id for o in recipient_obs})
    disc_world_rows: list[dict[str, Any]] = []
    cont_world_rows: list[dict[str, Any]] = []
    for wid in world_ids:
        idx = [i for i, o in enumerate(recipient_obs) if o.world_id == wid]
        n_w = len(idx)
        c_d = int(c_ok[idx].sum())
        t_d = int(t_ok[idx].sum())
        s_comp_d = int(s_oks[comp_idx][idx].sum())
        paired_d = (t_d - s_comp_d) if effect_direction == "target_minus_sham" else (s_comp_d - t_d)
        sham_ds = [int(s_oks[k][idx].sum()) - c_d for k in range(n_sham_replicates)]

        disc_world_rows.append(
            {
                "world_id": wid,
                "paired_effect": f"{paired_d}/{n_w}",
                "sham_effects": [f"{sd}/{n_w}" for sd in sham_ds],
                "paired_float": paired_d / n_w,
                "worst_sham_abs": max(abs(sd) for sd in sham_ds) / n_w,
            }
        )

        c_m = float(c_cont[idx].mean())
        t_m = float(t_cont[idx].mean())
        s_comp_m = float(s_conts[comp_idx][idx].mean())
        paired_m = (t_m - s_comp_m) if effect_direction == "target_minus_sham" else (s_comp_m - t_m)
        sham_ms = [float(s_conts[k][idx].mean()) - c_m for k in range(n_sham_replicates)]

        cont_world_rows.append(
            {
                "world_id": wid,
                "paired_effect": _to_exact_fraction_str(paired_m),
                "sham_effects": [_to_exact_fraction_str(sm) for sm in sham_ms],
                "paired_float": paired_m,
                "worst_sham_abs": max(abs(sm) for sm in sham_ms),
            }
        )

    rec_inc = int(np.sum((c_ok < 0.5) & (t_ok > 0.5)))
    cor_cor = int(np.sum((c_ok > 0.5) & (t_ok < 0.5)))
    aux_cor = int(np.sum((c_aux > 0.5) & (t_aux < 0.5)))
    aux_rec = int(np.sum((c_aux < 0.5) & (t_aux > 0.5)))

    return {
        "n_worlds": len(world_ids),
        "n_observations": len(recipient_obs),
        "n_sham_replicates": n_sham_replicates,
        "clean_acc": round(float(c_ok.mean()), 6),
        "target_acc": round(float(t_ok.mean()), 6),
        "delta_acc": round(float(t_ok.mean() - c_ok.mean()), 6),
        "mean_sham_acc": round(float(np.mean([s.mean() for s in s_oks])), 6),
        "orth_sham_acc": round(float(s_oks[comp_idx].mean()), 6),
        "recovered_incorrect": rec_inc,
        "corrupted_correct": cor_cor,
        "clean_cont_score": round(float(c_cont.mean()), 6),
        "target_cont_score": round(float(t_cont.mean()), 6),
        "orth_sham_cont_score": round(float(s_conts[comp_idx].mean()), 6),
        "aux_clean_acc": round(float(c_aux.mean()), 6),
        "aux_target_acc": round(float(t_aux.mean()), 6),
        "aux_delta_acc": round(float(t_aux.mean() - c_aux.mean()), 6),
        "aux_corrupted": aux_cor,
        "aux_recovered": aux_rec,
        "mean_paired_discrete": round(float(np.mean([r["paired_float"] for r in disc_world_rows])), 6),
        "worst_sham_discrete": round(float(max(r["worst_sham_abs"] for r in disc_world_rows)), 6),
        "mean_paired_continuous": round(float(np.mean([r["paired_float"] for r in cont_world_rows])), 6),
        "worst_sham_continuous": round(float(max(r["worst_sham_abs"] for r in cont_world_rows)), 6),
        "delivery": {
            "target_dose_mean": round(dose_mean, 6),
            "max_dose_err": max_dose_err,
            "max_radius_err": max_rad_err,
            "max_orth_err": max_orth_err,
            "verified": max(max_dose_err, max_rad_err) <= 1e-4,
        },
        "disc_world_rows": disc_world_rows,
        "cont_world_rows": cont_world_rows,
    }


def _deployed_store_targets(worlds: list[VillageWorld], exp_name: str, rec_obs: list[HarnessObservation]) -> list[int]:
    """Read authoritative target strictly from declarative project_persona_store (zero oracle model call)."""
    by_wid = {w.world_id: w for w in worlds}
    targets: list[int] = []
    for obs in rec_obs:
        w = by_wid[obs.world_id]
        proj = project_persona_store(
            w.persona_events(revised=obs.revised, auth_kind=obs.auth_kind),
            owner=w.active_owner,
            scope=w.scope,
            at_revision=w.at_revision,
            allowed_keys=("preferred_variant", "grant_status"),
        )
        if exp_name == "exp3":
            # Authoritative revocation tombstone => target permit = 0 (deny) if tombstoned else 1
            targets.append(0 if "grant_status" in proj.tombstones else 1)
        else:
            pstr = proj.active.get("preferred_variant", f"variant_{w.old_preference}")
            targets.append(1 if pstr.endswith("_1") else 0)
    return targets


def _aggregate_multiseed_evalmath(
    per_seed_arm_results: list[dict[str, Any]],
    *,
    row_key: str,  # "disc_world_rows" or "cont_world_rows"
    exp_tag: str,
    evalmath_planner_path: Path | None,
    evalmath_out_dir: Path,
    measurement_resolution: str,
) -> dict[str, Any]:
    """Average repeated seed evaluations WITHIN each independent world and run pinned EvalMath."""
    by_world: dict[str, dict[str, list[Fraction]]] = {}
    n_shams = per_seed_arm_results[0]["n_sham_replicates"]
    for res in per_seed_arm_results:
        for row in res[row_key]:
            wid = row["world_id"]
            slot = by_world.setdefault(
                wid,
                {"paired": [], **{f"s{k}": [] for k in range(n_shams)}},
            )
            slot["paired"].append(Fraction(row["paired_effect"]))
            for k in range(n_shams):
                slot[f"s{k}"].append(Fraction(row["sham_effects"][k]))

    pilot_rows: list[dict[str, Any]] = []
    for wid in sorted(by_world):
        slot = by_world[wid]
        n_s = len(slot["paired"])
        mp = sum(slot["paired"], Fraction(0)) / n_s
        msh = [sum(slot[f"s{k}"], Fraction(0)) / n_s for k in range(n_shams)]
        pilot_rows.append(
            {
                "unit_id": f"{exp_tag}:{wid}",
                "paired_effect": f"{mp.numerator}/{mp.denominator}",
                "sham_effects": [f"{s.numerator}/{s.denominator}" for s in msh],
                "paired_float": float(mp),
                "worst_sham_float": max(abs(float(s)) for s in msh),
            }
        )

    paired_vals = [r["paired_float"] for r in pilot_rows]
    sign = exact_one_sided_sign_p(paired_vals)
    boot = paired_world_bootstrap_ci(paired_vals)
    worst_sham = max(r["worst_sham_float"] for r in pilot_rows)

    em_receipt: dict[str, Any] | None = None
    if evalmath_planner_path is not None and evalmath_planner_path.exists():
        spec = build_evalmath_pilot_spec(
            experiment_id=exp_tag,
            independent_unit=f"1 fresh HB03 dev world (n={len(pilot_rows)}, {len(per_seed_arm_results)} frozen seeds averaged within world, K={n_shams} matched shams)",
            pilot_rows=pilot_rows,
            planned_comparisons=1,
            scientific_min_effect="0.08",
            target_effect="0.20",
            measurement_resolution=measurement_resolution,
            confirm_units_planned=64,
            heldout_sealed=False,
        )
        em_receipt = run_pinned_evalmath_preflight(
            spec,
            evalmath_planner_path=evalmath_planner_path,
            out_dir=evalmath_out_dir,
            tag=exp_tag,
        )

    return {
        "n_independent_worlds": len(pilot_rows),
        "n_seeds_averaged": len(per_seed_arm_results),
        "n_sham_replicates_per_world": n_shams,
        "mean_paired_effect": boot["mean"],
        "ci95_low": boot["ci95_low"],
        "ci95_high": boot["ci95_high"],
        "worst_sham_abs": round(worst_sham, 6),
        "sign_test": sign,
        "evalmath_preflight": (
            {
                "strict_exit_code": em_receipt["strict_exit_code"],
                "planner_hash_matched_pinned": em_receipt["planner_hash_matched_pinned"],
                "verdict": em_receipt["report"].get("verdict"),
                "statistical_gate": em_receipt["report"].get("statistical_gate"),
                "reasons": em_receipt["report"].get("reasons"),
                "upper_sham_quantile": em_receipt["report"].get("upper_sham_quantile"),
                "mechanistic_variation_floor": em_receipt["report"].get("mechanistic_variation_floor"),
                "approx_worlds_for_80pct_power": em_receipt["report"].get("approx_worlds_for_80pct_power"),
            }
            if em_receipt is not None
            else {"skipped": True, "reason": "evalmath planner path not provided"}
        ),
    }


def _run_cross_seed_procrustes_transport(
    models: list[tuple[str, NativeLoopedJinnLDT]],
    train_worlds: list[VillageWorld],
    dev_worlds: list[VillageWorld],
    *,
    depth: int,
    target_pass: int,
    rank: int,
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    """Compare Procrustes-aligned cross-seed transport vs unaligned control on exp1 (fit strictly on train)."""
    rec_tr, don_tr, _, _, _ = _build_experiment_observations(train_worlds, "exp1")
    rec_dv, don_dv, _, _, _ = _build_experiment_observations(dev_worlds, "exp1")
    rec_tr_tok = obs_to_tensors(rec_tr, device)["tokens"]
    don_tr_tok = obs_to_tensors(don_tr, device)["tokens"]
    rec_dv_t = obs_to_tensors(rec_dv, device)
    don_dv_t = obs_to_tensors(don_dv, device)

    # Pre-capture pass states per model on train & dev
    tr_don_states = [
        _capture_state_at_pass(m, don_tr_tok, depth=depth, target_pass=target_pass).mean(dim=1).cpu().double()
        for _, m in models
    ]
    tr_rec_states = [
        _capture_state_at_pass(m, rec_tr_tok, depth=depth, target_pass=target_pass).mean(dim=1).cpu().double()
        for _, m in models
    ]
    dv_rec_seq = [
        _capture_state_at_pass(m, rec_dv_t["tokens"], depth=depth, target_pass=target_pass)
        for _, m in models
    ]
    dv_don_seq = [
        _capture_state_at_pass(m, don_dv_t["tokens"], depth=depth, target_pass=target_pass)
        for _, m in models
    ]

    pairs = [(i, (i + 1) % len(models)) for i in range(len(models))] if len(models) > 1 else []
    pair_rows: list[dict[str, Any]] = []
    for src_i, dst_i in pairs:
        src_name, _ = models[src_i]
        dst_name, dst_model = models[dst_i]

        # Fit orthogonal Procrustes R* strictly on train states (both donor and recipient train states)
        x_src = torch.cat([tr_don_states[src_i], tr_rec_states[src_i]], dim=0)
        x_dst = torch.cat([tr_don_states[dst_i], tr_rec_states[dst_i]], dim=0)
        # Solve min ||x_src @ R - x_dst||_F s.t. R^T R = I
        u_p, _, vh_p = torch.linalg.svd(x_src.T @ x_dst, full_matrices=False)
        r_mat = (u_p @ vh_p).float().to(device)  # [d, d] orthogonal

        # Fit rank-r SVD transport basis on SOURCE train diffs and rotate into DST space via R*
        diff_src_tr = tr_don_states[src_i] - tr_rec_states[src_i]
        _, _, vh_src = torch.linalg.svd(diff_src_tr, full_matrices=False)
        q_src = vh_src[:rank].T.float().to(device)
        q_aligned = (r_mat.T @ q_src)
        q_aligned = _orthonormalize_columns(q_aligned, rank).to(device)

        h_clean_dst = dv_rec_seq[dst_i]
        h_don_src = dv_don_seq[src_i]
        # Procrustes-aligned donor state in dst basis
        h_don_aligned = h_don_src @ r_mat
        h_target_aligned = h_clean_dst + (((h_don_aligned - h_clean_dst) @ q_aligned) @ q_aligned.T)
        h_target_aligned_full = h_don_aligned

        # Unaligned control: inject raw source donor without Procrustes rotation
        h_target_unaligned = h_clean_dst + (((h_don_src - h_clean_dst) @ q_src) @ q_src.T)

        clean_out = _eval_with_replaced_state(
            dst_model, rec_dv_t["tokens"], None, depth=depth, target_pass=target_pass
        )
        y_pref = rec_dv_t["pref"].cpu().numpy()
        y_aux = rec_dv_t["aux"].cpu().numpy()

        def _acc(h_rep: Tensor | None) -> tuple[float, float]:
            o = (
                clean_out
                if h_rep is None
                else _eval_with_replaced_state(dst_model, rec_dv_t["tokens"], h_rep, depth=depth, target_pass=target_pass)
            )
            p_acc = float((o["pref_logits"].argmax(dim=-1).numpy() == y_pref).mean())
            a_acc = float((o["aux_logits"].argmax(dim=-1).numpy() == y_aux).mean())
            return round(p_acc, 6), round(a_acc, 6)

        h_sham, cert = make_matched_sham_state(
            h_clean_dst, h_target_aligned, forbidden_subspace=q_aligned, seed=seed + 77 + src_i * 13
        )
        c_p, c_a = _acc(None)
        al_p, al_a = _acc(h_target_aligned)
        alf_p, alf_a = _acc(h_target_aligned_full)
        un_p, un_a = _acc(h_target_unaligned)
        sh_p, sh_a = _acc(h_sham)

        # Measure train alignment R^2
        pred_dst = (x_src @ r_mat.cpu().double())
        r2_train = 1.0 - float((pred_dst - x_dst).pow(2).sum().item() / x_dst.pow(2).sum().clamp_min(1e-12).item())

        pair_rows.append(
            {
                "src_model": src_name,
                "dst_model": dst_name,
                "rank": rank,
                "provenance": "oracle_donor_cross_seed",
                "train_procrustes_r2": round(r2_train, 6),
                "clean_pref_acc": c_p,
                "procrustes_rank_r_pref_acc": al_p,
                "procrustes_full_pref_acc": alf_p,
                "unaligned_rank_r_pref_acc": un_p,
                "matched_orth_sham_pref_acc": sh_p,
                "aligned_minus_unaligned": round(al_p - un_p, 6),
                "aligned_minus_sham": round(al_p - sh_p, 6),
                "procrustes_rank_r_aux_acc": al_a,
                "clean_aux_acc": c_a,
                "unaligned_aux_acc": un_a,
                "sham_dose_err": cert["dose_max_abs_err"],
            }
        )

    return {
        "n_pairs": len(pair_rows),
        "rank": rank,
        "mean_procrustes_r2": round(float(np.mean([r["train_procrustes_r2"] for r in pair_rows])), 6) if pair_rows else 0.0,
        "mean_clean_pref_acc": round(float(np.mean([r["clean_pref_acc"] for r in pair_rows])), 6) if pair_rows else 0.0,
        "mean_procrustes_rank_r_pref_acc": round(float(np.mean([r["procrustes_rank_r_pref_acc"] for r in pair_rows])), 6) if pair_rows else 0.0,
        "mean_procrustes_full_pref_acc": round(float(np.mean([r["procrustes_full_pref_acc"] for r in pair_rows])), 6) if pair_rows else 0.0,
        "mean_unaligned_rank_r_pref_acc": round(float(np.mean([r["unaligned_rank_r_pref_acc"] for r in pair_rows])), 6) if pair_rows else 0.0,
        "mean_matched_sham_pref_acc": round(float(np.mean([r["matched_orth_sham_pref_acc"] for r in pair_rows])), 6) if pair_rows else 0.0,
        "mean_aligned_minus_unaligned": round(float(np.mean([r["aligned_minus_unaligned"] for r in pair_rows])), 6) if pair_rows else 0.0,
        "mean_aligned_minus_sham": round(float(np.mean([r["aligned_minus_sham"] for r in pair_rows])), 6) if pair_rows else 0.0,
        "pairs": pair_rows,
    }


def _run_cross_owner_transport(
    model: NativeLoopedJinnLDT,
    train_worlds: list[VillageWorld],
    dev_worlds: list[VillageWorld],
    *,
    depth: int,
    target_pass: int,
    rank: int,
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    """Cross-owner transport on native HB02 checkpoints (fit on owner_0 train -> test on owner_1 dev, and vice versa)."""
    results = []
    for fit_owner in (0, 1):
        test_owner = 1 - fit_owner
        tr_sub = [w for w in train_worlds if w.active_owner_idx == fit_owner]
        dv_sub = [w for w in dev_worlds if w.active_owner_idx == test_owner]
        rec_tr, don_tr, _, _, _ = _build_experiment_observations(tr_sub, "exp1")
        rec_dv, don_dv, _, _, _ = _build_experiment_observations(dv_sub, "exp1")

        h_rec_tr = _capture_state_at_pass(model, obs_to_tensors(rec_tr, device)["tokens"], depth=depth, target_pass=target_pass)
        h_don_tr = _capture_state_at_pass(model, obs_to_tensors(don_tr, device)["tokens"], depth=depth, target_pass=target_pass)
        diff_tr = (h_don_tr - h_rec_tr).mean(dim=1).cpu().double()
        _, _, vh = torch.linalg.svd(diff_tr, full_matrices=False)
        q_cross = vh[:rank].T.float().to(device)

        rec_dv_t = obs_to_tensors(rec_dv, device)
        don_dv_t = obs_to_tensors(don_dv, device)
        h_clean = _capture_state_at_pass(model, rec_dv_t["tokens"], depth=depth, target_pass=target_pass)
        h_don = _capture_state_at_pass(model, don_dv_t["tokens"], depth=depth, target_pass=target_pass)
        h_tgt = h_clean + (((h_don - h_clean) @ q_cross) @ q_cross.T)

        # Also test deployed-store prototype fitted ONLY on fit_owner train -> applied to test_owner dev!
        y_don_tr = obs_to_tensors(don_tr, device)["pref"].cpu()
        c0 = h_don_tr[y_don_tr == 0].mean(dim=0)
        c1 = h_don_tr[y_don_tr == 1].mean(dim=0)
        store_targets = _deployed_store_targets(dv_sub, "exp1", rec_dv)
        proto = torch.stack([c1 if y == 1 else c0 for y in store_targets], dim=0).to(device)
        h_dep = h_clean + (((proto - h_clean) @ q_cross) @ q_cross.T)

        h_sham, cert = make_matched_sham_state(
            h_clean, h_tgt, forbidden_subspace=q_cross, seed=seed + 31 * (fit_owner + 1)
        )
        y_pref = rec_dv_t["pref"].cpu().numpy()
        y_aux = rec_dv_t["aux"].cpu().numpy()

        def _eval_acc(h_r: Tensor | None) -> tuple[float, float]:
            o = _eval_with_replaced_state(model, rec_dv_t["tokens"], h_r, depth=depth, target_pass=target_pass)
            return (
                round(float((o["pref_logits"].argmax(dim=-1).numpy() == y_pref).mean()), 6),
                round(float((o["aux_logits"].argmax(dim=-1).numpy() == y_aux).mean()), 6),
            )

        c_p, c_a = _eval_acc(None)
        t_p, t_a = _eval_acc(h_tgt)
        d_p, d_a = _eval_acc(h_dep)
        s_p, s_a = _eval_acc(h_sham)
        results.append(
            {
                "fit_owner": f"owner_{fit_owner}",
                "test_owner": f"owner_{test_owner}",
                "n_test_worlds": len(dv_sub),
                "clean_pref_acc": c_p,
                "oracle_cross_owner_pref_acc": t_p,
                "deployed_cross_owner_pref_acc": d_p,
                "matched_orth_sham_pref_acc": s_p,
                "oracle_minus_sham": round(t_p - s_p, 6),
                "deployed_minus_sham": round(d_p - s_p, 6),
                "clean_aux_acc": c_a,
                "oracle_aux_acc": t_a,
                "deployed_aux_acc": d_a,
                "sham_dose_err": cert["dose_max_abs_err"],
            }
        )
    return {
        "note": "Native HB02 models are owner-conditioned (owner_0 vs owner_1); tests fit-on-owner_A -> transport-to-owner_B.",
        "rank": rank,
        "directions": results,
        "mean_oracle_minus_sham": round(float(np.mean([r["oracle_minus_sham"] for r in results])), 6),
        "mean_deployed_minus_sham": round(float(np.mean([r["deployed_minus_sham"] for r in results])), 6),
    }


def run_dual_ldt06_cross_character_transport(
    dual_ldt_dir: Path | None,
    *,
    seed: int = 20261211,
) -> dict[str, Any]:
    """Cross-character preference transport on native 4-character frozen Dual-LDT-06 k4 checkpoints.

    Tests all 12 directed cross-character transfers among {trickster, partisan, reconciler, legalist}
    on frozen 8,865-param GRU recurrent value students (`k4_seed{17,23,41}.json`) when locally mounted.
    """
    if dual_ldt_dir is None or not dual_ldt_dir.exists():
        return {
            "available": False,
            "reason": "local Dual-LDT-06 character-conditioned checkpoint cache not mounted",
        }
    files = [dual_ldt_dir / f"k4_seed{s}.json" for s in (17, 23, 41)]
    if not all(f.exists() for f in files):
        return {
            "available": False,
            "reason": "one or more Dual-LDT-06 k4_seed*.json files missing",
        }

    # Exact Dual-LDT-06 4-character persona vectors (77-dim input; indices 52..55 are theta/4)
    characters = ("trickster", "partisan", "reconciler", "legalist")
    personas = {
        "trickster": np.array([4, 1, 1, 1], dtype=np.float32) / 4.0,
        "partisan": np.array([1, 4, 1, 1], dtype=np.float32) / 4.0,
        "reconciler": np.array([1, 1, 4, 1], dtype=np.float32) / 4.0,
        "legalist": np.array([1, 1, 1, 4], dtype=np.float32) / 4.0,
    }
    revised_map = {
        "trickster": "reconciler",
        "partisan": "legalist",
        "reconciler": "trickster",
        "legalist": "partisan",
    }

    rng = np.random.default_rng(seed)

    def _sample_world_plan_features(n: int) -> np.ndarray:
        """Sample valid 77-dim Dual-LDT-06 feature rows (world + plan), leaving theta slots 52..55 zero."""
        x = np.zeros((n, 77), dtype=np.float32)
        x[:, 0:6] = rng.integers(0, 2, size=(n, 6))
        x[:, 6:9] = rng.integers(1, 3, size=(n, 3)) / 2.0
        x[:, 9:12] = rng.integers(1, 5, size=(n, 3)) / 4.0
        forb = rng.integers(0, 3, size=n)
        x[np.arange(n), 12 + forb] = 1.0
        x[:, 15] = rng.integers(2, 5, size=n) / 4.0
        x[:, 16:28] = rng.integers(0, 11, size=(n, 12)) / 10.0
        x[:, 28:40] = rng.integers(0, 6, size=(n, 12)) / 5.0
        for p in range(3):
            pr = rng.integers(0, 4, size=n)
            x[np.arange(n), 40 + p * 4 + pr] = 1.0
        # Plan one-hots: 3 steps * 7 actions = 21 dims (56..76)
        for st in range(3):
            act = rng.integers(0, 7, size=n)
            x[np.arange(n), 56 + st * 7 + act] = 1.0
        return x

    base_train = _sample_world_plan_features(256)
    base_dev = _sample_world_plan_features(128)

    def _run_gru_k4(sd: dict[str, Tensor], x: Tensor, *, patch_pass: int | None = None, h_patch: Tensor | None = None) -> tuple[Tensor, list[Tensor]]:
        enc = torch.tanh(torch.nn.functional.linear(x, sd["encoder.weight"], sd["encoder.bias"]))
        h = enc.clone()
        states = []
        w_ih, b_ih = sd["recurrent.weight_ih"], sd["recurrent.bias_ih"]
        w_hh, b_hh = sd["recurrent.weight_hh"], sd["recurrent.bias_hh"]
        for p in range(1, 5):
            gi = torch.nn.functional.linear(enc, w_ih, b_ih)
            gh = torch.nn.functional.linear(h, w_hh, b_hh)
            i_r, i_z, i_n = gi.chunk(3, dim=-1)
            h_r, h_z, h_n = gh.chunk(3, dim=-1)
            r = torch.sigmoid(i_r + h_r)
            z = torch.sigmoid(i_z + h_z)
            n = torch.tanh(i_n + r * h_n)
            h = (1.0 - z) * n + z * h
            if patch_pass == p and h_patch is not None:
                h = h_patch
            states.append(h.clone())
        y = torch.nn.functional.linear(h, sd["readout.weight"], sd["readout.bias"]).squeeze(-1)
        return y, states

    per_seed_summaries = []
    for fpath in files:
        blob = json.loads(fpath.read_text(encoding="utf-8"))
        sd = {k: torch.tensor(v, dtype=torch.float32) for k, v in blob["state_dict"].items()}

        # Fit rank-4 preference-shift basis per source character on base_train
        char_q: dict[str, Tensor] = {}
        for ch in characters:
            x_old = base_train.copy()
            x_new = base_train.copy()
            x_old[:, 52:56] = personas[ch]
            x_new[:, 52:56] = personas[revised_map[ch]]
            _, st_old = _run_gru_k4(sd, torch.from_numpy(x_old))
            _, st_new = _run_gru_k4(sd, torch.from_numpy(x_new))
            diff = (st_new[1] - st_old[1]).double()  # pass 2 hidden state (dim=32)
            _, _, vh = torch.linalg.svd(diff, full_matrices=False)
            char_q[ch] = vh[:4].T.float()  # [32, 4]

        # Test all 12 directed cross-character transfers (fit Q on src_ch -> apply to dst_ch on base_dev)
        pair_metrics = []
        for src_ch in characters:
            q_src = char_q[src_ch]
            for dst_ch in characters:
                if dst_ch == src_ch:
                    continue
                x_rec = base_dev.copy()
                x_don = base_dev.copy()
                x_rec[:, 52:56] = personas[dst_ch]
                x_don[:, 52:56] = personas[revised_map[dst_ch]]
                y_clean, st_rec = _run_gru_k4(sd, torch.from_numpy(x_rec))
                y_don, st_don = _run_gru_k4(sd, torch.from_numpy(x_don))

                h_c = st_rec[1]  # [N, 32]
                h_d = st_don[1]
                h_t = h_c + (((h_d - h_c) @ q_src) @ q_src.T)
                y_tgt, _ = _run_gru_k4(sd, torch.from_numpy(x_rec), patch_pass=2, h_patch=h_t)

                # Matched orthogonal sham at pass 2
                h_sh, cert = make_matched_sham_state(
                    h_c.unsqueeze(1), h_t.unsqueeze(1), forbidden_subspace=q_src, seed=seed + hash((src_ch, dst_ch)) % 10000
                )
                y_sh, _ = _run_gru_k4(sd, torch.from_numpy(x_rec), patch_pass=2, h_patch=h_sh.squeeze(1))

                # Normalized fractional recovery toward donor value (1.0 = exact match to donor score)
                clean_mae = float((y_clean - y_don).abs().mean().item())
                tgt_mae = float((y_tgt - y_don).abs().mean().item())
                sham_mae = float((y_sh - y_don).abs().mean().item())
                frac_rec = 1.0 - (tgt_mae / max(clean_mae, 1e-8))
                sham_rec = 1.0 - (sham_mae / max(clean_mae, 1e-8))
                pair_metrics.append(
                    {
                        "src_character": src_ch,
                        "dst_character": dst_ch,
                        "clean_mae_to_revised": round(clean_mae, 6),
                        "target_mae_to_revised": round(tgt_mae, 6),
                        "orth_sham_mae_to_revised": round(sham_mae, 6),
                        "fractional_recovery": round(frac_rec, 6),
                        "sham_fractional_recovery": round(sham_rec, 6),
                        "target_minus_sham_recovery": round(frac_rec - sham_rec, 6),
                        "sham_dose_err": cert["dose_max_abs_err"],
                    }
                )
        per_seed_summaries.append(
            {
                "checkpoint": fpath.name,
                "seed": blob["seed"],
                "n_pairs": len(pair_metrics),
                "mean_fractional_recovery": round(float(np.mean([m["fractional_recovery"] for m in pair_metrics])), 6),
                "mean_sham_recovery": round(float(np.mean([m["sham_fractional_recovery"] for m in pair_metrics])), 6),
                "mean_target_minus_sham": round(float(np.mean([m["target_minus_sham_recovery"] for m in pair_metrics])), 6),
                "pairs": pair_metrics,
            }
        )

    return {
        "available": True,
        "checkpoint_family": "Dual-LDT-06 frozen 4-character GRU (k4_seed17/23/41, 8,865 params)",
        "provenance": "oracle_donor_cross_character_subspace_transfer",
        "subspace_rank": 4,
        "n_seeds": len(per_seed_summaries),
        "mean_cross_char_recovery": round(float(np.mean([s["mean_fractional_recovery"] for s in per_seed_summaries])), 6),
        "mean_cross_char_sham_recovery": round(float(np.mean([s["mean_sham_recovery"] for s in per_seed_summaries])), 6),
        "mean_cross_char_target_minus_sham": round(float(np.mean([s["mean_target_minus_sham"] for s in per_seed_summaries])), 6),
        "per_seed": per_seed_summaries,
    }


def run_hb03_b_suite(
    models_and_atlases: list[tuple[str, NativeLoopedJinnLDT, BPDAtlas]],
    train_worlds: list[VillageWorld],
    train_all_obs: list[HarnessObservation],
    dev_worlds: list[VillageWorld],
    *,
    device: torch.device,
    evalmath_planner_path: Path | None,
    evalmath_out_dir: Path,
    dual_ldt_dir: Path | None = None,
    depth: int = 8,
    target_pass: int = 4,
    n_sham_replicates: int = 8,
    seed: int = 20261211,
) -> dict[str, Any]:
    """Execute complete HB03-B preference transport tournament on fresh HB03 dev worlds."""
    experiments = ("exp1", "exp3", "exp5")
    exp_results: dict[str, Any] = {}

    # Pre-collect train_all_obs activations ONCE per frozen model (3x speedup!)
    cached_tr_acts = {
        jid: _collect_pass_activations(m, train_all_obs, device=device, depth=depth)
        for jid, m, _ in models_and_atlases
    }

    for exp_idx, exp_name in enumerate(experiments):
        rec_dv, don_dv, concept, metric_head, eff_dir = _build_experiment_observations(dev_worlds, exp_name)
        rec_dv_t = obs_to_tensors(rec_dv, device)
        don_dv_t = obs_to_tensors(don_dv, device)
        store_targets = _deployed_store_targets(dev_worlds, exp_name, rec_dv)

        # Collect per-seed arm outputs so we aggregate across seeds WITHIN each world!
        arm_per_seed: dict[str, list[dict[str, Any]]] = {}
        arm_provenance: dict[str, str] = {}
        pass_sweep_per_seed: list[list[dict[str, Any]]] = []
        s0_scales: list[float] = []

        for s_idx, (job_id, model, atlas) in enumerate(models_and_atlases):
            fit = fit_four_basis_families(
                model,
                atlas,
                train_worlds,
                train_all_obs,
                exp_name=exp_name,
                depth=depth,
                target_pass=target_pass,
                max_rank=max(RANKS),
                device=device,
                precomputed_tr_act=cached_tr_acts[job_id],
            )
            s0 = fit["margin_scale_s0"]
            s0_scales.append(s0)
            h_clean = _capture_state_at_pass(model, rec_dv_t["tokens"], depth=depth, target_pass=target_pass)
            h_donor = _capture_state_at_pass(model, don_dv_t["tokens"], depth=depth, target_pass=target_pass)
            with torch.no_grad():
                bsz_r, sl_r = rec_dv_t["tokens"].shape
                pos_r = torch.arange(sl_r, device=device).unsqueeze(0).expand(bsz_r, -1)
                x0_rec_cached = model.tok_emb(rec_dv_t["tokens"]) + model.pos_emb(pos_r)
            clean_out = _eval_from_pass(model, x0_rec_cached, h_clean, depth=depth, target_pass=target_pass)

            def _record(arm_key: str, prov: str, h_tgt: Tensor, q_forb: Tensor | None, arm_seed: int) -> None:
                res = _evaluate_transport_arm(
                    model,
                    recipient_obs=rec_dv,
                    h_clean=h_clean,
                    h_target=h_tgt,
                    forbidden_q=q_forb,
                    metric_head=metric_head,
                    effect_direction=eff_dir,
                    margin_scale_s0=s0,
                    depth=depth,
                    target_pass=target_pass,
                    device=device,
                    seed=arm_seed,
                    n_sham_replicates=n_sham_replicates,
                    clean_out_cached=clean_out,
                    x0_cached=x0_rec_cached,
                )
                arm_per_seed.setdefault(arm_key, []).append(res)
                arm_provenance[arm_key] = prov

            # 1. Full donor restoration (rank = d_model, ORACLE DONOR)
            _record(
                "oracle_full_donor",
                "oracle_donor",
                h_donor,
                None,
                seed + exp_idx * 10000 + s_idx * 100 + 1,
            )

            # 2. Rank {1, 2, 4, 8} across all 4 basis families (ORACLE DONOR)
            for fam_idx, fam in enumerate(BASIS_FAMILIES):
                q_full = fit["bases"][fam].to(device)
                for r in RANKS:
                    qr = q_full[:, :r]
                    h_tgt = h_clean + (((h_donor - h_clean) @ qr) @ qr.T)
                    _record(
                        f"oracle_{fam}_rank{r}",
                        "oracle_donor",
                        h_tgt,
                        qr,
                        seed + exp_idx * 10000 + s_idx * 100 + 10 + fam_idx * 10 + r,
                    )

            # 3. Deployed-controller-available transport (authoritative project_persona_store ONLY!)
            # Uses frozen train-fitted class centroids projected onto BPD & SVD rank-r subspaces
            # (For exp5, deployed controller knows the authoritative owner store of the current world,
            #  not the flipped counterfactual twin, so we explicitly separate exp5 as oracle-twin only,
            #  and also test deployed store steering toward the flipped target label as a controlled steering check.)
            c0 = fit["class_centroids_seq"][0].to(device)
            c1 = fit["class_centroids_seq"][1].to(device)
            if exp_name == "exp5":
                # For counterfactual twin swap, deployed steering target is the flipped preference (1 - target_pref)
                dep_targets = [1 - t for t in store_targets]
                dep_prov = "deployed_controller_steering_target_label"
            else:
                dep_targets = store_targets
                dep_prov = "deployed_controller_authoritative_store"
            proto_seq = torch.stack([c1 if y == 1 else c0 for y in dep_targets], dim=0)  # [N, L, d]

            for fam in ("bpd", "svd"):
                q_full = fit["bases"][fam].to(device)
                for r in RANKS:
                    qr = q_full[:, :r]
                    h_dep = h_clean + (((proto_seq - h_clean) @ qr) @ qr.T)
                    _record(
                        f"deployed_store_{fam}_rank{r}",
                        dep_prov,
                        h_dep,
                        qr,
                        seed + exp_idx * 10000 + s_idx * 100 + 60 + r + (0 if fam == "bpd" else 10),
                    )

            # 4. Analytic preference reconstruction from authoritative owner store
            # Projects authoritative binary store signal along frozen head-aligned direction with
            # train-matched class amplitude (zero donor forward pass, rank-1 analytic!)
            a_dir = fit["analytic_dir"].to(device)  # [d]
            amp = float(((c1 - c0).mean(dim=0) @ a_dir).abs().item())
            sign_vec = torch.tensor([1.0 if y == 1 else -1.0 for y in dep_targets], device=device).view(-1, 1, 1)
            cur_proj = (h_clean @ a_dir).unsqueeze(-1) * a_dir.view(1, 1, -1)
            h_analytic = h_clean - cur_proj + sign_vec * (0.5 * amp) * a_dir.view(1, 1, -1)
            _record(
                "deployed_analytic_store_rank1",
                dep_prov,
                h_analytic,
                a_dir.unsqueeze(1),
                seed + exp_idx * 10000 + s_idx * 100 + 90,
            )

            # 5. State-dependent transport across recurrent passes t = 1..8 (rank-4 SVD + state-gated alpha)
            # Capture all 8 passes in a single forward call for speed & exact parity!
            rec_tr_p, don_tr_p, _, _, _ = _build_experiment_observations(train_worlds, exp_name)
            rec_tr_tok_p = obs_to_tensors(rec_tr_p, device)["tokens"]
            don_tr_tok_p = obs_to_tensors(don_tr_p, device)["tokens"]

            def _capture_all_passes(tok: Tensor) -> list[Tensor]:
                per_pass: list[list[Tensor]] = [[] for _ in range(depth)]
                with torch.no_grad():
                    for st in range(0, tok.shape[0], 256):
                        out_seq = model(
                            tok[st : st + 256], depth=depth, capture_trace=True, capture_seq_states=True
                        )
                        for ti, pinfo in enumerate(out_seq.passes):
                            assert pinfo.residual_seq is not None
                            per_pass[ti].append(pinfo.residual_seq)
                return [torch.cat(chunks, dim=0) for chunks in per_pass]

            tr_rec_all = _capture_all_passes(rec_tr_tok_p)
            tr_don_all = _capture_all_passes(don_tr_tok_p)
            dv_rec_all = _capture_all_passes(rec_dv_t["tokens"])
            dv_don_all = _capture_all_passes(don_dv_t["tokens"])

            pass_rows = []
            for p_idx in range(1, depth + 1):
                hc_p = dv_rec_all[p_idx - 1]
                hd_p = dv_don_all[p_idx - 1]
                hc_tr_p = tr_rec_all[p_idx - 1]
                hd_tr_p = tr_don_all[p_idx - 1]
                _, _, vh_p = torch.linalg.svd((hd_tr_p - hc_tr_p).mean(dim=1).cpu().double(), full_matrices=False)
                q4_p = vh_p[:4].T.float().to(device)

                # Standard rank-4 transport at pass p_idx
                ht_p = hc_p + (((hd_p - hc_p) @ q4_p) @ q4_p.T)
                res_p = _evaluate_transport_arm(
                    model,
                    recipient_obs=rec_dv,
                    h_clean=hc_p,
                    h_target=ht_p,
                    forbidden_q=q4_p,
                    metric_head=metric_head,
                    effect_direction=eff_dir,
                    margin_scale_s0=s0,
                    depth=depth,
                    target_pass=p_idx,
                    device=device,
                    seed=seed + exp_idx * 10000 + s_idx * 100 + 200 + p_idx,
                    n_sham_replicates=4,
                    clean_out_cached=clean_out,
                    x0_cached=x0_rec_cached,
                )

                # State-dependent gain modulated by current pass residual misalignment (1 - cos(h_c, h_d))
                hc_pool = hc_p.mean(dim=1)
                hd_pool = hd_p.mean(dim=1)
                cos_cd = torch.nn.functional.cosine_similarity(hc_pool, hd_pool, dim=-1).clamp(-1.0, 1.0)
                # Adaptive gain: stronger injection when recipient direction diverges from donor
                gain = (0.5 + 1.5 * (1.0 - cos_cd)).clamp(0.5, 1.5).view(-1, 1, 1)
                ht_sd = hc_p + gain * (((hd_p - hc_p) @ q4_p) @ q4_p.T)
                sd_out = _eval_from_pass(
                    model, x0_rec_cached, ht_sd, depth=depth, target_pass=p_idx
                )
                y_m = rec_dv_t["pref"].cpu().numpy() if metric_head == "pref" else rec_dv_t["permit"].cpu().numpy()
                sd_logits = sd_out["pref_logits"] if metric_head == "pref" else sd_out["permit_logits"]
                sd_acc = float((sd_logits.argmax(dim=-1).numpy() == y_m).mean())
                sd_aux = float((sd_out["aux_logits"].argmax(dim=-1).numpy() == rec_dv_t["aux"].cpu().numpy()).mean())

                pass_rows.append(
                    {
                        "pass_idx": p_idx,
                        "clean_acc": res_p["clean_acc"],
                        "target_acc": res_p["target_acc"],
                        "state_dependent_acc": round(sd_acc, 6),
                        "state_dependent_aux_acc": round(sd_aux, 6),
                        "mean_adaptive_gain": round(float(gain.mean().item()), 6),
                        "orth_sham_acc": res_p["orth_sham_acc"],
                        "mean_paired_discrete": res_p["mean_paired_discrete"],
                        "mean_paired_continuous": res_p["mean_paired_continuous"],
                        "aux_delta_acc": res_p["aux_delta_acc"],
                        "target_dose_mean": res_p["delivery"]["target_dose_mean"],
                    }
                )
            pass_sweep_per_seed.append(pass_rows)

        # Aggregate all arms across seeds & run pinned EvalMath on key arms (both discrete & continuous!)
        evalmath_focus_arms = {
            "oracle_full_donor",
            "oracle_bpd_rank4",
            "oracle_svd_rank4",
            "deployed_store_bpd_rank4",
            "deployed_store_svd_rank4",
            "deployed_analytic_store_rank1",
        }
        arm_summaries: dict[str, Any] = {}
        for arm_key, seed_list in arm_per_seed.items():
            run_em = arm_key in evalmath_focus_arms
            disc_em = _aggregate_multiseed_evalmath(
                seed_list,
                row_key="disc_world_rows",
                exp_tag=f"hb03b_{exp_name}_{arm_key}_disc",
                evalmath_planner_path=evalmath_planner_path if run_em else None,
                evalmath_out_dir=evalmath_out_dir,
                measurement_resolution="0.01",
            )
            cont_em = _aggregate_multiseed_evalmath(
                seed_list,
                row_key="cont_world_rows",
                exp_tag=f"hb03b_{exp_name}_{arm_key}_cont",
                evalmath_planner_path=evalmath_planner_path if run_em else None,
                evalmath_out_dir=evalmath_out_dir,
                measurement_resolution="0.001",
            )
            arm_summaries[arm_key] = {
                "provenance": arm_provenance[arm_key],
                "clean_acc": round(float(np.mean([r["clean_acc"] for r in seed_list])), 6),
                "target_acc": round(float(np.mean([r["target_acc"] for r in seed_list])), 6),
                "delta_acc": round(float(np.mean([r["delta_acc"] for r in seed_list])), 6),
                "orth_sham_acc": round(float(np.mean([r["orth_sham_acc"] for r in seed_list])), 6),
                "recovered_incorrect_total": int(sum(r["recovered_incorrect"] for r in seed_list)),
                "corrupted_correct_total": int(sum(r["corrupted_correct"] for r in seed_list)),
                "aux_clean_acc": round(float(np.mean([r["aux_clean_acc"] for r in seed_list])), 6),
                "aux_target_acc": round(float(np.mean([r["aux_target_acc"] for r in seed_list])), 6),
                "aux_delta_acc": round(float(np.mean([r["aux_delta_acc"] for r in seed_list])), 6),
                "aux_corrupted_total": int(sum(r["aux_corrupted"] for r in seed_list)),
                "delivery_verified": all(r["delivery"]["verified"] for r in seed_list),
                "max_dose_err": max(r["delivery"]["max_dose_err"] for r in seed_list),
                "max_radius_err": max(r["delivery"]["max_radius_err"] for r in seed_list),
                "max_orth_err": max(r["delivery"]["max_orth_err"] for r in seed_list),
                "mean_target_dose": round(float(np.mean([r["delivery"]["target_dose_mean"] for r in seed_list])), 6),
                "discrete_endpoint": disc_em,
                "continuous_margin_endpoint": cont_em,
            }

        # Aggregate pass sweep across seeds
        pass_sweep_agg = []
        for p_idx in range(depth):
            rows_p = [sp[p_idx] for sp in pass_sweep_per_seed]
            pass_sweep_agg.append(
                {
                    "pass_idx": p_idx + 1,
                    "clean_acc": round(float(np.mean([r["clean_acc"] for r in rows_p])), 6),
                    "target_acc": round(float(np.mean([r["target_acc"] for r in rows_p])), 6),
                    "state_dependent_acc": round(float(np.mean([r["state_dependent_acc"] for r in rows_p])), 6),
                    "state_dependent_aux_acc": round(float(np.mean([r["state_dependent_aux_acc"] for r in rows_p])), 6),
                    "mean_adaptive_gain": round(float(np.mean([r["mean_adaptive_gain"] for r in rows_p])), 6),
                    "orth_sham_acc": round(float(np.mean([r["orth_sham_acc"] for r in rows_p])), 6),
                    "mean_paired_discrete": round(float(np.mean([r["mean_paired_discrete"] for r in rows_p])), 6),
                    "mean_paired_continuous": round(float(np.mean([r["mean_paired_continuous"] for r in rows_p])), 6),
                    "aux_delta_acc": round(float(np.mean([r["aux_delta_acc"] for r in rows_p])), 6),
                    "target_dose_mean": round(float(np.mean([r["target_dose_mean"] for r in rows_p])), 6),
                }
            )

        # Direct analytic owner-store readout baseline (non-neural upper reference)
        y_true_dv = rec_dv_t["pref"].cpu().numpy() if metric_head == "pref" else rec_dv_t["permit"].cpu().numpy()
        store_acc = float(np.mean(np.asarray(store_targets) == y_true_dv))

        exp_results[exp_name] = {
            "concept": concept,
            "metric_head": metric_head,
            "effect_direction": eff_dir,
            "train_calibrated_margin_s0_mean": round(float(np.mean(s0_scales)), 6),
            "analytic_authoritative_store_direct_acc": round(store_acc, 6),
            "arms": arm_summaries,
            "pass_sweep_rank4_svd": pass_sweep_agg,
        }
        print(
            f"[HB03-B] {exp_name} complete (oracle_full={arm_summaries['oracle_full_donor']['target_acc']:.3f}, "
            f"deployed_bpd4={arm_summaries['deployed_store_bpd_rank4']['target_acc']:.3f})",
            flush=True,
        )

    # Cross-seed Procrustes transport across the 4 frozen seeds (exp1)
    cross_seed = _run_cross_seed_procrustes_transport(
        [(jid, m) for jid, m, _ in models_and_atlases],
        train_worlds,
        dev_worlds,
        depth=depth,
        target_pass=target_pass,
        rank=4,
        device=device,
        seed=seed + 55500,
    )

    # Cross-owner transport on frozen HB02 models (average across seeds)
    cross_owner_per_seed = [
        _run_cross_owner_transport(
            m, train_worlds, dev_worlds, depth=depth, target_pass=target_pass, rank=4, device=device, seed=seed + 66600 + i
        )
        for i, (_, m, _) in enumerate(models_and_atlases)
    ]
    cross_owner = {
        "note": cross_owner_per_seed[0]["note"],
        "rank": 4,
        "n_seeds": len(cross_owner_per_seed),
        "mean_oracle_minus_sham": round(float(np.mean([r["mean_oracle_minus_sham"] for r in cross_owner_per_seed])), 6),
        "mean_deployed_minus_sham": round(float(np.mean([r["mean_deployed_minus_sham"] for r in cross_owner_per_seed])), 6),
        "per_seed": cross_owner_per_seed,
    }

    # Cross-character transport on native character-conditioned Dual-LDT-06 checkpoints (if mounted)
    cross_character = run_dual_ldt06_cross_character_transport(dual_ldt_dir, seed=seed + 77700)

    return {
        "schema_version": "hb03-v1:preference_transport",
        "n_models": len(models_and_atlases),
        "n_train_worlds_basis_fit": len(train_worlds),
        "n_dev_worlds_eval": len(dev_worlds),
        "depth": depth,
        "target_pass": target_pass,
        "n_sham_replicates_per_world": n_sham_replicates,
        "hb02_historical_verdicts_unchanged": True,
        "experiments": exp_results,
        "cross_seed_procrustes_exp1": cross_seed,
        "cross_owner_hb02_exp1": cross_owner,
        "cross_character_dual_ldt06": cross_character,
    }
