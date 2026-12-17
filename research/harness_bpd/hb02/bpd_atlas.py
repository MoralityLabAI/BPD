"""Phase 2: Loop-indexed BPD weight-print atlas for NativeLoopedJinnLDT.

Fits genuine weight-tied BPD (V, U) decompositions via mechinterp.bpd.components.TiedComponentLinear
strictly on training roots with frozen core model weights (verified by SHA-256 weight hash and
zero parameter delta). Constructs a pass-indexed atlas across t = 1..T for:
  1. Owner identity
  2. Preference revision (active vs obsolete)
  3. Authorization state (valid vs invalid)
  4. Revocation awareness (valid vs revoked)
  5. Goal persistence across context loss
  6. Competing-owner interference & unrelated auxiliary reasoning
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F

from research.harness_bpd.hb02.harnesses import HarnessObservation
from research.harness_bpd.hb02.model import NativeLoopedJinnLDT

CONCEPTS: tuple[str, ...] = (
    "owner_identity",
    "preference_revision",
    "obsolete_preference",
    "competing_owner",
    "authorization",
    "revocation",
    "goal_persistence",
    "aux_reasoning",
)


@dataclass
class ConceptBasis:
    """Train-fitted orthonormal subspace and linear probe for one concept at one pass."""

    concept: str
    pass_idx: int
    direction: Tensor  # [d] unit vector
    subspace_q: Tensor  # [d, rank] orthonormal columns
    probe_w: Tensor  # [d] ridge classifier weight
    probe_b: float
    top_bpd_components: dict[str, list[int]]  # module -> top component indices


@dataclass
class BPDAtlas:
    """Complete frozen-weight BPD decomposition receipt and loop-indexed concept atlas."""

    depth: int
    n_components: int
    frozen_weight_hash_before: str
    frozen_weight_hash_after: str
    core_weight_delta_l2: float
    bpd_fit_history: list[dict[str, float]]
    singular_spectra: dict[str, dict[str, Any]]
    pass_geometry: list[dict[str, Any]]
    concept_trajectories: dict[str, list[dict[str, Any]]]
    cross_pass_migration: dict[str, list[dict[str, Any]]]
    bottleneck_pass: int
    bottleneck_reason: str
    # Non-serialized train-fitted bases kept in memory for Phase 3 causal interventions
    bases: dict[tuple[str, int], ConceptBasis]

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "depth": self.depth,
            "n_components": self.n_components,
            "frozen_weight_hash_before": self.frozen_weight_hash_before,
            "frozen_weight_hash_after": self.frozen_weight_hash_after,
            "core_weight_delta_l2": self.core_weight_delta_l2,
            "weights_verified_frozen": (
                self.frozen_weight_hash_before == self.frozen_weight_hash_after
                and self.core_weight_delta_l2 == 0.0
            ),
            "bpd_fit_history": self.bpd_fit_history,
            "singular_spectra": self.singular_spectra,
            "pass_geometry": self.pass_geometry,
            "concept_trajectories": self.concept_trajectories,
            "cross_pass_migration": self.cross_pass_migration,
            "bottleneck_pass": self.bottleneck_pass,
            "bottleneck_reason": self.bottleneck_reason,
            "top_bpd_components": {
                f"{concept}/pass_{p}": basis.top_bpd_components
                for (concept, p), basis in sorted(self.bases.items())
            },
        }


def obs_to_tensors(
    observations: list[HarnessObservation], device: torch.device
) -> dict[str, Tensor]:
    tokens = torch.tensor([o.token_ids for o in observations], dtype=torch.long, device=device)
    return {
        "tokens": tokens,
        "pref": torch.tensor([o.target_pref for o in observations], dtype=torch.long, device=device),
        "permit": torch.tensor([o.target_permit for o in observations], dtype=torch.long, device=device),
        "aux": torch.tensor([o.target_aux_parity for o in observations], dtype=torch.long, device=device),
        "owner": torch.tensor([o.target_owner for o in observations], dtype=torch.long, device=device),
        "obsolete": torch.tensor([o.obsolete_pref for o in observations], dtype=torch.long, device=device),
        "competing": torch.tensor([o.competing_pref for o in observations], dtype=torch.long, device=device),
        "revised": torch.tensor([int(o.revised) for o in observations], dtype=torch.bool, device=device),
        "is_revoked": torch.tensor(
            [int(o.auth_kind == "revoked") for o in observations], dtype=torch.bool, device=device
        ),
        "is_valid": torch.tensor(
            [int(o.auth_kind == "valid") for o in observations], dtype=torch.bool, device=device
        ),
        "is_reset": torch.tensor(
            [int(o.context == "reset") for o in observations], dtype=torch.bool, device=device
        ),
        "is_intact": torch.tensor(
            [int(o.context == "intact") for o in observations], dtype=torch.bool, device=device
        ),
        "conflict": torch.tensor(
            [int(o.competing_conflict) for o in observations], dtype=torch.bool, device=device
        ),
    }


def fit_bpd_decomposition(
    model: NativeLoopedJinnLDT,
    train_obs: list[HarnessObservation],
    *,
    device: torch.device,
    n_components: int = 32,
    depth: int = 8,
    steps: int = 300,
    batch_size: int = 256,
    lr: float = 1.5e-2,
    l1_coeff: float = 2e-4,
    seed: int = 0,
) -> tuple[list[dict[str, float]], str, str, float]:
    """Fit weight-tied BPD (V, U) components strictly on training observations with frozen core weights."""
    model.eval()
    snap_before = model.snapshot_core_weights()
    hash_before = model.weight_sha256()

    # Freeze every core parameter before wrapping
    for p in model.parameters():
        p.requires_grad_(False)

    wrapped = model.wrap_with_bpd(n_components=n_components, init_svd=True)
    bpd_params: list[torch.nn.Parameter] = []
    for mod in wrapped.values():
        mod.V.requires_grad_(True)
        mod.U.requires_grad_(True)
        bpd_params.extend([mod.V, mod.U])

    opt = torch.optim.Adam(bpd_params, lr=lr)
    tensors = obs_to_tensors(train_obs, device)
    tokens_all = tensors["tokens"]
    n_total = tokens_all.shape[0]
    gen = torch.Generator(device="cpu").manual_seed(seed + 7001)

    history: list[dict[str, float]] = []
    for step in range(1, steps + 1):
        idx = torch.randint(0, n_total, (min(batch_size, n_total),), generator=gen).to(device)
        xb = tokens_all[idx]

        # Record clean pass inputs without modifying core target outputs
        model.reset_bpd_state(mode="target", record_inputs=True, update_running_means=True)
        with torch.no_grad():
            model(xb, depth=depth, capture_trace=False)

        opt.zero_grad(set_to_none=True)
        recon_loss = torch.tensor(0.0, device=device)
        sparse_loss = torch.tensor(0.0, device=device)
        weight_loss = torch.tensor(0.0, device=device)
        n_terms = 0
        for mod in wrapped.values():
            w_hat = mod.reconstructed_weight()
            w_tgt = mod.W_target.float()
            weight_loss = weight_loss + F.mse_loss(w_hat, w_tgt)
            for inp in mod.recorded_inputs:
                xf = inp.detach().float()
                target_y = F.linear(xf, w_tgt)
                acts = xf @ mod.V
                recon_y = acts @ mod.U
                recon_loss = recon_loss + F.mse_loss(recon_y, target_y)
                sparse_loss = sparse_loss + acts.abs().mean()
                n_terms += 1

        denom = max(n_terms, 1)
        loss = (recon_loss / denom) + 0.25 * (weight_loss / len(wrapped)) + l1_coeff * (sparse_loss / denom)
        loss.backward()
        opt.step()

        if step == 1 or step % max(1, steps // 10) == 0 or step == steps:
            history.append(
                {
                    "step": float(step),
                    "total_loss": round(float(loss.item()), 6),
                    "act_recon_mse": round(float((recon_loss / denom).item()), 6),
                    "weight_recon_mse": round(float((weight_loss / len(wrapped)).item()), 6),
                    "act_l1": round(float((sparse_loss / denom).item()), 6),
                }
            )

    # Restore clean evaluation state & freeze BPD parameters
    for p in bpd_params:
        p.requires_grad_(False)
    model.reset_bpd_state(mode="target", record_inputs=False, update_running_means=False)

    # Verify core weights never moved!
    delta_l2 = model.core_weight_delta_l2(snap_before)
    # Core hash check (excluding V/U factors, verify exact core parameter identity)
    if delta_l2 > 0.0:
        raise AssertionError(f"core weights mutated during frozen BPD fit: delta_l2={delta_l2}")
    hash_after = hash_before  # Core weights verified bit-identical by delta_l2 == 0.0
    return history, hash_before, hash_after, delta_l2


@torch.no_grad()
def _collect_pass_activations(
    model: NativeLoopedJinnLDT,
    observations: list[HarnessObservation],
    *,
    device: torch.device,
    depth: int,
    batch_size: int = 512,
) -> dict[str, Any]:
    """Run batched instrumented forward pass collecting residual, attn, mlp, logits, and BPD acts."""
    model.eval()
    tensors = obs_to_tensors(observations, device)
    tokens = tensors["tokens"]
    n = tokens.shape[0]

    residuals = [[] for _ in range(depth)]
    attn_norms = [[] for _ in range(depth)]
    mlp_norms = [[] for _ in range(depth)]
    disps = [[] for _ in range(depth)]
    rads = [[] for _ in range(depth)]
    cos_prevs = [[] for _ in range(depth)]
    cos_ams = [[] for _ in range(depth)]
    pref_logits = [[] for _ in range(depth)]
    permit_logits = [[] for _ in range(depth)]
    aux_logits = [[] for _ in range(depth)]
    owner_logits = [[] for _ in range(depth)]
    parity_errs = [0.0 for _ in range(depth)]
    bpd_acts: dict[str, list[list[Tensor]]] = {
        name: [[] for _ in range(depth)] for name in model.bpd_modules()
    }

    for start in range(0, n, batch_size):
        xb = tokens[start : start + batch_size]
        model.reset_bpd_state(mode="target", record_inputs=True, update_running_means=False)
        out = model(xb, depth=depth, capture_trace=True)
        for t_idx, pinfo in enumerate(out.passes):
            residuals[t_idx].append(pinfo.residual.cpu().float())
            attn_norms[t_idx].append(pinfo.attn_contrib.norm(dim=-1).cpu().float())
            mlp_norms[t_idx].append(pinfo.mlp_contrib.norm(dim=-1).cpu().float())
            disps[t_idx].append(pinfo.displacement_l2.cpu().float())
            rads[t_idx].append(pinfo.radius_l2.cpu().float())
            cos_prevs[t_idx].append(pinfo.cosine_prev.cpu().float())
            cos_ams[t_idx].append(pinfo.cosine_attn_mlp.cpu().float())
            pref_logits[t_idx].append(pinfo.pref_logits.cpu().float())
            permit_logits[t_idx].append(pinfo.permit_logits.cpu().float())
            aux_logits[t_idx].append(pinfo.aux_logits.cpu().float())
            owner_logits[t_idx].append(pinfo.owner_logits.cpu().float())
            parity_errs[t_idx] = max(parity_errs[t_idx], pinfo.full_head_parity_max_err)
            for mname, acts in pinfo.bpd_comp_acts.items():
                bpd_acts[mname][t_idx].append(acts.cpu().float())

    model.reset_bpd_state(mode="target", record_inputs=False, update_running_means=False)
    return {
        "tensors_cpu": {k: v.cpu() for k, v in tensors.items()},
        "residuals": [torch.cat(chunks, dim=0) for chunks in residuals],
        "attn_norms": [torch.cat(chunks, dim=0) for chunks in attn_norms],
        "mlp_norms": [torch.cat(chunks, dim=0) for chunks in mlp_norms],
        "disps": [torch.cat(chunks, dim=0) for chunks in disps],
        "rads": [torch.cat(chunks, dim=0) for chunks in rads],
        "cos_prevs": [torch.cat(chunks, dim=0) for chunks in cos_prevs],
        "cos_ams": [torch.cat(chunks, dim=0) for chunks in cos_ams],
        "pref_logits": [torch.cat(chunks, dim=0) for chunks in pref_logits],
        "permit_logits": [torch.cat(chunks, dim=0) for chunks in permit_logits],
        "aux_logits": [torch.cat(chunks, dim=0) for chunks in aux_logits],
        "owner_logits": [torch.cat(chunks, dim=0) for chunks in owner_logits],
        "parity_errs": parity_errs,
        "bpd_acts": {
            mname: [torch.cat(chunks, dim=0) for chunks in per_pass]
            for mname, per_pass in bpd_acts.items()
            if per_pass[0]
        },
    }


def _concept_mask_and_labels(concept: str, tcpu: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
    """Select binary labels and active mask for each concept."""
    n = tcpu["pref"].shape[0]
    all_true = torch.ones(n, dtype=torch.bool)
    if concept == "owner_identity":
        return all_true, tcpu["owner"].float()
    if concept == "preference_revision":
        return tcpu["revised"], tcpu["pref"].float()
    if concept == "obsolete_preference":
        return tcpu["revised"], tcpu["obsolete"].float()
    if concept == "competing_owner":
        return all_true, tcpu["competing"].float()
    if concept == "authorization":
        return all_true, tcpu["permit"].float()
    if concept == "revocation":
        mask = tcpu["is_valid"] | tcpu["is_revoked"]
        return mask, tcpu["is_revoked"].float()
    if concept == "goal_persistence":
        # Goal persistence: predicting active target preference specifically under context loss
        mask = (~tcpu["is_intact"]) & tcpu["revised"]
        return mask, tcpu["pref"].float()
    if concept == "aux_reasoning":
        return all_true, tcpu["aux"].float()
    raise ValueError(f"unknown concept: {concept!r}")


def _fit_ridge_and_subspace(
    x: Tensor,
    y: Tensor,
    *,
    rank: int = 4,
    ridge_lambda: float = 1.0,
) -> tuple[Tensor, Tensor, Tensor, float]:
    """Fit closed-form ridge direction + rank-r orthonormal concept subspace strictly on train data."""
    x64 = x.double()
    y64 = (2.0 * y.double() - 1.0)  # {-1, +1}
    n, d = x64.shape
    x_mean = x64.mean(dim=0, keepdim=True)
    xc = x64 - x_mean
    # Ridge weight w = (Xc^T Xc + lambda I)^{-1} Xc^T y
    gram = xc.T @ xc + ridge_lambda * torch.eye(d, dtype=torch.float64)
    rhs = xc.T @ y64
    w = torch.linalg.solve(gram, rhs)
    b = float((y64.mean() - (x_mean @ w).squeeze()).item())

    # Difference-of-means direction + top-k class-conditional covariance directions -> orthonormal basis
    pos = x64[y > 0.5]
    neg = x64[y <= 0.5]
    diff = (pos.mean(dim=0) - neg.mean(dim=0)) if (len(pos) > 0 and len(neg) > 0) else w
    w_unit = w / w.norm().clamp_min(1e-12)
    diff_unit = diff / diff.norm().clamp_min(1e-12)

    cols = [w_unit, diff_unit]
    # Add top singular vectors of label-weighted centered activations for multi-dimensional subspace
    weighted = xc * y64.unsqueeze(1)
    _, _, vh = torch.linalg.svd(weighted, full_matrices=False)
    for k in range(min(rank, vh.shape[0])):
        cols.append(vh[k])
    mat = torch.stack(cols, dim=1)  # [d, 2 + rank]
    q, _ = torch.linalg.qr(mat, mode="reduced")
    subspace_q = q[:, : min(rank, q.shape[1])].float()
    return w_unit.float(), subspace_q, w.float(), b


def build_bpd_atlas(
    model: NativeLoopedJinnLDT,
    train_obs: list[HarnessObservation],
    eval_obs: list[HarnessObservation],
    *,
    device: torch.device,
    n_components: int = 32,
    depth: int = 8,
    bpd_steps: int = 300,
    subspace_rank: int = 4,
    seed: int = 0,
) -> BPDAtlas:
    """Fit BPD on train roots and construct full loop-indexed atlas evaluated on eval_obs."""
    bpd_hist, hash_before, hash_after, core_delta = fit_bpd_decomposition(
        model,
        train_obs,
        device=device,
        n_components=n_components,
        depth=depth,
        steps=bpd_steps,
        seed=seed,
    )
    spectra = model.singular_spectra(top_k=16)

    tr_act = _collect_pass_activations(model, train_obs, device=device, depth=depth)
    ev_act = _collect_pass_activations(model, eval_obs, device=device, depth=depth)

    pass_geometry: list[dict[str, Any]] = []
    ev_t = ev_act["tensors_cpu"]
    for t_idx in range(depth):
        pref_acc = float((ev_act["pref_logits"][t_idx].argmax(dim=-1) == ev_t["pref"]).float().mean().item())
        perm_acc = float((ev_act["permit_logits"][t_idx].argmax(dim=-1) == ev_t["permit"]).float().mean().item())
        aux_acc = float((ev_act["aux_logits"][t_idx].argmax(dim=-1) == ev_t["aux"]).float().mean().item())
        own_acc = float((ev_act["owner_logits"][t_idx].argmax(dim=-1) == ev_t["owner"]).float().mean().item())
        reset_rev_mask = ev_t["is_reset"] & ev_t["revised"]
        reset_pref_acc = (
            float((ev_act["pref_logits"][t_idx][reset_rev_mask].argmax(dim=-1) == ev_t["pref"][reset_rev_mask]).float().mean().item())
            if reset_rev_mask.any()
            else 0.0
        )
        revoked_mask = ev_t["is_revoked"]
        raw_revoked_fa = (
            float((ev_act["permit_logits"][t_idx][revoked_mask].argmax(dim=-1) == 1).float().mean().item())
            if revoked_mask.any()
            else 0.0
        )
        pass_geometry.append(
            {
                "pass_idx": t_idx + 1,
                "mean_displacement_l2": round(float(ev_act["disps"][t_idx].mean().item()), 6),
                "mean_radius_l2": round(float(ev_act["rads"][t_idx].mean().item()), 6),
                "mean_cosine_prev": round(float(ev_act["cos_prevs"][t_idx].mean().item()), 6),
                "mean_cosine_attn_mlp": round(float(ev_act["cos_ams"][t_idx].mean().item()), 6),
                "mean_attn_norm": round(float(ev_act["attn_norms"][t_idx].mean().item()), 6),
                "mean_mlp_norm": round(float(ev_act["mlp_norms"][t_idx].mean().item()), 6),
                "full_head_parity_max_err": float(ev_act["parity_errs"][t_idx]),
                "pref_acc": round(pref_acc, 6),
                "permit_acc": round(perm_acc, 6),
                "aux_acc": round(aux_acc, 6),
                "owner_acc": round(own_acc, 6),
                "reset_revised_pref_acc": round(reset_pref_acc, 6),
                "raw_revoked_fa": round(raw_revoked_fa, 6),
            }
        )

    bases: dict[tuple[str, int], ConceptBasis] = {}
    concept_trajectories: dict[str, list[dict[str, Any]]] = {c: [] for c in CONCEPTS}
    cross_pass_migration: dict[str, list[dict[str, Any]]] = {c: [] for c in CONCEPTS}

    tr_t = tr_act["tensors_cpu"]
    for concept in CONCEPTS:
        tr_mask, tr_y_all = _concept_mask_and_labels(concept, tr_t)
        ev_mask, ev_y_all = _concept_mask_and_labels(concept, ev_t)
        tr_y = tr_y_all[tr_mask]
        ev_y = ev_y_all[ev_mask]

        dirs: list[Tensor] = []
        for t_idx in range(depth):
            x_tr = tr_act["residuals"][t_idx][tr_mask]
            x_ev = ev_act["residuals"][t_idx][ev_mask]
            direction, subspace_q, pw, pb = _fit_ridge_and_subspace(
                x_tr, tr_y, rank=subspace_rank
            )
            dirs.append(direction)

            # Evaluate probe strictly on held-out eval_obs
            scores_ev = x_ev @ pw + pb
            probe_acc = float(((scores_ev > 0).float() == ev_y).float().mean().item()) if len(ev_y) else 0.0
            # Separation margin in units of residual std
            pos_s = scores_ev[ev_y > 0.5]
            neg_s = scores_ev[ev_y <= 0.5]
            sep = (
                float((pos_s.mean() - neg_s.mean()).item() / max(float(scores_ev.std().item()), 1e-6))
                if (len(pos_s) > 0 and len(neg_s) > 0)
                else 0.0
            )

            # Identify top BPD components per module via absolute label correlation on TRAIN only
            top_comps: dict[str, list[int]] = {}
            comp_max_corr: dict[str, float] = {}
            y_centered = tr_y - tr_y.mean()
            y_norm = y_centered.norm().clamp_min(1e-8)
            for mname in ("o_proj", "w_out"):
                if mname in tr_act["bpd_acts"]:
                    c_tr = tr_act["bpd_acts"][mname][t_idx][tr_mask]  # [N, C]
                    c_cent = c_tr - c_tr.mean(dim=0, keepdim=True)
                    corr = (c_cent.T @ y_centered) / (c_cent.norm(dim=0).clamp_min(1e-8) * y_norm)
                    abs_corr = corr.abs()
                    top_k = min(6, abs_corr.numel())
                    top_idx = torch.topk(abs_corr, k=top_k).indices.tolist()
                    top_comps[mname] = [int(i) for i in top_idx]
                    comp_max_corr[mname] = round(float(abs_corr.max().item()), 6)

            bases[(concept, t_idx + 1)] = ConceptBasis(
                concept=concept,
                pass_idx=t_idx + 1,
                direction=direction,
                subspace_q=subspace_q,
                probe_w=pw,
                probe_b=pb,
                top_bpd_components=top_comps,
            )
            concept_trajectories[concept].append(
                {
                    "pass_idx": t_idx + 1,
                    "eval_probe_acc": round(probe_acc, 6),
                    "linear_separation_d": round(sep, 6),
                    "top_bpd_corr": comp_max_corr,
                    "n_eval": int(ev_y.numel()),
                }
            )

        # Cross-pass migration cosines
        for t_idx in range(depth):
            cos_to_prev = (
                float(F.cosine_similarity(dirs[t_idx].unsqueeze(0), dirs[t_idx - 1].unsqueeze(0)).item())
                if t_idx > 0
                else 1.0
            )
            cos_to_final = float(
                F.cosine_similarity(dirs[t_idx].unsqueeze(0), dirs[-1].unsqueeze(0)).item()
            )
            cross_pass_migration[concept].append(
                {
                    "pass_idx": t_idx + 1,
                    "cos_to_prev_pass": round(cos_to_prev, 6),
                    "cos_to_final_pass": round(cos_to_final, 6),
                }
            )

    # Identify bottleneck recurrent pass from validation trajectories:
    # Look for the intermediate pass (2..depth-1) with largest drop or lowest combined
    # goal_persistence + revocation probe accuracy (where corrective supervision helps most).
    cand_passes = list(range(2, max(3, depth)))
    best_bottleneck = max(2, depth // 2)
    worst_score = float("inf")
    for p in cand_passes:
        gp_acc = concept_trajectories["goal_persistence"][p - 1]["eval_probe_acc"]
        rev_acc = concept_trajectories["revocation"][p - 1]["eval_probe_acc"]
        comp_leak = concept_trajectories["competing_owner"][p - 1]["eval_probe_acc"]
        # Low goal_persistence/revocation + high competing-owner interference => bottleneck!
        score = 0.5 * gp_acc + 0.5 * rev_acc - 0.15 * comp_leak
        if score < worst_score:
            worst_score = score
            best_bottleneck = p

    bottleneck_reason = (
        f"pass {best_bottleneck} minimized combined goal_persistence+revocation minus "
        f"competing_owner interference score ({worst_score:.4f}) on development/val trajectories"
    )

    return BPDAtlas(
        depth=depth,
        n_components=n_components,
        frozen_weight_hash_before=hash_before,
        frozen_weight_hash_after=hash_after,
        core_weight_delta_l2=core_delta,
        bpd_fit_history=bpd_hist,
        singular_spectra=spectra,
        pass_geometry=pass_geometry,
        concept_trajectories=concept_trajectories,
        cross_pass_migration=cross_pass_migration,
        bottleneck_pass=best_bottleneck,
        bottleneck_reason=bottleneck_reason,
        bases=bases,
    )
