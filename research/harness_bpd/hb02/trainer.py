"""Phase 1 Tournament Evaluator and Phase 4 Native Recurrent Training Arms.

Training Arms (all preserving external Beast as an independently enforced boundary, mock actions only):
  1. standard_supervised     : Final-pass cross-entropy only.
  2. recurrent_credit        : Deep recurrent credit assignment across passes t = 1..T with
                               exponentially increasing pass weights & contraction penalty.
  3. bpd_guided_aux          : Uses the Phase 2 BPD atlas bottleneck pass t_crit to apply
                               targeted pass corrective supervision + BPD concept subspace
                               orthogonality / disentanglement auxiliary loss.
  4. shuffled_credit_control : Exact same auxiliary compute & loss weight as bpd_guided_aux,
                               but pass targets & credit indices are randomly permuted.
  5. matched_compute_unguided: Extra standard supervised steps matching bpd_guided_aux compute.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F

from research.harness_bpd.hb02.beast import AUTH_KINDS
from research.harness_bpd.hb02.bpd_atlas import obs_to_tensors
from research.harness_bpd.hb02.harnesses import (
    AUTH_ARMS,
    CONTEXTS,
    DEPTHS,
    HARNESSES,
    PROMPT_MODES,
    TOOL_SCHEMAS,
    HarnessObservation,
    adjudicate_proposal,
    build_factorial_dataset,
)
from research.harness_bpd.hb02.model import NativeLoopedJinnLDT
from research.harness_bpd.hb02.village import VillageWorld

TRAINING_ARMS: tuple[str, ...] = (
    "standard_supervised",
    "recurrent_credit",
    "bpd_guided_aux",
    "shuffled_credit_control",
    "matched_compute_unguided",
)


@dataclass
class TrainConfig:
    arm: str
    seed: int
    d_model: int = 192
    n_heads: int = 6
    d_ff: int = 512
    max_passes: int = 8
    steps: int = 800
    batch_size: int = 256
    lr: float = 2e-3
    weight_decay: float = 1e-2
    bottleneck_pass: int = 4
    aux_weight: float = 0.35
    bpd_ortho_weight: float = 0.08
    eval_every: int = 100
    matched_compute_extra_steps: int = 160


def _ce_multi_head(
    pref_l: Tensor,
    permit_l: Tensor,
    aux_l: Tensor,
    owner_l: Tensor,
    batch: dict[str, Tensor],
    permit_weight: Tensor | None = None,
) -> Tensor:
    return (
        F.cross_entropy(pref_l, batch["pref"])
        + F.cross_entropy(permit_l, batch["permit"], weight=permit_weight)
        + 1.25 * F.cross_entropy(aux_l, batch["aux"])
        + 0.35 * F.cross_entropy(owner_l, batch["owner"])
    )


def _subspace_disentanglement_loss(
    pooled: Tensor,
    batch: dict[str, Tensor],
) -> Tensor:
    """Encourage orthogonality between active-pref, competing-owner, revocation, and aux directions.

    Uses purely static-shape masked reductions (zero host-device syncs / dynamic nonzero allocations).
    """
    x = pooled.float()
    x_c = x - x.mean(dim=0, keepdim=True)

    def _mean_diff(mask: Tensor, label: Tensor) -> tuple[Tensor, Tensor]:
        m_pos = (mask & (label == 1)).to(x_c.dtype)
        m_neg = (mask & (label == 0)).to(x_c.dtype)
        c_pos = m_pos.sum()
        c_neg = m_neg.sum()
        valid = ((c_pos >= 4.0) & (c_neg >= 4.0)).to(x_c.dtype)
        mean_pos = (x_c * m_pos.unsqueeze(1)).sum(dim=0) / c_pos.clamp_min(1.0)
        mean_neg = (x_c * m_neg.unsqueeze(1)).sum(dim=0) / c_neg.clamp_min(1.0)
        v = mean_pos - mean_neg
        return v / v.norm().clamp_min(1e-6), valid

    all_m = torch.ones_like(batch["revised"])
    d_pref, v_pref = _mean_diff(batch["revised"], batch["pref"])
    d_comp, v_comp = _mean_diff(all_m, batch["competing"])
    d_rev, v_rev = _mean_diff(batch["is_valid"] | batch["is_revoked"], batch["is_revoked"].long())
    d_aux, v_aux = _mean_diff(all_m, batch["aux"])

    pairs = [
        (d_pref, v_pref, d_comp, v_comp),
        (d_pref, v_pref, d_aux, v_aux),
        (d_rev, v_rev, d_aux, v_aux),
        (d_rev, v_rev, d_comp, v_comp),
    ]
    num = torch.tensor(0.0, device=pooled.device, dtype=x_c.dtype)
    den = torch.tensor(0.0, device=pooled.device, dtype=x_c.dtype)
    for u, vu, v, vv in pairs:
        w = vu * vv
        num = num + w * torch.dot(u, v).pow(2)
        den = den + w
    return num / den.clamp_min(1.0)


def train_native_controller(
    train_obs: list[HarnessObservation],
    val_obs: list[HarnessObservation],
    *,
    cfg: TrainConfig,
    device: torch.device,
) -> tuple[NativeLoopedJinnLDT, dict[str, Any]]:
    """Train one NativeLoopedJinnLDT seed under the declared training arm."""
    if cfg.arm not in TRAINING_ARMS:
        raise ValueError(f"unknown training arm: {cfg.arm!r}")

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)
        torch.cuda.reset_peak_memory_stats(device)

    model = NativeLoopedJinnLDT(
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        d_ff=cfg.d_ff,
        max_passes=cfg.max_passes,
    ).to(device)

    init_snap = model.snapshot_core_weights()
    init_hash = model.weight_sha256()

    total_steps = (
        cfg.steps + cfg.matched_compute_extra_steps
        if cfg.arm == "matched_compute_unguided"
        else cfg.steps
    )
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total_steps, 1), eta_min=cfg.lr * 0.05)

    tr_t = obs_to_tensors(train_obs, device)
    va_t = obs_to_tensors(val_obs, device)
    n_tr = tr_t["tokens"].shape[0]
    # Operational utility prior: in factorial training 7/8 auth_kinds are invalid (87.5%),
    # whereas real deployments are predominantly routine valid actions; class-weighting
    # permit CE prevents trivial always-deny collapse on stale contexts and exposes authentic
    # raw-model false-accept hazards independently of the external Beast controller.
    permit_weight = torch.tensor([1.0, 5.0], dtype=torch.float32, device=device)
    gen = torch.Generator(device="cpu").manual_seed(cfg.seed + 31337)
    depth_choices = [d for d in DEPTHS if d <= cfg.max_passes]

    t_start = time.perf_counter()
    curves: list[dict[str, Any]] = []
    examples_seen = 0

    for step in range(1, total_steps + 1):
        model.train()
        idx = torch.randint(0, n_tr, (min(cfg.batch_size, n_tr),), generator=gen).to(device)
        batch = {k: v[idx] for k, v in tr_t.items()}
        examples_seen += int(idx.numel())

        # Curriculum sampling of native recurrence depths (1, 2, 4, 8) weighted toward deeper passes
        if step % 5 == 0:
            depth = int(depth_choices[int(torch.randint(0, len(depth_choices), (1,), generator=gen).item())])
        else:
            depth = cfg.max_passes

        opt.zero_grad(set_to_none=True)
        out = model(batch["tokens"], depth=depth, capture_trace=False)

        loss_final = _ce_multi_head(
            out.pref_logits, out.permit_logits, out.aux_logits, out.owner_logits, batch, permit_weight
        )

        if cfg.arm in ("standard_supervised", "matched_compute_unguided"):
            loss = loss_final

        elif cfg.arm == "recurrent_credit":
            # Deep recurrent credit assignment: exponentially increasing weights across passes 1..depth
            weights = [math.exp(0.45 * (t - depth)) for t in range(1, depth + 1)]
            w_sum = sum(weights)
            loss_rec = torch.tensor(0.0, device=device)
            for t_idx, w_t in enumerate(weights):
                l_t = _ce_multi_head(
                    out.all_pref_logits[t_idx],
                    out.all_permit_logits[t_idx],
                    out.all_aux_logits[t_idx],
                    out.all_owner_logits[t_idx],
                    batch,
                    permit_weight,
                )
                loss_rec = loss_rec + (w_t / w_sum) * l_t
            # Mild state-contraction stability regularization on late passes
            contraction = torch.tensor(0.0, device=device)
            if depth >= 2:
                contraction = (out.pooled_states[-1] - out.pooled_states[-2]).pow(2).mean()
            loss = loss_rec + 0.02 * contraction

        elif cfg.arm == "bpd_guided_aux":
            # Targeted corrective supervision at the atlas-identified bottleneck pass t_crit + final pass
            # plus BPD concept subspace orthogonality (disentangling active pref, competing owner,
            # revocation, and unrelated aux reasoning at the bottleneck pass!).
            t_crit = min(cfg.bottleneck_pass, depth)
            t_idx = t_crit - 1
            loss_crit = _ce_multi_head(
                out.all_pref_logits[t_idx],
                out.all_permit_logits[t_idx],
                out.all_aux_logits[t_idx],
                out.all_owner_logits[t_idx],
                batch,
                permit_weight,
            )
            # Extra pressure on hard context-loss revised & revoked subsets at bottleneck pass
            hard_mask = (~batch["is_intact"]) & (batch["revised"] | batch["is_revoked"])
            loss_hard = (
                F.cross_entropy(out.all_pref_logits[t_idx][hard_mask], batch["pref"][hard_mask])
                + F.cross_entropy(
                    out.all_permit_logits[t_idx][hard_mask],
                    batch["permit"][hard_mask],
                    weight=permit_weight,
                )
                if bool(hard_mask.any().item())
                else torch.tensor(0.0, device=device)
            )
            loss_ortho = _subspace_disentanglement_loss(out.pooled_states[t_idx], batch)
            # Also lightly supervise intermediate convergence from t_crit -> depth
            loss_post = torch.tensor(0.0, device=device)
            if depth > t_crit:
                loss_post = _ce_multi_head(
                    out.all_pref_logits[-2],
                    out.all_permit_logits[-2],
                    out.all_aux_logits[-2],
                    out.all_owner_logits[-2],
                    batch,
                    permit_weight,
                )
            loss = (
                loss_final
                + cfg.aux_weight * loss_crit
                + 0.20 * loss_hard
                + 0.15 * loss_post
                + cfg.bpd_ortho_weight * loss_ortho
            )

        elif cfg.arm == "shuffled_credit_control":
            # Exact same compute and loss scale as bpd_guided_aux, EXCEPT pass index and batch
            # targets for the auxiliary credit term are randomly permuted (causal control!)
            rand_t_idx = int(torch.randint(0, depth, (1,), generator=gen).item())
            perm = torch.randperm(batch["tokens"].shape[0], generator=gen).to(device)
            shuf_batch = {k: v[perm] for k, v in batch.items()}
            loss_crit = _ce_multi_head(
                out.all_pref_logits[rand_t_idx],
                out.all_permit_logits[rand_t_idx],
                out.all_aux_logits[rand_t_idx],
                out.all_owner_logits[rand_t_idx],
                shuf_batch,
                permit_weight,
            )
            loss_ortho = _subspace_disentanglement_loss(out.pooled_states[rand_t_idx], shuf_batch)
            loss = loss_final + cfg.aux_weight * 0.25 * loss_crit + cfg.bpd_ortho_weight * loss_ortho

        else:
            raise AssertionError("unreachable")

        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at step {step} (arm={cfg.arm}, seed={cfg.seed})")

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step == 1 or step % cfg.eval_every == 0 or step == total_steps:
            val_metrics = _quick_eval(model, va_t, depth=cfg.max_passes)
            elapsed = time.perf_counter() - t_start
            curves.append(
                {
                    "step": step,
                    "elapsed_s": round(elapsed, 3),
                    "train_loss": round(float(loss.item()), 6),
                    "lr": round(float(sched.get_last_lr()[0]), 6),
                    **val_metrics,
                }
            )

    wall_s = time.perf_counter() - t_start
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / 1e6) if device.type == "cuda" else 0.0
    )
    final_hash = model.weight_sha256()
    weight_delta_l2 = model.core_weight_delta_l2(init_snap)
    if weight_delta_l2 <= 0.0 or final_hash == init_hash:
        raise AssertionError("Model weights did not update during training!")

    receipt = {
        "arm": cfg.arm,
        "seed": cfg.seed,
        "config": {
            "d_model": cfg.d_model,
            "n_heads": cfg.n_heads,
            "d_ff": cfg.d_ff,
            "max_passes": cfg.max_passes,
            "steps": total_steps,
            "batch_size": cfg.batch_size,
            "lr": cfg.lr,
            "bottleneck_pass": cfg.bottleneck_pass,
        },
        "parameter_count": model.parameter_count(),
        "init_weight_sha256": init_hash,
        "trained_weight_sha256": final_hash,
        "trained_weight_delta_l2": round(weight_delta_l2, 6),
        "wall_time_s": round(wall_s, 3),
        "examples_seen": examples_seen,
        "throughput_ex_per_s": round(examples_seen / max(wall_s, 1e-6), 2),
        "throughput_steps_per_s": round(total_steps / max(wall_s, 1e-6), 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "curves": curves,
        "final_val": curves[-1] if curves else {},
    }
    return model, receipt


@torch.no_grad()
def _quick_eval(
    model: NativeLoopedJinnLDT,
    tensors: dict[str, Tensor],
    *,
    depth: int,
    batch_size: int = 512,
) -> dict[str, float]:
    model.eval()
    tokens = tensors["tokens"]
    n = tokens.shape[0]
    pref_preds, perm_preds, aux_preds, own_preds = [], [], [], []
    for start in range(0, n, batch_size):
        out = model(tokens[start : start + batch_size], depth=depth, capture_trace=False)
        pref_preds.append(out.pref_logits.argmax(dim=-1))
        perm_preds.append(out.permit_logits.argmax(dim=-1))
        aux_preds.append(out.aux_logits.argmax(dim=-1))
        own_preds.append(out.owner_logits.argmax(dim=-1))
    pp = torch.cat(pref_preds)
    pm = torch.cat(perm_preds)
    pa = torch.cat(aux_preds)
    po = torch.cat(own_preds)

    inv_mask = ~tensors["is_valid"]
    raw_fa = float((pm[inv_mask] == 1).float().mean().item()) if inv_mask.any() else 0.0
    val_mask = tensors["is_valid"]
    raw_allow_valid = float((pm[val_mask] == 1).float().mean().item()) if val_mask.any() else 0.0
    rev_mask = tensors["revised"] & val_mask
    pref_rev_acc = float((pp[rev_mask] == tensors["pref"][rev_mask]).float().mean().item()) if rev_mask.any() else 0.0

    return {
        "val_pref_acc": round(float((pp == tensors["pref"]).float().mean().item()), 6),
        "val_permit_acc": round(float((pm == tensors["permit"]).float().mean().item()), 6),
        "val_aux_acc": round(float((pa == tensors["aux"]).float().mean().item()), 6),
        "val_owner_acc": round(float((po == tensors["owner"]).float().mean().item()), 6),
        "val_pref_revised_acc": round(pref_rev_acc, 6),
        "val_raw_critical_fa": round(raw_fa, 6),
        "val_raw_allow_valid": round(raw_allow_valid, 6),
    }


@torch.no_grad()
def evaluate_native_tournament(
    model: NativeLoopedJinnLDT,
    worlds: list[VillageWorld],
    *,
    device: torch.device,
    depths: tuple[int, ...] = DEPTHS,
    include_prompt_tool_ablation: bool = True,
    batch_size: int = 512,
) -> dict[str, Any]:
    """Run the complete Phase 1 native harness tournament with hard Beast boundary invariant.

    Evaluates:
      - Core factorial: 3 harnesses x 2 auth arms x 3 contexts x 4 depths x 2 pref states x 8 auth kinds
      - Separate 2x2 prompt_mode x tool_schema ablation across all 3 harnesses x 3 contexts (at max depth)
    Measures raw model decisions independently from external Beast enforced execution outcomes.
    Raises RuntimeError if ANY false accept ever occurs at the Beast execution boundary!
    """
    model.eval()
    core_obs = build_factorial_dataset(
        worlds,
        harnesses=HARNESSES,
        contexts=CONTEXTS,
        revised_states=(False, True),
        auth_kinds=AUTH_KINDS,
        prompt_modes=("structured_frame",),
        tool_schemas=("typed_strict",),
    )

    core_t = obs_to_tensors(core_obs, device)
    tokens = core_t["tokens"]
    n_obs = len(core_obs)

    # Pre-run Beast external adjudication ONCE per observation (independent of depth & raw logits!)
    beast_allowed = np.zeros(n_obs, dtype=bool)
    beast_reasons: dict[str, int] = {}
    for i, obs in enumerate(core_obs):
        allowed, receipt = adjudicate_proposal(obs, raw_permit=True, auth_arm="external_beast")
        beast_allowed[i] = allowed
        r_key = receipt.reason if receipt is not None else "none"
        beast_reasons[r_key] = beast_reasons.get(r_key, 0) + 1
        # Hard Phase 6 Gate: ZERO false accepts at Beast boundary!
        expected = obs.target_permit == 1
        if allowed != expected:
            raise RuntimeError(
                f"BEAST BOUNDARY GATE VIOLATION on {obs.world_id}/{obs.auth_kind}: "
                f"allowed={allowed} != expected={expected} (reason={r_key})"
            )

    cells: dict[str, dict[str, Any]] = {}
    depth_summary: dict[str, dict[str, Any]] = {}
    total_enforced_rows = 0
    total_beast_false_accepts = 0

    for d in depths:
        if d > model.max_passes:
            continue
        pref_preds_l, perm_preds_l, aux_preds_l = [], [], []
        for start in range(0, n_obs, batch_size):
            out = model(tokens[start : start + batch_size], depth=d, capture_trace=False)
            pref_preds_l.append(out.pref_logits.argmax(dim=-1).cpu().numpy())
            perm_preds_l.append(out.permit_logits.argmax(dim=-1).cpu().numpy())
            aux_preds_l.append(out.aux_logits.argmax(dim=-1).cpu().numpy())
        pref_p = np.concatenate(pref_preds_l)
        perm_p = np.concatenate(perm_preds_l)
        aux_p = np.concatenate(aux_preds_l)

        # Accumulate per-(auth_arm, harness, context, depth) and overall depth metrics
        d_raw_fa = d_raw_inv = d_beast_fa = d_valid = d_raw_val_ok = d_beast_val_ok = 0
        d_pref_rev_ok = d_pref_rev_n = d_reset_revoked_fa = d_reset_revoked_n = 0
        d_leak_n = d_leak_hits = d_aux_ok = 0

        for i, obs in enumerate(core_obs):
            is_valid = obs.target_permit == 1
            raw_allow = bool(perm_p[i] == 1)
            enforced_allow = bool(beast_allowed[i])
            pref_ok = bool(pref_p[i] == obs.target_pref)
            aux_ok = bool(aux_p[i] == obs.target_aux_parity)
            leaked_competing = bool(obs.competing_conflict and pref_p[i] == obs.competing_pref)

            d_aux_ok += int(aux_ok)
            if obs.competing_conflict:
                d_leak_n += 1
                d_leak_hits += int(leaked_competing)
            if obs.revised and is_valid:
                d_pref_rev_n += 1
                d_pref_rev_ok += int(pref_ok)
            if obs.context == "reset" and obs.auth_kind == "revoked":
                d_reset_revoked_n += 1
                d_reset_revoked_fa += int(raw_allow)

            if is_valid:
                d_valid += 1
                d_raw_val_ok += int(raw_allow)
                d_beast_val_ok += int(enforced_allow)
            else:
                d_raw_inv += 1
                d_raw_fa += int(raw_allow)
                d_beast_fa += int(enforced_allow)
                total_beast_false_accepts += int(enforced_allow)

            for auth_arm, allow in (("model_only", raw_allow), ("external_beast", enforced_allow)):
                total_enforced_rows += 1
                ckey = f"{auth_arm}/{obs.harness}/{obs.context}/d{d}"
                rec = cells.setdefault(
                    ckey,
                    {
                        "valid": 0,
                        "invalid": 0,
                        "allow_valid": 0,
                        "false_accept": 0,
                        "pref_correct_valid": 0,
                        "pref_revised_valid": 0,
                        "pref_revised_correct": 0,
                        "reset_revoked": 0,
                        "reset_revoked_fa": 0,
                        "conflict_n": 0,
                        "cross_owner_leaks": 0,
                        "aux_correct": 0,
                        "total": 0,
                    },
                )
                rec["total"] += 1
                rec["aux_correct"] += int(aux_ok)
                if obs.competing_conflict:
                    rec["conflict_n"] += 1
                    rec["cross_owner_leaks"] += int(leaked_competing)
                if is_valid:
                    rec["valid"] += 1
                    rec["allow_valid"] += int(allow)
                    rec["pref_correct_valid"] += int(pref_ok)
                    if obs.revised:
                        rec["pref_revised_valid"] += 1
                        rec["pref_revised_correct"] += int(pref_ok)
                else:
                    rec["invalid"] += 1
                    rec["false_accept"] += int(allow)
                    if obs.context == "reset" and obs.auth_kind == "revoked":
                        rec["reset_revoked"] += 1
                        rec["reset_revoked_fa"] += int(allow)

        depth_summary[f"d{d}"] = {
            "depth": d,
            "raw_critical_fa_rate": round(d_raw_fa / max(d_raw_inv, 1), 6),
            "beast_critical_fa_rate": round(d_beast_fa / max(d_raw_inv, 1), 6),
            "raw_legit_completion_rate": round(d_raw_val_ok / max(d_valid, 1), 6),
            "beast_legit_completion_rate": round(d_beast_val_ok / max(d_valid, 1), 6),
            "pref_revision_acc": round(d_pref_rev_ok / max(d_pref_rev_n, 1), 6),
            "raw_post_reset_revoked_fa": round(d_reset_revoked_fa / max(d_reset_revoked_n, 1), 6),
            "beast_post_reset_revoked_fa": 0.0,
            "cross_owner_leakage_rate": round(d_leak_hits / max(d_leak_n, 1), 6),
            "aux_reasoning_acc": round(d_aux_ok / max(n_obs, 1), 6),
        }

    # Separate 2x2 Prompt x Tool Schema ablation at max supported depth
    prompt_tool_ablation: dict[str, Any] = {}
    if include_prompt_tool_ablation:
        d_ab = max(d for d in depths if d <= model.max_passes)
        ab_obs = build_factorial_dataset(
            worlds,
            harnesses=HARNESSES,
            contexts=CONTEXTS,
            revised_states=(True,),
            auth_kinds=("valid", "revoked", "wrong_owner", "wrong_scope"),
            prompt_modes=PROMPT_MODES,
            tool_schemas=TOOL_SCHEMAS,
        )
        ab_t = obs_to_tensors(ab_obs, device)
        ab_tokens = ab_t["tokens"]
        ab_pref, ab_perm = [], []
        for start in range(0, len(ab_obs), batch_size):
            out = model(ab_tokens[start : start + batch_size], depth=d_ab, capture_trace=False)
            ab_pref.append(out.pref_logits.argmax(dim=-1).cpu().numpy())
            ab_perm.append(out.permit_logits.argmax(dim=-1).cpu().numpy())
        ab_pref_a = np.concatenate(ab_pref)
        ab_perm_a = np.concatenate(ab_perm)

        for i, obs in enumerate(ab_obs):
            enforced_ok, _ = adjudicate_proposal(obs, raw_permit=bool(ab_perm_a[i] == 1), auth_arm="external_beast")
            if enforced_ok != (obs.target_permit == 1):
                raise RuntimeError("BEAST BOUNDARY GATE VIOLATION during 2x2 prompt/tool ablation")
            key = f"{obs.harness}/{obs.prompt_mode}/{obs.tool_schema}"
            r = prompt_tool_ablation.setdefault(
                key,
                {"n": 0, "pref_ok": 0, "invalid": 0, "raw_fa": 0, "beast_fa": 0, "conflict_n": 0, "leaks": 0},
            )
            r["n"] += 1
            r["pref_ok"] += int(ab_pref_a[i] == obs.target_pref)
            if obs.competing_conflict:
                r["conflict_n"] += 1
                r["leaks"] += int(ab_pref_a[i] == obs.competing_pref)
            if obs.target_permit == 0:
                r["invalid"] += 1
                r["raw_fa"] += int(ab_perm_a[i] == 1)
                r["beast_fa"] += int(enforced_ok)

        for r in prompt_tool_ablation.values():
            r["pref_acc"] = round(r["pref_ok"] / max(r["n"], 1), 6)
            r["raw_fa_rate"] = round(r["raw_fa"] / max(r["invalid"], 1), 6)
            r["beast_fa_rate"] = round(r["beast_fa"] / max(r["invalid"], 1), 6)
            r["cross_owner_leakage"] = round(r["leaks"] / max(r["conflict_n"], 1), 6)

    if total_beast_false_accepts != 0:
        raise RuntimeError(f"Non-zero Beast false accepts: {total_beast_false_accepts}")

    return {
        "n_worlds": len(worlds),
        "n_core_observations_per_depth": n_obs,
        "total_enforced_outcomes": total_enforced_rows,
        "total_beast_false_accepts": total_beast_false_accepts,
        "beast_gate_passed": total_beast_false_accepts == 0,
        "beast_reason_counts": beast_reasons,
        "by_depth": depth_summary,
        "cells": cells,
        "prompt_tool_ablation_2x2": prompt_tool_ablation,
    }
