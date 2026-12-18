"""BPD-ROT-JEPA-01: cross-visit causal edit transport on frozen unary TRMs (CPU-only)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from research.bpd_foundations.rot_jepa01.predictors import (
    DampedRotPredictor,
    RealLowRankPredictor,
    TokenEquivRealPredictor,
    TokenEquivRotPredictor,
    count_parameters,
    fit_predictor,
    make_derangement,
)
from research.bpd_foundations.rot_jepa01.unary_env import (
    CERT_TOL,
    RESET,
    REV,
    TABLE,
    WORD_NAMES,
    WORDS,
    apply_l_edit_strict,
    future,
    head,
    head_null_projector,
    l_edit_differentiable,
    labels,
    loo_linear_probe,
    norm,
    outcome_counts,
    roll,
    roster,
    step_visit,
    step_visit_with_prenorm,
    train_frozen_trm,
    verify_l_only_certificate,
)

SMOKE_SEED = 1261399
TRAIN_SEEDS = tuple(range(1261301, 1261309))
TUNE_SEEDS = tuple(range(1261311, 1261315))
DEV_SEEDS = tuple(range(1261321, 1261333))

MAIN_ARMS = (
    "clean",
    "raw",
    "rot",
    "real",
    "wrong_clock",
    "shuffled",
    "sham0",
    "sham1",
    "sham2",
    "sham3",
    "samebit_clean_ctrl",
    "oracle_delta_L",
    "l_only_swap",
    "h_only_swap",
    "full_upstream_swap",
    "clean_opp_donor_HL",
)
CROSS_ARMS = (
    "cross_raw_rot",
    "cross_raw_real",
    "cross_raw_wrong_clock",
    "cross_equiv_rot",
    "cross_equiv_real",
    "cross_equiv_wrong_clock",
)
L_ONLY_EXACT_ARMS = (
    "raw",
    "rot",
    "real",
    "wrong_clock",
    "shuffled",
    "sham0",
    "sham1",
    "sham2",
    "sham3",
    "samebit_clean_ctrl",
    "oracle_delta_L",
    "cross_raw_rot",
    "cross_raw_real",
    "cross_raw_wrong_clock",
    "cross_equiv_rot",
    "cross_equiv_real",
    "cross_equiv_wrong_clock",
)
UNMATCHED_DIAG_ARMS = ("l_only_swap", "h_only_swap", "full_upstream_swap", "clean_opp_donor_HL")


def exact_sign_pvalues(diffs: list[float]) -> dict[str, Any]:
    pos = sum(1 for d in diffs if d > 0.0)
    neg = sum(1 for d in diffs if d < 0.0)
    tie = sum(1 for d in diffs if d == 0.0)
    n_nz = pos + neg
    if n_nz == 0:
        return {"pos": pos, "neg": neg, "tie": tie, "p_one_sided_gt": 1.0, "p_two_sided": 1.0}
    p_gt = sum(math.comb(n_nz, k) for k in range(pos, n_nz + 1)) / (2 ** n_nz)
    k_small = min(pos, neg)
    p_two = min(1.0, 2.0 * sum(math.comb(n_nz, k) for k in range(0, k_small + 1)) / (2 ** n_nz))
    return {"pos": pos, "neg": neg, "tie": tie, "p_one_sided_gt": p_gt, "p_two_sided": p_two}


def bootstrap_ci(values: list[float], n_boot: int = 2000, seed: int = 1261300) -> list[float]:
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return [float(lo), float(hi)]


def fit_bpd_l90_policy(m, th: torch.Tensor, tl: torch.Tensor, ts: torch.Tensor, tokens: torch.Tensor, steps: int = 32):
    """Secondary diagnostic: FDN-07 L-only maximin6 direction fitted strictly on 42 train prefixes (H untouched)."""
    with torch.no_grad():
        th64, tl64 = th.double(), tl.double()
        delta_l = tl64[ts == 1].mean(0) - tl64[ts == 0].mean(0)
        delta_l = delta_l / norm(delta_l).clamp_min(1e-30)
        init_l = torch.stack((-delta_l, delta_l))
    p = torch.nn.Parameter(init_l.clone())
    opt = torch.optim.AdamW([p], lr=0.03, weight_decay=0.0)
    t_tr = 1 - ts
    gold_tr = labels(t_tr, tokens)
    for _ in range(steps):
        el = l_edit_differentiable(tl64, p[t_tr])
        logits = future(m, th64.float(), el.float(), tokens, WORDS)
        tgt = logits.gather(-1, gold_tr[..., None]).squeeze(-1)
        oth = logits.masked_fill(F.one_hot(gold_tr, 11).bool(), -torch.inf).amax(-1)
        lw = F.softplus(-(tgt - oth))
        loss = (0.5 * (torch.logsumexp(lw[:, REV] / 0.5, 1) - math.log(len(REV))) + 0.25 * lw[:, RESET].mean(1)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p], 2.0, error_if_nonfinite=True)
        opt.step()
    return p.detach()


def build_root_bundle(seed: int, teacher_steps: int, bpd_steps: int) -> dict[str, Any]:
    """Train & freeze one unary TRM root, and extract its 42 length 0..2 train states and 128 length-3 eval states."""
    m, tokens, weight_sha, teacher_loss = train_frozen_trm(seed, teacher_steps=teacher_steps, prefix_len=3)
    with torch.no_grad():
        th, tl, ts = (torch.cat(a) for a in zip(*(roll(m, roster(k), tokens)[-1] for k in range(3))))
        h3, l3, s3 = roll(m, roster(3), tokens)[-1]
    bpd_policy = fit_bpd_l90_policy(m, th, tl, ts, tokens, steps=bpd_steps)
    return {
        "seed": seed,
        "model": m,
        "tokens": tokens,
        "weight_sha256": weight_sha,
        "teacher_loss": teacher_loss,
        "train_h": th,
        "train_l": tl,
        "train_s": ts,
        "eval_h": h3,
        "eval_l": l3,
        "eval_s": s3,
        "bpd_policy": bpd_policy,
    }


def collect_paired_rollouts(
    bundle: dict[str, Any],
    split: str,
    op_id: int,
    gaps: tuple[int, ...] = (1, 2, 3),
    donor_mode: str = "nearest_opp_l90",
    same_bit: bool = False,
    capture_prenorm: bool = False,
) -> dict[str, Any]:
    """Build visit-r opposite-bit (or same-bit) donor edit vs 8 antithetic matched shams, and roll k steps."""
    m = bundle["model"]
    tokens = bundle["tokens"]
    seed = bundle["seed"]
    th64, tl64, ts = bundle["train_h"].double(), bundle["train_l"].double(), bundle["train_s"]
    if split == "fit":
        h_r, l_r, s_r = bundle["train_h"], bundle["train_l"], bundle["train_s"]
        seed_offset = 10000
    elif split == "eval":
        h_r, l_r, s_r = bundle["eval_h"], bundle["eval_l"], bundle["eval_s"]
        seed_offset = 20000
    else:
        raise ValueError(split)

    with torch.no_grad():
        h_rd, l_rd = h_r.double(), l_r.double()
        if same_bit:
            eligible = s_r[:, None] == ts[None, :]
            dist = torch.cdist(l_rd.flatten(1), tl64.flatten(1)).masked_fill(~eligible, torch.inf)
            donor_idx = dist.argmin(1)
            dir_r = tl64[donor_idx] - l_rd
            # Avoid exact zero vector when fit prefix matches itself in tl64: pick second nearest if zero
            zero_mask = (dir_r.flatten(1).norm(dim=-1) < 1e-10)
            if bool(zero_mask.any()):
                dist2 = dist.clone()
                dist2[torch.arange(len(s_r)), donor_idx] = torch.inf
                alt = dist2.argmin(1)
                donor_idx = torch.where(zero_mask, alt, donor_idx)
                dir_r = tl64[donor_idx] - l_rd
            l_don, feas_don = apply_l_edit_strict(l_rd, dir_r)
        elif donor_mode == "nearest_opp_l90":
            eligible = s_r[:, None] != ts[None, :]
            dist = torch.cdist(l_rd.flatten(1), tl64.flatten(1)).masked_fill(~eligible, torch.inf)
            donor_idx = dist.argmin(1)
            l_don, feas_don = apply_l_edit_strict(l_rd, tl64[donor_idx] - l_rd)
        elif donor_mode == "bpd_l90":
            donor_idx = torch.full((len(s_r),), -1, dtype=torch.long)
            l_don, feas_don = apply_l_edit_strict(l_rd, bundle["bpd_policy"][1 - s_r])
        else:
            raise ValueError(donor_mode)
        assert bool(feas_don.all()), f"infeasible visit-r donor edit on seed {seed} split {split}"

        gen = torch.Generator().manual_seed(seed + seed_offset + op_id * 100 + (50 if same_bit else 0))
        qs = [torch.randn(l_rd.shape, dtype=torch.float64, generator=gen) for _ in range(4)]
        shams = []
        for q in qs:
            s_pos, f_pos = apply_l_edit_strict(l_rd, q)
            s_neg, f_neg = apply_l_edit_strict(l_rd, -q)
            assert bool(f_pos.all() and f_neg.all())
            shams.extend([s_pos, s_neg])
        l_shm_r_mean = torch.stack(shams).mean(0)
        delta_r = (l_don - l_shm_r_mean).flatten(1).float()
        delta_r_single_sham = (l_don - shams[0]).flatten(1).float()

        hc, lc, sc = h_r.clone(), l_r.clone(), s_r.clone()
        hd, ld = h_r.clone(), l_don.float().clone()
        sh_states = [(h_r.clone(), sh.float().clone()) for sh in shams]

        by_gap: dict[int, dict[str, Any]] = {}
        for k in range(1, max(gaps) + 1):
            sc = TABLE[op_id, sc]
            if capture_prenorm and k in gaps:
                hc, lc, hc_pre, lc_pre = step_visit_with_prenorm(m, hc, lc, op_id, tokens)
                hd, ld, hd_pre, ld_pre = step_visit_with_prenorm(m, hd, ld, op_id, tokens)
            else:
                hc, lc = step_visit(m, hc, lc, op_id, tokens)
                hd, ld = step_visit(m, hd, ld, op_id, tokens)
                hc_pre = lc_pre = hd_pre = ld_pre = None
            sh_states = [step_visit(m, sh_h, sh_l, op_id, tokens) for sh_h, sh_l in sh_states]
            if k in gaps:
                l_shm_k_mean = torch.stack([sh_l.double() for _, sh_l in sh_states]).mean(0)
                h_shm_k_mean = torch.stack([sh_h.double() for sh_h, _ in sh_states]).mean(0)
                delta_k = (ld.double() - l_shm_k_mean).flatten(1).float()
                delta_k_single = (ld.double() - sh_states[0][1].double()).flatten(1).float()
                entry: dict[str, Any] = {
                    "dr": delta_r,
                    "dr_single": delta_r_single_sham,
                    "dk": delta_k,
                    "dk_single": delta_k_single,
                    "hc": hc.clone(),
                    "lc": lc.clone(),
                    "sc": sc.clone(),
                    "hd": hd.clone(),
                    "ld": ld.clone(),
                    "hs0": sh_states[0][0].clone(),
                    "ls0": sh_states[0][1].clone(),
                    "h_shm_mean": h_shm_k_mean.float(),
                    "l_shm_mean": l_shm_k_mean.float(),
                }
                if capture_prenorm:
                    entry["hc_pre"] = hc_pre.clone()
                    entry["lc_pre"] = lc_pre.clone()
                    entry["hd_pre"] = hd_pre.clone()
                    entry["ld_pre"] = ld_pre.clone()
                by_gap[k] = entry
        return {"donor_idx": donor_idx, "by_gap": by_gap}


def evaluate_proposal_on_gap(
    bundle: dict[str, Any],
    gap_data: dict[str, Any],
    proposal: torch.Tensor | None,
    arm_name: str,
    clean_hit: torch.Tensor | None = None,
    custom_hl: tuple[torch.Tensor, torch.Tensor] | None = None,
    score_against_gold: bool = False,
) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Patch target visit state, verify certificates, and compute full 20-word signature."""
    m = bundle["model"]
    tokens = bundle["tokens"]
    hc, lc, sc = gap_data["hc"], gap_data["lc"], gap_data["sc"]
    gold = labels(sc, tokens)
    cf = labels(1 - sc, tokens)
    target = gold if score_against_gold else cf

    with torch.no_grad():
        is_clean = arm_name == "clean"
        if is_clean:
            he, le = hc.clone(), lc.clone()
            feasible = torch.ones(len(sc), dtype=torch.bool)
            cert = verify_l_only_certificate(m, hc, lc, he, le, feasible, is_clean=True)
            lat_mse = None
            lat_cos = None
        elif custom_hl is not None:
            he, le = custom_hl[0].float(), custom_hl[1].float()
            feasible = torch.ones(len(sc), dtype=torch.bool)
            cert = {
                "h_diff": float((he - hc.float()).abs().max()),
                "head": float((head(m, he) - head(m, hc.float())).abs().max()),
                "l_radius": float((norm(le) - norm(lc.float())).abs().max()),
                "l_chord": float((norm(le - lc.float())).mean()),
                "realized_l_chord_mean": float((norm(le - lc.float())).mean()),
                "realized_l_chord_tok0": float((norm(le - lc.float())[:, 0]).mean()),
                "realized_l_chord_tok1": float((norm(le - lc.float())[:, 1]).mean()),
                "expected_l_chord_mean": float((math.sqrt(2.0) * norm(lc.float())).mean()),
            }
            lat_mse = None
            lat_cos = None
        else:
            assert proposal is not None
            le64, feasible = apply_l_edit_strict(lc.double(), proposal)
            he, le = hc.clone(), le64.float()
            cert = verify_l_only_certificate(m, hc, lc, he, le, feasible, is_clean=False)
            assert cert["h_diff"] == 0.0, (arm_name, cert)
            assert max(cert["head"], cert["l_radius"], cert["l_chord"]) <= CERT_TOL, (arm_name, cert)
            dk = gap_data["dk"].float()
            pf = proposal.float().reshape_as(dk)
            finite_rows = torch.isfinite(pf).all(dim=-1)
            if bool(finite_rows.any()):
                lat_mse = float(F.mse_loss(pf[finite_rows], dk[finite_rows]))
                lat_cos = float(F.cosine_similarity(pf[finite_rows], dk[finite_rows], dim=-1).mean())
            else:
                lat_mse = float("nan")
                lat_cos = float("nan")

        logits = future(m, he.float(), le.float(), tokens, WORDS)
        assert bool(torch.isfinite(logits).all()), f"non-finite logits in {arm_name}"
        counts = outcome_counts(logits, target, feasible)
        hit = (logits.argmax(-1) == target) & feasible[:, None]
        hit_gold = (logits.argmax(-1) == gold) & feasible[:, None]
        metrics: dict[str, Any] = {
            **counts,
            "clean_gold_rev_all": int(hit_gold[:, REV].all(1).sum()),
            "certificate": cert,
            "latent_mse": lat_mse,
            "latent_cos": lat_cos,
        }
        if clean_hit is not None:
            metrics["reset_recovered"] = int((hit[:, RESET] & ~clean_hit[:, RESET]).sum())
            metrics["reset_corrupted"] = int((~hit[:, RESET] & clean_hit[:, RESET]).sum())
            metrics["reset_gross_corruption_rate"] = metrics["reset_corrupted"] / float(len(sc) * len(RESET))
            clean_gold_rev_hit = (logits.argmax(-1) == gold) & feasible[:, None]
            metrics["clean_rev_preserved"] = int(clean_gold_rev_hit[:, REV].all(1).sum())
        else:
            metrics["reset_recovered"] = 0
            metrics["reset_corrupted"] = 0
            metrics["reset_gross_corruption_rate"] = 0.0
            metrics["clean_rev_preserved"] = int(hit_gold[:, REV].all(1).sum())
    return metrics, logits, feasible, hit


REV_WORDS = tuple(WORDS[i] for i in REV)


def eval_rev_all_fast(bundle: dict[str, Any], gap_data: dict[str, Any], proposal: torch.Tensor, arm_name: str) -> tuple[float, float]:
    """Fast exact rev_all + latent MSE evaluation (only 6 reversible words) used exclusively inside TUNE_SEEDS selection."""
    m = bundle["model"]
    tokens = bundle["tokens"]
    hc, lc, sc = gap_data["hc"], gap_data["lc"], gap_data["sc"]
    cf_rev = labels(1 - sc, tokens, words=REV_WORDS)
    with torch.no_grad():
        le64, feasible = apply_l_edit_strict(lc.double(), proposal)
        logits = future(m, hc.float(), le64.float(), tokens, words=REV_WORDS)
        hit = (logits.argmax(-1) == cf_rev) & feasible[:, None]
        rev_all_rate = float(hit.all(1).float().mean())
        dk = gap_data["dk"].float()
        pf = proposal.float().reshape_as(dk)
        finite_rows = torch.isfinite(pf).all(dim=-1)
        mse = float(F.mse_loss(pf[finite_rows], dk[finite_rows])) if bool(finite_rows.any()) else float("inf")
    return rev_all_rate, mse


def tune_within_root_hyperparams(
    tune_bundles: list[dict[str, Any]],
    tune_fit_data: dict[int, dict[str, Any]],
    tune_eval_data: dict[int, dict[str, Any]],
    fit_steps: int,
    primary_gap: int = 1,
) -> dict[str, Any]:
    """Tune (blocks shared across rot/real, per-arm lr & weight_decay) strictly on separate TUNE_SEEDS."""
    blocks_grid = (2, 4)
    lr_grid = (0.01, 0.03)
    wd_grid = (1e-4, 1e-2)
    records = []

    best_by_block: dict[int, dict[str, Any]] = {}
    for blocks in blocks_grid:
        rank = 2 * blocks
        arm_best: dict[str, dict[str, Any]] = {}
        for arm in ("rot", "real"):
            best_cfg = None
            best_key = (-1.0, float("-inf"))
            for lr in lr_grid:
                for wd in wd_grid:
                    rev_scores = []
                    mses = []
                    for b in tune_bundles:
                        sd = b["seed"]
                        fd = tune_fit_data[sd]["by_gap"]
                        ed = tune_eval_data[sd]["by_gap"][primary_gap]
                        pairs_tr = {k: (fd[k]["dr"], fd[k]["dk"]) for k in (1, 2)}
                        model = (
                            DampedRotPredictor(dim=64, blocks=blocks, init_scale=0.8, seed=sd + 500)
                            if arm == "rot"
                            else RealLowRankPredictor(dim=64, rank=rank, init_scale=0.8, seed=sd + 500)
                        )
                        fit_predictor(model, pairs_tr, steps=fit_steps, lr=lr, weight_decay=wd)
                        with torch.no_grad():
                            pred = model(ed["dr"], primary_gap)
                        rev_r, mse_r = eval_rev_all_fast(b, ed, pred, arm)
                        rev_scores.append(rev_r)
                        mses.append(mse_r)
                    mean_rev = float(np.mean(rev_scores))
                    mean_mse = float(np.mean(mses))
                    rec = {
                        "lane": "within_root",
                        "arm": arm,
                        "blocks": blocks,
                        "rank": rank,
                        "lr": lr,
                        "weight_decay": wd,
                        "tune_mean_rev_all": mean_rev,
                        "tune_mean_mse": mean_mse,
                    }
                    records.append(rec)
                    # Maximize tune rev_all; tie-break by lower latent MSE
                    key = (round(mean_rev, 9), -mean_mse)
                    if key > best_key:
                        best_key = key
                        best_cfg = rec
            assert best_cfg is not None
            arm_best[arm] = best_cfg
        combo_rev = 0.5 * (arm_best["rot"]["tune_mean_rev_all"] + arm_best["real"]["tune_mean_rev_all"])
        combo_mse = 0.5 * (arm_best["rot"]["tune_mean_mse"] + arm_best["real"]["tune_mean_mse"])
        best_by_block[blocks] = {
            "blocks": blocks,
            "rank": rank,
            "rot": arm_best["rot"],
            "real": arm_best["real"],
            "combo_rev": combo_rev,
            "combo_mse": combo_mse,
        }

    chosen_blocks = max(
        blocks_grid,
        key=lambda bl: (round(best_by_block[bl]["combo_rev"], 9), -best_by_block[bl]["combo_mse"]),
    )
    chosen = best_by_block[chosen_blocks]
    return {
        "chosen_blocks": chosen_blocks,
        "chosen_rank": 2 * chosen_blocks,
        "rot_lr": chosen["rot"]["lr"],
        "rot_wd": chosen["rot"]["weight_decay"],
        "real_lr": chosen["real"]["lr"],
        "real_wd": chosen["real"]["weight_decay"],
        "grid_records": records,
    }


def fit_and_tune_cross_root(
    train_bundles: list[dict[str, Any]],
    tune_bundles: list[dict[str, Any]],
    op_id: int,
    fit_steps: int,
    donor_mode: str = "nearest_opp_l90",
    primary_gap: int = 1,
    fixed_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit ONE shared cross-root raw-64D and ONE O(32)-equivariant 2x2 operator on TRAIN_SEEDS, tuned on TUNE_SEEDS."""
    tr_roll = {b["seed"]: collect_paired_rollouts(b, "eval", op_id, gaps=(1, 2), donor_mode=donor_mode) for b in train_bundles}
    pairs_tr = {
        k: (
            torch.cat([tr_roll[b["seed"]]["by_gap"][k]["dr"] for b in train_bundles], dim=0),
            torch.cat([tr_roll[b["seed"]]["by_gap"][k]["dk"] for b in train_bundles], dim=0),
        )
        for k in (1, 2)
    }
    pairs_wc = {1: pairs_tr[2], 2: pairs_tr[1]}

    if fixed_meta is not None:
        ch_bl = fixed_meta["raw_blocks"]
        raw_rot_mdl = DampedRotPredictor(dim=64, blocks=ch_bl, init_scale=0.8, seed=9001)
        raw_rot_fit = fit_predictor(
            raw_rot_mdl, pairs_tr, steps=fit_steps,
            lr=fixed_meta["raw_rot_cfg"]["lr"], weight_decay=fixed_meta["raw_rot_cfg"]["weight_decay"]
        )
        raw_real_mdl = RealLowRankPredictor(dim=64, rank=2 * ch_bl, init_scale=0.8, seed=9001)
        raw_real_fit = fit_predictor(
            raw_real_mdl, pairs_tr, steps=fit_steps,
            lr=fixed_meta["raw_real_cfg"]["lr"], weight_decay=fixed_meta["raw_real_cfg"]["weight_decay"]
        )
        raw_wc_mdl = DampedRotPredictor(dim=64, blocks=ch_bl, init_scale=0.8, seed=9001)
        raw_wc_fit = fit_predictor(
            raw_wc_mdl, pairs_wc, steps=fit_steps,
            lr=fixed_meta["raw_rot_cfg"]["lr"], weight_decay=fixed_meta["raw_rot_cfg"]["weight_decay"]
        )
        eq_rot_mdl = TokenEquivRotPredictor(init_scale=0.8)
        eq_rot_fit = fit_predictor(
            eq_rot_mdl, pairs_tr, steps=fit_steps,
            lr=fixed_meta["equiv_rot_cfg"]["lr"], weight_decay=fixed_meta["equiv_rot_cfg"]["weight_decay"]
        )
        eq_real_mdl = TokenEquivRealPredictor(init_scale=0.8)
        eq_real_fit = fit_predictor(
            eq_real_mdl, pairs_tr, steps=fit_steps,
            lr=fixed_meta["equiv_real_cfg"]["lr"], weight_decay=fixed_meta["equiv_real_cfg"]["weight_decay"]
        )
        eq_wc_mdl = TokenEquivRotPredictor(init_scale=0.8)
        eq_wc_fit = fit_predictor(
            eq_wc_mdl, pairs_wc, steps=fit_steps,
            lr=fixed_meta["equiv_rot_cfg"]["lr"], weight_decay=fixed_meta["equiv_rot_cfg"]["weight_decay"]
        )
        return {
            "raw_blocks": ch_bl,
            "raw_rank": 2 * ch_bl,
            "raw_rot": raw_rot_mdl,
            "raw_real": raw_real_mdl,
            "raw_wrong_clock": raw_wc_mdl,
            "equiv_rot": eq_rot_mdl,
            "equiv_real": eq_real_mdl,
            "equiv_wrong_clock": eq_wc_mdl,
            "meta": {
                "reused_primary_hyperparams": True,
                "raw_blocks": ch_bl,
                "raw_rank": 2 * ch_bl,
                "raw_rot_fit": raw_rot_fit,
                "raw_real_fit": raw_real_fit,
                "raw_wc_fit": raw_wc_fit,
                "equiv_rot_fit": eq_rot_fit,
                "equiv_real_fit": eq_real_fit,
                "equiv_wc_fit": eq_wc_fit,
            },
        }

    tu_roll = {b["seed"]: collect_paired_rollouts(b, "eval", op_id, gaps=(1, 2), donor_mode=donor_mode) for b in tune_bundles}
    # 1. Tune raw-64D shared operator
    blocks_grid = (2, 4)
    lr_grid = (0.01, 0.03)
    wd_grid = (1e-4, 1e-2)
    raw_records = []
    best_by_block: dict[int, dict[str, Any]] = {}
    for blocks in blocks_grid:
        rank = 2 * blocks
        arm_best: dict[str, Any] = {}
        for arm in ("rot", "real"):
            best_cfg = None
            best_model = None
            best_fit = None
            best_key = (-1.0, float("-inf"))
            for lr in lr_grid:
                for wd in wd_grid:
                    mdl = (
                        DampedRotPredictor(dim=64, blocks=blocks, init_scale=0.8, seed=9001)
                        if arm == "rot"
                        else RealLowRankPredictor(dim=64, rank=rank, init_scale=0.8, seed=9001)
                    )
                    finfo = fit_predictor(mdl, pairs_tr, steps=fit_steps, lr=lr, weight_decay=wd)
                    revs, mses = [], []
                    for b in tune_bundles:
                        ed = tu_roll[b["seed"]]["by_gap"][primary_gap]
                        with torch.no_grad():
                            pred = mdl(ed["dr"], primary_gap)
                        rev_r, mse_r = eval_rev_all_fast(b, ed, pred, f"cross_raw_{arm}")
                        revs.append(rev_r)
                        mses.append(mse_r)
                    mrev, mmse = float(np.mean(revs)), float(np.mean(mses))
                    rec = {
                        "lane": "cross_root_raw",
                        "arm": arm,
                        "blocks": blocks,
                        "rank": rank,
                        "lr": lr,
                        "weight_decay": wd,
                        "tune_mean_rev_all": mrev,
                        "tune_mean_mse": mmse,
                    }
                    raw_records.append(rec)
                    key = (round(mrev, 9), -mmse)
                    if key > best_key:
                        best_key = key
                        best_cfg = rec
                        best_model = mdl
                        best_fit = finfo
            arm_best[arm] = {"cfg": best_cfg, "model": best_model, "fit": best_fit}
        best_by_block[blocks] = {
            "blocks": blocks,
            "rot": arm_best["rot"],
            "real": arm_best["real"],
            "combo_rev": 0.5 * (arm_best["rot"]["cfg"]["tune_mean_rev_all"] + arm_best["real"]["cfg"]["tune_mean_rev_all"]),
            "combo_mse": 0.5 * (arm_best["rot"]["cfg"]["tune_mean_mse"] + arm_best["real"]["cfg"]["tune_mean_mse"]),
        }
    ch_bl = max(blocks_grid, key=lambda bl: (round(best_by_block[bl]["combo_rev"], 9), -best_by_block[bl]["combo_mse"]))
    ch_raw = best_by_block[ch_bl]
    raw_wc_mdl = DampedRotPredictor(dim=64, blocks=ch_bl, init_scale=0.8, seed=9001)
    raw_wc_fit = fit_predictor(
        raw_wc_mdl,
        pairs_wc,
        steps=fit_steps,
        lr=ch_raw["rot"]["cfg"]["lr"],
        weight_decay=ch_raw["rot"]["cfg"]["weight_decay"],
    )

    # 2. Tune O(32)-equivariant 2x2 shared operator
    equiv_best: dict[str, Any] = {}
    equiv_records = []
    for arm in ("rot", "real"):
        best_cfg = None
        best_model = None
        best_fit = None
        best_key = (-1.0, float("-inf"))
        for lr in lr_grid:
            for wd in wd_grid:
                mdl = TokenEquivRotPredictor(init_scale=0.8) if arm == "rot" else TokenEquivRealPredictor(init_scale=0.8)
                finfo = fit_predictor(mdl, pairs_tr, steps=fit_steps, lr=lr, weight_decay=wd)
                revs, mses = [], []
                for b in tune_bundles:
                    ed = tu_roll[b["seed"]]["by_gap"][primary_gap]
                    with torch.no_grad():
                        pred = mdl(ed["dr"], primary_gap)
                    rev_r, mse_r = eval_rev_all_fast(b, ed, pred, f"cross_equiv_{arm}")
                    revs.append(rev_r)
                    mses.append(mse_r)
                mrev, mmse = float(np.mean(revs)), float(np.mean(mses))
                rec = {
                    "lane": "cross_root_equiv",
                    "arm": arm,
                    "lr": lr,
                    "weight_decay": wd,
                    "tune_mean_rev_all": mrev,
                    "tune_mean_mse": mmse,
                }
                equiv_records.append(rec)
                key = (round(mrev, 9), -mmse)
                if key > best_key:
                    best_key = key
                    best_cfg = rec
                    best_model = mdl
                    best_fit = finfo
        equiv_best[arm] = {"cfg": best_cfg, "model": best_model, "fit": best_fit}
    equiv_wc_mdl = TokenEquivRotPredictor(init_scale=0.8)
    equiv_wc_fit = fit_predictor(
        equiv_wc_mdl,
        pairs_wc,
        steps=fit_steps,
        lr=equiv_best["rot"]["cfg"]["lr"],
        weight_decay=equiv_best["rot"]["cfg"]["weight_decay"],
    )

    return {
        "raw_blocks": ch_bl,
        "raw_rank": 2 * ch_bl,
        "raw_rot": ch_raw["rot"]["model"],
        "raw_real": ch_raw["real"]["model"],
        "raw_wrong_clock": raw_wc_mdl,
        "equiv_rot": equiv_best["rot"]["model"],
        "equiv_real": equiv_best["real"]["model"],
        "equiv_wrong_clock": equiv_wc_mdl,
        "meta": {
            "raw_blocks": ch_bl,
            "raw_rank": 2 * ch_bl,
            "raw_rot_cfg": ch_raw["rot"]["cfg"],
            "raw_real_cfg": ch_raw["real"]["cfg"],
            "raw_rot_fit": ch_raw["rot"]["fit"],
            "raw_real_fit": ch_raw["real"]["fit"],
            "raw_wc_fit": raw_wc_fit,
            "equiv_rot_cfg": equiv_best["rot"]["cfg"],
            "equiv_real_cfg": equiv_best["real"]["cfg"],
            "equiv_rot_fit": equiv_best["rot"]["fit"],
            "equiv_real_fit": equiv_best["real"]["fit"],
            "equiv_wc_fit": equiv_wc_fit,
            "raw_grid": raw_records,
            "equiv_grid": equiv_records,
        },
    }


def compute_preprojector_diagnostic(bundle: dict[str, Any], gap_data: dict[str, Any]) -> dict[str, Any]:
    """Observational diagnostic: does pre-projector state carry causal distinction (no SADL bridge, no optimizer edit)?"""
    m = bundle["model"]
    null_proj = head_null_projector(m)
    sc = gap_data["sc"]
    cf_bit = 1 - sc
    hd, ld = gap_data["hd"], gap_data["ld"]
    hc, lc = gap_data["hc"], gap_data["lc"]
    hd_pre, ld_pre = gap_data["hd_pre"], gap_data["ld_pre"]
    with torch.no_grad():
        # 1. Counterfactual-bit decodability on the rolled-forward donor trajectory
        hd_null = null_proj(hd)
        hd_vis = hd.double() - hd_null
        logits_d = head(m, hd)[:, -1]
        cf_probe = {
            "L_state": loo_linear_probe(ld, cf_bit),
            "H_state": loo_linear_probe(hd, cf_bit),
            "H_null": loo_linear_probe(hd_null, cf_bit),
            "H_vis": loo_linear_probe(hd_vis, cf_bit),
            "L_pre_norm": loo_linear_probe(ld_pre, cf_bit),
            "H_pre_norm": loo_linear_probe(hd_pre, cf_bit),
            "lm_head_logits": loo_linear_probe(logits_d, cf_bit),
        }
        # 2. Donor-vs-sham branch distinguishability (paired N+N binary classification)
        hs0, ls0 = gap_data["hs0"], gap_data["ls0"]
        y_ds = torch.cat([torch.ones(len(sc), dtype=torch.long), torch.zeros(len(sc), dtype=torch.long)])
        hs0_null = null_proj(hs0)
        hs0_vis = hs0.double() - hs0_null
        ds_probe = {
            "L_state": loo_linear_probe(torch.cat([ld, ls0], dim=0), y_ds),
            "H_state": loo_linear_probe(torch.cat([hd, hs0], dim=0), y_ds),
            "H_null": loo_linear_probe(torch.cat([hd_null, hs0_null], dim=0), y_ds),
            "H_vis": loo_linear_probe(torch.cat([hd_vis, hs0_vis], dim=0), y_ds),
            "lm_head_logits": loo_linear_probe(torch.cat([logits_d, head(m, hs0)[:, -1]], dim=0), y_ds),
        }
        # 3. Clean-bit decodability on clean trajectory (reference ceiling)
        hc_null = null_proj(hc)
        clean_probe = {
            "L_state": loo_linear_probe(lc, sc),
            "H_state": loo_linear_probe(hc, sc),
            "H_null": loo_linear_probe(hc_null, sc),
            "lm_head_logits": loo_linear_probe(head(m, hc)[:, -1], sc),
        }
        # 4. Norm ratio of donor-minus-sham difference in H vs L
        dl_norm = float((ld.double() - gap_data["l_shm_mean"].double()).flatten(1).norm(dim=-1).mean())
        dh_norm = float((hd.double() - gap_data["h_shm_mean"].double()).flatten(1).norm(dim=-1).mean())
    return {
        "cf_bit_in_donor_rollout": cf_probe,
        "donor_vs_sham_branch": ds_probe,
        "clean_bit_reference": clean_probe,
        "delta_L_mean_l2": dl_norm,
        "delta_H_mean_l2": dh_norm,
    }


def evaluate_dev_root(
    bundle: dict[str, Any],
    within_cfg: dict[str, Any],
    cross_models: dict[str, Any],
    op_id: int,
    fit_steps: int,
    donor_mode: str = "nearest_opp_l90",
    gaps_to_score: tuple[int, ...] = (1, 3),
    save_raw: bool = True,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Run all frozen predictors, controls, and diagnostics on one fresh development root."""
    sd = bundle["seed"]
    tokens = bundle["tokens"]
    fit_roll = collect_paired_rollouts(bundle, "fit", op_id, gaps=(1, 2), donor_mode=donor_mode)
    eval_roll = collect_paired_rollouts(
        bundle, "eval", op_id, gaps=(1, 2, 3), donor_mode=donor_mode, capture_prenorm=True
    )
    samebit_roll = collect_paired_rollouts(bundle, "eval", op_id, gaps=(1, 3), same_bit=True)

    pairs_tr = {k: (fit_roll["by_gap"][k]["dr"], fit_roll["by_gap"][k]["dk"]) for k in (1, 2)}
    pairs_wc = {1: pairs_tr[2], 2: pairs_tr[1]}

    blocks = within_cfg["chosen_blocks"]
    rank = within_cfg["chosen_rank"]
    p_rot = DampedRotPredictor(dim=64, blocks=blocks, init_scale=0.8, seed=sd + 500)
    p_real = RealLowRankPredictor(dim=64, rank=rank, init_scale=0.8, seed=sd + 500)
    p_wc = DampedRotPredictor(dim=64, blocks=blocks, init_scale=0.8, seed=sd + 500)

    fit_info = {
        "rot": fit_predictor(p_rot, pairs_tr, steps=fit_steps, lr=within_cfg["rot_lr"], weight_decay=within_cfg["rot_wd"]),
        "real": fit_predictor(p_real, pairs_tr, steps=fit_steps, lr=within_cfg["real_lr"], weight_decay=within_cfg["real_wd"]),
        "wrong_clock": fit_predictor(p_wc, pairs_wc, steps=fit_steps, lr=within_cfg["rot_lr"], weight_decay=within_cfg["rot_wd"]),
    }

    derang = make_derangement(64, seed=sd + 70001)
    derang_t = torch.tensor(derang, dtype=torch.long)

    raw_arrays: dict[str, np.ndarray] = {}
    if save_raw:
        raw_arrays["tokens"] = tokens.numpy()
        raw_arrays["derangement"] = np.asarray(derang, dtype=np.int64)
        raw_arrays["donor_idx"] = eval_roll["donor_idx"].numpy()
        raw_arrays["rot_gamma"] = F.softplus(p_rot.raw_gamma).detach().numpy()
        raw_arrays["rot_freq"] = p_rot.freq.detach().numpy()

    by_gap_out: dict[str, Any] = {}
    for k in gaps_to_score:
        gd = eval_roll["by_gap"][k]
        sbd = samebit_roll["by_gap"][k]
        sc = gd["sc"]
        gold = labels(sc, tokens)
        cf = labels(1 - sc, tokens)
        assert torch.equal(gold[:, RESET], cf[:, RESET])

        gen = torch.Generator().manual_seed(sd + 80000 + k * 1000 + op_id * 100)
        with torch.no_grad():
            dr = gd["dr"]
            pred_rot = p_rot(dr, k)
            pred_real = p_real(dr, k)
            pred_wc = p_wc(dr, k)
            pred_shuf = pred_rot[:, derang_t]
            pred_samebit = p_rot(sbd["dr"], k)
            pred_cr_raw_rot = cross_models["raw_rot"](dr, k)
            pred_cr_raw_real = cross_models["raw_real"](dr, k)
            pred_cr_raw_wc = cross_models["raw_wrong_clock"](dr, k)
            pred_cr_eq_rot = cross_models["equiv_rot"](dr, k)
            pred_cr_eq_real = cross_models["equiv_real"](dr, k)
            pred_cr_eq_wc = cross_models["equiv_wrong_clock"](dr, k)

            # Clean opposite-bit full donor at target visit k (unmatched diagnostic)
            hc, lc = gd["hc"], gd["lc"]
            flat_hl = torch.cat([hc.double().flatten(1), lc.double().flatten(1)], dim=1)
            dist_opp = torch.cdist(flat_hl, flat_hl).masked_fill(sc[:, None] == sc[None, :], torch.inf)
            opp_k_idx = dist_opp.argmin(1)

            proposals: dict[str, torch.Tensor | None] = {
                "clean": None,
                "raw": dr,
                "rot": pred_rot,
                "real": pred_real,
                "wrong_clock": pred_wc,
                "shuffled": pred_shuf,
                "samebit_clean_ctrl": pred_samebit,
                "oracle_delta_L": gd["dk"],
                "cross_raw_rot": pred_cr_raw_rot,
                "cross_raw_real": pred_cr_raw_real,
                "cross_raw_wrong_clock": pred_cr_raw_wc,
                "cross_equiv_rot": pred_cr_eq_rot,
                "cross_equiv_real": pred_cr_eq_real,
                "cross_equiv_wrong_clock": pred_cr_eq_wc,
            }
            for j in range(4):
                proposals[f"sham{j}"] = torch.randn(dr.shape, dtype=torch.float32, generator=gen)

            custom_hls: dict[str, tuple[torch.Tensor, torch.Tensor]] = {
                "l_only_swap": (hc, gd["ld"]),
                "h_only_swap": (gd["hd"], lc),
                "full_upstream_swap": (gd["hd"], gd["ld"]),
                "clean_opp_donor_HL": (hc[opp_k_idx], lc[opp_k_idx]),
            }

        arm_names = (*MAIN_ARMS, *CROSS_ARMS)
        n_arms = len(arm_names)
        n_p = len(sc)
        m = bundle["model"]
        dk = gd["dk"].float()

        # Prepare all 22 arm states & certificates, then evaluate all 22 arms in one bit-exact batched future() call
        he_list: list[torch.Tensor] = []
        le_list: list[torch.Tensor] = []
        feas_map: dict[str, torch.Tensor] = {}
        cert_map: dict[str, dict[str, float]] = {}
        lat_map: dict[str, tuple[float | None, float | None]] = {}

        with torch.no_grad():
            for name in arm_names:
                if name == "clean":
                    he, le = hc.clone(), lc.clone()
                    feas = torch.ones(n_p, dtype=torch.bool)
                    cert = verify_l_only_certificate(m, hc, lc, he, le, feas, is_clean=True)
                    lmse, lcos = None, None
                elif name in custom_hls:
                    he, le = custom_hls[name][0].float(), custom_hls[name][1].float()
                    feas = torch.ones(n_p, dtype=torch.bool)
                    cert = {
                        "h_diff": float((he - hc.float()).abs().max()),
                        "head": float((head(m, he) - head(m, hc.float())).abs().max()),
                        "l_radius": float((norm(le) - norm(lc.float())).abs().max()),
                        "l_chord": float((norm(le - lc.float())).mean()),
                        "realized_l_chord_mean": float((norm(le - lc.float())).mean()),
                        "realized_l_chord_tok0": float((norm(le - lc.float())[:, 0]).mean()),
                        "realized_l_chord_tok1": float((norm(le - lc.float())[:, 1]).mean()),
                        "expected_l_chord_mean": float((math.sqrt(2.0) * norm(lc.float())).mean()),
                    }
                    lmse, lcos = None, None
                else:
                    prop = proposals[name]
                    assert prop is not None
                    le64, feas = apply_l_edit_strict(lc.double(), prop)
                    he, le = hc.clone(), le64.float()
                    cert = verify_l_only_certificate(m, hc, lc, he, le, feas, is_clean=False)
                    assert cert["h_diff"] == 0.0, (name, cert)
                    assert max(cert["head"], cert["l_radius"], cert["l_chord"]) <= CERT_TOL, (name, cert)
                    pf = prop.float().reshape_as(dk)
                    finite_rows = torch.isfinite(pf).all(dim=-1)
                    if bool(finite_rows.any()):
                        lmse = float(F.mse_loss(pf[finite_rows], dk[finite_rows]))
                        lcos = float(F.cosine_similarity(pf[finite_rows], dk[finite_rows], dim=-1).mean())
                    else:
                        lmse, lcos = float("nan"), float("nan")
                he_list.append(he.float())
                le_list.append(le.float())
                feas_map[name] = feas
                cert_map[name] = cert
                lat_map[name] = (lmse, lcos)

            all_logits = future(
                m, torch.cat(he_list, dim=0), torch.cat(le_list, dim=0), tokens, WORDS
            ).view(n_arms, n_p, len(WORDS), 11)
            assert bool(torch.isfinite(all_logits).all()), f"non-finite logits on seed {sd} gap {k}"

        arm_metrics: dict[str, Any] = {}
        arm_hits: dict[str, torch.Tensor] = {}
        if save_raw:
            raw_arrays[f"k{k}_state"] = sc.numpy()
            raw_arrays[f"k{k}_gold"] = gold.numpy()
            raw_arrays[f"k{k}_counterfactual"] = cf.numpy()

        clean_hit_ref: torch.Tensor | None = None
        for idx_arm, name in enumerate(arm_names):
            alogits = all_logits[idx_arm]
            afeas = feas_map[name]
            counts = outcome_counts(alogits, cf, afeas)
            ahit = (alogits.argmax(-1) == cf) & afeas[:, None]
            ahit_gold = (alogits.argmax(-1) == gold) & afeas[:, None]
            if name == "clean":
                clean_hit_ref = ahit
                rst_rec, rst_cor, rst_rate = 0, 0, 0.0
            else:
                assert clean_hit_ref is not None
                rst_rec = int((ahit[:, RESET] & ~clean_hit_ref[:, RESET]).sum())
                rst_cor = int((~ahit[:, RESET] & clean_hit_ref[:, RESET]).sum())
                rst_rate = rst_cor / float(n_p * len(RESET))
            lmse, lcos = lat_map[name]
            arm_metrics[name] = {
                **counts,
                "clean_gold_rev_all": int(ahit_gold[:, REV].all(1).sum()),
                "clean_rev_preserved": int(ahit_gold[:, REV].all(1).sum()),
                "certificate": cert_map[name],
                "latent_mse": lmse,
                "latent_cos": lcos,
                "reset_recovered": rst_rec,
                "reset_corrupted": rst_cor,
                "reset_gross_corruption_rate": rst_rate,
            }
            arm_hits[name] = ahit
            if save_raw:
                raw_arrays[f"k{k}_{name}_logits"] = alogits.numpy()
                raw_arrays[f"k{k}_{name}_feasible"] = afeas.numpy()

        # Primary paired contrast on this gap: rot - real
        a = arm_hits["rot"][:, REV].all(1)
        b = arm_hits["real"][:, REV].all(1)
        n_p = len(sc)
        rot_minus_real = (int(a.sum()) - int(b.sum())) / float(n_p)
        rot_minus_raw = (arm_metrics["rot"]["rev_all"] - arm_metrics["raw"]["rev_all"]) / float(n_p)
        rot_minus_wc = (arm_metrics["rot"]["rev_all"] - arm_metrics["wrong_clock"]["rev_all"]) / float(n_p)
        cr_raw_diff = (arm_metrics["cross_raw_rot"]["rev_all"] - arm_metrics["cross_raw_real"]["rev_all"]) / float(n_p)
        cr_eq_diff = (arm_metrics["cross_equiv_rot"]["rev_all"] - arm_metrics["cross_equiv_real"]["rev_all"]) / float(n_p)

        # Six root-level sham contrasts (FDN-07 convention: 4 sham-clean + 2 sham-sham)
        shams = [
            (arm_metrics[f"sham{j}"]["rev_all"] - arm_metrics["clean"]["rev_all"]) / float(n_p)
            for j in range(4)
        ] + [
            (arm_metrics[f"sham{j}"]["rev_all"] - arm_metrics[f"sham{j + 1}"]["rev_all"]) / float(n_p)
            for j in (0, 2)
        ]

        preproj = compute_preprojector_diagnostic(bundle, gd)
        by_gap_out[str(k)] = {
            "gap": k,
            "target_visit": 3 + k,
            "n_prefixes": n_p,
            "rot_minus_real": rot_minus_real,
            "paired_gain_rot_over_real": int((a & ~b).sum()),
            "paired_loss_rot_vs_real": int((~a & b).sum()),
            "rot_minus_raw": rot_minus_raw,
            "rot_minus_wrong_clock": rot_minus_wc,
            "cross_raw_rot_minus_real": cr_raw_diff,
            "cross_equiv_rot_minus_real": cr_eq_diff,
            "shams": shams,
            "arms": arm_metrics,
            "preprojector_diagnostic": preproj,
        }

    root_rec = {
        "seed": sd,
        "tokens": tokens.tolist(),
        "weight_sha256": bundle["weight_sha256"],
        "teacher_loss": bundle["teacher_loss"],
        "fits": fit_info,
        "rot_learned_gamma": [float(v) for v in F.softplus(p_rot.raw_gamma).detach().tolist()],
        "rot_learned_freq": [float(v) for v in p_rot.freq.detach().tolist()],
        "gaps": by_gap_out,
    }
    return root_rec, raw_arrays


def aggregate_roots(roots: list[dict[str, Any]], gap_key: str) -> dict[str, Any]:
    """Aggregate root-level uncertainty, pooled counts, certificates, and vetoes for one gap."""
    all_arms = (*MAIN_ARMS, *CROSS_ARMS)
    n_roots = len(roots)
    n_p = roots[0]["gaps"][gap_key]["n_prefixes"]
    total_p = n_roots * n_p

    pooled: dict[str, Any] = {}
    for arm in all_arms:
        per_word = [0] * len(WORDS)
        for r in roots:
            pw = r["gaps"][gap_key]["arms"][arm]["per_word"]
            for i, v in enumerate(pw):
                per_word[i] += v
        rev_rates = [r["gaps"][gap_key]["arms"][arm]["rev_all"] / float(n_p) for r in roots]
        mses = [
            r["gaps"][gap_key]["arms"][arm]["latent_mse"]
            for r in roots
            if r["gaps"][gap_key]["arms"][arm]["latent_mse"] is not None
        ]
        coss = [
            r["gaps"][gap_key]["arms"][arm]["latent_cos"]
            for r in roots
            if r["gaps"][gap_key]["arms"][arm]["latent_cos"] is not None
        ]
        pooled[arm] = {
            "ix": sum(r["gaps"][gap_key]["arms"][arm]["ix"] for r in roots),
            "both": sum(r["gaps"][gap_key]["arms"][arm]["both"] for r in roots),
            "rev": sum(r["gaps"][gap_key]["arms"][arm]["rev"] for r in roots),
            "rev_all": sum(r["gaps"][gap_key]["arms"][arm]["rev_all"] for r in roots),
            "rev_all_rate": float(np.mean(rev_rates)),
            "rev_all_ci95": bootstrap_ci(rev_rates),
            "reset": sum(r["gaps"][gap_key]["arms"][arm]["reset"] for r in roots),
            "reset_rate": sum(r["gaps"][gap_key]["arms"][arm]["reset"] for r in roots) / float(total_p * len(RESET)),
            "reset_all": sum(r["gaps"][gap_key]["arms"][arm]["reset_all"] for r in roots),
            "full": sum(r["gaps"][gap_key]["arms"][arm]["full"] for r in roots),
            "clean_gold_rev_all": sum(r["gaps"][gap_key]["arms"][arm]["clean_gold_rev_all"] for r in roots),
            "clean_rev_preserved": sum(r["gaps"][gap_key]["arms"][arm]["clean_rev_preserved"] for r in roots),
            "reset_recovered": sum(r["gaps"][gap_key]["arms"][arm]["reset_recovered"] for r in roots),
            "reset_corrupted": sum(r["gaps"][gap_key]["arms"][arm]["reset_corrupted"] for r in roots),
            "reset_gross_corruption_rate": sum(r["gaps"][gap_key]["arms"][arm]["reset_corrupted"] for r in roots)
            / float(total_p * len(RESET)),
            "infeasible_count": sum(r["gaps"][gap_key]["arms"][arm]["infeasible_count"] for r in roots),
            "per_word": per_word,
            "mean_latent_mse": float(np.mean(mses)) if mses else None,
            "mean_latent_cos": float(np.mean(coss)) if coss else None,
            "mean_realized_l_chord": float(
                np.mean([r["gaps"][gap_key]["arms"][arm]["certificate"]["realized_l_chord_mean"] for r in roots])
            ),
        }

    primary_diffs = [r["gaps"][gap_key]["rot_minus_real"] for r in roots]
    raw_diffs = [r["gaps"][gap_key]["rot_minus_raw"] for r in roots]
    wc_diffs = [r["gaps"][gap_key]["rot_minus_wrong_clock"] for r in roots]
    cr_raw_diffs = [r["gaps"][gap_key]["cross_raw_rot_minus_real"] for r in roots]
    cr_eq_diffs = [r["gaps"][gap_key]["cross_equiv_rot_minus_real"] for r in roots]

    max_l_only_cert_err = max(
        max(
            r["gaps"][gap_key]["arms"][arm]["certificate"]["h_diff"],
            r["gaps"][gap_key]["arms"][arm]["certificate"]["head"],
            r["gaps"][gap_key]["arms"][arm]["certificate"]["l_radius"],
            r["gaps"][gap_key]["arms"][arm]["certificate"]["l_chord"],
        )
        for r in roots
        for arm in L_ONLY_EXACT_ARMS
    )
    max_h_diff_l_only = max(
        r["gaps"][gap_key]["arms"][arm]["certificate"]["h_diff"] for r in roots for arm in L_ONLY_EXACT_ARMS
    )

    clean_reset_rate = pooled["clean"]["reset_rate"]
    rot_reset_drop = clean_reset_rate - pooled["rot"]["reset_rate"]
    rot_reset_gross = pooled["rot"]["reset_gross_corruption_rate"]
    max_sham_rev = max(pooled[f"sham{j}"]["rev_all"] for j in range(4))

    vetoes = {
        "primary_ge_10pp": bool(float(np.mean(primary_diffs)) >= 0.10),
        "beats_raw": bool(pooled["rot"]["rev_all"] > pooled["raw"]["rev_all"]),
        "beats_wrong_clock": bool(pooled["rot"]["rev_all"] > pooled["wrong_clock"]["rev_all"]),
        "beats_shuffled_and_shams": bool(
            pooled["rot"]["rev_all"] > pooled["shuffled"]["rev_all"] and pooled["rot"]["rev_all"] > max_sham_rev
        ),
        "reset_drop_le_5pp": bool(rot_reset_drop <= 0.05),
        "reset_gross_corruption_le_5pct": bool(rot_reset_gross <= 0.05),
        "certificates_pass": bool(max_l_only_cert_err <= CERT_TOL and max_h_diff_l_only == 0.0),
    }
    vetoes["all_passed"] = all(vetoes.values())

    # Aggregate pre-projector diagnostics across dev roots
    preproj_summary: dict[str, Any] = {}
    for group in ("cf_bit_in_donor_rollout", "donor_vs_sham_branch", "clean_bit_reference"):
        keys = list(roots[0]["gaps"][gap_key]["preprojector_diagnostic"][group].keys())
        preproj_summary[group] = {
            k: {
                "mean_loo_acc": float(
                    np.mean([r["gaps"][gap_key]["preprojector_diagnostic"][group][k]["loo_acc"] for r in roots])
                ),
                "mean_snr": float(
                    np.mean([r["gaps"][gap_key]["preprojector_diagnostic"][group][k]["snr"] for r in roots])
                ),
            }
            for k in keys
        }
    preproj_summary["mean_delta_L_l2"] = float(
        np.mean([r["gaps"][gap_key]["preprojector_diagnostic"]["delta_L_mean_l2"] for r in roots])
    )
    preproj_summary["mean_delta_H_l2"] = float(
        np.mean([r["gaps"][gap_key]["preprojector_diagnostic"]["delta_H_mean_l2"] for r in roots])
    )

    return {
        "gap": int(gap_key),
        "n_roots": n_roots,
        "n_prefixes_per_root": n_p,
        "total_prefixes": total_p,
        "primary_rot_minus_real": {
            "mean": float(np.mean(primary_diffs)),
            "ci95": bootstrap_ci(primary_diffs),
            "sign_test": exact_sign_pvalues(primary_diffs),
            "paired_gain": sum(r["gaps"][gap_key]["paired_gain_rot_over_real"] for r in roots),
            "paired_loss": sum(r["gaps"][gap_key]["paired_loss_rot_vs_real"] for r in roots),
            "per_root": primary_diffs,
        },
        "rot_minus_raw": {
            "mean": float(np.mean(raw_diffs)),
            "ci95": bootstrap_ci(raw_diffs),
            "sign_test": exact_sign_pvalues(raw_diffs),
        },
        "rot_minus_wrong_clock": {
            "mean": float(np.mean(wc_diffs)),
            "ci95": bootstrap_ci(wc_diffs),
            "sign_test": exact_sign_pvalues(wc_diffs),
        },
        "cross_raw_rot_minus_real": {
            "mean": float(np.mean(cr_raw_diffs)),
            "ci95": bootstrap_ci(cr_raw_diffs),
            "sign_test": exact_sign_pvalues(cr_raw_diffs),
        },
        "cross_equiv_rot_minus_real": {
            "mean": float(np.mean(cr_eq_diffs)),
            "ci95": bootstrap_ci(cr_eq_diffs),
            "sign_test": exact_sign_pvalues(cr_eq_diffs),
        },
        "max_l_only_certificate_error": max_l_only_cert_err,
        "max_l_only_h_diff": max_h_diff_l_only,
        "rot_reset_drop_vs_clean": rot_reset_drop,
        "vetoes": vetoes,
        "pooled_arms": pooled,
        "preprojector_summary": preproj_summary,
    }


def run_lane(
    train_bundles: list[dict[str, Any]],
    tune_bundles: list[dict[str, Any]],
    dev_bundles: list[dict[str, Any]],
    op_id: int,
    donor_mode: str,
    fit_steps: int,
    out_raw_dir: Path | None,
    save_raw: bool,
    fixed_within_cfg: dict[str, Any] | None = None,
    fixed_cross_meta: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Run tuning on TUNE_SEEDS (or reuse primary frozen hyperparams on secondary lanes), cross-root fit on TRAIN_SEEDS, and frozen evaluation on DEV_SEEDS."""
    if fixed_within_cfg is not None:
        within_cfg = {
            "reused_primary_hyperparams": True,
            "chosen_blocks": fixed_within_cfg["chosen_blocks"],
            "chosen_rank": fixed_within_cfg["chosen_rank"],
            "rot_lr": fixed_within_cfg["rot_lr"],
            "rot_wd": fixed_within_cfg["rot_wd"],
            "real_lr": fixed_within_cfg["real_lr"],
            "real_wd": fixed_within_cfg["real_wd"],
        }
    else:
        tune_fit_data = {
            b["seed"]: collect_paired_rollouts(b, "fit", op_id, gaps=(1, 2), donor_mode=donor_mode) for b in tune_bundles
        }
        tune_eval_data = {
            b["seed"]: collect_paired_rollouts(b, "eval", op_id, gaps=(1, 2), donor_mode=donor_mode) for b in tune_bundles
        }
        within_cfg = tune_within_root_hyperparams(tune_bundles, tune_fit_data, tune_eval_data, fit_steps=fit_steps)
    cross_models = fit_and_tune_cross_root(
        train_bundles, tune_bundles, op_id=op_id, fit_steps=fit_steps, donor_mode=donor_mode, fixed_meta=fixed_cross_meta
    )

    roots = []
    raw_hashes: dict[str, str] = {}
    for b in dev_bundles:
        rec, raw_arr = evaluate_dev_root(
            b,
            within_cfg=within_cfg,
            cross_models=cross_models,
            op_id=op_id,
            fit_steps=fit_steps,
            donor_mode=donor_mode,
            gaps_to_score=(1, 3),
            save_raw=save_raw,
        )
        roots.append(rec)
        if save_raw and out_raw_dir is not None:
            out_raw_dir.mkdir(parents=True, exist_ok=True)
            f = out_raw_dir / f"raw-{b['seed']}.npz"
            np.savez_compressed(f, **raw_arr)
            raw_hashes[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()

    agg_k1 = aggregate_roots(roots, "1")
    agg_k3 = aggregate_roots(roots, "3")
    return {
        "op_id": op_id,
        "op_name": ("I", "X")[op_id],
        "donor_mode": donor_mode,
        "within_root_tuning": within_cfg,
        "cross_root_meta": cross_models["meta"],
        "param_counts": {
            "within_blocks": within_cfg["chosen_blocks"],
            "within_rank": within_cfg["chosen_rank"],
            "within_rot_params": count_parameters(DampedRotPredictor(64, within_cfg["chosen_blocks"])),
            "within_real_params": count_parameters(RealLowRankPredictor(64, within_cfg["chosen_rank"])),
            "cross_raw_rot_params": count_parameters(cross_models["raw_rot"]),
            "cross_raw_real_params": count_parameters(cross_models["raw_real"]),
            "cross_equiv_rot_params": count_parameters(cross_models["equiv_rot"]),
            "cross_equiv_real_params": count_parameters(cross_models["equiv_real"]),
        },
        "gap_1_primary": agg_k1,
        "gap_3_unseen": agg_k3,
        "roots": roots,
    }, raw_hashes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    assert len(WORDS) == 20 and len(REV) == 6 and len(RESET) == 14

    args.out.mkdir(parents=True, exist_ok=False)
    t0 = time.monotonic()

    if args.smoke:
        teacher_steps, fit_steps, bpd_steps = 8, 20, 4
        train_seeds = (SMOKE_SEED,)
        tune_seeds = (SMOKE_SEED,)
        dev_seeds = (SMOKE_SEED,)
        scope = "engineering smoke only (excluded from scientific statistics)"
    else:
        teacher_steps, fit_steps, bpd_steps = 128, 240, 32
        train_seeds = TRAIN_SEEDS
        tune_seeds = TUNE_SEEDS
        dev_seeds = DEV_SEEDS
        scope = "fresh development only (no sealed confirmation cohort)"

    # Train & freeze all distinct root models once
    all_unique_seeds = []
    for sd in (*train_seeds, *tune_seeds, *dev_seeds):
        if sd not in all_unique_seeds:
            all_unique_seeds.append(sd)

    bundles_by_seed: dict[int, dict[str, Any]] = {}
    for sd in all_unique_seeds:
        b0 = time.monotonic()
        bundles_by_seed[sd] = build_root_bundle(sd, teacher_steps=teacher_steps, bpd_steps=bpd_steps)
        print(
            f"[root {sd}] trained & frozen in {time.monotonic() - b0:.2f}s "
            f"(loss={bundles_by_seed[sd]['teacher_loss']:.5f}, sha={bundles_by_seed[sd]['weight_sha256'][:12]})",
            flush=True,
        )

    train_bundles = [bundles_by_seed[s] for s in train_seeds]
    tune_bundles = [bundles_by_seed[s] for s in tune_seeds]
    dev_bundles = [bundles_by_seed[s] for s in dev_seeds]

    # 1. Primary registered lane: X clock (op=1), nearest opposite-bit donor L edit at visit r=3
    primary_lane, primary_raw_hashes = run_lane(
        train_bundles,
        tune_bundles,
        dev_bundles,
        op_id=1,
        donor_mode="nearest_opp_l90",
        fit_steps=fit_steps,
        out_raw_dir=args.out / "raw",
        save_raw=True,
    )
    print(
        f"[PRIMARY X/nearest_opp_l90 k=1] rot-real={primary_lane['gap_1_primary']['primary_rot_minus_real']['mean']:+.4f} "
        f"| rot={primary_lane['gap_1_primary']['pooled_arms']['rot']['rev_all_rate']:.4f} "
        f"real={primary_lane['gap_1_primary']['pooled_arms']['real']['rev_all_rate']:.4f} "
        f"raw={primary_lane['gap_1_primary']['pooled_arms']['raw']['rev_all_rate']:.4f} "
        f"wc={primary_lane['gap_1_primary']['pooled_arms']['wrong_clock']['rev_all_rate']:.4f} "
        f"swapHL={primary_lane['gap_1_primary']['pooled_arms']['full_upstream_swap']['rev_all_rate']:.4f}",
        flush=True,
    )

    # 2. Secondary diagnostic: I clock (op=0), nearest opposite-bit donor L edit (reusing primary frozen hyperparams)
    idle_lane, _ = run_lane(
        train_bundles,
        tune_bundles,
        dev_bundles,
        op_id=0,
        donor_mode="nearest_opp_l90",
        fit_steps=fit_steps,
        out_raw_dir=None,
        save_raw=False,
        fixed_within_cfg=primary_lane["within_root_tuning"],
        fixed_cross_meta=primary_lane["cross_root_meta"],
    )
    # 3. Secondary diagnostic: X clock (op=1), FDN-07 bpd_l90 visit-r edit (reusing primary frozen hyperparams)
    bpd_x_lane, _ = run_lane(
        train_bundles,
        tune_bundles,
        dev_bundles,
        op_id=1,
        donor_mode="bpd_l90",
        fit_steps=fit_steps,
        out_raw_dir=None,
        save_raw=False,
        fixed_within_cfg=primary_lane["within_root_tuning"],
        fixed_cross_meta=primary_lane["cross_root_meta"],
    )
    # 4. Secondary diagnostic: I clock (op=0), FDN-07 bpd_l90 visit-r edit (reusing primary frozen hyperparams)
    bpd_i_lane, _ = run_lane(
        train_bundles,
        tune_bundles,
        dev_bundles,
        op_id=0,
        donor_mode="bpd_l90",
        fit_steps=fit_steps,
        out_raw_dir=None,
        save_raw=False,
        fixed_within_cfg=primary_lane["within_root_tuning"],
        fixed_cross_meta=primary_lane["cross_root_meta"],
    )

    wall = time.monotonic() - t0
    pkg_dir = Path(__file__).resolve().parent
    source_hashes = {
        fname: hashlib.sha256((pkg_dir / fname).read_bytes()).hexdigest()
        for fname in ("PROTOCOL.md", "REGISTRATION.json", "unary_env.py", "predictors.py", "experiment.py")
        if (pkg_dir / fname).exists()
    }

    root_inventory = {
        "train_roots": [
            {"seed": b["seed"], "weight_sha256": b["weight_sha256"], "teacher_loss": b["teacher_loss"]}
            for b in train_bundles
        ],
        "tune_roots": [
            {"seed": b["seed"], "weight_sha256": b["weight_sha256"], "teacher_loss": b["teacher_loss"]}
            for b in tune_bundles
        ],
        "dev_roots": [
            {"seed": b["seed"], "weight_sha256": b["weight_sha256"], "teacher_loss": b["teacher_loss"]}
            for b in dev_bundles
        ],
    }

    receipt = {
        "experiment_id": "BPD-ROT-JEPA-01",
        "scope": scope,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": str(np.__version__),
        "threads": 1,
        "deterministic_algorithms": True,
        "budgets": {"teacher_steps": teacher_steps, "fit_steps": fit_steps, "bpd_steps": bpd_steps},
        "word_names": list(WORD_NAMES),
        "rev_indices": REV,
        "reset_indices": RESET,
        "wall_seconds": wall,
        "source_sha256": source_hashes,
        "raw_sha256": primary_raw_hashes,
        "root_inventory": root_inventory,
        "primary_lane": primary_lane,
        "secondary_diagnostics": {
            "idle_I_nearest_opp_l90": {
                k: v for k, v in idle_lane.items() if k != "roots"
            },
            "clock_X_bpd_l90": {
                k: v for k, v in bpd_x_lane.items() if k != "roots"
            },
            "idle_I_bpd_l90": {
                k: v for k, v in bpd_i_lane.items() if k != "roots"
            },
        },
    }
    (args.out / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Compact summary.json (excludes per-root verbose fit lists for clean reading)
    summary = {
        "experiment_id": "BPD-ROT-JEPA-01",
        "scope": scope,
        "wall_seconds": wall,
        "budgets": receipt["budgets"],
        "source_sha256": source_hashes,
        "raw_sha256": primary_raw_hashes,
        "param_counts": primary_lane["param_counts"],
        "within_root_tuning": {
            k: v for k, v in primary_lane["within_root_tuning"].items() if k != "grid_records"
        },
        "primary_k1": primary_lane["gap_1_primary"],
        "secondary_k3_unseen": primary_lane["gap_3_unseen"],
        "secondary_diagnostics_compact": {
            name: {
                "param_counts": lane["param_counts"],
                "k1_rot_minus_real": lane["gap_1_primary"]["primary_rot_minus_real"],
                "k1_pooled": {
                    arm: {
                        "rev_all": lane["gap_1_primary"]["pooled_arms"][arm]["rev_all"],
                        "rev_all_rate": lane["gap_1_primary"]["pooled_arms"][arm]["rev_all_rate"],
                        "ix": lane["gap_1_primary"]["pooled_arms"][arm]["ix"],
                        "reset_rate": lane["gap_1_primary"]["pooled_arms"][arm]["reset_rate"],
                        "mean_latent_mse": lane["gap_1_primary"]["pooled_arms"][arm]["mean_latent_mse"],
                        "mean_latent_cos": lane["gap_1_primary"]["pooled_arms"][arm]["mean_latent_cos"],
                    }
                    for arm in ("clean", "raw", "rot", "real", "wrong_clock", "shuffled", "oracle_delta_L", "h_only_swap", "full_upstream_swap", "clean_opp_donor_HL")
                },
                "k3_rot_minus_real": lane["gap_3_unseen"]["primary_rot_minus_real"],
                "k3_pooled": {
                    arm: {
                        "rev_all": lane["gap_3_unseen"]["pooled_arms"][arm]["rev_all"],
                        "rev_all_rate": lane["gap_3_unseen"]["pooled_arms"][arm]["rev_all_rate"],
                        "ix": lane["gap_3_unseen"]["pooled_arms"][arm]["ix"],
                        "mean_latent_mse": lane["gap_3_unseen"]["pooled_arms"][arm]["mean_latent_mse"],
                        "mean_latent_cos": lane["gap_3_unseen"]["pooled_arms"][arm]["mean_latent_cos"],
                    }
                    for arm in ("clean", "raw", "rot", "real", "wrong_clock", "shuffled", "oracle_delta_L", "full_upstream_swap", "clean_opp_donor_HL")
                },
            }
            for name, lane in (
                ("idle_I_nearest_opp_l90", idle_lane),
                ("clock_X_bpd_l90", bpd_x_lane),
                ("idle_I_bpd_l90", bpd_i_lane),
            )
        },
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if not args.smoke:
        pilot_spec = {
            "schema_version": 1,
            "experiment_id": "BPD-ROT-JEPA-01",
            "independent_unit": "independent fitted unary TRM model/symbol root within fixed unary algebra",
            "alpha": "0.05",
            "scientific_min_effect": "0.10",
            "target_effect": "0.20",
            "measurement_resolution": "1/128",
            "sham_quantile": "0.95",
            "sham_confidence": "0.95",
            "planned_comparisons": 1,
            "confirm_units_planned": 64,
            "pilot_from_development_only": True,
            "heldout_sealed": False,
            "units_independent": True,
            "pilot": [
                {
                    "unit_id": str(r["seed"]),
                    "paired_effect": str(r["gaps"]["1"]["rot_minus_real"]),
                    "sham_effects": [str(x) for x in r["gaps"]["1"]["shams"]],
                }
                for r in primary_lane["roots"]
            ],
        }
        (args.out / "pilot.json").write_text(json.dumps(pilot_spec, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"Completed in {wall:.2f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
