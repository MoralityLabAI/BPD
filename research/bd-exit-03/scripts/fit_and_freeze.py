#!/usr/bin/env python3
"""BD-EXIT-03 Phase A: Fit Cheap Stopping Heads on `train`, Calibrate 1-Param `tau` on `cal`, Freeze BEFORE `test`.

Uses strictly the cached `train` (96 roots = 192 plays) and `cal` (72 roots = 144 plays) hidden states &
offline JVP-flux teacher targets (`0 MiB` GPU, zero access to `#492` test or `BD-EXIT-03` fresh test!).

Saves compact float32 weights to `frozen_heads/weights_{arm}_typed.npz` and embeds its SHA-256 plus all
1-parameter scalar thresholds (`matched_25pct`, `ni_2pp`) into `frozen_heads/frozen_{arm}_typed.json`.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bd_exit_03.cohorts import build_fresh_test_cohort  # noqa: E402
from bd_exit_03.flops import macs_full_order, macs_tuned_lens_probe  # noqa: E402
from bd_exit_03.schedules import get_ladder, get_physical_order  # noqa: E402
from bd_exit_03.stopping_heads import (  # noqa: E402
    JVP6_FEAT_NAMES,
    MARGIN_FEAT_NAMES,
    build_cheap_traj_features,
    build_margin_features_sequence,
    build_step_state_matrix,
    compose_jvp_surrogate_to_linear_head,
    eval_jvp_surrogate,
    eval_linear_standardized,
    eval_mlp_stop_head,
    fit_centered_ridge_cv,
    fit_mlp_stop_head_cv,
    fit_standardized_logistic_cv,
    fit_tuned_lens_heads_per_step,
    json_sha256,
    macs_stopping_head,
    make_root_folds,
)

CONTROLLER_ORDER: tuple[str, ...] = (
    "tuned_margin",
    "tuned_margin_ps",
    "h0_prompt_ctrl",
    "jvp_surr_only",
    "lin_jvp_distill",
    "lin_direct_match",
    "mlp_jvp_mt",
    "mlp_direct_match",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _auroc(scores: np.ndarray, y: np.ndarray) -> float:
    pos = y == 1
    neg = y == 0
    if pos.sum() == 0 or neg.sum() == 0:
        return float("nan")
    r = rankdata(scores)
    return float((r[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * neg.sum()))


def _load_split(cache_dir: Path, arm: str, sp: str) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    d = dict(np.load(cache_dir / f"{arm}_typed_{sp}.npz"))
    meta = json.loads((cache_dir / f"{arm}_{sp}_meta.json").read_text(encoding="utf-8"))["plays"]
    return d, meta


def _sim_cal_1param(
    meta: list[dict[str, Any]],
    data: dict[str, np.ndarray],
    ladder: list[dict[str, Any]],
    order: tuple[int, ...],
    scores: np.ndarray,
    tau: float,
    ctrl_name: str,
) -> dict[str, Any]:
    n_p = len(meta)
    n_dec = len(ladder) - 1
    accs, visits, macs, full_macs = [], [], [], []
    early = 0
    for i, mp in enumerate(meta):
        S = int(mp["seq_len"])
        nc = int(mp["n_cands"])
        fm = macs_full_order(order, S, nc)
        full_macs.append(fm)

        k_exit = n_dec
        extra_m = 0
        for s in range(n_dec):
            if ctrl_name in ("tuned_margin", "tuned_margin_ps"):
                extra_m += macs_tuned_lens_probe(nc)
            elif ctrl_name == "h0_prompt_ctrl":
                extra_m += macs_stopping_head("linear_standardized", in_dim=1024)
            elif ctrl_name == "jvp_surr_only":
                extra_m += macs_stopping_head("jvp_surrogate_composed", in_dim=2052)
            elif ctrl_name in ("lin_jvp_distill", "lin_direct_match"):
                extra_m += macs_stopping_head("linear_standardized", in_dim=2052)
            else:
                extra_m += macs_stopping_head("mlp_stop_head", in_dim=2052, d_hid=32)
            if float(scores[i, s]) >= tau:
                k_exit = s
                break

        if k_exit < n_dec:
            early += 1
        d_ex = ladder[k_exit]
        run_order = order[: d_ex["visit"] + 1] + tuple(d_ex["tail"])
        accs.append(int(data["correct_exit"][i, k_exit]))
        visits.append(int(len(run_order)))
        macs.append(macs_full_order(run_order, S, nc) + extra_m)

    full_acc = float(np.mean(data["correct_exit"][:, -1]))
    fams = sorted({mp["family"] for mp in meta})
    wf = 0.0
    for f in fams:
        idx = [i for i, mp in enumerate(meta) if mp["family"] == f]
        wf = min(wf, float(np.mean([accs[i] for i in idx]) - np.mean([int(data["correct_exit"][i, -1]) for i in idx])))
    by_r: dict[str, list[int]] = {}
    for i, mp in enumerate(meta):
        by_r.setdefault(mp["root_id"], []).append(accs[i])
    bcf = float(np.mean([int(all(v == 1 for v in vs)) for vs in by_r.values()]))
    mean_m = float(np.mean(macs))
    mean_fm = float(np.mean(full_macs))
    return {
        "acc": float(np.mean(accs)),
        "full_acc": full_acc,
        "delta_acc": float(np.mean(accs) - full_acc),
        "worst_fam_delta": wf,
        "both_cf_rate": bcf,
        "mean_eff_visits": float(np.mean(visits)),
        "visit_savings_frac": (44.0 - float(np.mean(visits))) / 44.0,
        "flop_savings_frac": (mean_fm - mean_m) / mean_fm,
        "early_exit_rate": early / max(1, n_p),
    }


def _calibrate_1param(
    meta: list[dict[str, Any]],
    data: dict[str, np.ndarray],
    ladder: list[dict[str, Any]],
    order: tuple[int, ...],
    scores: np.ndarray,
    ctrl_name: str,
) -> dict[str, Any]:
    grid = sorted(set(np.quantile(scores.ravel(), np.linspace(0.0, 1.0, 81)).tolist() + [-0.01, 1.01]))
    evals = [(float(t), _sim_cal_1param(meta, data, ladder, order, scores, float(t), ctrl_name)) for t in grid]

    out: dict[str, Any] = {}
    # 1. matched_25pct (target 33.0v = 25% visit savings -> matched wall-time race right above the 20% gate!)
    t_m25, r_m25 = min(evals, key=lambda pr: (abs(pr[1]["mean_eff_visits"] - 33.0), -pr[1]["acc"]))
    out["matched_25pct"] = {
        "tau": round(t_m25, 6),
        "cal_metrics": {k: round(v, 5) for k, v in r_m25.items()},
    }

    # 2. ni_2pp (strict original-gate selector on cal: delta >= -2pp, worst_fam >= -5pp, early >= 5%)
    feas = [
        pr for pr in evals
        if pr[1]["delta_acc"] >= -0.02 and pr[1]["worst_fam_delta"] >= -0.05 and pr[1]["early_exit_rate"] >= 0.05
    ]
    if feas:
        t_ni, r_ni = max(feas, key=lambda pr: (pr[1]["flop_savings_frac"], pr[1]["acc"]))
    else:
        t_ni, r_ni = max(evals, key=lambda pr: (pr[1]["delta_acc"], pr[1]["flop_savings_frac"]))
    out["ni_2pp"] = {
        "tau": round(t_ni, 6),
        "cal_metrics": {k: round(v, 5) for k, v in r_ni.items()},
    }
    return out


def _fit_and_freeze_arm(cache_dir: Path, arm: str, out_dir: Path) -> dict[str, Any]:
    ladder = get_ladder(arm, "typed")
    order = get_physical_order(arm)
    n_steps = len(ladder)
    n_dec = n_steps - 1

    tr, tr_meta = _load_split(cache_dir, arm, "train")
    ca, ca_meta = _load_split(cache_dir, arm, "cal")
    assert {m["root_id"] for m in tr_meta}.isdisjoint({m["root_id"] for m in ca_meta})

    folds_play = make_root_folds([m["root_id"] for m in tr_meta], n_folds=4)
    folds_flat = np.repeat(folds_play, n_dec)

    # 1. Exact #492 tuned-lens heads + margin_model + offline JVP teacher model (all strictly train-only!)
    heads = fit_tuned_lens_heads_per_step(tr["h_last_dec"], tr["gt_idx"], tr["n_cands"], reg_multiclass=100.0)
    tr_m = np.stack([build_margin_features_sequence(heads, tr["h_last_dec"][i], int(tr["n_cands"][i])) for i in range(len(tr_meta))])
    ca_m = np.stack([build_margin_features_sequence(heads, ca["h_last_dec"][i], int(ca["n_cands"][i])) for i in range(len(ca_meta))])

    y_full_tr = tr["pred_exit"][:, -1:]
    y_safe_tr = ((tr["pred_exit"][:, :n_dec] == y_full_tr) & (tr["correct_exit"][:, :n_dec] == 1)).astype(np.float64)
    y_match_tr = (tr["pred_exit"][:, :n_dec] == y_full_tr).astype(np.float64)
    y_safe_ca = ((ca["pred_exit"][:, :n_dec] == ca["pred_exit"][:, -1:]) & (ca["correct_exit"][:, :n_dec] == 1)).astype(np.int64)

    # Shared margin_model (#492 exact) & offline JVP teacher jvp6_model (#492 exact)
    m_shared = fit_standardized_logistic_cv(tr_m[:, :n_dec].reshape(-1, 5), y_safe_tr.ravel(), folds_flat, MARGIN_FEAT_NAMES)
    j_teacher = fit_standardized_logistic_cv(tr["jvp6"][:, :n_dec].reshape(-1, 6), y_safe_tr.ravel(), folds_flat, JVP6_FEAT_NAMES)

    tr_js = eval_linear_standardized(j_teacher, tr["jvp6"][:, :n_dec].reshape(-1, 6)).reshape(len(tr_meta), n_dec)
    ca_js = eval_linear_standardized(j_teacher, ca["jvp6"][:, :n_dec].reshape(-1, 6)).reshape(len(ca_meta), n_dec)
    jmu = np.asarray(j_teacher["mean"], dtype=np.float64)
    jsd = np.asarray(j_teacher["std"], dtype=np.float64)
    Jtr_s = np.clip((tr["jvp6"][:, :n_dec].astype(np.float64) - jmu) / jsd, -8.0, 8.0)
    Jca_s = np.clip((ca["jvp6"][:, :n_dec].astype(np.float64) - jmu) / jsd, -8.0, 8.0)

    tr_t = build_cheap_traj_features(tr["h_last_dec"].astype(np.float64))
    ca_t = build_cheap_traj_features(ca["h_last_dec"].astype(np.float64))

    # 2. Fit all per-step controllers strictly on `train` with root-grouped 4-fold CV
    cal_scores: dict[str, np.ndarray] = {
        "tuned_margin": eval_linear_standardized(m_shared, ca_m[:, :n_dec].reshape(-1, 5)).reshape(len(ca_meta), n_dec)
    }
    for cname in CONTROLLER_ORDER[1:]:
        cal_scores[cname] = np.zeros((len(ca_meta), n_dec), dtype=np.float64)

    weights_npz: dict[str, np.ndarray] = {}
    # Store tuned-lens heads in npz too for compact repo storage
    tl_meta: list[dict[str, Any]] = []
    for s in range(n_steps):
        sm: dict[str, Any] = {}
        for nc_s, hd in heads[s].items():
            if hd["kind"] == "binary":
                weights_npz[f"tl_s{s}_nc{nc_s}_w"] = np.asarray(hd["w"], dtype=np.float32)
                sm[nc_s] = {"kind": "binary", "b": float(hd["b"])}
            else:
                weights_npz[f"tl_s{s}_nc{nc_s}_W"] = np.asarray(hd["W"], dtype=np.float32)
                weights_npz[f"tl_s{s}_nc{nc_s}_b"] = np.asarray(hd["b"], dtype=np.float32)
                sm[nc_s] = {"kind": "multiclass", "n_classes": int(hd["n_classes"])}
        tl_meta.append(sm)

    # Save shared margin model + offline JVP teacher metadata (offline teacher not used at inference!)
    weights_npz["m_shared_mu"] = np.asarray(m_shared["mean"], dtype=np.float32)
    weights_npz["m_shared_sd"] = np.asarray(m_shared["std"], dtype=np.float32)
    weights_npz["m_shared_w"] = np.asarray(m_shared["weights"], dtype=np.float32)

    step_meta: dict[str, list[dict[str, Any]]] = {k: [] for k in CONTROLLER_ORDER[1:]}
    distill_diagnostics: list[dict[str, Any]] = []

    h0_tr = tr["h_last_dec"][:, 0].astype(np.float64)
    h0_ca = ca["h_last_dec"][:, 0].astype(np.float64)
    arm_seed = 20270311 if "q1" in arm else 20270322

    for s in range(n_dec):
        Xtr_h = build_step_state_matrix(tr["h_last_dec"], tr_t, s)
        Xca_h = build_step_state_matrix(ca["h_last_dec"], ca_t, s)

        # (a) tuned_margin_ps (stronger per-step margin-only baseline)
        mps = fit_standardized_logistic_cv(tr_m[:, s], y_safe_tr[:, s], folds_play, MARGIN_FEAT_NAMES, reg_grid=(0.5, 2.0, 8.0, 32.0))
        cal_scores["tuned_margin_ps"][:, s] = eval_linear_standardized(mps, ca_m[:, s])
        weights_npz[f"tuned_margin_ps_s{s}_mu"] = np.asarray(mps["mean"], dtype=np.float32)
        weights_npz[f"tuned_margin_ps_s{s}_sd"] = np.asarray(mps["std"], dtype=np.float32)
        weights_npz[f"tuned_margin_ps_s{s}_w"] = np.asarray(mps["weights"], dtype=np.float32)
        step_meta["tuned_margin_ps"].append({"step": s, "bias": float(mps["bias"]), "reg": float(mps["reg"]), "cv_nll": float(mps["cv_nll"])})

        # (b) h0_prompt_ctrl (static prompt-only shortcut control)
        h0m = fit_standardized_logistic_cv(h0_tr, y_match_tr[:, s], folds_play, [f"h0_{k}" for k in range(1024)], reg_grid=(10.0, 50.0, 200.0, 800.0, 3200.0))
        cal_scores["h0_prompt_ctrl"][:, s] = eval_linear_standardized(h0m, h0_ca)
        weights_npz[f"h0_prompt_ctrl_s{s}_mu"] = np.asarray(h0m["mean"], dtype=np.float32)
        weights_npz[f"h0_prompt_ctrl_s{s}_sd"] = np.asarray(h0m["std"], dtype=np.float32)
        weights_npz[f"h0_prompt_ctrl_s{s}_w"] = np.asarray(h0m["weights"], dtype=np.float32)
        step_meta["h0_prompt_ctrl"].append({"step": s, "bias": float(h0m["bias"]), "reg": float(h0m["reg"]), "cv_nll": float(h0m["cv_nll"])})

        # (c) jvp_surr_only (pure offline JVP surrogate -> frozen teacher gate, 0% direct label in student)
        ridge = fit_centered_ridge_cv(Xtr_h, Jtr_s[:, s], folds_play, lam_grid=(20.0, 100.0, 500.0, 2000.0, 8000.0))
        surr = compose_jvp_surrogate_to_linear_head(ridge, j_teacher)
        cal_scores["jvp_surr_only"][:, s] = eval_jvp_surrogate(surr, Xca_h)
        weights_npz[f"jvp_surr_only_s{s}_mu"] = np.asarray(surr["mean"], dtype=np.float32)
        weights_npz[f"jvp_surr_only_s{s}_sd"] = np.asarray(surr["std"], dtype=np.float32)
        weights_npz[f"jvp_surr_only_s{s}_W_jvp"] = np.asarray(surr["W_jvp"], dtype=np.float32)
        weights_npz[f"jvp_surr_only_s{s}_b_jvp"] = np.asarray(surr["b_jvp"], dtype=np.float32)
        weights_npz[f"jvp_surr_only_s{s}_tw"] = np.asarray(surr["teacher_w"], dtype=np.float32)
        step_meta["jvp_surr_only"].append({"step": s, "teacher_b": float(surr["teacher_b"]), "lam": float(surr["lam"]), "cv_mse": float(surr["cv_mse"])})

        # Measure offline JVP surrogate fidelity on cal (R2 and teacher probability correlation)
        Jhat_ca = np.clip((Xca_h - np.asarray(surr["mean"])) / np.asarray(surr["std"]), -8.0, 8.0) @ np.asarray(surr["W_jvp"]) + np.asarray(surr["b_jvp"])
        r2_per_feat = [1.0 - float(np.mean((Jca_s[:, s, k] - Jhat_ca[:, k]) ** 2) / max(1e-9, np.var(Jca_s[:, s, k]))) for k in range(6)]
        corr_teacher = float(np.corrcoef(cal_scores["jvp_surr_only"][:, s], ca_js[:, s])[0, 1])

        # (d) lin_jvp_distill (cheap linear head distilled from 0.5*y_match + 0.5*p_jvp_teacher)
        y_soft = 0.5 * y_match_tr[:, s] + 0.5 * tr_js[:, s]
        ld = fit_standardized_logistic_cv(Xtr_h, y_soft, folds_play, [f"s_{k}" for k in range(Xtr_h.shape[1])], reg_grid=(10.0, 50.0, 200.0, 800.0, 3200.0))
        cal_scores["lin_jvp_distill"][:, s] = eval_linear_standardized(ld, Xca_h)
        weights_npz[f"lin_jvp_distill_s{s}_mu"] = np.asarray(ld["mean"], dtype=np.float32)
        weights_npz[f"lin_jvp_distill_s{s}_sd"] = np.asarray(ld["std"], dtype=np.float32)
        weights_npz[f"lin_jvp_distill_s{s}_w"] = np.asarray(ld["weights"], dtype=np.float32)
        step_meta["lin_jvp_distill"].append({"step": s, "bias": float(ld["bias"]), "reg": float(ld["reg"]), "cv_nll": float(ld["cv_nll"])})

        # (e) lin_direct_match (matched linear NO-JVP ablation, trained ONLY on y_match)
        lm = fit_standardized_logistic_cv(Xtr_h, y_match_tr[:, s], folds_play, [f"s_{k}" for k in range(Xtr_h.shape[1])], reg_grid=(10.0, 50.0, 200.0, 800.0, 3200.0))
        cal_scores["lin_direct_match"][:, s] = eval_linear_standardized(lm, Xca_h)
        weights_npz[f"lin_direct_match_s{s}_mu"] = np.asarray(lm["mean"], dtype=np.float32)
        weights_npz[f"lin_direct_match_s{s}_sd"] = np.asarray(lm["std"], dtype=np.float32)
        weights_npz[f"lin_direct_match_s{s}_w"] = np.asarray(lm["weights"], dtype=np.float32)
        step_meta["lin_direct_match"].append({"step": s, "bias": float(lm["bias"]), "reg": float(lm["reg"]), "cv_nll": float(lm["cv_nll"])})

        # (f) mlp_jvp_mt (cheap 32-hid multi-task MLP distilled from jvp6 + p_jvp + y_match; aux head dropped at inference!)
        mj = fit_mlp_stop_head_cv(Xtr_h, y_match_tr[:, s], tr_js[:, s], Jtr_s[:, s], folds_play, use_jvp=True, seed=arm_seed + s * 100, d_hid=32, wd_grid=(0.05, 0.2, 0.8), aux_w=0.5)
        cal_scores["mlp_jvp_mt"][:, s] = eval_mlp_stop_head(mj, Xca_h)
        weights_npz[f"mlp_jvp_mt_s{s}_mu"] = np.asarray(mj["mean"], dtype=np.float32)
        weights_npz[f"mlp_jvp_mt_s{s}_sd"] = np.asarray(mj["std"], dtype=np.float32)
        weights_npz[f"mlp_jvp_mt_s{s}_W1"] = np.asarray(mj["W1"], dtype=np.float32)
        weights_npz[f"mlp_jvp_mt_s{s}_b1"] = np.asarray(mj["b1"], dtype=np.float32)
        weights_npz[f"mlp_jvp_mt_s{s}_w2"] = np.asarray(mj["w2"], dtype=np.float32)
        step_meta["mlp_jvp_mt"].append({"step": s, "b2": float(mj["b2"]), "d_hid": 32, "wd": float(mj["wd"]), "aux_w": float(mj["aux_w"]), "cv_nll": float(mj["cv_nll"])})

        # (g) mlp_direct_match (matched 32-hid MLP NO-JVP ablation, trained ONLY on y_match)
        md = fit_mlp_stop_head_cv(Xtr_h, y_match_tr[:, s], tr_js[:, s], Jtr_s[:, s], folds_play, use_jvp=False, seed=arm_seed + s * 100, d_hid=32, wd_grid=(0.05, 0.2, 0.8), aux_w=0.0)
        cal_scores["mlp_direct_match"][:, s] = eval_mlp_stop_head(md, Xca_h)
        weights_npz[f"mlp_direct_match_s{s}_mu"] = np.asarray(md["mean"], dtype=np.float32)
        weights_npz[f"mlp_direct_match_s{s}_sd"] = np.asarray(md["std"], dtype=np.float32)
        weights_npz[f"mlp_direct_match_s{s}_W1"] = np.asarray(md["W1"], dtype=np.float32)
        weights_npz[f"mlp_direct_match_s{s}_b1"] = np.asarray(md["b1"], dtype=np.float32)
        weights_npz[f"mlp_direct_match_s{s}_w2"] = np.asarray(md["w2"], dtype=np.float32)
        step_meta["mlp_direct_match"].append({"step": s, "b2": float(md["b2"]), "d_hid": 32, "wd": float(md["wd"]), "aux_w": 0.0, "cv_nll": float(md["cv_nll"])})

        distill_diagnostics.append({
            "step": s,
            "name": ladder[s]["name"],
            "surr_r2_jvp6_mean": round(float(np.mean(r2_per_feat)), 4),
            "surr_corr_p_jvp": round(corr_teacher, 4),
            "cal_auroc_oracle_jvp": round(_auroc(ca_js[:, s], y_safe_ca[:, s]), 4),
            "cal_auroc_jvp_surr": round(_auroc(cal_scores["jvp_surr_only"][:, s], y_safe_ca[:, s]), 4),
            "cal_auroc_lin_jvp": round(_auroc(cal_scores["lin_jvp_distill"][:, s], y_safe_ca[:, s]), 4),
            "cal_auroc_lin_dir": round(_auroc(cal_scores["lin_direct_match"][:, s], y_safe_ca[:, s]), 4),
            "cal_auroc_mlp_jvp": round(_auroc(cal_scores["mlp_jvp_mt"][:, s], y_safe_ca[:, s]), 4),
            "cal_auroc_mlp_dir": round(_auroc(cal_scores["mlp_direct_match"][:, s], y_safe_ca[:, s]), 4),
            "cal_auroc_margin": round(_auroc(cal_scores["tuned_margin"][:, s], y_safe_ca[:, s]), 4),
        })

    # 3. Calibrate 1-parameter scalar thresholds strictly on `cal`
    operating_points: dict[str, Any] = {}
    for cname in CONTROLLER_ORDER:
        operating_points[cname] = _calibrate_1param(ca_meta, ca, ladder, order, cal_scores[cname], cname)

    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f"weights_{arm}_typed.npz"
    np.savez_compressed(npz_path, **weights_npz)
    npz_sha = _sha256_file(npz_path)

    bundle = {
        "schema": "bd-exit-03-frozen-stopping-heads-v1",
        "frozen_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "arm_name": arm,
        "schedule_type": "typed",
        "n_train_plays": len(tr_meta),
        "n_cal_plays": len(ca_meta),
        "train_full_acc": round(float(np.mean(tr["correct_exit"][:, -1])), 5),
        "cal_full_acc": round(float(np.mean(ca["correct_exit"][:, -1])), 5),
        "weights_npz_file": npz_path.name,
        "weights_npz_sha256": npz_sha,
        "weights_npz_bytes": int(npz_path.stat().st_size),
        "tuned_lens_meta": tl_meta,
        "margin_shared_meta": {"bias": float(m_shared["bias"]), "reg": float(m_shared["reg"]), "cv_nll": float(m_shared["cv_nll"])},
        "offline_jvp_teacher_meta": {"reg": float(j_teacher["reg"]), "cv_nll": float(j_teacher["cv_nll"]), "note": "OFFLINE_TEACHER_ONLY_NEVER_RUN_ONLINE"},
        "step_models_meta": step_meta,
        "distill_diagnostics_cal": distill_diagnostics,
        "operating_points": operating_points,
    }
    bundle["bundle_sha256"] = json_sha256(bundle)
    out_p = out_dir / f"frozen_{arm}_typed.json"
    out_p.write_text(json.dumps(bundle, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")

    print(f"[Freeze] {out_p.name} sha={bundle['bundle_sha256'][:16]} npz={npz_path.stat().st_size/1e6:.2f}MB ({npz_sha[:12]})", flush=True)
    for cname in CONTROLLER_ORDER:
        m25 = operating_points[cname]["matched_25pct"]["cal_metrics"]
        ni = operating_points[cname]["ni_2pp"]["cal_metrics"]
        print(
            f"  {cname:18s} | m25: v={m25['mean_eff_visits']:5.2f} acc={m25['acc']*100:5.1f}%({m25['delta_acc']*100:+5.1f}) bCF={m25['both_cf_rate']*100:4.1f}% | "
            f"ni2pp: v={ni['mean_eff_visits']:5.2f} sav={ni['visit_savings_frac']*100:4.1f}% acc={ni['acc']*100:5.1f}%({ni['delta_acc']*100:+5.1f}) wf={ni['worst_fam_delta']*100:+5.1f}",
            flush=True,
        )
    return bundle


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--tokenizer-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "frozen_heads")
    ap.add_argument("--receipts-dir", type=Path, default=ROOT / "receipts")
    ap.add_argument("--fresh-roots-per-family", type=int, default=20)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(args.tokenizer_dir), trust_remote_code=False)
    fresh = build_fresh_test_cohort(tok, roots_per_family=args.fresh_roots_per_family)
    args.receipts_dir.mkdir(parents=True, exist_ok=True)
    (args.receipts_dir / "fresh_cohort_manifest.json").write_text(
        json.dumps(fresh["manifest"], indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"[FreshCohort] n_roots={fresh['manifest']['n_roots']} n_plays={fresh['manifest']['n_plays']} sha={fresh['manifest']['sha256'][:16]} sealed_reads={fresh['manifest']['firewall']['sealed_reads']}", flush=True)

    for arm in ("30m_q1_ord", "30m_q2_ord"):
        _fit_and_freeze_arm(args.cache_dir, arm, args.out_dir)


if __name__ == "__main__":
    main()
