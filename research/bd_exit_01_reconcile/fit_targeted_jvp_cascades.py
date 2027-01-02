#!/usr/bin/env python3
"""BD-EXIT-01 Reconciliation: Train/Cal-Only Targeted-JVP Cascade Fitting & Freezing (0 MiB GPU).

Strictly reads ONLY `train`, `cal`, and `dev` splits + frozen `#487` policy manifests.
NEVER touches `confirm`!

Reference-to-Beat:
  `ref_no_jvp_ucb05`: frozen `#487` `bd_exit_no_jvp` at Clopper-Pearson root-level UCB alpha=0.05
  (`delta=0.10`): on 30m_q2_ord saves 7.30v (16.6%) with 0 JVP calls, 1.7% root disagreement,
  99.2% preservation, and 88.8% GT accuracy.

Targeted-JVP Cascade Candidates (invoking JVP ONLY on borderline / Astra stationary-trap exits!):
  1. `targeted_jvp_grayzone_ucb05` : 3-zone cascade (`p_cheap >= tau_hi` -> cheap exit;
       `p_cheap <= tau_lo` -> cheap continue; gray zone -> 3-dir JVP); calibrated to root UCB <= 0.05.
  2. `targeted_jvp_veto_ucb05`     : Aggressive cheap proposer (`p_cheap >= tau_propose`) gated by
       3-dir JVP ONLY when uncertain (`p_cheap < tau_certain`) OR stationary (`disp_rel <= mult*med`);
       calibrated to root UCB <= 0.05.
  3. `targeted_jvp_1dir_veto_ucb05`: Ultra-fast 1-direction targeted JVP veto (best single probe
       direction selected strictly by 5-fold root-grouped CV inside `train` ONLY; 2 single-token evals
       per JVP call instead of 6); calibrated to root UCB <= 0.05.
  4. `targeted_jvp_upside_save12`  : Higher-upside targeted cascade calibrated to ~11.6v (~26%) savings
       on `cal` with bounded JVP invocation rate (`<= 40%` of evaluated exits), testing whether targeted
       JVP captures `#487`'s `jvp_flux_only @ save_12v` upside at a fraction of its JVP latency.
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

HERE = Path(__file__).resolve().parent
PR487_DIR = HERE.parent / "bd_exit_01"
if str(PR487_DIR) not in sys.path:
    sys.path.insert(0, str(PR487_DIR))

from extract_trajectories_and_jvp import ARM_LADDERS  # noqa: E402
from fit_and_freeze_policies import (  # noqa: E402
    FEAT_IDX,
    augment_with_tuned_lens_features,
    clopper_pearson_ucb,
    fit_l2_logistic_cv_root_grouped,
    load_split_cache,
    score_policy_matrix,
)

ONE_DIR_JVP_CANDIDATES: dict[str, dict[str, Any]] = {
    "tangent": {
        "jvp_dir_kind": "tangent",
        "features": ["jvp_transport_resid", "jvp_tangent_gain", "jvp_tangent_cos"],
    },
    "ortho": {
        "jvp_dir_kind": "ortho",
        "features": ["jvp_ortho_flux", "jvp_ortho_gain"],
    },
    "readout": {
        "jvp_dir_kind": "readout",
        "features": ["jvp_readout_flux"],
    },
}


def fit_best_1dir_jvp_scorer_on_train(
    X_tr: np.ndarray,
    train_d: dict[str, Any],
    n_dec: int,
) -> dict[str, Any]:
    """Select the best single-direction JVP probe strictly via 5-fold root-grouped CV inside `train`."""
    pred_full = train_d["pred_exit"][:, -1]
    root_ids = [p["root_id"] for p in train_d["plays"]]
    uniq_roots = sorted(set(root_ids))
    r2f = {rid: (i % 5) for i, rid in enumerate(uniq_roots)}
    folds = np.array([r2f[r] for r in root_ids], dtype=np.int32)

    cv_summary: dict[str, float] = {}
    best_kind = "tangent"
    best_nll = float("inf")
    fitted_models: dict[str, dict[str, Any]] = {}

    for kind, cfg in ONE_DIR_JVP_CANDIDATES.items():
        # Combine the 1-dir JVP features WITH core cheap summary (abs_margin_probe, disp_rel, energy_kinetic)
        # so the 1-dir JVP verifier makes a calibrated joint veto decision!
        flist = list(cfg["features"]) + ["abs_margin_probe", "disp_rel", "energy_kinetic"]
        f_idxs = [FEAT_IDX[fn] for fn in flist]
        step_models = []
        total_nll = 0.0
        for s in range(n_dec):
            y = (train_d["pred_exit"][:, s] == pred_full).astype(np.float64)
            Xs = X_tr[:, s, :][:, f_idxs]
            w, b, reg, mu, sd = fit_l2_logistic_cv_root_grouped(Xs, y, root_ids)
            step_models.append(
                {
                    "step": s,
                    "reg": reg,
                    "mu": mu.tolist(),
                    "sd": sd.tolist(),
                    "w": w.tolist(),
                    "b": b,
                }
            )
            # Measure exact 5-fold CV NLL at selected reg
            fold_nlls = []
            for f in range(5):
                tr, va = (folds != f), (folds == f)
                if not np.any(va) or np.all(y[tr] == y[tr][0]):
                    continue
                mu_f = np.mean(Xs[tr], axis=0)
                sd_f = np.where(np.std(Xs[tr], axis=0) < 1e-6, 1.0, np.std(Xs[tr], axis=0))
                from fit_and_freeze_policies import fit_l2_logistic
                wf, bf = fit_l2_logistic((Xs[tr] - mu_f) / sd_f, y[tr], reg)
                z_va = ((Xs[va] - mu_f) / sd_f) @ wf + bf
                fold_nlls.append(float(np.mean(np.logaddexp(0.0, z_va) - y[va] * z_va)))
            total_nll += float(np.mean(fold_nlls)) if fold_nlls else 0.0
        mean_nll = total_nll / max(1, n_dec)
        cv_summary[kind] = round(mean_nll, 5)
        fitted_models[kind] = {
            "id": f"jvp_1dir_{kind}",
            "kind": "internal_1dir_verifier",
            "mode": "per_step_logistic",
            "jvp_dirs": 1,
            "jvp_dir_kind": kind,
            "features": flist,
            "step_models": step_models,
            "train_cv_nll": round(mean_nll, 5),
        }
        if mean_nll < best_nll:
            best_nll = mean_nll
            best_kind = kind

    chosen = fitted_models[best_kind]
    chosen["all_1dir_train_cv_nll"] = cv_summary
    return chosen


def simulate_cascade_policy(
    p_cheap: np.ndarray,
    p_jvp: np.ndarray,
    disp_rel: np.ndarray,
    cal_disp_medians: list[float],
    policy_cfg: dict[str, Any],
    data: dict[str, Any],
    ladder: list[dict[str, Any]],
) -> dict[str, Any]:
    """Simulate an online-causal policy (full_44v, always_on, no_jvp, grayzone, or stationary_veto).

    Records exact per-play stopping step, exact per-play JVP call count `n_jvp_calls`, exact per-step
    JVP invocation mask `jvp_called[p, s]`, exact billed MAC overhead, and exact preservation/accuracy!
    """
    n_plays, n_dec = p_cheap.shape
    full_step = n_dec
    gross_saved_by_step = np.array([float(d["gross_saved"]) for d in ladder], dtype=np.float64)
    total_visits_by_step = np.array([float(d["total_visits"]) for d in ladder], dtype=np.float64)
    seq_len = data["seq_len"].astype(np.float64)

    ctype = policy_cfg["cascade_type"]
    jvp_dirs = int(policy_cfg.get("jvp_dirs", 0))
    jvp_visits_per_call = (8.0 * float(jvp_dirs)) / seq_len

    chosen_step = np.full(n_plays, full_step, dtype=np.int32)
    n_exits_eval = np.full(n_plays, n_dec, dtype=np.int32)
    n_jvp_calls = np.zeros(n_plays, dtype=np.int32)
    jvp_called = np.zeros((n_plays, n_dec), dtype=np.bool_)

    if ctype == "full_44v":
        pass
    elif ctype == "threshold_cheap":
        tau = float(policy_cfg["tau"])
        for p in range(n_plays):
            for s in range(n_dec):
                if p_cheap[p, s] >= tau:
                    chosen_step[p] = s
                    n_exits_eval[p] = s + 1
                    break
    elif ctype == "threshold_always_jvp":
        tau = float(policy_cfg["tau"])
        for p in range(n_plays):
            for s in range(n_dec):
                jvp_called[p, s] = True
                n_jvp_calls[p] += 1
                if p_jvp[p, s] >= tau:
                    chosen_step[p] = s
                    n_exits_eval[p] = s + 1
                    break
    elif ctype == "grayzone":
        tau_lo = float(policy_cfg["tau_lo"])
        tau_hi = float(policy_cfg["tau_hi"])
        tau_jvp = float(policy_cfg["tau_jvp"])
        for p in range(n_plays):
            for s in range(n_dec):
                pc = p_cheap[p, s]
                if pc >= tau_hi:
                    chosen_step[p] = s
                    n_exits_eval[p] = s + 1
                    break
                elif pc <= tau_lo:
                    continue
                else:
                    jvp_called[p, s] = True
                    n_jvp_calls[p] += 1
                    if p_jvp[p, s] >= tau_jvp:
                        chosen_step[p] = s
                        n_exits_eval[p] = s + 1
                        break
    elif ctype == "stationary_veto":
        tau_prop = float(policy_cfg["tau_propose"])
        tau_cert = float(policy_cfg["tau_certain"])
        tau_veto = float(policy_cfg["tau_veto"])
        disp_mult = float(policy_cfg["disp_gate_mult"])
        for p in range(n_plays):
            for s in range(n_dec):
                pc = p_cheap[p, s]
                if pc < tau_prop:
                    continue
                # Proposed early exit! Bypass JVP ONLY if ultra-certain AND not in stationary zone
                is_stationary_risk = (disp_rel[p, s] <= disp_mult * cal_disp_medians[s])
                if (pc >= tau_cert) and (not is_stationary_risk):
                    chosen_step[p] = s
                    n_exits_eval[p] = s + 1
                    break
                else:
                    jvp_called[p, s] = True
                    n_jvp_calls[p] += 1
                    if p_jvp[p, s] >= tau_veto:
                        chosen_step[p] = s
                        n_exits_eval[p] = s + 1
                        break
    else:
        raise ValueError(f"Unknown cascade_type={ctype}")

    pred_exit = data["pred_exit"]
    gt = data["gt_label"]
    pred_full = pred_exit[:, full_step]
    chosen_pred = pred_exit[np.arange(n_plays), chosen_step]

    gross_saved = gross_saved_by_step[chosen_step]
    overhead = n_jvp_calls.astype(np.float64) * jvp_visits_per_call
    net_saved = gross_saved - overhead

    preserve_full = (chosen_pred == pred_full).astype(np.float64)
    correct_gt = (chosen_pred == gt).astype(np.float64)
    early_mask = (chosen_step < full_step).astype(np.float64)

    n_roots = n_plays // 2
    root_disagree = np.array(
        [1.0 if (preserve_full[2 * r] < 0.5 or preserve_full[2 * r + 1] < 0.5) else 0.0 for r in range(n_roots)],
        dtype=np.float64,
    )

    return {
        "chosen_step": chosen_step,
        "chosen_pred": chosen_pred,
        "n_exits_eval": n_exits_eval,
        "n_jvp_calls": n_jvp_calls,
        "jvp_called": jvp_called,
        "gross_saved": gross_saved,
        "overhead": overhead,
        "net_saved": net_saved,
        "preserve_full": preserve_full,
        "correct_gt": correct_gt,
        "early_mask": early_mask,
        "root_disagree": root_disagree,
        "mean_net_saved": float(np.mean(net_saved)),
        "mean_gross_saved": float(np.mean(gross_saved)),
        "mean_overhead": float(np.mean(overhead)),
        "mean_jvp_calls_per_play": float(np.mean(n_jvp_calls)),
        "jvp_invocation_rate_per_eval": float(np.sum(n_jvp_calls) / max(1, int(np.sum(n_exits_eval)))),
        "pct_plays_with_any_jvp": float(np.mean(n_jvp_calls > 0)),
        "exit_visit_std": float(np.std(total_visits_by_step[chosen_step])),
        "early_exit_rate": float(np.mean(early_mask)),
        "exact_preservation": float(np.mean(preserve_full)),
        "gt_accuracy": float(np.mean(correct_gt)),
        "root_disagree_rate": float(np.mean(root_disagree)),
        "n_roots": n_roots,
        "n_root_disagree": int(np.sum(root_disagree)),
    }


def calibrate_grayzone_ucb05(
    p_cheap_cal: np.ndarray,
    p_jvp_cal: np.ndarray,
    disp_cal: np.ndarray,
    cal_disp_meds: list[float],
    cal_d: dict[str, Any],
    ladder: list[dict[str, Any]],
    jvp_dirs: int,
    jvp_scorer_id: str,
    max_jvp_calls_per_play: float = 0.65,
) -> dict[str, Any]:
    """Calibrate 3-zone grayzone cascade strictly on `cal` via Clopper-Pearson root UCB <= 0.05."""
    n_roots = cal_d["gt_label"].shape[0] // 2
    q_c = np.unique(np.quantile(p_cheap_cal.ravel(), np.linspace(0.15, 0.99, 24)))
    q_j = np.unique(np.quantile(p_jvp_cal.ravel(), np.linspace(0.20, 0.99, 20)))

    best_cfg: dict[str, Any] | None = None
    best_obj = (-1e9, -1e9, -1e9)

    for i_lo, t_lo in enumerate(q_c):
        for t_hi in q_c[i_lo + 1 :]:
            # Quick bound on JVP call rate before trying tau_jvp
            gz_frac = float(np.mean((p_cheap_cal > t_lo) & (p_cheap_cal < t_hi)))
            if gz_frac < 0.01 or gz_frac * p_cheap_cal.shape[1] > max_jvp_calls_per_play * 1.4:
                continue
            for t_j in q_j:
                cfg = {
                    "cascade_type": "grayzone",
                    "jvp_dirs": jvp_dirs,
                    "jvp_scorer": jvp_scorer_id,
                    "tau_lo": float(t_lo),
                    "tau_hi": float(t_hi),
                    "tau_jvp": float(t_j),
                }
                sim = simulate_cascade_policy(p_cheap_cal, p_jvp_cal, disp_cal, cal_disp_meds, cfg, cal_d, ladder)
                if sim["mean_jvp_calls_per_play"] > max_jvp_calls_per_play or sim["mean_jvp_calls_per_play"] < 0.02:
                    continue
                ucb = clopper_pearson_ucb(sim["n_root_disagree"], n_roots, delta=0.10)
                if ucb > 0.05:
                    continue
                # Penalize JVP calls lightly (0.5v latency-aware tie-break) while maximizing net savings + accuracy
                obj = (round(sim["mean_net_saved"] - 0.5 * sim["mean_jvp_calls_per_play"], 4), sim["gt_accuracy"], -sim["mean_jvp_calls_per_play"])
                if obj > best_obj:
                    best_obj = obj
                    best_cfg = {
                        **cfg,
                        "cal_metrics": {
                            "cal_net_saved": round(sim["mean_net_saved"], 4),
                            "cal_root_disagree": sim["n_root_disagree"],
                            "cal_ucb": round(ucb, 4),
                            "cal_jvp_calls_per_play": round(sim["mean_jvp_calls_per_play"], 4),
                            "cal_gt_acc": round(sim["gt_accuracy"], 4),
                        },
                    }
    assert best_cfg is not None, "No feasible grayzone UCB05 config found on cal"
    return best_cfg


def calibrate_stationary_veto_ucb05(
    p_cheap_cal: np.ndarray,
    p_jvp_cal: np.ndarray,
    disp_cal: np.ndarray,
    cal_disp_meds: list[float],
    cal_d: dict[str, Any],
    ladder: list[dict[str, Any]],
    jvp_dirs: int,
    jvp_scorer_id: str,
    max_jvp_calls_per_play: float = 0.70,
) -> dict[str, Any]:
    """Calibrate Astra stationary-trap surgical veto strictly on `cal` via root UCB <= 0.05."""
    n_roots = cal_d["gt_label"].shape[0] // 2
    q_c = np.unique(np.quantile(p_cheap_cal.ravel(), np.linspace(0.15, 0.99, 20)))
    q_j = np.unique(np.quantile(p_jvp_cal.ravel(), np.linspace(0.20, 0.99, 18)))

    best_cfg: dict[str, Any] | None = None
    best_obj = (-1e9, -1e9, -1e9)

    for disp_mult in (0.0, 0.85, 1.0):
        for i_p, t_prop in enumerate(q_c):
            for t_cert in np.concatenate([q_c[i_p:], [1.01]]):
                for t_veto in q_j:
                    cfg = {
                        "cascade_type": "stationary_veto",
                        "jvp_dirs": jvp_dirs,
                        "jvp_scorer": jvp_scorer_id,
                        "tau_propose": float(t_prop),
                        "tau_certain": float(t_cert),
                        "tau_veto": float(t_veto),
                        "disp_gate_mult": float(disp_mult),
                    }
                    sim = simulate_cascade_policy(p_cheap_cal, p_jvp_cal, disp_cal, cal_disp_meds, cfg, cal_d, ladder)
                    if sim["mean_jvp_calls_per_play"] > max_jvp_calls_per_play or sim["mean_jvp_calls_per_play"] < 0.02:
                        continue
                    ucb = clopper_pearson_ucb(sim["n_root_disagree"], n_roots, delta=0.10)
                    if ucb > 0.05:
                        continue
                    obj = (round(sim["mean_net_saved"] - 0.5 * sim["mean_jvp_calls_per_play"], 4), sim["gt_accuracy"], -sim["mean_jvp_calls_per_play"])
                    if obj > best_obj:
                        best_obj = obj
                        best_cfg = {
                            **cfg,
                            "cal_metrics": {
                                "cal_net_saved": round(sim["mean_net_saved"], 4),
                                "cal_root_disagree": sim["n_root_disagree"],
                                "cal_ucb": round(ucb, 4),
                                "cal_jvp_calls_per_play": round(sim["mean_jvp_calls_per_play"], 4),
                                "cal_gt_acc": round(sim["gt_accuracy"], 4),
                            },
                        }
    assert best_cfg is not None, "No feasible stationary_veto UCB05 config found on cal"
    return best_cfg


def calibrate_upside_targeted_save12(
    p_cheap_cal: np.ndarray,
    p_jvp_cal: np.ndarray,
    disp_cal: np.ndarray,
    cal_disp_meds: list[float],
    cal_d: dict[str, Any],
    ladder: list[dict[str, Any]],
    jvp_dirs: int,
    jvp_scorer_id: str,
    target_saved: float = 11.6,
    max_jvp_calls_per_play: float = 0.75,
) -> dict[str, Any]:
    """Calibrate higher-upside targeted JVP cascade at ~11.6v (~26%) savings with bounded JVP calls."""
    q_c = np.unique(np.quantile(p_cheap_cal.ravel(), np.linspace(0.05, 0.95, 20)))
    q_j = np.unique(np.quantile(p_jvp_cal.ravel(), np.linspace(0.10, 0.95, 18)))

    best_cfg: dict[str, Any] | None = None
    best_obj = (-1e9, -1e9, -1e9)

    for i_lo, t_lo in enumerate(q_c):
        for t_hi in q_c[i_lo + 1 :]:
            for t_j in q_j:
                cfg = {
                    "cascade_type": "grayzone",
                    "jvp_dirs": jvp_dirs,
                    "jvp_scorer": jvp_scorer_id,
                    "tau_lo": float(t_lo),
                    "tau_hi": float(t_hi),
                    "tau_jvp": float(t_j),
                }
                sim = simulate_cascade_policy(p_cheap_cal, p_jvp_cal, disp_cal, cal_disp_meds, cfg, cal_d, ladder)
                if sim["mean_jvp_calls_per_play"] > max_jvp_calls_per_play or sim["mean_jvp_calls_per_play"] < 0.05:
                    continue
                if abs(sim["mean_net_saved"] - target_saved) > 1.25:
                    continue
                if sim["early_exit_rate"] > 0.95:
                    continue
                obj = (sim["exact_preservation"], sim["gt_accuracy"], -sim["mean_jvp_calls_per_play"])
                if obj > best_obj:
                    best_obj = obj
                    best_cfg = {
                        **cfg,
                        "cal_metrics": {
                            "cal_net_saved": round(sim["mean_net_saved"], 4),
                            "cal_root_disagree": sim["n_root_disagree"],
                            "cal_preserve": round(sim["exact_preservation"], 4),
                            "cal_jvp_calls_per_play": round(sim["mean_jvp_calls_per_play"], 4),
                            "cal_gt_acc": round(sim["gt_accuracy"], 4),
                        },
                    }
    assert best_cfg is not None, "No feasible upside targeted config found on cal"
    return best_cfg


def build_for_arm(arm_name: str, cache_dir: Path) -> dict[str, Any]:
    pr487_frozen = json.loads((PR487_DIR / "receipts" / f"frozen_policies_{arm_name}.json").read_text(encoding="utf-8"))
    ladder = pr487_frozen["ladder"]
    n_dec = len(ladder) - 1
    cal_disp_meds = pr487_frozen["cal_disp_rel_medians"]
    probes = pr487_frozen["tuned_lens_probes"]

    tr_d = load_split_cache(cache_dir, arm_name, "train")
    ca_d = load_split_cache(cache_dir, arm_name, "cal")
    dv_d = load_split_cache(cache_dir, arm_name, "dev")

    X_tr = augment_with_tuned_lens_features(tr_d, probes)
    X_ca = augment_with_tuned_lens_features(ca_d, probes)
    X_dv = augment_with_tuned_lens_features(dv_d, probes)

    # Fit best 1-dir JVP verifier strictly on train
    jvp_1dir_model = fit_best_1dir_jvp_scorer_on_train(X_tr, tr_d, n_dec)
    print(f"[{arm_name}] Best 1-dir JVP probe (train 5-fold CV NLL): {jvp_1dir_model['jvp_dir_kind']} ({jvp_1dir_model['all_1dir_train_cv_nll']})", flush=True)

    # Precompute cal & dev score matrices for cheap, calibrated 3-dir JVP, jvp_flux_only, and 1-dir JVP
    m_no_jvp = pr487_frozen["policies"]["bd_exit_no_jvp"]
    m_cal_jvp = pr487_frozen["policies"]["bd_exit_calibrated"]
    m_jvp_only = pr487_frozen["policies"]["jvp_flux_only"]

    p_cheap_ca = score_policy_matrix(X_ca, m_no_jvp)
    p_cal_ca = score_policy_matrix(X_ca, m_cal_jvp)
    p_jonly_ca = score_policy_matrix(X_ca, m_jvp_only)
    p_1dir_ca = score_policy_matrix(X_ca, jvp_1dir_model)
    disp_ca = X_ca[:, :n_dec, FEAT_IDX["disp_rel"]]

    p_cheap_dv = score_policy_matrix(X_dv, m_no_jvp)
    p_cal_dv = score_policy_matrix(X_dv, m_cal_jvp)
    p_jonly_dv = score_policy_matrix(X_dv, m_jvp_only)
    p_1dir_dv = score_policy_matrix(X_dv, jvp_1dir_model)
    disp_dv = X_dv[:, :n_dec, FEAT_IDX["disp_rel"]]

    policies: dict[str, dict[str, Any]] = {
        "full_44v": {"cascade_type": "full_44v", "jvp_dirs": 0, "jvp_scorer": "none"},
        "ref_no_jvp_ucb05": {
            "cascade_type": "threshold_cheap",
            "jvp_dirs": 0,
            "jvp_scorer": "none",
            "tau": float(m_no_jvp["calibration"]["conformal_ucb"]["alpha_0.05"]["tau"]),
        },
        "pr487_cal_jvp_ucb05": {
            "cascade_type": "threshold_always_jvp",
            "jvp_dirs": 3,
            "jvp_scorer": "bd_exit_calibrated",
            "tau": float(m_cal_jvp["calibration"]["conformal_ucb"]["alpha_0.05"]["tau"]),
        },
        "pr487_jvp_only_save12": {
            "cascade_type": "threshold_always_jvp",
            "jvp_dirs": 3,
            "jvp_scorer": "jvp_flux_only",
            "tau": float(m_jvp_only["calibration"]["equal_compute"]["save_12v"]["tau"]),
        },
        "targeted_jvp_grayzone_ucb05": calibrate_grayzone_ucb05(
            p_cheap_ca, p_jonly_ca, disp_ca, cal_disp_meds, ca_d, ladder, jvp_dirs=3, jvp_scorer_id="jvp_flux_only"
        ),
        "targeted_jvp_veto_ucb05": calibrate_stationary_veto_ucb05(
            p_cheap_ca, p_jonly_ca, disp_ca, cal_disp_meds, ca_d, ladder, jvp_dirs=3, jvp_scorer_id="jvp_flux_only"
        ),
        "targeted_jvp_1dir_veto_ucb05": calibrate_stationary_veto_ucb05(
            p_cheap_ca, p_1dir_ca, disp_ca, cal_disp_meds, ca_d, ladder, jvp_dirs=1, jvp_scorer_id="jvp_1dir"
        ),
        "targeted_jvp_upside_save12": calibrate_upside_targeted_save12(
            p_cheap_ca, p_jonly_ca, disp_ca, cal_disp_meds, ca_d, ladder, jvp_dirs=3, jvp_scorer_id="jvp_flux_only",
            target_saved=11.6 if "q2" in arm_name else 10.5,
        ),
    }

    # Dev preview (ZERO confirm access!)
    score_map_dv = {
        "none": p_cheap_dv,
        "bd_exit_calibrated": p_cal_dv,
        "jvp_flux_only": p_jonly_dv,
        "jvp_1dir": p_1dir_dv,
    }
    dev_preview: dict[str, Any] = {}
    print(f"\n=== [{arm_name}] DEV PREVIEW (40 roots / 80 plays, ZERO confirm access) ===", flush=True)
    for pid, cfg in policies.items():
        sim = simulate_cascade_policy(p_cheap_dv, score_map_dv[cfg["jvp_scorer"]], disp_dv, cal_disp_meds, cfg, dv_d, ladder)
        dev_preview[pid] = {
            "net_saved": round(sim["mean_net_saved"], 3),
            "jvp_calls_per_play": round(sim["mean_jvp_calls_per_play"], 3),
            "root_disagree": round(sim["root_disagree_rate"], 4),
            "exact_pres": round(sim["exact_preservation"], 4),
            "gt_acc": round(sim["gt_accuracy"], 4),
        }
        print(
            f"  {pid:28s} | net={sim['mean_net_saved']:5.2f}v | jvp_calls={sim['mean_jvp_calls_per_play']:.2f}/play | "
            f"root_dis={sim['root_disagree_rate']*100:4.1f}% | pres={sim['exact_preservation']*100:5.1f}% | gt={sim['gt_accuracy']*100:5.1f}%",
            flush=True,
        )

    manifest = {
        "schema": "bd-exit-01-reconcile-frozen-policies-v1",
        "frozen_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "arm_name": arm_name,
        "confirm_split_touched": False,
        "pr487_frozen_policy_sha256": hashlib.sha256(
            (PR487_DIR / "receipts" / f"frozen_policies_{arm_name}.json").read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        "jvp_1dir_model": jvp_1dir_model,
        "policies": policies,
        "dev_preview": dev_preview,
    }
    rec_dir = HERE / "receipts"
    rec_dir.mkdir(parents=True, exist_ok=True)
    out_p = rec_dir / f"frozen_reconcile_policies_{arm_name}.json"
    blob = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    out_p.write_text(blob, encoding="utf-8", newline="\n")
    sha = hashlib.sha256(blob.encode("utf-8")).hexdigest()
    print(f"[{arm_name}] FROZEN reconciliation cascades -> {out_p.name} | sha256={sha}", flush=True)
    return {"path": str(out_p), "sha256": sha}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, default=Path(r"D:\bd_exit_01_cache"))
    ap.add_argument("--arms", type=str, default="30m_q2_ord,30m_q1_ord")
    args = ap.parse_args()
    for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
        build_for_arm(arm, args.cache_dir)


if __name__ == "__main__":
    main()
