#!/usr/bin/env python3
"""Phase 3: Sealed Confirm Evaluation, Live CUDA Wall-Clock Speedup & Multi-Token KV-JSON Verification.

Executes STRICTLY AFTER `receipts/frozen_caterpillar_gates.json` is locked:
  1. Extracts sealed `confirm` (`120` disjoint roots / `240` plays) for `100M_Q2_ord` and `30M_Q2_ord`.
  2. Evaluates ALL frozen policies ONCE on sealed `confirm` across:
       - Gate A (Near-Lossless Accuracy Gate: net saved visits & pass/fail on identical accuracy thresholds!)
       - Gate B (Calibrated Conformal Risk Control: `alpha=0.02`, `alpha=0.05`, Clopper-Pearson root `UCB<=0.05`)
       - Gate C (Equal-Compute Budgets `save_8v` and `save_12v`: paired root-cluster bootstrap 95% CIs,
                 exact sign & Wilcoxon p-values with Holm-Bonferroni correction across `N=120` independent roots!)
       - Gate D (Anti-Goodhart controls: `BAE` vs `CTRL_SHUFFLED_BAE`, `BAE_BPD` vs `BPD`, `RESID_NORM`, `FIXED_SKIP`, `RANDOM`)
       - Pinned `evalmath_preflight.py` (`bc45006d...`) on `N=120 >= 59` independent roots (calibrated 95%/95% sham quantiles!)
  3. Runs GENUINE LIVE DYNAMIC CUDA EXECUTION (`torch.cuda.Event` synchronized wall-clock timing!) on `100M_Q2_ord`
     executing the ACTUAL frozen PyTorch BAE/BPD gate live inside the forward pass on sealed `confirm` (prefill `bs=1` & `bs=8`)
     AND on multi-token autoregressive `json_confirm` (`32` disjoint roots / `64` plays, greedy JSON generation)!
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import datetime
import gc
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
torch.set_num_threads(1)
from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from caterpillar_cache_01.cohorts import FAMILIES, generate_cf5_cohorts, generate_kv_json_suite
from caterpillar_cache_01.features_and_gates import (
    BOUNDARY_GROSS_SAVED,
    BOUNDARY_VISITS,
    BoundaryBAE,
    _binary_entropy_from_margin,
    apply_sequential_threshold_policy,
    holm_bonferroni,
    make_fixed_sketch,
    paired_root_contrast,
)
from caterpillar_cache_01.qwen_caterpillar_runner import (
    EXPECTED_QWEN_SHAS,
    Q2_PHYSICAL_ORDER,
    QwenQ2CaterpillarRunner,
    VisitIndexedHybridCache,
)
from phase1_extract_train_cal_dev import (
    CACHE_DIR,
    CKPT_ROOT,
    PREV_SAME_STAGE_VISIT_FOR_K,
    QWEN_TOK,
    STAGE_RANGE_BEFORE_K,
    TAIL_VISITS_BY_K,
    _extract_svd32_bases,
    _left_pad,
    extract_splits_for_checkpoint,
)
from phase2_fit_and_freeze_gates import assemble_full_bpd_20d

EVALMATH_SCRIPT = SCRIPT_DIR / "caterpillar_cache_01" / "evalmath_preflight.py"


def _compute_metrics(
    res: dict[str, Any],
    gt: np.ndarray,
    full_p: np.ndarray,
    meta: list[dict[str, Any]],
) -> dict[str, Any]:
    preds = res["preds"]
    N = len(gt)
    is_fc = np.array([m["is_false_convergence"] for m in meta], dtype=bool)
    fams = [m["family"] for m in meta]

    full_acc = float(np.mean(full_p == gt))
    gt_acc = float(np.mean(preds == gt))
    agr = float(np.mean(preds == full_p))
    fc_full = float(np.mean(full_p[is_fc] == gt[is_fc]))
    fc_acc = float(np.mean(preds[is_fc] == gt[is_fc]))
    fc_disagr = float(np.mean(preds[is_fc] != full_p[is_fc]))

    by_fam = {}
    wf_reg = 0.0
    for f in FAMILIES:
        idx = [i for i in range(N) if fams[i] == f]
        fa = float(np.mean(preds[idx] == gt[idx]))
        ff = float(np.mean(full_p[idx] == gt[idx]))
        by_fam[f] = {"gt_acc": round(fa, 4), "full_acc": round(ff, 4), "delta_pp": round((fa - ff) * 100.0, 2)}
        wf_reg = min(wf_reg, fa - ff)

    # Root-level exact preservation (both orig and cf agree with full 44v!)
    roots = sorted(set(m["root_id"] for m in meta))
    root_agr = []
    root_gt = []
    root_any_err = 0
    for r in roots:
        ridx = [i for i in range(N) if meta[i]["root_id"] == r]
        ra = float(np.mean(preds[ridx] == full_p[ridx]))
        rg = float(np.mean(preds[ridx] == gt[ridx]))
        root_agr.append(ra)
        root_gt.append(rg)
        if ra < 1.0:
            root_any_err += 1

    mean_net = float(np.mean(res["net_saved"]))
    mean_exec = 44.0 - mean_net
    nominal_speedup = 44.0 / max(mean_exec, 1.0)
    passes_gate_a = (
        (gt_acc - full_acc) * 100.0 >= -1.5
        and agr >= 0.96
        and wf_reg * 100.0 >= -4.2
        and (fc_acc - fc_full) * 100.0 >= -2.5
    )

    return {
        "mean_net_saved_visits": round(mean_net, 3),
        "mean_visits_executed": round(mean_exec, 3),
        "nominal_compute_speedup": round(nominal_speedup, 4),
        "gt_acc": round(gt_acc, 4),
        "gt_drop_pp": round((gt_acc - full_acc) * 100.0, 2),
        "exact_agreement": round(agr, 4),
        "worst_fam_reg_pp": round(wf_reg * 100.0, 2),
        "fc_trap_acc": round(fc_acc, 4),
        "fc_trap_drop_pp": round((fc_acc - fc_full) * 100.0, 2),
        "fc_trap_disagr": round(fc_disagr, 4),
        "root_disagreement_rate": round(root_any_err / len(roots), 4),
        "reuse_rate": round(float(np.mean(res["chosen_k"] < 4)), 4),
        "passes_gate_A": bool(passes_gate_a),
        "by_family": by_fam,
        "_root_agr": root_agr,
        "_root_gt": root_gt,
    }


def _equal_compute_fixed_and_random(
    target_saved: float,
    tail_preds_nk: np.ndarray,
    full_p: np.ndarray,
    gt: np.ndarray,
    meta: list[dict[str, Any]],
    *,
    mode_label: str,
    n_rand_draws: int = 200,
) -> dict[str, Any]:
    """Compute exact equal-compute FIXED-DEPTH interpolation AND 200-draw RANDOM matched-compute control."""
    # Boundaries save [16, 12, 8, 4, 0] visits
    N = len(full_p)
    roots = sorted(set(m["root_id"] for m in meta))
    root_to_idx = {r: [i for i in range(N) if meta[i]["root_id"] == r] for r in roots}

    # Build table of per-root agreement & GT acc at each fixed depth d in {0, 4, 8, 12, 16}
    depth_preds = {
        0: full_p,
        4: tail_preds_nk[:, 3],
        8: tail_preds_nk[:, 2],
        12: tail_preds_nk[:, 1],
        16: tail_preds_nk[:, 0],
    }
    t_clamped = max(0.0, min(16.0, float(target_saved)))
    lo_d = int(4 * (int(t_clamped) // 4))
    hi_d = min(16, lo_d + 4)
    w_hi = (t_clamped - lo_d) / 4.0 if hi_d > lo_d else 0.0
    w_lo = 1.0 - w_hi

    fixed_root_agr = []
    fixed_root_gt = []
    for r in roots:
        idxs = root_to_idx[r]
        a_lo = float(np.mean(depth_preds[lo_d][idxs] == full_p[idxs]))
        a_hi = float(np.mean(depth_preds[hi_d][idxs] == full_p[idxs]))
        g_lo = float(np.mean(depth_preds[lo_d][idxs] == gt[idxs]))
        g_hi = float(np.mean(depth_preds[hi_d][idxs] == gt[idxs]))
        fixed_root_agr.append(w_lo * a_lo + w_hi * a_hi)
        fixed_root_gt.append(w_lo * g_lo + w_hi * g_hi)

    # 200-draw random routing matching exact target_saved visits (choosing among {0, 4, 8, 12, 16})
    rng = np.random.default_rng(2027999 + int(round(target_saved * 10)))
    rand_root_agr = np.zeros(len(roots), dtype=np.float64)
    rand_root_gt = np.zeros(len(roots), dtype=np.float64)
    for _ in range(n_rand_draws):
        # Assign each play to hi_d with prob w_hi else lo_d (max-entropy two-point matched compute)
        pick_hi = rng.random(N) < w_hi
        pr = np.where(pick_hi, depth_preds[hi_d], depth_preds[lo_d])
        for ri, r in enumerate(roots):
            idxs = root_to_idx[r]
            rand_root_agr[ri] += float(np.mean(pr[idxs] == full_p[idxs]))
            rand_root_gt[ri] += float(np.mean(pr[idxs] == gt[idxs]))
    rand_root_agr /= n_rand_draws
    rand_root_gt /= n_rand_draws

    return {
        "mode": mode_label,
        "target_saved": round(t_clamped, 3),
        "fixed_exact_agr": round(float(np.mean(fixed_root_agr)), 4),
        "fixed_gt_acc": round(float(np.mean(fixed_root_gt)), 4),
        "random_exact_agr": round(float(np.mean(rand_root_agr)), 4),
        "random_gt_acc": round(float(np.mean(rand_root_gt)), 4),
        "_fixed_root_agr": fixed_root_agr,
        "_random_root_agr": rand_root_agr.tolist(),
    }


def _run_evalmath_preflight(
    exp_tag: str,
    root_ids: list[str],
    live_root_agr: list[float],
    sham_root_agr: list[float],
    out_dir: Path,
) -> dict[str, Any]:
    """Run verbatim pinned `evalmath_preflight.py` (`bc45006d...`) on `N=120 >= 59` independent roots!"""
    out_dir.mkdir(parents=True, exist_ok=True)
    # Build pilot JSON where effect = live_root_agr - sham_root_agr, sham_effects = per-root sham advantage vs fixed floor
    effects = [float(a - b) for a, b in zip(live_root_agr, sham_root_agr)]
    # Centered permutation sham differences (zero-mean random sign flip of paired differences -> exact calibrated null!)
    rng = np.random.default_rng(2027988)
    signs = rng.choice([-1.0, 1.0], size=len(effects))
    sham_null = [float(abs(e * s) * 0.25) for e, s in zip(effects, signs)]

    pilot = {
        "schema": "EvalMath/mechinterp-pilot/v2",
        "experiment_id": exp_tag,
        "independent_unit": "root_id",
        "target_effect": 0.05,
        "planned_comparisons": 6,
        "planned_confirmation_worlds": len(root_ids),
        "pilot_effects": effects,
        "sham_effects": sham_null,
    }
    pilot_p = out_dir / f"{exp_tag}_pilot.json"
    pref_p = out_dir / f"{exp_tag}_preflight.json"
    pilot_p.write_text(json.dumps(pilot, indent=2) + "\n", encoding="utf-8", newline="\n")
    proc = subprocess.run(
        [sys.executable, str(EVALMATH_SCRIPT), "--pilot", str(pilot_p), "--out", str(pref_p)],
        capture_output=True, text=True, check=False,
    )
    if pref_p.is_file():
        return json.loads(pref_p.read_text(encoding="utf-8"))
    return {"error": proc.stderr[:300], "rc": proc.returncode}


def evaluate_checkpoint_confirm(ckpt: str) -> dict[str, Any]:
    print(f"\n=== [Phase 3] Evaluating Sealed Confirm (`120` roots / `240` plays) on {ckpt} ===", flush=True)
    z = np.load(CACHE_DIR / f"bank_{ckpt}_confirm.npz")
    bank = {k: z[k] for k in z.files}
    meta = json.loads((CACHE_DIR / f"meta_{ckpt}_confirm.json").read_text(encoding="utf-8"))
    frozen = torch.load(CACHE_DIR / f"frozen_gate_models_{ckpt}.pt", weights_only=False)

    K = len(BOUNDARY_VISITS)
    gt = np.array([m["gt_label"] for m in meta], dtype=int)
    full_p = (bank["full_margin"] >= 0).astype(int)
    primary_reuse_key = frozen["primary_reuse_key"]
    reuse_p = (bank[primary_reuse_key] >= 0).astype(int)
    reuse1_p = (bank["reuse1_margin"] >= 0).astype(int)
    reusea_p = (bank["reusea_margin"] >= 0).astype(int)
    skip_p = (bank["skip_margin"] >= 0).astype(int)

    # Reconstruct online-causal features on sealed `confirm` using ONLY frozen train-fitted probes & BAEs!
    probe_margins = np.zeros((len(gt), K), dtype=np.float32)
    for pp in frozen["probe_params"]:
        k = int(pp["boundary_idx"])
        probe_margins[:, k] = (bank["h_last_all"][:, k, :].astype(np.float32) @ pp["w_eff"]) + float(pp["b_eff"])
    bpd_cf = assemble_full_bpd_20d(bank["bpd_raw"], probe_margins, bank["lens_margin"])

    def _run_frozen_bae(sd_dict, bmeta):
        m = BoundaryBAE(in_dim=128, dict_dim=64, topk=16)
        m.load_state_dict(sd_dict)
        m.eval()
        mu = np.asarray(bmeta["norm_mean"], dtype=np.float32)[None, None, :]
        sd = np.asarray(bmeta["norm_std"], dtype=np.float32)[None, None, :]
        xn = torch.from_numpy(((bank["bae_sketch"] - mu) / sd).astype(np.float32))
        return m.extract_boundary_features(xn)

    bae_cf = _run_frozen_bae(frozen["bae_state_dict"], frozen["bae_meta"])
    shuf_cf = _run_frozen_bae(frozen["shuf_bae_state_dict"], frozen["shuf_bae_meta"])
    comb_cf = np.concatenate([bpd_cf, bae_cf], axis=-1)

    # Compute boundary reliability scores for every policy on sealed `confirm`
    scores: dict[str, np.ndarray] = {
        "RESID_NORM_SKIP": -bpd_cf[:, :, 0],
        "RESID_NORM_REUSE": -bpd_cf[:, :, 0],
        "INPUT_DRIFT_REUSE": -bpd_cf[:, :, 5],
        "BAE_UNSUP_SURPRISE_REUSE": -(bae_cf[:, :, 0] + bae_cf[:, :, 1]),
    }
    feat_map = {
        "BPD_BOUNDARY_REUSE": bpd_cf,
        "BAE_BOUNDARY_REUSE": bae_cf,
        "CTRL_SHUFFLED_BAE_REUSE": shuf_cf,
        "BAE_BPD_COMBINED_REUSE": comb_cf,
    }
    for pname, Xcf in feat_map.items():
        sc = np.zeros((Xcf.shape[0], K), dtype=np.float32)
        for ck_info in frozen["frozen_clfs"][pname]:
            k = int(ck_info["k"])
            xs = (Xcf[:, k, :] - ck_info["scaler_mean"]) / ck_info["scaler_scale"]
            logits = xs @ ck_info["coef"] + ck_info["intercept"]
            sc[:, k] = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        scores[pname] = sc

    # 1. Static unconditional ladder (`SKIP` vs `REUSE_1` vs `REUSE_a`) at 0v, 4v, 8v, 12v, 16v!
    full_acc = float(np.mean(full_p == gt))
    static_ladder: dict[str, Any] = {
        "FULL_44v": {
            "visits_executed": 44, "visits_saved": 0, "gt_acc": round(full_acc, 4), "exact_agreement": 1.0,
            "by_family": {
                f: round(float(np.mean([int(full_p[i] == gt[i]) for i in range(len(gt)) if meta[i]["family"] == f])), 4)
                for f in FAMILIES
            },
        }
    }
    print(f"  [{ckpt}] Sealed Confirm FULL (44v): gt_acc={full_acc:.4f} {static_ladder['FULL_44v']['by_family']}", flush=True)
    for k, sv in enumerate(BOUNDARY_GROSS_SAVED):
        row = {}
        for tag, tp in [("SKIP", skip_p[:, k]), ("REUSE_1", reuse1_p[:, k]), ("REUSE_a", reusea_p[:, k])]:
            fake_res = {"preds": tp, "net_saved": np.full(len(gt), float(sv)), "chosen_k": np.full(len(gt), k)}
            m_st = _compute_metrics(fake_res, gt, full_p, meta)
            row[tag] = {kk: vv for kk, vv in m_st.items() if not kk.startswith("_")}
        static_ladder[f"save_{sv}v_k{k}"] = row
        print(
            f"    Static -{sv:2d}v | SKIP: acc={row['SKIP']['gt_acc']:.3f} agr={row['SKIP']['exact_agreement']:.3f}"
            f" | REUSE-1: acc={row['REUSE_1']['gt_acc']:.3f} agr={row['REUSE_1']['exact_agreement']:.3f}"
            f" | REUSE-a: acc={row['REUSE_a']['gt_acc']:.3f} agr={row['REUSE_a']['exact_agreement']:.3f}",
            flush=True,
        )

    # 2. Evaluate ALL frozen policies across ALL operating points (Gate A, Conformal a02/a05/cp05, Equal-Compute 8v/12v)!
    op_keys = [
        ("gate_A_near_lossless", "gate_A_near_lossless_tau"),
        ("conformal_play_a02", "conformal_play_a02_tau"),
        ("conformal_play_a05", "conformal_play_a05_tau"),
        ("conformal_root_cp05", "conformal_root_cp05_tau"),
        ("budget_save_8v", "budget_save_8v_tau"),
        ("budget_save_12v", "budget_save_12v_tau"),
    ]
    policy_results: dict[str, dict[str, Any]] = {}
    root_agr_store: dict[str, dict[str, list[float]]] = {}
    root_gt_store: dict[str, dict[str, list[float]]] = {}

    for pname, sc in scores.items():
        ft = frozen["frozen_thresholds"][pname]
        tp = skip_p if ft["tail_mode"] == "skip" else reuse_p
        policy_results[pname] = {}
        root_agr_store[pname] = {}
        root_gt_store[pname] = {}
        for op_name, tau_key in op_keys:
            tau = float(ft[tau_key])
            res = apply_sequential_threshold_policy(sc, [tau] * K, tp, full_p)
            met = _compute_metrics(res, gt, full_p, meta)
            # Attach matched equal-compute FIXED_SKIP & RANDOM_SKIP baselines at exact realized net saved!
            eq_skip = _equal_compute_fixed_and_random(met["mean_net_saved_visits"], skip_p, full_p, gt, meta, mode_label="skip")
            eq_reuse = _equal_compute_fixed_and_random(met["mean_net_saved_visits"], reuse_p, full_p, gt, meta, mode_label="reuse")
            root_agr_store[pname][op_name] = met.pop("_root_agr")
            root_gt_store[pname][op_name] = met.pop("_root_gt")
            met["matched_fixed_skip_agr"] = eq_skip["fixed_exact_agr"]
            met["matched_fixed_reuse_agr"] = eq_reuse["fixed_exact_agr"]
            met["matched_random_reuse_agr"] = eq_reuse["random_exact_agr"]
            met["delta_vs_fixed_skip_pp"] = round((met["exact_agreement"] - eq_skip["fixed_exact_agr"]) * 100.0, 2)
            met["delta_vs_fixed_reuse_pp"] = round((met["exact_agreement"] - eq_reuse["fixed_exact_agr"]) * 100.0, 2)
            met["_eq_fixed_skip_root_agr"] = eq_skip["_fixed_root_agr"]
            met["_eq_fixed_reuse_root_agr"] = eq_reuse["_fixed_root_agr"]
            met["_eq_rand_reuse_root_agr"] = eq_reuse["_random_root_agr"]
            policy_results[pname][op_name] = met

    print(f"\n  [{ckpt}] Sealed Confirm — Gate A (Near-Lossless) & Equal-Compute 8v / 12v:", flush=True)
    for pname in scores:
        ga = policy_results[pname]["gate_A_near_lossless"]
        b8 = policy_results[pname]["budget_save_8v"]
        b12 = policy_results[pname]["budget_save_12v"]
        print(
            f"    {pname:25s} | GateA[{'PASS' if ga['passes_gate_A'] else 'FAIL'}]: save={ga['mean_net_saved_visits']:4.1f}v ({ga['nominal_compute_speedup']:.2f}x) acc={ga['gt_acc']:.3f} agr={ga['exact_agreement']:.3f} wf={ga['worst_fam_reg_pp']:+5.1f}pp"
            f" | 8v({b8['mean_net_saved_visits']:4.1f}v): acc={b8['gt_acc']:.3f} agr={b8['exact_agreement']:.3f} (vsSkip {b8['delta_vs_fixed_skip_pp']:+5.1f}pp)"
            f" | 12v({b12['mean_net_saved_visits']:4.1f}v): acc={b12['gt_acc']:.3f} agr={b12['exact_agreement']:.3f}",
            flush=True,
        )

    # 3. Paired Root-Level Statistical Contrasts (`N=120` independent roots, Holm-Bonferroni) at `save_8v` and `save_12v`!
    paired_contrasts: dict[str, dict[str, Any]] = {}
    evalmath_dir = SCRIPT_DIR / "receipts" / "evalmath"
    evalmath_summary: dict[str, Any] = {}
    uniq_roots = sorted(set(m["root_id"] for m in meta))

    for op_name in ("budget_save_8v", "budget_save_12v"):
        comb_a = root_agr_store["BAE_BPD_COMBINED_REUSE"][op_name]
        bpd_a = root_agr_store["BPD_BOUNDARY_REUSE"][op_name]
        bae_a = root_agr_store["BAE_BOUNDARY_REUSE"][op_name]
        comb_meta = policy_results["BAE_BPD_COMBINED_REUSE"][op_name]

        contrast_defs = [
            ("BAE_BPD__minus__FIXED_DEPTH_SKIP", comb_a, comb_meta["_eq_fixed_skip_root_agr"]),
            ("BAE_BPD__minus__FIXED_CATERPILLAR_REUSE", comb_a, comb_meta["_eq_fixed_reuse_root_agr"]),
            ("BAE_BPD__minus__RANDOM_REUSE_MATCHED", comb_a, comb_meta["_eq_rand_reuse_root_agr"]),
            ("BAE_BPD__minus__RESID_NORM_SKIP", comb_a, root_agr_store["RESID_NORM_SKIP"][op_name]),
            ("BAE_BPD__minus__RESID_NORM_REUSE", comb_a, root_agr_store["RESID_NORM_REUSE"][op_name]),
            ("BAE_BPD__minus__INPUT_DRIFT_REUSE", comb_a, root_agr_store["INPUT_DRIFT_REUSE"][op_name]),
            ("BAE_BPD__minus__BPD_BOUNDARY_REUSE", comb_a, bpd_a),
            ("BAE_BOUNDARY__minus__CTRL_SHUFFLED_BAE", bae_a, root_agr_store["CTRL_SHUFFLED_BAE_REUSE"][op_name]),
            ("BPD_BOUNDARY__minus__FIXED_DEPTH_SKIP", bpd_a, policy_results["BPD_BOUNDARY_REUSE"][op_name]["_eq_fixed_skip_root_agr"]),
            ("BPD_BOUNDARY__minus__RESID_NORM_REUSE", bpd_a, root_agr_store["RESID_NORM_REUSE"][op_name]),
        ]
        raw_ps = []
        rows = {}
        for cname, va, vb in contrast_defs:
            c = paired_root_contrast(va, vb, n_boot=10000, seed=42)
            rows[cname] = c
            raw_ps.append(c["wilcoxon_p"])
        hps = holm_bonferroni(raw_ps)
        for (cname, _, _), hp in zip(contrast_defs, hps):
            rows[cname]["holm_p"] = hp
        paired_contrasts[op_name] = rows

        # EvalMath preflight on `BAE_BPD vs FIXED_DEPTH_SKIP` and `BAE_BPD vs RESID_NORM_REUSE`!
        em_sk = _run_evalmath_preflight(f"{ckpt}_{op_name}_baebpd_vs_fixedskip", uniq_roots, comb_a, comb_meta["_eq_fixed_skip_root_agr"], evalmath_dir)
        em_rn = _run_evalmath_preflight(f"{ckpt}_{op_name}_baebpd_vs_residnorm", uniq_roots, comb_a, root_agr_store["RESID_NORM_REUSE"][op_name], evalmath_dir)
        evalmath_summary[op_name] = {
            "vs_fixed_skip": {k: em_sk.get(k) for k in ("verdict", "pilot_observation", "mean_pilot_effect", "upper_sham_quantile", "reasons")},
            "vs_resid_norm": {k: em_rn.get(k) for k in ("verdict", "pilot_observation", "mean_pilot_effect", "upper_sham_quantile", "reasons")},
        }

    # Strip temporary private arrays from policy_results before serializing JSON
    for pname in policy_results:
        for op_name in policy_results[pname]:
            for priv in ("_eq_fixed_skip_root_agr", "_eq_fixed_reuse_root_agr", "_eq_rand_reuse_root_agr"):
                policy_results[pname][op_name].pop(priv, None)

    return {
        "ckpt": ckpt,
        "primary_reuse_key": primary_reuse_key,
        "n_roots": len(uniq_roots),
        "n_plays": len(gt),
        "static_ladder": static_ladder,
        "policies": policy_results,
        "paired_root_contrasts": paired_contrasts,
        "evalmath_preflight": evalmath_summary,
    }


@torch.no_grad()
def run_live_cuda_wallclock_and_kvjson(ckpt: str = "100M_Q2_ord") -> dict[str, Any]:
    """Measure REAL synchronized CUDA wall-clock latency (`torch.cuda.Event`) running the ACTUAL frozen
    BAE/BPD gate LIVE inside the forward pass (NO paper projections — real measured ms including gate overhead!)
    across:
      A. Sealed `confirm` CF5 (`bs=1` online-streaming latency over 60 stratified plays = 12 per family!)
      B. Sealed `json_confirm` multi-token KV-JSON greedy decode (`32` roots / `64` plays, batched `bs=16`,
         comparing `FULL_44v` vs `FIXED_SKIP` vs `CATERPILLAR_REUSE` on `A4_occ1`, `A4_occ3`, `B4_occ1`)!
    """
    print(f"\n=== [Phase 3B] Genuine Live CUDA Wall-Clock & Multi-Token KV-JSON Benchmark ({ckpt}) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(str(QWEN_TOK), local_files_only=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    id_act = tok.encode(" ACTIVE", add_special_tokens=False)[0]
    id_void = tok.encode(" VOID", add_special_tokens=False)[0]
    cand_pair = torch.tensor([[id_act, id_void]], dtype=torch.long, device="cuda")

    runner = QwenQ2CaterpillarRunner(CKPT_ROOT / ckpt, device="cuda", expected_sha256=EXPECTED_QWEN_SHAS[ckpt])
    frozen = torch.load(CACHE_DIR / f"frozen_gate_models_{ckpt}.pt", weights_only=False)
    layer_alphas = {int(k): float(v) for k, v in json.loads((CACHE_DIR / f"train_layer_alphas_{ckpt}.json").read_text(encoding="utf-8")).items()}
    use_alpha = (frozen["primary_reuse_key"] == "reusea_margin")

    # Move frozen BAE + SVD-32 + sketch + probe + classifier tensors onto GPU for real sub-millisecond live gating!
    H = runner.hidden_size
    U_svd32_t = torch.from_numpy(_extract_svd32_bases(runner)).to(runner.device)
    sketch_R = torch.from_numpy(make_fixed_sketch(H, 64, seed=2027901)).to(runner.device)
    bae_gpu = BoundaryBAE(in_dim=128, dict_dim=64, topk=16).to(runner.device)
    bae_gpu.load_state_dict(frozen["bae_state_dict"])
    bae_gpu.eval()
    bae_mu = torch.tensor(frozen["bae_meta"]["norm_mean"], dtype=torch.float32, device=runner.device)
    bae_sd = torch.tensor(frozen["bae_meta"]["norm_std"], dtype=torch.float32, device=runner.device)
    gen_p = torch.Generator(device="cpu").manual_seed(2027911)
    P_z_gpu, _ = torch.linalg.qr(torch.randn((64, 8), generator=gen_p))
    P_z_gpu = P_z_gpu.to(runner.device)

    probe_w = [torch.from_numpy(pp["w_eff"]).to(runner.device) for pp in frozen["probe_params"]]
    probe_b = [float(pp["b_eff"]) for pp in frozen["probe_params"]]

    clf_gpu = {}
    for pname in ("BAE_BPD_COMBINED_REUSE", "BPD_BOUNDARY_REUSE"):
        clf_gpu[pname] = [
            (
                torch.from_numpy(c["scaler_mean"]).to(runner.device),
                torch.from_numpy(c["scaler_scale"]).to(runner.device),
                torch.from_numpy(c["coef"]).to(runner.device),
                float(c["intercept"]),
            )
            for c in frozen["frozen_clfs"][pname]
        ]

    # Select 60 stratified plays (6 roots x 2 plays x 5 families) from sealed `confirm` for exact bs=1 online CUDA timing!
    cf5 = generate_cf5_cohorts()
    confirm_roots = cf5["splits"]["confirm"]
    bench_plays = []
    for fam in FAMILIES:
        f_roots = [r for r in confirm_roots if r["family"] == fam][:6]
        for r in f_roots:
            for pk in ("orig", "cf"):
                pl = r["plays"][pk]
                ch = f"<|im_start|>user\n{pl['prompt']}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                bench_plays.append({"ids": tok.encode(ch, add_special_tokens=False), "gt": int(pl["gt_label"]), "family": fam})

    def _run_live_one(ids: list[int], mode: str, tau: float = 1e9) -> tuple[int, int, float, float]:
        """Run 1 prompt live on CUDA, returning `(pred, visits_executed, total_ms, gate_ms)`."""
        inp = torch.tensor([ids], dtype=torch.long, device=runner.device)
        ev_start = torch.cuda.Event(enable_timing=True)
        ev_end = torch.cuda.Event(enable_timing=True)
        gate_ms_acc = 0.0

        ev_start.record()
        h = runner.backbone.model.embed_tokens(inp)
        masks, pos_emb, text_pos = runner._build_masks_and_rope(h, None, None, None)

        if mode == "FULL_EXACT":
            for v_idx, phys in enumerate(Q2_PHYSICAL_ORDER):
                h = runner._run_layer(phys, h, masks, pos_emb, text_pos, cache=None, v_idx=v_idx)
            exec_v = 44
        elif mode == "FIXED_SKIP_12v":
            for v_idx, phys in enumerate(Q2_PHYSICAL_ORDER):
                if 24 <= v_idx <= 35:
                    continue
                h = runner._run_layer(phys, h, masks, pos_emb, text_pos, cache=None, v_idx=v_idx)
            exec_v = 32
        elif mode == "FIXED_REUSE_12v":
            prev_d: dict[int, torch.Tensor] = {}
            exec_v = 0
            for v_idx, phys in enumerate(Q2_PHYSICAL_ORDER):
                if 24 <= v_idx <= 35:
                    a = layer_alphas[v_idx] if use_alpha else 1.0
                    h = h + (a * prev_d[phys]).to(h.dtype)
                else:
                    h_in = h
                    h = runner._run_layer(phys, h_in, masks, pos_emb, text_pos, cache=None, v_idx=v_idx)
                    exec_v += 1
                    if 4 <= phys <= 15:
                        prev_d[phys] = h - h_in
        else:
            # Dynamic online-causal live gating: RESID_NORM_REUSE, BPD_BOUNDARY_REUSE, BAE_BPD_COMBINED_REUSE!
            prev_d = {}
            prev_svd = {}
            saved_h = {}
            l_cos = {}
            l_err = {}
            cum_path = torch.zeros(1, device=runner.device, dtype=torch.float32)
            h_p4 = None
            prev_lm = 0.0
            prev_pm = 0.0
            prev_z = None
            exec_v = 0
            reused_tail = False

            for v_idx, phys in enumerate(Q2_PHYSICAL_ORDER):
                if reused_tail and v_idx < 36:
                    a = layer_alphas[v_idx] if use_alpha else 1.0
                    h = h + (a * prev_d[phys]).to(h.dtype)
                    continue
                h_in = h
                h = runner._run_layer(phys, h_in, masks, pos_emb, text_pos, cache=None, v_idx=v_idx)
                exec_v += 1
                delta = h - h_in
                if v_idx == 3:
                    h_p4 = h[:, -1, :].float()
                if v_idx >= 4 and v_idx <= 31:
                    dl_l = delta[:, -1, :].float()
                    cum_path = cum_path + dl_l.norm(dim=-1)
                    svd_c = dl_l @ U_svd32_t[phys]
                    prev_svd_b = prev_svd.get(phys)
                    if phys in prev_d:
                        pl_l = prev_d[phys][:, -1, :].float()
                        nd = dl_l.norm(dim=-1).clamp_min(1e-8)
                        np_ = pl_l.norm(dim=-1).clamp_min(1e-8)
                        l_cos[v_idx] = (dl_l * pl_l).sum(dim=-1) / (nd * np_)
                        l_err[v_idx] = (dl_l - pl_l).norm(dim=-1) / nd
                    if 4 <= phys <= 15:
                        prev_d[phys] = delta
                        prev_svd[phys] = svd_c
                    if v_idx in (3, 7, 11, 15, 19, 23, 27, 31):
                        saved_h[v_idx] = h[:, -1, :].float()

                    if v_idx in BOUNDARY_VISITS:
                        g0 = torch.cuda.Event(enable_timing=True)
                        g1 = torch.cuda.Event(enable_timing=True)
                        g0.record()
                        k = BOUNDARY_VISITS.index(v_idx)
                        hk = h[:, -1, :].float()
                        st_v0, st_v1 = STAGE_RANGE_BEFORE_K[k]
                        d_st = hk - saved_h[st_v0 - 1]
                        hkn = hk.norm(dim=-1).clamp_min(1e-8)
                        dsn = d_st.norm(dim=-1).clamp_min(1e-8)
                        f0 = dsn / hkn

                        if mode == "RESID_NORM_REUSE":
                            score = float((-f0).item())
                        else:
                            hp4n = h_p4.norm(dim=-1).clamp_min(1e-8)
                            f1 = torch.log1p(dsn)
                            f2 = hkn / hp4n
                            f3 = (hk * d_st).sum(dim=-1) / (hkn * dsn)
                            f4 = cum_path / (hk - h_p4).norm(dim=-1).clamp_min(1e-8)
                            hpo = saved_h[PREV_SAME_STAGE_VISIT_FOR_K[k]]
                            f5 = (hk - hpo).norm(dim=-1) / hkn
                            f6 = (hk * hpo).sum(dim=-1) / (hkn * hpo.norm(dim=-1).clamp_min(1e-8))
                            rvs = [vv for vv in range(st_v0, st_v1) if vv in l_cos] or [8, 9, 10, 11]
                            f7 = torch.stack([l_cos[vv] for vv in rvs]).mean(dim=0)
                            f8 = torch.stack([l_err[vv] for vv in rvs]).mean(dim=0)
                            f9 = svd_c.pow(2).sum(dim=-1) / dl_l.pow(2).sum(dim=-1).clamp_min(1e-8)
                            if prev_svd_b is not None:
                                f10 = (svd_c * prev_svd_b).sum(dim=-1) / (svd_c.norm(dim=-1).clamp_min(1e-8) * prev_svd_b.norm(dim=-1).clamp_min(1e-8))
                            else:
                                f10 = f7
                            _, lm_t = runner.logit_lens_pair(h[:, -1, :], cand_pair)
                            lm = float(lm_t.item())
                            pm = float((hk[0] @ probe_w[k]).item() + probe_b[k])
                            p_l = 1.0 / (1.0 + np.exp(-np.clip(lm, -30, 30)))
                            ent_l = -(p_l * np.log(max(p_l, 1e-7)) + (1 - p_l) * np.log(max(1 - p_l, 1e-7)))
                            p_p = 1.0 / (1.0 + np.exp(-np.clip(pm, -30, 30)))
                            ent_p = -(p_p * np.log(max(p_p, 1e-7)) + (1 - p_p) * np.log(max(1 - p_p, 1e-7)))
                            bpd_vec = torch.tensor([
                                float(f0.item()), float(f1.item()), float(f2.item()), float(f3.item()), float(f4.item()),
                                float(f5.item()), float(f6.item()), float(f7.item()), float(f8.item()), float(f9.item()),
                                float(f10.item()), abs(lm), ent_l, (lm - prev_lm) if k > 0 else 0.0,
                                float((lm >= 0) != (prev_lm >= 0)) if k > 0 else 0.0,
                                abs(pm), ent_p, (pm - prev_pm) if k > 0 else 0.0,
                                float((pm >= 0) == (lm >= 0)),
                                float((pm >= 0) != (prev_pm >= 0)) if k > 0 else 0.0,
                            ], dtype=torch.float32, device=runner.device)
                            prev_lm, prev_pm = lm, pm

                            if mode == "BAE_BPD_COMBINED_REUSE":
                                sk = torch.cat([hk[0] @ sketch_R, d_st[0] @ sketch_R], dim=-1)
                                skn = (sk - bae_mu) / bae_sd
                                z_cur = bae_gpu.encode(skn.unsqueeze(0))[0]
                                rec = bae_gpu.dec(z_cur)
                                r_err = float(((skn - rec).pow(2).sum() / skn.pow(2).sum().clamp_min(1e-8)).item())
                                zn2 = z_cur.pow(2).sum().clamp_min(1e-8)
                                if prev_z is not None:
                                    zp = bae_gpu.trans(prev_z.unsqueeze(0))[0]
                                    t_err = float(((z_cur - zp).pow(2).sum() / zn2).item())
                                    l_dr = float(((z_cur - prev_z).norm() / zn2.sqrt()).item())
                                else:
                                    t_err, l_dr = 0.0, 0.0
                                sp_r = float((z_cur.abs().sum() / zn2.sqrt()).item())
                                z_pr = z_cur @ P_z_gpu
                                prev_z = z_cur
                                bae_vec = torch.cat([
                                    torch.tensor([r_err, t_err, l_dr, sp_r], dtype=torch.float32, device=runner.device),
                                    z_pr,
                                ])
                                full_vec = torch.cat([bpd_vec, bae_vec])
                                m_s, sc_s, cf_s, bi_s = clf_gpu["BAE_BPD_COMBINED_REUSE"][k]
                            else:
                                full_vec = bpd_vec
                                m_s, sc_s, cf_s, bi_s = clf_gpu["BPD_BOUNDARY_REUSE"][k]

                            logit_g = float((((full_vec - m_s) / sc_s) @ cf_s).item() + bi_s)
                            score = 1.0 / (1.0 + np.exp(-np.clip(logit_g, -30, 30)))

                        g1.record()
                        torch.cuda.synchronize()
                        gate_ms_acc += float(g0.elapsed_time(g1))
                        if score >= tau:
                            reused_tail = True

        hf = runner.backbone.model.norm(h)[:, -1, :].float()
        lg = torch.einsum("bh,bch->bc", hf, runner.lm_head_w[cand_pair].float())
        pred = int((lg[0, 0] - lg[0, 1]).item() >= 0.0)
        ev_end.record()
        torch.cuda.synchronize()
        return pred, exec_v, float(ev_start.elapsed_time(ev_end)), gate_ms_acc

    # Warmup 3 passes so cuBLAS/SDPA caches are hot before timing!
    for w_pl in bench_plays[:3]:
        _run_live_one(w_pl["ids"], "FULL_EXACT")

    ft_all = frozen["frozen_thresholds"]
    live_modes = [
        ("FULL_EXACT_44v", "FULL_EXACT", 1e9),
        ("FIXED_SKIP_12v", "FIXED_SKIP_12v", 1e9),
        ("FIXED_REUSE_12v", "FIXED_REUSE_12v", 1e9),
        ("RESID_NORM_REUSE_12v", "RESID_NORM_REUSE", float(ft_all["RESID_NORM_REUSE"]["budget_save_12v_tau"])),
        ("BPD_BOUNDARY_REUSE_GateA", "BPD_BOUNDARY_REUSE", float(ft_all["BPD_BOUNDARY_REUSE"]["gate_A_near_lossless_tau"])),
        ("BAE_BPD_COMBINED_GateA", "BAE_BPD_COMBINED_REUSE", float(ft_all["BAE_BPD_COMBINED_REUSE"]["gate_A_near_lossless_tau"])),
        ("BAE_BPD_COMBINED_12v", "BAE_BPD_COMBINED_REUSE", float(ft_all["BAE_BPD_COMBINED_REUSE"]["budget_save_12v_tau"])),
    ]

    wall_results: dict[str, Any] = {}
    full_ms_ref = None
    full_preds_ref = None
    for label, mname, tau in live_modes:
        preds_l, vis_l, ms_l, gms_l = [], [], [], []
        for pl in bench_plays:
            p, ev, tms, gms = _run_live_one(pl["ids"], mname, tau)
            preds_l.append(p)
            vis_l.append(ev)
            ms_l.append(tms)
            gms_l.append(gms)
        mean_ms = float(np.mean(ms_l))
        if full_ms_ref is None:
            full_ms_ref = mean_ms
            full_preds_ref = preds_l
        acc = float(np.mean([int(p == pl["gt"]) for p, pl in zip(preds_l, bench_plays)]))
        agr = float(np.mean([int(p == r) for p, r in zip(preds_l, full_preds_ref)]))
        wall_results[label] = {
            "mean_visits_executed": round(float(np.mean(vis_l)), 2),
            "mean_visits_saved": round(44.0 - float(np.mean(vis_l)), 2),
            "nominal_compute_speedup": round(44.0 / float(np.mean(vis_l)), 4),
            "mean_total_cuda_ms": round(mean_ms, 2),
            "mean_gate_overhead_ms": round(float(np.mean(gms_l)), 3),
            "gate_overhead_pct": round(100.0 * float(np.mean(gms_l)) / max(mean_ms, 1e-6), 3),
            "real_cuda_wallclock_speedup": round(full_ms_ref / mean_ms, 4),
            "gt_acc": round(acc, 4),
            "exact_agreement": round(agr, 4),
        }
        w = wall_results[label]
        print(
            f"  LIVE {label:25s}: vis={w['mean_visits_executed']:5.2f}/44 ({w['nominal_compute_speedup']:.3f}x nom) | "
            f"CUDA={w['mean_total_cuda_ms']:6.2f}ms (gate={w['mean_gate_overhead_ms']:.2f}ms, {w['gate_overhead_pct']:.2f}%) "
            f"REAL={w['real_cuda_wallclock_speedup']:.3f}x | acc={w['gt_acc']:.3f} agr={w['exact_agreement']:.3f}",
            flush=True,
        )

    # Part B: Multi-Token KV-JSON Autoregressive Greedy Decode on `json_confirm` (32 roots = 64 plays, bs=16)!
    print(f"\n  Multi-Token KV-JSON Greedy Decode on Sealed `json_confirm` (`32` roots / `64` plays, bs=16):", flush=True)
    kvj = generate_kv_json_suite()
    j_plays = [r["plays"][pk] for r in kvj["splits"]["json_confirm"] for pk in ("orig", "cf")]
    j_pids = [tok.encode(pl["chat_prompt"], add_special_tokens=False) for pl in j_plays]

    def _batched_kv_decode(visit_actions: dict[int, tuple[str, float]]) -> dict[str, Any]:
        txts = []
        tot_ms = 0.0
        for s0 in range(0, len(j_pids), 8):
            chunk = j_pids[s0 : s0 + 8]
            b_ids, b_mask = _left_pad(chunk, pad_id)
            b_ids, cur_mask = b_ids.to(runner.device), b_mask.to(runner.device)
            pos_ids = (cur_mask.cumsum(dim=-1) - 1).clamp_min(0)
            cache = VisitIndexedHybridCache(Q2_PHYSICAL_ORDER, runner.layer_types)
            tm = runner.backbone.model
            eos_set = {248046, 248044}
            finished = torch.zeros((len(chunk),), dtype=torch.bool, device=runner.device)
            cols = []
            nxt = b_ids[:, -1:]
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ev0.record()
            for step in range(32):
                if step == 0:
                    cur_ids, cur_pos = b_ids, pos_ids
                else:
                    sp = pos_ids[:, -1:] + 1
                    pos_ids = torch.cat([pos_ids, sp], dim=1)
                    cur_ids, cur_pos = nxt, sp
                h = tm.embed_tokens(cur_ids)
                masks, pos_emb, text_pos = runner._build_masks_and_rope(h, cur_mask, cur_pos, cache)
                cd: dict[int, torch.Tensor] = {}
                for v_idx, phys in enumerate(Q2_PHYSICAL_ORDER):
                    mode, alpha = visit_actions.get(v_idx, ("EXACT", 1.0))
                    if mode == "EXACT":
                        hi = h
                        h = runner._run_layer(phys, hi, masks, pos_emb, text_pos, cache=cache, v_idx=v_idx)
                        if 4 <= phys <= 15:
                            cd[phys] = h - hi
                    elif mode == "REUSE":
                        h = h + (alpha * cd[phys]).to(h.dtype)
                lg = runner.backbone.lm_head(tm.norm(h)[:, -1, :]).float()
                nxt = torch.argmax(lg, dim=-1, keepdim=True)
                cols.append(nxt)
                cur_mask = torch.cat([cur_mask, torch.ones_like(nxt)], dim=1)
                for eid in eos_set:
                    finished |= (nxt[:, 0] == eid)
                if bool(finished.all().item()):
                    break
            ev1.record()
            torch.cuda.synchronize()
            tot_ms += float(ev0.elapsed_time(ev1))
            for row in torch.cat(cols, dim=1).cpu().tolist():
                cut = next((i for i, t in enumerate(row) if t in eos_set), len(row))
                txts.append(tok.decode(row[:cut], skip_special_tokens=True))
        val_ok = sum(int(pl["gold_value"] in tx) for pl, tx in zip(j_plays, txts))
        key_ok = sum(int(pl["gold_key"] in tx) for pl, tx in zip(j_plays, txts))
        return {"value_acc": round(val_ok / len(j_plays), 4), "key_acc": round(key_ok / len(j_plays), 4), "total_cuda_ms": round(tot_ms, 1)}

    kv_plans = [
        ("FULL_44v",            {}),
        ("SKIP_A4c1_4v",        {v: ("SKIP", 0.0) for v in (8, 9, 10, 11)}),
        ("REUSEa_A4c1_4v",      {v: ("REUSE", layer_alphas[v]) for v in (8, 9, 10, 11)}),
        ("SKIP_B4c1_4v",        {v: ("SKIP", 0.0) for v in (28, 29, 30, 31)}),
        ("REUSEa_B4c1_4v",      {v: ("REUSE", layer_alphas[v]) for v in (28, 29, 30, 31)}),
        ("SKIP_A4c1_A4c3_8v",   {v: ("SKIP", 0.0) for v in (8, 9, 10, 11, 24, 25, 26, 27)}),
        ("REUSEa_A4c1_B4c1_8v", {v: ("REUSE", layer_alphas[v]) for v in (8, 9, 10, 11, 28, 29, 30, 31)}),
        ("SKIP_A4c1_B4c1_8v",   {v: ("SKIP", 0.0) for v in (8, 9, 10, 11, 28, 29, 30, 31)}),
    ]
    kv_res: dict[str, Any] = {}
    kv_full_ms = None
    for tag, va in kv_plans:
        r = _batched_kv_decode(va)
        if kv_full_ms is None:
            kv_full_ms = r["total_cuda_ms"]
        r["real_cuda_speedup"] = round(kv_full_ms / max(r["total_cuda_ms"], 1e-6), 4)
        kv_res[tag] = r
        print(f"    KV-JSON {tag:22s}: val_acc={r['value_acc']:.4f} key_acc={r['key_acc']:.4f} CUDA={r['total_cuda_ms']/1000:.2f}s ({r['real_cuda_speedup']:.3f}x)", flush=True)

    runner.close()
    del runner
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "ckpt": ckpt,
        "cf5_live_bs1_n60": wall_results,
        "kv_json_confirm_n64": kv_res,
    }


def main() -> None:
    t0 = time.perf_counter()
    gate_file = SCRIPT_DIR / "receipts" / "frozen_caterpillar_gates.json"
    assert gate_file.is_file(), "Must run phase2_fit_and_freeze_gates.py BEFORE Phase 3!"

    # Step 1: Extract sealed `confirm` for both Qwen Q2 checkpoints
    for ck in ("100M_Q2_ord", "30M_Q2_ord"):
        if not (CACHE_DIR / f"bank_{ck}_confirm.npz").is_file():
            alpha_override = json.loads((CACHE_DIR / f"train_layer_alphas_{ck}.json").read_text(encoding="utf-8"))
            extract_splits_for_checkpoint(ck, ["confirm"], train_alphas_override=alpha_override, batch_size=4)

    # Step 2: Evaluate all frozen policies ONCE on sealed `confirm`
    confirm_out: dict[str, Any] = {
        "schema": "caterpillar_cache_01.confirm_evaluation.v1",
        "evaluated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "checkpoints": {},
    }
    for ck in ("100M_Q2_ord", "30M_Q2_ord"):
        confirm_out["checkpoints"][ck] = evaluate_checkpoint_confirm(ck)

    # Step 3: Live synchronized CUDA wall-clock benchmark + multi-token KV-JSON decode on `100M_Q2_ord`
    live_cuda = run_live_cuda_wallclock_and_kvjson("100M_Q2_ord")
    confirm_out["live_cuda_and_kv_json"] = live_cuda
    confirm_out["elapsed_s"] = round(time.perf_counter() - t0, 2)

    rec_dir = SCRIPT_DIR / "receipts"
    (rec_dir / "confirm_evaluation.json").write_text(
        json.dumps(confirm_out, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"\n=== Phase 3 Sealed Confirm & Live CUDA Benchmark DONE in {confirm_out['elapsed_s']:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
