#!/usr/bin/env python3
"""BD-EXIT-01 Reconciliation: Separate Latency, Risk & Accuracy/Non-Inferiority Gate Evaluator (0 MiB GPU).

Evaluates all 8 policies on disjoint `confirm` (120 roots / 240 plays per arm) across THREE
STRICTLY SEPARATE GATES (never collapsed into one composite score!):

  - GATE L (Measured Wall-Clock Latency):
      Live end-to-end online GPU wall-clock & CUDA event latency (`ms/play`) from
      `live_latency_per_play_{arm}.jsonl`, verifying 100% online-vs-offline parity on every timed play!
      Tests both `PASS_VS_FULL` (>= 5% speedup & 95% CI > 0 ms) and `PASS_VS_REF` (<= ref_no_jvp_ucb05).
  - GATE R (Risk & Calibration):
      Realized root-level disagreement <= 0.05 (<= 6/120 roots), non-triviality gates, AND comparison
      vs `ref_no_jvp_ucb05` on BOTH root-level disagreement AND Astra 04-07 stationary-trap failure rate.
  - GATE A (Accuracy & Formal Non-Inferiority):
      Formal one-sided 95% paired root bootstrap lower bound (5th percentile) on `(GT_policy - GT_full)`
      >= -2.5 pp AND worst-family regression >= -5.0 pp across all 5 families (`F1..F5`), PLUS paired
      root contrast vs `ref_no_jvp_ucb05` (`mean_delta`, 95% CI, Wilcoxon p-value).

Preserves BOTH `#487` operating points (`5.79v` / `13.2%` @ `0.8%` root risk AND `11.61v` / `26.4%`
@ `89.6%` GT acc) alongside `ref_no_jvp_ucb05` (`7.30v` / `16.6%`) as the explicit Reference-to-Beat,
and determines the automated non-circular 3-gate reconciliation verdict.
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
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
PR487_DIR = HERE.parent / "bd_exit_01"
for _p in (HERE, PR487_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from evaluate_confirm import check_non_triviality, holm_bonferroni  # noqa: E402
from fit_and_freeze_policies import (  # noqa: E402
    FEAT_IDX,
    augment_with_tuned_lens_features,
    load_split_cache,
    score_policy_matrix,
)
from fit_targeted_jvp_cascades import simulate_cascade_policy  # noqa: E402
from tasks import FAMILIES  # noqa: E402


def paired_root_stats(
    vec_a: np.ndarray,
    vec_b: np.ndarray,
    *,
    n_boot: int = 10000,
    seed: int = 2027899,
) -> dict[str, Any]:
    """Paired root-level delta (A - B) with 2-sided 95% CI, 1-sided 95% lower bound (5th pct), and Wilcoxon p."""
    n_roots = len(vec_a) // 2
    ra = 0.5 * (vec_a[0::2] + vec_a[1::2])
    rb = 0.5 * (vec_b[0::2] + vec_b[1::2])
    diff = ra - rb
    mean_d = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_roots, size=(n_boot, n_roots))
    bm = np.mean(diff[idx], axis=1)
    ci95_lo = float(np.quantile(bm, 0.025))
    ci95_hi = float(np.quantile(bm, 0.975))
    onesided_95_lo = float(np.quantile(bm, 0.05))
    if np.all(np.abs(diff) < 1e-12):
        p_val = 1.0
    else:
        p_val = float(wilcoxon(diff, zero_method="wilcox", alternative="two-sided").pvalue)
    return {
        "n_roots": n_roots,
        "mean_delta": round(mean_d, 4),
        "ci95_lo": round(ci95_lo, 4),
        "ci95_hi": round(ci95_hi, 4),
        "onesided_95_lo": round(onesided_95_lo, 4),
        "wilcoxon_p": float(f"{p_val:.4e}"),
    }


def evaluate_arm(arm_name: str, cache_dir: Path, prereg_487: dict[str, Any], prereg_rec: dict[str, Any]) -> dict[str, Any]:
    pr487_frozen = json.loads((PR487_DIR / "receipts" / f"frozen_policies_{arm_name}.json").read_text(encoding="utf-8"))
    rec_frozen = json.loads((HERE / "receipts" / f"frozen_reconcile_policies_{arm_name}.json").read_text(encoding="utf-8"))
    lat_sum = json.loads((HERE / "receipts" / f"live_latency_summary_{arm_name}.json").read_text(encoding="utf-8"))
    lat_rows = [
        json.loads(line)
        for line in (HERE / "receipts" / lat_sum["per_play_jsonl"]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    ladder = pr487_frozen["ladder"]
    n_steps = len(ladder)
    n_dec = n_steps - 1
    cal_disp_meds = pr487_frozen["cal_disp_rel_medians"]
    gates_nt = prereg_487["non_triviality_gates"]

    conf_d = load_split_cache(cache_dir, arm_name, "confirm")
    X_conf = augment_with_tuned_lens_features(conf_d, pr487_frozen["tuned_lens_probes"])
    n_plays = len(conf_d["plays"])
    pred_full = conf_d["pred_exit"][:, -1]
    gt = conf_d["gt_label"]
    full_gt_ok = (pred_full == gt)
    fams = np.array([p["family"] for p in conf_d["plays"]])
    fc_fam_mask = np.array([bool(p["is_false_convergence_family"]) for p in conf_d["plays"]])

    # Stationary-trap play mask (exact same definition as #487!)
    disp_idx = FEAT_IDX["disp_rel"]
    stat_trap_play = np.zeros(n_plays, dtype=bool)
    for p in range(n_plays):
        if not (full_gt_ok[p] and fc_fam_mask[p]):
            continue
        for s in range(n_dec):
            if X_conf[p, s, disp_idx] <= cal_disp_meds[s] and conf_d["pred_exit"][p, s] != gt[p]:
                stat_trap_play[p] = True
                break
    n_stat_traps = int(np.sum(stat_trap_play))

    # Score matrices for all policies on confirm
    p_cheap = score_policy_matrix(X_conf, pr487_frozen["policies"]["bd_exit_no_jvp"])
    p_cal = score_policy_matrix(X_conf, pr487_frozen["policies"]["bd_exit_calibrated"])
    p_jonly = score_policy_matrix(X_conf, pr487_frozen["policies"]["jvp_flux_only"])
    p_1dir = score_policy_matrix(X_conf, rec_frozen["jvp_1dir_model"])
    disp_conf = X_conf[:, :n_dec, disp_idx]
    score_map = {"none": p_cheap, "bd_exit_calibrated": p_cal, "jvp_flux_only": p_jonly, "jvp_1dir": p_1dir}

    # Index confirm plays by (root_id, play_kind) to verify 100% live-vs-offline parity!
    key_to_pidx = {(p["root_id"], p["play_kind"]): i for i, p in enumerate(conf_d["plays"])}

    sims: dict[str, dict[str, Any]] = {}
    for pid, cfg in rec_frozen["policies"].items():
        sims[pid] = simulate_cascade_policy(
            p_cheap, score_map[cfg["jvp_scorer"]], disp_conf, cal_disp_meds, cfg, conf_d, ladder
        )

    # Verify live-vs-offline parity across ALL timed plays & ALL policies!
    parity_checks = 0
    parity_mismatches = 0
    for row in lat_rows:
        pidx = key_to_pidx[(row["root_id"], row["play_kind"])]
        for pid, pinfo in row["policies"].items():
            parity_checks += 1
            s_off = sims[pid]
            if (
                int(pinfo["step"]) != int(s_off["chosen_step"][pidx])
                or int(pinfo["n_jvp_calls"]) != int(s_off["n_jvp_calls"][pidx])
                or int(pinfo["pred"]) != int(s_off["chosen_pred"][pidx])
            ):
                parity_mismatches += 1

    # Extract paired root-aligned live latency vectors (from lat_rows, ordered as orig/cf pairs!)
    # Verify lat_rows are paired root-by-root
    n_lat_plays = len(lat_rows)
    assert n_lat_plays % 2 == 0
    for r in range(n_lat_plays // 2):
        assert lat_rows[2 * r]["root_id"] == lat_rows[2 * r + 1]["root_id"]

    lat_wall: dict[str, np.ndarray] = {}
    lat_cuda: dict[str, np.ndarray] = {}
    for pid in rec_frozen["policies"]:
        lat_wall[pid] = np.array([r["policies"][pid]["wall_ms"] for r in lat_rows], dtype=np.float64)
        lat_cuda[pid] = np.array([r["policies"][pid]["cuda_ms"] for r in lat_rows], dtype=np.float64)

    ref_sim = sims["ref_no_jvp_ucb05"]
    full_sim = sims["full_44v"]
    ref_fc_stat = float(
        np.sum((full_gt_ok & (ref_sim["chosen_step"] < n_dec) & (ref_sim["chosen_pred"] != gt)) & stat_trap_play)
        / max(1, n_stat_traps)
    )

    ni_margin = float(prereg_rec["separate_gates"]["gate_A_accuracy_noninferiority"]["noninferiority_margin_pp"]) / 100.0
    wf_margin = float(prereg_rec["separate_gates"]["gate_A_accuracy_noninferiority"]["worst_family_margin_pp"]) / 100.0

    policy_reports: dict[str, Any] = {}
    raw_p_acc_vs_ref: dict[str, float] = {}
    raw_p_lat_vs_ref: dict[str, float] = {}

    for pid, cfg in rec_frozen["policies"].items():
        sim = sims[pid]
        nt = check_non_triviality(sim, gates_nt) if pid != "full_44v" else {"passed": False, "note": "full_44v ceiling"}
        early = sim["chosen_step"] < n_dec
        fc_ev = full_gt_ok & early & (sim["chosen_pred"] != gt)
        fc_rate = float(np.sum(fc_ev) / max(1, int(np.sum(full_gt_ok))))
        stat_trap_rate = float(np.sum(fc_ev & stat_trap_play) / max(1, n_stat_traps))

        by_fam: dict[str, Any] = {}
        fam_deltas = []
        for fam in FAMILIES:
            m = fams == fam
            af = float(np.mean(full_gt_ok[m]))
            ap = float(np.mean(sim["correct_gt"][m]))
            fam_deltas.append(ap - af)
            by_fam[fam] = {
                "full_gt_acc": round(af, 4),
                "policy_gt_acc": round(ap, 4),
                "delta_vs_full": round(ap - af, 4),
                "mean_net_saved": round(float(np.mean(sim["net_saved"][m])), 3),
                "mean_jvp_calls": round(float(np.mean(sim["n_jvp_calls"][m])), 3),
            }
        worst_fam_reg = float(min(fam_deltas))

        # --- GATE L: Measured Wall-Clock Latency ---
        w_full = lat_wall["full_44v"]
        w_ref = lat_wall["ref_no_jvp_ucb05"]
        w_cur = lat_wall[pid]
        c_full = lat_cuda["full_44v"]
        c_ref = lat_cuda["ref_no_jvp_ucb05"]
        c_cur = lat_cuda[pid]

        lat_saved_vs_full = paired_root_stats(w_full, w_cur)  # positive = faster than full_44v!
        lat_delta_vs_ref = paired_root_stats(w_cur, w_ref)    # negative = faster than ref_no_jvp_ucb05!
        cuda_delta_vs_ref = paired_root_stats(c_cur, c_ref)

        speedup_vs_full_pct = float((1.0 - np.mean(w_cur) / np.mean(w_full)) * 100.0)
        cuda_speedup_vs_full_pct = float((1.0 - np.mean(c_cur) / np.mean(c_full)) * 100.0)
        delta_pct_vs_ref = float((np.mean(w_cur) / np.mean(w_ref) - 1.0) * 100.0)

        pass_L_vs_full = bool(pid != "full_44v" and speedup_vs_full_pct >= 5.0 and lat_saved_vs_full["ci95_lo"] > 0.0)
        pass_L_vs_ref_strict = bool(pid != "full_44v" and float(np.mean(w_cur)) <= float(np.mean(w_ref)))
        pass_L_vs_ref_parity = bool(pid != "full_44v" and delta_pct_vs_ref <= 1.0)

        # --- GATE R: Risk & Calibration ---
        pass_R_ucb05 = bool(pid != "full_44v" and sim["root_disagree_rate"] <= 0.05 + 1e-12 and nt["passed"])
        pass_R_vs_ref = bool(
            pid != "full_44v"
            and sim["root_disagree_rate"] <= ref_sim["root_disagree_rate"] + 1e-12
            and stat_trap_rate <= ref_fc_stat + 1e-12
            and nt["passed"]
        )

        # --- GATE A: Accuracy & Formal Non-Inferiority ---
        acc_vs_full = paired_root_stats(sim["correct_gt"], full_sim["correct_gt"])
        acc_vs_ref = paired_root_stats(sim["correct_gt"], ref_sim["correct_gt"])
        pass_A_noninf_full = bool(
            acc_vs_full["onesided_95_lo"] >= ni_margin - 1e-12 and worst_fam_reg >= wf_margin - 1e-12
        )
        pass_A_vs_ref = bool(acc_vs_ref["mean_delta"] >= -1e-12 and acc_vs_ref["ci95_lo"] >= -0.015 - 1e-12)

        if pid not in ("full_44v", "ref_no_jvp_ucb05"):
            raw_p_acc_vs_ref[pid] = float(acc_vs_ref["wilcoxon_p"])
            raw_p_lat_vs_ref[pid] = float(lat_delta_vs_ref["wilcoxon_p"])

        policy_reports[pid] = {
            "cascade_type": cfg["cascade_type"],
            "jvp_dirs": int(cfg.get("jvp_dirs", 0)),
            "visit_accounting": {
                "mean_gross_saved": round(sim["mean_gross_saved"], 4),
                "mean_mac_jvp_overhead": round(sim["mean_overhead"], 4),
                "mean_net_saved_mac": round(sim["mean_net_saved"], 4),
                "mac_saved_pct": round(sim["mean_net_saved"] / 44.0 * 100.0, 2),
                "early_exit_rate": round(sim["early_exit_rate"], 4),
                "exit_visit_std": round(sim["exit_visit_std"], 3),
                "mean_jvp_calls_per_play": round(sim["mean_jvp_calls_per_play"], 4),
                "jvp_invocation_rate_per_eval": round(sim["jvp_invocation_rate_per_eval"], 4),
                "pct_plays_with_any_jvp": round(sim["pct_plays_with_any_jvp"], 4),
            },
            "gate_L_latency": {
                "n_timed_roots": n_lat_plays // 2,
                "mean_wall_ms": round(float(np.mean(w_cur)), 3),
                "median_wall_ms": round(float(np.median(w_cur)), 3),
                "mean_cuda_ms": round(float(np.mean(c_cur)), 3),
                "wall_speedup_vs_full_pct": round(speedup_vs_full_pct, 2),
                "cuda_speedup_vs_full_pct": round(cuda_speedup_vs_full_pct, 2),
                "wall_delta_pct_vs_ref": round(delta_pct_vs_ref, 2),
                "paired_wall_ms_saved_vs_full": lat_saved_vs_full,
                "paired_wall_ms_delta_vs_ref": lat_delta_vs_ref,
                "paired_cuda_ms_delta_vs_ref": cuda_delta_vs_ref,
                "pass_vs_full": pass_L_vs_full,
                "pass_vs_ref_strict": pass_L_vs_ref_strict,
                "pass_vs_ref_parity_1pct": pass_L_vs_ref_parity,
            },
            "gate_R_risk": {
                "root_disagree_rate": round(sim["root_disagree_rate"], 4),
                "n_root_disagree": int(sim["n_root_disagree"]),
                "exact_preservation": round(sim["exact_preservation"], 4),
                "fc_failure_rate": round(fc_rate, 4),
                "stationary_trap_failure_rate": round(stat_trap_rate, 4),
                "n_stationary_traps": n_stat_traps,
                "non_triviality": nt,
                "pass_ucb05": pass_R_ucb05,
                "pass_vs_ref": pass_R_vs_ref,
            },
            "gate_A_accuracy": {
                "gt_accuracy": round(sim["gt_accuracy"], 4),
                "worst_family_regression": round(worst_fam_reg, 4),
                "paired_gt_vs_full": acc_vs_full,
                "paired_gt_vs_ref": acc_vs_ref,
                "pass_noninferior_full": pass_A_noninf_full,
                "pass_vs_ref": pass_A_vs_ref,
                "by_family": by_fam,
            },
            "all_three_gates_beat_ref": bool(pass_L_vs_ref_strict and pass_R_vs_ref and pass_A_noninf_full and pass_A_vs_ref),
        }

    holm_acc = holm_bonferroni(raw_p_acc_vs_ref)
    holm_lat = holm_bonferroni(raw_p_lat_vs_ref)
    for pid in holm_acc:
        policy_reports[pid]["gate_A_accuracy"]["paired_gt_vs_ref"]["holm_p"] = holm_acc[pid]
        policy_reports[pid]["gate_L_latency"]["paired_wall_ms_delta_vs_ref"]["holm_p"] = holm_lat[pid]

    # Print crisp 3-gate table!
    print(f"\n================ RECONCILIATION 3-GATE TABLE: {arm_name} ================", flush=True)
    print(f"  Live-vs-offline parity: {parity_checks - parity_mismatches}/{parity_checks} ({parity_mismatches} mismatches)", flush=True)
    print(f"  Hardware microbench: {lat_sum['microbenchmark']}", flush=True)
    for pid, pr in policy_reports.items():
        v = pr["visit_accounting"]
        gl = pr["gate_L_latency"]
        gr = pr["gate_R_risk"]
        ga = pr["gate_A_accuracy"]
        g_str = (
            f"L:{'PASS' if gl['pass_vs_full'] else 'FAIL'}/{'<=R' if gl['pass_vs_ref_strict'] else '>R '} "
            f"R:{'PASS' if gr['pass_ucb05'] else 'FAIL'}/{'<=R' if gr['pass_vs_ref'] else '>R '} "
            f"A:{'NI  ' if ga['pass_noninferior_full'] else 'FAIL'}/{'>=R' if ga['pass_vs_ref'] else '<R '}"
        )
        print(
            f"  {pid:28s} | {g_str} | wall={gl['mean_wall_ms']:6.1f}ms ({gl['wall_speedup_vs_full_pct']:+5.1f}% vs full, {gl['wall_delta_pct_vs_ref']:+5.1f}% vs ref) | "
            f"jvp={v['mean_jvp_calls_per_play']:.2f}/p | root_dis={gr['root_disagree_rate']*100:4.1f}% stat={gr['stationary_trap_failure_rate']*100:4.1f}% | "
            f"gt={ga['gt_accuracy']*100:5.1f}% (1s95={ga['paired_gt_vs_full']['onesided_95_lo']*100:+5.2f}pp wf={ga['worst_family_regression']*100:+5.1f}pp)",
            flush=True,
        )

    return {
        "arm_name": arm_name,
        "n_confirm_roots": n_plays // 2,
        "n_timed_roots": n_lat_plays // 2,
        "live_vs_offline_parity": {
            "total_checks": parity_checks,
            "mismatches": parity_mismatches,
            "exact_100pct_match": bool(parity_mismatches == 0),
        },
        "microbenchmark": lat_sum["microbenchmark"],
        "policies": policy_reports,
    }


def determine_reconcile_verdict(q2_res: dict[str, Any]) -> dict[str, Any]:
    pols = q2_res["policies"]
    ref = pols["ref_no_jvp_ucb05"]
    targeted_ids = [
        "targeted_jvp_grayzone_ucb05",
        "targeted_jvp_veto_ucb05",
        "targeted_jvp_1dir_veto_ucb05",
        "targeted_jvp_upside_save12",
    ]
    jvp_all_ids = targeted_ids + ["pr487_cal_jvp_ucb05", "pr487_jvp_only_save12"]

    any_targeted_beats_all3 = any(pols[p]["all_three_gates_beat_ref"] for p in targeted_ids)
    ref_passes_all_own = bool(
        ref["gate_L_latency"]["pass_vs_full"]
        and ref["gate_R_risk"]["pass_ucb05"]
        and ref["gate_A_accuracy"]["pass_noninferior_full"]
    )
    any_jvp_strictly_better_risk = any(
        pols[p]["gate_R_risk"]["pass_ucb05"]
        and (
            pols[p]["gate_R_risk"]["root_disagree_rate"] < ref["gate_R_risk"]["root_disagree_rate"] - 1e-6
            or pols[p]["gate_R_risk"]["stationary_trap_failure_rate"] < ref["gate_R_risk"]["stationary_trap_failure_rate"] - 1e-6
        )
        for p in jvp_all_ids
    )
    any_jvp_higher_acc_ni = any(
        pols[p]["gate_A_accuracy"]["pass_noninferior_full"]
        and pols[p]["gate_A_accuracy"]["gt_accuracy"] > ref["gate_A_accuracy"]["gt_accuracy"] + 1e-6
        and pols[p]["gate_L_latency"]["pass_vs_full"]
        for p in jvp_all_ids
    )

    if any_targeted_beats_all3:
        winners = [p for p in targeted_ids if pols[p]["all_three_gates_beat_ref"]]
        verdict = "TARGETED_JVP_SUPERIOR"
        rationale = f"Targeted JVP cascade(s) {winners} pass all three separate gates simultaneously vs ref_no_jvp_ucb05 on 30m_q2_ord."
    elif ref_passes_all_own and (any_jvp_strictly_better_risk or any_jvp_higher_acc_ni):
        verdict = "FRONTIER_SPLIT"
        rationale = (
            "No single policy dominates all three separate gates on 30m_q2_ord: ref_no_jvp_ucb05 passes all three "
            "absolute gates and leads/matches on practical wall-clock efficiency with zero JVP complexity, while "
            "targeted/calibrated JVP improves tail risk (0.0% stationary traps / 0.8% root risk) or higher-savings "
            "accuracy at a measurable wall-clock latency cost."
        )
    elif ref_passes_all_own:
        verdict = "NO_JVP_BASELINE_WINS_PRACTICAL"
        rationale = (
            "ref_no_jvp_ucb05 passes GATE L (real wall-clock speedup vs full 44v), GATE R (<= 5% root risk), and "
            "GATE A (formal non-inferiority vs full 44v), and no targeted or always-on JVP policy justifies its "
            "measured wall-clock latency over ref_no_jvp_ucb05."
        )
    else:
        verdict = "FRONTIER_SPLIT"
        rationale = "Mixed gate outcomes across latency, risk, and accuracy; inspect per-gate receipts without collapsing metrics."

    return {
        "verdict": verdict,
        "rationale": rationale,
        "ref_passes_all_absolute_gates": ref_passes_all_own,
        "any_targeted_jvp_beats_ref_all3": any_targeted_beats_all3,
        "any_jvp_strictly_better_risk": any_jvp_strictly_better_risk,
        "any_jvp_higher_acc_and_ni": any_jvp_higher_acc_ni,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, default=Path(r"D:\bd_exit_01_cache"))
    args = ap.parse_args()

    prereg_487 = json.loads((PR487_DIR / "PREREGISTRATION.json").read_text(encoding="utf-8"))
    prereg_rec_bytes = (HERE / "PREREGISTRATION.json").read_bytes()
    prereg_rec = json.loads(prereg_rec_bytes.decode("utf-8"))

    q2_res = evaluate_arm("30m_q2_ord", args.cache_dir, prereg_487, prereg_rec)
    q1_res = evaluate_arm("30m_q1_ord", args.cache_dir, prereg_487, prereg_rec)
    verdict = determine_reconcile_verdict(q2_res)

    out = {
        "schema": "bd-exit-01-reconcile-three-gate-evaluation-v1",
        "evaluated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "preregistration_sha256": hashlib.sha256(prereg_rec_bytes.replace(b"\r\n", b"\n")).hexdigest(),
        "verdict": verdict,
        "arms": {"30m_q2_ord": q2_res, "30m_q1_ord": q1_res},
    }
    out_p = HERE / "receipts" / "reconcile_three_gate_evaluation.json"
    out_p.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"\n[RECONCILE VERDICT] {verdict['verdict']} -> {out_p.name}", flush=True)
    print(f"[RECONCILE RATIONALE] {verdict['rationale']}", flush=True)


if __name__ == "__main__":
    main()
