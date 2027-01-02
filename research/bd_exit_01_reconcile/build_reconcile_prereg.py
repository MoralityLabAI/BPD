#!/usr/bin/env python3
"""Lock PREREGISTRATION.json for BD-EXIT-01 Reconciliation (#487 vs #488 + Targeted JVP + 3 Separate Gates)."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
PR487_DIR = HERE.parent / "bd_exit_01"


def _sha256_norm(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def build_reconcile_prereg() -> dict[str, Any]:
    prereg: dict[str, Any] = {
        "schema": "bd-exit-01-reconciliation-preregistration-v1",
        "experiment_id": "BD-EXIT-01-RECONCILE",
        "title": "BD-EXIT-01 Reconciliation (#487 vs #488): Non-JVP Reference-to-Beat, Targeted JVP Cascades & Separate Latency/Risk/Accuracy Gates",
        "locked_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "reconciled_prs": {
            "pr_487": {
                "branch": "research/bd-exit-01",
                "commit": "8641085c3c850d8402c44a5883b71abe843e14a7",
                "url": "https://github.com/MoralityLabAI/BPD/pull/487",
                "exit_topology": "LSA-typed loop-depth reduction (P4 -> A4^r_A -> B4^r_B -> M4^r_M -> C8)",
                "prereg_sha256": _sha256_norm(PR487_DIR / "PREREGISTRATION.json"),
                "confirm_eval_sha256": _sha256_norm(PR487_DIR / "receipts" / "confirm_evaluation.json"),
            },
            "pr_488": {
                "branch": "research/bd-exit-01-native-gimme",
                "commit": "185f80c2",
                "url": "https://github.com/MoralityLabAI/BPD/pull/488",
                "exit_topology": "Direct stage-skipping truncation into C8 (16v..44v)",
                "reported_verdicts": {"30m_q2_ord": "CONDITIONAL", "30m_q1_ord": "FAIL"},
                "key_wallclock_finding": "Eager Python forward_ad JVP took 103-197 ms/stage vs 87-143 ms/stage full-seq forward.",
            },
        },
        "preserved_two_tier_operating_points": {
            "tier_1_defensible_risk_controlled": {
                "arm": "30m_q2_ord",
                "policy": "bd_exit_calibrated @ Clopper-Pearson root UCB alpha=0.05 (delta=0.10)",
                "pr487_confirm_net_saved": "5.79v (13.2%)",
                "pr487_confirm_root_disagree": "0.8% (1/120 roots)",
                "pr487_confirm_stationary_trap_fail": "0.0%",
            },
            "tier_2_higher_upside_candidate": {
                "arm": "30m_q2_ord",
                "policy": "jvp_flux_only @ save_12v",
                "pr487_confirm_net_saved": "11.61v (26.4%)",
                "pr487_confirm_gt_accuracy": "89.6% (equal to full 44v observed point estimate)",
                "status_entering_reconciliation": "Higher-upside candidate; NOT yet validated for real wall-clock speedup or formal non-inferiority.",
            },
        },
        "reference_to_beat": {
            "policy_id": "ref_no_jvp_ucb05",
            "source_policy": "bd_exit_no_jvp @ Clopper-Pearson root UCB alpha=0.05 (delta=0.10)",
            "rationale": (
                "Strongest cheap practical baseline from #487: on 30m_q2_ord saves 7.30v (16.6%) with 0 JVP calls, "
                "1.7% root disagreement, 99.2% preservation, and 88.8% GT accuracy (only -0.4 pp vs conservative "
                "calibrated JVP while saving +1.51v more and paying zero JVP latency)."
            ),
            "jvp_calls_per_play": 0.0,
        },
        "candidate_policies": [
            {"id": "full_44v", "role": "ceiling", "jvp_mode": "none", "description": "Unmodified full-depth 44-visit execution"},
            {"id": "ref_no_jvp_ucb05", "role": "reference_to_beat", "jvp_mode": "none", "description": "Frozen #487 bd_exit_no_jvp @ Clopper-Pearson root UCB alpha=0.05 (16.6% Q2 / 11.0% Q1 visit savings, 0 JVP calls)"},
            {"id": "pr487_cal_jvp_ucb05", "role": "preserved_tier_1", "jvp_mode": "always_3dir", "description": "Preserved #487 defensible operating point: always-on 3-dir bd_exit_calibrated @ UCB alpha=0.05 (13.2% Q2 saved, 0.8% root risk)"},
            {"id": "pr487_jvp_only_save12", "role": "preserved_tier_2", "jvp_mode": "always_3dir", "description": "Preserved #487 higher-upside candidate: always-on 3-dir jvp_flux_only @ save_12v (26.4% Q2 saved, 89.6% GT acc)"},
            {"id": "targeted_jvp_grayzone_ucb05", "role": "candidate", "jvp_mode": "selective_3dir", "description": "3-zone cascade (train/cal-only): cheap exit if p_cheap >= tau_hi, cheap continue if p_cheap <= tau_lo, 3-dir JVP ONLY in gray zone (tau_lo, tau_hi), calibrated to root UCB <= 0.05"},
            {"id": "targeted_jvp_veto_ucb05", "role": "candidate", "jvp_mode": "selective_3dir", "description": "Astra stationary-trap surgical veto (train/cal-only): aggressive cheap proposer (p_cheap >= tau_prop) gated by 3-dir JVP ONLY on uncertain or low-disp_rel proposals, calibrated to root UCB <= 0.05"},
            {"id": "targeted_jvp_1dir_veto_ucb05", "role": "candidate", "jvp_mode": "selective_1dir", "description": "Fast 1-direction targeted JVP veto (train/cal-only, best single JVP probe selected via train 5-fold root CV; 2 single-token forward evals instead of 6), calibrated to root UCB <= 0.05"},
            {"id": "targeted_jvp_upside_save12", "role": "candidate_upside", "jvp_mode": "selective_1dir_or_3dir", "description": "Higher-upside targeted JVP cascade calibrated on cal to ~11.6v (~26%) savings with bounded JVP invocation rate (<= 35% of exits)"},
        ],
        "separate_gates": {
            "gate_L_latency": {
                "measurement": "Live end-to-end online causal execution on RTX 5080 via VRAMorama (paired interleaved per-play ordering across all policies; both wall-clock perf_counter ms/play AND CUDA event ms/play; zero unused tails or unused JVP calls!).",
                "pass_vs_full": "Paired root bootstrap 95% CI lower bound on (full_44v_ms - policy_ms) > 0 ms AND mean wall-clock speedup >= 5.0% vs full_44v.",
                "pass_vs_ref": "Mean wall-clock ms/play <= ref_no_jvp_ucb05 (strict speedup or <= +1.0% parity tolerance explicitly reported; exact paired delta ms & 95% CI always reported).",
                "also_report": ["mean_jvp_calls_per_play", "jvp_invocation_rate_pct", "measured_ms_per_4layer_stage", "measured_ms_per_1dir_jvp", "measured_ms_per_3dir_jvp", "breakeven_visits_per_jvp_call"],
            },
            "gate_R_risk": {
                "pass_ucb05": "Realized confirm root-level disagreement <= 0.05 (<= 6/120 roots) AND non-triviality gates pass (net_saved >= 2.0v, 0.05 <= early_rate <= 0.95, exit_visit_std >= 1.0v).",
                "pass_vs_ref": "Realized root-level disagreement <= ref_no_jvp_ucb05 AND stationary-trap failure rate <= ref_no_jvp_ucb05.",
            },
            "gate_A_accuracy_noninferiority": {
                "noninferiority_margin_pp": -2.5,
                "worst_family_margin_pp": -5.0,
                "pass_noninferior_full": "Paired root bootstrap one-sided 95% lower confidence bound (5th percentile) on (policy_gt_acc - full_44v_gt_acc) >= -2.5 pp AND worst-family regression >= -5.0 pp.",
                "pass_vs_ref": "Exact paired root bootstrap 95% CI and Wilcoxon p-value on (policy_gt_acc - ref_no_jvp_gt_acc); pass_vs_ref if point delta >= 0.0 pp AND lower 95% CI >= -1.5 pp.",
            },
        },
        "reconciliation_verdict_rules": {
            "TARGETED_JVP_SUPERIOR": "At least one targeted-JVP policy passes ALL THREE gates vs ref_no_jvp_ucb05 (GATE L wall-clock <= ref, GATE R risk <= ref & <= 0.05, GATE A non-inferior to full & >= ref) on 30m_q2_ord.",
            "FRONTIER_SPLIT": "No single policy dominates all three gates: ref_no_jvp_ucb05 wins GATE L (fastest measured wall-clock) while a JVP policy wins GATE R (strictly lower root risk / 0% stationary traps) or GATE A (higher accuracy passing formal non-inferiority).",
            "NO_JVP_BASELINE_WINS_PRACTICAL": "ref_no_jvp_ucb05 passes GATE L (vs full), GATE R (<= 0.05), and GATE A (non-inferior vs full), and no targeted or always-on JVP policy justifies its measured wall-clock latency over ref_no_jvp_ucb05.",
        },
    }

    out_p = HERE / "PREREGISTRATION.json"
    blob = json.dumps(prereg, indent=2, sort_keys=True) + "\n"
    out_p.write_text(blob, encoding="utf-8", newline="\n")
    sha = hashlib.sha256(blob.encode("utf-8")).hexdigest()
    print(f"[RECONCILE PREREG] Locked {out_p} | sha256={sha}")
    return prereg


if __name__ == "__main__":
    build_reconcile_prereg()
