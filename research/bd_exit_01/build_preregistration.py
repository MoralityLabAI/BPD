#!/usr/bin/env python3
"""Build and lock `PREREGISTRATION.json` for BD-EXIT-01 BEFORE any `confirm` extraction/evaluation."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from runner import EXPECTED_SHAS, Q1_ORDER, Q2_ORDER, TOTAL_VISITS  # noqa: E402
from tasks import FAMILIES, FALSE_CONVERGENCE_FAMILIES, generate_bd_exit_cohorts  # noqa: E402

# Online-causal LSA-typed loop-break ladders (preserving P4 -> A4 -> B4 -> M4 -> C8 type contract!)
Q1_DECISION_LADDER: list[dict[str, Any]] = [
    {"step": 0, "name": "D0_24v", "decision_visit": 7,  "stage": "A4_1", "tail_stages": ["B4", "M4", "C8"], "total_visits": 24, "gross_saved_visits": 20},
    {"step": 1, "name": "D1_28v", "decision_visit": 11, "stage": "A4_2", "tail_stages": ["B4", "M4", "C8"], "total_visits": 28, "gross_saved_visits": 16},
    {"step": 2, "name": "D2_32v", "decision_visit": 15, "stage": "A4_3", "tail_stages": ["B4", "M4", "C8"], "total_visits": 32, "gross_saved_visits": 12},
    {"step": 3, "name": "D3_36v", "decision_visit": 23, "stage": "B4_1", "tail_stages": ["M4", "C8"],       "total_visits": 36, "gross_saved_visits": 8},
    {"step": 4, "name": "D4_40v", "decision_visit": 31, "stage": "M4_1", "tail_stages": ["C8"],             "total_visits": 40, "gross_saved_visits": 4},
    {"step": 5, "name": "D5_44v", "decision_visit": 35, "stage": "M4_2", "tail_stages": ["C8"],             "total_visits": 44, "gross_saved_visits": 0},
]

Q2_DECISION_LADDER: list[dict[str, Any]] = [
    {"step": 0, "name": "D0_24v", "decision_visit": 7,  "stage": "A4_1_c1", "tail_stages": ["B4", "M4", "C8"], "total_visits": 24, "gross_saved_visits": 20},
    {"step": 1, "name": "D1_28v", "decision_visit": 19, "stage": "M4_1_c1", "tail_stages": ["C8"],             "total_visits": 28, "gross_saved_visits": 16},
    {"step": 2, "name": "D2_40v", "decision_visit": 23, "stage": "A4_1_c2", "tail_stages": ["B4", "M4", "C8"], "total_visits": 40, "gross_saved_visits": 4},
    {"step": 3, "name": "D3_44v", "decision_visit": 35, "stage": "M4_2_c2", "tail_stages": ["C8"],             "total_visits": 44, "gross_saved_visits": 0},
]


def build_preregistration() -> dict[str, Any]:
    cohorts = generate_bd_exit_cohorts()
    manifest = cohorts["manifest"]
    p0_p = HERE / "receipts" / "phase0_competence_probe.json"
    p0b_p = HERE / "receipts" / "phase0b_lsa_depth_probe.json"
    p0_sha = hashlib.sha256(p0_p.read_bytes()).hexdigest() if p0_p.is_file() else None
    p0b_sha = hashlib.sha256(p0b_p.read_bytes()).hexdigest() if p0b_p.is_file() else None

    prereg: dict[str, Any] = {
        "schema": "bd-exit-01-preregistration-v1",
        "experiment_id": "BD-EXIT-01",
        "title": "Calibrated Adaptive Loop Depth with Matched Local JVP Transport & False-Convergence Auditing",
        "locked_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "confirm_split_touched_before_lock": False,
        "pinned_references": {
            "astra_theory_repo": "https://github.com/MoralityLabAI/RSITopology/tree/b2bc6bfff489c2cb32d8029b6f3cef705a17e407/research/kdv-holonomy-01",
            "astra_commit": "b2bc6bfff489c2cb32d8029b6f3cef705a17e407",
            "astra_files": ["resolution/PROOF.md", "fixed/README.md", "fixed/GAP.md"],
            "astra_core_mandate": (
                "Long resolution trajectories can retain fixed flux (e.g., KDV-HOLONOMY-07 d=4 (4,1) "
                "flux-retaining fixed field), so stationary geometry (||Delta h_v|| ~ 0) MUST NEVER "
                "be equated with correctness."
            ),
            "deli_overlay_pr": "https://github.com/MoralityLabAI/BPD/pull/483",
            "deli_overlay_commit": "f3fb60c732d026f2c48dc4438ff23164279de7da",
            "checkpoint_mirror_url": "https://huggingface.co/AlephFunk/qwen-gimme-02-30m-checkpoints/tree/051b3bacec69efaff875b9889216bba679101d5b",
            "checkpoint_mirror_commit": "051b3bacec69efaff875b9889216bba679101d5b",
            "phase0_receipt_sha256": p0_sha,
            "phase0b_receipt_sha256": p0b_sha,
        },
        "models": {
            "30m_q1_ord": {
                "schedule_name": "P4 A4^4 B4^2 M4^2 C8",
                "total_visits": TOTAL_VISITS,
                "physical_order": list(Q1_ORDER),
                "weights_sha256": EXPECTED_SHAS["30m_q1_ord"],
                "base_weight_updates_allowed": 0,
                "lsa_typed_decision_ladder": Q1_DECISION_LADDER,
            },
            "30m_q2_ord": {
                "schedule_name": "P4 ((A4)^2 B4 M4)^2 C8",
                "total_visits": TOTAL_VISITS,
                "physical_order": list(Q2_ORDER),
                "weights_sha256": EXPECTED_SHAS["30m_q2_ord"],
                "base_weight_updates_allowed": 0,
                "lsa_typed_decision_ladder": Q2_DECISION_LADDER,
            },
        },
        "phase0_architectural_finding": {
            "naive_stage_skipping_collapse": (
                "Exiting directly from A4 or B4 into C8 skips the LSA-typed B4/M4 pipeline and "
                "collapses accuracy to 50.0% chance on both Q1 and Q2 (phase0_competence_probe.json). "
                "Preserving the P4 -> A4^r_A -> B4^r_B -> M4^r_M -> C8 type contract restores smooth, "
                "online-causal depth progression (Q1: 63.3% at 24v -> 93.3% at 44v; Q2: 68.3% at 24v -> 88.3% at 44v)."
            ),
            "incompetent_family_replaced_before_lock": (
                "Original F5_lineage_3hop_branch scored 50.0% (0% both-polarities) on Q1 in Phase 0 and "
                "was replaced BEFORE lock with competence-verified F5_kv_double_flip (75.0% full-depth on Q1 and Q2)."
            ),
        },
        "cohort_manifest": manifest,
        "compute_billing_protocol": {
            "unit": "sequence_equivalent_visits",
            "full_depth_visits": TOTAL_VISITS,
            "jvp_tangent_only_overhead_per_evaluated_exit": "8.0 / seq_len (2 centered FD single-token 4-layer stage evals)",
            "jvp_full_3dir_overhead_per_evaluated_exit": "24.0 / seq_len (6 centered FD single-token 4-layer stage evals: tangent + ortho + readout)",
            "tuned_lens_linear_probe_overhead_per_evaluated_exit": 0.0,
            "net_saved_visits_formula": "gross_saved_visits(exit_step) - sum_{evaluated_exits <= exit_step} overhead_visits(play_seq_len)",
            "note": "Every equal-compute comparison matches NET effective visits (including exact JVP probe overhead!).",
        },
        "strict_train_cal_confirm_separation": {
            "policy_parameter_fitting_split": "train ONLY (100 roots / 200 plays; including linear tuned-lens probe, logistic/ridge risk scorers, and normalization stats)",
            "threshold_and_conformal_calibration_split": "cal ONLY (60 roots / 120 plays; equal-compute thresholds and split-conformal risk bounds)",
            "hyperparameter_sanity_split": "dev ONLY (40 roots / 80 plays; zero confirm peeks)",
            "sealed_evaluation_split": "confirm ONLY (120 roots / 240 plays; disjoint entity vocabularies; evaluated ONCE after frozen policy SHA lock)",
        },
        "policies_and_baselines": [
            {"id": "fixed_depth_interp", "kind": "baseline", "jvp_dirs": 0, "description": "Compute-matched convex interpolation between adjacent fixed depths on the LSA ladder"},
            {"id": "random_exit", "kind": "baseline", "jvp_dirs": 0, "description": "Deterministic compute-matched random exit distribution (mean over 200 seeded draws)"},
            {"id": "ordinary_convergence", "kind": "baseline", "jvp_dirs": 0, "description": "Stationary state-displacement criterion ONLY (-disp_rel, i.e., exit when ||Delta h||/||h|| <= tau) — tests Astra 04-07 stationary-geometry fallacy!"},
            {"id": "margin_only_raw", "kind": "baseline", "jvp_dirs": 0, "description": "Raw zero-cost pre-Coda lm_head |margin_lens| threshold ONLY"},
            {"id": "margin_only_tuned", "kind": "baseline", "jvp_dirs": 0, "description": "Adversarial strong train-only linear tuned-lens |margin_probe| threshold ONLY (0 extra layer visits)"},
            {"id": "energy_only", "kind": "ablation", "jvp_dirs": 0, "description": "Trajectory energy features ONLY (train-only L2 logistic risk model)"},
            {"id": "jvp_flux_only", "kind": "ablation", "jvp_dirs": 3, "description": "Matched local JVP transport residual & transverse flux features ONLY (billed at 24/S per evaluated exit)"},
            {"id": "bd_exit_no_jvp", "kind": "ablation", "jvp_dirs": 0, "description": "Calibrated exit policy with tuned-lens margin + displacement + energy (NO JVP signals; 0 JVP overhead)"},
            {"id": "bd_exit_jvp_tangent", "kind": "candidate", "jvp_dirs": 1, "description": "Calibrated exit policy with tuned-lens margin + displacement + energy + matched local JVP tangent transport residual (billed at 8/S per evaluated exit)"},
            {"id": "bd_exit_calibrated", "kind": "primary", "jvp_dirs": 3, "description": "Full BD-EXIT-01 calibrated adaptive loop-depth policy (tuned-lens margin + displacement + trajectory energy + matched local JVP transport residual + Astra 04-07 transverse/readout flux; billed at 24/S per evaluated exit)"},
        ],
        "equal_compute_operating_grid": {
            "Q1_target_net_saved_visits": [4.0, 8.0, 12.0, 16.0],
            "Q2_target_net_saved_visits": [4.0, 8.0, 12.0, 16.0],
            "primary_equal_compute_budget_saved_visits": 8.0,
            "conformal_risk_alphas": [0.02, 0.05, 0.10],
        },
        "non_triviality_gates": {
            "prohibit_trivial_all_exit_or_all_continue": True,
            "min_mean_net_saved_visits": 2.0,
            "max_early_exit_rate": 0.95,
            "min_early_exit_rate": 0.05,
            "min_exit_visit_std": 1.0,
            "disqualification_rule": (
                "Any operating point failing ANY non-triviality gate (all-continue saving < 2.0 net visits, "
                "all-exit > 95% early exit, or zero variance std < 1.0 visits) is explicitly marked DISQUALIFIED "
                "and CANNOT claim a win."
            ),
        },
        "false_convergence_audit_definition": {
            "false_convergence_event": (
                "A play whose full-depth (44v) prediction matches ground truth (`pred_full == y_true`) "
                "while the policy's chosen early exit (`depth < 44v`) predicts the WRONG answer "
                "(`pred_exit != y_true`)."
            ),
            "stationary_false_convergence_trap_subset": (
                "Plays in false-convergence families (`F2_kv_late_overwrite`, `F4_lineage_revocation_override`, "
                "`F5_kv_double_flip`) where an early exit exhibits below-median state displacement `disp_rel` "
                "(appears geometrically stationary!) while still predicting the wrong answer relative to full depth."
            ),
        },
        "verdict_criteria": {
            "CONFIRMED": (
                "On disjoint `confirm` (120 roots / 240 plays), at the primary equal-compute budget "
                "(8.0 net saved visits) OR calibrated risk-controlled operating point (`alpha = 0.05`), "
                "at least one arm (`30m_q1_ord` or `30m_q2_ord`) passes ALL non-triviality gates AND "
                "`bd_exit_calibrated` (or `bd_exit_jvp_tangent`) achieves: "
                "(1) >= 95% exact task preservation vs full depth AND worst-family accuracy regression >= -5.0 pp, "
                "(2) strictly higher exact preservation (paired root bootstrap 95% CI > 0) than `fixed_depth_interp`, "
                "`random_exit`, AND `ordinary_convergence` at matched net compute, AND "
                "(3) strictly lower false-convergence error rate than `ordinary_convergence` AND `margin_only_raw` "
                "AND positive JVP value-add over `bd_exit_no_jvp` (or clearly superior worst-family/false-convergence control)."
            ),
            "CONDITIONAL": (
                "Passes non-triviality gates and beats `fixed_depth_interp`, `random_exit`, and `ordinary_convergence` "
                "with >= 95% task preservation on at least one arm, OR succeeds on one schedule architecture (e.g. Q1 vs Q2) "
                "but not both, OR JVP marginal lift over `bd_exit_no_jvp` / `margin_only_tuned` is modest / CI spans 0."
            ),
            "REFUTED": (
                "Fails to outperform equal-compute `fixed_depth_interp`, `ordinary_convergence`, or `margin_only_tuned` "
                "while passing non-triviality gates, OR suffers unacceptable worst-family regression (< -10 pp) or high "
                "false-convergence failure rates across both Q1 and Q2."
            ),
        },
    }

    out_p = HERE / "PREREGISTRATION.json"
    blob = json.dumps(prereg, indent=2, sort_keys=True) + "\n"
    out_p.write_text(blob, encoding="utf-8", newline="\n")
    sha = hashlib.sha256(blob.encode("utf-8")).hexdigest()
    print(f"[PREREG] Locked {out_p} | sha256={sha}")
    print(f"[PREREG] Cohort splits: { {k: v['n_roots'] for k, v in manifest['splits'].items()} } roots")
    return prereg


if __name__ == "__main__":
    build_preregistration()
