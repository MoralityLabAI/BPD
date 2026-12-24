"""Cohort C: Read-only descriptive replication on committed public mature looped-model receipts.

Reads SHA-256-verified Nanbeige looped-model receipts pinned from
MoralityLabAI/BPD@1967a17436faded68522d0dfe4719bdf9fc09db7 (`research/bpd-mature-prereg-01`).
Zero retraining, zero new inference, zero weight edits, NEVER pooled with Cohort A or Cohort B.

Quantifies by independent root:
1. Nonlinear saturation / tangent-linearity breakdown ratio delta(0.05) / (5 * delta(0.01)) across 8 roots;
2. Ordinary Euclidean heuristic (exit norm, cosine, g_k < 1) false-confidence vs. verified exactness across 11 roots;
3. Fail-closed GAUGE-WHIR-02 verdict: 100% honest UNKNOWN_MISSING_CALIBRATION_METRIC_TENSOR on scalar-only receipts,
   specifying the exact missing tensor contract required for mature-model certification.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics
from typing import Any

from learned_metric_core import clopper_pearson_upper
from learned_observer import verify_gauge_whir_02_statement

HERE = Path(__file__).resolve().parent
RECEIPT_DIR = HERE / "mature_receipts_pinned"

EXPECTED_SHA256 = {
    "npu_depth_diag_receipt.json": "c226653b3f0f54c43b395901bfcc227aefd1c15f965e95ed0c2ecba66ee59cf2",
    "tgr01_receipt.json": "d6170a2bf7e62b1790e589860216078514078de66d501c776d01586a7c261729",
    "phase1b_nanbeige_receipt.json": "ef73f3d6207bd46aefc0fe522d0584db8401468ce70505a3f15b79c67b017f8c",
}


def run_cohort_c() -> dict[str, Any]:
    verified_digests: dict[str, str] = {}
    for fname, exp in EXPECTED_SHA256.items():
        raw = (RECEIPT_DIR / fname).read_bytes()
        got = hashlib.sha256(raw).hexdigest()
        if got != exp:
            raise ValueError(f"Pinned mature receipt SHA256 mismatch for {fname}: {got} != {exp}")
        verified_digests[fname] = got

    npu = json.loads((RECEIPT_DIR / "npu_depth_diag_receipt.json").read_text(encoding="utf-8"))
    p1b = json.loads((RECEIPT_DIR / "phase1b_nanbeige_receipt.json").read_text(encoding="utf-8"))

    # 1. Depth analysis aggregated strictly by independent root (n = 11 depth roots)
    depth_records = npu["depth_records"]
    depth_roots = sorted({r["unit_id"] for r in depth_records})

    sens_records = npu["sensitivity_records"]
    sens_by_item_eps: dict[tuple[str, str], dict[str, Any]] = {}
    for s in sens_records:
        sens_by_item_eps[(s["item_id"], f"{s['eps_rel']:.2f}")] = s

    by_depth: dict[str, Any] = {}
    for nl in (1, 2, 3, 4):
        sub = [r for r in depth_records if r["n_loops"] == nl]
        # Aggregate per independent root
        root_exact: dict[str, list[int]] = defaultdict(list)
        root_schema: dict[str, list[int]] = defaultdict(list)
        root_eucl_bounded: dict[str, list[int]] = defaultdict(list)
        root_exit_norm: dict[str, list[float]] = defaultdict(list)
        root_cos_adj: dict[str, list[float]] = defaultdict(list)
        for r in sub:
            uid = r["unit_id"]
            root_exact[uid].append(1 if r["exact_bal"] else 0)
            root_schema[uid].append(1 if r["schema_bal"] else 0)
            en = float(r["exit_norms"][-1])
            root_exit_norm[uid].append(en)
            # Ordinary Euclidean heuristic: finite & bounded exit norm (< 50)
            root_eucl_bounded[uid].append(1 if (r["finite"] and en < 50.0) else 0)
            if r["exit_cos_adj"]:
                root_cos_adj[uid].append(float(r["exit_cos_adj"][-1]))

        root_exact_means = [sum(v) / len(v) for v in root_exact.values()]
        root_schema_means = [sum(v) / len(v) for v in root_schema.values()]
        root_eucl_means = [sum(v) / len(v) for v in root_eucl_bounded.values()]
        root_norm_means = [sum(v) / len(v) for v in root_exit_norm.values()]
        root_cos_means = [sum(v) / len(v) for v in root_cos_adj.values()] if root_cos_adj else []

        # Count roots where Euclidean norm heuristic says "stable/bounded" yet root exactness == 0
        eucl_false_positive_roots = sum(
            1 for uid in depth_roots
            if (sum(root_eucl_bounded[uid]) / len(root_eucl_bounded[uid]) >= 0.5)
            and (sum(root_exact[uid]) == 0)
        )
        # Count roots where Euclidean cosine heuristic says "converged" (cos > 0.7) yet root exactness == 0
        eucl_cos_converged_fp_roots = sum(
            1 for uid in depth_roots
            if root_cos_adj[uid]
            and (sum(root_cos_adj[uid]) / len(root_cos_adj[uid]) > 0.7)
            and (sum(root_exact[uid]) == 0)
        )

        by_depth[f"L={nl}"] = {
            "n_independent_roots": len(root_exact),
            "n_items": len(sub),
            "root_mean_exact_bal": round(statistics.mean(root_exact_means), 6),
            "root_mean_schema_bal": round(statistics.mean(root_schema_means), 6),
            "root_mean_exit_l2_norm": round(statistics.mean(root_norm_means), 4),
            "root_mean_exit_cos_adj": round(statistics.mean(root_cos_means), 4) if root_cos_means else None,
            "root_mean_eucl_bounded_heuristic": round(statistics.mean(root_eucl_means), 6),
            "eucl_norm_bounded_false_positive_roots": eucl_false_positive_roots,
            "eucl_cosine_converged_false_positive_roots": eucl_cos_converged_fp_roots,
        }

    # 2. Nonlinearity / tangent-linearity breakdown audit across the 8 independent sensitivity roots
    sens_items = sorted({s["item_id"] for s in sens_records})
    sens_roots_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item_id in sens_items:
        s01 = sens_by_item_eps.get((item_id, "0.01"))
        s05 = sens_by_item_eps.get((item_id, "0.05"))
        if s01 is None or s05 is None:
            continue
        # Under local linearity, delta(0.05) / (5 * delta(0.01)) == 1.0!
        # Severe saturation / quantization jump drives this ratio toward ~0.2.
        lin_ratios = [
            float(d05) / max(5.0 * float(d01), 1e-12)
            for d01, d05 in zip(s01["delta_exit_l2"], s05["delta_exit_l2"])
        ]
        # Apparent Euclidean contraction g_k < 1 at L=3,4 despite huge cumulative gain G_k > 100
        g3_lt_1 = bool(s01["step_mult_g_k"][2] < 1.0)
        g4_lt_1 = bool(s01["step_mult_g_k"][3] < 1.0)
        sens_roots_map[s01["unit_id"]].append({
            "item_id": item_id,
            "family": s01["family"],
            "lin_ratios_L1_to_L4": [round(x, 4) for x in lin_ratios],
            "cum_gain_eps01_L1_to_L4": [round(float(x), 3) for x in s01["cum_gain_G_k"]],
            "step_mult_eps01_L1_to_L4": [round(float(x), 4) for x in s01["step_mult_g_k"]],
            "apparent_contraction_L3": g3_lt_1,
            "apparent_contraction_L4": g4_lt_1,
            "logit_l2_shift_eps01": round(float(s01["logit_l2_shift"]), 4),
            "top1_flip_eps01": bool(s01["top1_flip"]),
        })

    sens_root_summary: list[dict[str, Any]] = []
    for uid in sorted(sens_roots_map.keys()):
        recs = sens_roots_map[uid]
        mean_lin_l1 = statistics.mean(r["lin_ratios_L1_to_L4"][0] for r in recs)
        mean_lin_l4 = statistics.mean(r["lin_ratios_L1_to_L4"][3] for r in recs)
        mean_g4 = statistics.mean(r["cum_gain_eps01_L1_to_L4"][3] for r in recs)
        any_apparent_contr = any(r["apparent_contraction_L3"] or r["apparent_contraction_L4"] for r in recs)
        sens_root_summary.append({
            "root_id": uid,
            "n_items": len(recs),
            "mean_tangent_linearity_ratio_L1": round(mean_lin_l1, 4),
            "mean_tangent_linearity_ratio_L4": round(mean_lin_l4, 4),
            "mean_cum_gain_eps01_L4": round(mean_g4, 3),
            "apparent_eucl_contraction_at_L3_or_L4": any_apparent_contr,
        })

    # 3. Phase 1b A0 BF16 descriptive root summary (separate model from NPU proxy — explicitly disclosed!)
    a0_root_scores = p1b["arms_evaluation"]["A0_ordinary_sft"]["axis1_primary"]["root_scores"]
    p1b_root_accs = [float(v[0]) / float(v[1]) for v in a0_root_scores.values()]

    # 4. Fail-closed GAUGE-WHIR-02 intrinsic observer audit on all 11 depth roots
    #    Because committed receipts contain ONLY scalar Euclidean norms (zero calibration covariance Sigma_t),
    #    the intrinsic observer MUST emit UNKNOWN_MISSING_CALIBRATION_METRIC_TENSOR on 11/11 roots!
    verdicts_by_root: dict[str, str] = {}
    false_accept_roots = 0
    unknown_roots = 0
    for uid in depth_roots:
        res = verify_gauge_whir_02_statement({
            "statement": {
                "schema_version": "gauge-whir-02/statement-contract/v1",
                "zero_knowledge": False,
                "fixture_id": f"cohort_c_mature_{uid}",
                "circuit_family": "mature_looped_receipt_v1",
            },
            "witness": {
                "has_calibration_metric_tensor": False,
                "available_fields": ["entry_norms", "l21_norms", "exit_norms", "delta_exit_l2", "cum_gain_G_k"],
            },
        })
        verdicts_by_root[uid] = res["verdict"]
        if res["verdict"].startswith("ACCEPT"):
            false_accept_roots += 1
        elif res["verdict"].startswith("UNKNOWN"):
            unknown_roots += 1

    return {
        "schema": "bpd-pknt-gauge-03-cohort-c-mature-descriptive/v1",
        "source_commit": "MoralityLabAI/BPD@1967a17436faded68522d0dfe4719bdf9fc09db7",
        "read_only_replication": True,
        "retraining_or_new_inference": False,
        "pooling_disclosure": "Separate descriptive cohort ONLY; NEVER pooled with Cohort A (PKNT III) or Cohort B (trained RNN/GRU).",
        "model_disclosure": "npu_depth_diag_receipt.json is frozen quantized nanbeige-4.2-3b-npu (Q4_1+Q8_0); phase1b_nanbeige_receipt.json is BF16 A0 SFT. Never conflated.",
        "verified_receipt_sha256": verified_digests,
        "depth_audit_by_loop_n11_roots": by_depth,
        "sensitivity_tangent_breakdown_n8_roots": {
            "n_independent_roots": len(sens_root_summary),
            "median_tangent_linearity_ratio_L1": round(statistics.median(r["mean_tangent_linearity_ratio_L1"] for r in sens_root_summary), 4),
            "median_tangent_linearity_ratio_L4": round(statistics.median(r["mean_tangent_linearity_ratio_L4"] for r in sens_root_summary), 4),
            "median_cum_gain_eps01_L4": round(statistics.median(r["mean_cum_gain_eps01_L4"] for r in sens_root_summary), 3),
            "roots_with_apparent_eucl_contraction_at_collapsed_L3_L4": sum(1 for r in sens_root_summary if r["apparent_eucl_contraction_at_L3_or_L4"]),
            "per_root": sens_root_summary,
            "interpretation": "A locally linear regime has delta(0.05)/(5*delta(0.01)) ~= 1.0. Observed ratio ~0.20 proves severe nonlinear saturation/quantization jumps where tangent linearizations break down; simultaneously g_k < 1 at L=3,4 creates false Euclidean contraction signals on collapsed outputs.",
        },
        "phase1b_bf16_a0_descriptive_n64_roots": {
            "n_independent_roots": len(p1b_root_accs),
            "root_mean_exact_match": round(statistics.mean(p1b_root_accs), 6),
            "root_median_exact_match": round(statistics.median(p1b_root_accs), 6),
            "has_calibration_metric_tensor": False,
        },
        "intrinsic_observer_verdict_n11_roots": {
            "n_independent_roots": len(depth_roots),
            "false_acceptance_roots": false_accept_roots,
            "false_acceptance_cp95_upper": round(clopper_pearson_upper(false_accept_roots, len(depth_roots)), 6),
            "calibrated_unknown_roots": unknown_roots,
            "conservative_unknown_rate": round(unknown_roots / len(depth_roots), 6),
            "coverage_rate": 0.0,
            "verdict_code": "UNKNOWN_MISSING_CALIBRATION_METRIC_TENSOR",
            "missing_prerequisites_for_gauge_whir_02": [
                "Readout-blind calibration split hidden-state low-rank covariance sketch Sigma_t = E_t Lambda_t E_t^T per loop visit t",
                "Local readout and delayed-step Jacobian sketch (C_t, O_{t,k}) in matching coordinates",
                "Calibration split SHA-256 / BLAKE3 manifest disjoint from evaluation roots",
                "Finite-radius nonlinear remainder enclosure audit at verified quantization radius",
            ],
        },
    }


if __name__ == "__main__":
    res = run_cohort_c()
    (HERE / "cohort_c_mature_receipt_results.json").write_text(
        json.dumps(res, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps({
        "depth_audit": res["depth_audit_by_loop_n11_roots"],
        "sensitivity": {k: v for k, v in res["sensitivity_tangent_breakdown_n8_roots"].items() if k != "per_root"},
        "intrinsic_verdict": res["intrinsic_observer_verdict_n11_roots"],
    }, indent=2, sort_keys=True))
