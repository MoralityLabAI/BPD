#!/usr/bin/env python3
"""Deterministic CPU Fixture Tournament Runner for NB-SPHERE-ENERGY-01.

Runs strictly on CPU with frozen weights (0 MiB GPU VRAM, 0 training, 0 paid compute,
zero access to any sealed cohort):
  1. Validates pinned upstream revisions & sealed-cohort custody.
  2. Runs LSA non-interference verification across all 4 arms, comparators, and proposals.
  3. Runs exact parameter/FLOP/memory footprint audit.
  4. Executes Suite 1 (7 mechanistic Stagecraft regimes + negative controls) and
     Suite 2 (GAUGE-05 null-calibration stress control) across all 4 independently
     configured arms, plus shuffled-visit controls and coordinate-vs-state / GL_d audits.
  5. Writes deterministic replayable JSON receipts and SHA256SUMS under receipts/.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform
import sys
import time
from typing import Any

import numpy as np

STUDY_DIR = Path(__file__).resolve().parent.parent
if str(STUDY_DIR.parent.parent) not in sys.path:
    sys.path.insert(0, str(STUDY_DIR.parent.parent))

from research.nb_sphere_energy_01.src.controls_and_metrics import (
    run_coordinate_vs_state_and_gauge_audit,
    run_negative_presumption_audit,
    score_arm_on_suite,
)
from research.nb_sphere_energy_01.src.footprint_estimator import build_full_footprint_audit
from research.nb_sphere_energy_01.src.lsa_notation import (
    build_canonical_lsa_catalog,
    verify_passive_non_interference,
)
from research.nb_sphere_energy_01.src.micro_nanbeige_fixture import (
    FixtureSuite,
    build_suite1_mechanism_suite,
    build_suite2_gauge05_null_suite,
)
from research.nb_sphere_energy_01.src.observer_arms import BaseObserverArm, build_arm_from_config


def _write_json(path: Path, payload: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _make_visit_permutation(n_visits: int, mode: str, seed: int) -> list[int]:
    rng = np.random.default_rng(seed)
    L = n_visits // 2
    if mode == "within_loop_shuffle":
        p0 = rng.permutation(L).tolist()
        p1 = (L + rng.permutation(L)).tolist()
        perm = p0 + p1
    elif mode == "cross_loop_full_shuffle":
        perm = rng.permutation(n_visits).tolist()
        # Ensure non-identity
        if perm == list(range(n_visits)):
            perm = list(reversed(perm))
    else:
        raise ValueError(f"Unknown shuffle mode: {mode}")
    return perm


def _evaluate_suite(
    suite: FixtureSuite,
    arms: dict[str, BaseObserverArm],
    seed: int,
) -> dict[str, Any]:
    cal_traces_flat = [tr for qd in suite.cal_traces.values() for tr in qd.values()]
    cal_summaries: dict[str, Any] = {}
    for aid, arm in arms.items():
        cal_summaries[aid] = arm.fit_calibration(cal_traces_flat, suite.r_ans, suite.predicate_basis)

    # Observed (unshuffled) runs for all 4 arms
    arm_quad_outputs: dict[str, dict[str, dict[str, Any]]] = {}
    arm_shuf_outputs: dict[str, dict[str, dict[str, Any]]] = {}
    V = suite.num_layers * suite.num_loops

    for aid, arm in arms.items():
        arm_quad_outputs[aid] = {}
        arm_shuf_outputs[aid] = {}
        for q in suite.dev_quads:
            rid = q.root_id
            arm_quad_outputs[aid][rid] = arm.observe_quad(
                suite.dev_traces[rid], suite.r_ans, suite.predicate_basis, visit_permutation=None
            )
            perm = _make_visit_permutation(V, "cross_loop_full_shuffle", seed=seed + q.root_index * 17)
            arm_shuf_outputs[aid][rid] = arm.observe_quad(
                suite.dev_traces[rid], suite.r_ans, suite.predicate_basis, visit_permutation=perm
            )

    # Coordinate-vs-state & O(d)/GL_d gauge audit
    coord_audit = run_coordinate_vs_state_and_gauge_audit(arms, suite, arm_quad_outputs)

    # Measure Arm A mean latency for overhead % calculation
    arm_a_ms = float(
        np.mean([v["quad_summary"]["elapsed_ms"] for v in arm_quad_outputs["arm_a_native_two_pass"].values()])
    )

    arm_scores: dict[str, Any] = {}
    for aid, arm in arms.items():
        arm_scores[aid] = score_arm_on_suite(
            arm=arm,
            suite=suite,
            quad_outputs=arm_quad_outputs[aid],
            arm_a_quad_outputs=arm_quad_outputs["arm_a_native_two_pass"],
            shuffled_quad_outputs=arm_shuf_outputs[aid],
            arm_a_mean_ms=arm_a_ms,
            seed=seed + 100,
        )

    out: dict[str, Any] = {
        "suite_id": suite.suite_id,
        "n_cal_roots": len(suite.cal_quads),
        "n_dev_roots": len(suite.dev_quads),
        "disjointness_witness": suite.disjointness_witness,
        "micro_nanbeige_parity_check": suite.micro_nanbeige_parity_check,
        "coordinate_vs_state_and_gauge_audit": coord_audit,
        "arm_scores": arm_scores,
    }
    if suite.suite_id == "suite_1_micro_nanbeige_mechanism_regimes":
        out["negative_presumption_audit"] = run_negative_presumption_audit(arm_scores)
    return out


def run_all() -> dict[str, Any]:
    t0 = time.perf_counter()
    matrix_path = STUDY_DIR / "configs" / "tournament_matrix.json"
    pins_path = STUDY_DIR / "configs" / "upstream_pins.json"
    matrix = json.loads(matrix_path.read_text(encoding="utf-8"))
    pins = json.loads(pins_path.read_text(encoding="utf-8"))

    # Verify policy & sealed custody before running anything
    assert matrix["execution_policy"]["frozen_weights_only"] is True
    assert matrix["execution_policy"]["launch_training"] is False
    assert matrix["execution_policy"]["launch_paid_compute"] is False
    assert matrix["execution_policy"]["sealed_cohorts_accessed"] is False
    for r in pins["sealed_cohort_custody"]["protected_bpd_reserves"]:
        assert r["status"] == "SEALED_UNOPENED" and r["accessed"] is False

    # 1. LSA catalog & formal non-interference verification
    lsa_catalog = build_canonical_lsa_catalog()
    lsa_receipt = {
        "schema_version": "nb_sphere_energy_01.lsa_audit.v1",
        "instances": {k: v.to_dict() for k, v in lsa_catalog.items()},
        "non_interference_certificates": {
            k: verify_passive_non_interference(v) for k, v in lsa_catalog.items()
        },
    }
    for arm_id in [a["arm_id"] for a in matrix["arms"]]:
        assert lsa_receipt["non_interference_certificates"][arm_id]["passive_non_interfering_verified"] is True

    # 2. Exact parameter / FLOP / memory footprint audit
    footprint_receipt = build_full_footprint_audit()

    # 3. Load all 4 independently configurable arms
    def _fresh_arms() -> dict[str, BaseObserverArm]:
        return {
            entry["arm_id"]: build_arm_from_config(STUDY_DIR / entry["config_file"])
            for entry in matrix["arms"]
            if entry.get("enabled", True)
        }

    # 4. Run Suite 1 (Mechanistic Regimes + Negative Controls)
    s1_cfg = matrix["fixture_suites"]["suite_1_micro_nanbeige_mechanism_regimes"]
    suite1 = build_suite1_mechanism_suite(
        n_cal_roots=s1_cfg["n_cal_roots"],
        regimes_dev=s1_cfg["regimes_per_dev_split"],
        seed_cal=s1_cfg["seed_cal"],
        seed_dev=s1_cfg["seed_dev"],
    )
    suite1_receipt = _evaluate_suite(suite1, _fresh_arms(), seed=2026122560)

    # 5. Run Suite 2 (GAUGE-05 Null-Calibration Stress Control -> must emit HOLD!)
    s2_cfg = matrix["fixture_suites"]["suite_2_gauge05_null_calibration_stress"]
    suite2 = build_suite2_gauge05_null_suite(
        n_cal_roots=s2_cfg["n_cal_roots"],
        n_dev_roots=s2_cfg["n_dev_roots"],
        seed_cal=s2_cfg["seed_cal"],
        seed_dev=s2_cfg["seed_dev"],
    )
    suite2_receipt = _evaluate_suite(suite2, _fresh_arms(), seed=2026122570)

    # Verify Suite 2 honesty: all intrinsic arms (B, C, D) must return HOLD on GAUGE-05 null stress!
    for aid in ("arm_b_spherical_observer", "arm_c_energy_observer", "arm_d_combined_meta_coda"):
        assert suite2_receipt["arm_scores"][aid]["mam01_gate"]["verdict"] == "HOLD", (
            f"Suite 2 null control failed: {aid} did not return HOLD!"
        )

    elapsed_total = round(time.perf_counter() - t0, 3)

    # Save individual replayable receipts
    receipts_dir = STUDY_DIR / "receipts"
    hashes: dict[str, str] = {}
    hashes["receipts/lsa_audit.json"] = _write_json(receipts_dir / "lsa_audit.json", lsa_receipt)
    hashes["receipts/footprint_audit.json"] = _write_json(receipts_dir / "footprint_audit.json", footprint_receipt)
    hashes["receipts/suite1_mechanism_tournament.json"] = _write_json(
        receipts_dir / "suite1_mechanism_tournament.json", suite1_receipt
    )
    hashes["receipts/suite2_gauge05_null_stress.json"] = _write_json(
        receipts_dir / "suite2_gauge05_null_stress.json", suite2_receipt
    )

    summary_receipt = {
        "schema_version": "nb_sphere_energy_01.tournament_summary.v1",
        "study_id": "NB-SPHERE-ENERGY-01",
        "evidence_tier": "APPARATUS_QUALIFICATION_CPU_FIXTURE_ONLY",
        "real_checkpoint_verdict": "UNEVALUATED_DEFERRED_INHERITS_GAUGE05_HOLD",
        "compute_spend": {
            "discrete_gpu_vram_mib": 0,
            "training_steps": 0,
            "paid_compute_usd": 0.0,
            "cpu_fixture_elapsed_sec": elapsed_total,
        },
        "environment": {
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "platform": platform.system(),
            "machine": platform.machine(),
        },
        "sealed_cohorts_preserved_unopened": True,
        "receipt_sha256": hashes,
    }
    hashes["receipts/tournament_summary.json"] = _write_json(
        receipts_dir / "tournament_summary.json", summary_receipt
    )

    # Also hash all configs & manifests and write canonical LF SHA256SUMS.txt
    all_hashed: dict[str, str] = dict(hashes)
    for folder in ("configs", "manifests"):
        for cfg_file in sorted((STUDY_DIR / folder).glob("*.json")):
            rel = f"{folder}/{cfg_file.name}"
            all_hashed[rel] = hashlib.sha256(cfg_file.read_bytes()).hexdigest()

    sha_lines = [f"{digest}  {rel}" for rel, digest in sorted(all_hashed.items())]
    (receipts_dir / "SHA256SUMS.txt").write_bytes(("\n".join(sha_lines) + "\n").encode("utf-8"))

    return {
        "summary": summary_receipt,
        "suite1": suite1_receipt,
        "suite2": suite2_receipt,
        "footprint": footprint_receipt,
    }


def main() -> None:
    res = run_all()
    print("=== NB-SPHERE-ENERGY-01 CPU Fixture Tournament Complete ===")
    print(f"Elapsed: {res['summary']['compute_spend']['cpu_fixture_elapsed_sec']}s | GPU VRAM: 0 MiB | Training: 0")
    for sname, srec in [("Suite 1 (7 Mechanistic Regimes)", res["suite1"]), ("Suite 2 (GAUGE-05 Null Stress)", res["suite2"])]:
        print(f"\n--- {sname} ---")
        print(
            f"State bit-identical: {srec['coordinate_vs_state_and_gauge_audit']['model_state_bit_identical_across_all_4_arms']} | "
            f"Raw sphere GL_d drift: {srec['coordinate_vs_state_and_gauge_audit']['non_orthogonal_gl_d_gauge_audit']['raw_sphere_GL_d_drift_abs']:.4f} | "
            f"Covariant sphere GL_d drift: {srec['coordinate_vs_state_and_gauge_audit']['non_orthogonal_gl_d_gauge_audit']['gl_covariant_sphere_GL_d_drift_abs']:.2e}"
        )
        for aid, sc in srec["arm_scores"].items():
            d1 = sc["dimension_1_semantic_transitions"]
            d2 = sc["dimension_2_rewrite_calibration"]
            sel = d1["selective_reliability_uncollapsed_at_60pct"]
            print(
                f"  {aid:28s} | TransF1={d1['transition_macro_f1']:.3f} OOD_Rec={str(d1['ood_unknown_abstention_recall']):>5s} "
                f"| SelAUROC={sel['selective_auroc']:.3f} (shuf={sel['selective_auroc_shuffled_visit']:.3f}) "
                f"R@60={sel['conditional_risk_given_accept']['rate']:.3f} (dA={sel['delta_risk_vs_arm_a_pp']:+.1f}pp) "
                f"| Brier={d2['overall_brier']:.4f} (rew_d={d2['delta_brier_rewrite']:+.4f}) "
                f"| Gate={sc['mam01_gate']['verdict']}"
            )


if __name__ == "__main__":
    main()
