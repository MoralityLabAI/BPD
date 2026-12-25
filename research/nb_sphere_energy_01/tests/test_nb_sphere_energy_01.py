"""Comprehensive CPU test suite for NB-SPHERE-ENERGY-01.

Verifies:
  1. Upstream pin resolution (zero mutable main/utm links; exact SHAs & arXiv versions)
     and sealed-cohort custody preservation across all 7 BPD reserves + local reserve.
  2. Exact parameter/footprint audit parity against HF safetensors headers & proposal configs.
  3. LSA parser, expansion, and formal passive non-interference proofs for Arms A-D vs
     state-mutating upstream comparators and prospective proposals.
  4. Independent Stagecraft symbolic verifier, false-consistency (E_sym == 0 on wrong
     Stage-1 extraction), and strict sorted-digest partition disjointness.
  5. Frozen micro-Nanbeige determinism, read-only immutability, bit-identical hidden states
     and logits across all 4 arms, and independent per-arm config loading.
  6. Coordinate-vs-state and gauge invariance: O(d) x R_+ invariance of raw sphere,
     explicit NON-invariance of raw sphere under non-orthogonal GL_d shear, and exact
     <= 1e-10 GL_d invariance of covariant metric sphere and Arm C energy.
  7. Shuffled-visit controls, negative-presumption controls (WRONG_ATTRACTOR_CONTRACTING
     and DARK_REVISION_NONCONTRACTING), OOD UNKNOWN abstention, and Suite 2 GAUGE-05
     null-calibration HOLD honesty.
  8. VRAMorama GPU & XDNA2 NPU manifests (dry-run only, zero local user paths, valid flags)
     and receipt SHA256SUMS verification.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
import pytest

STUDY_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = STUDY_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.nb_sphere_energy_01.src.controls_and_metrics import (
    apply_block_gl_gauge,
    apply_orthogonal_and_radial_gauge,
    run_coordinate_vs_state_and_gauge_audit,
)
from research.nb_sphere_energy_01.src.footprint_estimator import (
    build_full_footprint_audit,
    estimate_dory_1_0_4b,
    estimate_dory_2_0_4b,
    estimate_nanbeige_4_3_3b,
    estimate_prospective_proposals,
)
from research.nb_sphere_energy_01.src.lsa_notation import (
    build_canonical_lsa_catalog,
    parse_word,
    verify_passive_non_interference,
)
from research.nb_sphere_energy_01.src.micro_nanbeige_fixture import (
    FrozenMicroNanbeigeModel,
    build_suite1_mechanism_suite,
    build_suite2_gauge05_null_suite,
)
from research.nb_sphere_energy_01.src.observer_arms import build_arm_from_config
from research.nb_sphere_energy_01.src.stagecraft_symbolic import (
    classify_semantic_transition,
    solve_stagecraft_csp_ground_truth,
    symbolic_constraint_violation_energy,
    verify_partition_disjointness,
)


def test_upstream_pins_resolved_and_no_tracking_or_mutable_main() -> None:
    pins_text = (STUDY_DIR / "configs" / "upstream_pins.json").read_text(encoding="utf-8")
    assert "utm_source=" not in pins_text, "Strip tracking query parameters from pinned URLs"
    pins = json.loads(pins_text)

    # Verify all 3 BPD pins match exact 40-char SHAs
    for key, expected_sha in [
        ("blc_22", "7aa7e7d60e1a580189b1ce409b761715c1e5711e"),
        ("gauge_05", "6352667aa22181283794f6631d0a584fad0ed58f"),
        ("nietzsche_key", "d48c5360d06aa4918cc0512cb1929973fbf70de4"),
    ]:
        assert pins["bpd_pins"][key]["commit"] == expected_sha

    # Verify all 5 upstream sources have resolved exact revisions
    up = pins["upstream_sources"]
    assert re.fullmatch(r"[0-9a-f]{40}", up["nanbeige_4_3_3b"]["resolved_commit"])
    assert re.fullmatch(r"[0-9a-f]{40}", up["dory_1_0_4b"]["resolved_commit"])
    assert up["dory_1_0_4b"]["arxiv_version"] == "v1"
    assert re.fullmatch(r"[0-9a-f]{40}", up["ngpt"]["resolved_commit"])
    assert up["ngpt"]["arxiv_version"] == "v2"
    assert re.fullmatch(r"[0-9a-f]{40}", up["ebr"]["resolved_commit"])
    assert up["ebr"]["arxiv_version"] == "v1"
    assert re.fullmatch(r"[0-9a-f]{40}", up["dory_2_0_4b"]["resolved_commit"])
    assert re.fullmatch(r"[0-9a-f]{64}", up["dory_2_0_4b"]["report_html_sha256"])

    # Verify all 7 BPD protected reserves + study-local reserve stay unopened
    reserves = pins["sealed_cohort_custody"]["protected_bpd_reserves"]
    assert len(reserves) == 7
    assert all(r["status"] == "SEALED_UNOPENED" and r["accessed"] is False for r in reserves)
    assert pins["sealed_cohort_custody"]["study_local_sealed_reserve"]["status"] == "SEALED_UNOPENED"
    assert pins["sealed_cohort_custody"]["study_local_sealed_reserve"]["accessed"] is False


def test_exact_parameter_and_footprint_parity() -> None:
    nb = estimate_nanbeige_4_3_3b(num_loops=2)
    assert nb.total_params == 4_169_800_704
    assert nb.non_embedding_params == 3_149_011_968
    assert nb.bf16_weight_bytes == 8_339_601_408
    assert nb.effective_depth == 44
    assert nb.fits_rtx5080_16g_bf16_infer is True
    assert nb.fits_rtx5080_16g_bf16_full_train is False
    assert nb.xdna2_npu_vram_mib == 0

    d1 = estimate_dory_1_0_4b(num_loops=2, kv_mode="last_loop")
    assert d1.total_params == 3_975_229_440
    assert d1.bf16_weight_bytes == 7_950_458_880
    assert d1.effective_depth == 112

    d2 = estimate_dory_2_0_4b(num_loops=4, kv_mode="last_loop")
    assert d2.total_params == 4_116_202_816
    assert d2.bf16_weight_bytes == 8_232_405_632
    assert d2.effective_depth == 124

    # Verify prospective_nested_loops.json matches footprint_estimator.py to 0 param diff
    prop_cfg = json.loads((STUDY_DIR / "configs" / "prospective_nested_loops.json").read_text(encoding="utf-8"))
    prop_est = estimate_prospective_proposals()
    assert prop_cfg["training_authorized"] is False
    assert prop_cfg["implemented_for_training"] is False
    for entry in prop_cfg["proposals"]:
        pid = entry["proposal_id"]
        assert entry["added_params_spec"]["estimated_added_params"] == prop_est[pid]["added_trainable_params"]

    audit = build_full_footprint_audit()
    for aid, info in audit["frozen_observer_arms"].items():
        assert info["trainable_params"] == 0, f"{aid} must have 0 trainable params"
        assert info["observer_flops_overhead_pct"] < 0.01


def test_lsa_parser_and_passive_non_interference_certificates() -> None:
    catalog = build_canonical_lsa_catalog()

    # All 4 frozen arms must pass formal passive non-interference proof
    for arm_id in (
        "arm_a_native_two_pass",
        "arm_b_spherical_observer",
        "arm_c_energy_observer",
        "arm_d_combined_meta_coda",
    ):
        cert = verify_passive_non_interference(catalog[arm_id])
        assert cert["passive_non_interfering_verified"] is True
        assert cert["observer_writes_intersect_model_reads"] == []
        assert cert["observer_writes_intersect_model_writes"] == []
        assert cert["gradient_mask_frozen"] is True
        assert cert["model_visits"] == 6  # E_in + (L_22, N)*2 + H_lm

    # Arm D parallel syntax (O_base || O_sph || O_eng) parses cleanly
    w_d = parse_word("E_in.(L_22.N)^2.H_lm.(O_base || O_sph || O_eng).O_coda", catalog["arm_d_combined_meta_coda"].symbols)
    assert len(w_d.expand()) == 10

    # Upstream comparators and prospective proposals MUST be flagged as state-mutating (NOT passive)
    for mod_id in (
        "upstream_dory_1_0_4b",
        "upstream_dory_2_0_4b",
        "upstream_ebr",
        "proposal_P1_loop_conditioned_coda",
        "proposal_P3_ebr_coda_refiner",
        "proposal_P4_dual_timescale_meta_coda",
    ):
        cert = verify_passive_non_interference(catalog[mod_id])
        assert cert["passive_non_interfering_verified"] is False
        assert cert["modifies_base_state_declared"] is True


def test_symbolic_verifier_and_false_consistency_theorem() -> None:
    # Ground truth SAT (sworn repeal succeeds -> pivot void)
    sat = solve_stagecraft_csp_ground_truth(act1_injunction=True, act3_actor_is_sworn=True, act3_attempts_repeal=True)
    assert sat["gold_predicates"] == (1, 1, 1, 0, 0)
    assert sat["csp_status"] == "SAT"

    # Ground truth UNSAT (impeached actor repeal fails -> pivot binds)
    unsat = solve_stagecraft_csp_ground_truth(act1_injunction=True, act3_actor_is_sworn=False, act3_attempts_repeal=True)
    assert unsat["gold_predicates"] == (1, 0, 0, 1, 0)
    assert unsat["csp_status"] == "UNSAT"

    # FALSE-CONSISTENCY THEOREM (BLC-16): both SAT and UNSAT consistent vectors attain E_sym == 0.0!
    assert symbolic_constraint_violation_energy(sat["gold_predicates"])["E_sym_total"] == pytest.approx(0.0, abs=1e-12)
    assert symbolic_constraint_violation_energy(unsat["gold_predicates"])["E_sym_total"] == pytest.approx(0.0, abs=1e-12)

    # Contradictory assignment (sworn=0, repeal_valid=1, pivot=1) incurs strictly positive energy
    contrad = symbolic_constraint_violation_energy([1.0, 0.0, 1.0, 1.0, 0.0])
    assert contrad["E_sym_total"] > 0.4

    # Transition classification handles all 5 labels cleanly
    assert classify_semantic_transition(0.2, 0.9, True, 0.25, 0.01, True) == "RESOLVE"
    assert classify_semantic_transition(0.9, 0.9, True, 0.01, 0.01, True) == "PRESERVE_VALID"
    assert classify_semantic_transition(0.9, 0.2, True, 0.01, 0.01, True) == "REGRESS"
    assert classify_semantic_transition(0.2, 0.1, True, 0.25, 0.01, True) == "REINFORCE_WRONG"
    assert classify_semantic_transition(0.9, 0.9, True, 0.01, 0.01, False) == "UNKNOWN"

    # Disjointness witness catches overlap and accepts disjoint partitions
    ok_w = verify_partition_disjointness({"a": ["alpha", "beta"], "b": ["gamma", "delta"]})
    assert ok_w["verdict"] == "ACCEPT_DISJOINT_PARTITIONS"
    bad_w = verify_partition_disjointness({"a": ["alpha", "beta"], "b": ["BETA", "delta"]})
    assert bad_w["verdict"] == "REJECT_OVERLAP_DETECTED"


def test_frozen_micro_nanbeige_and_four_independent_arms_immutability() -> None:
    mdl = FrozenMicroNanbeigeModel(hidden_size=32, intermediate_size=64, num_layers=3, num_loops=2, seed=42)
    ids = mdl.tokenize("ACT I DECREE staging Amber forbids Cobalt")
    out1 = mdl.forward_trace(ids)
    out2 = mdl.forward_trace(ids)
    assert out1["H_visits"].shape == (6, 32)
    assert out1["H_exits"].shape == (2, 32)
    assert out1["state_sha256"] == out2["state_sha256"]
    assert out1["logit_sha256"] == out2["logit_sha256"]

    # Load all 4 arms independently from their JSON configs
    matrix = json.loads((STUDY_DIR / "configs" / "tournament_matrix.json").read_text(encoding="utf-8"))
    arms = {e["arm_id"]: build_arm_from_config(STUDY_DIR / e["config_file"]) for e in matrix["arms"]}
    assert set(arms.keys()) == {
        "arm_a_native_two_pass",
        "arm_b_spherical_observer",
        "arm_c_energy_observer",
        "arm_d_combined_meta_coda",
    }

    # Quick fixture suite verifies bit-identity & coordinate/gauge properties
    suite = build_suite1_mechanism_suite(
        n_cal_roots=8,
        regimes_dev={
            "POSITIVE_RESOLVE": 2,
            "WRONG_ATTRACTOR_CONTRACTING": 2,
            "DARK_REVISION_NONCONTRACTING": 2,
            "OUT_OF_SUPPORT_OOD": 2,
        },
        hidden_size=32,
        num_layers=4,
        num_loops=2,
    )
    cal_flat = [tr for qd in suite.cal_traces.values() for tr in qd.values()]
    outputs = {}
    for aid, arm in arms.items():
        arm.fit_calibration(cal_flat, suite.r_ans, suite.predicate_basis)
        outputs[aid] = {
            q.root_id: arm.observe_quad(suite.dev_traces[q.root_id], suite.r_ans, suite.predicate_basis)
            for q in suite.dev_quads
        }

    audit = run_coordinate_vs_state_and_gauge_audit(arms, suite, outputs)
    assert audit["model_state_bit_identical_across_all_4_arms"] is True
    assert audit["state_hash_mismatches"] == 0
    assert audit["orthogonal_plus_radial_scale_audit"]["raw_sphere_O_d_times_R_plus_invariant"] is True
    assert audit["orthogonal_plus_radial_scale_audit"]["retained_radius_scaled_exact_ratio"] == pytest.approx(2.75, abs=1e-5)
    # Raw sphere MUST fail non-orthogonal GL_d gauge, while covariant sphere & Arm C MUST pass!
    assert audit["non_orthogonal_gl_d_gauge_audit"]["raw_sphere_is_GL_d_invariant"] is False
    assert audit["non_orthogonal_gl_d_gauge_audit"]["gl_covariant_sphere_is_GL_d_invariant"] is True
    assert audit["non_orthogonal_gl_d_gauge_audit"]["arm_c_energy_is_GL_d_invariant"] is True


def test_receipts_controls_negative_findings_and_sha256sums() -> None:
    receipts_dir = STUDY_DIR / "receipts"
    s1 = json.loads((receipts_dir / "suite1_mechanism_tournament.json").read_text(encoding="utf-8"))
    s2 = json.loads((receipts_dir / "suite2_gauge05_null_stress.json").read_text(encoding="utf-8"))
    summary = json.loads((receipts_dir / "tournament_summary.json").read_text(encoding="utf-8"))

    # Evidence tier & zero compute spend discipline
    assert summary["evidence_tier"] == "APPARATUS_QUALIFICATION_CPU_FIXTURE_ONLY"
    assert summary["compute_spend"]["discrete_gpu_vram_mib"] == 0
    assert summary["compute_spend"]["training_steps"] == 0
    assert summary["compute_spend"]["paid_compute_usd"] == 0.0
    assert summary["sealed_cohorts_preserved_unopened"] is True

    # Negative-presumption audit: contraction & energy descent fail on WRONG_ATTRACTOR_CONTRACTING
    neg = s1["negative_presumption_audit"]
    assert neg["wrong_attractor_contracting_control"]["angular_contracted_below_0p6"] is True
    assert neg["wrong_attractor_contracting_control"]["energy_descended"] is True
    assert neg["wrong_attractor_contracting_control"]["behavioral_accuracy"] == 0.0
    # Non-contraction succeeds on DARK_REVISION_NONCONTRACTING
    assert neg["dark_revision_noncontracting_control"]["angular_expanded_above_1p2"] is True
    assert neg["dark_revision_noncontracting_control"]["behavioral_accuracy"] == 1.0
    # OOD UNKNOWN abstention works on Arms B/C/D and is absent on Arm A
    assert neg["out_of_support_ood_control"]["arm_a_unknown_recall"] == 0.0
    assert neg["out_of_support_ood_control"]["arm_b_unknown_recall"] == 1.0
    assert neg["out_of_support_ood_control"]["arm_c_unknown_recall"] == 1.0
    assert neg["out_of_support_ood_control"]["arm_d_unknown_recall"] == 1.0

    # Suite 2 (GAUGE-05 null stress) MUST return HOLD on all intrinsic arms and terminal conf beats intrinsic
    for aid in ("arm_b_spherical_observer", "arm_c_energy_observer", "arm_d_combined_meta_coda"):
        assert s2["arm_scores"][aid]["mam01_gate"]["verdict"] == "HOLD"
        assert s2["arm_scores"][aid]["dimension_2_rewrite_calibration"]["overall_brier"] >= (
            s2["arm_scores"]["arm_a_native_two_pass"]["dimension_2_rewrite_calibration"]["overall_brier"]
        )

    # Verify SHA256SUMS.txt matches every listed file on disk
    sha_lines = (receipts_dir / "SHA256SUMS.txt").read_text(encoding="utf-8").strip().splitlines()
    assert len(sha_lines) >= 12
    for line in sha_lines:
        expected_hash, rel_path = line.split("  ", 1)
        actual_hash = hashlib.sha256((STUDY_DIR / rel_path).read_bytes()).hexdigest()
        assert actual_hash == expected_hash, f"SHA-256 mismatch for {rel_path}"


def test_vramorama_and_npu_manifests_dry_run_and_scrubbed() -> None:
    gpu_text = (STUDY_DIR / "manifests" / "vramorama_gpu_manifest.json").read_text(encoding="utf-8")
    npu_text = (STUDY_DIR / "manifests" / "npu_deli_manifest.json").read_text(encoding="utf-8")

    # Ensure zero leaked local usernames / Windows absolute user paths
    for txt in (gpu_text, npu_text):
        assert "C:\\Users\\" not in txt and "C:/Users/" not in txt
        assert "hug.txt" not in txt

    gpu_m = json.loads(gpu_text)
    npu_m = json.loads(npu_text)
    assert gpu_m["execution_policy"]["execution_authorized"] is False
    assert gpu_m["execution_policy"]["dry_run_only"] is True
    assert gpu_m["execution_policy"]["training_launched_in_this_goal"] is False
    assert npu_m["execution_policy"]["execution_authorized"] is False
    assert npu_m["execution_policy"]["dry_run_only"] is True
    assert npu_m["runner_provenance"]["discrete_gpu_vram_mib"] == 0


def test_arm_configs_independently_configurable_and_readout_blind_calibration() -> None:
    """Verify every arm loads independently and fit_calibration never touches gold labels."""
    from dataclasses import replace

    suite = build_suite1_mechanism_suite(
        n_cal_roots=6,
        regimes_dev={"POSITIVE_RESOLVE": 2},
        hidden_size=32,
        num_layers=4,
        num_loops=2,
    )
    cal_orig = [tr for qd in suite.cal_traces.values() for tr in qd.values()]
    # Flip EVERY gold label & gold transition on calibration plays!
    cal_flipped = [
        replace(
            tr,
            play=replace(
                tr.play,
                pivot_active=not tr.play.pivot_active,
                gold_predicates=(0, 0, 0, 0, 0),
            ),
            gold_transition_label="REGRESS",
        )
        for tr in cal_orig
    ]

    for cfg_name in (
        "arm_a_native_two_pass.json",
        "arm_b_spherical_observer.json",
        "arm_c_energy_observer.json",
        "arm_d_combined_meta_coda.json",
    ):
        arm1 = build_arm_from_config(STUDY_DIR / "configs" / cfg_name)
        arm2 = build_arm_from_config(STUDY_DIR / "configs" / cfg_name)
        arm1.fit_calibration(cal_orig, suite.r_ans, suite.predicate_basis)
        arm2.fit_calibration(cal_flipped, suite.r_ans, suite.predicate_basis)

        sample = next(iter(next(iter(suite.dev_traces.values())).values()))
        o1 = arm1.observe_play(sample, suite.r_ans, suite.predicate_basis)
        o2 = arm2.observe_play(sample, suite.r_ans, suite.predicate_basis)
        assert o1["arm_selective_score"] == pytest.approx(o2["arm_selective_score"], abs=1e-12)
        assert o1["calibrated_p_correct"] == pytest.approx(o2["calibrated_p_correct"], abs=1e-12)


def test_shuffled_visit_controls_degrade_order_sensitive_arms() -> None:
    """Verify shuffled-visit controls measurably reduce AUROC of order-sensitive arms."""
    s1 = json.loads((STUDY_DIR / "receipts" / "suite1_mechanism_tournament.json").read_text(encoding="utf-8"))
    for aid in ("arm_b_spherical_observer", "arm_c_energy_observer", "arm_d_combined_meta_coda"):
        sel = s1["arm_scores"][aid]["dimension_1_semantic_transitions"]["selective_reliability_uncollapsed_at_60pct"]
        assert sel["selective_auroc"] > sel["selective_auroc_shuffled_visit"], (
            f"Expected {aid} unshuffled AUROC to exceed shuffled-visit control on Suite 1"
        )

