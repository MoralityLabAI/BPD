#!/usr/bin/env python3
"""End-to-end verification test suite for BLC-24 (Rewrite-Robust Extraction)."""
from __future__ import annotations

import hashlib
import inspect
import json
import sys
import unittest
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

EXPECTED_PREFLIGHT_BLOB_SHA1 = "bc45006d675378ab963aae42dd3270939e25e150"
BLC17_SEALED = EXP_DIR.parent / "blc17" / "receipts" / "lattice_benchmark" / "sealed_cohort_manifest.json"
FORENSICS_PATH = EXP_DIR / "receipts" / "forensics" / "blc23_four_failure_forensics.json"
COHORT_PATH = EXP_DIR / "receipts" / "cohort" / "blc24_fresh_rewrites_16quads.json"
AUDIT_PATH = EXP_DIR / "receipts" / "cpu_audit" / "blc24_cpu_audit.json"
PREREG_PATH = EXP_DIR / "receipts" / "preregistration" / "blc24_preregistration_manifest.json"
TELEM_PATH = EXP_DIR / "receipts" / "prospective_npu" / "blc24_nanbeige_2loop_telemetry.json"
PARTIAL_PATH = EXP_DIR / "receipts" / "prospective_npu" / "blc24_nanbeige_2loop_telemetry.partial.json"
ANAL_PATH = EXP_DIR / "receipts" / "analysis" / "blc24_eval_and_frontier.json"


def _git_blob_sha1(path: Path) -> str:
    raw = path.read_bytes()
    return hashlib.sha1(f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest()


class TestBLC24(unittest.TestCase):
    def test_01_evalmath_preflight_and_blc17_reserve_intact(self) -> None:
        self.assertEqual(_git_blob_sha1(EXP_DIR / "evalmath_preflight.py"), EXPECTED_PREFLIGHT_BLOB_SHA1)
        sealed = json.loads(BLC17_SEALED.read_text(encoding="utf-8"))
        self.assertIs(sealed.get("evaluated"), False)
        self.assertEqual(len(sealed["records"]), 72)

    def test_02_blc23_four_failure_forensics(self) -> None:
        doc = json.loads(FORENSICS_PATH.read_text(encoding="utf-8"))
        self.assertEqual(doc["schema_version"], "blc24.blc23_four_failure_forensics.v1")
        s = doc["summary"]
        self.assertEqual(s["total_w3_plays"], 64)
        self.assertEqual(s["stage_ab_passing_plays"], 60)
        self.assertEqual(s["total_failure_plays"], 4)
        self.assertEqual(s["stage_a_verbatim_copy_slips"], 3)
        self.assertEqual(s["stage_b_alias_swap_self_contradictions"], 1)
        self.assertEqual(s["stage_c_solver_errors_given_correct_extraction"], 0)
        self.assertTrue(s["zero_stage_c_solver_errors_proven"])
        self.assertEqual(s["w3_proof_gate_false_consistency"], 0.0)
        self.assertEqual(
            s["failure_taxonomy_counts"],
            {
                "STAGE_A_CLAUSE_START_CAPITALIZATION_SLIP": 2,
                "STAGE_A_PARENTHESIS_WRAPPER_DELETION_SLIP": 1,
                "STAGE_B_TWO_HOP_ALIAS_SWAP_SELF_CONTRADICTION": 1,
            },
        )
        uids = {f["play_uid"] for f in doc["four_failure_plays"]}
        self.assertEqual(
            uids,
            {
                "BLC23_HOLD_R00_H1__rewrite__unsat",
                "BLC23_HOLD_R03_H1__rewrite__unsat",
                "BLC23_HOLD_R10_H3__rewrite__unsat",
                "BLC23_HOLD_R14_H4__orig__unsat",
            },
        )

    def test_03_zero_oracle_deployable_proof_gate_signature(self) -> None:
        from mechinterp.bpd.experiments.blc24.strict_evidence_binder import verify_deployable_proof

        params = set(inspect.signature(verify_deployable_proof).parameters.keys())
        self.assertNotIn("expect_binding", params)
        self.assertNotIn("semantic_meta", params)
        self.assertIn("passage", params)
        self.assertIn("pivot_query", params)

    def test_04_cpu_audit_disjointness_and_448_adversarial_cases(self) -> None:
        audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
        self.assertEqual(audit["schema"], "blc24.cpu_audit.v1")
        chk = audit["sealed_reserve_and_disjointness_checks"]
        self.assertIs(chk["blc17_reserve_evaluated"], False)
        self.assertEqual(chk["prospective_overlap_with_blc17_reserve"], 0)
        self.assertEqual(chk["prospective_overlap_with_blc23_quads"], 0)
        self.assertEqual(chk["witness_overlap_with_prior_cohorts"], 0)
        self.assertEqual(chk["alias_overlap_with_blc23"], 0)
        self.assertTrue(chk["evalmath_preflight_unmodified"])
        self.assertTrue(chk["deployable_proof_gate_zero_oracle_params_verified"])

        self.assertEqual(audit["prior_deterministic_parser_audit"]["abstention_rate"], 1.0)
        self.assertEqual(audit["prior_deterministic_parser_audit"]["transfer_rate"], 0.0)

        adv = audit["strict_validator_v2_adversarial_audit"]
        self.assertGreaterEqual(adv["total_cases_audited"], 384)
        self.assertEqual(adv["stage_b_precision"], 1.0)
        self.assertEqual(adv["stage_b_recall"], 1.0)
        self.assertEqual(adv["deployable_proof_gate_precision"], 1.0)
        self.assertEqual(adv["deployable_proof_gate_recall"], 1.0)
        by_cls = adv["by_case_class"]
        self.assertEqual(by_cls["CTRL_valid_strict_binding"]["stage_a_binding_rate"], 1.0)
        self.assertEqual(by_cls["CTRL_valid_strict_binding"]["stage_b_semantic_pass_rate"], 1.0)
        self.assertEqual(by_cls["CTRL_valid_strict_binding"]["deployable_proof_gate_pass_rate"], 1.0)
        for atk in (
            "ADV_out_of_range_id",
            "ADV_boilerplate_only_id",
            "ADV_decoy_only_id",
            "ADV_missing_two_hop_alias_link",
            "ADV_alias_swap_self_contradiction",
            "ADV_full_passage_stuffing",
        ):
            self.assertEqual(by_cls[atk]["stage_b_semantic_pass_rate"], 0.0)
            self.assertEqual(by_cls[atk]["deployable_proof_gate_pass_rate"], 0.0)
        self.assertEqual(by_cls["ADV_alias_swap_self_contradiction"]["self_contra_or_swap_catch_rate"], 1.0)
        r4 = adv["r4_two_hop_explicit_checks"]
        self.assertEqual(r4["n_r4_plays"], 16)
        self.assertEqual(r4["missing_alias_link_rejected_stage_b"], 16)
        self.assertEqual(r4["missing_alias_link_rejected_deploy_gate"], 16)
        self.assertEqual(r4["alias_swap_self_contra_rejected_stage_b"], 16)
        self.assertEqual(r4["alias_swap_self_contra_rejected_deploy_gate"], 16)

    def test_05_preregistration_and_frozen_cohort_integrity(self) -> None:
        from mechinterp.bpd.experiments.blc24.strict_evidence_binder import get_prompt_template_sha256s

        prereg = json.loads(PREREG_PATH.read_text(encoding="utf-8"))
        self.assertEqual(prereg["status"], "FROZEN_BEFORE_PROSPECTIVE_NPU_EXECUTION")
        self.assertEqual(prereg["frozen_model_under_test"]["n_loops_frozen"], 2)
        self.assertFalse(prereg["cost_accounting_discipline_mech03"]["modeled_human_review_time_used"])
        self.assertTrue(prereg["cost_accounting_discipline_mech03"]["replay_only_supported"])
        self.assertEqual(get_prompt_template_sha256s(), prereg["frozen_prompt_template_sha256s"])

        cohort_sha = hashlib.sha256(COHORT_PATH.read_bytes()).hexdigest()
        self.assertEqual(cohort_sha, prereg["frozen_prospective_cohort"]["cohort_sha256"])

        for key in ("dev64_exact_vs_blc__shuffled_sham", "dev64_blc_vs_eqrr__blc_seed_sham"):
            cal = prereg["evalmath_pre_execution_dev64_calibration"][key]
            self.assertFalse(cal["confirmation_authorized"])
            self.assertEqual(cal["statistical_gate"], "BLOCKED")

    def test_06_prospective_telemetry_and_analysis_receipts(self) -> None:
        self.assertFalse(PARTIAL_PATH.exists(), "Stale partial checkpoint should be removed")
        prereg = json.loads(PREREG_PATH.read_text(encoding="utf-8"))
        telem = json.loads(TELEM_PATH.read_text(encoding="utf-8"))
        anal = json.loads(ANAL_PATH.read_text(encoding="utf-8"))

        self.assertEqual(telem["preregistration_sha256"], prereg["preregistration_sha256"])
        self.assertEqual(telem["frozen_cohort_sha256"], prereg["frozen_prospective_cohort"]["cohort_sha256"])
        self.assertEqual(telem["n_loops_frozen"], 2)
        self.assertEqual(telem["hardware"]["discrete_gpu_vram_mib"], 0)
        self.assertEqual(telem["hardware"]["training_steps"], 0)
        self.assertEqual(telem["hardware"]["paid_compute_usd"], 0.0)
        self.assertEqual(len(telem["W3_incumbent_blc23"]), 64)
        self.assertEqual(len(telem["W4_strict_bound"]), 64)

        self.assertEqual(anal["telemetry_sha256"], telem["telemetry_sha256"])
        self.assertEqual(anal["preregistration_sha256"], prereg["preregistration_sha256"])
        self.assertTrue(anal["sealed_reserve_untouched"])
        self.assertTrue(anal["historical_blc22_panel_preserved"])
        self.assertTrue(anal["historical_blc23_receipts_preserved"])
        self.assertTrue(anal["mam02_deployable_hw_only_frontier"]["oracle_excluded_from_deployable_frontier"])
        for arm in anal["mam02_deployable_hw_only_frontier"]["candidates"]:
            self.assertFalse(arm.startswith("ORACLE_CEILING"), f"Oracle leaked into deployable frontier: {arm}")

    def test_07_deterministic_cpu_replay_parity(self) -> None:
        from mechinterp.bpd.experiments.blc24 import run_blc24_prospective_npu as mod

        cohort = json.loads(COHORT_PATH.read_text(encoding="utf-8"))
        prereg = json.loads(PREREG_PATH.read_text(encoding="utf-8"))
        telem = json.loads(TELEM_PATH.read_text(encoding="utf-8"))
        saved = json.loads(ANAL_PATH.read_text(encoding="utf-8"))

        orig_anal_path = mod.ANAL_PATH
        try:
            mod.ANAL_PATH = EXP_DIR / "receipts" / "analysis" / "_tmp_replay_verify.json"
            replayed = mod.analyze_from_telemetry(cohort, prereg, telem)
        finally:
            if mod.ANAL_PATH.exists():
                mod.ANAL_PATH.unlink()
            mod.ANAL_PATH = orig_anal_path

        self.assertEqual(
            replayed["stage_ab_play_level_decomposition"],
            saved["stage_ab_play_level_decomposition"],
        )
        self.assertEqual(
            replayed["preregistered_paired_contrasts_N16"],
            saved["preregistered_paired_contrasts_N16"],
        )
        self.assertEqual(
            replayed["mam02_deployable_hw_only_frontier"]["point_global_frontier"],
            saved["mam02_deployable_hw_only_frontier"]["point_global_frontier"],
        )
        self.assertEqual(
            replayed["mam02_deployable_hw_only_frontier"]["certified_global_frontier"],
            saved["mam02_deployable_hw_only_frontier"]["certified_global_frontier"],
        )
        det_keys = (
            "n_quads",
            "deployable_evidence",
            "stage_a_play_rate",
            "stage_b_play_rate",
            "stage_c_play_verified",
            "stage_c_naive_flip_orig",
            "stage_c_rewrite_invariance",
            "stage_d_evid_flip_orig",
            "stage_d_evid_flip_rew",
            "stage_d_final_joint",
            "false_consistency",
            "mean_inference_tokens_per_quad",
            "mean_npu_wall_s_per_quad",
            "quad_failure_stage_counts",
        )
        for arm, sv in saved["arms_summary_16_fresh_quads"].items():
            rv = replayed["arms_summary_16_fresh_quads"][arm]
            for k in det_keys:
                self.assertEqual(rv[k], sv[k], f"Replay mismatch on {arm}.{k}")

    def test_08_sha256sums_manifest_integrity(self) -> None:
        manifest_path = EXP_DIR / "SHA256SUMS.txt"
        self.assertTrue(manifest_path.is_file(), "Missing SHA256SUMS.txt")
        lines = [ln.strip() for ln in manifest_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertGreaterEqual(len(lines), 15)
        for ln in lines:
            digest, rel = ln.split("  ", 1)
            target = EXP_DIR / rel
            self.assertTrue(target.is_file(), f"Missing file in manifest: {rel}")
            self.assertEqual(hashlib.sha256(target.read_bytes()).hexdigest(), digest, f"SHA-256 mismatch: {rel}")


if __name__ == "__main__":
    unittest.main()
