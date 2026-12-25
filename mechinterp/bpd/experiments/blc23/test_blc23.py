#!/usr/bin/env python3
"""End-to-end verification tests for BLC-23 (Grounded Extraction Before Recurrence)."""
from __future__ import annotations

import hashlib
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
COHORT_PATH = EXP_DIR / "receipts" / "cohort" / "blc23_heldout_cohort_16quads.json"
AUDIT_PATH = EXP_DIR / "receipts" / "cpu_audit" / "blc23_cpu_replay_and_fixture_audit.json"
PREREG_PATH = EXP_DIR / "receipts" / "preregistration" / "blc23_preregistration_manifest.json"
TELEM_PATH = EXP_DIR / "receipts" / "prospective_npu" / "blc23_nanbeige_2loop_telemetry.json"
PARTIAL_PATH = EXP_DIR / "receipts" / "prospective_npu" / "blc23_nanbeige_2loop_telemetry.partial.json"
ANAL_PATH = EXP_DIR / "receipts" / "analysis" / "blc23_failure_decomp_and_frontier.json"


def _git_blob_sha1(path: Path) -> str:
    raw = path.read_bytes()
    return hashlib.sha1(f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest()


class TestBLC23(unittest.TestCase):
    def test_01_evalmath_preflight_and_blc17_reserve_intact(self) -> None:
        self.assertEqual(_git_blob_sha1(EXP_DIR / "evalmath_preflight.py"), EXPECTED_PREFLIGHT_BLOB_SHA1)
        sealed = json.loads(BLC17_SEALED.read_text(encoding="utf-8"))
        self.assertIs(sealed.get("evaluated"), False)
        self.assertEqual(len(sealed["records"]), 72)

    def test_02_cpu_fixture_audit_and_adversarial_semantic_validator(self) -> None:
        audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
        self.assertEqual(audit["schema"], "blc23.cpu_replay_and_fixture_audit.v1")
        self.assertEqual(audit["sealed_reserve_checks"]["prospective_overlap_with_blc17_reserve"], 0)
        self.assertTrue(audit["sealed_reserve_checks"]["evalmath_preflight_unmodified"])
        self.assertEqual(audit["prior_deterministic_parser_audit"]["abstention_rate"], 1.0)
        self.assertEqual(audit["prior_deterministic_parser_audit"]["transfer_rate"], 0.0)

        adv = audit["semantic_validator_adversarial_audit"]
        self.assertEqual(adv["CTRL_valid_semantic_span"]["stage_a_verbatim_rate"], 1.0)
        self.assertEqual(adv["CTRL_valid_semantic_span"]["stage_b_semantic_pass_rate"], 1.0)
        self.assertEqual(adv["ADV_verbatim_act1_boilerplate"]["stage_a_verbatim_rate"], 1.0)
        self.assertEqual(adv["ADV_verbatim_act1_boilerplate"]["stage_b_semantic_pass_rate"], 0.0)
        self.assertEqual(adv["ADV_verbatim_decoy_span"]["stage_a_verbatim_rate"], 1.0)
        self.assertEqual(adv["ADV_verbatim_decoy_span"]["stage_b_semantic_pass_rate"], 0.0)
        self.assertEqual(adv["ADV_self_contradictory_span"]["stage_a_verbatim_rate"], 1.0)
        self.assertEqual(adv["ADV_self_contradictory_span"]["stage_b_semantic_pass_rate"], 0.0)
        self.assertEqual(adv["ADV_self_contradictory_span"]["self_contradiction_catch_rate"], 1.0)
        self.assertEqual(adv["ADV_ellipsis_splice"]["stage_a_verbatim_rate"], 0.0)
        self.assertEqual(adv["ADV_ellipsis_splice"]["stage_b_semantic_pass_rate"], 0.0)

    def test_03_preregistration_and_frozen_cohort_integrity(self) -> None:
        prereg = json.loads(PREREG_PATH.read_text(encoding="utf-8"))
        self.assertEqual(prereg["status"], "FROZEN_BEFORE_PROSPECTIVE_NPU_EXECUTION")
        self.assertEqual(prereg["frozen_model_under_test"]["n_loops_frozen"], 2)
        self.assertFalse(prereg["cost_accounting_discipline_mech03"]["modeled_human_review_time_used"])
        self.assertTrue(prereg["cost_accounting_discipline_mech03"]["replay_only_supported"])

        cohort_sha = hashlib.sha256(COHORT_PATH.read_bytes()).hexdigest()
        self.assertEqual(cohort_sha, prereg["frozen_prospective_cohort"]["cohort_sha256"])

        for key in ("dev64_exact_vs_blc__shuffled_sham", "dev64_blc_vs_eqrr__blc_seed_sham"):
            cal = prereg["evalmath_pre_execution_dev64_calibration"][key]
            self.assertFalse(cal["confirmation_authorized"])
            self.assertEqual(cal["statistical_gate"], "BLOCKED")

    def test_04_prospective_telemetry_and_analysis_receipts(self) -> None:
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
        self.assertEqual(len(telem["W1_fixed_prob_workflow"]), 64)
        self.assertEqual(len(telem["W2_single_shot_json"]), 64)
        self.assertEqual(len(telem["W3_grounded_decomposed"]), 64)

        self.assertEqual(anal["telemetry_sha256"], telem["telemetry_sha256"])
        self.assertEqual(anal["preregistration_sha256"], prereg["preregistration_sha256"])
        self.assertTrue(anal["sealed_reserve_untouched"])
        self.assertTrue(anal["historical_blc22_panel_preserved"])
        self.assertTrue(anal["mam02_deployable_hw_only_frontier"]["oracle_excluded_from_deployable_frontier"])
        for arm in anal["mam02_deployable_hw_only_frontier"]["candidates"]:
            self.assertFalse(arm.startswith("ORACLE_CEILING"), f"Oracle leaked into deployable frontier: {arm}")

    def test_05_deterministic_cpu_replay_parity(self) -> None:
        from mechinterp.bpd.experiments.blc23 import run_blc23_prospective_npu as mod

        cohort = json.loads(COHORT_PATH.read_text(encoding="utf-8"))
        prereg = json.loads(PREREG_PATH.read_text(encoding="utf-8"))
        telem = json.loads(TELEM_PATH.read_text(encoding="utf-8"))
        saved = json.loads(ANAL_PATH.read_text(encoding="utf-8"))

        # Run deterministic CPU replay without overwriting saved ANAL_PATH on disk
        orig_anal_path = mod.ANAL_PATH
        try:
            mod.ANAL_PATH = EXP_DIR / "receipts" / "analysis" / "_tmp_replay_verify.json"
            replayed = mod.analyze_from_telemetry(cohort, prereg, telem)
        finally:
            if mod.ANAL_PATH.exists():
                mod.ANAL_PATH.unlink()
            mod.ANAL_PATH = orig_anal_path

        self.assertEqual(replayed["w1_fixed_prob_blc21_metrics"], saved["w1_fixed_prob_blc21_metrics"])
        self.assertEqual(
            replayed["stage_ab_play_level_failure_decomposition"],
            saved["stage_ab_play_level_failure_decomposition"],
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
            "stage_a_play_verbatim_rate",
            "stage_b_play_semantic_rate",
            "stage_c_play_solver_verified",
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
        for arm, sv in saved["arms_summary_16_prospective_quads"].items():
            rv = replayed["arms_summary_16_prospective_quads"][arm]
            for k in det_keys:
                self.assertEqual(rv[k], sv[k], f"Replay mismatch on {arm}.{k}")

    def test_06_sha256sums_manifest_integrity(self) -> None:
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
