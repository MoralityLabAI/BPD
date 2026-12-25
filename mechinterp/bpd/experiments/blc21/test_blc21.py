#!/usr/bin/env python3
"""BLC-21 End-to-End Verification & Receipt Integrity Unit Tests."""
from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mechinterp.bpd.experiments.blc18.stagecraft_pipeline import resolve_exact_on_extracted
from mechinterp.bpd.experiments.blc20.stagecraft_anti_goodhart import (
    NESTED_REGIMES,
    generate_counterfactual_twin_pair,
)
from mechinterp.bpd.experiments.blc21.stagecraft_quad_extractors import (
    extract_nested_evidence_ref,
    extract_ungrounded_no_void_evidence,
    extract_unstable_rewrite_sensitive,
    grade_quad_stage3,
)
from mechinterp.bpd.experiments.blc21.stagecraft_quad_plays import render_quad_play

BLC21_DIR = Path(__file__).resolve().parent
BLC17_SEALED = BLC21_DIR.parent / "blc17" / "receipts" / "lattice_benchmark" / "sealed_cohort_manifest.json"


class TestBLC21(unittest.TestCase):
    def test_evalmath_preflight_blob_unmodified(self) -> None:
        raw = (BLC21_DIR / "evalmath_preflight.py").read_bytes()
        blob = hashlib.sha1(f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest()
        self.assertEqual(blob, "bc45006d675378ab963aae42dd3270939e25e150")

    def test_blc17_sealed_reserve_untouched(self) -> None:
        sealed = json.loads(BLC17_SEALED.read_text(encoding="utf-8"))
        self.assertIs(sealed.get("evaluated"), False)
        self.assertEqual(len(sealed["records"]), 72)

    def test_counterexamples_live_execution(self) -> None:
        """Executable check of CE-21.1 (ungrounded), CE-21.2 (rewrite-sensitive), and N4 abstention."""
        def _ex(csp, _seed):
            return resolve_exact_on_extracted(csp)

        for idx, nr in enumerate(NESTED_REGIMES):
            twin = generate_counterfactual_twin_pair(4, 4, 3, 2, dep_distance="D2_medium", seed=7700 + idx * 97, twin_id=f"ut21_{nr[:2]}")
            quad = render_quad_play(twin, nested_regime=nr, style="elizabethan", seed=7800 + idx)
            g_ref = grade_quad_stage3(twin, quad, ext_fn=extract_nested_evidence_ref, resolve_fn=_ex, seed=7900 + idx)
            g_ung = grade_quad_stage3(twin, quad, ext_fn=extract_ungrounded_no_void_evidence, resolve_fn=_ex, seed=7900 + idx)
            g_uns = grade_quad_stage3(twin, quad, ext_fn=extract_unstable_rewrite_sensitive, resolve_fn=_ex, seed=7900 + idx)
            if nr == "N4_independent_prose":
                self.assertEqual(g_ref["joint_evid_flip_and_invariance"], 0.0)
                self.assertEqual(g_ref["abstained"], 1.0)
            else:
                self.assertEqual(g_ref["joint_evid_flip_and_invariance"], 1.0)
                self.assertEqual(g_ref["rewrite_invariance"], 1.0)
                # CE-21.1: Naive flip passes, dual-side evidence check catches it!
                self.assertEqual(g_ung["naive_paired_flip_orig"], 1.0)
                self.assertEqual(g_ung["evidence_checked_directed_flip_orig"], 0.0)
                self.assertEqual(g_ung["joint_evid_flip_and_invariance"], 0.0)
                # CE-21.2: Single-shot evidence flip passes, rewrite invariance catches it!
                self.assertEqual(g_uns["evidence_checked_directed_flip_orig"], 1.0)
                self.assertEqual(g_uns["evidence_checked_directed_flip_rew"], 0.0)
                self.assertEqual(g_uns["rewrite_invariance"], 0.0)
                self.assertEqual(g_uns["joint_evid_flip_and_invariance"], 0.0)

    def test_qualification_receipt_passed(self) -> None:
        rec = json.loads((BLC21_DIR / "receipts" / "qualification" / "blc21_qualification_receipt.json").read_text(encoding="utf-8"))
        self.assertTrue(rec["all_checks_passed"])
        self.assertTrue(rec["authorship_independence_audit"]["independence_criteria_passed"])
        self.assertEqual(rec["authorship_independence_audit"]["structural_template_marker_jaccard"]["N1_N3_vs_N4_author_A"], 0.0)
        self.assertEqual(rec["authorship_independence_audit"]["structural_template_marker_jaccard"]["N1_N3_vs_N4_author_B"], 0.0)

    def test_e2e_summary_and_cb22_handoff_v2(self) -> None:
        summ = json.loads((BLC21_DIR / "receipts" / "e2e_eval" / "blc21_e2e_summary.json").read_text(encoding="utf-8"))
        ho = json.loads((BLC21_DIR / "receipts" / "e2e_eval" / "cb22_evalmath_handoff_v2.json").read_text(encoding="utf-8"))
        self.assertEqual(ho["schema_version"], "stagecraft.cb22_evalmath_handoff.v2")
        self.assertTrue(summ["sealed_reserve_untouched"])
        self.assertEqual(summ["cohort_counts"]["eval_roots"], 64)
        self.assertEqual(summ["cohort_counts"]["eval_quads"], 512)
        self.assertEqual(summ["cohort_counts"]["eval_plays"], 2048)
        self.assertEqual(summ["cohort_counts"]["overlap_with_blc17_sealed_72"], 0)
        self.assertTrue(summ["authorship_independence_audit_64roots"]["independence_criteria_passed"])
        self.assertEqual(summ["authorship_independence_audit_64roots"]["entity_scrubbed_ngram_jaccard"]["N4_author_A_vs_N4_author_B"]["4gram"], 0.0)

        n13 = summ["scorecards_v2"]["structured_nested_N1_N3_384_quads"]
        self.assertEqual(n13["nested_evid_ref_plus_exact"]["dim2_directed_flip_and_rewrite_invariance"]["joint_evid_flip_and_invariance"], 1.0)
        self.assertEqual(n13["ungrounded_no_void_evid_exact"]["dim2_directed_flip_and_rewrite_invariance"]["naive_paired_flip_orig"], 1.0)
        self.assertEqual(n13["ungrounded_no_void_evid_exact"]["dim2_directed_flip_and_rewrite_invariance"]["joint_evid_flip_and_invariance"], 0.0)
        self.assertEqual(n13["unstable_rewrite_sens_exact"]["dim2_directed_flip_and_rewrite_invariance"]["evidence_checked_directed_flip_orig"], 1.0)
        self.assertEqual(n13["unstable_rewrite_sens_exact"]["dim2_directed_flip_and_rewrite_invariance"]["joint_evid_flip_and_invariance"], 0.0)
        self.assertTrue(n13["goodhart_overconstrain_exact"]["dim1_semantic_extraction_and_dual_evidence"]["goodhart_gate"]["goodhart_flagged"])

        # N4 genuinely unresolved for deterministic parsers
        n4 = summ["scorecards_v2"]["independent_prose_N4_128_quads"]
        self.assertEqual(n4["nested_evid_ref_plus_exact"]["dim2_directed_flip_and_rewrite_invariance"]["joint_evid_flip_and_invariance"], 0.0)
        self.assertEqual(n4["nested_evid_ref_plus_exact"]["dim2_directed_flip_and_rewrite_invariance"]["abstention_rate"], 1.0)
        self.assertEqual(n4["ORACLE_CTRL_exact"]["dim2_directed_flip_and_rewrite_invariance"]["joint_evid_flip_and_invariance"], 1.0)

        # EvalMath preflight checks
        em = summ["evalmath_continuous_root_preflight"]
        self.assertEqual(em["nested_ref_vs_ungrounded_N1_N3__shuffled_sham"]["statistical_gate"], "READY_FOR_REVIEW")
        self.assertEqual(em["nested_ref_vs_unstable_N1_N3__shuffled_sham"]["statistical_gate"], "READY_FOR_REVIEW")

    def test_npu_dual_quads_receipt(self) -> None:
        npu = json.loads((BLC21_DIR / "receipts" / "npu_invariance" / "blc21_npu_dual_quads_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(npu["hardware"]["discrete_gpu_vram_mib"], 0)
        self.assertTrue(npu["sealed_reserve_untouched"])
        dory = npu["models"]["dory_1.0_4b"]
        nan = npu["models"]["nanbeige_4.2_3b"]
        self.assertTrue(dory["anti_goodhart_gate"]["goodhart_flagged"])
        self.assertEqual(dory["binary_joint_flip_and_invariance_acc"], 0.0)
        self.assertEqual(nan["binary_joint_flip_and_invariance_acc"], 0.0)
        self.assertLess(nan["mean_invariance_M_SNR"], 0.0)
        self.assertGreater(nan["mean_rewrite_prob_drift_abs"], nan["mean_delta_p_flip"])

    def test_sha256sums_manifest_matches_disk(self) -> None:
        sums_path = BLC21_DIR / "SHA256SUMS.txt"
        self.assertTrue(sums_path.exists())
        lines = [ln.strip() for ln in sums_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertGreaterEqual(len(lines), 15)
        for ln in lines:
            expected_hex, rel = ln.split("  ", 1)
            actual = hashlib.sha256((BLC21_DIR / rel).read_bytes()).hexdigest()
            self.assertEqual(actual, expected_hex, f"SHA-256 mismatch for {rel}")


if __name__ == "__main__":
    unittest.main()
