#!/usr/bin/env python3
"""BLC-22 Receipt Integrity, Provenance & Frozen-Contract Verification Unit Tests."""
from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mechinterp.bpd.experiments.blc21.stagecraft_quad_extractors import extract_nested_evidence_ref

BLC22_DIR = Path(__file__).resolve().parent
BLC17_SEALED = BLC22_DIR.parent / "blc17" / "receipts" / "lattice_benchmark" / "sealed_cohort_manifest.json"


class TestBLC22(unittest.TestCase):
    def test_evalmath_preflight_blob_unmodified(self) -> None:
        raw = (BLC22_DIR / "evalmath_preflight.py").read_bytes()
        blob = hashlib.sha1(f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest()
        self.assertEqual(blob, "bc45006d675378ab963aae42dd3270939e25e150")

    def test_blc17_sealed_reserve_untouched(self) -> None:
        sealed = json.loads(BLC17_SEALED.read_text(encoding="utf-8"))
        self.assertIs(sealed.get("evaluated"), False)
        self.assertEqual(len(sealed["records"]), 72)

    def test_independent_corpus_semantic_audit_and_zero_parser_transfer(self) -> None:
        corp = json.loads((BLC22_DIR / "receipts" / "indep_corpus" / "blc22_independent_narrative_corpus.json").read_text(encoding="utf-8"))
        self.assertTrue(corp["sealed_reserve_untouched"])
        self.assertEqual(corp["overlap_with_blc17_sealed_72"], 0)
        self.assertEqual(corp["n_quads"], 12)
        self.assertEqual(corp["n_plays"], 48)
        self.assertEqual(corp["model_draft_semantic_audit_summary"]["passed_count"], 12)
        self.assertEqual(corp["model_draft_semantic_audit_summary"]["pass_rate"], 1.0)
        ling = corp["linguistic_separation_audit"]
        self.assertEqual(ling["entity_scrubbed_4gram_jaccard"]["N1_N3_vs_N4_dialogue"], 0.0)
        self.assertEqual(ling["entity_scrubbed_4gram_jaccard"]["N1_N3_vs_N4_tribunal"], 0.0)
        self.assertEqual(ling["entity_scrubbed_4gram_jaccard"]["N1_N3_vs_N5_dory"], 0.0)
        self.assertEqual(ling["entity_scrubbed_4gram_jaccard"]["N1_N3_vs_N5_nanbeige"], 0.0)
        self.assertEqual(ling["frozen_blc21_nested_evid_ref_abstention"]["N4_dialogue_vs_tribunal"], 1.0)
        self.assertEqual(ling["frozen_blc21_nested_evid_ref_abstention"]["N5_model_drafted"], 1.0)

        # Live re-check of frozen BLC-21 deterministic parser abstention on N4/N5
        for q in corp["quads"]:
            if q["family"] != "structured_N1_N3":
                for vk in ("orig", "rewrite"):
                    for sk in ("sat_passage", "unsat_passage"):
                        ext = extract_nested_evidence_ref(q[vk][sk])
                        self.assertFalse(ext["parse_complete"])

    def test_six_model_npu_panel_receipt(self) -> None:
        pan = json.loads((BLC22_DIR / "receipts" / "model_panel" / "blc22_six_model_npu_quad_panel.json").read_text(encoding="utf-8"))
        self.assertEqual(pan["hardware"]["discrete_gpu_vram_mib"], 0)
        self.assertEqual(pan["hardware"]["training_steps"], 0)
        self.assertTrue(pan["sealed_reserve_untouched"])
        expected_models = {"qwen35_0.8b_q0", "aleph_a_1b", "hrm_text_1b", "nanbeige_4.2_3b", "dory_1.0_4b", "huginn_0125"}
        self.assertEqual(set(pan["models"].keys()), expected_models)
        # Cross-model N5 flags accurately reflect drafters
        for mk in ("qwen35_0.8b_q0", "aleph_a_1b", "hrm_text_1b", "huginn_0125"):
            self.assertTrue(pan["models"][mk]["strictly_cross_model_on_N5"])
        for mk in ("dory_1.0_4b", "nanbeige_4.2_3b"):
            self.assertFalse(pan["models"][mk]["strictly_cross_model_on_N5"])
        # Key empirical checks
        nan = pan["models"]["nanbeige_4.2_3b"]
        self.assertGreater(nan["overall_all_12_quads"]["binary_joint_flip_and_invariance_acc"], 0.0)
        self.assertGreater(nan["by_family"]["indep_human_cross_genre"]["mean_invariance_M_SNR"], 0.25)
        self.assertLess(nan["by_family"]["structured_N1_N3"]["mean_invariance_M_SNR"], 0.0)
        hrm = pan["models"]["hrm_text_1b"]
        self.assertGreater(hrm["overall_all_12_quads"]["auroc"], 0.80)
        self.assertEqual(hrm["overall_all_12_quads"]["neg_specificity"], 0.0)
        self.assertTrue(hrm["overall_all_12_quads"]["anti_goodhart_gate"]["goodhart_flagged"])

    def test_ablations_receipt(self) -> None:
        abl = json.loads((BLC22_DIR / "receipts" / "ablations" / "blc22_recurrence_and_extraction_ablations.json").read_text(encoding="utf-8"))
        self.assertEqual(abl["hardware"]["discrete_gpu_vram_mib"], 0)
        self.assertTrue(abl["sealed_reserve_untouched"])
        self.assertEqual(set(abl["part_a_loop_depth_sweep"].keys()), {"aleph_a_1b", "nanbeige_4.2_3b", "dory_1.0_4b", "huginn_0125"})
        self.assertEqual(set(abl["part_a_loop_depth_sweep"]["huginn_0125"].keys()), {"loops_2", "loops_4", "loops_8", "loops_16"})
        gen = abl["part_b_generative_dual_side_extraction"]
        self.assertEqual(gen["dory_1.0_4b"]["quad_joint_evid_flip_and_invariance_acc"], 0.0)
        self.assertEqual(gen["nanbeige_4.2_3b"]["json_valid_rate"], 1.0)
        self.assertEqual(gen["nanbeige_4.2_3b"]["quad_rewrite_invariance_acc"], 1.0)
        self.assertGreater(gen["nanbeige_4.2_3b"]["quad_joint_evid_flip_and_invariance_acc"], 0.0)

    def test_sha256sums_manifest_matches_disk(self) -> None:
        sums_path = BLC22_DIR / "SHA256SUMS.txt"
        self.assertTrue(sums_path.exists())
        lines = [ln.strip() for ln in sums_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertGreaterEqual(len(lines), 12)
        for ln in lines:
            expected_hex, rel = ln.split("  ", 1)
            actual = hashlib.sha256((BLC22_DIR / rel).read_bytes()).hexdigest()
            self.assertEqual(actual, expected_hex, f"SHA-256 mismatch for {rel}")


if __name__ == "__main__":
    unittest.main()
