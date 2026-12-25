#!/usr/bin/env python3
"""Comprehensive Unittest Suite for BLC-20 — Anti-Goodhart 3D Stagecraft, Paired Twins & CB22/EvalMath Export."""
from __future__ import annotations

import hashlib
import inspect
import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mechinterp.bpd.experiments.blc17.stagecraft_renderer import audit_narrative_zero_leakage
from mechinterp.bpd.experiments.blc18.stagecraft_pipeline import resolve_exact_on_extracted
from mechinterp.bpd.experiments.blc20.mam02_frontier import verify_mam02_rational_witness
from mechinterp.bpd.experiments.blc20.stagecraft_anti_goodhart import (
    NESTED_REGIMES,
    generate_counterfactual_twin_pair,
    render_nested_twin,
)
from mechinterp.bpd.experiments.blc20.stagecraft_nested_extractors import (
    evaluate_goodhart_feasibility_gate,
    extract_frozen_blc18_evidence,
    extract_frozen_blc19_comp_full,
    extract_goodhart_overconstrain,
    extract_nested_discourse_ref,
    score_extraction_with_negatives,
)

BLC20_DIR = Path(__file__).resolve().parent
BLC17_SEALED = BLC20_DIR.parent / "blc17" / "receipts" / "lattice_benchmark" / "sealed_cohort_manifest.json"


class TestBLC20AntiGoodhart(unittest.TestCase):
    def test_signatures_clean_and_goodhart_gate_disqualifies_yes_bias(self) -> None:
        forbidden = {"canonical_world", "world", "oracle_cert", "cert", "solutions", "x_star"}
        for fn in (extract_frozen_blc18_evidence, extract_frozen_blc19_comp_full, extract_goodhart_overconstrain, extract_nested_discourse_ref):
            self.assertEqual(set(inspect.signature(fn).parameters.keys()) & forbidden, set())
        g_bad = evaluate_goodhart_feasibility_gate(mean_neg_specificity=0.042, mean_pos_recall=0.979, auroc=0.435)
        self.assertFalse(g_bad["feasible_anti_goodhart"])
        self.assertTrue(g_bad["goodhart_flagged"])
        g_ok = evaluate_goodhart_feasibility_gate(mean_neg_specificity=0.95, mean_pos_recall=0.95, auroc=0.96)
        self.assertTrue(g_ok["feasible_anti_goodhart"])
        self.assertFalse(g_ok["goodhart_flagged"])

    def test_paired_twins_break_frozen_blc19_and_goodhart_overconstrain(self) -> None:
        for idx, nr in enumerate(NESTED_REGIMES):
            twin = generate_counterfactual_twin_pair(4, 4, 3, 2, dep_distance="D1_local", seed=62001 + idx * 17, twin_id=f"ut20_{nr[:2]}")
            ren = render_nested_twin(twin, nested_regime=nr, seed=62050 + idx)
            self.assertEqual(audit_narrative_zero_leakage(ren["sat_text"]), [])
            self.assertEqual(audit_narrative_zero_leakage(ren["unsat_text"]), [])

            # Frozen BLC-19 comp_full gets 0% paired flip across ALL N1-N4!
            rs19 = resolve_exact_on_extracted(extract_frozen_blc19_comp_full(ren["sat_text"]))
            ru19 = resolve_exact_on_extracted(extract_frozen_blc19_comp_full(ren["unsat_text"]))
            self.assertFalse(rs19["status"] == "SAT" and ru19["status"] == "UNSAT", f"frozen_blc19 flipped {nr}!")

            # Goodhart over-constrainer gets 0% paired flip & 0% neg_specificity!
            eg_s = extract_goodhart_overconstrain(ren["sat_text"])
            sc_s = score_extraction_with_negatives(eg_s, twin["w_sat"], ren["sat_negative_constraints"], ren["sat_text"])
            self.assertEqual(sc_s["anti_goodhart_stage1"]["neg_specificity"], 0.0)

            # Nested discourse ref solves N1-N3 cleanly, and stays strictly blind (ABSTAIN) on N4!
            en_s = extract_nested_discourse_ref(ren["sat_text"])
            en_u = extract_nested_discourse_ref(ren["unsat_text"])
            if nr == "N4_independent_prose":
                self.assertEqual(resolve_exact_on_extracted(en_s)["status"], "ABSTAIN")
                self.assertEqual(resolve_exact_on_extracted(en_u)["status"], "ABSTAIN")
            else:
                self.assertEqual(resolve_exact_on_extracted(en_s)["status"], "SAT")
                self.assertEqual(resolve_exact_on_extracted(en_u)["status"], "UNSAT")


class TestBLC20ReceiptsAndHandoff(unittest.TestCase):
    def test_evalmath_unmodified_and_sealed_reserve_untouched(self) -> None:
        raw = (BLC20_DIR / "evalmath_preflight.py").read_bytes()
        self.assertEqual(hashlib.sha1(f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest(), "bc45006d675378ab963aae42dd3270939e25e150")
        sealed = json.loads(BLC17_SEALED.read_text(encoding="utf-8"))
        self.assertFalse(sealed["evaluated"])
        self.assertEqual(len(sealed["records"]), 72)

    def test_e2e_cb22_handoff_and_dual_npu_receipts(self) -> None:
        self.assertTrue(verify_mam02_rational_witness()["exact_rational_witness_verified"])
        qual = json.loads((BLC20_DIR / "receipts" / "qualification" / "blc20_qualification_receipt.json").read_text(encoding="utf-8"))
        self.assertTrue(qual["all_checks_passed"])

        handoff = json.loads((BLC20_DIR / "receipts" / "e2e_eval" / "cb22_evalmath_handoff.json").read_text(encoding="utf-8"))
        self.assertEqual(handoff["schema_version"], "stagecraft.cb22_evalmath_handoff.v1")
        self.assertFalse(handoff["sealed_reserve_status"]["evaluated"])
        n1_n3 = handoff["scorecards_3d"]["structured_nested_N1_N3_384_pairs"]
        self.assertTrue(n1_n3["goodhart_overconstrain_exact"]["dim1_semantic_extraction_fidelity"]["goodhart_gate"]["goodhart_flagged"])
        self.assertEqual(n1_n3["goodhart_overconstrain_exact"]["dim2_verified_solution_fidelity"]["paired_counterfactual_flip_acc"], 0.0)
        self.assertEqual(n1_n3["frozen_blc19_comp_full_exact"]["dim2_verified_solution_fidelity"]["paired_counterfactual_flip_acc"], 0.0)
        self.assertEqual(n1_n3["nested_ref_plus_exact"]["dim2_verified_solution_fidelity"]["paired_counterfactual_flip_acc"], 1.0)
        self.assertIn("goodhart_overconstrain_exact", handoff["mam02_3d_frontiers"]["narrative_only_N1_N3_amort_Q64"]["disqualified_goodhart_or_collapsed"])

        for k, run in handoff["evalmath_preflight_runs"].items():
            self.assertTrue(run["discrete_sham_ceiling_resolved"])
            self.assertLess(run["upper_sham_quantile"], 1.0)
            self.assertFalse(run["confirmation_authorized"])

        npu_path = BLC20_DIR / "receipts" / "npu_anti_goodhart" / "blc20_npu_dual_twins_summary.json"
        self.assertTrue(npu_path.exists(), "Live dual-model XDNA2 NPU receipt missing!")
        npu = json.loads(npu_path.read_text(encoding="utf-8"))
        self.assertEqual(npu["hardware"]["discrete_gpu_vram_mib"], 0)
        self.assertTrue(npu["sealed_reserve_untouched"])
        self.assertIn("dory_1.0_4b", npu["models"])
        self.assertIn("nanbeige_4.2_3b", npu["models"])

    def test_sha256sums_manifest_matches_working_tree(self) -> None:
        manifest = BLC20_DIR / "SHA256SUMS.txt"
        self.assertTrue(manifest.exists())
        lines = [ln.strip() for ln in manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertGreaterEqual(len(lines), 15)
        for ln in lines:
            digest, rel = ln.split("  ", 1)
            target = BLC20_DIR / rel
            self.assertTrue(target.exists())
            self.assertEqual(hashlib.sha256(target.read_bytes()).hexdigest(), digest)


if __name__ == "__main__":
    unittest.main()
