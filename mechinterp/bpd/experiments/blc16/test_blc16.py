#!/usr/bin/env python3
"""BLC-16 Verification Test Suite: Theorems, Counterexamples, MAM-02, Receipts & Hygiene."""
from __future__ import annotations

import hashlib
import inspect
import json
import unittest
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent

from mechinterp.bpd.experiments.blc16.generate_manifest import iter_tracked_files, scan_hygiene
from mechinterp.bpd.experiments.blc16.mam02_frontier import verify_mam02_rational_witness
from mechinterp.bpd.experiments.blc16.run_synthetic_complementarity_suite import (
    _check_graph3c_exact,
    _check_latin6_exact,
    _check_sudoku4_exact,
)


EXPECTED_PREFLIGHT_BLOB_SHA1 = "bc45006d675378ab963aae42dd3270939e25e150"
EXPECTED_EBR_SUDOKU_SHA256 = "541e57489d8239e36f4124ab63e6ce1ca73322d352e64e8b507f35a83016bd7a"
EXPECTED_EBR_GC10_SHA256 = "700ecf9f8ba974050e01716642c746a21b3c62f5c1790f9520d99f7a87de7d6f"


class TestBLC16Deliverables(unittest.TestCase):
    def test_pinned_evalmath_preflight_blob_sha1(self) -> None:
        raw = (THIS_DIR / "evalmath_preflight.py").read_bytes()
        header = f"blob {len(raw)}\0".encode("ascii")
        blob_sha1 = hashlib.sha1(header + raw).hexdigest()
        self.assertEqual(blob_sha1, EXPECTED_PREFLIGHT_BLOB_SHA1)

    def test_mam02_exact_rational_witness(self) -> None:
        res = verify_mam02_rational_witness()
        self.assertTrue(res["exact_rational_witness_verified"])
        self.assertTrue(res["A_locally_maximal_in_N_A"])
        self.assertTrue(res["D_dominates_A_globally"])
        self.assertTrue(res["D_dominates_B_locally"])

    def test_counterexamples_verified_receipt(self) -> None:
        ce = json.loads((THIS_DIR / "receipts" / "counterexamples_verified.json").read_text(encoding="utf-8"))
        self.assertTrue(ce["all_assertions_passed"])
        ce_a = ce["ce16a_monotonic_descent_false_consistency"]
        self.assertTrue(ce_a["strictly_monotonic_energy_descent"])
        self.assertTrue(ce_a["false_consistency_persists_all_steps"])
        self.assertLess(ce_a["gtan_end"], 1e-6)
        self.assertEqual(ce_a["v_c_end"], 0.0)
        self.assertEqual(ce_a["exact_end"], 0.0)
        ce_b = ce["ce16b_energy_inversion"]
        self.assertTrue(ce_b["best_of_2_lowest_energy_picks_wrong"])
        self.assertTrue(ce_b["exact_symbolic_verifier_picks_correct"])
        self.assertLess(ce_b["separation_gap_gamma"], 0.0)
        ce_c = ce["ce16c_instance_offset_nonidentifiability"]
        self.assertTrue(ce_c["gradients_unchanged"])
        self.assertTrue(ce_c["wrong_puzzle_has_lower_energy_than_solved_puzzle"])
        ce_d = ce["ce16d_violating_attractor_refuted_by_blc15"]
        self.assertTrue(ce_d["blc15_refutes_without_gold_labels"])
        self.assertEqual(ce_d["blc15_v_c"], 1.0)
        th2 = ce["theorem2_valid_progress_certificate"]
        self.assertTrue(th2["bound_satisfied"])
        self.assertLessEqual(th2["actual_entry_step"], th2["theorem2_t_star_upper_bound"])

    def test_gold_free_exact_verifier_signatures(self) -> None:
        for fn in (_check_sudoku4_exact, _check_latin6_exact, _check_graph3c_exact):
            params = list(inspect.signature(fn).parameters.keys())
            for forbidden in ("gold", "solution", "answer", "target", "label", "y"):
                self.assertNotIn(forbidden, [p.lower() for p in params])

    def test_published_ebr_vs_trm_receipt_invariants(self) -> None:
        pub = json.loads(
            (THIS_DIR / "receipts" / "published_ebr_vs_trm" / "published_ebr_vs_trm_summary.json").read_text(encoding="utf-8")
        )
        self.assertFalse(pub["confirmation_authorized"])
        self.assertEqual(pub["environment"]["device"], "cpu")
        self.assertEqual(pub["environment"]["gpu_vram_mib"], 0)
        self.assertEqual(pub["environment"]["ebr_repo_commit"], "5036bda850a3db12f0db381935d1a4cbbfda9c30")

        s9 = pub["sudoku9_audit"]
        self.assertTrue(s9["roster_summary"]["full_automorphism_disjoint_verified"])
        self.assertTrue(s9["roster_summary"]["exact_unique_solution_verified"])
        self.assertEqual(s9["roster_summary"]["n_dev"], 48)
        self.assertEqual(s9["roster_summary"]["n_eval"], 72)
        self.assertEqual(s9["ebr_checkpoint"]["file_sha256"], EXPECTED_EBR_SUDOKU_SHA256)
        self.assertTrue(s9["ebr_checkpoint"]["weights_strictly_frozen"])
        for tag in ("gaoxin492", "yagizdevre"):
            self.assertTrue(s9["trm_checkpoints"][tag]["weights_strictly_frozen"])
        self.assertFalse(s9["diagnostic_complementarity"]["refit_on_eval"])
        for ev in s9["diagnostic_complementarity"]["evalmath"].values():
            self.assertFalse(ev["confirmation_authorized"])
            self.assertEqual(ev["statistical_gate"], "BLOCKED")

        gc = pub["graph_coloring_10_audit"]
        self.assertEqual(gc["n_graphs"], 64)
        self.assertEqual(gc["checkpoint"]["file_sha256"], EXPECTED_EBR_GC10_SHA256)
        self.assertTrue(gc["checkpoint"]["weights_strictly_frozen"])

    def test_synthetic_complementarity_receipt_invariants(self) -> None:
        syn = json.loads(
            (THIS_DIR / "receipts" / "synthetic_complementarity" / "synthetic_complementarity_summary.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertFalse(syn["confirmation_authorized"])
        self.assertEqual(syn["environment"]["device"], "cpu")
        self.assertEqual(syn["environment"]["gpu_vram_mib"], 0)
        self.assertEqual(syn["total_unseen_eval_roots"], 288)
        for fam in ("sudoku4", "latin6_csp", "graph_3color"):
            f = syn["families"][fam]
            self.assertEqual(f["n_dev_roots"], 64)
            self.assertEqual(f["n_eval_roots"], 96)
            self.assertFalse(f["refit_on_eval"])
            self.assertTrue(f["models"]["weights_strictly_frozen"])
            for ev in f["diagnostic_complementarity"]["evalmath"].values():
                self.assertFalse(ev["confirmation_authorized"])
                self.assertEqual(ev["statistical_gate"], "BLOCKED")

    def test_consolidated_mam02_report_and_cold_flip(self) -> None:
        con = json.loads((THIS_DIR / "receipts" / "mam02_frontier_consolidated.json").read_text(encoding="utf-8"))
        self.assertTrue(con["mam02_rational_witness_verified"])
        self.assertTrue(con["counterexamples_all_passed"])
        self.assertFalse(con["confirmation_authorized"])
        self.assertEqual(con["total_independent_unseen_roots"], 424)
        self.assertEqual(len(con["evalmath_preflight_ledger"]), 12)
        self.assertEqual(con["cold_vs_amortized_frontier_flip_witness"]["cold_Q1_certified_global_frontier"], ["mini_rnn"])
        self.assertEqual(
            con["cold_vs_amortized_frontier_flip_witness"]["amortized_Q64_certified_global_frontier"],
            ["exact_symbolic_solver"],
        )

    def test_hygiene_and_manifest_integrity(self) -> None:
        files = iter_tracked_files()
        violations = scan_hygiene(files)
        self.assertEqual(violations, [], f"Hygiene violations found: {violations}")
        manifest = (THIS_DIR / "SHA256SUMS.txt").read_text(encoding="utf-8").strip().splitlines()
        self.assertEqual(len(manifest), len(files))
        for line in manifest:
            digest, rel = line.split("  ", 1)
            actual = hashlib.sha256((THIS_DIR / rel).read_bytes()).hexdigest()
            self.assertEqual(digest, actual, f"SHA-256 mismatch for {rel}")


if __name__ == "__main__":
    unittest.main()
