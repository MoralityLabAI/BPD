#!/usr/bin/env python3
"""BLC-17 Stagecraft Automated Verification Test Suite."""
from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent

from mechinterp.bpd.experiments.blc17.generate_manifest import iter_tracked_files, scan_hygiene
from mechinterp.bpd.experiments.blc17.mam02_frontier import verify_mam02_rational_witness
from mechinterp.bpd.experiments.blc17.stagecraft_blc import _blc_backward_compaction
from mechinterp.bpd.experiments.blc17.stagecraft_generator import (
    generate_stagecraft_instance,
    relabel_world_isomorphic,
)
from mechinterp.bpd.experiments.blc17.stagecraft_oracle import (
    _compile_world_tables,
    solve_stagecraft_bruteforce,
    solve_stagecraft_exact,
    verify_assignment_independent,
)
from mechinterp.bpd.experiments.blc17.stagecraft_renderer import (
    STYLES,
    audit_narrative_zero_leakage,
    render_stagecraft_narrative,
)
from mechinterp.bpd.experiments.blc17.storyworld_bridge import (
    GPTSTORYWORLD_PR29_COMMIT,
    PROVISIONAL_TRAINING_EXPORT_FORBIDDEN,
)

EXPECTED_PREFLIGHT_BLOB_SHA1 = "bc45006d675378ab963aae42dd3270939e25e150"


class TestBLC17Stagecraft(unittest.TestCase):
    def test_pinned_evalmath_preflight_blob_sha1(self) -> None:
        raw = (THIS_DIR / "evalmath_preflight.py").read_bytes()
        blob_sha1 = hashlib.sha1(f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest()
        self.assertEqual(blob_sha1, EXPECTED_PREFLIGHT_BLOB_SHA1)

    def test_mam02_exact_rational_witness_and_provenance_guard(self) -> None:
        self.assertTrue(verify_mam02_rational_witness()["exact_rational_witness_verified"])
        self.assertTrue(PROVISIONAL_TRAINING_EXPORT_FORBIDDEN)
        self.assertEqual(GPTSTORYWORLD_PR29_COMMIT, "93a6ec9c62dd99178bca2baa3a300102ee9eac93")

    def test_live_oracle_soundness_isomorphism_and_zero_leakage(self) -> None:
        for idx, reg in enumerate(("UNIQUE", "MULTIPLE", "UNSAT")):
            w, cert = generate_stagecraft_instance(
                4, 2, 2, 1, target_regime=reg, seed=99100 + idx * 17, world_id=f"ut_{reg}"
            )
            bf = solve_stagecraft_bruteforce(w, solution_limit=2)
            self.assertEqual(bf["status"], reg)
            self.assertEqual(cert["verified_status"], reg)

            # Soundness of multi-hop BLC backward compaction (never prunes a valid solution!)
            tbl = _compile_world_tables(w)
            bfp = _blc_backward_compaction(w, tbl, fixed_point=True)
            if reg != "UNSAT":
                self.assertFalse(bfp["unsat_detected"])
                v1 = verify_assignment_independent(w, cert["solutions"][0])
                v2 = verify_assignment_independent(w, cert["solutions"][0])
                self.assertTrue(v1["globally_valid"])
                self.assertEqual(v1["final_state_hash"], v2["final_state_hash"])
                for g_i, a_i in enumerate(cert["solutions"][0]):
                    self.assertIn(a_i, bfp["domains"][g_i])

            # 4-style isomorphic equivalence & zero answer leakage
            for s_i, st in enumerate(STYLES):
                w_iso = relabel_world_isomorphic(w, st, seed=99500 + idx * 10 + s_i)
                self.assertEqual(w_iso["canonical_csp_sha256"], w["canonical_csp_sha256"])
                self.assertEqual(solve_stagecraft_exact(w_iso, solution_limit=2)["status"], reg)
                txt = render_stagecraft_narrative(w_iso, style=st)
                self.assertEqual(audit_narrative_zero_leakage(txt), [])

    def test_qualification_receipt_invariants(self) -> None:
        q = json.loads((THIS_DIR / "receipts" / "qualification" / "stagecraft_qualification_receipt.json").read_text(encoding="utf-8"))
        self.assertTrue(q["qualification_passed"])
        self.assertTrue(q["provisional_training_export_forbidden"])
        self.assertEqual(q["environment"]["gpu_vram_mib"], 0)
        self.assertEqual(q["oracle_bruteforce_cross_check"]["exact_agreement_rate"], 1.0)
        self.assertEqual(q["oracle_bruteforce_cross_check"]["deterministic_replay_hash_agreement"], 1.0)
        self.assertEqual(q["four_style_isomorphism_audit"]["leakage_hits"], 0)
        self.assertEqual(q["four_style_isomorphism_audit"]["canonical_csp_hash_exact_match"], 96)
        self.assertTrue(q["shortcut_and_leakage_audit"]["all_shortcut_gates_passed"])
        self.assertEqual(q["shortcut_and_leakage_audit"]["split_overlap_count"], 0)
        self.assertEqual(q["shortcut_and_leakage_audit"]["nontrivial_unsat_rate"], 1.0)
        self.assertGreater(
            q["sensitivity_surface_audit"]["r2_log_nodes_4d_GTKW"],
            q["sensitivity_surface_audit"]["r2_log_nodes_text_length_only"],
        )

    def test_lattice_receipt_and_frozen_manifest_invariants(self) -> None:
        man = json.loads((THIS_DIR / "receipts" / "lattice_benchmark" / "frozen_conditions_manifest.json").read_text(encoding="utf-8"))
        seal = json.loads((THIS_DIR / "receipts" / "lattice_benchmark" / "sealed_cohort_manifest.json").read_text(encoding="utf-8"))
        lat = json.loads((THIS_DIR / "receipts" / "lattice_benchmark" / "stagecraft_lattice_summary.json").read_text(encoding="utf-8"))

        self.assertFalse(man["refit_on_eval"])
        self.assertTrue(man["sealed_cohort_untouched"])
        self.assertEqual(man["split_overlap_counts"], {"dev_eval": 0, "dev_sealed": 0, "eval_sealed": 0})
        self.assertFalse(seal["evaluated"])
        self.assertEqual(len(seal["records"]), 72)
        self.assertTrue(all(not r["evaluated_in_blc17"] for r in seal["records"]))

        self.assertFalse(lat["confirmation_authorized"])
        self.assertFalse(lat["refit_on_eval"])
        self.assertTrue(lat["sealed_cohort_untouched"])
        self.assertTrue(lat["provisional_training_export_forbidden"])
        self.assertEqual(lat["narrative_leakage_hits"], 0)
        self.assertEqual(lat["n_eval_worlds"], 324)
        self.assertEqual(lat["environment"]["gpu_vram_mib"], 0)
        for ev in lat["evalmath_preflight"].values():
            self.assertFalse(ev["confirmation_authorized"])
            self.assertEqual(ev["statistical_gate"], "BLOCKED")

    def test_npu_narrative_pilot_receipt_invariants(self) -> None:
        npu = json.loads((THIS_DIR / "receipts" / "npu_narrative_pilot" / "npu_stagecraft_pilot_summary.json").read_text(encoding="utf-8"))
        self.assertFalse(npu["confirmation_authorized"])
        self.assertTrue(npu["read_only_frozen_model"])
        self.assertTrue(npu["zero_training"])
        self.assertTrue(npu["zero_paid_compute"])
        self.assertTrue(npu["provisional_training_export_forbidden"])
        self.assertEqual(npu["model"]["gpu_vram_mib"], 0)
        self.assertGreater(npu["model"]["npu_mm_calls"], 0)
        self.assertEqual(npu["n_independent_worlds"], 8)
        self.assertEqual(npu["n_rendered_plays"], 16)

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
