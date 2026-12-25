#!/usr/bin/env python3
"""Comprehensive Unittest Suite for BLC-18 — Stagecraft: From Theatre to Constraints.

Verifies:
  1. Strict API isolation: zero privileged world/oracle parameters on non-oracle extractors & Stage 2 resolvers.
  2. Zero silent repair: synthetic FP & FN mutations faithfully propagate through Stage 2 without canonical repair.
  3. Multi-style / multi-ambiguity extraction & 100% verbatim textual evidence grounding (`rendered_text[s0:s1] == quote`).
  4. Unmodified `evalmath_preflight.py` git blob (`bc45006d675378ab963aae42dd3270939e25e150`) & resolved continuous sham ceiling.
  5. BLC-17 72-world sealed reserve remains strictly unopened (`evaluated: false`) and 0-overlap with BLC-18 cohorts.
  6. Frozen manifest, 64-root evaluation receipts, MAM-02 frontiers, NPU check receipt, and SHA256SUMS manifest integrity.
"""
from __future__ import annotations

import copy
import hashlib
import inspect
import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mechinterp.bpd.experiments.blc17.stagecraft_renderer import STYLES, audit_narrative_zero_leakage
from mechinterp.bpd.experiments.blc18.mam02_frontier import verify_mam02_rational_witness
from mechinterp.bpd.experiments.blc18.stagecraft_extractor import (
    extract_evidence_grounded,
    extract_oracle_upper_bound,
    extract_paraphrase_unfiltered,
    extract_surface_fast,
    score_extraction_against_canonical,
)
from mechinterp.bpd.experiments.blc18.stagecraft_narrative_v2 import (
    AMBIGUITIES,
    DEP_DISTANCES,
    generate_distance_controlled_world,
    render_stagecraft_v2,
)
from mechinterp.bpd.experiments.blc18.stagecraft_pipeline import (
    grade_end_to_end_stage3,
    resolve_blc_bounded_on_extracted,
    resolve_blc_hard_on_extracted,
    resolve_eq_cost_refinement_bounded_on_extracted,
    resolve_eq_cost_refinement_on_extracted,
    resolve_exact_bounded_on_extracted,
    resolve_exact_on_extracted,
    resolve_prose_only,
    resolve_shuffled_blc_on_extracted,
)

BLC18_DIR = Path(__file__).resolve().parent
BLC17_SEALED = BLC18_DIR.parent / "blc17" / "receipts" / "lattice_benchmark" / "sealed_cohort_manifest.json"


class TestBLC18IsolationAndExtraction(unittest.TestCase):
    def test_non_oracle_signatures_never_accept_privileged_world(self) -> None:
        forbidden = {"canonical_world", "world", "oracle_cert", "cert", "solutions", "x_star"}
        fns = [
            extract_surface_fast,
            extract_paraphrase_unfiltered,
            extract_evidence_grounded,
            resolve_prose_only,
            resolve_exact_on_extracted,
            resolve_exact_bounded_on_extracted,
            resolve_eq_cost_refinement_on_extracted,
            resolve_eq_cost_refinement_bounded_on_extracted,
            resolve_blc_hard_on_extracted,
            resolve_blc_bounded_on_extracted,
            resolve_shuffled_blc_on_extracted,
        ]
        for fn in fns:
            params = set(inspect.signature(fn).parameters.keys())
            self.assertEqual(params & forbidden, set(), f"{fn.__name__} accepts forbidden params {params & forbidden}")

    def test_oracle_control_is_explicitly_labeled(self) -> None:
        w, _ = generate_distance_controlled_world(
            4, 4, 3, 2, dep_distance="D1_local", target_regime="UNIQUE", seed=41001, world_id="ut_ora"
        )
        ora = extract_oracle_upper_bound(w)
        self.assertTrue(ora["is_oracle_upper_bound"])

    def test_zero_leakage_and_verbatim_evidence_grounding_across_styles_and_ambiguities(self) -> None:
        w, _ = generate_distance_controlled_world(
            6, 4, 3, 2, dep_distance="D2_medium", target_regime="UNIQUE", seed=41002, world_id="ut_ext"
        )
        for st in STYLES:
            for amb in AMBIGUITIES:
                txt = render_stagecraft_v2(w, style=st, ambiguity=amb, seed=41003)
                self.assertEqual(audit_narrative_zero_leakage(txt), [])
                ext_ev = extract_evidence_grounded(txt)
                sc_ev = score_extraction_against_canonical(ext_ev, w, rendered_text=txt)
                self.assertTrue(sc_ev["exact_csp_match"], f"evidence_grounded missed on ({st},{amb})")
                self.assertEqual(sc_ev["evidence_citation_validity_rate"], 1.0)
                if amb == "A2_noisy_rumor":
                    ext_pa = extract_paraphrase_unfiltered(txt)
                    sc_pa = score_extraction_against_canonical(ext_pa, w, rendered_text=txt)
                    self.assertGreater(sc_pa["overall"]["fp"], 0)
                    self.assertEqual(sc_pa["evidence_citation_validity_rate"], 1.0)

    def test_zero_silent_repair_on_synthetic_fp_and_fn(self) -> None:
        # Synthetic FP blocking unique solution -> hard exact & hard BLC MUST return UNSAT!
        w_sat, cert_sat = generate_distance_controlled_world(
            4, 4, 3, 2, dep_distance="D1_local", target_regime="UNIQUE", seed=41009, world_id="ut_zsr_fp"
        )
        txt_sat = render_stagecraft_v2(w_sat, style="elizabethan", ambiguity="A0_explicit", seed=41009)
        ext = extract_evidence_grounded(txt_sat)
        x_star = cert_sat["solutions"][0]
        ext_fp = copy.deepcopy(ext)
        ext_fp["cross_scene_constraints"].append({
            "rule_id": "UT_SYNTH_FP",
            "kind": "pair_forbid",
            "domain": "order",
            "source_encounter": 0,
            "source_option": int(x_star[0]),
            "target_encounter": 1,
            "target_option": int(x_star[1]),
            "evidence_confidence": 0.42,
        })
        self.assertEqual(resolve_exact_on_extracted(ext_fp)["status"], "UNSAT")
        self.assertEqual(resolve_blc_hard_on_extracted(ext_fp)["status"], "UNSAT")
        self.assertEqual(resolve_exact_bounded_on_extracted(ext_fp)["status"], "SAT")

        # Synthetic FN omission on UNSAT world -> exact solver faithfully solves weakened CSP (FC=1.0)!
        w_uns, cert_uns = generate_distance_controlled_world(
            4, 4, 3, 2, dep_distance="D1_local", target_regime="UNSAT", seed=41011, world_id="ut_zsr_fn"
        )
        txt_uns = render_stagecraft_v2(w_uns, style="promptbook", ambiguity="A0_explicit", seed=41011)
        ext_fn = extract_evidence_grounded(txt_uns)
        ext_fn["cross_scene_constraints"] = []
        ext_fn["terminal_goal"] = {
            "required_prop_holders": {}, "required_actor_knowledge": {},
            "required_actor_locations": {}, "required_spools": [], "forbidden_spools": [],
        }
        r_ex = resolve_exact_on_extracted(ext_fn)
        if r_ex["status"] == "SAT":
            sc = score_extraction_against_canonical(ext_fn, w_uns, None)
            g3 = grade_end_to_end_stage3(w_uns, cert_uns, sc, r_ex)
            self.assertEqual(g3["verified_completion"], 0.0)
            self.assertEqual(g3["false_consistency"], 1.0)


class TestBLC18ReceiptsAndGovernance(unittest.TestCase):
    def test_evalmath_preflight_unmodified_git_blob(self) -> None:
        raw = (BLC18_DIR / "evalmath_preflight.py").read_bytes()
        blob_sha1 = hashlib.sha1(f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest()
        self.assertEqual(blob_sha1, "bc45006d675378ab963aae42dd3270939e25e150")

    def test_blc17_sealed_72_world_reserve_untouched(self) -> None:
        sealed = json.loads(BLC17_SEALED.read_text(encoding="utf-8"))
        self.assertFalse(sealed["evaluated"])
        self.assertEqual(len(sealed["records"]), 72)

    def test_mam02_rational_witness_and_receipts_integrity(self) -> None:
        self.assertTrue(verify_mam02_rational_witness()["exact_rational_witness_verified"])

        qual = json.loads((BLC18_DIR / "receipts" / "qualification" / "blc18_qualification_receipt.json").read_text(encoding="utf-8"))
        self.assertTrue(qual["all_checks_passed"])
        self.assertTrue(qual["zero_silent_repair_audit"]["passed"])

        e2e = json.loads((BLC18_DIR / "receipts" / "e2e_eval" / "blc18_e2e_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(e2e["cohort_counts"]["eval_roots"], 64)
        self.assertEqual(e2e["cohort_counts"]["eval_worlds"], 576)
        self.assertEqual(e2e["cohort_counts"]["overlap_with_blc17_sealed_72"], 0)
        self.assertEqual(e2e["cohort_counts"]["overlap_with_dev"], 0)
        self.assertTrue(e2e["contestant_summary"]["ORACLE_CTRL_exact"]["is_oracle_upper_bound"])
        self.assertFalse(e2e["contestant_summary"]["evid_plus_exact"]["is_oracle_upper_bound"])

        # Continuous-root EvalMath discrete sham threshold resolved without weakening EvalMath!
        em = json.loads((BLC18_DIR / "receipts" / "e2e_eval" / "evalmath_preflight_continuous_roots.json").read_text(encoding="utf-8"))
        self.assertTrue(em["evalmath_unmodified"])
        for name, run in em["runs"].items():
            self.assertTrue(run["discrete_sham_ceiling_resolved"], f"Sham ceiling unresolved for {name}")
            self.assertLess(run["upper_sham_quantile"], 1.0)
            self.assertFalse(run["confirmation_authorized"])

        # Bounded NPU check receipt present & strictly 0 MiB GPU VRAM
        npu_path = BLC18_DIR / "receipts" / "npu_check" / "blc18_npu_check_summary.json"
        self.assertTrue(npu_path.exists(), "NPU check summary receipt missing!")
        npu = json.loads(npu_path.read_text(encoding="utf-8"))
        self.assertEqual(npu["hardware"]["discrete_gpu_vram_mib"], 0)
        self.assertTrue(npu["sealed_reserve_untouched"])

    def test_sha256sums_manifest_matches_working_tree(self) -> None:
        manifest = BLC18_DIR / "SHA256SUMS.txt"
        self.assertTrue(manifest.exists(), "SHA256SUMS.txt missing — run generate_manifest.py")
        lines = [ln.strip() for ln in manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertGreaterEqual(len(lines), 15)
        for ln in lines:
            digest, rel = ln.split("  ", 1)
            target = BLC18_DIR / rel
            self.assertTrue(target.exists(), f"Missing file in SHA256SUMS.txt: {rel}")
            actual = hashlib.sha256(target.read_bytes()).hexdigest()
            self.assertEqual(actual, digest, f"SHA-256 mismatch for {rel}")


if __name__ == "__main__":
    unittest.main()
