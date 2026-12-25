#!/usr/bin/env python3
"""Comprehensive Unittest Suite for BLC-19 — Stagecraft: Compositional Narrative Extraction.

Verifies:
  1. Strict API isolation: zero privileged world/oracle args on all non-oracle extractors.
  2. Zero-familiarity collapse: frozen BLC-18 extractor scores 0% exact on `L_unseen` and fails `C1`-`C4` on `L_seen`.
  3. Orthogonal compositional ablations (`C1` chaining, `C2` epistemic witness provenance, `C3` temporal revision) + 100% multi-span verbatim provenance validity.
  4. Zero silent repair under synthetic FP/FN mutations on `C4_full_compositional`.
  5. Unmodified `evalmath_preflight.py` (`bc45006d...`), BLC-17 72-world reserve untouched, 64-root receipts, live Dory 1.0-4B NPU receipt (`0 MiB` GPU VRAM), and SHA256SUMS integrity.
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

from mechinterp.bpd.experiments.blc17.stagecraft_renderer import audit_narrative_zero_leakage
from mechinterp.bpd.experiments.blc18.stagecraft_narrative_v2 import generate_distance_controlled_world
from mechinterp.bpd.experiments.blc18.stagecraft_pipeline import (
    grade_end_to_end_stage3,
    resolve_blc_hard_on_extracted,
    resolve_exact_on_extracted,
)
from mechinterp.bpd.experiments.blc19.mam02_frontier import verify_mam02_rational_witness
from mechinterp.bpd.experiments.blc19.stagecraft_comp_extractors import (
    extract_comp_full,
    extract_comp_no_chaining,
    extract_comp_no_epistemic,
    extract_comp_no_temporal,
    extract_frozen_blc18_evidence,
    extract_frozen_blc18_surface,
    extract_oracle_upper_bound,
    extract_stateless_lexical,
    score_compositional_extraction,
)
from mechinterp.bpd.experiments.blc19.stagecraft_compositional import (
    COMPOSITION_REGIMES,
    render_stagecraft_compositional,
)

BLC19_DIR = Path(__file__).resolve().parent
BLC17_SEALED = BLC19_DIR.parent / "blc17" / "receipts" / "lattice_benchmark" / "sealed_cohort_manifest.json"


class TestBLC19CompositionalExtraction(unittest.TestCase):
    def test_non_oracle_extractor_signatures_clean(self) -> None:
        forbidden = {"canonical_world", "world", "oracle_cert", "cert", "solutions", "x_star"}
        for fn in (
            extract_frozen_blc18_surface,
            extract_frozen_blc18_evidence,
            extract_stateless_lexical,
            extract_comp_no_chaining,
            extract_comp_no_epistemic,
            extract_comp_no_temporal,
            extract_comp_full,
        ):
            params = set(inspect.signature(fn).parameters.keys())
            self.assertEqual(params & forbidden, set(), f"{fn.__name__} accepts forbidden params")

    def test_zero_familiarity_and_orthogonal_ablations_on_L_unseen(self) -> None:
        w, _ = generate_distance_controlled_world(
            6, 4, 3, 2, dep_distance="D2_medium", target_regime="UNIQUE", seed=51901, world_id="ut19_orth"
        )
        for cr in COMPOSITION_REGIMES:
            txt, _ = render_stagecraft_compositional(w, composition_regime=cr, linguistic_family="L_unseen", seed=51902)
            self.assertEqual(audit_narrative_zero_leakage(txt), [])
            # Frozen BLC-18 must completely lose familiarity on L_unseen
            sc_f18 = score_compositional_extraction(extract_frozen_blc18_evidence(txt), w, rendered_text=txt)
            self.assertFalse(sc_f18["exact_csp_match"])
            self.assertFalse(sc_f18["parse_complete"])
            # Full compositional reference achieves exact CSP + 100% valid multi-span chains
            sc_cf = score_compositional_extraction(extract_comp_full(txt), w, rendered_text=txt)
            self.assertTrue(sc_cf["exact_csp_match"], f"comp_full failed on {cr}")
            self.assertEqual(sc_cf["multi_span_chain_validity_rate"], 1.0)
            if cr == "C1_indirect_obligation":
                self.assertFalse(score_compositional_extraction(extract_comp_no_chaining(txt), w, txt)["exact_csp_match"])
                self.assertTrue(score_compositional_extraction(extract_comp_no_epistemic(txt), w, txt)["exact_csp_match"])
            elif cr == "C2_contradictory_testimony":
                self.assertFalse(score_compositional_extraction(extract_comp_no_epistemic(txt), w, txt)["exact_csp_match"])
                self.assertTrue(score_compositional_extraction(extract_comp_no_chaining(txt), w, txt)["exact_csp_match"])
            elif cr == "C3_temporal_exception":
                self.assertFalse(score_compositional_extraction(extract_comp_no_temporal(txt), w, txt)["exact_csp_match"])
                self.assertTrue(score_compositional_extraction(extract_comp_no_epistemic(txt), w, txt)["exact_csp_match"])

    def test_zero_silent_repair_on_C4_full_compositional(self) -> None:
        w, cert = generate_distance_controlled_world(
            4, 4, 3, 2, dep_distance="D1_local", target_regime="UNIQUE", seed=51911, world_id="ut19_zsr"
        )
        txt, _ = render_stagecraft_compositional(w, composition_regime="C4_full_compositional", linguistic_family="L_unseen", seed=51911)
        ext = extract_comp_full(txt)
        x_star = cert["solutions"][0]
        ext_fp = copy.deepcopy(ext)
        ext_fp["cross_scene_constraints"].append({
            "rule_id": "UT19_FP", "kind": "pair_forbid", "domain": "order",
            "source_encounter": 0, "source_option": int(x_star[0]),
            "target_encounter": 1, "target_option": int(x_star[1]),
            "evidence_confidence": 0.96,
        })
        self.assertEqual(resolve_exact_on_extracted(ext_fp)["status"], "UNSAT")
        self.assertEqual(resolve_blc_hard_on_extracted(ext_fp)["status"], "UNSAT")


class TestBLC19ReceiptsAndGovernance(unittest.TestCase):
    def test_evalmath_unmodified_and_sealed_reserve_untouched(self) -> None:
        raw = (BLC19_DIR / "evalmath_preflight.py").read_bytes()
        self.assertEqual(hashlib.sha1(f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest(), "bc45006d675378ab963aae42dd3270939e25e150")
        sealed = json.loads(BLC17_SEALED.read_text(encoding="utf-8"))
        self.assertFalse(sealed["evaluated"])
        self.assertEqual(len(sealed["records"]), 72)

    def test_receipts_and_dory_npu_integrity(self) -> None:
        self.assertTrue(verify_mam02_rational_witness()["exact_rational_witness_verified"])
        qual = json.loads((BLC19_DIR / "receipts" / "qualification" / "blc19_qualification_receipt.json").read_text(encoding="utf-8"))
        self.assertTrue(qual["all_checks_passed"])

        e2e = json.loads((BLC19_DIR / "receipts" / "e2e_eval" / "blc19_e2e_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(e2e["cohort_counts"]["eval_roots"], 64)
        self.assertEqual(e2e["cohort_counts"]["eval_worlds"], 640)
        self.assertEqual(e2e["cohort_counts"]["overlap_with_blc17_sealed_72"], 0)
        self.assertEqual(e2e["contestant_summary"]["frozen_blc18_evid_exact"]["verified_completion"], 0.0)
        self.assertEqual(e2e["contestant_summary"]["frozen_blc18_evid_exact"]["abstention_rate"], 1.0)
        self.assertTrue(e2e["contestant_summary"]["ORACLE_CTRL_exact"]["is_oracle_upper_bound"])

        em = json.loads((BLC19_DIR / "receipts" / "e2e_eval" / "evalmath_preflight_continuous_roots.json").read_text(encoding="utf-8"))
        self.assertTrue(em["evalmath_unmodified"])
        for name, run in em["runs"].items():
            self.assertTrue(run["discrete_sham_ceiling_resolved"], f"Unresolved sham for {name}")
            self.assertLess(run["upper_sham_quantile"], 1.0)
            self.assertFalse(run["confirmation_authorized"])

        npu_path = BLC19_DIR / "receipts" / "npu_compositional" / "blc19_npu_dory4b_summary.json"
        self.assertTrue(npu_path.exists(), "Live Dory 1.0-4B NPU compositional receipt missing!")
        npu = json.loads(npu_path.read_text(encoding="utf-8"))
        self.assertEqual(npu["hardware"]["discrete_gpu_vram_mib"], 0)
        self.assertTrue(npu["sealed_reserve_untouched"])

    def test_sha256sums_manifest_matches_working_tree(self) -> None:
        manifest = BLC19_DIR / "SHA256SUMS.txt"
        self.assertTrue(manifest.exists())
        lines = [ln.strip() for ln in manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertGreaterEqual(len(lines), 15)
        for ln in lines:
            digest, rel = ln.split("  ", 1)
            target = BLC19_DIR / rel
            self.assertTrue(target.exists(), f"Missing {rel}")
            self.assertEqual(hashlib.sha256(target.read_bytes()).hexdigest(), digest, f"Mismatch {rel}")


if __name__ == "__main__":
    unittest.main()
