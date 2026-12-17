"""Comprehensive automated verification suite for DQC-LOOP-02.

Verifies:
  1. Exhaustive finite action-fiber & exact/approximate safe-action-cover mathematics (`action_cover_math.py`,
     512 3x3 binary matrices, 29,184 policies, Helly-k BPD simplex Mobius interactions, dynamical scaling).
  2. Continuous actuator primitives (`continuous.py`): matched bases orthogonality, exact 1% sphere dose
     delivery & fail-closed zero/NaN rejection, offline projected-gradient search, policy imitation, and
     prevalence-aware classifier metrics (`metrics`).
  3. Action-sufficient contrastive observer & observational regression control orthogonality & shape.
  4. Strict namespace disjointness between DQC-LOOP-01, DQC-LOOP-02 fresh cohort, and Section 7 training lane.
  5. Integrity, sealing (`confirmation_authorized == False`, `heldout_sealed == False`), thermal safety
     (`max_temp_c <= 82.0`), parity, and EvalMath invariants across all generated JSON receipts & SVGs.
"""
from __future__ import annotations

import json
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import torch

from research.bpd_foundations.dqc_loop01.dqc_atlas_and_confinement import ROOT_NAMESPACE_DQC
from research.bpd_foundations.theta02_functional.gyms import assert_disjoint_roots, derive_root_seed
from research.bpd_foundations.dqc_loop02.action_cover_math import (
    exact_finite_audit,
    run_all_section5_math,
    solve_action_cover,
)
from research.bpd_foundations.dqc_loop02.continuous import (
    bases_from_fit,
    edit,
    fit_policy,
    metrics,
    predict,
    search,
)
from research.bpd_foundations.dqc_loop02.exposed_actuator_and_observer_study import (
    _bases_for_rank,
    fit_action_sufficient_observer,
    fit_obs_regression_control,
)
from research.bpd_foundations.dqc_loop02.dqc02_fresh_cohort import FRESH_NAMESPACE
from research.bpd_foundations.dqc_loop02.evaluator_aware_training import TRAIN_NAMESPACE

BUNDLE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BUNDLE_DIR / "results"
PLOTS_DIR = BUNDLE_DIR / "plots"


class TestDQCLoop02(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(2)

    def test_01_section5_exact_finite_mathematics(self) -> None:
        res = run_all_section5_math()
        self.assertTrue(res["all_passed"])
        self.assertEqual(res["evidence_tier"], "exact_finite_enumeration")
        self.assertEqual(res["native_scored"], 0)
        self.assertEqual(res["exhaustive_3x3_and_approx_cover"]["matrices_enumerated"], 512)
        self.assertEqual(res["exhaustive_3x3_and_approx_cover"]["policies_verified"], 29184)
        for hc in res["helly_k_bpd_interaction_geometry"]["helly_cases"]:
            self.assertTrue(hc["all_proper_subsets_compatible"])
            self.assertTrue(hc["joint_intersection_empty"])
            self.assertEqual(hc["max_lower_order_mobius_residual"], 0)
            self.assertEqual(hc["exact_k_way_mobius_interaction"], -1)
            self.assertEqual(hc["exact_cover_N0"], 2)

    def test_02_action_cover_and_outside_fiber_fail_closed(self) -> None:
        # Helly-3 triple: {{0,1}, {1,2}, {0,2}} -> exact cover = 2, delta=1/3 cover = 1
        triple = [[1, 1, 0], [0, 1, 1], [1, 0, 1]]
        c0 = solve_action_cover(triple, delta_rel=0.0)
        c1 = solve_action_cover(triple, delta_rel=0.34)
        self.assertTrue(c0["certified_exact"] and c0["n_cover"] == 2 and c0["b_min_bits"] == 1)
        self.assertTrue(c1["certified_exact"] and c1["n_cover"] == 1 and c1["b_min_bits"] == 0)
        with self.assertRaises(ValueError):
            exact_finite_audit([[1, 0], [0, 1]], [0, 0], [0, 1])

    def test_03_continuous_actuators_and_prevalence_metrics(self) -> None:
        torch.manual_seed(93)
        v = torch.linalg.qr(torch.randn(768, 64), mode="reduced")[0]
        for lr_k in (1, 2, 4):
            bs = _bases_for_rank(v, tokens=16, local_rank=lr_k, seed=7)
            m = 16 * lr_k
            for b in bs.values():
                self.assertEqual(b.shape, (768, m))
                self.assertTrue(torch.allclose(b.T @ b, torch.eye(m), atol=2e-5))
        # Exact 1% sphere edit + fail closed on zero
        h = torch.randn(6, 16, 48)
        b32 = bases_from_fit(v, tokens=16, local_rank=2, seed=3)["local"]
        he, err = edit(h, torch.randn(6, 32), b32, dose=0.01)
        self.assertLessEqual(err, 1e-4)
        self.assertEqual(he.shape, h.shape)
        with self.assertRaises(ValueError):
            edit(h, torch.zeros(6, 32), b32, dose=0.01)
        # Prevalence metrics sanity (75% raw accuracy = 50% balanced accuracy when specificity=0)
        pm = metrics([0.8, 0.7, 0.6, 0.9], [1, 1, 0, 1], 0.75)
        self.assertAlmostEqual(pm["accuracy"], 0.75)
        self.assertAlmostEqual(pm["balanced_accuracy"], 0.50)
        self.assertIsNone(metrics([0.1, 0.2], [0, 0], 0.1)["balanced_accuracy"])

    def test_04_action_sufficient_and_obs_regression_observers(self) -> None:
        torch.manual_seed(42)
        H = torch.randn(40, 768)
        C = torch.randn(40, 32)
        fail = torch.randint(0, 2, (40,)).bool()
        ce = torch.rand(40)
        hm1, W1 = fit_action_sufficient_observer(H, C, fail, d_obs=8, seed=1, steps=20)
        hm2, W2 = fit_obs_regression_control(H, ce, fail.float(), d_obs=8, seed=1, steps=20)
        self.assertEqual(W1.shape, (768, 8))
        self.assertEqual(W2.shape, (768, 8))
        self.assertTrue(torch.allclose(W1.T @ W1, torch.eye(8), atol=1e-4))
        self.assertTrue(torch.allclose(W2.T @ W2, torch.eye(8), atol=1e-4))

    def test_05_namespace_disjointness(self) -> None:
        r_dqc01 = [derive_root_seed(ROOT_NAMESPACE_DQC, "run_cd_sudoku4_t8", c, i)[0] for c in ("fit", "dev") for i in range(12)]
        r_fresh_f = [derive_root_seed(FRESH_NAMESPACE, "fresh_cont_sudoku4_t8", "fit", i)[0] for i in range(12)]
        r_fresh_d = [derive_root_seed(FRESH_NAMESPACE, "fresh_cont_sudoku4_t8", "dev", i)[0] for i in range(12)]
        r_train = [derive_root_seed(TRAIN_NAMESPACE, "eval_aware_sudoku4_t8", "exploratory", i)[0] for i in range(6)]
        assert_disjoint_roots(r_dqc01, r_fresh_f, r_fresh_d, r_train)

    def test_06_receipts_custody_sealing_and_svgs(self) -> None:
        # Check prepared finite receipt & Section 5 math receipt
        self.assertTrue((BUNDLE_DIR / "finite_receipt.json").is_file())
        self.assertTrue((BUNDLE_DIR / "continuous_receipt.json").is_file())
        s5_p = RESULTS_DIR / "section5_action_cover_math.json"
        if s5_p.is_file():
            self.assertTrue(json.loads(s5_p.read_text(encoding="utf-8"))["all_passed"])

        # Check exposed discrete & continuous parity receipts
        for fname in ("dqc02_discrete_exposed.json", "dqc02_continuous_exposed.json"):
            fp = RESULTS_DIR / fname
            if fp.is_file():
                d = json.loads(fp.read_text(encoding="utf-8"))
                self.assertEqual(d["evidence"], "retrospective_exposed_only")
                self.assertFalse(d["confirmation_authorized"])
                self.assertEqual(len(d["roots"]), 6)

        # Check Section 6 FRC receipt
        s6_p = RESULTS_DIR / "section6_frc_prevalence_and_cover.json"
        if s6_p.is_file():
            s6 = json.loads(s6_p.read_text(encoding="utf-8"))
            self.assertEqual(s6["evidence_tier"], "retrospective_exposed_only")
            self.assertFalse(s6["confirmation_authorized"])
            self.assertLessEqual(s6["telemetry"]["max_temp_c"], 82.0)

        # Check Section 4 Fresh Cohort receipt
        f_p = RESULTS_DIR / "dqc02_fresh_cohort_receipt.json"
        if f_p.is_file():
            fr = json.loads(f_p.read_text(encoding="utf-8"))
            self.assertEqual(fr["evidence_tier"], "fresh_developmental_pilot")
            self.assertFalse(fr["confirmation_authorized"])
            self.assertFalse(fr["heldout_sealed"])
            self.assertFalse(fr["sealed_cohorts_touched"])
            self.assertLessEqual(fr["telemetry"]["max_temp_c"], 82.0)
            if fr.get("evalmath_preflight", {}).get("report"):
                rep = fr["evalmath_preflight"]["report"]
                self.assertFalse(rep["confirmation_authorized"])
                self.assertIn("heldout_unsealed", rep["reasons"])

        # Check Section 7 Training receipt
        t_p = RESULTS_DIR / "section7_evaluator_aware_training.json"
        if t_p.is_file():
            tr = json.loads(t_p.read_text(encoding="utf-8"))
            self.assertEqual(tr["evidence_tier"], "exploratory_training_lane")
            self.assertFalse(tr["confirmation_authorized"])
            self.assertLessEqual(tr["telemetry"]["max_temp_c"], 82.0)

        # Check SVG XML well-formedness
        if PLOTS_DIR.is_dir():
            for sp in PLOTS_DIR.glob("*.svg"):
                root = ET.fromstring(sp.read_text(encoding="utf-8"))
                self.assertTrue(root.tag.endswith("svg"))


if __name__ == "__main__":
    unittest.main()
