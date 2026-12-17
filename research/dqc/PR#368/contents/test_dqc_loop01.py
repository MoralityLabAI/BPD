"""Comprehensive automated verification suite for DQC-LOOP-01.

Verifies:
  1. Synthetic gym replay (`gym.py`) exact invariants and finite-difference JVP parity.
  2. All 6 extended exact mathematical witnesses (`witnesses_extended.py`).
  3. Native `RecurrentCircuitNetAdapter` exact prelude/coda/full/split continuation parity (T=1..32),
     JVP-VJP adjoint identity, multi-eps central FD agreement, and fail-closed zero/NaN rejection.
  4. Strict 4-way board-disjoint 4x4 Sudoku splits (zero collisions, exact 288-board partition).
  5. Exact 0.01 FP32 post-addition state actuation delivery and fail-closed zero/NaN rejection.
  6. Exact 0.01 FP32 relative Frobenius weight edit, bit-identical frozen Prelude & Coda, and
     fail-closed refusal to edit frozen Prelude/Coda parameters.
  7. Shareable JSON receipts integrity: confirmation sealing (`confirmation_authorized == False`,
     `heldout_sealed == False`), thermal safety (`max_temp_c <= 82.0` on passing runs),
     preserved failed GPU thermal-stop receipt, and generated SVG plots well-formedness.
"""
from __future__ import annotations

import json
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import torch

from research.bpd_foundations.theta02_functional.models import RecurrentCircuitNet
from research.bpd_foundations.dqc_loop01.gym import witness
from research.bpd_foundations.dqc_loop01.witnesses_extended import run_all_extended_witnesses
from research.bpd_foundations.dqc_loop01.native_adapters import (
    audit_recurrent_net_adapter,
    configure_cpu_first_determinism,
)
from research.bpd_foundations.dqc_loop01.dqc_atlas_and_confinement import (
    apply_matched_state_actuation,
    build_dqc_root_splits,
)
from research.bpd_foundations.dqc_loop01.dqc_weight_geometry_and_frc import (
    _apply_exact_frob_weight_edit,
    _verify_frozen_prelude_coda,
)

BUNDLE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BUNDLE_DIR / "results"
PLOTS_DIR = BUNDLE_DIR / "plots"


class TestDQCLoop01(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        configure_cpu_first_determinism(2)

    def test_01_synthetic_gym_replay(self) -> None:
        rec = witness()
        self.assertEqual(rec["checks"], "PASS")
        self.assertLess(rec["fd_relative_error"], 1e-10)
        self.assertEqual(rec["observability_rank"], 2)
        self.assertAlmostEqual(rec["same_fiber_minimax_closure_lower_bound"], 0.001, places=12)

    def test_02_extended_mathematical_witnesses(self) -> None:
        rec = run_all_extended_witnesses()
        self.assertTrue(rec["all_assertions_passed"])
        self.assertEqual(rec["evidence_tier"], "exact_synthetic_witness")
        self.assertEqual(rec["native_scored"], 0)
        self.assertGreater(rec["nonnormal_transient_amplification"]["transient_amplification_ratio"], 1000.0)
        self.assertEqual(rec["finite_precision_channel"]["critical_bits_for_positive_margin"], 6)
        self.assertEqual(rec["nonlinear_rmsnorm_fiber"]["exact_nonlinear_coda_gap_t0"], 0.0)
        self.assertGreater(rec["nonlinear_rmsnorm_fiber"]["coda_gap_by_depth"]["8"], 0.1)

    def test_03_native_recurrent_adapter_and_derivatives(self) -> None:
        torch.manual_seed(20261212)
        model = RecurrentCircuitNet(
            vocab_size=5, seq_len=16, out_classes=4, d_model=48, n_heads=4, mlp_mult=2, readout_mode="all_cells"
        ).eval()
        x = torch.randint(0, 5, (4, 16), dtype=torch.long)
        res = audit_recurrent_net_adapter(model, x, depths=(1, 2, 4, 8, 16, 32))
        self.assertTrue(res["passed"])
        self.assertEqual(res["prelude_parity_max_abs"], 0.0)
        self.assertEqual(res["coda_parity_max_abs"], 0.0)
        self.assertEqual(res["max_continuation_parity_error"], 0.0)
        self.assertEqual(res["max_split_continuation_error"], 0.0)
        self.assertLess(res["jvp_vjp_adjoint_rel_err"], 1e-4)
        self.assertLess(min(res["jvp_vs_central_fd_rel_err"].values()), 0.02)
        self.assertTrue(res["fail_closed_zero_nan_ok"])

    def test_04_board_disjoint_splits_zero_collisions(self) -> None:
        sp = build_dqc_root_splits("test-root-0", seed=20261212, n_base_train=128, n_inner_fit=32, n_query=32, n_frc_updates=2, n_frc_per_round=16)
        self.assertEqual(sp["puzzle_collisions"], 0)
        self.assertEqual(sum(sp["board_counts"].values()), 288)
        # Verify disjoint complete solution boards across train, inner_fit, frc, query!
        tr_boards = {row.tobytes() for row in sp["y_train"].numpy()}
        if_boards = {row.tobytes() for row in sp["y_ifit"].numpy()}
        qu_boards = {row.tobytes() for row in sp["y_query"].numpy()}
        frc_boards = {row.tobytes() for xf, yf in sp["frc_batches"] for row in yf.numpy()}
        self.assertEqual(len(tr_boards & if_boards), 0)
        self.assertEqual(len(tr_boards & qu_boards), 0)
        self.assertEqual(len(tr_boards & frc_boards), 0)
        self.assertEqual(len(if_boards & qu_boards), 0)
        self.assertEqual(len(if_boards & frc_boards), 0)
        self.assertEqual(len(qu_boards & frc_boards), 0)

    def test_05_matched_state_actuation_and_fail_closed(self) -> None:
        torch.manual_seed(11)
        h = torch.randn(8, 16, 48)
        d = torch.randn(8, 16, 48)
        h_new, audit = apply_matched_state_actuation(h, d, rel_dose=0.01, rel_l2_tol=1e-4)
        self.assertAlmostEqual(audit["mean_realized_rel_dose"], 0.01, places=5)
        self.assertLessEqual(audit["max_rel_dose_error"], 1e-4)
        self.assertEqual(h_new.shape, h.shape)
        with self.assertRaises(ValueError):
            apply_matched_state_actuation(h, torch.zeros_like(d), rel_dose=0.01)
        with self.assertRaises(ValueError):
            apply_matched_state_actuation(h, torch.full_like(d, float("nan")), rel_dose=0.01)

    def test_06_matched_weight_edit_and_frozen_prelude_coda(self) -> None:
        torch.manual_seed(22)
        m = RecurrentCircuitNet(
            vocab_size=5, seq_len=16, out_classes=4, d_model=48, n_heads=4, mlp_mult=2, readout_mode="all_cells"
        ).eval()
        dw = torch.randn_like(m.core.inj_proj.weight)
        m2, audit = _apply_exact_frob_weight_edit(m, {"core.inj_proj.weight": dw}, target_rel_frob=0.01)
        self.assertAlmostEqual(audit["realized_rel_frob"], 0.01, places=5)
        self.assertEqual(audit["prelude_coda_max_abs_diff"], 0.0)
        pc = _verify_frozen_prelude_coda(m, m2)
        self.assertEqual(pc["prelude_coda_max_abs_diff"], 0.0)
        # Must fail closed if attempting to edit prelude or coda!
        with self.assertRaises(ValueError):
            _apply_exact_frob_weight_edit(m, {"coda_head.weight": torch.randn_like(m.coda_head.weight)}, target_rel_frob=0.01)
        with self.assertRaises(ValueError):
            _apply_exact_frob_weight_edit(m, {"core.inj_proj.weight": torch.zeros_like(dw)}, target_rel_frob=0.01)

    def test_07_receipts_and_sealing_invariants(self) -> None:
        # Always check preserved failed GPU thermal-stop receipt & Phase 1/2 receipts
        self.assertTrue((RESULTS_DIR / "calib_gpu_thermal_stop_telemetry.jsonl").is_file())
        self.assertTrue((RESULTS_DIR / "synthetic_replay.json").is_file())
        self.assertTrue((RESULTS_DIR / "extended_witnesses.json").is_file())
        p2 = json.loads((RESULTS_DIR / "phase2_native_adapters.json").read_text(encoding="utf-8"))
        self.assertTrue(p2["all_adapters_passed"])

        # Check Run C/D receipt if present
        cd_p = RESULTS_DIR / "dqc_atlas_and_confinement_receipt.json"
        if cd_p.is_file():
            cd = json.loads(cd_p.read_text(encoding="utf-8"))
            self.assertEqual(cd["evidence_tier"], "native_developmental_pilot")
            self.assertEqual(len(cd["dev_roots"]), 12)
            self.assertEqual(cd["fit_coda_lock"]["n_fit_roots"], 12)
            self.assertLessEqual(cd["telemetry"]["max_temp_c"], 82.0)
            em = cd["evalmath_preflight"]
            self.assertIsNotNone(em["report"])
            self.assertFalse(em["report"]["confirmation_authorized"])
            self.assertIn("heldout_unsealed", em["report"]["reasons"])

        # Check Section 5/6 receipt if present
        s56_p = RESULTS_DIR / "dqc_weight_geometry_and_frc_receipt.json"
        if s56_p.is_file():
            s56 = json.loads(s56_p.read_text(encoding="utf-8"))
            self.assertFalse(s56["confirmation_authorized"])
            self.assertFalse(s56["heldout_sealed"])
            self.assertLessEqual(s56["telemetry"]["max_temp_c"], 82.0)
            for m_info in s56["section5_weight_geometry"]["summary_by_method"].values():
                self.assertEqual(m_info["max_prelude_coda_diff"], 0.0)

        # Check TRM conditional atlas receipt if present
        trm_p = RESULTS_DIR / "trm_7m_observability_atlas.json"
        if trm_p.is_file():
            trm = json.loads(trm_p.read_text(encoding="utf-8"))
            self.assertEqual(trm["evidence_tier"], "native_7m_trm_fixed_checkpoint_conditional")
            self.assertFalse(trm["sealed_cohorts_touched"])
            self.assertFalse(trm["confirmation_authorized"])

        # Check SVG plots are valid XML if generated
        if PLOTS_DIR.is_dir():
            for svg_p in PLOTS_DIR.glob("*.svg"):
                root = ET.fromstring(svg_p.read_text(encoding="utf-8"))
                self.assertTrue(root.tag.endswith("svg"))


if __name__ == "__main__":
    unittest.main()
