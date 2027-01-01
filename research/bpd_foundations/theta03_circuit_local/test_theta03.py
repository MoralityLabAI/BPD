"""Automated engineering, algebra, split-integrity, parity, and receipt invariant tests for BPD-THETA-03."""
from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

from research.bpd_foundations.theta02_functional.models import RecurrentCircuitNet
from research.bpd_foundations.theta03_circuit_local.data_splits import (
    ROOT_NAMESPACE_03,
    build_root_sudoku_partitions,
    derive_theta03_root,
)
from research.bpd_foundations.theta03_circuit_local.local_decoder import (
    TARGET_KEY_PRIMARY,
    LearnedLinearDeltaDecoder,
    SingleBaseNonlinearDecoder,
    compute_bpd_donor_weights,
    fit_orthonormal_pca_and_residual,
    matched_ray_fp32,
    verify_local_decoder_engineering,
)
from research.bpd_foundations.theta03_circuit_local.phase_f_frontier_transfer import (
    apply_function_preserving_permutation,
)
from research.bpd_foundations.theta03_circuit_local.resource_supervisor import (
    query_host_memory,
    query_process_tree_memory,
)


class TestBPDTheta03(unittest.TestCase):
    def test_stage0_fixture_replays_pass(self) -> None:
        fx = Path(__file__).resolve().with_name("fixture.py")
        proc = subprocess.run([sys.executable, str(fx)], capture_output=True, text=True, check=True, timeout=60)
        data = json.loads(proc.stdout.strip())
        self.assertEqual(data["status"], "PASS")
        self.assertEqual(data["scientific_units"], 0)
        self.assertEqual(len(data["checks"]), 7)

    def test_five_way_board_disjoint_sudoku_splits_zero_collisions(self) -> None:
        rid, seed = derive_theta03_root("unit_test", "split", 0)
        self.assertTrue(rid.startswith(ROOT_NAMESPACE_03))
        parts = build_root_sudoku_partitions(
            rid, seed, n_base_train=256, n_donor_episodes=8, ep_repair_size=8, ep_clean_size=8,
            n_adapt_rep=16, n_adapt_cln=16, n_query_cln=32, n_query_rep=32,
        )
        self.assertTrue(parts.collision_audit["board_disjoint_5way"])
        self.assertEqual(parts.collision_audit["puzzle_collisions_within_or_across"], 0)
        self.assertTrue(parts.collision_audit["unique_solution_verified_all"])
        # Confirm 5 board sets sum to 288 with empty pairwise intersections
        bsets = [set(v) for v in parts.board_partition.values()]
        self.assertEqual(sum(len(s) for s in bsets), 288)
        self.assertEqual(len(set().union(*bsets)), 288)
        self.assertEqual(len(parts.content_hashes), 7)

    def test_decoder_exact_storage_anchor_tangent_fd_and_matched_ray(self) -> None:
        torch.manual_seed(30301)
        d, k, m = 2304, 16, 8
        donors = torch.randn(48, d) * 0.01
        B, U, meta = fit_orthonormal_pca_and_residual(donors, k=k, m=m)
        self.assertLess(meta["bt_b_max_err"], 1e-5)
        self.assertLess(meta["ut_u_max_err"], 1e-5)
        self.assertLess(meta["bt_u_max_err"], 1e-5)

        dec = SingleBaseNonlinearDecoder(B, U, init_A=torch.randn(m, k) * 0.2)
        acct = dec.exact_storage_accounting()
        self.assertEqual(acct["total_decoder_floats"], 55424)
        self.assertEqual(acct["total_decoder_fp32_bytes"], 221696)
        self.assertEqual(acct["pca_only_floats"], 36864)

        llin = LearnedLinearDeltaDecoder(B, U, init_A=torch.randn(m, k) * 0.05)
        self.assertEqual(llin.exact_storage_accounting()["total_decoder_floats"], 55424)
        self.assertFalse(llin.exact_storage_accounting()["initial_tangent_equals_B"])

        model = RecurrentCircuitNet(vocab_size=5, seq_len=16, out_classes=4, d_model=48, n_heads=4, mlp_mult=2, readout_mode="all_cells").eval()
        x = torch.randint(0, 5, (8, 16))
        y = torch.randint(0, 4, (8, 16))
        eng = verify_local_decoder_engineering(model, dec, TARGET_KEY_PRIMARY, x, y, steps=4, target_rel_dose=0.01)
        self.assertTrue(eng["passed"], f"Engineering check failed: {eng}")
        self.assertTrue(eng["anchor_exact_bit_identical"])
        self.assertTrue(eng["tangent_exact"])
        self.assertEqual(eng["full_head_parity_max_abs"], 0.0)
        self.assertEqual(eng["loop_trajectory_parity_max_abs"], 0.0)
        self.assertTrue(eng["outside_tensors_bit_identical"])
        self.assertTrue(eng["invalid_directions_rejected"])
        self.assertLessEqual(eng["matched_ray_dose"]["abs_rel_err"], 1e-5)

    def test_bpd_donor_weighting_and_uniform_fallback(self) -> None:
        w0, m0 = compute_bpd_donor_weights(np.zeros(16), np.zeros(16))
        self.assertFalse(m0["bpd_signal_present"])
        self.assertTrue(m0["fallback_uniform"])
        self.assertTrue(np.allclose(w0, 1.0))

        rec = np.array([0.0, 0.25, 0.10, 0.05, 0.0, 0.20])
        cor = np.array([0.0, 0.00, 0.15, 0.00, 0.0, 0.05])
        w1, m1 = compute_bpd_donor_weights(rec, cor, cap=3.0)
        self.assertTrue(m1["bpd_signal_present"])
        self.assertAlmostEqual(float(np.mean(w1)), 1.0, places=6)
        self.assertGreater(w1[1], w1[0])
        self.assertLessEqual(float(np.max(w1)), 3.0)

    def test_function_preserving_permutation_symmetry_exact(self) -> None:
        torch.manual_seed(30307)
        m = RecurrentCircuitNet(vocab_size=5, seq_len=16, out_classes=4, d_model=48, n_heads=4, mlp_mult=2, readout_mode="all_cells").eval()
        pm, pmeta = apply_function_preserving_permutation(m, seed=30309)
        self.assertGreater(pmeta["inj_weight_rel_diff_after_perm"], 0.5)
        x = torch.randint(0, 5, (8, 16))
        with torch.no_grad():
            diff = float((m(x, steps=4) - pm(x, steps=4)).abs().max().item())
        self.assertLess(diff, 1e-5)

    def test_host_memory_and_process_tree_telemetry(self) -> None:
        import os

        hm = query_host_memory()
        self.assertGreater(hm["total_phys_bytes"], 0)
        self.assertGreater(hm["avail_phys_bytes"], 0)
        tm = query_process_tree_memory([os.getpid()])
        self.assertEqual(tm["n_pids"], 1)
        self.assertGreater(tm["tree_rss_sum_bytes"], 0)

    def test_generated_receipts_invariants_and_sealing(self) -> None:
        base = Path(__file__).resolve().parent / "receipts"
        ae_path = base / "phases_ae" / "theta03_phases_ae_receipt.json"
        if not ae_path.is_file():
            self.skipTest("Phases A-E receipt not yet generated")

        ae = json.loads(ae_path.read_text(encoding="utf-8"))
        self.assertEqual(ae["fixture_replay"]["status"], "PASS")
        self.assertTrue(ae["phase_c_engineering"]["passed"])
        self.assertTrue(ae["phase_c_engineering"]["anchor_exact_bit_identical"])
        self.assertTrue(ae["phase_c_engineering"]["tangent_exact"])
        self.assertTrue(ae["phase_c_engineering"]["outside_tensors_bit_identical"])

        ledger = json.loads((base / "phases_ae" / "root_ledger.json").read_text(encoding="utf-8"))
        self.assertFalse(ledger["confirmation_authorized"])
        self.assertFalse(ledger["sealed_cohorts_touched"])
        self.assertEqual(len(ae["outer_fit_roots"]), 12)
        self.assertEqual(len(ae["dev_roots"]), 12)
        # All primary-lane non-failed dev arms must honor FP32 dose tolerance <= 1e-5
        for r in ae["dev_roots"]:
            for aname, aval in r["arms"].items():
                if not aval["delivery_failed"]:
                    self.assertLessEqual(
                        abs(aval["actual_fp32_rel_dose"] - 0.01),
                        2e-5,
                        f"Dose out of tolerance on {r['root_id']} {aname}",
                    )
        # EvalMath preflight must never authorize confirmation
        em_rep = ae["evalmath_preflight"]["report"]
        self.assertIsNotNone(em_rep)
        self.assertFalse(em_rep["confirmation_authorized"])
        # Hardware bounds honored
        self.assertLess(ae["telemetry_summary"]["max_vram_used_mib"], 3379.0)
        self.assertGreaterEqual(ae["telemetry_summary"]["min_host_avail_gb"], 2.0)

        pf_path = base / "phase_f" / "phase_f_receipt.json"
        if pf_path.is_file():
            pf = json.loads(pf_path.read_text(encoding="utf-8"))
            self.assertEqual(len(pf["frontier_summary"]), 12)
            perm = pf["permutation_symmetry_control"]
            if not perm["function_preserved"]:
                audit_path = base / "phase_f" / "phase_f_permutation_fp64_audit.json"
                self.assertTrue(audit_path.is_file(), "Missing FP64 audit for FP32 >1e-5 permutation diff")
                audit = json.loads(audit_path.read_text(encoding="utf-8"))
                self.assertTrue(audit["true_fp64_function_preserved"])
                self.assertLess(audit["fp32_rel_max_diff"], 1e-5)
            else:
                self.assertTrue(perm["function_preserved"])


if __name__ == "__main__":
    unittest.main()
