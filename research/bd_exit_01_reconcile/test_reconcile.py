#!/usr/bin/env python3
"""Unit tests for BD-EXIT-01 Reconciliation (targeted JVP cascades, separate 3-gate logic, seal check)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PR487_DIR = HERE.parent / "bd_exit_01"
for _p in (HERE, PR487_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from evaluate_reconcile_gates import paired_root_stats  # noqa: E402
from extract_trajectories_and_jvp import ARM_LADDERS  # noqa: E402
from fit_targeted_jvp_cascades import simulate_cascade_policy  # noqa: E402


class TestReconcile(unittest.TestCase):
    def test_grayzone_invokes_jvp_only_in_band(self) -> None:
        ladder = ARM_LADDERS["30m_q2_ord"]
        # 4 plays x 3 decision steps
        p_cheap = np.array([
            [0.95, 0.95, 0.95],  # above tau_hi=0.8 -> immediate cheap exit, 0 JVP!
            [0.10, 0.10, 0.10],  # below tau_lo=0.3 -> immediate cheap continue to full, 0 JVP!
            [0.50, 0.95, 0.95],  # step 0 in grayzone -> 1 JVP call (vetoed by p_jvp=0.2 < 0.6), step 1 cheap exit!
            [0.50, 0.50, 0.50],  # step 0 in grayzone -> 1 JVP call (approved p_jvp=0.9 >= 0.6) -> exit step 0!
        ], dtype=np.float64)
        p_jvp = np.array([
            [0.1, 0.1, 0.1],
            [0.9, 0.9, 0.9],
            [0.2, 0.1, 0.1],
            [0.9, 0.1, 0.1],
        ], dtype=np.float64)
        disp = np.ones((4, 3), dtype=np.float64)
        data = {
            "pred_exit": np.ones((4, 4), dtype=np.int32),
            "gt_label": np.ones((4,), dtype=np.int32),
            "seq_len": np.full(4, 200, dtype=np.int32),
        }
        cfg = {"cascade_type": "grayzone", "jvp_dirs": 3, "tau_lo": 0.3, "tau_hi": 0.8, "tau_jvp": 0.6}
        sim = simulate_cascade_policy(p_cheap, p_jvp, disp, [0.5, 0.5, 0.5], cfg, data, ladder)
        np.testing.assert_array_equal(sim["chosen_step"], [0, 3, 1, 0])
        np.testing.assert_array_equal(sim["n_jvp_calls"], [0, 0, 1, 1])

    def test_stationary_veto_triggers_on_low_disp(self) -> None:
        ladder = ARM_LADDERS["30m_q2_ord"]
        # Both plays have high p_cheap=0.95 >= tau_certain=0.90; play 0 has high disp (bypass JVP!),
        # play 1 has low disp <= 1.0 * med (triggers stationary-trap JVP veto -> p_jvp=0.2 < 0.7 -> vetoed!)
        p_cheap = np.array([[0.95, 0.95, 0.95], [0.95, 0.10, 0.10]], dtype=np.float64)
        p_jvp = np.array([[0.10, 0.10, 0.10], [0.20, 0.20, 0.20]], dtype=np.float64)
        disp = np.array([[0.80, 0.80, 0.80], [0.20, 0.80, 0.80]], dtype=np.float64)
        data = {
            "pred_exit": np.ones((2, 4), dtype=np.int32),
            "gt_label": np.ones((2,), dtype=np.int32),
            "seq_len": np.full(2, 200, dtype=np.int32),
        }
        cfg = {
            "cascade_type": "stationary_veto",
            "jvp_dirs": 1,
            "tau_propose": 0.5,
            "tau_certain": 0.9,
            "tau_veto": 0.7,
            "disp_gate_mult": 1.0,
        }
        sim = simulate_cascade_policy(p_cheap, p_jvp, disp, [0.5, 0.5, 0.5], cfg, data, ladder)
        np.testing.assert_array_equal(sim["chosen_step"], [0, 3])
        np.testing.assert_array_equal(sim["n_jvp_calls"], [0, 1])

    def test_noninferiority_onesided_bound(self) -> None:
        a = np.ones(40, dtype=np.float64)
        b = np.ones(40, dtype=np.float64)
        b[0] = 0.0  # a beats b slightly
        st = paired_root_stats(a, b, n_boot=2000)
        self.assertGreaterEqual(st["onesided_95_lo"], 0.0)
        self.assertGreaterEqual(st["onesided_95_lo"], st["ci95_lo"])

    def test_prereg_and_frozen_policies_clean(self) -> None:
        pr = json.loads((HERE / "PREREGISTRATION.json").read_text(encoding="utf-8"))
        self.assertEqual(pr["reference_to_beat"]["policy_id"], "ref_no_jvp_ucb05")
        for arm in ("30m_q2_ord", "30m_q1_ord"):
            fp = json.loads((HERE / "receipts" / f"frozen_reconcile_policies_{arm}.json").read_text(encoding="utf-8"))
            self.assertFalse(fp["confirm_split_touched"])

    def test_binary_entropy_fp32_no_nan_on_large_margin(self) -> None:
        import torch
        from benchmark_live_wallclock import _bin_ent_gpu

        for val in (-40.0, -20.0, -16.8, 0.0, 16.8, 20.0, 40.0):
            h = _bin_ent_gpu(torch.tensor(val, dtype=torch.float32))
            self.assertTrue(torch.isfinite(h).item(), f"Non-finite entropy at m={val}: {h}")
            self.assertGreaterEqual(float(h.item()), 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
