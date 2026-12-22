"""CPU-only verification unit tests for BASIL-THETA-01.

Validates:
  1. Disjointness & cohort sealing: 0 SHA-256 prompt collisions between train, val, test,
     gauntlet_dev, and sealed `confirmatory_reserved`; confirmatory_reserved never leaked.
  2. Exact packed `[x0; xt]` block-diffusion attention mask causality & block bidirectionality.
  3. Exact McNemar & bootstrap paired evaluation statistics (`paired_eval_stats`).
  4. Thermal safety, VRAM ceiling, and custody invariants across all JSON receipts in `results/`.
  5. SVG plot XML validity (when `plots/` exists).
"""
from __future__ import annotations

import json
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import torch

from .basil_theta_bridge import build_block_diffusion_mask
from .eval_basil import paired_eval_stats
from .eval_datasets import build_basil_theta_datasets, sha256_text

BUNDLE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BUNDLE_DIR / "results"
PLOTS_DIR = BUNDLE_DIR / "plots"


class TestBasilTheta01(unittest.TestCase):
    def test_disjoint_splits_and_confirmatory_sealing(self) -> None:
        ds = build_basil_theta_datasets()
        manifest = ds["manifest"]
        self.assertFalse(manifest["confirmatory_reserved_touched"])
        self.assertTrue(manifest["gauntlet_dev_excluded_from_train_val"])
        self.assertGreaterEqual(manifest["confirmatory_reserved_sealed_count"], 100)
        self.assertEqual(manifest["prompt_collisions_train_vs_all_eval"], 0)
        self.assertEqual(manifest["prompt_collisions_val_vs_test_or_dev"], 0)

        train_h = {it.prompt_sha256 for it in ds["train_items"]}
        val_h = {sha256_text(t.prompt) for tasks in ds["val_tasks"].values() for t in tasks}
        test_h = {sha256_text(t.prompt) for tasks in ds["test_tasks"].values() for t in tasks}
        dev_h = {sha256_text(t.prompt) for tasks in ds["gauntlet_dev"].values() for t in tasks}

        self.assertTrue(train_h.isdisjoint(val_h))
        self.assertTrue(train_h.isdisjoint(test_h))
        self.assertTrue(train_h.isdisjoint(dev_h))
        self.assertTrue(val_h.isdisjoint(test_h))
        self.assertTrue(val_h.isdisjoint(dev_h))
        self.assertTrue(test_h.isdisjoint(dev_h))

    def test_block_diffusion_mask_exact_structure(self) -> None:
        seq_len, block_size = 96, 32
        mask = build_block_diffusion_mask(seq_len, block_size, torch.device("cpu"))
        self.assertEqual(tuple(mask.shape), (1, 1, 2 * seq_len, 2 * seq_len))
        m = mask[0, 0]
        # Top-right (x0 attending to xt) must be strictly False
        self.assertFalse(bool(m[:seq_len, seq_len:].any().item()))
        # Top-left (x0 attending to x0): block-causal (block b attends to <= b)
        self.assertTrue(bool(m[0:32, 0:32].all().item()))
        self.assertFalse(bool(m[0:32, 32:96].any().item()))
        self.assertTrue(bool(m[32:64, 0:64].all().item()))
        self.assertFalse(bool(m[32:64, 64:96].any().item()))
        # Bottom-left (xt attending to x0): strictly earlier clean blocks (b_k < b_q)
        self.assertFalse(bool(m[seq_len : seq_len + 32, 0:96].any().item()))
        self.assertTrue(bool(m[seq_len + 32 : seq_len + 64, 0:32].all().item()))
        self.assertFalse(bool(m[seq_len + 32 : seq_len + 64, 32:96].any().item()))
        # Bottom-right (xt attending to xt): block-diagonal only (b_k == b_q)
        self.assertTrue(bool(m[seq_len : seq_len + 32, seq_len : seq_len + 32].all().item()))
        self.assertFalse(bool(m[seq_len : seq_len + 32, seq_len + 32 :].any().item()))
        self.assertTrue(bool(m[seq_len + 64 :, seq_len + 64 :].all().item()))
        self.assertFalse(bool(m[seq_len + 64 :, seq_len : seq_len + 64].any().item()))

    def test_paired_eval_stats_exact_mcnemar(self) -> None:
        # 10 rescues, 0 regressions out of 16 -> exact two-sided McNemar p = 2 * (0.5^10) = 0.001953125
        base = [0] * 16
        cand = [1] * 10 + [0] * 6
        st = paired_eval_stats(cand, base)
        self.assertEqual(st["rescued"], 10)
        self.assertEqual(st["regressed"], 0)
        self.assertAlmostEqual(st["delta_pp"], 62.5, places=2)
        self.assertAlmostEqual(st["exact_mcnemar_p_two_sided"], 2.0 * (0.5**10), places=6)
        self.assertGreater(st["bootstrap_95ci_pp"][0], 0.0)

    def test_receipts_thermal_and_custody_invariants(self) -> None:
        if not RESULTS_DIR.is_dir():
            self.skipTest("results directory not yet populated")
        receipts = sorted(RESULTS_DIR.glob("*.json"))
        self.assertGreater(len(receipts), 0)
        for rp in receipts:
            data = json.loads(rp.read_text(encoding="utf-8"))
            tel = data.get("telemetry")
            if isinstance(tel, dict) and "max_temp_c" in tel:
                self.assertLess(
                    float(tel["max_temp_c"]),
                    82.0,
                    f"Receipt {rp.name} violated 82C hard thermal ceiling: {tel['max_temp_c']}C",
                )
                self.assertLessEqual(
                    float(tel.get("max_vram_mib", 0.0)),
                    3450.0,
                    f"Receipt {rp.name} violated 3450 MiB VRAM ceiling",
                )
            dm = data.get("dataset_manifest")
            if isinstance(dm, dict):
                self.assertFalse(dm.get("confirmatory_reserved_touched", True))
                self.assertEqual(dm.get("prompt_collisions_train_vs_all_eval", -1), 0)

    def test_svg_plots_valid_xml(self) -> None:
        if not PLOTS_DIR.is_dir():
            self.skipTest("plots directory not yet generated")
        svgs = sorted(PLOTS_DIR.glob("*.svg"))
        if not svgs:
            self.skipTest("no SVG plots yet")
        for sp in svgs:
            root = ET.fromstring(sp.read_text(encoding="utf-8"))
            self.assertTrue(root.tag.endswith("svg"), f"Invalid root tag in {sp.name}: {root.tag}")


if __name__ == "__main__":
    unittest.main()
