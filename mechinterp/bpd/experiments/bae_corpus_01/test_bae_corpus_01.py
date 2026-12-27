#!/usr/bin/env python3
"""Unit tests for BAE-CORPUS-01 (CPU-pure, zero GPU or sealed cohort access)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from data_farm import (  # noqa: E402
    assert_seed_bands_disjoint,
    build_data_farm,
    make_prime_quad,
    make_stagecraft_quad,
)
from observer_tournament import (  # noqa: E402
    ContextualCentipedeCoda,
    LoopedBidirBAE,
    LoopedForwardBAE,
    PerVisitTopKSAE,
    _orth_subspace_scores,
)
from refinery_guards import (  # noqa: E402
    LaptopThermalGuard,
    ThermalGuardConfig,
    verify_local_checkpoint,
)


class TestBaeCorpus01(unittest.TestCase):
    def test_seed_bands_disjoint_from_all_prior(self) -> None:
        res = assert_seed_bands_disjoint()
        self.assertTrue(res["all_disjoint"])
        self.assertEqual(res["nonzero_overlaps"], 0)

    def test_data_farm_verifiers_and_sealed_digest_only(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            m = build_data_farm(out, seed_band_limit=8)
            self.assertEqual(m["within_active_prompt_collisions"], 0)
            self.assertEqual(m["sealed_prompt_overlap"], 0)
            sealed = json.loads((out / "confirm_sealed_digest_only.json").read_text(encoding="utf-8"))
            self.assertTrue(sealed["sealed"])
            self.assertFalse(sealed["opened"])
            self.assertNotIn("prompts", sealed)
            # Confirm every play carries verified receipt and explicit data_layer separation.
            for split in ("train", "cal", "dev"):
                lines = (out / f"{split}.jsonl").read_text(encoding="utf-8").strip().splitlines()
                self.assertGreater(len(lines), 0)
                row = json.loads(lines[0])
                self.assertTrue(row["verifier_receipt"]["verified"])
                self.assertEqual(row["data_layer"], "GENERATED_TASK_DATA_SEPARATE_FROM_ACTIVATIONS")

    def test_stagecraft_and_prime_quad_counterfactuals(self) -> None:
        q_c1 = make_stagecraft_quad(1100001, "test")
        self.assertEqual(len(q_c1), 4)
        self.assertEqual({p["label"] for p in q_c1}, {"ACTIVE", "VOID"})
        q_c4 = make_stagecraft_quad(1100004, "test")
        self.assertEqual({p["label"] for p in q_c4}, {"UNKNOWN"})
        p_se = make_prime_quad(1110001, "test")
        self.assertEqual({p["label"] for p in p_se}, {"ACTIVE", "VOID"})
        p_sy = make_prime_quad(1110004, "test")
        self.assertEqual({p["label"] for p in p_sy}, {"ACTIVE", "VOID"})

    def test_observer_shapes_and_contextual_coda(self) -> None:
        b, v, w, d = 4, 4, 8, 32
        x = torch.randn(b, v, d)
        xw = torch.randn(b, v, w, d)
        vm = torch.ones(b, w, dtype=torch.bool)
        sae = PerVisitTopKSAE(d, v, 16, 4)
        xh, f = sae(x)
        self.assertEqual(xh.shape, (b, v, d))
        self.assertEqual(f.shape, (b, v, 16))
        fb = LoopedForwardBAE(d, 12)
        xh2, z2, m2 = fb(x)
        self.assertEqual(xh2.shape, (b, v, d))
        self.assertEqual(z2.shape, (b, v, 12))
        self.assertEqual(m2.shape, (b,))
        bb = LoopedBidirBAE(d, 6)
        xh3, lh3, z3, m3 = bb(x)
        self.assertEqual(lh3.shape, (b, v, d))
        self.assertEqual(z3.shape, (b, v, 12))
        coda = ContextualCentipedeCoda(d, v, w, d_model=16, n_heads=4, n_layers=2)
        xh4, lh4, z4, m4 = coda(xw, vm)
        self.assertEqual(xh4.shape, (b, v, d))
        self.assertEqual(lh4.shape, (b, v, d))
        self.assertEqual(z4.shape, (b, v, 16))
        self.assertEqual(m4.shape, (b,))

    def test_orth_subspace_separates_ood(self) -> None:
        rng = np.random.default_rng(7)
        basis = rng.standard_normal((4, 32))
        basis /= np.linalg.norm(basis, axis=1, keepdims=True)
        in_tr = rng.standard_normal((40, 4)) @ basis + 0.02 * rng.standard_normal((40, 32))
        in_ev = rng.standard_normal((16, 4)) @ basis + 0.02 * rng.standard_normal((16, 32))
        ood = rng.standard_normal((16, 32))
        s_in = _orth_subspace_scores(in_tr[:, None, :], in_ev[:, None, :], rank=4)
        s_ood = _orth_subspace_scores(in_tr[:, None, :], ood[:, None, :], rank=4)
        self.assertGreater(float(s_ood.mean()), float(s_in.mean()) * 2.0)

    def test_thermal_guard_log_creation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            g = LaptopThermalGuard(
                Path(td) / "t.jsonl",
                ThermalGuardConfig(hard_abort_temp_c=150.0, pause_temp_c=140.0, min_disk_free_gb=0.01, min_ram_avail_mib=64.0),
            )
            rec = g.check("unit_test", force=True)
            self.assertIn("ram_avail_mib", rec)
            self.assertTrue((Path(td) / "t.jsonl").is_file())
            from refinery_guards import StopSignal
            g_strict = LaptopThermalGuard(Path(td) / "t2.jsonl", ThermalGuardConfig(min_disk_free_gb=99999.0))
            with self.assertRaises(StopSignal):
                g_strict.check("disk_guard_check", force=True)


if __name__ == "__main__":
    unittest.main()
