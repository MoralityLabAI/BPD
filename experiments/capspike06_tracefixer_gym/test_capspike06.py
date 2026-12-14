"""CAPSPIKE-06 Offline CPU Unit Tests (`0 MiB` GPU VRAM, `$0.00` API spend)."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from inky_transfer_and_export_audit import (
    generate_novel_transfer_benchmark,
    score_formatting_vs_reasoning,
    symbolic_solver,
)
from native_ldt_tournament import (
    CompactRecurrentLDT,
    MatchedNonRecurrentMLP,
    generate_stratified_world,
)
from theta_gauge_vpd_study import run_gauge_and_vpd_root


class TestCapspike06(unittest.TestCase):
    def test_stratified_world_class_balance_and_disjoint_splits(self) -> None:
        w = generate_stratified_world(0)
        self.assertEqual(len(w["train"]), 48)
        self.assertEqual(len(w["dev"]), 64)
        self.assertEqual(len(w["test"]), 64)
        # Disjoint state IDs across train/dev/test
        tr_ids = {r["id"] for r in w["train"]}
        dv_ids = {r["id"] for r in w["dev"]}
        te_ids = {r["id"] for r in w["test"]}
        self.assertEqual(len(tr_ids & dv_ids), 0)
        self.assertEqual(len(tr_ids & te_ids), 0)
        self.assertEqual(len(dv_ids & te_ids), 0)
        # Exact 12/16/16 per class and 12 corrupted train labels
        for split, expected_per_c in ((w["train"], 12), (w["dev"], 16), (w["test"], 16)):
            for c in range(4):
                self.assertEqual(sum(1 for r in split if r["y"] == c), expected_per_c)
        self.assertEqual(sum(1 for r in w["train"] if r["y"] != r["noisy"]), 12)

    def test_ldt_and_mlp_matched_parameter_budget(self) -> None:
        p_ldt = sum(p.numel() for p in CompactRecurrentLDT().parameters())
        p_mlp = sum(p.numel() for p in MatchedNonRecurrentMLP().parameters())
        self.assertLess(abs(p_ldt - p_mlp) / max(p_ldt, p_mlp), 0.05)

    def test_theta_gauge_invariance_vs_naive_qr_drift(self) -> None:
        r = run_gauge_and_vpd_root(0)
        self.assertLess(r["algebraic_rel_err_G"], 1e-10)
        self.assertLess(r["algebraic_rel_err_Q"], 1e-10)
        self.assertLess(r["canonical_svd_edit_drift_G"], 1e-10)
        self.assertLess(r["canonical_svd_edit_drift_Q"], 1e-10)
        self.assertGreater(r["naive_qr_edit_drift_G"], 0.1)
        self.assertLess(r["independent_mse"]["correct_conditioning"], r["independent_mse"]["shuffled_conditioning"])

    def test_inky_novel_benchmark_and_format_vs_reasoning_scorer(self) -> None:
        tasks = generate_novel_transfer_benchmark(n_per_variant=8, seed=7)
        self.assertEqual(len(tasks), 16)
        resps = [json.dumps(symbolic_solver(t)) for t in tasks]
        sc = score_formatting_vs_reasoning(resps, tasks)
        self.assertEqual(sc["valid_rate"], 1.0)
        self.assertEqual(sc["exact_rate"], 1.0)
        self.assertEqual(sc["exact_conditional_on_valid"], 1.0)
        # Half invalid JSON, half exact -> valid=0.5, exact=0.5, exact|valid=1.0
        half = [resps[i] if i % 2 == 0 else "truncated {" for i in range(len(tasks))]
        sc2 = score_formatting_vs_reasoning(half, tasks)
        self.assertEqual(sc2["valid_rate"], 0.5)
        self.assertEqual(sc2["exact_rate"], 0.5)
        self.assertEqual(sc2["exact_conditional_on_valid"], 1.0)

    def test_dev01_and_vpd_receipts_preserve_seals(self) -> None:
        for rel in ("dev01/preflight.json", "vpd_gauge_dev01/preflight.json", "inky_transfer_dev01/receipt.json"):
            p = EXP_DIR / rel
            if p.exists():
                d = json.loads(p.read_text(encoding="utf-8"))
                self.assertFalse(d.get("confirmation_authorized", True))


if __name__ == "__main__":
    unittest.main()
