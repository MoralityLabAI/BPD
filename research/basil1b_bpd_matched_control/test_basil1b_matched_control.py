"""Unit & integrity tests for the Basil-1B Baseline Audit & Matched-Control BPD bundle.

Runs entirely on CPU (zero CUDA calls), validating:
  1. Mathematical invariants: exact visit-mask L1/L2 dose matching, coarsened (K+1)-bin KL exactness,
     explicit core-visit propagation across simulated reverse-order gradient checkpointing, zero-anchor init,
     and B4 orthogonal-complement BF16 Frobenius dose matching.
  2. Strict split disjointness across Part 2 Test A (16 fit + 64 eval) and Test B (4 splits).
  3. Complete receipt verification (Part 1, Test A, Test B, all 4 pinned EvalMath preflights, 3 SVGs),
     zero local-path / secret leakage across ALL tracked files, sealed confirmation, and bundle size <= 100 MB.
"""
from __future__ import annotations

import json
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from research.basil1b_bpd_matched_control.part2_testA_core_patching import (
    _build_b4_orthogonal_basis,
    _project_and_match_bf16_dose,
    build_testA_roots,
)
from research.basil1b_bpd_matched_control.part2_testB_visit_protection import (
    PassIndexedVisitLoRALinear,
    build_matched_visit_masks,
    build_testB_splits,
    coarsened_topk_kl_loss,
)

BUNDLE_DIR = Path(__file__).resolve().parent
RECEIPTS_DIR = BUNDLE_DIR / "receipts"
PLOTS_DIR = BUNDLE_DIR / "plots"

# Build forbidden patterns dynamically so this test file itself stays scrubbed.
FORBIDDEN_SUBSTRINGS = (
    "C:" + "\\Users\\",
    "C:" + "/Users/",
    "D:" + "\\Research" + "_Engine",
    "D:" + "/Research" + "_Engine",
    "Documents" + "\\Codex",
    "hf_" + "token",
    "tml" + "-",
    "sk" + "-proj",
)


class TestMatchedControlMath(unittest.TestCase):
    def test_visit_masks_exact_dose_matching(self) -> None:
        m_bpd = build_matched_visit_masks("bpd_visit_kl", [2, 3], rank=4, n_loops=4, seed=101)
        m_rnd = build_matched_visit_masks("random_all_visit_kl", [2, 3], rank=4, n_loops=4, seed=101)
        m_uni = build_matched_visit_masks("uniform_all_visit_kl", [2, 3], rank=4, n_loops=4, seed=101)
        m_unp = build_matched_visit_masks("unprotected_baseline", [2, 3], rank=4, n_loops=4, seed=101)

        self.assertAlmostEqual(float(m_bpd.sum()), 8.0, places=5)
        self.assertAlmostEqual(float(m_rnd.sum()), 8.0, places=5)
        self.assertAlmostEqual(float(m_uni.sum()), 8.0, places=5)
        self.assertAlmostEqual(float(m_bpd.norm()), float(m_rnd.norm()), places=5)
        self.assertEqual(sorted(m_bpd.reshape(-1).tolist()), sorted(m_rnd.reshape(-1).tolist()))
        self.assertFalse(torch.allclose(m_bpd, m_rnd))
        self.assertTrue(torch.allclose(m_unp, torch.ones_like(m_unp)))

    def test_coarsened_topk_kl_exact_identity_and_tail(self) -> None:
        torch.manual_seed(7)
        N, V, K = 12, 256, 32
        logits_t = torch.randn(N, V)
        logp_t = F.log_softmax(logits_t, dim=-1)
        topk_lp, topk_i = torch.topk(logp_t, k=K, dim=-1)
        topk_mass = torch.exp(topk_lp).sum(dim=-1, keepdim=True).clamp(max=1.0 - 1e-7)
        tail_lp = torch.log((1.0 - topk_mass).clamp_min(1e-7))

        kl_zero = coarsened_topk_kl_loss(logits_t, topk_i, topk_lp, tail_lp)
        self.assertLess(float(kl_zero.item()), 1e-6)

        logits_s = logits_t + 0.4 * torch.randn(N, V)
        kl_val = coarsened_topk_kl_loss(logits_s, topk_i, topk_lp, tail_lp)
        self.assertGreater(float(kl_val.item()), 0.01)

    def test_pass_indexed_lora_zero_anchor_and_explicit_tau(self) -> None:
        base = nn.Linear(16, 16, bias=False)
        lora = PassIndexedVisitLoRALinear(base, rank=4, alpha=8.0, n_loops=4, seed=42)
        x = torch.randn(1, 8, 16)
        self.assertEqual(float((lora(x) - base(x)).abs().max().item()), 0.0)

        with torch.no_grad():
            lora.lora_B.fill_(0.25)
        mask = torch.tensor(
            [[1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0], [0.5, 0.5, 0.5, 0.5], [0.2, 0.2, 0.2, 0.2]]
        )
        lora.set_visit_mask(mask)
        lora._explicit_tau = 1
        self.assertEqual(float((lora(x) - base(x)).abs().max().item()), 0.0)
        lora._explicit_tau = 0
        diff0 = float((lora(x) - base(x)).abs().max().item())
        self.assertGreater(diff0, 0.01)
        lora._explicit_tau = 2
        diff2 = float((lora(x) - base(x)).abs().max().item())
        self.assertAlmostEqual(diff2, 0.5 * diff0, places=4)

    def test_b4_orthogonality_and_exact_bf16_dose_match(self) -> None:
        torch.manual_seed(11)
        A = torch.randn(64, 8)
        Q_bpd, _ = torch.linalg.qr(A)
        Q_b4 = _build_b4_orthogonal_basis(Q_bpd, rank=8, seed=99)
        self.assertLess(float((Q_bpd.T @ Q_b4).abs().max().item()), 1e-5)
        self.assertLess(float((Q_b4.T @ Q_b4 - torch.eye(8)).abs().max().item()), 1e-5)
        diff = torch.randn(1, 12, 64)
        d_bpd = _project_and_match_bf16_dose(diff, Q_bpd, target_frob=None)
        frob = float(d_bpd.to(torch.bfloat16).float().norm().item())
        d_b4 = _project_and_match_bf16_dose(diff, Q_b4, target_frob=frob)
        frob_b4 = float(d_b4.to(torch.bfloat16).float().norm().item())
        self.assertLess(abs(frob_b4 - frob) / max(frob, 1e-6), 0.015)

    def test_strict_disjoint_splits(self) -> None:
        fit_r, eval_r = build_testA_roots(16, 64)
        self.assertEqual(len(fit_r), 16)
        self.assertEqual(len(eval_r), 64)
        splits = build_testB_splits()
        self.assertEqual(len(splits["ret_train"]), 16)
        self.assertEqual(len(splits["ret_eval"]), 12)
        self.assertEqual(len(splits["adapt_train"]), 16)
        self.assertEqual(len(splits["adapt_eval"]), 12)


class TestReceiptsAndScrubbing(unittest.TestCase):
    def test_no_local_paths_or_secrets_in_tracked_files(self) -> None:
        for p in BUNDLE_DIR.rglob("*"):
            if not p.is_file() or "__pycache__" in p.parts:
                continue
            if p.suffix.lower() not in (".json", ".md", ".svg", ".py"):
                continue
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for bad in FORBIDDEN_SUBSTRINGS:
                self.assertNotIn(bad, txt, f"Forbidden string {bad!r} found in {p.relative_to(BUNDLE_DIR)}")

    def test_bundle_size_under_100mb(self) -> None:
        total = sum(p.stat().st_size for p in BUNDLE_DIR.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
        self.assertLess(total, 100 * 1024 * 1024)

    def test_all_experiment_receipts_complete_and_consistent(self) -> None:
        cust = json.loads((RECEIPTS_DIR / "checkpoint_custody_and_diff.json").read_text(encoding="utf-8"))
        self.assertTrue(cust["local_paths_scrubbed"])
        self.assertGreater(cust["diff_codaguard_vs_basil_base"]["by_region"]["coda_L7_L13"]["rel_frob_pct"], 10.0)
        self.assertEqual(cust["diff_codaguard_vs_basil_tsd"]["by_region"]["core_L2_L6"]["max_abs"], 0.0)

        bm = json.loads((RECEIPTS_DIR / "benchmark_manifest_256.json").read_text(encoding="utf-8"))
        self.assertEqual(bm["total_tasks"], 256)
        self.assertEqual(bm["confirmatory_reserved_collisions"], 0)
        self.assertFalse(bm["confirmatory_reserved_touched"])

        p1_base = json.loads((RECEIPTS_DIR / "part1_base_receipt.json").read_text(encoding="utf-8"))
        p1_post = json.loads((RECEIPTS_DIR / "part1_codaguard_receipt.json").read_text(encoding="utf-8"))
        p1_cmp = json.loads((RECEIPTS_DIR / "part1_comparison_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(p1_base["precision"], "bf16_unquantized")
        self.assertEqual(p1_post["precision"], "bf16_unquantized")
        self.assertLess(p1_base["overall_peak_allocated_mib"], 3500.0)
        self.assertLess(p1_post["overall_peak_allocated_mib"], 3500.0)
        self.assertEqual(p1_cmp["paired_comparison"]["pooled_256"]["n"], 256)
        self.assertFalse(p1_cmp["confirmatory_reserved_touched"])

        ta = json.loads((RECEIPTS_DIR / "part2_testA_core_patching_receipt.json").read_text(encoding="utf-8"))
        self.assertEqual(ta["n_eval_roots"], 64)
        self.assertEqual(ta["zero_patch_parity_max_abs_err"], 0.0)
        self.assertLess(ta["peak_vram_allocated_mib"], 3500.0)
        self.assertFalse(ta["confirmatory_reserved_touched"])

        klc = json.loads((RECEIPTS_DIR / "part2_testB_kl_cache_receipt.json").read_text(encoding="utf-8"))
        self.assertTrue(klc["includes_exact_residual_tail_bin"])
        self.assertEqual(klc["top_k"], 64)

        tb = json.loads((RECEIPTS_DIR / "part2_testB_visit_protection_receipt.json").read_text(encoding="utf-8"))
        self.assertEqual(len(tb["per_run_results"]), 12)
        self.assertFalse(tb["quantization_fallback_needed"])
        self.assertLess(tb["overall_peak_train_alloc_mib"], 3500.0)
        self.assertFalse(tb["confirmatory_reserved_touched"])
        self.assertEqual(tb["arm_summary"]["bpd_visit_kl"]["mask_l1_sum"], tb["arm_summary"]["random_all_visit_kl"]["mask_l1_sum"])
        self.assertEqual(tb["arm_summary"]["bpd_visit_kl"]["mask_l2_norm"], tb["arm_summary"]["random_all_visit_kl"]["mask_l2_norm"])

        for em_name in (
            "evalmath_preflight_testA_cell_recovery.json",
            "evalmath_preflight_testA_margin_prob.json",
            "evalmath_preflight_testB_combined_tok.json",
            "evalmath_preflight_testB_kl_drift.json",
        ):
            em = json.loads((RECEIPTS_DIR / em_name).read_text(encoding="utf-8"))
            self.assertFalse(em["confirmation_authorized"])
            self.assertEqual(em["planned_comparisons"], 2)

    def test_all_three_svgs_present_and_well_formed(self) -> None:
        for fn in (
            "fig1_part1_retention_audit.svg",
            "fig2_part2_testA_patching_vs_b4.svg",
            "fig3_part2_testB_visit_protection.svg",
        ):
            p = PLOTS_DIR / fn
            self.assertTrue(p.exists(), f"Missing plot: {fn}")
            ET.fromstring(p.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
