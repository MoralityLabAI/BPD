#!/usr/bin/env python3
"""Unit tests for BAE-CORPUS-02 (CPU-pure, zero GPU or sealed cohort access)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
BC01_DIR = HERE.parent / "bae_corpus_01"
for _p in (HERE, BC01_DIR):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from h2_basil_qwen_ctx_ablations import FlexibleCoda, build_coda_attn_mask  # noqa: E402
from h3_cue_ablated_farm_and_extract import CUE_ABLATED_SEED_BAND, make_cue_ablated_root  # noqa: E402


class TestBaeCorpus02(unittest.TestCase):
    def test_seed_band_disjoint_from_bc01_sealed(self) -> None:
        lo, hi = CUE_ABLATED_SEED_BAND
        self.assertGreater(lo, 1180128)
        self.assertEqual(hi - lo + 1, 64)

    def test_polarity_swap_preserves_numbers_flips_label(self) -> None:
        for seed in (1190001, 1190002, 1190003, 1190004):
            plays = {p["slot"]: p for p in make_cue_ablated_root(seed)}
            self.assertEqual(set(plays.keys()), {"canon", "swap_rule_polarity", "cf_numeric_flip", "redact_decisive_unk"})
            c, sw, cf, u = plays["canon"], plays["swap_rule_polarity"], plays["cf_numeric_flip"], plays["redact_decisive_unk"]
            self.assertNotEqual(c["label"], sw["label"])
            self.assertNotEqual(c["label"], cf["label"])
            self.assertEqual(u["label"], "UNKNOWN")
            # Exact same digits appear in canon and swap_rule_polarity!
            dig_c = "".join(ch for ch in c["prompt"] if ch.isdigit())
            dig_s = "".join(ch for ch in sw["prompt"] if ch.isdigit())
            self.assertEqual(dig_c, dig_s)

    def test_coda_attention_masks_and_shapes(self) -> None:
        dev = torch.device("cpu")
        self.assertIsNone(build_coda_attn_mask(4, 16, "full_bidirectional", dev))
        m_last = build_coda_attn_mask(4, 16, "last_tok_cross_visit_only", dev)
        # Non-final key column (p=0, idx=0) must be masked for final token (idx=15).
        self.assertTrue(bool(m_last[15, 0].item()))
        self.assertFalse(bool(m_last[15, 15].item()))
        m_sv = build_coda_attn_mask(4, 16, "same_visit_only", dev)
        self.assertTrue(bool(m_sv[16, 15].item()))  # cross-visit blocked
        self.assertFalse(bool(m_sv[16, 16].item()))
        x = torch.randn(2, 4, 8, 16)
        for mode in ("full_causal", "full_bidirectional", "mean_pool_visit_attn", "token_shuffled_pos", "same_visit_only", "last_tok_cross_visit_only", "near_only_w4", "far_only_0_11_plus_last"):
            mod = FlexibleCoda(16, 4, 8, mode=mode, d_model=16)
            xh, mh = mod(x)
            self.assertEqual(xh.shape, (2, 4, 16))
            self.assertEqual(mh.shape, (2,))


if __name__ == "__main__":
    unittest.main()
