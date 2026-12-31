#!/usr/bin/env python3
"""Unit tests for BAE-HARDEN-01 Paired Semantic-Binding Tournament."""
from __future__ import annotations

import os
import unittest

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import torch

torch.set_num_threads(1)

from bc01_train_farm import EXPECTED_PR453_TRAIN_JSONL_SHA256, generate_bc01_train_only
from checkpoint_utils import (
    PINNED_ARMS,
    PROTECTED_SEALED_RESERVES_13,
    build_qwen35_24l_schedule,
    guard_no_sealed_path,
)
from semantic_binding_cohort import generate_split, verify_disjointness
from stats_and_power import (
    compute_power_sample_size,
    evaluate_predictions_by_root,
    nested_loop_interaction_contrast,
    paired_root_comparison,
)
from wire_codecs import (
    BUDGET_SPECS,
    build_codec_by_name,
    pack_dense_fp16,
    pack_sparse_u16_fp16,
    unpack_dense_fp16,
    unpack_sparse_u16_fp16,
)


class TestBaeHarden01SemanticBinding(unittest.TestCase):
    def test_schedule_fingerprints_match_pinned_specs(self) -> None:
        q0 = build_qwen35_24l_schedule("Q0")
        q1 = build_qwen35_24l_schedule("Q1")
        q2 = build_qwen35_24l_schedule("Q2")
        self.assertEqual(q0["num_visits"], 24)
        self.assertEqual(q1["num_visits"], 44)
        self.assertEqual(q2["num_visits"], 44)
        self.assertEqual(q1["fingerprint"], "3df0c8f88f54cd49ed9db99e0ab2e7851e95067082e245faba59152bcedf042b")
        self.assertEqual(q2["fingerprint"], "2d5b9a5cc3b89a973f445eec510cb29691ed0302c905f06ae2bc3b960d2b3029")
        self.assertEqual(set(PINNED_ARMS.keys()), {"stock_qwen08b", "30m_q1_ord", "30m_q2_ord"})

    def test_custody_seal_blocks_all_13_reserves(self) -> None:
        for tok in PROTECTED_SEALED_RESERVES_13:
            with self.assertRaises(RuntimeError):
                guard_no_sealed_path(f"/tmp/data/{tok}/shard.npz")
        with self.assertRaises(RuntimeError):
            guard_no_sealed_path("data_farm/confirm_sealed_digest_only.json")

    def test_bc01_train_matches_pr453_sha256(self) -> None:
        res = generate_bc01_train_only()
        self.assertEqual(res["n_roots"], 256)
        self.assertEqual(res["n_plays"], 1024)
        self.assertEqual(res["train_jsonl_sha256"], EXPECTED_PR453_TRAIN_JSONL_SHA256)
        self.assertTrue(res["matches_pr453_manifest"])

    def test_semantic_binding_cohort_balance_and_disjointness(self) -> None:
        s_tr = generate_split("sb_train")
        s_cal = generate_split("sb_cal")
        s_pil = generate_split("sb_pilot")
        s_tst = generate_split("sb_confirm", n_roots=48)
        disj = verify_disjointness([s_tr, s_cal, s_pil, s_tst])
        self.assertTrue(disj["disjoint_verified"])
        self.assertGreater(disj["min_seed"], 1_500_000)

        # Verify exact orthogonal balance on 48-root multiple.
        bal = s_tst["balance_audit"]
        self.assertEqual(bal["base_verdict_counts"], {"ACTIVE": 24, "VOID": 24})
        self.assertEqual(bal["base_polarity_inverted_counts"], {"False": 24, "True": 24})
        self.assertEqual(bal["target_lane_idx_counts"], {"0": 24, "1": 24})
        self.assertEqual(bal["op_counts"]["NO_OP"], 144)
        self.assertEqual(bal["op_counts"]["OP_VALUE_FLIP"], 48)
        self.assertEqual(bal["op_counts"]["OP_ALIAS_REBIND"], 48)
        self.assertEqual(bal["op_counts"]["OP_POLARITY_INVERT"], 48)
        self.assertEqual(bal["subtype_counts"]["decoy_value"], 32)
        self.assertEqual(bal["subtype_counts"]["decoy_alias"], 32)
        self.assertEqual(bal["subtype_counts"]["decoy_polarity"], 32)

    def test_exact_wire_byte_packing_all_codecs(self) -> None:
        rng = np.random.default_rng(42)
        x_np = rng.standard_normal((5, 4, 1024)).astype(np.float32)
        m_np = rng.standard_normal((5,)).astype(np.float32)

        # Raw pack/unpack roundtrips.
        buf_d = pack_dense_fp16(np.ones(128, dtype=np.float32), 256)
        self.assertEqual(len(buf_d), 256)
        self.assertEqual(unpack_dense_fp16(buf_d, (128,)).shape, (128,))

        buf_s = pack_sparse_u16_fp16(
            np.arange(64) % 4, np.arange(64), np.ones(64, dtype=np.float32), 256
        )
        self.assertEqual(len(buf_s), 256)
        uv, um, uval = unpack_sparse_u16_fp16(buf_s)
        self.assertEqual(len(uv), 64)

        codecs = (
            "direct_margin_2B",
            "linear_proj_sup",
            "margin_plus_linear_sup",
            "sae_per_visit_sup",
            "sae_shared_sup",
            "mlp_flat_sup",
            "bae_forward_sup",
            "bae_bidir_sup",
        )
        for bkey, bspec in BUDGET_SPECS.items():
            for cname in codecs:
                mod = build_codec_by_name(cname, bkey)
                mod.eval()
                code_q, xh, max_b = mod.wire_eval_np(x_np, m_np, bspec["bytes"], device="cpu")
                expected_max = 2 if cname == "direct_margin_2B" else bspec["bytes"]
                self.assertEqual(max_b, expected_max, f"{cname} @ {bkey}: got {max_b} != {expected_max}")
                self.assertTrue(np.all(np.isfinite(code_q)))
                self.assertTrue(np.all(np.isfinite(xh)))

    def test_root_stats_and_power_analysis(self) -> None:
        # 24 roots x 6 transitions = 144 transitions.
        y_true, y_a, y_b, subs, rids = [], [], [], [], []
        for r in range(24):
            rid = f"r_{r}"
            yt = [1, 2, 3, 0, 0, 0]
            sb = ["target_value", "target_alias", "target_polarity", "decoy_value", "decoy_alias", "rewrite"]
            # A gets 5/6, B gets 4/6 on every root -> exact +1/6 = +0.16667 advantage!
            ya = [1, 2, 3, 0, 0, 1]
            yb = [1, 2, 0, 0, 0, 1]
            y_true.extend(yt)
            y_a.extend(ya)
            y_b.extend(yb)
            subs.extend(sb)
            rids.extend([rid] * 6)
        ev_a = evaluate_predictions_by_root(np.array(y_true), np.array(y_a), subs, rids, n_boot=500)
        self.assertAlmostEqual(ev_a["op_attr_acc"]["mean"], 5.0 / 6.0, places=4)
        self.assertAlmostEqual(ev_a["true_flip_attr_acc"]["mean"], 1.0, places=4)
        self.assertAlmostEqual(ev_a["decoy_reject_rate"]["mean"], 1.0, places=4)
        self.assertAlmostEqual(ev_a["rewrite_reject_rate"]["mean"], 0.0, places=4)

        cmp = paired_root_comparison(
            np.array(y_true), np.array(y_a), np.array(y_b), rids, name_a="A", name_b="B", n_boot=500, n_perm=500
        )
        self.assertAlmostEqual(cmp["delta_mean"], 1.0 / 6.0, places=4)
        self.assertTrue(cmp["ci95_strictly_positive"])
        self.assertEqual(cmp["gate_status"], "PASS_PROMOTED_GE_MDE")

        pwr = compute_power_sample_size(0.20, mde=0.08, target_power=0.90)
        self.assertGreaterEqual(pwr["achieved_analytical_power_at_mde"], 0.90)
        self.assertEqual(pwr["n_confirm_recommended"] % 48, 0)

        inter = nested_loop_interaction_contrast(np.full(24, 0.15), np.full(24, 0.02), label_a="Q2", label_b="Q1", n_boot=500)
        self.assertTrue(inter["strictly_positive"])


if __name__ == "__main__":
    unittest.main()
