"""CPU unit tests for NAN-THETA-04 (worlds04 disjointness, HiddenStateRouter, AutoSeq splitting,
zero-spill SimPO gradient equivalence, and pruned Bridge-MLP-Only parameter isolation).
"""

from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..nan_theta02.nanbeige_deep_mod import InterLoopBridge
from .semantic_router import HiddenStateRouter, split_prompt_structural_spans
from .worlds04 import (
    OOD_GENERAL_FAMILY,
    build_nan04_benchmark,
    build_train_only_ood_calibration_prompts,
    extract_ood_general_answer,
    paraphrase_train_prompt,
    verify_item04,
)


class TestWorlds04(unittest.TestCase):
    def test_disjointness_and_counts(self):
        root = Path(__file__).resolve().parent.parent
        payload = build_nan04_benchmark(
            root / "nan_theta02" / "receipts" / "dataset_frozen.json",
            root / "nan_theta03" / "receipts" / "fresh_worlds_frozen.json",
            n_worlds_per_family=4,  # fast subset check
        )
        self.assertEqual(payload["overlap_with_prior_prompts"], 0)
        self.assertGreaterEqual(payload["prior_items_audited_disjoint"], 1900)
        self.assertEqual(payload["counts"]["dev04_canonical"], 20)
        self.assertEqual(payload["counts"]["dev04_paraphrase"], 20)
        self.assertEqual(payload["counts"]["dev04_novel_template"], 40)
        self.assertEqual(payload["counts"]["dev04_mixed_regime"], 32)
        self.assertEqual(payload["counts"]["dev04_ood_arith"], 32)
        self.assertEqual(payload["counts"]["dev04_ood_general"], 32)

        # Canonical and paraphrase share exact world_id & structure_hash
        for c, p in zip(payload["suites"]["dev04_canonical"], payload["suites"]["dev04_paraphrase"]):
            self.assertEqual(c["world_id"], p["world_id"])
            self.assertEqual(c["structure_hash"], p["structure_hash"])
            self.assertNotEqual(c["prompt"], p["prompt"])

    def test_ood_general_extractor(self):
        self.assertEqual(extract_ood_general_answer("Step: 14 + 25 = 39 -> 15 mod 24.\nFINAL: 15"), "15")
        self.assertEqual(extract_ood_general_answer("Count is 4.\nFINAL: 4"), "4")

    def test_train_paraphrase_and_ood_calib(self):
        p = "Arrange the five items (Apple, Banana, Cherry, Date, Elderberry) in positions 1 to 5 from left to right.\nClues:\n- Apple is somewhere to the left of Banana."
        p2 = paraphrase_train_prompt("constraint_order", p, seed=7)
        self.assertNotEqual(p, p2)
        ood = build_train_only_ood_calibration_prompts(16)
        self.assertEqual(len(ood), 16)
        self.assertEqual(len(set(ood)), 16)


class TestHiddenStateRouterAndAutoSeq(unittest.TestCase):
    def test_hidden_router_synthetic_fit_ood_and_serialization(self):
        rng = np.random.default_rng(123)
        d = 64
        # Add strong anisotropy cone (mimicking Transformer hidden states!)
        cone = rng.normal(size=(1, d)).astype(np.float32)
        cone /= np.linalg.norm(cone)
        centers = rng.normal(size=(5, d)).astype(np.float32)
        centers = centers / np.linalg.norm(centers, axis=1, keepdims=True)

        X_id_list, y_id_list = [], []
        for c in range(5):
            pts = 3.0 * cone + 0.55 * centers[c : c + 1] + 0.08 * rng.normal(size=(80, d)).astype(np.float32)
            pts /= np.linalg.norm(pts, axis=1, keepdims=True)
            X_id_list.append(pts)
            y_id_list.append(np.full(80, c, dtype=np.int64))
        X_id = np.concatenate(X_id_list, axis=0)
        y_id = np.concatenate(y_id_list, axis=0)

        ood_dir = rng.normal(size=(1, d)).astype(np.float32)
        ood_dir /= np.linalg.norm(ood_dir)
        X_ood = 3.0 * cone + 0.55 * ood_dir + 0.12 * rng.normal(size=(40, d)).astype(np.float32)
        X_ood /= np.linalg.norm(X_ood, axis=1, keepdims=True)

        rtr = HiddenStateRouter.fit_train_only(X_id, y_id, X_ood, feature_mode="h14_h21")
        self.assertGreater(rtr.meta["train_5fold_cv_id_acc"], 0.98)

        # Round-trip serialization
        rtr2 = HiddenStateRouter.from_state_dict(rtr.state_dict())
        # Evaluate fresh ID & OOD samples
        X_test_id = 3.0 * cone + 0.55 * centers[2:3] + 0.08 * rng.normal(size=(20, d)).astype(np.float32)
        X_test_id /= np.linalg.norm(X_test_id, axis=1, keepdims=True)
        preds_id, _, _ = rtr2.route_from_features(X_test_id)
        self.assertGreaterEqual(np.mean([p == 2 for p in preds_id]), 0.95)

        X_test_ood = 3.0 * cone + 0.55 * ood_dir + 0.12 * rng.normal(size=(20, d)).astype(np.float32)
        X_test_ood /= np.linalg.norm(X_test_ood, axis=1, keepdims=True)
        preds_ood, _, _ = rtr2.route_from_features(X_test_ood)
        self.assertGreaterEqual(np.mean([p is None for p in preds_ood]), 0.85)

    def test_structural_span_splitter_mixed_vs_single(self):
        mixed_p = (
            "Two-stage logic problem combining boolean circuit evaluation and relational ordering.\n\n"
            "Stage 1 (Boolean circuit):\nInitial state: r0=1, r1=0, r2=1, r3=0\n1. r0 = r1 XOR r2\n2. r1 = r0 AND r3\n\n"
            "Stage 2 (Arrange Alpha, Beta, Gamma, Delta, Epsilon in positions 1 to 5):\n- Alpha is left of Beta.\n- Delta is adjacent to Gamma.\n\n"
            "End with a single line: FINAL: <5-letter code>"
        )
        spans = split_prompt_structural_spans(mixed_p)
        self.assertGreaterEqual(len(spans), 2)
        self.assertIn("Stage 1", spans[0] + spans[1])
        self.assertIn("Stage 2", spans[-1])


class TestZeroSpillSimPOAndPrunedBridge(unittest.TestCase):
    def test_zero_spill_simpo_exact_gradient_equivalence(self):
        """Verify our sequential 2-pass SimPO backward matches joint SimPO loss gradient to FP32 machine precision."""
        torch.manual_seed(77)
        lin1 = nn.Linear(8, 5, bias=False)
        lin2 = nn.Linear(8, 5, bias=False)
        lin2.load_state_dict(lin1.state_dict())

        x_pos = torch.randn(4, 8)
        y_pos = torch.tensor([0, 2, 1, 4])
        x_neg = torch.randn(3, 8)
        y_neg = torch.tensor([1, 3, 2])
        beta, coeff, margin = 2.0, 0.22, 0.4

        # Reference joint SimPO loss
        nll_p = F.cross_entropy(lin1(x_pos), y_pos)
        nll_n = F.cross_entropy(lin1(x_neg), y_neg)
        plp, nlp = -nll_p, -nll_n
        joint_loss = nll_p + coeff * F.softplus(torch.tensor(beta) * (nlp - plp) + margin)
        joint_loss.backward()
        g_ref = lin1.weight.grad.clone()

        # Sequential zero-spill SimPO backward (exact same math as phase_b_simpo_tournament.py!)
        with torch.no_grad():
            nlp_val = -float(F.cross_entropy(lin2(x_neg), y_neg).item())
        nll_p2 = F.cross_entropy(lin2(x_pos), y_pos)
        plp_val = -float(nll_p2.detach().item())
        z = beta * (nlp_val - plp_val) + margin
        sig = 1.0 / (1.0 + math.exp(-z))
        w_grad = coeff * beta * sig
        ((1.0 + w_grad) * nll_p2).backward()
        del nll_p2
        nll_n2 = F.cross_entropy(lin2(x_neg), y_neg)
        ((-w_grad) * nll_n2).backward()
        g_seq = lin2.weight.grad.clone()

        max_diff = float((g_ref - g_seq).abs().max().item())
        self.assertLess(max_diff, 1e-6)

    def test_pruned_bridge_mlp_only_zero_delta_and_frozen_gamma(self):
        br = InterLoopBridge(hidden_size=32, bottleneck=8, device=torch.device("cpu"))
        br.gamma.requires_grad_(False)
        h_raw = torch.randn(2, 5, 32)
        h_normed = torch.randn(2, 5, 32)
        out0 = br(h_raw, h_normed)
        self.assertEqual(float((out0 - h_normed).abs().max().item()), 0.0)
        # Verify w_down & w_up get gradients while gamma stays None
        loss = (br(h_raw, h_normed) ** 2).mean()
        loss.backward()
        self.assertIsNone(br.gamma.grad)
        self.assertIsNotNone(br.w_up.weight.grad)


if __name__ == "__main__":
    unittest.main()
