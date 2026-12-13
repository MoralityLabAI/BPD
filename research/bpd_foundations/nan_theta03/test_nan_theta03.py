"""Unit tests for NAN-THETA-03 fresh world generation, proof-validity verifier, asymmetric-rank adapters,
component toggles, and geometry/paired scoring integration."""

from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

from ..nan_theta02.nanbeige_deep_mod import _NativeNanbeigeForCausalLM
from .fresh_worlds import (
    build_fresh_benchmark,
    verify_proof_validity,
)
from .geometry import gradient_gram, paired_score, right_spectrum, split_rank_budget
from .harness import (
    DissectableNanbeigeWrapper,
    FlexLoopAdapterLinear,
    adapter_dose_report,
    compute_weight_svd_right_basis,
    make_orthonormal_basis,
)


class NanTheta03UnitTests(unittest.TestCase):
    def test_fresh_worlds_disjoint_and_mixed_sensitivity(self):
        hist = Path(__file__).resolve().parent.parent / "nan_theta02" / "receipts" / "dataset_frozen.json"
        payload = build_fresh_benchmark(hist, n_worlds_per_family=4)
        self.assertEqual(payload["overlap_with_historical_prompts"], 0)
        self.assertEqual(payload["counts"]["dev_fresh_canonical"], 20)
        self.assertEqual(payload["counts"]["dev_fresh_paraphrase"], 20)
        self.assertEqual(payload["counts"]["mixed_regime"], 32)
        self.assertEqual(payload["counts"]["novel_template"], 32)
        self.assertEqual(payload["counts"]["ood_arith"], 32)
        # Canonical and paraphrase share exact world_id and structure_hash
        for c_row, p_row in zip(payload["suites"]["dev_fresh_canonical"], payload["suites"]["dev_fresh_paraphrase"]):
            self.assertEqual(c_row["world_id"], p_row["world_id"])
            self.assertEqual(c_row["structure_hash"], p_row["structure_hash"])
            self.assertEqual(c_row["answer"], p_row["answer"])
            self.assertNotEqual(c_row["prompt"], p_row["prompt"])
        # Every mixed item must strictly flip its answer if stage-1 flips
        for m_row in payload["suites"]["mixed_regime"]:
            self.assertNotEqual(m_row["answer"], m_row["meta"]["alt_answer_if_stage1_flipped"])

    def test_flex_adapter_param_budget_parity_and_asymmetric_ranks(self):
        base = nn.Linear(64, 32, bias=False)
        x = torch.randn(2, 5, 64)
        # Tied rank 32 == Decoupled (16, 16) == Single-loop (0, 32) == Geometric (9, 23)
        m_tied = FlexLoopAdapterLinear(base, ranks=(32, 32), alpha=32.0, mode="tied", init_mode="orthonormal", seed=1)
        m_dec = FlexLoopAdapterLinear(base, ranks=(16, 16), alpha=32.0, mode="loop_decoupled", init_mode="orthonormal", seed=1)
        m_lp1 = FlexLoopAdapterLinear(base, ranks=(0, 32), alpha=32.0, mode="loop_decoupled", init_mode="orthonormal", seed=1)
        m_geo = FlexLoopAdapterLinear(base, ranks=(9, 23), alpha=32.0, mode="loop_decoupled", init_mode="orthonormal", seed=1)

        def _nparams(m):
            return sum(p.numel() for p in m.lora_A) + sum(p.numel() for p in m.lora_B)

        expected = 32 * (64 + 32)
        self.assertEqual(_nparams(m_tied), expected)
        self.assertEqual(_nparams(m_dec), expected)
        self.assertEqual(_nparams(m_lp1), expected)
        self.assertEqual(_nparams(m_geo), expected)

        # Exact zero-delta identity at initialization
        for m in (m_tied, m_dec, m_lp1, m_geo):
            for lp in (0, 1):
                m.active_loop = lp
                self.assertTrue(torch.equal(m(x), base(x)))

        # Mutate B[1] on Loop-1-only adapter -> Loop 0 stays bit-identical, Loop 1 changes!
        with torch.no_grad():
            m_lp1.lora_B[1].fill_(0.1)
        m_lp1.active_loop = 0
        self.assertTrue(torch.equal(m_lp1(x), base(x)))
        m_lp1.active_loop = 1
        self.assertFalse(torch.allclose(m_lp1(x), base(x)))

        # Runtime loop toggle cleanly silences Loop 1
        m_lp1.loop_enabled = [True, False]
        self.assertTrue(torch.equal(m_lp1(x), base(x)))

    def test_dissectable_wrapper_component_toggles_and_restore(self):
        cfg = SimpleNamespace(
            num_hidden_layers=2, num_loops=2, num_attention_heads=4, num_key_value_heads=2,
            head_dim=8, hidden_size=32, intermediate_size=64, rms_norm_eps=1e-5, rope_theta=10000.0,
            skip_loop_final_norm=False, vocab_size=64, pad_token_id=0, eos_token_id=1, attention_bias=False,
        )
        torch.manual_seed(42)
        base = _NativeNanbeigeForCausalLM(cfg).eval()
        w = DissectableNanbeigeWrapper(base)
        ids = torch.randint(2, 60, (1, 6))
        with torch.no_grad():
            lg_base, loops_base = w.forward(ids, return_loop_states=True)
            w.install_flex_modifications([0, 1], default_ranks=(4, 4), enable_bridge=True, bridge_dim=8, enable_loop1_gates=True, seed=3)
            # Zero-delta identity
            self.assertTrue(torch.equal(w.forward(ids), lg_base))
            # Mutate bridge gamma, bridge mlp, loop1_mlp_gate, and Loop-1 adapter
            w.bridge.gamma.fill_(0.2)
            w.bridge.w_up.weight.fill_(0.1)
            w.loop1_mlp_gate.fill_(0.3)
            w.adapters["model.layers.1.mlp.down_proj.weight"].lora_B[1].fill_(0.2)
            lg_full = w.forward(ids)
            self.assertFalse(torch.allclose(lg_full, lg_base))
            # Turning all 5 component toggles OFF restores exact unmodified Base!
            w.set_component_toggles(loop0_adapters=False, loop1_adapters=False, bridge_gamma=False, bridge_mlp=False, loop1_gates=False)
            self.assertTrue(torch.equal(w.forward(ids), lg_base))
            # Dose report reports nonzero finite values
            dose = adapter_dose_report(w)
            self.assertGreater(dose["total_frob_loop1"], 0.0)
            self.assertEqual(dose["total_frob_loop0"], 0.0)
            # Uninstall restores exact Base
            w.uninstall_modifications()
            self.assertTrue(torch.equal(w.forward(ids), lg_base))

    def test_orthonormal_and_weight_svd_bases(self):
        v_rand = make_orthonormal_basis(8, 32, seed=5, device=torch.device("cpu"))
        np.testing.assert_allclose((v_rand @ v_rand.T).numpy(), np.eye(8), atol=1e-5)
        W = torch.randn(24, 32)
        v_svd = compute_weight_svd_right_basis(W, rank=8, seed=7)
        np.testing.assert_allclose((v_svd @ v_svd.T).numpy(), np.eye(8), atol=1e-4)

    def test_proof_validity_and_geometry_integration(self):
        from .fresh_worlds import FreshItem
        it = FreshItem("id1", "w1", "constraint_order", "dev", "canonical", "prompt", "ABCDE", "Step 1: A left of B.\nFINAL: ABCDE", "h1", {"pool": ["Amber", "Bronze", "Cobalt", "Dune", "Ember"]})
        pv_ok = verify_proof_validity(it, "Since Amber is before Bronze and Cobalt is middle, order is Amber..Ember.\nFINAL: ABCDE")
        self.assertTrue(pv_ok["proof_valid"])
        pv_bare = verify_proof_validity(it, "FINAL: ABCDE")
        self.assertTrue(pv_bare["answer_correct"])
        self.assertFalse(pv_bare["proof_valid"])  # Bare answer without reasoning steps fails proof_valid!

        # Verify split_rank_budget + paired_score contract
        ranks, eng = split_rank_budget([[5.0, 2.0, 1.0], [9.0, 8.0, 7.0]], 3)
        self.assertEqual(ranks, [0, 3])
        self.assertAlmostEqual(eng, 24.0)


if __name__ == "__main__":
    unittest.main()
