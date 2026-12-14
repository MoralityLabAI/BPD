"""Regression checks for dose matching and recurrent recovery accounting."""

import unittest
from types import SimpleNamespace

import torch

from research.bpd_foundations.wemm_theta01 import run_recurrent_feedback as m


class FeedbackTests(unittest.TestCase):
    def test_theta_basis_excludes_padding_and_keeps_all_physical_columns(self):
        class IdentityTheta:
            def __init__(self):
                self.positions = []

            def encode(self, tokens, position, *, signals):
                self.positions.append(position[0].clone())
                return tokens

            def decode(self, values, position, *, signals):
                self.positions.append(position[0].clone())
                return values

        def prepare(state, _signal):
            weights = state[m.WEIGHT]
            tokens = torch.nn.functional.pad(weights, (0, 3, 0, 1))
            mask = torch.zeros_like(tokens, dtype=torch.bool)
            mask[:weights.shape[0], :weights.shape[1]] = True
            return [SimpleNamespace(tokens=tokens, mask=mask, pos=torch.arange(len(tokens))[:, None], signals={})]

        pipeline = SimpleNamespace(prepare_state=prepare, model=IdentityTheta())
        weight = torch.arange(16, dtype=torch.float32).reshape(4, 4)
        result, singular = m.theta_basis(pipeline, weight, None, None, 1234)
        self.assertEqual(result.shape, (16, m.RANK))
        torch.testing.assert_close(result.T @ result, torch.eye(m.RANK), atol=1e-6, rtol=0)
        self.assertGreater(min(singular), 0)

        pipeline.model.positions.clear()
        positions = torch.arange(64, 68)[:, None]
        shifted, _ = m.theta_basis(pipeline, weight, None, None, 1234, native_positions=positions)
        torch.testing.assert_close(shifted, result)
        self.assertGreater(len(pipeline.model.positions), 1)
        for seen in pipeline.model.positions:
            torch.testing.assert_close(seen, positions)
        with self.assertRaises(ValueError):
            m.theta_basis(pipeline, weight, None, None, 1234, native_positions=positions[:2])

    def test_matched_dose_selects_descent_within_basis(self):
        original = torch.tensor([[8.0, 1.0], [2.0, 3.0]])
        gradient = torch.tensor([[2.0, 4.0], [5.0, 6.0]])
        basis = torch.eye(4)[:, :2]
        result, actual, projected_norm = m.update(original, gradient, basis, 0.05)
        direction = (result - original).flatten()
        self.assertAlmostEqual(actual, 0.05, places=6)
        self.assertAlmostEqual(projected_norm, (2**2 + 4**2)**0.5, places=6)
        self.assertTrue(torch.equal(result[1], original[1]))
        self.assertLess(float(direction @ gradient.flatten()), 0)
        with self.assertRaises(ValueError):
            m.update(original, gradient, torch.zeros(4, 2), 0.05)

    def test_readout_counts_recovery_and_corruption_against_the_same_bayes_target(self):
        reference = torch.tensor([[[0.1, 0.9]], [[0.7, 0.3]], [[0.6, 0.4]]])
        changed = torch.tensor([[[0.9, 0.1]], [[0.1, 0.9]], [[0.6, 0.4]]])
        state = torch.zeros(3, 4)
        baseline = {"prob": reference, "hidden": state}
        readout = {"prob": changed, "hidden": state, "hidden_radius": state.norm(dim=-1),
                   "brier": torch.zeros(3, 1), "initial_loss": torch.zeros(3)}
        metrics = m.readout_metrics(readout, baseline, torch.zeros(3, 1, dtype=torch.long))
        self.assertEqual(metrics["recoveries_by_stage"], [1])
        self.assertEqual(metrics["corruptions_by_stage"], [1])
        self.assertEqual(metrics["correct_by_stage"], [2])

    def test_preflight_consumes_only_one_effect_and_one_sham_per_root(self):
        losses = {"qwen": 0.5, "wemm": 0.4, "random_a": 0.3, "random_b": 0.6}
        roots = [
            {"root": root, "arms": {arm: [{"stage_brier": [loss]}] for arm, loss in losses.items()}}
            for root in range(4)
        ]
        receipt, averages = m.planning_receipt(roots)
        self.assertEqual(len(receipt["pilot"]), 4)
        self.assertEqual(receipt["pilot"][0]["paired_effect"], "0.100000000000")
        self.assertEqual(receipt["pilot"][0]["sham_effects"], ["-0.300000000000"])
        self.assertEqual(averages["wemm"], 0.4)
        self.assertFalse(receipt["heldout_sealed"])


if __name__ == "__main__":
    unittest.main()
