"""Tiny native fixtures for the BPD-T02 v1 reference; no experiment roots."""

from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from mechinterp.bpd.components import PassMaskSchedule, TiedComponentLinear
from mechinterp.loopscope02.scripts.trm_sudoku import PureSudokuTRM
from tournament.trm_ci.v1_adapter import NativeEdge, SELECTED_MODULES, fit_v1


def fixture():
    with torch.random.fork_rng():
        torch.manual_seed(107)
        teacher = PureSudokuTRM(
            hidden_size=8, num_heads=2, l_layers=1,
            h_cycles=1, l_cycles=1, puzzle_emb_len=1, seq_len=4,
        ).eval()
        inputs = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
        with torch.no_grad():
            x_emb = teacher.encode_inputs(inputs)
            z_h, z_l = teacher.init_states(1)
            z_h, z_l = teacher.act_step(z_h, z_l, x_emb)
            delta_h = torch.zeros_like(z_h[0])
            delta_l = torch.randn_like(z_l[0])
            delta_l[0] = 0
            delta_l = delta_l / delta_l.norm() * 0.5
            deltas = {"clean": (delta_h, torch.zeros_like(delta_l)), "component_plus": (delta_h, delta_l)}
            positions = (0, 2, 3)
            edges = []
            for action, (dh, dl) in deltas.items():
                next_h, next_l = teacher.act_step(z_h + dh, z_l + dl, x_emb)
                probabilities = teacher.lm_head(next_h)[:, 1:, :][:, positions, :].softmax(-1)
                edges.append(NativeEdge(
                    inputs[0].clone(), z_h[0].clone(), z_l[0].clone(), action,
                    next_h[0].clone(), next_l[0].clone(), probabilities[0].clone(), positions,
                ))
        return teacher, edges, deltas, (x_emb, z_h, z_l), positions


class TestV1NativeAdapter(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_fixed_rank_zero_residual_uses_actual_native_bpd(self):
        teacher, edges, deltas, initial, positions = fixture()
        adapter = fit_v1(teacher, edges, deltas, steps=0, rank=1, seed=5)
        self.assertTrue(all(isinstance(adapter.model.get_submodule(n), TiedComponentLinear) for n in SELECTED_MODULES))
        schedules = adapter._schedules(1, 2)
        for schedule in schedules.values():
            self.assertEqual(tuple(schedule.comp_mask.shape), (1, 4, 5, 1))
            self.assertTrue(torch.all(schedule.comp_mask == 1))
            self.assertTrue(torch.all(schedule.delta_mask == 0))
            self.assertIsNone(schedule.routing_mask)
        reconstructed = adapter.predict_probabilities(*initial, "clean", 1, positions)
        self.assertGreater(float((reconstructed[0] - edges[0].next_prob).abs().max()), 1e-5)
        # The same immutable BPD wrappers recover the teacher when a test-only
        # schedule exposes the residual. The adapter's public path uses zero.
        residual = {
            name: PassMaskSchedule(torch.ones(1, 2, 5, 1), torch.ones(1, 2, 5))
            for name in SELECTED_MODULES
        }
        with torch.no_grad(), adapter.bpd.masked_components(residual):
            out_h, _ = adapter.model.act_step(initial[1], initial[2], initial[0])
            full = adapter.model.lm_head(out_h)[:, 1:, :][:, positions, :].softmax(-1)
        torch.testing.assert_close(full[0], edges[0].next_prob, atol=2e-6, rtol=2e-6)
        np.testing.assert_allclose(adapter.predict(*initial, "clean", 2, positions), np.zeros(33), atol=1e-7, rtol=0)
        for wrapper in adapter.bpd.wrappers.values():
            self.assertEqual(wrapper.calls, 4)
        summary = adapter.summary()
        self.assertEqual(summary["residual_bypass"], 0)
        self.assertFalse(summary["learned_ci_network"])
        self.assertEqual(summary["adapter_parameters"], 48)
        self.assertEqual(summary["prediction_forward_calls"], 3)
        self.assertEqual(summary["prediction_act_example_steps"], 5)
        self.assertEqual(summary["prediction_shared_block_example_invocations"], 10)

    def test_fit_preserves_teacher_and_free_runs_without_teacher_queries(self):
        teacher, edges, deltas, initial, positions = fixture()
        before = deepcopy(teacher.state_dict())
        grad_flags = {name: p.requires_grad for name, p in teacher.named_parameters()}
        initial_copy = tuple(t.clone() for t in initial)
        svd_only = fit_v1(teacher, edges, deltas, steps=0, rank=2, seed=6)
        adapter = fit_v1(teacher, edges, deltas, steps=3, batch_size=2, rank=2, seed=6)
        for name, value in teacher.state_dict().items():
            torch.testing.assert_close(value, before[name], atol=0, rtol=0)
        self.assertEqual(grad_flags, {name: p.requires_grad for name, p in teacher.named_parameters()})
        self.assertTrue(any(
            not torch.equal(a, b)
            for a, b in zip(adapter.bpd.component_parameters(), svd_only.bpd.component_parameters())
        ))
        for name, parameter in adapter.model.named_parameters():
            selected = any(name == f"{module}.{factor}" for module in SELECTED_MODULES for factor in ("V", "U"))
            self.assertEqual(parameter.requires_grad, selected)
            if not selected:
                torch.testing.assert_close(parameter, before[name], atol=0, rtol=0)
        # Parent teacher access after fitting is irrelevant to predictions.
        with patch.object(teacher, "act_step", side_effect=AssertionError("teacher future access")):
            effect = adapter.predict(*initial, "component_plus", 3, positions)
            clean = adapter.predict_probabilities(*initial, "clean", 3, positions)
            edited = adapter.predict_probabilities(*initial, "component_plus", 3, positions)
        np.testing.assert_allclose(effect, (edited - clean).reshape(-1).numpy(), atol=1e-7, rtol=1e-6)
        self.assertTrue(np.isfinite(effect).all())
        self.assertEqual(effect.shape, (33,))
        for value, original in zip(initial, initial_copy):
            torch.testing.assert_close(value, original, atol=0, rtol=0)
        summary = adapter.summary()
        self.assertEqual(summary["fit_forward_calls"], 3)
        self.assertEqual(summary["fit_backward_calls"], 3)
        self.assertEqual(summary["fit_optimizer_updates"], 3)
        self.assertEqual(summary["fit_act_example_steps"], 6)
        self.assertEqual(summary["fit_selected_linear_example_invocations"], 24)
        self.assertEqual(summary["native_model_copy_count"], 1)
        self.assertEqual(summary["teacher_continuation_calls"], 0)
        self.assertFalse(summary["ordinary_teacher_oracle_used"])
        self.assertTrue(np.isfinite(summary["fit_loss_last"]))
        checkpoint = adapter.export_state()
        self.assertEqual(checkpoint["native_model_config"]["hidden_size"], 8)
        self.assertEqual(checkpoint["summary"]["fit_optimizer_updates"], 3)
        for name, value in adapter.model.state_dict().items():
            torch.testing.assert_close(checkpoint["model_state_dict"][name], value, atol=0, rtol=0)
        self.assertFalse(any("_registered_wrappers" in name for name in checkpoint["model_state_dict"]))
        for bad_horizon in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                adapter.predict(*initial, "clean", bad_horizon, positions)

