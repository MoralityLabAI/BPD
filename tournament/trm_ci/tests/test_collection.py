"""Physical-edit and capture checks on small, untrained native fixtures."""

from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from mechinterp.loopscope02.scripts.trm_sudoku import PureSudokuTRM
from tournament.trm_ci.collection import (
    ACTION_DOSES,
    EDIT_ACTIONS,
    StateProjection,
    action_directions,
    audit_dose,
    collect_discovery,
    flat_state,
    local_jacobian_effects,
)
from tournament.trm_ci.tasks import TaskBatch
from tournament.trm_ci.teacher import capture_boundary, full_probabilities


CONFIG = {
    "boundary_depth": 1,
    "fit_horizons": (1, 2),
    "projection_dimensions": 4,
    "projection_scale_floor": 0.05,
    "full_head_parity_tolerance": 1e-6,
}


def fixture():
    with torch.random.fork_rng():
        torch.manual_seed(382741)
        model = PureSudokuTRM(
            hidden_size=16, num_heads=2, l_layers=1,
            h_cycles=1, l_cycles=1, puzzle_emb_len=1, seq_len=4,
        ).eval()
    batch = TaskBatch(
        inputs=torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]], dtype=torch.long),
        gold=torch.zeros((2, 2), dtype=torch.long),
        query_positions=(0, 2),
        blank_mask=torch.ones((2, 2), dtype=torch.bool),
        case_ids=("collection-fixture-0", "collection-fixture-1"),
        group_ids=("collection-fixture-group-0", "collection-fixture-group-1"),
        split="discovery",
    )
    deltas, metadata = action_directions(model, seed=1427)
    return model, batch, deltas, metadata


class CollectionContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_directions_deliver_half_unit_match_h_l_and_preserve_all_head_coordinates(self):
        model, batch, deltas, metadata = fixture()
        states = capture_boundary(model, batch, depth=1)
        report = audit_dose(model, states, deltas, batch.case_ids)
        self.assertEqual(metadata["full_head_rank"], 11)
        self.assertEqual(report["head_coordinates"], list(range(11)))
        self.assertTrue(report["includes_all_positions_and_prefix"])
        self.assertEqual(len(report["rows"]), len(batch) * len(EDIT_ACTIONS))
        self.assertTrue(report["all_passed"])
        for action in EDIT_ACTIONS:
            dh, dl = deltas[action]
            self.assertEqual(float(dh[:model.puzzle_emb_len].abs().sum()), 0)
            self.assertEqual(float(dl[:model.puzzle_emb_len].abs().sum()), 0)
            self.assertAlmostEqual(float(dh.square().sum()), 0.25 * 0.2, places=7)
            self.assertAlmostEqual(float(dl.square().sum()), 0.25 * 0.8, places=7)
            self.assertLess(float((dh @ model.lm_head.weight.detach().T).abs().max()), 1e-6)
            before = model.lm_head(states[1]).detach()
            after = model.lm_head(states[1] + dh).detach()
            torch.testing.assert_close(after, before, rtol=0, atol=1e-6)
        for prefix in ("component", "random"):
            for plus, minus in zip(deltas[prefix + "_plus"], deltas[prefix + "_minus"]):
                torch.testing.assert_close(plus, -minus, rtol=0, atol=0)
        for component, random_direction in zip(deltas["component_plus"], deltas["random_plus"]):
            self.assertLess(abs(float((component * random_direction).sum())), 1e-7)
        for row in report["rows"]:
            self.assertAlmostEqual(row["delivered_l2"], 0.5, delta=5e-6)
            self.assertLessEqual(row["full_head_max_abs_error"], 1e-6)

        # An equal-dose corruption at an unqueried position must still fail.
        bad = {action: tuple(value.clone() for value in pair) for action, pair in deltas.items()}
        dh, dl = bad["component_plus"]
        old_norm = dh.norm()
        dh[2] += 0.5 * model.lm_head.weight[0].detach()
        dh *= old_norm / dh.norm()
        bad_report = audit_dose(model, states, bad, batch.case_ids)
        failed = [row for row in bad_report["rows"] if row["action"] == "component_plus"]
        self.assertTrue(all(abs(row["delivered_l2"] - 0.5) < 5e-6 for row in failed))
        self.assertTrue(all(row["full_head_max_abs_error"] > 1e-6 for row in failed))
        self.assertFalse(bad_report["all_passed"])

    def test_projection_contains_input_and_both_native_states(self):
        model, batch, _, _ = fixture()
        states = capture_boundary(model, batch, depth=1)
        single = tuple(value[0:1].clone() for value in states)
        raw = flat_state(*single)
        block_size = single[0].numel()
        self.assertEqual(raw.size, 3 * block_size)
        for index, value in enumerate(single):
            np.testing.assert_array_equal(raw[index * block_size:(index + 1) * block_size], value.numpy().ravel())
        projection = StateProjection.fit([flat_state(*(value[i:i+1] for value in states)) for i in range(2)],
                                         seed=92, dimensions=4, scale_floor=0.05)
        baseline = projection.transform(raw)
        self.assertEqual(baseline.shape, (5,))
        self.assertEqual(baseline[-1], 1)
        self.assertTrue(np.all(projection.scale >= 0.05))
        for index in range(3):
            changed = [value.clone() for value in single]
            changed[index][0, 1, 0] += 1
            projected = projection.transform(flat_state(*changed))
            self.assertGreater(float(np.linalg.norm(projected[:-1] - baseline[:-1])), 1e-5)
            self.assertEqual(projected[-1], 1)
        exported = projection.export_state()
        self.assertTrue(exported["matrix_is_fixed_random"])
        self.assertIn("x_emb, z_H, z_L", exported["input"])

    def test_discovery_edges_apply_edit_once_and_keep_full_head_targets(self):
        model, batch, deltas, _ = fixture()
        # Collection must not access either held-out target or JVP evaluators.
        with patch("tournament.trm_ci.collection.target_effects", side_effect=AssertionError("future eval targets")), \
             patch("tournament.trm_ci.collection.local_jacobian_effects", side_effect=AssertionError("evaluation Jacobian")):
            corpus, edges, projection, accounting = collect_discovery(
                model, batch, deltas, "collection-fixture-root", CONFIG, projection_seed=82,
            )
        expected_edges = len(batch) * len(ACTION_DOSES) * 2
        self.assertEqual(len(edges), expected_edges)
        self.assertEqual(len(corpus.regression_examples), expected_edges)
        self.assertEqual(corpus.next_probabilities.shape, (expected_edges, 22))
        self.assertEqual(accounting["native_outer_example_calls"], len(batch) + expected_edges)
        self.assertEqual(accounting["native_physical_example_calls"], 2 * (len(batch) + expected_edges))
        self.assertTrue(accounting["dose_audit"]["all_passed"])
        self.assertEqual(set(accounting["case_ids"]), set(batch.case_ids))
        initial = capture_boundary(model, batch, depth=1)
        expected_responses = {}
        edge_index = 0
        with torch.no_grad():
            for i, case_id in enumerate(batch.case_ids):
                single = batch.select([i])
                x, initial_h, initial_l = (value[i:i+1] for value in initial)
                trajectories = {}
                for first_action in ACTION_DOSES:
                    dh, dl = deltas[first_action]
                    h, l = initial_h + dh, initial_l + dl
                    trajectory = {}
                    for step in (1, 2):
                        edge = edges[edge_index]
                        self.assertEqual(edge.action, first_action if step == 1 else "clean")
                        edge_x = model.encode_inputs(edge.inputs[None])
                        np.testing.assert_allclose(
                            corpus.states[edge_index], projection.transform(flat_state(edge_x, edge.z_h, edge.z_l)),
                            atol=1e-10, rtol=1e-10,
                        )
                        h, l = model.act_step(h, l, x)
                        torch.testing.assert_close(edge.next_h, h[0], atol=1e-6, rtol=1e-6)
                        torch.testing.assert_close(edge.next_l, l[0], atol=1e-6, rtol=1e-6)
                        target = full_probabilities(model, h, single)[0]
                        self.assertEqual(target.shape, (2, 11))
                        torch.testing.assert_close(edge.next_prob, target, atol=1e-7, rtol=1e-6)
                        np.testing.assert_allclose(corpus.next_probabilities[edge_index], target.numpy().ravel(), atol=1e-7)
                        np.testing.assert_allclose(
                            corpus.next_states[edge_index], projection.transform(flat_state(x, h, l)),
                            atol=1e-7, rtol=1e-6,
                        )
                        trajectory[step] = target.numpy().ravel()
                        edge_index += 1
                    trajectories[first_action] = trajectory
                for action in ACTION_DOSES:
                    for horizon in (1, 2):
                        expected_responses[(case_id, ACTION_DOSES[action], horizon)] = (
                            trajectories[action][horizon] - trajectories["clean"][horizon]
                        )
        for row in corpus.regression_examples:
            self.assertEqual(row["root_id"], "collection-fixture-root")
            self.assertIn(row["case_id"], batch.case_ids)
            key = (row["case_id"], row["doses"], row["horizon"])
            np.testing.assert_allclose(row["response"], expected_responses[key], atol=1e-7)
            i = batch.case_ids.index(row["case_id"])
            np.testing.assert_array_equal(
                row["initial_features"], projection.transform(flat_state(*(value[i:i+1] for value in initial))),
            )

    def test_batched_jvp_matches_finite_differences_and_independent_examples(self):
        model, batch, deltas, _ = fixture()
        x, h, l = capture_boundary(model, batch, depth=1)
        horizons = (1, 2)
        observed = local_jacobian_effects(model, x, h, l, deltas, batch.query_positions, horizons)
        epsilon = 0.01
        with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
            for horizon in horizons:
                def future(zh, zl):
                    for _ in range(horizon):
                        zh, zl = model.act_step(zh, zl, x)
                    return full_probabilities(model, zh, batch).numpy().reshape(-1)

                for action in ("component_plus", "random_plus"):
                    dh, dl = deltas[action]
                    finite_difference = (
                        future(h + epsilon * dh, l + epsilon * dl)
                        - future(h - epsilon * dh, l - epsilon * dl)
                    ) / (2 * epsilon)
                    self.assertEqual(observed[(action, horizon)].shape, (44,))
                    self.assertGreater(float(np.linalg.norm(finite_difference)), 1e-5)
                    np.testing.assert_allclose(observed[(action, horizon)], finite_difference,
                                               atol=3e-5, rtol=0.02)
                    np.testing.assert_array_equal(
                        observed[(action.replace("plus", "minus"), horizon)], -observed[(action, horizon)],
                    )
        for i in range(2):
            individual = local_jacobian_effects(
                model, x[i:i+1], h[i:i+1], l[i:i+1], deltas, batch.query_positions, horizons,
            )
            for key, value in individual.items():
                np.testing.assert_allclose(observed[key].reshape(2, -1)[i], value, atol=2e-7, rtol=2e-5)

    def test_eval_targets_are_rejected_before_native_or_surrogate_access(self):
        model, batch, deltas, _ = fixture()
        for forbidden_split in ("eval", "train", ""):
            with self.subTest(split=forbidden_split):
                with patch("tournament.trm_ci.collection.capture_boundary") as capture, \
                     patch("tournament.trm_ci.collection.NativeCorpus") as surrogate_input:
                    with self.assertRaisesRegex(ValueError, "discovery"):
                        collect_discovery(
                            model, replace(batch, split=forbidden_split), deltas,
                            "collection-fixture-root", CONFIG, projection_seed=82,
                        )
                    capture.assert_not_called()
                    surrogate_input.assert_not_called()


if __name__ == "__main__":
    unittest.main()
