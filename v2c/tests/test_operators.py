import copy
import unittest

import numpy as np

from v2c import (OperatorDictionary, RolloutExample, TrainingConfig,
                 TransitionExample, compare_snapshots)


class OperatorTests(unittest.TestCase):
    def test_training_learns_shared_scalar_operations_and_unused_sequence(self):
        model = OperatorDictionary(1, ("grow", "shrink"), 1, seed=4)
        factors = {"grow": 1.1, "shrink": 0.8}
        transitions = [TransitionExample((x,), action, (factor * x,), "source-fixture")
                       for action, factor in factors.items() for x in (-2.0, -1.0, 1.0, 2.0)]
        rollouts = [RolloutExample((1.2,), ("grow", "shrink"), (1.2 * 1.1 * 0.8,), "source-fixture")]
        initial = model.snapshot()
        history = model.train(transitions, rollouts=rollouts,
                              config=TrainingConfig(steps=250, learning_rate=0.08))
        actions = ("shrink", "grow", "grow", "shrink", "grow")
        self.assertAlmostEqual(model.rollout((1.7,), actions)[0], 1.7 * 0.8**2 * 1.1**3, places=7)
        self.assertEqual(history["updates"], 250)
        self.assertEqual(history["n_training_roots"], 1)
        self.assertEqual(history["n_training_rows"], 9)
        self.assertEqual(history["transition_row_evaluations"], 251 * 8)
        self.assertEqual(history["rollout_transition_evaluations"], 251 * 2)
        self.assertEqual(history["native_adapter_status"], "pending")
        self.assertLess(history["checkpoints"][-1]["objective"],
                        history["checkpoints"][0]["objective"] * 1e-6)
        self.assertGreater(compare_snapshots(initial, model.snapshot())["shrink"], 0.05)

    def test_multistep_gradient_matches_finite_differences(self):
        model = OperatorDictionary(2, ("a", "b"), 2, readout=((1.0, -0.2),), seed=13)
        transitions = [TransitionExample((0.4, -0.7), "a", (0.2, -0.3), "fixture")]
        rollouts = [RolloutExample((0.8, -0.5), ("a", "b", "a"), (0.1,), "fixture")]
        prepared_t, prepared_r, _ = model._prepare(transitions, rollouts)
        _, _, gradients = model._loss_and_gradient(prepared_t, prepared_r, 0.7)
        for parameter, gradient in zip((model._gates, model._writes, model._reads), gradients):
            for index in np.ndindex(parameter.shape):
                old = parameter[index]
                parameter[index] = old + 1e-6
                plus = sum(model._loss_and_gradient(prepared_t, prepared_r, 0.7)[:2])
                parameter[index] = old - 1e-6
                minus = sum(model._loss_and_gradient(prepared_t, prepared_r, 0.7)[:2])
                parameter[index] = old
                self.assertAlmostEqual(gradient[index], (plus - minus) / 2e-6, places=7)

    def test_sparsity_update_can_remove_mechanisms(self):
        model = OperatorDictionary(1, ("identity",), 3, seed=1)
        rows = [TransitionExample((1.0,), "identity", (1.0,), "fixture")]
        model.train(rows, config=TrainingConfig(steps=4, learning_rate=0.1, sparsity_weight=2.0))
        np.testing.assert_array_equal(model.snapshot()["component_group_norms"], [0.0, 0.0, 0.0])
        np.testing.assert_array_equal(model.rollout((3.0,), ("identity",) * 12), [3.0])

    def test_snapshot_reports_physical_changes_under_component_permutation(self):
        model = OperatorDictionary(2, ("a", "b"), 3, seed=8)
        first = model.snapshot()
        model._gates = model._gates[:, ::-1].copy()
        model._writes = model._writes[::-1].copy()
        model._reads = model._reads[::-1].copy()
        changes = compare_snapshots(first, model.snapshot())
        self.assertLess(max(changes.values()), 1e-14)
        detached = copy.deepcopy(first)
        detached["gates"][0][0] = 1e6
        self.assertNotEqual(model.snapshot()["gates"][0][0], 1e6)

    def test_fit_rejects_eval_rows_and_invalid_data_before_updates(self):
        model = OperatorDictionary(1, ("a",), 1)
        for row in (TransitionExample((1.0,), "a", (2.0,), "r", "dev"),
                    TransitionExample((1.0,), "other", (2.0,), "r"),
                    TransitionExample((1.0,), "a", (float("nan"),), "r")):
            with self.assertRaises(ValueError):
                model.train([row])
            self.assertEqual(model.updates, 0)
        with self.assertRaises(ValueError):
            model.train([], rollouts=[RolloutExample((1.0,), ("a",), (2.0,), "r")],
                        config=TrainingConfig(rollout_weight=0))

    def test_rollout_only_training_and_readout_contract(self):
        model = OperatorDictionary(1, ("scale",), 1, readout=((2.0,),), seed=3)
        model.train([], rollouts=[RolloutExample((1.0,), ("scale", "scale"), (2.42,), "fixture")],
                    config=TrainingConfig(steps=120, learning_rate=0.025))
        self.assertAlmostEqual(model.rollout((1.0,), ("scale", "scale"))[0], 2.42, places=7)
        np.testing.assert_array_equal(model.rollout((3.0,), ()), [6.0])
        with self.assertRaises(ValueError):
            model.rollout((3.0,), ("unknown",))
        with self.assertRaises(ValueError):
            OperatorDictionary(2, ("a",), 1, readout=((1.0,),))

    def test_determinism_and_factor_norms(self):
        rows = [TransitionExample((1.0, 0.0), "a", (0.8, 0.2), "fixture")]
        models = [OperatorDictionary(2, ("a",), 2, seed=91) for _ in range(2)]
        outputs = [m.train(rows, config=TrainingConfig(steps=7)) for m in models]
        self.assertEqual(outputs[0], outputs[1])
        for field in ("writes", "reads"):
            np.testing.assert_allclose(np.linalg.norm(models[0].snapshot()[field], axis=1), 1.0)

    def test_repeated_training_preserves_cumulative_exposure(self):
        model = OperatorDictionary(1, ("a",), 1)
        config = TrainingConfig(steps=2)
        for root in ("first-root", "second-root"):
            report = model.train([TransitionExample((1.0,), "a", (1.0,), root)], config=config)
        self.assertEqual(report["n_training_roots"], 1)
        cumulative = report["cumulative_exposure"]
        self.assertEqual(cumulative["training_roots"], ["first-root", "second-root"])
        self.assertEqual(cumulative["updates"], 4)
        self.assertEqual(cumulative["n_training_rows"], 2)
        self.assertEqual(cumulative["gradient_evaluations"], 6)

    def test_large_finite_gradients_are_clipped_without_freezing_updates(self):
        model = OperatorDictionary(1, ("a",), 1, seed=0)
        before = model.operators().copy()
        report = model.train(
            [TransitionExample((1e150,), "a", (0.0,), "numeric-fixture")],
            config=TrainingConfig(steps=1, learning_rate=0.01),
        )
        self.assertEqual(report["clipped_updates"], 1)
        self.assertTrue(np.isfinite(model.operators()).all())
        self.assertGreater(float(np.linalg.norm(model.operators() - before)), 0.01)

    def test_numeric_failure_keeps_attempted_access_in_ledger(self):
        model = OperatorDictionary(1, ("a",), 1)
        with np.errstate(over="ignore", invalid="ignore"):
            with self.assertRaises(FloatingPointError):
                model.train([TransitionExample((1e200,), "a", (0.0,), "failed-fixture")],
                            config=TrainingConfig(steps=2))
        ledger = model.training_exposure()
        self.assertEqual(ledger["updates"], 0)
        self.assertEqual(ledger["gradient_evaluations"], 1)
        self.assertEqual(ledger["transition_row_evaluations"], 1)
        self.assertEqual(ledger["training_roots"], ["failed-fixture"])


if __name__ == "__main__":
    unittest.main()
