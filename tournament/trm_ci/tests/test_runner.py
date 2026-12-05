"""Exercise receipt plumbing with mocked teachers and constructed observations."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from tournament.trm_ci import runner
from tournament.trm_ci.surrogates import NativeCorpus


class Batch:
    def __init__(self, split, n=2):
        self.inputs = torch.ones((n, 1), dtype=torch.long)
        self.gold = torch.zeros((n, 1), dtype=torch.long)
        self.blank_mask = torch.ones((n, 1), dtype=torch.bool)
        self.query_positions = (0,)
        self.case_ids = tuple(f"{split}-case-{i}" for i in range(n))
        self.group_ids = tuple(f"{split}-group-{i}" for i in range(n))
        self.metadata = {"constructed": True}

    def __len__(self):
        return len(self.case_ids)


class Teacher:
    def state_dict(self):
        return {"constructed_weight": torch.zeros(1)}


class Adapter:
    def __init__(self, family, events, n):
        self.family, self.events, self.n = family, events, n

    def predict(self, *args):
        self.events.append(f"predict:{self.family}")
        return np.zeros((self.n, 11)) if self.family == "v1" else np.zeros(11)

    def summary(self):
        return {"parameter_count": 3, "adapter_parameters": 3,
                "optimizer_updates": 1 if self.family == "v2c" else 0,
                "fit_optimizer_updates": 1, "fit_backward_calls": 1,
                "fit_act_example_steps": 2, "fit_shared_block_example_invocations": 4,
                "prediction_shared_block_example_invocations": 16,
                "training_access": {"gradient_evaluations": 2,
                                    "transition_row_evaluations": 10} if self.family == "v2c" else {}}

    def export_state(self):
        return {"family": self.family, "constructed_parameters": [0.0, 1.0, 2.0]}


class RunnerTests(unittest.TestCase):
    def test_resource_ledger_uses_family_specific_prediction_counters(self):
        training = {"task": "sudoku4", "supervised_case_exposures": 2,
                    "physical_block_calls": 2, "batch_size": 1, "backward_calls": 1,
                    "optimizer_updates": 1, "parameter_count": 1}
        discovery = {"edges": 5, "response_examples": 5, "native_physical_example_calls": 10}
        summary = {"parameter_count": 3, "prediction_step_evaluations": 20,
                   "prediction_transition_evaluations": 0}
        projection = SimpleNamespace(mean=np.zeros(1))
        for family in ("v2", "v2b"):
            usage = runner._resource_usage(family, training, discovery, summary, 0., 0., 0., projection)
            self.assertEqual(usage["forward_calls"], 32)
        summary["prediction_transition_evaluations"] = 14
        summary["training_access"] = {"transition_row_evaluations": 10, "gradient_evaluations": 2}
        summary["decoder_training_rows"] = 5
        usage = runner._resource_usage("v2c", training, discovery, summary, 0., 0., 0., projection)
        self.assertEqual(usage["forward_calls"], 36)
        self.assertEqual(usage["training_examples"], 27)

    def run_constructed_root(self, out, phase="comparison", fail_family=None):
        config = json.loads((runner.HERE / "config.json").read_text())
        config.update(discovery_cases=2, evaluation_cases=2, teacher_updates=1,
                      teacher_batch_size=1, adapter_updates=1, fit_horizons=[1],
                      evaluation_horizons=[1, 2], teacher_task_depths=[1])
        root_id = f"BPD-T02/sudoku4/{phase}-00"
        folder = out / phase / f"{phase}-00"
        events = []
        n = config["evaluation_cases"]
        discovery_batch, evaluation = Batch("discovery"), Batch("eval")
        actions = tuple(runner.ACTION_DOSES)
        probabilities = np.full((len(actions), 11), 1 / 11)
        corpus = NativeCorpus(
            states=np.tile((0., 1.), (len(actions), 1)),
            next_states=np.tile((0.1, 1.), (len(actions), 1)), actions=actions,
            probabilities=probabilities, next_probabilities=probabilities,
            regression_examples=[{"root_id": root_id, "case_id": "discovery-case-0",
                                  "initial_features": [0., 1.], "doses": runner.ACTION_DOSES[action],
                                  "horizon": 1, "response": np.zeros(11)} for action in actions])
        projection = SimpleNamespace(matrix=np.zeros((3, 1)), mean=np.zeros(1), scale=np.ones(1),
                                     transform=lambda value: np.array((0., 1.)))
        audit = {"all_passed": True, "rows": [
            {"case_id": case, "action": action, "full_head_max_abs_error": 0., "delivered_l2": .5,
             "passed": True} for case in evaluation.case_ids for action in runner.EDIT_ACTIONS]}
        training = {"architecture": {"class": "constructed"}, "task": "sudoku4",
                    "parameter_count": 1, "supervised_case_exposures": 2,
                    "physical_block_calls": 2, "batch_size": 1, "backward_calls": 1,
                    "optimizer_updates": 1, "training_case_ids": ["train-case-0"],
                    "training_group_ids": ["train-group-0"]}
        discovery = {"edges": len(actions), "response_examples": len(actions),
                     "native_physical_example_calls": 10, "case_ids": list(discovery_batch.case_ids),
                     "group_ids": list(discovery_batch.group_ids), "dose_audit": audit}
        states = tuple(torch.zeros(n, 1, 1) for _ in range(3))
        deltas = {action: (torch.zeros(1, 1), torch.zeros(1, 1)) for action in actions}

        def cases(task, seed, count, split):
            if split == "eval":
                self.assertEqual({event for event in events if event.startswith("fit:")},
                                 {f"fit:{family}" for family in runner.FAMILIES})
                return evaluation
            return discovery_batch

        def fitted(family):
            events.append(f"fit:{family}")
            if family == fail_family:
                raise RuntimeError("constructed fitting failure")
            return Adapter(family, events, n)

        def check_commitment():
            committed = json.loads((folder / "prediction_commitment.json").read_text())
            self.assertFalse(committed["teacher_future_evaluation_executed"])
            self.assertEqual(set(committed["predictions"]), set(runner.FAMILIES))
            count = n * len(runner.EDIT_ACTIONS) * len(config["evaluation_horizons"])
            self.assertTrue(all(len(rows) == count for rows in committed["predictions"].values()))

        def jacobian(*args):
            check_commitment()
            events.append("jacobian")
            return {(action, horizon): np.zeros(n * 11)
                    for action in runner.EDIT_ACTIONS for horizon in config["evaluation_horizons"]}

        def targets(*args):
            check_commitment()
            self.assertEqual(events[-1], "jacobian")
            events.append("targets")
            clean = np.full((n, 1, 11), 1 / 11)
            effects = np.zeros_like(clean)
            effects[:, :, 0] = .01
            effects[:, :, 1] = -.01
            return {(action, horizon): (effects.copy(), clean.copy(), clean + effects)
                    for action in runner.EDIT_ACTIONS for horizon in config["evaluation_horizons"]}

        metrics = {"depths": {"1": {"token_accuracy": 1., "exact_task_accuracy": 1.}}}
        with patch.multiple(runner,
                            fit_teacher=lambda *args: (Teacher(), training),
                            make_cases=cases,
                            action_directions=lambda *args: (deltas, {}),
                            collect_discovery=lambda *args: (corpus, [0] * len(actions), projection, discovery),
                            capture_boundary=lambda *args: states,
                            audit_dose=lambda *args: audit,
                            fit_v1=lambda *args, **kwargs: fitted("v1"),
                            fit_surrogate=lambda family, *args, **kwargs: fitted(family),
                            local_jacobian_effects=jacobian, target_effects=targets,
                            task_metrics=lambda *args: metrics), redirect_stdout(io.StringIO()):
            result = runner.run_root("sudoku4", root_id, 7, phase, config, folder)
        return result, events, folder, config

    def test_predictions_are_committed_before_privileged_controls_and_targets(self):
        with tempfile.TemporaryDirectory() as temporary:
            result, events, folder, _ = self.run_constructed_root(Path(temporary))
            first_prediction = min(i for i, event in enumerate(events) if event.startswith("predict:"))
            last_fit = max(i for i, event in enumerate(events) if event.startswith("fit:"))
            last_prediction = max(i for i, event in enumerate(events) if event.startswith("predict:"))
            self.assertLess(last_fit, first_prediction)
            self.assertLess(last_prediction, events.index("jacobian"))
            self.assertLess(events.index("jacobian"), events.index("targets"))
            self.assertEqual(result["prediction_commitment_sha256"],
                             runner.sha_file(folder / "prediction_commitment.json"))
            self.assertTrue(all(count == 0 for count in result["failed_cases"].values()))

    def test_failed_fit_retains_every_case_and_worst_loss(self):
        with tempfile.TemporaryDirectory() as temporary:
            result, _, folder, config = self.run_constructed_root(Path(temporary), fail_family="v2b")
            expected = config["evaluation_cases"] * len(runner.EDIT_ACTIONS) * len(config["evaluation_horizons"])
            self.assertEqual(result["failed_cases"]["v2b"], expected)
            self.assertEqual(result["mean_loss"]["v2b"], 4.)
            rows = json.loads((folder / "rows.json").read_text())["v2b"]
            self.assertTrue(all(row["predicted_effect"] is None and row["failure_reason"] for row in rows))

    def test_common_receipts_charge_calibration_and_use_learned_checkpoints(self):
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary)
            comparison, _, folder, config = self.run_constructed_root(out)
            calibration, _, _, _ = self.run_constructed_root(out, phase="calibration")
            runner.write_json(out / "preflight.json", {"constructed": True})
            score = runner.common_receipts(
                "sudoku4", [comparison], [calibration], {"verdict": "REDESIGN_OR_PILOT_ONLY"},
                config, {"source_commit": "a" * 40},
                {"source_hashes": {"tournament/trm_ci/runner.py": "b" * 64}}, out)
            self.assertEqual(score["verdict"], "DEVELOPMENT_DESCRIPTIVE_ONLY")
            self.assertIsNone(score["scientific_winner"])
            for family in runner.FAMILIES:
                receipt = json.loads((out / f"receipt_{family}.json").read_text())
                expected = (comparison["resources"][family]["optimizer_updates"]
                            + calibration["resources"][family]["optimizer_updates"])
                self.assertEqual(receipt["resources"]["optimizer_updates"], expected)
                self.assertIn(calibration["root_id"], receipt["exposure_root_ids"])
                extension = "pt" if family == "v1" else "json"
                self.assertEqual(receipt["model_checkpoints"][comparison["root_id"]],
                                 runner.sha_file(folder / f"{family}.{extension}"))


if __name__ == "__main__":
    unittest.main()
