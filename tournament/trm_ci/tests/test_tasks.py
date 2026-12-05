"""Contracts for fresh task splits and native head access, outside study roots."""

from dataclasses import replace
import json
import unittest

import torch

from mechinterp.bpd.experiments.depth_steering_gym.dt03_tasks import public_reachable_policy
from mechinterp.bpd.experiments.depth_steering_gym.worlds import HiddenEndingWorld
from tournament.trm_ci.tasks import (CLASS_OFFSET, NAMESPACE, SUDOKU_BUCKETS, TASKS,
                                     TASK_SPECS, make_cases, story_encoding)
from tournament.trm_ci.teacher import (capture_boundary, fit_teacher, full_probabilities,
                                      init_model, query_logits, story_episode_metrics,
                                      supervised_loss, task_metrics)


FIXTURE_SEED = 901827364555


class TaskContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_all_task_geometry_and_deterministic_identifiers(self):
        for task in TASKS:
            a = make_cases(task, FIXTURE_SEED, 3, "train")
            b = make_cases(task, FIXTURE_SEED, 3, "train")
            self.assertTrue(torch.equal(a.inputs, b.inputs))
            self.assertTrue(torch.equal(a.gold, b.gold))
            self.assertEqual(a.case_ids, b.case_ids)
            self.assertEqual(a.query_positions, TASK_SPECS[task]["query_positions"])
            self.assertTrue(all(NAMESPACE in case_id for case_id in a.case_ids))
            selected = a.select([2, 0])
            self.assertEqual(selected.case_ids, (a.case_ids[2], a.case_ids[0]))
            self.assertTrue(torch.equal(selected.gold, a.gold[[2, 0]]))

    def test_canonical_sudoku_groups_do_not_cross_any_split(self):
        batches = {split: make_cases("sudoku4", FIXTURE_SEED, 16, split)
                   for split in ("train", "discovery", "eval")}
        for split, batch in batches.items():
            self.assertTrue(torch.equal(batch.blank_mask.sum(1), torch.full((16,), 6)))
            self.assertEqual(batch.blank_mask.tolist(), (batch.inputs == 1).tolist())
            self.assertTrue(all(row["canonical_bucket"] in SUDOKU_BUCKETS[split]
                                for row in batch.metadata["case_details"]))
            for other_split, other in batches.items():
                if split != other_split:
                    self.assertFalse(set(batch.group_ids) & set(other.group_ids))
        another = make_cases("sudoku4", FIXTURE_SEED + 1, 16, "eval")
        self.assertFalse(set(batches["train"].group_ids) & set(another.group_ids))

    def test_blank_loss_ignores_clue_logits_and_uses_task_vocab_offset(self):
        batch = make_cases("sudoku4", FIXTURE_SEED, 2, "train")
        logits = torch.zeros((2, 16, 11), requires_grad=True)
        loss = supervised_loss(logits, batch)
        self.assertAlmostEqual(float(loss), float(torch.log(torch.tensor(4.0))), places=6)
        loss.backward()
        self.assertEqual(float(logits.grad[~batch.blank_mask].abs().sum()), 0.0)
        self.assertGreater(float(logits.grad[batch.blank_mask].abs().sum()), 0.0)
        self.assertEqual(float(logits.grad[:, :, :CLASS_OFFSET].abs().sum()), 0.0)
        with self.assertRaisesRegex(ValueError, "blank mask"):
            supervised_loss(logits.detach(), replace(batch, blank_mask=~batch.blank_mask))

    def test_arc_demonstrations_fit_native_vocab_and_program_holdout(self):
        train = make_cases("arc_style", FIXTURE_SEED, 12, "train")
        discovery = make_cases("arc_style", FIXTURE_SEED, 12, "discovery")
        evaluation = make_cases("arc_style", FIXTURE_SEED, 12, "eval")
        self.assertEqual(train.inputs.shape, (12, 127))
        self.assertEqual(train.query_positions, tuple(range(109, 125)))
        self.assertTrue(bool((train.inputs[:, -1] == 0).all()))
        self.assertLessEqual(int(evaluation.inputs.max()), 10)
        self.assertEqual(set(train.metadata["programs"]), {"flip_h", "recolor_1_2"})
        self.assertEqual(set(discovery.metadata["programs"]), {"flip_h", "recolor_1_2"})
        self.assertEqual(set(evaluation.metadata["programs"]), {"rotate_180", "fill_zero"})
        self.assertIn(3, evaluation.metadata["target_colors"])
        self.assertNotIn(3, train.metadata["target_colors"])
        self.assertFalse(set(train.group_ids) & set(evaluation.group_ids))
        model = init_model("arc_style", FIXTURE_SEED)
        _, state, _ = capture_boundary(model, evaluation.select([0]), 1)
        self.assertEqual(full_probabilities(model, state, evaluation.select([0])).shape, (1, 16, 11))

    def test_story_expert_snapshots_are_public_and_episode_reachable(self):
        batch = make_cases("storyworld", FIXTURE_SEED, 24, "train")
        self.assertEqual(len(set(batch.group_ids)), 2)
        self.assertEqual(batch.metadata["unique_input_rows"], 12)
        self.assertTrue(torch.equal(batch.inputs[:12], batch.inputs[12:]))
        for root in (FIXTURE_SEED, FIXTURE_SEED + 1, FIXTURE_SEED + 2):
            world = HiddenEndingWorld(root, "fixture", horizon=12)
            for step in range(12):
                observation = world.observe()
                action = public_reachable_policy({**observation, "horizon": 12})
                self.assertEqual(batch.metadata["case_details"][step]["expert_action"], action)
                changed = dict(observation, secret_cause=999, hidden_gate=999, world_id="different")
                self.assertEqual(story_encoding(observation), story_encoding(changed))
                world.step(action)
            self.assertNotEqual(world.ending(), "unfinished")

    def test_full_head_probabilities_equal_native_lm_head_without_masking(self):
        batch = make_cases("sudoku4", FIXTURE_SEED, 2, "discovery")
        model = init_model("sudoku4", FIXTURE_SEED)
        x_emb, z_h, z_l = capture_boundary(model, batch, 2)
        self.assertEqual(x_emb.shape, (2, 17, 32))
        self.assertEqual(z_l.shape, z_h.shape)
        expected = model.lm_head(z_h)[:, 1:, :].float().softmax(-1)
        actual = full_probabilities(model, z_h, batch)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertTrue(bool((actual[:, :, :2] > 0).all()))
        self.assertEqual(query_logits(model, z_h, batch).shape[-1], 11)

    def test_two_update_native_training_logs_every_supervised_case(self):
        for task in TASKS:
            with self.subTest(task=task):
                model, summary = fit_teacher(task, FIXTURE_SEED, updates=2, batch_size=2)
                self.assertEqual(summary["optimizer_updates"], 2)
                self.assertEqual(summary["training_pool_size"], 128)
                self.assertEqual(summary["supervised_case_exposures"], 4)
                self.assertEqual(len(summary["source_accesses"]), 2)
                training_ids = set(summary["training_case_ids"])
                for access in summary["source_accesses"]:
                    self.assertTrue(set(access["case_ids"]) <= training_ids)
                    self.assertEqual(access["split"], "train")
                batch = make_cases(task, FIXTURE_SEED, 2, "eval")
                metrics = task_metrics(model, batch, depths=(1, 2))
                self.assertEqual(set(metrics["depths"]), {"1", "2"})
                self.assertEqual(len(metrics["depths"]["2"]["per_case"]), 2)
                if task == "sudoku4":
                    self.assertIn("clue_preservation", metrics["depths"]["2"])
                json.dumps({"training": summary, "metrics": metrics}, allow_nan=False)

    def test_terminal_story_eval_reveals_endings_after_twelve_steps(self):
        model = init_model("storyworld", FIXTURE_SEED)
        report = story_episode_metrics(model, FIXTURE_SEED, n=2, depth=1)
        self.assertEqual(report["horizon"], 12)
        self.assertTrue(all(len(row["trajectory"]) == 12 for row in report["episodes"]))
        self.assertTrue(all(not row["ending_read"] for row in report["source_accesses"][:-1]))
        self.assertTrue(report["source_accesses"][-1]["all_worlds_terminal"])
        json.dumps(report, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
