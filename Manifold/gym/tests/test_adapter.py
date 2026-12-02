"""Check the runnable adapter and complete public-task/export/scoring path."""
import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from algebra_gym.adapters import MD02Env, procedural_record
from algebra_gym.cli import export_campaign, load_export, predict_tasks, score_export
from algebra_gym.episodes import generate_episodes
from algebra_gym.groups import make_group
from algebra_gym.operators import fit_bilinear
from algebra_gym.protocol import freeze_campaign
from algebra_gym.splits import make_split
from algebra_gym.settings import DEFAULT_TOKEN_CONFIG, TOKEN_ARMS


class TestMD02Env(unittest.TestCase):
    def setUp(self):
        self.group = make_group("cyclic", 23)
        self.split = make_split(self.group)
        self.rows = generate_episodes(self.group, self.split, "train", lengths=(2, 8), per_length=4)
        self.env = MD02Env(self.group, self.split, "train", self.rows)

    def test_reset_observation_and_info_exclude_answers(self):
        obs, info = self.env.reset(seed=9, options={"index": 0})
        self.assertEqual(obs["id"], self.rows[0]["id"])
        self.assertEqual(set(obs), {"id", "family", "parameter", "group", "initial", "operands"})
        self.assertEqual(set(info), {"id", "index", "partition", "length"})
        obs["operands"][0] = 999
        obs2, _ = self.env.reset(options={"index": 0})
        self.assertNotEqual(obs2["operands"][0], 999)
        a, _ = self.env.reset(seed=42)
        b, _ = self.env.reset(seed=42)
        self.assertEqual(a, b)

    def test_reward_termination_and_reset_contract(self):
        with self.assertRaises(RuntimeError):
            self.env.step(0)
        self.env.reset(options={"index": 0})
        result = self.env.step(self.rows[0]["target"])
        self.assertEqual(result[1:4], (1.0, True, False))
        self.assertTrue(result[4]["correct"])
        with self.assertRaises(RuntimeError):
            self.env.step(0)
        self.env.reset(options={"index": 0})
        result = self.env.step((self.rows[0]["target"] + 1) % self.group.order)
        self.assertEqual(result[1:4], (0.0, True, False))

    def test_invalid_actions_do_not_consume_episode(self):
        self.env.reset(options={"index": 0})
        for action in (True, np.bool_(False), -1, 23, 1.0, "1", None):
            with self.assertRaises(ValueError):
                self.env.step(action)
        self.assertEqual(self.env.step(np.int64(self.rows[0]["target"]))[1], 1.0)
        for options in ({"index": True}, {"index": -1}, {"index": 999}, {"answer": 0}):
            with self.assertRaises(ValueError):
                self.env.reset(options=options)

    def test_constructor_verifies_records_and_partition(self):
        broken = copy.deepcopy(self.rows)
        broken[0]["target"] = (broken[0]["target"] + 1) % self.group.order
        with self.assertRaises(ValueError):
            MD02Env(self.group, self.split, "train", broken)
        with self.assertRaises(ValueError):
            MD02Env(self.group, self.split, "dev", self.rows)
        with self.assertRaises(ValueError):
            MD02Env(self.group, self.split, "train", self.rows + self.rows[:1])
        with self.assertRaises(ValueError):
            MD02Env(self.group, self.split, "train", [])

    def test_verified_procedural_records_reject_dev(self):
        row = procedural_record(self.group, self.split, self.rows[0])
        self.assertEqual(row["completion"], str(self.rows[0]["target"]))
        self.assertEqual(row["trace"], self.rows[0]["trace"])
        self.assertEqual(row["split"], "train")
        self.assertTrue(row["verified"])
        dev = generate_episodes(self.group, self.split, "dev", lengths=(2,), per_length=2)[0]
        with self.assertRaises(ValueError):
            procedural_record(self.group, self.split, dev)


class TestPortableCLI(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.campaign = self.root / "campaign"
        freeze_campaign(self.campaign, {}, [], ())

    def tearDown(self):
        self.temp.cleanup()

    def test_exact_candidate_roundtrip_with_private_references(self):
        output = self.root / "dev"
        receipt = export_campaign(self.campaign, output, "dev", 2)
        self.assertEqual(receipt["count"], 30)
        meta, refs = load_export(output)
        self.assertEqual(meta["partition"], "dev")
        self.assertTrue(all(row["coverage"]["confirm"]["count"] == 0 for row in refs))
        self.assertFalse((output / "training_records.jsonl").exists())
        predictions = self.root / "predictions.jsonl"
        predict_tasks(output / "tasks.jsonl", predictions, "exact")
        result = score_export(output, predictions)
        self.assertEqual(result["accuracy"], 1.0)
        with self.assertRaises(FileExistsError):
            predict_tasks(output / "tasks.jsonl", predictions, "exact")

    def test_train_export_records_and_file_tampering(self):
        output = self.root / "train"
        export_campaign(self.campaign, output, "train", 2)
        metadata, rows = load_export(output)
        self.assertTrue((output / "training_records.jsonl").exists())
        self.assertTrue(all(row["coverage"]["train"]["fraction"] == 1 for row in rows))
        task_path = output / "tasks.jsonl"
        task_path.write_text(task_path.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            load_export(output)

    def test_bilinear_predict_and_group_guard(self):
        output = self.root / "cyclic"
        export_campaign(self.campaign, output, "dev", 2, "C23")
        metadata, _ = load_export(output)
        group = make_group("cyclic", 23)
        model = fit_bilinear(group, metadata["groups"][0]["split"])
        checkpoint = self.root / "bilinear.npz"
        model.save(checkpoint)
        predictions = self.root / "bilinear.jsonl"
        predict_tasks(output / "tasks.jsonl", predictions, "bilinear", checkpoint)
        self.assertEqual(score_export(output, predictions)["accuracy"], 1.0)
        other = self.root / "xor"
        export_campaign(self.campaign, other, "dev", 2, "XOR4")
        with self.assertRaises(ValueError):
            predict_tasks(other / "tasks.jsonl", self.root / "bad.jsonl", "bilinear", checkpoint)

    def test_cli_runs_without_importing_torch(self):
        proc = subprocess.run([sys.executable, "-c", "import sys; import algebra_gym.cli; "
                               "assert 'torch' not in sys.modules; print('numpy_only')"],
                              text=True, capture_output=True, check=True)
        self.assertEqual(proc.stdout.strip(), "numpy_only")
        proc = subprocess.run([sys.executable, "-m", "algebra_gym", "--help"],
                              text=True, capture_output=True, check=True)
        self.assertIn("export", proc.stdout)
        self.assertIn("qualify", proc.stdout)

    def test_freeze_with_torch_import_blocked(self):
        destination = self.root / "numpy_only_campaign"
        code = """import sys
class BlockTorch:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'torch' or fullname.startswith('torch.'):
            raise ImportError('torch intentionally blocked by test')
sys.meta_path.insert(0, BlockTorch())
from algebra_gym.cli import main
main(['freeze', '--output', sys.argv[1], '--steps', '1280', '--seeds', '5'])
assert 'torch' not in sys.modules
"""
        subprocess.run([sys.executable, "-c", code, str(destination)],
                       text=True, capture_output=True, check=True)
        protocol = json.loads((destination / "protocol.json").read_text())
        self.assertEqual(protocol["token_config"]["steps"], 1280)
        self.assertEqual(protocol["token_config"]["eval_every"], 320)
        self.assertEqual(protocol["token_arms"], list(TOKEN_ARMS))
        self.assertEqual(protocol["token_initialization_seeds"], list(range(5)))

    @unittest.skipUnless(importlib.util.find_spec("torch") is not None,
                         "Optional PyTorch unavailable for settings parity check")
    def test_settings_match_token_source(self):
        from algebra_gym.token_model import ARMS
        from algebra_gym.token_train import DEFAULT_CONFIG
        self.assertEqual(TOKEN_ARMS, ARMS)
        self.assertEqual(DEFAULT_TOKEN_CONFIG, DEFAULT_CONFIG)


if __name__ == "__main__":
    unittest.main()
