import json
from pathlib import Path
import tempfile
import unittest

import bridge
import gym
import run


def write(path, rows):
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    return path


def fixture(split, bits):
    rows = []
    for i, item in enumerate(run.local_tasks(split, len(bits))):
        record = gym.make_task(split, i)
        rows.append({"root": item["root"], "task_sha256": item["task_sha256"], "completed": True,
                     "answer": "Answer: " + gym.oracle(record["task"])[0] if bits[i] else "invalid"})
    return rows


class TestBridge(unittest.TestCase):
    def test_local_scores_and_duplicate(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d)/"rows.jsonl"
            rows = fixture("dev", [1,0,1,1])
            self.assertEqual([r["reward"] for r in run.score_local(write(f,rows),"dev",4)], [1,0,1,1])
            for bad in (rows[:-1], rows+[rows[0]], fixture("train", [1,0,1,1])):
                with self.assertRaises(ValueError): run.score_local(write(f,bad),"dev",4)

    def test_harvest_train_only(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d)/"rows.jsonl"
            rows = bridge.harvest(write(f,fixture("train",[1,0,1])),3,"local-iq2","a"*64)
            self.assertEqual(len(rows), 2)
            self.assertTrue(all(x["teacher_manifest_sha256"] == "a"*64 for x in rows))
            with self.assertRaises(ValueError): bridge.harvest(write(f,fixture("dev",[1,1,1])),3,"local-iq2","a"*64)

    def test_paired_retention(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            api = []
            for stage, bits in (("base_api", [0,0,0,1]), ("tuned_api",[1,1,1,1])):
                for row, bit in zip(fixture("dev",bits), bits, strict=True):
                    api.append({**row,"stage":stage,"stop_reason":"stop","reward":bit})
            result = bridge.compare(write(p/"api",api), write(p/"base",fixture("dev",[0,0,0,0])),
                                    write(p/"tuned",fixture("dev",[1,1,0,0])), "dev",4)
            self.assertAlmostEqual(result["retention"], 2/3)
            api[0]["reward"] = 1
            with self.assertRaises(ValueError): bridge.compare(write(p/"api",api), p/"base",p/"tuned","dev",4)

    def test_manifest_hash(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            with self.assertRaises(ValueError): run.export_manifest(p)
            (p/"adapter_model.safetensors").write_bytes(b"fixture")
            row = run.export_manifest(p)["files"][0]
            self.assertEqual(row["bytes"], 7)
            self.assertEqual(row["sha256"], run.file_hash(p/row["path"]))


if __name__ == "__main__":
    unittest.main()
