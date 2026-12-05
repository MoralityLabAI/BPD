"""Contract tests use an explicit deterministic fixture, never native score claims."""
import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest

import numpy as np

from gym.capture_ndif import (DEFAULT_VISITS, main, read_public_rows, sha256_bytes, tokenize_rows,
                              visit_address, visit_records, write_capture)
from gym.capture_local import run_paired, validate_bpd_factors, validate_edit


CONFIG = {"num_hidden_layers": 24, "loop_layer_index_start": 6,
          "loop_layer_index_end": 18, "loop_num_passes": 3}


def row(case="c", root="r", split="train"):
    return {"case_id": case, "root_id": root, "split": split, "model_input": "Clue. Answer:"}


class FixtureAdapter:
    """A contract fixture with small vectors, not an Inkling simulation."""
    def describe(self):
        return {"model_id": "unit-test-fixture", "implementation": "deterministic-fixture",
                "checkpoint_sha256": "1" * 64, "tokenizer_sha256": "2" * 64,
                "model_source_sha256": "3" * 64, "hook_convention": "layer_input",
                "capabilities": ["activation_at_invocation"], "hidden_size": 2}

    def run_case(self, prompt, intervention=None):
        h = np.array([0.5, -0.5], dtype=np.float32)
        after = h.copy()
        events = []
        if intervention is not None:
            after += np.asarray(intervention["delta"], dtype=np.float32)
            events = [{"physical_layer": intervention["physical_layer"], "pass": intervention["pass"],
                       "hook": "layer_input", "edited": True}]
        p = np.exp(after.astype(np.float64)); p /= p.sum()
        return {"probabilities": p, "probability_scope": "full_vocabulary", "read_position": 2,
                "native_dtype": "float32", "hook_events": events, "activation_before": h,
                "activation_after": after}


def edit():
    return {"edit_id": "edit-c", "case_id": "c", "prompt_sha256": sha256_bytes(row()["model_input"].encode()),
            "visit": 24, "physical_layer": 12, "pass": 1, "hook": "layer_input",
            "kind": "activation_at_invocation", "delta": [0.125, -0.125]}


class CaptureContractTests(unittest.TestCase):
    def write_rows(self, rows, directory):
        path = Path(directory) / "questions.jsonl"
        path.write_text("\n".join(json.dumps(r) for r in rows))
        return path

    def test_inkling_visit_addresses(self):
        addresses = [visit_address(CONFIG, v) for v in range(48)]
        self.assertEqual(len(set(addresses)), 48)
        self.assertEqual([addresses[v] for v in (5, 6, 17, 18, 29, 30, 41, 42, 47)],
                         [(5, 0), (6, 0), (17, 0), (6, 1), (17, 1), (6, 2), (17, 2), (18, 0), (23, 0)])
        self.assertEqual(len(visit_records(CONFIG, DEFAULT_VISITS)), 10)
        for bad in (-1, 48, True):
            with self.assertRaises(ValueError): visit_address(CONFIG, bad)

    def test_mapping_uses_actual_config(self):
        config = dict(CONFIG, num_hidden_layers=8, loop_layer_index_start=2, loop_layer_index_end=4, loop_num_passes=2)
        self.assertEqual(visit_address(config, 6), (4, 0))
        with self.assertRaises(ValueError): visit_records(config, [3, 1])

    def test_public_schema_blocks_targets(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(len(read_public_rows(self.write_rows([row()], directory))), 1)
            for forbidden in ("gold", "targets", "answer", "latent_state"):
                with self.assertRaises(ValueError):
                    read_public_rows(self.write_rows([dict(row(), **{forbidden: 1})], directory))

    def test_build_capture_dry_run_and_public_split_disjointness(self):
        from gym.build import build
        with tempfile.TemporaryDirectory() as directory:
            bank = Path(directory) / "bank"
            build(bank, counts=(3, 2, 2))
            rows = read_public_rows(bank / "public/all.jsonl")
            hashes = {split: {sha256_bytes(r["model_input"].encode()) for r in rows if r["split"] == split}
                      for split in ("train", "calibration", "evaluation")}
            self.assertFalse(hashes["train"] & hashes["calibration"])
            self.assertFalse(hashes["train"] & hashes["evaluation"])
            self.assertFalse(hashes["calibration"] & hashes["evaluation"])
            out = Path(directory) / "dry-run"
            with redirect_stdout(StringIO()):
                main(["--questions", str(bank / "public/train_calibration.jsonl"), "--out", str(out), "--dry-run"])
            plan = json.loads((out / "capture-plan.json").read_text())
            self.assertEqual(plan["status"], "validated_inputs_only")
            self.assertEqual(plan["cases"], 40)
            self.assertFalse(plan["native_execution"])
            self.assertFalse((out / "capture.npz").exists())

    def test_duplicate_case_and_root_leakage(self):
        with tempfile.TemporaryDirectory() as directory:
            for rows in ([row(), row()], [row(), row("d", split="evaluation")]):
                with self.assertRaises(ValueError): read_public_rows(self.write_rows(rows, directory))

    def test_token_read_position_is_prompt_final(self):
        class Tokenizer:
            def encode(self, prompt, add_special_tokens):
                assert add_special_tokens is False
                return [7, 8, 9]
        tokens, meta = tokenize_rows([row()], Tokenizer())
        self.assertEqual(tokens, [[7, 8, 9]])
        self.assertEqual(meta[0]["read_position"], 2)
        self.assertNotIn("model_input", meta[0])
        with self.assertRaises(ValueError): tokenize_rows([row()], Tokenizer(), 2)

    def test_capture_shape_and_finiteness(self):
        meta = {"rows": [{"case_id": "c"}], "visits": visit_records(CONFIG, [12])}
        with tempfile.TemporaryDirectory() as directory:
            result = write_capture(directory, np.ones((1, 1, 2)), meta)
            self.assertEqual(result["shape"], [1, 1, 2])
            self.assertEqual(len(result["capture_sha256"]), 64)
            for bad in (np.ones((2, 1, 2)), np.array([[[np.nan, 0.]]])):
                with self.assertRaises(ValueError): write_capture(directory, bad, meta)
            with self.assertRaises(ValueError): write_capture(directory, np.ones((1, 1, 2)), meta, targets=np.zeros((1, 1)))

    def test_native_callback_dose_and_sham(self):
        receipt, arrays = run_paired(FixtureAdapter(), row(), edit())
        self.assertTrue(receipt["eligible"])
        self.assertEqual(receipt["sham_full_head_max_abs"], 0.)
        self.assertAlmostEqual(receipt["delivered_l2"], np.linalg.norm(edit()["delta"]))
        self.assertGreater(receipt["final_probability_l1"], 0.)
        self.assertEqual(arrays["clean_probabilities"].shape, (2,))

    def test_wrong_prompt_or_intervention_scope_fails(self):
        with self.assertRaises(ValueError): run_paired(FixtureAdapter(), dict(row(), model_input="Changed"), edit())
        with self.assertRaises(ValueError): validate_edit(dict(edit(), kind="persistent_shared_weight"))

    def test_failed_hook_count_fails(self):
        class Bad(FixtureAdapter):
            def run_case(self, prompt, intervention=None):
                result = super().run_case(prompt, intervention)
                result["hook_events"] *= 2
                return result
        with self.assertRaises(ValueError): run_paired(Bad(), row(), edit())

    def test_genuine_factor_reconstruction_and_byte_lock(self):
        weight = np.eye(2, dtype=np.float32)
        provenance = {"factor_source_sha256": "4" * 64, "checkpoint_sha256": "1" * 64,
                      "weight_sha256": sha256_bytes(weight.tobytes()), "method": "bpd_v2b"}
        result = validate_bpd_factors(weight, weight, weight, np.zeros_like(weight), provenance)
        self.assertEqual(result["reconstruction_max_abs"], 0.)
        with self.assertRaises(ValueError): validate_bpd_factors(weight, weight, weight, weight, provenance)
        with self.assertRaises(ValueError): validate_bpd_factors(weight*2, weight, weight, weight, provenance)


if __name__ == "__main__":
    unittest.main()
