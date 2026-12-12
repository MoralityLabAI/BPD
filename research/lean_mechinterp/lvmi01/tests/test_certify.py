"""Adversarial tests for the executable integer-model proof boundary."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import certify


def zero_block() -> dict:
    return {
        "attention_weight": [[0] * 4 for _ in range(4)], "attention_bias": [0] * 4,
        "mlp_in_weight": [[0] * 4 for _ in range(8)], "mlp_in_bias": [0] * 8,
        "mlp_out_weight": [[0] * 8 for _ in range(4)], "mlp_out_bias": [0] * 4,
    }


def fixture_model() -> dict:
    """Hand-built correctness fixture, never evidence of training success."""
    first, second, scale = zero_block(), zero_block(), 64
    first["attention_weight"][0][0] = 4 * scale
    first["attention_weight"][1][1] = 4 * scale
    second["mlp_in_weight"][0] = [scale, scale, 0, 0]
    second["mlp_in_weight"][1] = [-scale, -scale, 0, 0]
    second["mlp_out_weight"][2][0] = -scale
    second["mlp_out_weight"][2][1] = -scale
    second["mlp_out_bias"][2] = scale
    return {
        "schema": "LVMI01/integer-transformer/v1", "architecture": "untied",
        "scale": scale, "depth": 2, "d_model": 4, "d_ff": 8, "n_tokens": 4,
        "attention": "uniform_qk_zero", "activation": "relu",
        "arithmetic": "unbounded_integer_floor_division", "blocks": [first, second],
        "head_weight": [0, 0, scale, 0], "head_bias": 0,
    }


class IntegerSemanticsTests(unittest.TestCase):
    def test_negative_division_is_floor(self):
        self.assertEqual(certify.affine(4, [[-1]], [0], [1]), [-1])

    def test_fixture_covers_every_input_and_intervention(self):
        tables = certify.exact_tables(fixture_model())
        self.assertEqual(tables["task_wrong_indices"], [])
        self.assertEqual(tables["interchange_wrong_indices"], [])
        self.assertEqual(tables["clean_logits"], [-64, -64, 64, 64, 64, 64, -64, -64])
        self.assertEqual(set(tables["interchange_signed_margins"]), {64})

    def test_constant_head_retains_exact_counterexamples(self):
        model = fixture_model()
        model["head_weight"] = [0] * 4
        tables = certify.exact_tables(model)
        self.assertEqual(tables["task_wrong_indices"], [2, 3, 4, 5])
        self.assertEqual(len(tables["interchange_wrong_indices"]), 32)

    def test_float_weight_and_boolean_scale_are_rejected(self):
        model = fixture_model()
        model["head_weight"][0] = 0.0
        with self.assertRaises(ValueError):
            certify.validate_model(model)
        model = fixture_model()
        model["scale"] = True
        with self.assertRaises(ValueError):
            certify.validate_model(model)

    def test_shape_and_architecture_rejected(self):
        model = fixture_model()
        model["blocks"][0]["attention_weight"][1].pop()
        with self.assertRaises(ValueError):
            certify.validate_model(model)
        model = fixture_model()
        model["architecture"] = "tied"
        with self.assertRaises(ValueError):
            certify.validate_model(model)

    def test_missing_and_forged_axiom_reports_fail_closed(self):
        passed, _, _ = certify.audit_axioms("", ["clean_contract"])
        self.assertFalse(passed)
        for axiom in ("sorryAx", "ofReduceBool", "InventedAxiom"):
            text = f"'LVMI01.Checked.clean_contract' depends on axioms: [{axiom}]"
            passed, _, _ = certify.audit_axioms(text, ["clean_contract"])
            self.assertFalse(passed)

    def test_missing_executable_and_wrong_version_fail_closed(self):
        with tempfile.TemporaryDirectory(prefix="lvmi01-toolchain-") as tmp:
            directory = Path(tmp)
            model = directory / "model.json"
            model.write_text(json.dumps(fixture_model()))
            absent = certify.certify_model(model, directory / "absent", str(directory / "missing-lean"))
            self.assertEqual(absent["status"], "LEAN_UNAVAILABLE")
            self.assertFalse(absent["accepted"])
            executable = directory / "different-lean"
            executable.write_text("#!/bin/sh\nprintf 'Lean (version 4.20.0, test)\\n'\n")
            executable.chmod(0o700)
            mismatch = certify.certify_model(model, directory / "mismatch", str(executable))
            self.assertEqual(mismatch["status"], "TOOLCHAIN_MISMATCH")
            self.assertEqual(mismatch["required_lean_version"], "4.19.0")
            self.assertEqual(mismatch["executable_sha256"], certify.sha256(executable))
            self.assertFalse(mismatch["accepted"])
            self.assertFalse(mismatch["olean_exists"])


class LeanCertificateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lean = os.environ.get("LEAN") or shutil.which("lean")
        if not cls.lean:
            raise unittest.SkipTest("set LEAN to Lean 4.19.0 for kernel tests")

    def test_valid_fixture_gets_universal_finite_contracts(self):
        with tempfile.TemporaryDirectory(prefix="lvmi01-valid-") as tmp:
            directory = Path(tmp)
            path = directory / "model.json"
            path.write_text(json.dumps(fixture_model()))
            receipt = certify.certify_model(path, directory / "proof", self.lean)
            self.assertEqual(receipt["status"], "EXACT_FINITE_DOMAIN", (directory / "proof" / "lean.log").read_text())
            self.assertTrue(receipt["accepted"])
            self.assertIn("clean_contract", receipt["required_theorems"])
            self.assertIn("interchange_contract", receipt["required_theorems"])
            self.assertIn("version 4.19.0", receipt["lean_version"])
            self.assertTrue(receipt["olean_exists"])
            self.assertEqual(receipt["olean_sha256"], certify.sha256(directory / "proof" / "Checked.olean"))
            with self.assertRaises(FileExistsError):
                certify.certify_model(path, directory / "proof", self.lean)

    def test_input_and_semantics_snapshots_survive_concurrent_edits(self):
        semantics_bytes = (certify.HERE / "formal" / "Factory.lean").read_bytes()
        model_bytes = json.dumps(fixture_model()).encode()
        original_tables = certify.exact_tables
        with tempfile.TemporaryDirectory(prefix="lvmi01-snapshot-") as tmp:
            directory = Path(tmp)
            semantics = directory / "formal" / "Factory.lean"
            semantics.parent.mkdir()
            semantics.write_bytes(semantics_bytes)
            path = directory / "model.json"
            path.write_bytes(model_bytes)

            def edit_paths_after_snapshot(model):
                path.write_text("{}")
                semantics.write_text("-- concurrent replacement\n")
                return original_tables(model)

            with mock.patch.object(certify, "HERE", directory), mock.patch.object(certify, "exact_tables", edit_paths_after_snapshot):
                receipt = certify.certify_model(path, directory / "proof", self.lean)
            self.assertEqual(receipt["status"], "EXACT_FINITE_DOMAIN")
            self.assertEqual(receipt["model_sha256"], hashlib.sha256(model_bytes).hexdigest())
            self.assertEqual(receipt["semantics_sha256"], hashlib.sha256(semantics_bytes).hexdigest())
            self.assertEqual((directory / "proof" / "model.snapshot.json").read_bytes(), model_bytes)
            self.assertTrue(receipt["provenance_stable"])

    def test_false_logit_receipt_is_rejected_by_kernel(self):
        model = fixture_model()
        tables = certify.exact_tables(model)
        tables["clean_logits"][0] += 1
        source, _ = certify.render_certificate(model, tables, "test-fixture")
        with tempfile.TemporaryDirectory(prefix="lvmi01-tamper-") as tmp:
            path = Path(tmp) / "Tampered.lean"
            path.write_text(source)
            process = subprocess.run([self.lean, str(path)], capture_output=True, text=True, timeout=240)
            self.assertNotEqual(process.returncode, 0)
            self.assertIn("error:", process.stdout + process.stderr)

    def test_failed_model_has_lean_checked_wrong_set(self):
        with tempfile.TemporaryDirectory(prefix="lvmi01-failure-") as tmp:
            path = Path(tmp) / "model.json"
            model = fixture_model()
            model["head_weight"] = [0] * 4
            path.write_text(json.dumps(model))
            receipt = certify.certify_model(path, Path(tmp) / "proof", self.lean)
            self.assertEqual(receipt["status"], "CERTIFIED_COUNTEREXAMPLES")
            self.assertTrue(receipt["kernel_checked"])
            self.assertFalse(receipt["accepted"])
            self.assertEqual(len(receipt["task_wrong_indices"]), 4)
            self.assertEqual(len(receipt["interchange_wrong_indices"]), 32)


if __name__ == "__main__":
    unittest.main()
