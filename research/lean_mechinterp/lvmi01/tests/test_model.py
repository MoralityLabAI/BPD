"""Bounded arithmetic and intervention checks for LVMI01's export bridge."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import (BITS, affine, audit_torch_parity, build_torch_model,
                   evaluate_exact, exact_logit, exact_patch_logit, validate_model)
from train import validate_feedback


@unittest.skipUnless(importlib.util.find_spec("torch"), "torch unavailable")
class IntegerTransformerTests(unittest.TestCase):
    def test_floor_for_negative_affine_values(self):
        self.assertEqual(affine([[1, 0]], [0], [-1, 0], 64), [-1])
        self.assertEqual(affine([[-1, 1]], [2], [1, 0], 64), [1])

    def test_shared_initial_forward_for_tied_and_untied(self):
        tied = build_torch_model("tied", 123).export()
        untied = build_torch_model("untied", 123).export()
        self.assertEqual(tied["blocks"][0], untied["blocks"][0])
        self.assertEqual(untied["blocks"][0], untied["blocks"][1])
        self.assertEqual(tied["head_weight"], untied["head_weight"])
        self.assertEqual([exact_logit(tied, bits) for bits in BITS],
                         [exact_logit(untied, bits) for bits in BITS])

    def test_all_registered_forward_cases_match_integer_program(self):
        for architecture in ("tied", "untied"):
            with self.subTest(architecture=architecture):
                audit = audit_torch_parity(build_torch_model(architecture, 42))
                self.assertTrue(audit["exact_logit_equality"], audit)
                self.assertEqual(audit["n_compared"], 72)

    def test_same_input_interchange_is_identity(self):
        model = build_torch_model("tied", 7).export()
        for bits in BITS:
            self.assertEqual(exact_patch_logit(model, bits, bits), exact_logit(model, bits))

    def test_sham_doses_and_case_accounting(self):
        model = build_torch_model("untied", 99).export()
        evaluation = evaluate_exact(model)
        self.assertTrue(evaluation["all_sham_doses_exactly_matched"])
        self.assertEqual(len(evaluation["interchanges"]), 64)
        self.assertEqual(sum(x["label_changes"] for x in evaluation["interchanges"]), 32)
        self.assertEqual(evaluation["task_correct"] + len(evaluation["task_wrong_indices"]), 8)
        self.assertEqual(evaluation["interchange_correct"] + len(evaluation["interchange_wrong_indices"]), 64)

    def test_export_rejects_boolean_or_malformed_integer_weights(self):
        model = build_torch_model("tied", 11).export()
        invalid = copy.deepcopy(model)
        invalid["scale"] = True
        with self.assertRaises(ValueError):
            validate_model(invalid)
        invalid = copy.deepcopy(model)
        invalid["blocks"][0]["attention_weight"][0][0] = True
        with self.assertRaises(ValueError):
            validate_model(invalid)
        invalid = copy.deepcopy(model)
        invalid["blocks"].append(copy.deepcopy(invalid["blocks"][0]))
        with self.assertRaises(ValueError):
            validate_model(invalid)
        invalid = copy.deepcopy(model)
        invalid["depth"] = 2.0
        with self.assertRaises(ValueError):
            validate_model(invalid)
        invalid = copy.deepcopy(model)
        invalid["blocks"][0] = []
        with self.assertRaises(ValueError):
            validate_model(invalid)
        with self.assertRaises(ValueError):
            validate_model([])


class FeedbackValidationTests(unittest.TestCase):
    def _write_partial_receipt(self, directory, **extra):
        model_path = directory / "model.json"
        model_path.write_text("{}")
        semantics_path = Path(__file__).resolve().parents[1] / "formal" / "Factory.lean"
        receipt = {
            "schema": "LVMI01/certificate/v1", "kernel_checked": True,
            "lean_returncode": 0,
            "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
            "semantics_sha256": hashlib.sha256(semantics_path.read_bytes()).hexdigest(),
            "required_lean_version": "4.19.0", "version_returncode": 0,
            "lean_version": "Lean (version 4.19.0, x86_64-unknown-linux-gnu, commit 6caaee842e94, Release)",
            "executable_sha256": "1"*64, "provenance_stable": True,
        }
        receipt.update(extra)
        certificate_path = directory / "certificate.json"
        certificate_path.write_text(json.dumps(receipt))
        feedback = {"verified": True, "certificate_path": str(certificate_path),
                    "certificate_sha256": hashlib.sha256(certificate_path.read_bytes()).hexdigest()}
        return model_path, feedback

    def test_verified_flag_cannot_substitute_for_certificate_file(self):
        feedback = {"verified": True, "certificate_sha256": "0"*64,
                    "task_wrong_indices": [], "interchange_wrong_indices": []}
        with self.assertRaisesRegex(ValueError, "certificate_path"):
            validate_feedback(feedback, Path("missing-model.json"), {})

    def test_changed_certificate_digest_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "certificate.json"
            path.write_text("{}")
            feedback = {"verified": True, "certificate_path": str(path),
                        "certificate_sha256": "0"*64}
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                validate_feedback(feedback, Path("missing-model.json"), {})

    def test_certificate_for_different_model_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "model.json"
            model_path.write_text("{}")
            certificate_path = Path(tmp) / "certificate.json"
            certificate_path.write_text(json.dumps({
                "schema": "LVMI01/certificate/v1", "kernel_checked": True,
                "lean_returncode": 0, "model_sha256": "0"*64,
            }))
            feedback = {"verified": True, "certificate_path": str(certificate_path),
                        "certificate_sha256": hashlib.sha256(certificate_path.read_bytes()).hexdigest()}
            with self.assertRaisesRegex(ValueError, "different model"):
                validate_feedback(feedback, model_path, {})

    def test_changed_semantics_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "model.json"
            model_path.write_text("{}")
            certificate_path = Path(tmp) / "certificate.json"
            certificate_path.write_text(json.dumps({
                "schema": "LVMI01/certificate/v1", "kernel_checked": True,
                "lean_returncode": 0,
                "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
                "semantics_sha256": "0"*64,
            }))
            feedback = {"verified": True, "certificate_path": str(certificate_path),
                        "certificate_sha256": hashlib.sha256(certificate_path.read_bytes()).hexdigest()}
            with self.assertRaisesRegex(ValueError, "different semantics"):
                validate_feedback(feedback, model_path, {})

    def test_feedback_rejects_changed_toolchain(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_path, feedback = self._write_partial_receipt(
                Path(tmp), lean_version="Lean (version 4.20.0, Release)")
            with self.assertRaisesRegex(ValueError, "pinned Lean"):
                validate_feedback(feedback, model_path, {})

    def test_feedback_requires_matching_model_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_path, feedback = self._write_partial_receipt(Path(tmp))
            (Path(tmp) / "model.snapshot.json").write_text("{\"changed\":true}")
            with self.assertRaisesRegex(ValueError, "snapshot missing or changed"):
                validate_feedback(feedback, model_path, {})

    def test_feedback_requires_current_olean_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            model_path, feedback = self._write_partial_receipt(
                directory, olean_exists=True, olean_sha256="0"*64)
            (directory / "model.snapshot.json").write_bytes(model_path.read_bytes())
            (directory / "Checked.olean").write_bytes(b"changed-object")
            with self.assertRaisesRegex(ValueError, "current checked Lean object"):
                validate_feedback(feedback, model_path, {})


if __name__ == "__main__":
    unittest.main()
