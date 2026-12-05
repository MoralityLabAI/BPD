"""Constructed records exercise contracts; no family implementation is benchmarked."""

import copy
import math
from pathlib import Path
import tempfile
import unittest

from tournament import harness as h


DIGEST = h.canonical_sha256({"purpose": "schema fixture only"})
REGISTRY = {name: {"id": name, "native_adapter_status": "pending"} for name in h.FAMILIES}


def fixture_plan(lane="frozen_model"):
    """Declare a synthetic scorer fixture with unequal case counts across roots."""
    identity = {key: DIGEST for key in h.IDENTITY_HASHES}
    identity.update(metric_id=h.METRIC, target_reference="fixed_teacher_probability_effect",
                    intervention_family="operator_schedule", prediction_horizons=[1],
                    independent_unit="independently_trained_model_root",
                    generalization_scope="within_checkpoint_new_cases")
    result = {"schema_version": 1, "tournament_id": "source-schema-fixture",
              "status": "fixture_only", "phase": "development", "evidence_class": "source_fixture",
              "lane": lane, "entrants": ["v1", "v2"], "identity": identity,
              "cases": [{"root_id": "fixture-root-a", "case_id": "a1"},
                        {"root_id": "fixture-root-a", "case_id": "a2"},
                        {"root_id": "fixture-root-b", "case_id": "b1"}],
              "budgets": dict.fromkeys(h.RESOURCES, 100), "failure_loss": 4.0}
    if lane == "training":
        result["identity"]["initialization_manifest_sha256"] = DIGEST
        result["training_allocation"] = dict(training_examples=10, external_labels=10,
                                             optimizer_updates=10)
    return result


def fixture_receipt(plan, family="v1"):
    result = {"schema_version": 1, "family": family,
              "implementation": "constructed schema fixture; no algorithm executed",
              "source_commit": "6a7eca333f635c79b0f25f74d51c46c2fab9ea38",
              "source_hashes": {"tournament/tests/test_harness.py": DIGEST},
              "plan_sha256": h.canonical_sha256(plan),
              "resources": dict.fromkeys(h.RESOURCES, 1),
              "exposure_case_ids": [], "exposure_root_ids": [],
              "rows": [{**case, "status": "ok", "target_effect": [0.0],
                        "predicted_effect": [0.0]} for case in plan["cases"]]}
    result.update({field: copy.deepcopy(plan[field]) for field in
                   ("tournament_id", "lane", "evidence_class", "identity")})
    if plan["lane"] == "training":
        result["training_allocation"] = copy.deepcopy(plan["training_allocation"])
    return result


def native_fixture_plan():
    """Construct native-schema fields without executing a research comparison."""
    plan = fixture_plan()
    plan.update(evidence_class="native_development", status="registered_development",
                execution_manifest_sha256=DIGEST, controls_sha256=DIGEST,
                preflight={"status": "measured_development", "artifact_sha256": DIGEST,
                           "pilot_manifest_sha256": DIGEST, "planner_source_sha256": DIGEST,
                           "verdict": "REDESIGN_OR_PILOT_ONLY"},
                scientific_design={"minimum_meaningful_effect": 0.01,
                                   "matched_sham_floor": 0.02, "estimated_power": 0.1,
                                   "planned_roots": 2, "comparison_family": "fixture pair",
                                   "selection_exposure": "constructed schema-test values"})
    return plan


class TournamentContracts(unittest.TestCase):
    def setUp(self):
        self.plan = fixture_plan()
        self.left = fixture_receipt(self.plan, "v1")
        self.right = fixture_receipt(self.plan, "v2")

    def validate(self, receipt=None, plan=None):
        return h.validate_receipt(receipt or self.left, plan or self.plan, REGISTRY)

    def score(self):
        return h.score_receipts([self.left, self.right], self.plan, REGISTRY)

    def test_fixture_has_no_scientific_winner_or_rank(self):
        result = self.score()
        self.assertIsNone(result["scientific_winner"])
        self.assertIsNone(result["ranking"])
        self.assertEqual(result["verdict"], "SOURCE_FIXTURE_ONLY")

    def test_root_weighting_and_failure_denominator(self):
        self.left["rows"][2].update(status="failed", predicted_effect=None,
                                    failure_reason="constructed fit failure")
        result = self.validate()
        self.assertEqual(result["n_cases"], 3)
        self.assertEqual(result["failed_cases"], 1)
        self.assertEqual(result["mean_root_loss"], 2.0)
        self.assertEqual(self.score()["pairwise"][0]["mean_difference"], -2.0)

    def test_loss_computed_from_vectors(self):
        self.left["rows"][0].update(target_effect=[-1.0, 0.0], predicted_effect=[1.0, 1.0])
        result = self.validate()
        self.assertEqual(result["root_losses"]["fixture-root-a"], 1.25)

    def test_missing_family_cannot_be_ranked(self):
        with self.assertRaisesRegex(h.AdmissionError, "all planned"):
            h.score_receipts([self.left], self.plan, REGISTRY)

    def test_duplicate_family_rejected(self):
        with self.assertRaisesRegex(h.AdmissionError, "duplicate family"):
            h.score_receipts([self.left, self.left], self.plan, REGISTRY)

    def test_missing_and_duplicate_case_rejected(self):
        for rows in (self.left["rows"][:-1], [self.left["rows"][0]] * 3):
            changed = copy.deepcopy(self.left)
            changed["rows"] = rows
            with self.assertRaises(h.AdmissionError):
                self.validate(changed)

    def test_wrong_root_rejected(self):
        self.left["rows"][0]["root_id"] = "a-different-model"
        with self.assertRaisesRegex(h.AdmissionError, "unknown or duplicate"):
            self.validate()

    def test_target_switch_between_methods_rejected(self):
        self.right["rows"][0]["target_effect"] = [0.5]
        with self.assertRaisesRegex(h.AdmissionError, "targets differ"):
            self.score()

    def test_identity_mismatch_rejected(self):
        for field in ("checkpoint_manifest_sha256", "dataset_manifest_sha256",
                      "action_set_sha256", "dose_spec_sha256", "metric_id", "prediction_horizons"):
            changed = copy.deepcopy(self.left)
            changed["identity"][field] = "different"
            with self.assertRaisesRegex(h.AdmissionError, "identity differs"):
                self.validate(changed)

    def test_manifest_change_requires_new_plan_hash(self):
        self.plan["tournament_id"] = "new-registration"
        self.left["tournament_id"] = self.plan["tournament_id"]
        with self.assertRaisesRegex(h.AdmissionError, "plan hash differs"):
            self.validate()

    def test_nonfinite_boolean_and_out_of_range_effects_rejected(self):
        for value in (math.nan, math.inf, True, 1.01, -1.01):
            changed = copy.deepcopy(self.left)
            changed["rows"][0]["predicted_effect"] = [value]
            with self.assertRaises(h.AdmissionError):
                self.validate(changed)

    def test_negative_or_fabricated_loss_rejected(self):
        for value in (-1.0, math.nan, 0.2):
            changed = copy.deepcopy(self.left)
            changed["rows"][0]["loss"] = value
            with self.assertRaises(h.AdmissionError):
                self.validate(changed)

    def test_budget_and_count_integrity(self):
        for key, value in (("forward_calls", 101), ("backward_calls", -1),
                           ("optimizer_updates", 0.5), ("wall_seconds", math.inf)):
            changed = copy.deepcopy(self.left)
            changed["resources"][key] = value
            with self.assertRaises(h.AdmissionError):
                self.validate(changed)

    def test_model_size_must_match(self):
        self.right["resources"]["model_parameters"] = 2
        with self.assertRaisesRegex(h.AdmissionError, "equal model_parameters"):
            self.score()

    def test_v2c_cannot_enter_frozen_model(self):
        self.plan["entrants"] = ["v1", "v2c"]
        with self.assertRaisesRegex(h.AdmissionError, "ineligible"):
            h.validate_plan(self.plan, REGISTRY)

    def test_training_uses_equal_allocations_and_retains_failed_fits(self):
        plan = fixture_plan("training")
        left, right = fixture_receipt(plan), fixture_receipt(plan, "v2")
        left["resources"]["optimizer_updates"] = 0
        for row in left["rows"]:
            row.update(status="failed", predicted_effect=None, failure_reason="fit failure")
        result = h.score_receipts([left, right], plan, REGISTRY)
        self.assertEqual(result["entrants"][0]["mean_root_loss"], 4.0)
        right["training_allocation"]["optimizer_updates"] = 11
        with self.assertRaisesRegex(h.AdmissionError, "allocations differ"):
            h.score_receipts([left, right], plan, REGISTRY)

    def test_native_receipt_cannot_override_registry(self):
        self.plan.update(evidence_class="native_development", status="registered_development")
        self.left["native_adapter_status"] = "implemented"
        with self.assertRaisesRegex(h.AdmissionError, "native adapters pending"):
            self.validate()

    def test_preflight_pending_blocks_native_admission(self):
        ready = {name: {"native_adapter_status": "implemented"} for name in h.FAMILIES}
        self.plan.update(evidence_class="native_development", status="registered_development")
        with self.assertRaisesRegex(h.AdmissionError, "preflight is pending"):
            h.validate_plan(self.plan, ready)

    def test_native_adapter_implementation_is_limited_to_exact_study_scope(self):
        plan = native_fixture_plan()
        plan["tournament_id"] = "BPD-T02"
        scoped = {name: {"native_adapter_status": "pending",
                         "native_adapters": {"BPD-T02": {"status": "implemented"}}}
                  for name in h.FAMILIES}
        h.validate_plan(plan, scoped)
        plan["tournament_id"] = "BPD-T02-other"
        with self.assertRaisesRegex(h.AdmissionError, "native adapters pending"):
            h.validate_plan(plan, scoped)
        plan["tournament_id"] = "BPD-T02"
        plan["study_id"] = "different-study"
        with self.assertRaisesRegex(h.AdmissionError, "native adapters pending"):
            h.validate_plan(plan, scoped)
        plan["tournament_id"] = "task-subplan"
        plan["study_id"] = "BPD-T02"
        h.validate_plan(plan, scoped)

    def test_explicit_scoped_pending_status_overrides_global_implementation(self):
        plan = native_fixture_plan()
        plan["tournament_id"] = "BPD-T02"
        ready = {name: {"native_adapter_status": "implemented"} for name in h.FAMILIES}
        h.validate_plan(plan, ready)
        ready["v1"]["native_adapters"] = {"BPD-T02": {"status": "pending"}}
        with self.assertRaisesRegex(h.AdmissionError, "native adapters pending: v1"):
            h.validate_plan(plan, ready)
        plan["tournament_id"] = "another-study"
        h.validate_plan(plan, ready)

    def test_registry_keeps_global_pending_with_bpd_t02_scoped_implementation(self):
        registered = h.registry()
        for family, entry in registered.items():
            self.assertEqual(entry["native_adapter_status"], "pending")
            adapter = entry["native_adapters"]["BPD-T02"]
            self.assertEqual(adapter["status"], "implemented")
            self.assertEqual(adapter["scope"], "native-teacher edit-response development")
            path = "v1_adapter.py" if family == "v1" else "surrogates.py"
            self.assertEqual(adapter["implementation"], "tournament/trm_ci/" + path)

    def test_explicit_unresolved_design_fields_allow_only_pilot_verdict(self):
        plan = native_fixture_plan()
        ready = {name: {"native_adapter_status": "implemented"} for name in h.FAMILIES}
        plan["scientific_design"].update(matched_sham_floor=None,
                                         matched_sham_floor_status="uncalibrated",
                                         estimated_power=None,
                                         estimated_power_status="unresolved")
        h.validate_plan(plan, ready)
        plan["preflight"]["verdict"] = "READY_FOR_CONFIRMATION"
        with self.assertRaisesRegex(h.AdmissionError, "null matched sham floor"):
            h.validate_plan(plan, ready)
        plan["scientific_design"]["matched_sham_floor"] = 0.02
        with self.assertRaisesRegex(h.AdmissionError, "null estimated power"):
            h.validate_plan(plan, ready)

    def test_unresolved_design_fields_require_explicit_null_and_exact_status(self):
        ready = {name: {"native_adapter_status": "implemented"} for name in h.FAMILIES}
        for field, status in (("matched_sham_floor", "uncalibrated"),
                              ("estimated_power", "unresolved")):
            for wrong_status in (None, "pending", "measured"):
                plan = native_fixture_plan()
                plan["scientific_design"][field] = None
                if wrong_status is not None:
                    plan["scientific_design"][field + "_status"] = wrong_status
                with self.subTest(field=field, status=wrong_status):
                    with self.assertRaisesRegex(h.AdmissionError, "requires a pilot-only"):
                        h.validate_plan(plan, ready)
            plan = native_fixture_plan()
            del plan["scientific_design"][field]
            plan["scientific_design"][field + "_status"] = status
            with self.assertRaisesRegex(h.AdmissionError, "requires a pilot-only"):
                h.validate_plan(plan, ready)

    def test_measured_design_numeric_bounds_are_preserved(self):
        ready = {name: {"native_adapter_status": "implemented"} for name in h.FAMILIES}
        for verdict in ("REDESIGN_OR_PILOT_ONLY", "READY_FOR_CONFIRMATION"):
            plan = native_fixture_plan()
            plan["preflight"]["verdict"] = verdict
            h.validate_plan(plan, ready)
            for field, invalid in (("matched_sham_floor", -0.1),
                                   ("matched_sham_floor", math.nan),
                                   ("estimated_power", -0.1),
                                   ("estimated_power", 1.01),
                                   ("estimated_power", math.inf),
                                   ("estimated_power", True)):
                changed = copy.deepcopy(plan)
                changed["scientific_design"][field] = invalid
                with self.subTest(verdict=verdict, field=field, value=invalid):
                    with self.assertRaises(h.AdmissionError):
                        h.validate_plan(changed, ready)

    def test_no_confirmation_mode(self):
        self.plan["phase"] = "confirmation"
        with self.assertRaisesRegex(h.AdmissionError, "only development"):
            h.validate_plan(self.plan, REGISTRY)

    def test_duplicate_json_keys_and_nonfinite_json_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "receipt.json"
            for value in ('{"family":"v1","family":"v2"}', '{"x":NaN}'):
                path.write_text(value, encoding="utf-8")
                with self.assertRaises(h.AdmissionError):
                    h.load_json(path)

    def test_failed_case_requires_reason_and_null_prediction(self):
        self.left["rows"][0].update(status="failed", predicted_effect=None)
        with self.assertRaisesRegex(h.AdmissionError, "failure reason"):
            self.validate()

    def test_source_path_and_hash_integrity(self):
        for sources in ({"../outside.py": DIGEST}, {"runner.py": "unknown"}, {}):
            self.left["source_hashes"] = sources
            with self.assertRaises(h.AdmissionError):
                self.validate()

    def test_evaluation_case_exposure_rejected(self):
        self.left["exposure_case_ids"] = ["a1"]
        with self.assertRaisesRegex(h.AdmissionError, "evaluation case exposed"):
            self.validate()

    def test_root_exposure_depends_on_declared_generalization(self):
        self.left["exposure_root_ids"] = ["fixture-root-a"]
        self.validate()
        self.plan["identity"]["generalization_scope"] = "across_model_roots"
        self.left["identity"] = copy.deepcopy(self.plan["identity"])
        self.left["plan_sha256"] = h.canonical_sha256(self.plan)
        with self.assertRaisesRegex(h.AdmissionError, "cross-model evaluation root exposed"):
            self.validate()

    def test_output_creates_nested_directories(self):
        from tournament.__main__ import emit
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "new" / "nested" / "receipt.json"
            emit({"fixture_only": True}, path)
            self.assertEqual(h.load_json(path), {"fixture_only": True})

    def test_constructed_native_contract_requires_common_checkpoints_and_evidence(self):
        ready = {name: {"native_adapter_status": "implemented"} for name in h.FAMILIES}
        plan = native_fixture_plan()
        left, right = fixture_receipt(plan), fixture_receipt(plan, "v2")
        for receipt in (left, right):
            receipt["evidence"] = dict.fromkeys(h.EVIDENCE, DIGEST)
            receipt["model_checkpoints"] = dict.fromkeys(("fixture-root-a", "fixture-root-b"), DIGEST)
        result = h.score_receipts([left, right], plan, ready)
        self.assertIsNone(result["scientific_winner"])
        self.assertEqual(result["ranking"][0]["interpretation"], "descriptive_only")
        right["model_checkpoints"]["fixture-root-a"] = "a" * 64
        with self.assertRaisesRegex(h.AdmissionError, "checkpoints differ"):
            h.score_receipts([left, right], plan, ready)
        right["model_checkpoints"] = copy.deepcopy(left["model_checkpoints"])
        del right["evidence"]["physical_dose_audit_sha256"]
        with self.assertRaisesRegex(h.AdmissionError, "native evidence"):
            h.score_receipts([left, right], plan, ready)


if __name__ == "__main__":
    unittest.main()
