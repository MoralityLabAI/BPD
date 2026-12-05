"""Validate common budgets and score paired development receipts using stdlib."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FAMILIES = {"v1", "v2", "v2b", "v2c"}
LANES = {"frozen_model": {"v1", "v2", "v2b"}, "training": FAMILIES}
METRIC = "bounded_probability_effect_mse"
RESOURCES = (
    "training_examples", "external_labels", "forward_calls", "backward_calls",
    "optimizer_updates", "intervention_candidates", "dose_search_rollouts",
    "hyperparameter_trials", "wall_seconds", "peak_memory_bytes",
    "model_parameters", "adapter_parameters",
)
IDENTITY_HASHES = (
    "checkpoint_manifest_sha256", "dataset_manifest_sha256", "action_set_sha256",
    "dose_spec_sha256", "training_data_manifest_sha256",
)
EVIDENCE = (
    "manifest_sha256", "controls_sha256", "full_head_parity_sha256",
    "physical_dose_audit_sha256", "prediction_commitment_sha256",
)


class AdmissionError(ValueError):
    """A plan or receipt cannot enter the declared comparison."""


def require(condition, message):
    if not condition:
        raise AdmissionError(message)


def canonical_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def load_json(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, f"duplicate JSON key: {key}")
            result[key] = value
        return result

    def invalid_constant(value):
        raise AdmissionError(f"nonfinite JSON constant: {value}")

    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle, object_pairs_hook=unique, parse_constant=invalid_constant)


def registry():
    value = load_json(ROOT / "versions.json")
    require(value.get("schema_version") == 1, "unsupported version registry")
    entries = value.get("families", [])
    require(isinstance(entries, list), "registry families must be a list")
    result = {entry["id"]: entry for entry in entries}
    require(set(result) == FAMILIES and len(entries) == 4, "invalid family registry")
    return result


def finite(value, label, minimum=0):
    require(isinstance(value, (int, float)) and not isinstance(value, bool),
            f"{label} must be numeric")
    require(math.isfinite(value) and value >= minimum,
            f"{label} must be finite and >= {minimum}")
    return value


def digest(value, label, length=64):
    require(isinstance(value, str) and len(value) == length
            and all(c in "0123456789abcdef" for c in value),
            f"{label} must be a lowercase {length}-character hex digest")


def object_keys(value, keys, label):
    require(isinstance(value, dict) and set(value) == set(keys),
            f"{label} must contain exactly {sorted(keys)}")


def vector(value, label):
    require(isinstance(value, list) and value, f"{label} must be a nonempty vector")
    for item in value:
        finite(item, label, minimum=-1)
        require(item <= 1, f"{label} must lie in [-1, 1]")
    return value


def manifest_cases(plan):
    rows = plan.get("cases")
    require(isinstance(rows, list) and rows, "case manifest is missing")
    result = {}
    for row in rows:
        object_keys(row, ("root_id", "case_id"), "manifest case")
        require(all(isinstance(v, str) and v for v in row.values()),
                "root and case identifiers must be nonempty strings")
        key = (row["root_id"], row["case_id"])
        require(key not in result, f"duplicate manifest case: {key}")
        result[key] = row
    require(len({key[1] for key in result}) == len(result),
            "case identifiers must be globally unique within the manifest")
    return result


def native_adapter_status(entry, plan):
    """Resolve one exact study scope, then use a global implementation if absent."""
    scope = plan.get("study_id", plan["tournament_id"])
    require(isinstance(scope, str) and scope, "native adapter study scope is invalid")
    scoped = entry.get("native_adapters", {})
    require(isinstance(scoped, dict), "native adapter scopes must be an object")
    if scope in scoped:
        require(isinstance(scoped[scope], dict), "scoped native adapter must be an object")
        return scoped[scope].get("status")
    return entry.get("native_adapter_status")


def validate_plan(plan, family_registry=None, require_runnable=False):
    require(isinstance(plan, dict), "plan must be an object")
    require(plan.get("schema_version") == 1, "unsupported plan schema")
    require(plan.get("phase") == "development", "only development plans are supported")
    require(isinstance(plan.get("tournament_id"), str) and plan["tournament_id"],
            "tournament_id is required")
    lane = plan.get("lane")
    require(lane in LANES, "unknown tournament lane")
    entrants = plan.get("entrants")
    require(isinstance(entrants, list) and len(entrants) >= 2
            and all(isinstance(item, str) for item in entrants),
            "at least two entrant identifiers are required")
    require(len(set(entrants)) == len(entrants), "duplicate entrant")
    require(set(entrants) <= LANES[lane], "entrant is ineligible for this lane")
    kind = plan.get("evidence_class")
    require(kind in {"source_fixture", "native_development"}, "unsupported evidence class")
    registered = family_registry if family_registry is not None else registry()
    for name in entrants:
        require(name in registered, f"family absent from registry: {name}")
    if (kind == "native_development" and not require_runnable and
            plan.get("status") == "awaiting_native_adapters_and_preflight"):
        require(plan.get("preflight", {}).get("status") == "pending", "pending preflight required")
        require(plan.get("identity", {}).get("metric_id") == METRIC, "unsupported metric")
        require(plan.get("cases") is None and plan.get("budgets") is None,
                "pending plan must leave cases and budgets unregistered")
        require(plan.get("failure_loss") == 4.0, "failed cases require worst bounded loss 4.0")
        return plan
    if kind == "native_development":
        pending = [name for name in entrants
                   if native_adapter_status(registered[name], plan) != "implemented"]
        require(not pending, f"native adapters pending: {', '.join(pending)}")
        preflight = plan.get("preflight", {})
        require(isinstance(preflight, dict) and preflight.get("status") == "measured_development",
                "measured independent-root development preflight is pending")
        for name in ("artifact_sha256", "pilot_manifest_sha256", "planner_source_sha256"):
            digest(preflight.get(name), f"preflight.{name}")
        require(preflight.get("verdict") in {"REDESIGN_OR_PILOT_ONLY", "READY_FOR_CONFIRMATION"},
                "preflight verdict is missing")
        require(plan.get("status") == "registered_development", "development plan is unregistered")
        digest(plan.get("execution_manifest_sha256"), "execution manifest")
        digest(plan.get("controls_sha256"), "registered controls")
        design = plan.get("scientific_design", {})
        require(isinstance(design, dict), "scientific design is missing")
        require(finite(design.get("minimum_meaningful_effect"), "meaningful effect") > 0,
                "meaningful effect must be positive")
        if design.get("matched_sham_floor") is None:
            require("matched_sham_floor" in design
                    and preflight["verdict"] == "REDESIGN_OR_PILOT_ONLY"
                    and design.get("matched_sham_floor_status") == "uncalibrated",
                    "null matched sham floor requires a pilot-only verdict and uncalibrated status")
        else:
            finite(design["matched_sham_floor"], "matched sham floor")
        if design.get("estimated_power") is None:
            require("estimated_power" in design
                    and preflight["verdict"] == "REDESIGN_OR_PILOT_ONLY"
                    and design.get("estimated_power_status") == "unresolved",
                    "null estimated power requires a pilot-only verdict and unresolved status")
        else:
            require(finite(design["estimated_power"], "estimated power") <= 1,
                    "estimated power must lie in [0, 1]")
        for key in ("comparison_family", "selection_exposure"):
            require(isinstance(design.get(key), str) and design[key], f"{key} is missing")
        require(type(design.get("planned_roots")) is int and design["planned_roots"] > 0,
                "planned independent-root count is missing")
        require(len({key[0] for key in manifest_cases(plan)}) == design["planned_roots"],
                "actual roots differ from registered root count")
    else:
        require(plan.get("status") == "fixture_only", "fixtures need fixture_only status")
    identity = plan.get("identity")
    require(isinstance(identity, dict), "comparison identity is missing")
    for name in IDENTITY_HASHES:
        digest(identity.get(name), f"identity.{name}")
    require(identity.get("metric_id") == METRIC, "unsupported metric")
    require(identity.get("target_reference") == "fixed_teacher_probability_effect",
            "all entrants must predict the fixed teacher's probability effects")
    require(identity.get("intervention_family") in {
        "persistent_parameter_edit", "invocation_edit", "boundary_state_patch", "operator_schedule"
    }, "intervention family must be declared")
    horizons = identity.get("prediction_horizons")
    require(isinstance(horizons, list) and horizons and
            all(type(h) is int and h >= 1 for h in horizons) and
            len(set(horizons)) == len(horizons), "prediction horizons must be unique positive integers")
    require(identity.get("independent_unit") == "independently_trained_model_root",
            "independent unit must be a model root; fixtures only exercise this schema")
    require(identity.get("generalization_scope") in {
        "within_checkpoint_new_cases", "across_model_roots"
    }, "generalization scope must be declared")
    if lane == "training":
        digest(identity.get("initialization_manifest_sha256"), "initialization manifest")
    require(plan.get("failure_loss") == 4.0, "failed cases require worst bounded loss 4.0")
    object_keys(plan.get("budgets"), RESOURCES, "resource budget")
    for name, maximum in plan["budgets"].items():
        finite(maximum, f"budget.{name}")
        if name != "wall_seconds":
            require(type(maximum) is int, f"budget.{name} must be an integer")
    if lane == "training":
        allocation = plan.get("training_allocation")
        object_keys(allocation, ("training_examples", "external_labels", "optimizer_updates"),
                    "paired training allocation")
        for name, maximum in allocation.items():
            require(type(maximum) is int and 0 <= maximum <= plan["budgets"][name],
                    f"invalid training allocation: {name}")
    manifest_cases(plan)
    return plan


def validate_receipt(receipt, plan, family_registry=None):
    validate_plan(plan, family_registry, require_runnable=True)
    require(isinstance(receipt, dict), "receipt must be an object")
    require(receipt.get("schema_version") == 1, "unsupported receipt schema")
    name = receipt.get("family")
    require(name in plan["entrants"], "receipt family is absent from plan")
    for field in ("tournament_id", "lane", "evidence_class", "identity"):
        require(receipt.get(field) == plan.get(field), f"receipt {field} differs from plan")
    require(receipt.get("plan_sha256") == canonical_sha256(plan), "plan hash differs")
    require(isinstance(receipt.get("implementation"), str) and receipt["implementation"],
            "implementation identifier is required")
    digest(receipt.get("source_commit"), "source commit", 40)
    sources = receipt.get("source_hashes")
    require(isinstance(sources, dict) and sources, "executed source hashes are required")
    for path, value in sources.items():
        require(isinstance(path, str) and path and not Path(path).is_absolute()
                and ".." not in Path(path).parts, "source paths must be relative")
        digest(value, f"source hash for {path}")
    object_keys(receipt.get("resources"), RESOURCES, "receipt resources")
    for key, value in receipt["resources"].items():
        finite(value, f"resource.{key}")
        if key != "wall_seconds":
            require(type(value) is int, f"resource.{key} must be an integer")
        require(value <= plan["budgets"][key], f"resource budget exceeded: {key}")
    if plan["lane"] == "training":
        require(receipt.get("training_allocation") == plan["training_allocation"],
                "paired training allocations differ")
        for key, maximum in plan["training_allocation"].items():
            require(receipt["resources"][key] <= maximum, f"training allocation exceeded: {key}")
    cases = manifest_cases(plan)
    roots = {key[0] for key in cases}
    for field in ("exposure_case_ids", "exposure_root_ids"):
        values = receipt.get(field)
        require(isinstance(values, list) and all(isinstance(v, str) and v for v in values),
                f"{field} must list identifiers used before evaluation")
        require(len(set(values)) == len(values), f"duplicate identifier in {field}")
    require(not (set(receipt["exposure_case_ids"]) & {key[1] for key in cases}),
            "evaluation case exposed during fitting or calibration")
    if plan["identity"]["generalization_scope"] == "across_model_roots":
        require(not (set(receipt["exposure_root_ids"]) & roots),
                "cross-model evaluation root exposed during fitting or calibration")
    if plan["evidence_class"] == "native_development":
        evidence = receipt.get("evidence", {})
        object_keys(evidence, EVIDENCE, "native evidence")
        for key, value in evidence.items():
            digest(value, f"evidence.{key}")
        require(evidence["manifest_sha256"] == plan["execution_manifest_sha256"],
                "execution manifest differs from plan")
        require(evidence["controls_sha256"] == plan["controls_sha256"],
                "causal controls differ from plan")
        checkpoints = receipt.get("model_checkpoints")
        object_keys(checkpoints, roots, "model checkpoints")
        for key, value in checkpoints.items():
            digest(value, f"checkpoint.{key}")
    rows = receipt.get("rows")
    require(isinstance(rows, list) and len(rows) == len(cases), "missing or extra case rows")
    losses, targets, failed = {}, {}, 0
    for row in rows:
        require(isinstance(row, dict), "each case row must be an object")
        require("predicted_effect" in row, "each case must include its prediction or explicit null")
        key = (row.get("root_id"), row.get("case_id"))
        require(all(isinstance(item, str) for item in key), "row identifiers must be strings")
        require(key in cases and key not in losses, f"unknown or duplicate case: {key}")
        target = vector(row.get("target_effect"), "target effect")
        targets[key] = target
        if row.get("status") == "failed":
            require(row.get("predicted_effect") is None, "failed cases require null prediction")
            require(isinstance(row.get("failure_reason"), str) and row["failure_reason"],
                    "failed cases need a failure reason")
            loss = plan["failure_loss"]
            failed += 1
        else:
            require(row.get("status") == "ok", "row status must be ok or failed")
            prediction = vector(row.get("predicted_effect"), "predicted effect")
            require(len(prediction) == len(target), "prediction/target dimensions differ")
            loss = math.fsum((a - b) ** 2 for a, b in zip(prediction, target)) / len(target)
        if "loss" in row:
            finite(row["loss"], "reported loss")
            require(math.isclose(row["loss"], loss, rel_tol=1e-12, abs_tol=1e-12),
                    "reported loss disagrees with computed loss")
        losses[key] = loss
    root_losses = {root: math.fsum(v for (r, _), v in losses.items() if r == root)
                  / sum(r == root for r, _ in losses) for root in sorted(roots)}
    return {"family": name, "n_cases": len(rows), "n_roots": len(roots),
            "failed_cases": failed, "root_losses": root_losses,
            "mean_root_loss": math.fsum(root_losses.values()) / len(roots),
            "targets": targets}


def score_receipts(receipts, plan, family_registry=None):
    validate_plan(plan, family_registry, require_runnable=True)
    require(isinstance(receipts, list) and receipts, "receipts are required")
    results = [validate_receipt(item, plan, family_registry) for item in receipts]
    names = [result["family"] for result in results]
    require(len(names) == len(set(names)), "duplicate family receipts")
    require(set(names) == set(plan["entrants"]), "all planned entrant receipts are required")
    reference = results[0]["targets"]
    for result in results[1:]:
        require(result["targets"] == reference, "fixed-teacher targets differ between entrants")
    for key in ("model_parameters",):
        require(len({item["resources"][key] for item in receipts}) == 1,
                f"paired entrants require equal {key}")
    if plan["lane"] == "frozen_model" and plan["evidence_class"] == "native_development":
        require(all(item["model_checkpoints"] == receipts[0]["model_checkpoints"]
                    for item in receipts), "frozen-model checkpoints differ")
    comparisons = []
    for left, right in itertools.combinations(sorted(results, key=lambda x: x["family"]), 2):
        differences = {root: right["root_losses"][root] - value
                       for root, value in left["root_losses"].items()}
        comparisons.append({"left": left["family"], "right": right["family"],
                            "right_minus_left_root_loss": differences,
                            "mean_difference": math.fsum(differences.values()) / len(differences),
                            "positive_favors": "left", "interpretation": "descriptive_only"})
    ranking = None
    if plan["evidence_class"] == "native_development":
        ranking = [{"family": result["family"], "mean_root_loss": result["mean_root_loss"],
                    "interpretation": "descriptive_only"}
                   for result in sorted(results, key=lambda x: (x["mean_root_loss"], x["family"]))]
    return {"schema_version": 1, "tournament_id": plan["tournament_id"],
            "plan_sha256": canonical_sha256(plan), "lane": plan["lane"],
            "evidence_class": plan["evidence_class"], "metric_id": METRIC,
            "scientific_winner": None, "ranking": ranking,
            "verdict": "SOURCE_FIXTURE_ONLY" if plan["evidence_class"] == "source_fixture"
                       else "DEVELOPMENT_DESCRIPTIVE_ONLY",
            "entrants": [{key: value for key, value in result.items() if key != "targets"}
                         for result in sorted(results, key=lambda x: x["family"])],
            "pairwise": comparisons,
            "note": "Receipt validation checks declared data; evidence authenticity requires source audit."}


def planned(lane="frozen_model"):
    plan = load_json(Path(__file__).with_name("plan.json"))
    require(lane in LANES, "unknown lane")
    plan["lane"] = lane
    plan["entrants"] = [name for name in ("v1", "v2", "v2b", "v2c") if name in LANES[lane]]
    if lane == "training":
        plan["identity"]["initialization_manifest_sha256"] = None
        plan["training_allocation"] = None
    return plan
