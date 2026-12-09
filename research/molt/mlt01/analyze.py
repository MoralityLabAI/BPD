"""Audit and summarize the fixed MLT-01 development experiment.

This module reads saved NumPy logits independently of experiment.score. It keeps
all scheduled seed roots, including incomplete runs and structural failures.
Strict EvalMath exit 2 is an expected planning outcome; an incomplete or failed
artifact audit makes this command itself return 2.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import itertools
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ARMS = ("residual", "molt_r", "molt_kv", "umolt")
SEEDS = (11, 23, 37)
WORDS = tuple("IXZO") + tuple("".join(x) for x in itertools.product("IXZO", repeat=2))
PAIRS, N_WORDS, VOCAB = 64, 20, 8
COMMON_CONDITIONS = {
    "clean_recipient", "clean_donor", "identity", "full_donor", "last_kv",
    "last_k", "last_v", "same_state_last_kv", "sham_0", "sham_1", "sham_2", "sham_3",
}
REQUIRED_FILES = {"metadata.json", "training.json", "checkpoint.npz", "outputs.npz", "result.json"}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def oracle(bit: int, word: str) -> int:
    """Independent unary truth evaluator; returns the output token ID."""
    for op in word:
        if op == "X":
            bit ^= 1
        elif op == "Z":
            bit = 0
        elif op == "O":
            bit = 1
        elif op != "I":
            raise ValueError(f"Unknown operation {op}")
    return bit + 1


def truth_arrays(roster: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    require(tuple(roster["continuations"]) == WORDS, "Continuation order differs from registration")
    pairs = roster["development_pairs"]
    require(len(pairs) == PAIRS, "Development roster must contain 64 pairs")
    recipient, donor = [], []
    for pair in pairs:
        rb = oracle(pair["recipient"]["initial"], pair["recipient"]["word"]) - 1
        db = oracle(pair["donor"]["initial"], pair["donor"]["word"]) - 1
        require(rb == pair["recipient"]["state"] and db == pair["donor"]["state"],
                "Saved prefix bit disagrees with independently evaluated operations")
        require(rb != db, "Recipient and donor bits must oppose")
        recipient.append([oracle(rb, w) for w in WORDS])
        donor.append([oracle(db, w) for w in WORDS])
    reset = np.asarray([any(x in w for x in "ZO") for w in WORDS], dtype=bool)
    require(int(reset.sum()) == 14, "Unary reset family must contain fourteen words")
    return np.asarray(recipient), np.asarray(donor), reset


def independent_score(pred: np.ndarray, rec_truth: np.ndarray, donor_truth: np.ndarray,
                      reset: np.ndarray, clean_rec: np.ndarray, clean_donor: np.ndarray) -> dict:
    """Reconstruct the saved integer scores using full-vocabulary argmax labels."""
    rec_ok = pred == rec_truth
    donor_ok = pred == donor_truth
    rec_clean_ok = clean_rec == rec_truth
    donor_clean_ok = clean_rec == donor_truth
    reversible = np.flatnonzero(~reset)
    resets = np.flatnonzero(reset)
    equivalent_bad = np.zeros(PAIRS, dtype=bool)
    equivalences: dict[tuple[int, int], list[int]] = {}
    for j, word in enumerate(WORDS):
        equivalences.setdefault((oracle(0, word), oracle(1, word)), []).append(j)
    for columns in equivalences.values():
        equivalent_bad |= np.any(pred[:, columns] != pred[:, columns[0]][:, None], axis=1)
    bit_output = np.isin(pred, [1, 2])
    result = {
        "cases": int(pred.size), "pairs": int(pred.shape[0]),
        "donor_exact_signatures": int(np.count_nonzero(np.all(donor_ok, axis=1))),
        "recipient_exact_signatures": int(np.count_nonzero(np.all(rec_ok, axis=1))),
        "donor_prediction_exact_signatures": int(np.count_nonzero(np.all(pred == clean_donor, axis=1))),
        "donor_correct_cases": int(np.count_nonzero(donor_ok)),
        "recipient_correct_cases": int(np.count_nonzero(rec_ok)),
        "donor_correct_reversible": int(np.count_nonzero(donor_ok[:, reversible])),
        "donor_exact_reversible_signatures": int(np.count_nonzero(np.all(donor_ok[:, reversible], axis=1))),
        "recipient_exact_reversible_signatures": int(np.count_nonzero(np.all(rec_ok[:, reversible], axis=1))),
        "reversible_cases": int(PAIRS * len(reversible)),
        "reset_correct_cases": int(np.count_nonzero(rec_ok[:, resets])),
        "reset_cases": int(PAIRS * len(resets)),
        "reset_corruption": int(np.count_nonzero(rec_clean_ok[:, resets] & ~rec_ok[:, resets])),
        "reset_recovery": int(np.count_nonzero(~rec_clean_ok[:, resets] & rec_ok[:, resets])),
        "donor_target_recovery_reversible": int(np.count_nonzero(~donor_clean_ok[:, reversible] & donor_ok[:, reversible])),
        "donor_target_corruption_reversible": int(np.count_nonzero(donor_clean_ok[:, reversible] & ~donor_ok[:, reversible])),
        "recipient_correct_to_wrong": int(np.count_nonzero(rec_clean_ok & ~rec_ok)),
        "recipient_wrong_to_correct": int(np.count_nonzero(~rec_clean_ok & rec_ok)),
        "donor_wrong_bit_outputs": int(np.count_nonzero(bit_output & ~donor_ok)),
        "recipient_wrong_bit_outputs": int(np.count_nonzero(bit_output & ~rec_ok)),
        "non_bit_outputs": int(np.count_nonzero(~bit_output)),
        "donor_per_word_correct": np.count_nonzero(donor_ok, axis=0).astype(int).tolist(),
        "recipient_per_word_correct": np.count_nonzero(rec_ok, axis=0).astype(int).tolist(),
        "equivalent_word_disagreement_pairs": int(np.count_nonzero(equivalent_bad)),
        "pair_donor_exact": np.all(donor_ok, axis=1).astype(int).tolist(),
    }
    return result


def rate(numerator: int, denominator: int) -> dict:
    return {"numerator": numerator, "denominator": denominator,
            "fraction": float(Fraction(numerator, denominator)) if denominator else None}


def condition_rates(score: dict, clean: dict) -> dict:
    denominator_fields = {
        "donor_exact_signatures": "pairs", "recipient_exact_signatures": "pairs",
        "donor_prediction_exact_signatures": "pairs", "donor_correct_cases": "cases",
        "recipient_correct_cases": "cases", "donor_correct_reversible": "reversible_cases",
        "donor_exact_reversible_signatures": "pairs", "recipient_exact_reversible_signatures": "pairs",
        "reset_correct_cases": "reset_cases", "reset_exact_signatures": "pairs",
        "reset_corruption": "reset_cases", "reset_recovery": "reset_cases",
        "donor_target_recovery_reversible": "reversible_cases",
        "donor_target_corruption_reversible": "reversible_cases",
        "recipient_correct_to_wrong": "cases", "recipient_wrong_to_correct": "cases",
        "donor_wrong_bit_outputs": "cases", "recipient_wrong_bit_outputs": "cases",
        "non_bit_outputs": "cases", "equivalent_word_disagreement_pairs": "pairs",
    }
    out = {name: rate(score[name], score[denom]) for name, denom in denominator_fields.items()}
    out["recipient_corruption_of_original_correct"] = rate(score["recipient_correct_to_wrong"], clean["recipient_correct_cases"])
    out["recipient_recovery_of_original_wrong"] = rate(score["recipient_wrong_to_correct"], clean["cases"] - clean["recipient_correct_cases"])
    out["reset_corruption_of_original_correct"] = rate(score["reset_corruption"], clean["reset_correct_cases"])
    out["reset_recovery_of_original_wrong"] = rate(score["reset_recovery"], clean["reset_cases"] - clean["reset_correct_cases"])
    return out


def geometry_summary(receipts: dict, issues: list[str]) -> dict:
    out = {}
    error_fields = ("max_component_radius_error", "max_component_displacement_error",
                    "max_component_relative_radius_error", "max_component_relative_displacement_error")
    for name, receipt in receipts.items():
        rows = receipt["per_case"]
        require(len(rows) == PAIRS, f"{name}: geometry lacks one row per pair")
        errors = {key: float(receipt[key]) for key in error_fields}
        require(all(math.isfinite(x) and x >= 0 for x in errors.values()), f"{name}: invalid geometry errors")
        if max(errors[k] for k in error_fields if "relative" in k) > 2e-6:
            issues.append(f"{name}: relative geometry tolerance exceeded")
        fields = ("base_radius", "donor_radius", "graft_radius", "donor_displacement", "graft_displacement")
        stats = {}
        for key in fields:
            values = [float(row[key]) for row in rows]
            require(all(math.isfinite(v) and v >= 0 for v in values), f"{name}: invalid {key}")
            stats[key] = {"minimum": min(values), "maximum": max(values), "mean": sum(values) / len(values)}
        out[name] = {"errors": errors, "norms": stats,
                     "selected_count_per_case": receipt["selected_count_per_case"],
                     "selected_components": receipt["selected_components"],
                     "degeneracies": receipt["degeneracies"]}
    for index in range(4):
        name = f"sham_{index}"
        for sham, donor in zip(receipts[name]["per_case"], receipts["last_kv"]["per_case"]):
            for field in ("base_radius", "donor_radius", "donor_displacement"):
                require(sham[field] == donor[field], f"{name}: intended geometry differs from last_kv")
            for actual, expected in (("graft_radius", "donor_radius"), ("graft_displacement", "donor_displacement")):
                err = abs(sham[actual] - donor[expected])
                if err > 2e-6 * max(abs(donor[expected]), 1e-30):
                    issues.append(f"{name}: aggregate {actual} failed its matched endpoint check")
                    break
    return out


def audit_model(folder: Path, arm: str, seed: int, roster: dict) -> dict:
    report: dict[str, Any] = {"arm": arm, "seed": seed, "directory": folder.name,
                              "status": "INCOMPLETE", "issues": [], "structural_checks_passed": False}
    issues = report["issues"]
    if not folder.is_dir():
        issues.append("Scheduled run directory is missing")
        return report
    if (folder / "failure.json").is_file():
        report["failure_receipt"] = read_json(folder / "failure.json")
    missing = sorted(name for name in REQUIRED_FILES | {"files.json"} if not (folder / name).is_file())
    if missing:
        issues.append("Missing run artifacts: " + ", ".join(missing))
        return report
    try:
        locked = read_json(folder / "files.json")
        require(isinstance(locked, dict), "files.json must map file names to SHA-256")
        require(REQUIRED_FILES <= locked.keys(), "Run manifest omits required artifacts")
        observed_hashes = {}
        for name, expected in locked.items():
            require(Path(name).name == name, "Run manifest contains a nonlocal file name")
            observed_hashes[name] = sha(folder / name)
            require(observed_hashes[name] == expected, f"Artifact hash mismatch: {name}")
        report["artifact_sha256"] = observed_hashes
        report["files_manifest_sha256"] = sha(folder / "files.json")
        metadata = read_json(folder / "metadata.json")
        result = read_json(folder / "result.json")
        training = read_json(folder / "training.json")
        report["metadata"] = metadata
        report["training"] = training
        require(metadata["arm"] == arm and result["arm"] == arm, "Architecture does not match scheduled directory")
        require(metadata["seed"] == seed and result["seed"] == seed, "Seed does not match scheduled directory")
        expected_config = {"hidden": 32, "layers": 2, "loops": 2, "steps": 512, "batch_size": 64,
                           "lr": .003, "weight_decay": .01, "training_examples_available": 33080,
                           "training_examples_presented": 32768, "scientific_confirmation_models": 0}
        for key, value in expected_config.items():
            require(metadata.get(key) == value, f"Run setting differs from registration: {key}")
        require(metadata["task_roster_sha256"] == sha(HERE / "TASK_ROSTER.json"), "Task roster file hash differs")
        require(set(metadata["source_sha256"]) == {
            "experiment.py", "adapter.py", "tasks.py", "REGISTRATION.json", "PROTOCOL.md"
        }, "Run source manifest omits or adds registered source files")
        require(metadata["upstream_commit"] == "16eac5a8af0ebdc72d1b1a3e38ff8fa6ddea5ac5",
                "Upstream MoLT revision differs")
        require(metadata["environment"]["device"] == "cpu" and metadata["environment"]["dtype"] == "float32"
                and metadata["environment"]["torch_threads"] == 1, "Execution environment differs from CPU FP32 recipe")
        for name, expected in metadata["source_sha256"].items():
            require(Path(name).name == name, "Source manifest contains a nonlocal file name")
            require(sha(HERE / name) == expected, f"Current run source differs: {name}")
        expected_conditions = COMMON_CONDITIONS | ({"last_encoder_kv", "last_decoder_kv"} if arm == "umolt" else set())
        rec_truth, donor_truth, reset = truth_arrays(roster)
        with np.load(folder / "outputs.npz", allow_pickle=False) as raw:
            require(set(raw.files) == {"conditions", "logits", "recipient_truth", "donor_truth", "reset_mask"},
                    "Unexpected raw output schema")
            names = raw["conditions"].tolist()
            require(len(names) == len(set(names)) and set(names) == expected_conditions,
                    "Scored condition family differs from registration")
            logits = raw["logits"]
            require(logits.shape == (len(names), PAIRS, N_WORDS, VOCAB), "Raw logits have unexpected dimensions")
            require(np.isfinite(logits).all(), "Raw logits contain nonfinite values")
            require(np.array_equal(raw["recipient_truth"], rec_truth), "Recipient truth disagrees with independent oracle")
            require(np.array_equal(raw["donor_truth"], donor_truth), "Donor truth disagrees with independent oracle")
            require(np.array_equal(raw["reset_mask"], reset), "Reset mask disagrees with independent oracle")
            indexed = dict(zip(names, logits))
            predictions = {name: data.argmax(axis=2) for name, data in indexed.items()}
            conditions = {}
            for name, pred in predictions.items():
                counts = independent_score(pred, rec_truth, donor_truth, reset,
                                           predictions["clean_recipient"], predictions["clean_donor"])
                require(counts == result["conditions"][name], f"Saved counts differ from independent audit: {name}")
                counts["reset_exact_signatures"] = int(np.count_nonzero(np.all(pred[:, reset] == rec_truth[:, reset], axis=1)))
                conditions[name] = counts
            direct_parity = {
                "identity_max_abs_logit_error": float(np.max(np.abs(indexed["identity"] - indexed["clean_recipient"]))),
                "full_donor_max_abs_logit_error": float(np.max(np.abs(indexed["full_donor"] - indexed["clean_donor"]))),
            }
            for name, value in direct_parity.items():
                require(value == result["parity"][name], f"Saved parity error differs from raw logits: {name}")
                if value != 0:
                    issues.append(f"Exact structural replay failed: {name}")
        require(set(result["conditions"]) == expected_conditions, "Saved condition score family differs")
        fidelity = (conditions["clean_recipient"]["recipient_exact_signatures"] >= 58 and
                    conditions["clean_donor"]["donor_exact_signatures"] >= 58)
        require(fidelity == result["base_fidelity_gate_passed"], "Saved baseline fidelity gate differs from raw logits")
        main = conditions["last_kv"]["donor_exact_signatures"]
        shams = [conditions[f"sham_{i}"]["donor_exact_signatures"] for i in range(4)]
        effect = Fraction(4 * main - sum(shams), 4 * PAIRS)
        require(effect == Fraction(result["primary_effect_rational"]), "Saved exact primary effect differs")
        require(abs(float(effect) - result["primary_effect"]) <= 1e-15, "Saved floating primary effect differs")
        report["conditions"] = conditions
        clean = conditions["clean_recipient"]
        report["condition_rates"] = {name: condition_rates(value, clean) for name, value in conditions.items()}
        report["primary_effect_rational"] = str(effect)
        report["primary_effect"] = float(effect)
        report["base_fidelity_gate_passed"] = fidelity
        report["causal_interpretation_scope"] = "development_checkpoint_observation" if fidelity else "fidelity_limited"
        report["fidelity_counts"] = {
            "recipient_exact_signatures": clean["recipient_exact_signatures"],
            "donor_exact_signatures": conditions["clean_donor"]["donor_exact_signatures"],
            "pairs_each": PAIRS, "required_each": 58,
        }
        report["geometry"] = geometry_summary(result["dose"], issues)
        report["parity"] = result["parity"]
        for key, value in result["parity"].items():
            if "max_abs" in key and value > 2e-5:
                issues.append(f"Reported full-head parity exceeds tolerance: {key}")
            if "argmax" in key and value != 0:
                issues.append(f"Reported full-head parity changed predictions: {key}")
        if result["parity"].get("saved_cache_hashes_unchanged") is not True:
            issues.append("Saved prefix cache hashes changed during evaluation")
        if result["structural_checks_passed"] is not True or result["structural_errors"]:
            issues.extend("Runner structural failure: " + str(error) for error in result["structural_errors"])
            if not result["structural_errors"]:
                issues.append("Runner structural gate is false")
        for key in ("cache_bytes_per_prefix", "prefix_cache_tensors", "evaluation_seconds", "peak_rss_kib"):
            report[key] = result[key]
        report["training_seconds"] = training["training_seconds"]
        report["structural_checks_passed"] = not issues
        report["source_and_artifact_hashes_verified"] = True
        report["integer_score_audit_passed"] = True
        report["status"] = "COMPLETE" if not issues else "STRUCTURAL_FAILURE"
        if issues:
            report["causal_interpretation_scope"] = "blocked_structural_failure"
    except (KeyError, ValueError, TypeError, OSError, EOFError) as error:
        issues.append(f"{type(error).__name__}: {error}")
        report["status"] = "AUDIT_FAILED"
    return report


def summarize_arm(arm: str, models: list[dict]) -> dict:
    scored = [model for model in models if model.get("integer_score_audit_passed")]
    summary: dict[str, Any] = {
        "arm": arm, "scheduled_seed_roots": list(SEEDS), "expected_models": len(SEEDS),
        "models_with_audited_scores": len(scored),
        "models_passing_structural_checks": sum(model["structural_checks_passed"] for model in models),
        "models_passing_clean_fidelity": sum(model.get("base_fidelity_gate_passed", False) for model in models),
        "all_seeds_retained": True, "architecture_ranking_registered": False,
        "causal_interpretation_status": (
            "BLOCKED_STRUCTURAL_AUDIT" if not all(model["structural_checks_passed"] for model in models)
            else "FIDELITY_LIMITED" if not all(model.get("base_fidelity_gate_passed") for model in models)
            else "DEVELOPMENT_ONLY"
        ),
        "primary_seed_effects": [{"seed": model["seed"], "rational": model.get("primary_effect_rational"),
                                  "effect": model.get("primary_effect"), "status": model["status"]}
                                 for model in models],
        "pooled_conditions": {}, "model_macro_rates": {},
    }
    if not scored:
        return summary
    effects = [Fraction(model["primary_effect_rational"]) for model in scored]
    mean = sum(effects, Fraction(0)) / len(effects)
    summary["mean_primary_effect_rational"] = str(mean)
    summary["mean_primary_effect"] = float(mean)
    summary["mean_denominator_models"] = len(effects)
    for name in sorted(scored[0]["conditions"]):
        pooled = {}
        for key, value in scored[0]["conditions"][name].items():
            if key == "pair_donor_exact":
                continue
            values = [model["conditions"][name][key] for model in scored]
            pooled[key] = np.sum(values, axis=0).astype(int).tolist() if isinstance(value, list) else sum(values)
        summary["pooled_conditions"][name] = {"counts": pooled}
        macros = {}
        for metric in scored[0]["condition_rates"][name]:
            values = [model["condition_rates"][name][metric]["fraction"] for model in scored]
            available = [value for value in values if value is not None]
            macros[metric] = {"mean": sum(available) / len(available) if available else None,
                              "models_with_defined_rate": len(available), "seed_values": values}
        summary["model_macro_rates"][name] = macros
    pooled_clean = summary["pooled_conditions"]["clean_recipient"]["counts"]
    for value in summary["pooled_conditions"].values():
        value["rates"] = condition_rates(value["counts"], pooled_clean)
    summary["parameter_count_by_seed"] = {str(m["seed"]): m["metadata"]["parameter_count"] for m in scored}
    summary["cache_bytes_per_prefix_by_seed"] = {str(m["seed"]): m["cache_bytes_per_prefix"] for m in scored}
    summary["training_seconds_total"] = sum(m["training_seconds"] for m in scored)
    summary["evaluation_seconds_total"] = sum(m["evaluation_seconds"] for m in scored)
    summary["peak_rss_kib_max"] = max(m["peak_rss_kib"] for m in scored)
    summary["max_geometry_errors"] = {
        key: max(condition["errors"][key] for model in scored for condition in model["geometry"].values())
        for key in next(iter(scored[0]["geometry"].values()))["errors"]
    }
    return summary


def preflight_input(arm: str, models: list[dict]) -> dict:
    require(len(models) == len(SEEDS) and all("primary_effect_rational" in model for model in models),
            "A planner input requires all three scheduled model roots")
    rows = []
    for model in models:
        counts = model["conditions"]
        baseline = counts["clean_recipient"]["donor_exact_signatures"]
        sham = [counts[f"sham_{j}"]["donor_exact_signatures"] for j in range(4)]
        variations = [Fraction(value - baseline, PAIRS) for value in sham]
        variations += [Fraction(sham[0] - sham[1], PAIRS), Fraction(sham[2] - sham[3], PAIRS)]
        rows.append({"unit_id": f"model-seed-{model['seed']}",
                     "paired_effect": model["primary_effect_rational"],
                     "sham_effects": list(map(str, variations)),
                     "checkpoint_sha256": model["artifact_sha256"]["checkpoint.npz"],
                     "structural_checks_passed": model["structural_checks_passed"],
                     "base_fidelity_gate_passed": model["base_fidelity_gate_passed"]})
    return {
        "schema_version": 1, "experiment_id": "BPD-MLT-01/" + arm,
        "independent_unit": "independently initialized and trained model seed conditional on fixed unary task and dataset",
        "alpha": "0.05", "scientific_min_effect": "0.10", "target_effect": "0.25",
        "measurement_resolution": "1/256", "sham_quantile": "0.95", "sham_confidence": "0.95",
        "planned_comparisons": 4, "confirm_units_planned": 64, "confirm_units_authorized": 0,
        "pilot_from_development_only": True, "heldout_sealed": False, "units_independent": True,
        "pilot": rows, "no_external_sham_floor": True,
        "scope": "development pilot; source and structural gates remain mandatory independently of planner advice",
    }


def analyze(results: Path) -> tuple[dict, int]:
    require(results.is_dir(), "Results directory does not exist")
    registration = read_json(HERE / "REGISTRATION.json")
    require(tuple(registration["architectures"]) == ARMS, "Analysis architecture family differs from registration")
    require(tuple(registration["training"]["seeds"]) == SEEDS, "Analysis seed roster differs from registration")
    roster = read_json(HERE / "TASK_ROSTER.json")
    unhashed = {key: value for key, value in roster.items() if key != "content_sha256"}
    semantic_sha = hashlib.sha256(json.dumps(unhashed, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    require(semantic_sha == roster["content_sha256"] == registration["task"]["dataset_semantic_sha256"],
            "Frozen dataset semantic hash differs")
    source = read_json(HERE / "EVALMATH_SOURCE.json")
    require(sha(HERE / "evalmath_preflight.py") == source["sha256"], "Pinned EvalMath copy has changed")
    expected_names = {f"{arm}_seed{seed}" for arm in ARMS for seed in SEEDS}
    extra_runs = sorted(p.name for p in results.iterdir() if p.is_dir() and "_seed" in p.name and p.name not in expected_names)
    models = [audit_model(results / f"{arm}_seed{seed}", arm, seed, roster)
              for arm in ARMS for seed in SEEDS]
    arms = {arm: summarize_arm(arm, [model for model in models if model["arm"] == arm]) for arm in ARMS}
    audit_ok = not extra_runs and all(model["status"] == "COMPLETE" for model in models)
    summary: dict[str, Any] = {
        "schema": "MLT01/independent-analysis/v1", "verdict": "REDESIGN_OR_PILOT_ONLY",
        "analysis_complete": audit_ok, "all_scheduled_roots_retained": True,
        "all_expected_outputs_present": all((results / name / "result.json").is_file() for name in expected_names),
        "all_integer_score_audits_passed": all(model.get("integer_score_audit_passed", False) for model in models),
        "all_structural_gates_passed": all(model["structural_checks_passed"] for model in models),
        "scheduled_model_count": 12, "independent_training_seed_roots_per_architecture": 3,
        "seed_roots_shared_across_architectures": True, "extra_unregistered_run_directories": extra_runs,
        "models": models, "architectures": arms,
        "scientific_confirmation_models": 0, "confidence_intervals_reported": False,
        "significance_tests_reported": False, "architecture_ranking_claim": False,
        "primary_comparison_family": 4, "scientific_min_effect": .10, "target_effect": .25,
        "matched_sham_95_95_floor": None, "readout_selection_exposure": "registered development roster",
        "preflight": {}, "analysis_source_sha256": sha(Path(__file__)),
        "registration_sha256": sha(HERE / "REGISTRATION.json"), "task_roster_sha256": sha(HERE / "TASK_ROSTER.json"),
        "dataset_semantic_sha256": semantic_sha, "evalmath_source": source,
        "analysis_environment": {"python": platform.python_version(), "numpy": np.__version__},
        "limitations": [
            "Three model roots per architecture leave the requested 95/95 sham quantile uncalibrated.",
            "Prefix pairs, continuation words, channels, and shams are repeated measures within each fit.",
            "Whole-history donor transfer is a structural replay control.",
            "Cache dimensions, parameters, and physical doses differ across architectures.",
            "Failed fidelity roots remain in every scheduled-seed summary and planner input.",
            "Structural or artifact failures block causal interpretation; all available outcomes remain recorded.",
        ],
    }
    for arm in ARMS:
        group = [model for model in models if model["arm"] == arm]
        if not all(model.get("integer_score_audit_passed") for model in group):
            summary["preflight"][arm] = {"status": "BLOCKED_INCOMPLETE_AUDIT", "models_expected": len(SEEDS)}
            continue
        spec = preflight_input(arm, group)
        input_path = results / f"PREFLIGHT_INPUT_{arm}.json"
        output_path = results / f"PREFLIGHT_{arm}.json"
        write_json(input_path, spec)
        command = [sys.executable, str(HERE / "evalmath_preflight.py"), "--pilot", str(input_path),
                   "--out", str(output_path), "--strict"]
        process = subprocess.run(command, capture_output=True, text=True, check=False)
        receipt = {"command": command, "exit_status": process.returncode,
                   "stdout": process.stdout, "stderr": process.stderr,
                   "input_sha256": sha(input_path), "source_sha256": source["sha256"],
                   "structural_gates_all_passed": all(model["structural_checks_passed"] for model in group)}
        if output_path.is_file():
            receipt["output_sha256"] = sha(output_path)
            receipt["output"] = read_json(output_path)
        write_json(results / f"PREFLIGHT_EXIT_{arm}.json", receipt)
        summary["preflight"][arm] = receipt
        if process.returncode != 2 or receipt.get("output", {}).get("decision") != "REDESIGN_OR_PILOT_ONLY":
            audit_ok = False
            summary["analysis_complete"] = False
            summary.setdefault("analysis_errors", []).append(f"Unexpected strict planner outcome: {arm}")
    summary["total_training_seconds"] = sum(model.get("training_seconds", 0) for model in models)
    summary["total_evaluation_seconds"] = sum(model.get("evaluation_seconds", 0) for model in models)
    write_json(results / "SUMMARY.json", summary)
    return summary, 0 if audit_ok else 2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    try:
        summary, status = analyze(args.results.resolve())
    except (ValueError, KeyError, TypeError, OSError) as error:
        if args.results.is_dir():
            write_json(args.results / "ANALYSIS_FAILURE.json", {
                "schema": "MLT01/analysis-failure/v1", "error": f"{type(error).__name__}: {error}",
                "analysis_source_sha256": sha(Path(__file__)), "all_original_artifacts_preserved": True,
            })
        print(f"Analysis blocked: {error}", file=sys.stderr)
        return 2
    print(json.dumps({"analysis_complete": summary["analysis_complete"], "verdict": summary["verdict"],
                      "summary": str(args.results / "SUMMARY.json"),
                      "mean_primary_effects": {arm: value.get("mean_primary_effect")
                                               for arm, value in summary["architectures"].items()}}, sort_keys=True))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
