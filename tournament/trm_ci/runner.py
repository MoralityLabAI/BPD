"""Execute source-locked BPD-T02 development roots and common receipt scoring."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import resource
import subprocess
import time
import traceback

import numpy as np
import torch

from tournament.harness import canonical_sha256, score_receipts, validate_plan
from .collection import (ACTION_DOSES, EDIT_ACTIONS, action_directions, audit_dose,
                         collect_discovery, flat_state, local_jacobian_effects,
                         seed_for, target_effects)
from .surrogates import fit_surrogate
from .tasks import CLASS_OFFSET, TASK_SPECS, make_cases
from .teacher import capture_boundary, fit_teacher, story_episode_metrics, task_metrics
from .v1_adapter import fit_v1
from .vendor.evalmath_preflight import preflight


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
FAMILIES = ("v1", "v2", "v2b", "v2c")


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)
    return sha_file(path)


def source_manifest():
    prefixes = ("tournament", "v1", "v2", "v2b", "v2c", "mechinterp/bpd")
    files = {path for prefix in prefixes for path in (REPO / prefix).rglob("*.py")
             if "/tests/" not in str(path) and "/experiments/" not in str(path)
             and "/theory/" not in str(path)}
    files.update((REPO / name) for name in (
        "tournament/trm_ci/config.json", "versions.json", "v1/manifest.json",
        "mechinterp/bpd/experiments/depth_steering_gym/worlds.py",
        "mechinterp/bpd/experiments/depth_steering_gym/dt03_tasks.py",
        "mechinterp/loopscope02/scripts/trm_sudoku.py",
        "mechinterp/loopscope02/scripts/sudoku_prop.py",
        "mechinterp/__init__.py", "mechinterp/loopscope02/__init__.py",
        "mechinterp/loopscope02/scripts/__init__.py",
        "mechinterp/bpd/experiments/depth_steering_gym/__init__.py",
        "AGENTS.md", ".github/workflows/bpd-trm-tournament.yml",
        "tournament/trm_ci/requirements-ci.txt",
        "tournament/trm_ci/PROTOCOL.md"))
    return {str(path.relative_to(REPO)): sha_file(path) for path in sorted(files)}


def verify_source_lock():
    lock = json.loads((HERE / "source_lock.json").read_text())
    actual = source_manifest()
    if actual != lock["source_hashes"]:
        differences = sorted(path for path in set(actual) | set(lock["source_hashes"])
                             if actual.get(path) != lock["source_hashes"].get(path))
        raise RuntimeError(f"registered source lock mismatch: {differences}")
    for name in (*actual, "tournament/trm_ci/source_lock.json"):
        committed = subprocess.check_output(["git", "show", f"HEAD:{name}"], cwd=REPO)
        if committed != (REPO / name).read_bytes():
            raise RuntimeError(f"execution source must be committed before native roots run: {name}")
    return lock


def _summary(adapter):
    value = adapter.summary
    return value() if callable(value) else value


def _prediction_row_id(root_id, case_id, action, horizon):
    return f"{root_id}/{case_id}/{action}/h{horizon}"


def _resource_usage(family, training, discovery, summary, fit_seconds, predict_seconds,
                    common_seconds, projection):
    if family == "v1":
        updates = summary.get("fit_optimizer_updates", 0)
        backwards = summary.get("fit_backward_calls", 0)
        fit_rows = summary.get("fit_act_example_steps", 0)
        forwards = (summary.get("fit_shared_block_example_invocations", 0) +
                    summary.get("prediction_shared_block_example_invocations", 0))
        parameters = summary.get("adapter_parameters", 0)
    else:
        access = summary.get("training_access", {})
        updates = summary.get("optimizer_updates", 0)
        backwards = access.get("gradient_evaluations", 0)
        fit_rows = access.get("transition_row_evaluations", discovery["edges"] if family == "v2" else discovery["response_examples"])
        fit_rows += summary.get("decoder_training_rows", 0)
        prediction_work = summary.get("prediction_transition_evaluations", 0) if family == "v2c" else summary.get("prediction_step_evaluations", 0)
        forwards = access.get("transition_row_evaluations", 0) + prediction_work
        parameters = summary.get("parameter_count", 0)
    return {"training_examples": int(training["supervised_case_exposures"] + discovery["edges"] +
                                     discovery["response_examples"] + fit_rows),
            "external_labels": int(training["supervised_case_exposures"] * len(TASK_SPECS[training["task"]]["query_positions"])),
            "forward_calls": int(training["physical_block_calls"] * training["batch_size"] +
                                 discovery["native_physical_example_calls"] +
                                 discovery.get("evaluation_boundary_physical_example_calls", 0) + forwards),
            "backward_calls": int(training["backward_calls"] + backwards),
            "optimizer_updates": int(training["optimizer_updates"] + updates),
            "intervention_candidates": 4, "dose_search_rollouts": 0, "hyperparameter_trials": 1,
            "wall_seconds": float(common_seconds + fit_seconds + predict_seconds),
            "peak_memory_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024),
            "model_parameters": training["parameter_count"],
            "adapter_parameters": int(parameters + 2 * len(projection.mean))}


def _correctness(clean, edited, gold, classes, blank_mask):
    clean_correct = clean[:, CLASS_OFFSET:CLASS_OFFSET + classes].argmax(-1) == gold
    edited_correct = edited[:, CLASS_OFFSET:CLASS_OFFSET + classes].argmax(-1) == gold
    return {"correct_before": int(clean_correct.sum()), "correct_after": int(edited_correct.sum()),
            "recovered_cells": int((~clean_correct & edited_correct).sum()),
            "corrupted_cells": int((clean_correct & ~edited_correct).sum()),
            "blank_recovered": int((~clean_correct & edited_correct & blank_mask).sum()),
            "blank_corrupted": int((clean_correct & ~edited_correct & blank_mask).sum()),
            "n_cells": int(len(gold))}


def run_root(task, root_id, seed, phase, config, folder):
    folder.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    teacher, training = fit_teacher(task, seed, config["teacher_updates"], config["teacher_batch_size"])
    torch.save({"state_dict": teacher.state_dict(), "architecture": training["architecture"],
                "root_id": root_id, "seed": seed}, folder / "teacher.pt")
    checkpoint_sha = sha_file(folder / "teacher.pt")
    write_json(folder / "training.json", training)
    discovery_batch = make_cases(task, seed, config["discovery_cases"], "discovery")
    deltas, direction_info = action_directions(teacher, seed_for(seed, "directions"),
                                              config["physical_dose"], config["h_state_energy_fraction"])
    corpus, edges, projection, discovery = collect_discovery(
        teacher, discovery_batch, deltas, root_id, config, seed_for(seed, "projection"))
    write_json(folder / "discovery.json", discovery)
    if not discovery["dose_audit"]["all_passed"]:
        raise RuntimeError("discovery physical dose/full-head parity audit failed")
    torch.save({"edges": edges, "action_deltas": deltas}, folder / "native_discovery.pt")
    np.savez_compressed(folder / "projection.npz", matrix=projection.matrix, mean=projection.mean, scale=projection.scale)
    np.savez_compressed(folder / "corpus.npz", states=corpus.states, next_states=corpus.next_states,
                        probabilities=corpus.probabilities, next_probabilities=corpus.next_probabilities,
                        actions=np.asarray(corpus.actions),
                        response_initial=np.stack([row["initial_features"] for row in corpus.regression_examples]),
                        response_doses=np.asarray([row["doses"] for row in corpus.regression_examples]),
                        response_horizons=np.asarray([row["horizon"] for row in corpus.regression_examples]),
                        response_targets=np.stack([row["response"] for row in corpus.regression_examples]))
    common_seconds = time.monotonic() - started
    adapters, fits, fit_times, failures = {}, {}, {}, {}
    for family in FAMILIES:
        fit_start = time.monotonic()
        try:
            if family == "v1":
                adapter = fit_v1(teacher, edges, deltas, steps=config["adapter_updates"],
                                 batch_size=config["v1_batch_size"], rank=config["v1_rank"], seed=seed_for(seed, family))
                torch.save(adapter.export_state(), folder / "v1.pt")
            else:
                adapter = fit_surrogate(family, corpus, seed=seed_for(seed, family), steps=config["adapter_updates"])
                write_json(folder / f"{family}.json", adapter.export_state())
            adapters[family] = adapter
            fits[family] = _summary(adapter)
        except Exception as error:
            failures[family] = f"fit: {type(error).__name__}: {error}"
            fits[family] = getattr(error, "summary", {"failed": failures[family]})
            write_json(folder / f"{family}_failure.json", {"error": failures[family], "traceback": traceback.format_exc()})
        fit_times[family] = time.monotonic() - fit_start

    # Evaluation inputs are generated only after every adapter fit has ended.
    evaluation = make_cases(task, seed, config["evaluation_cases"], "eval")
    if set(evaluation.case_ids) & (set(training["training_case_ids"]) | set(discovery_batch.case_ids)):
        raise RuntimeError("evaluation raw case IDs overlap fitting exposure")
    if set(evaluation.group_ids) & (set(training["training_group_ids"]) | set(discovery_batch.group_ids)):
        raise RuntimeError("evaluation dependency groups overlap fitting exposure")
    boundary_start = time.monotonic()
    states = capture_boundary(teacher, evaluation, config["boundary_depth"])
    audit = audit_dose(teacher, states, deltas, evaluation.case_ids, config["full_head_parity_tolerance"])
    write_json(folder / "dose_audit.json", audit)
    if not audit["all_passed"]:
        raise RuntimeError("evaluation physical dose/full-head parity audit failed")
    initial_features = np.stack([projection.transform(flat_state(*(value[i:i+1] for value in states)))
                                 for i in range(len(evaluation))])
    common_seconds += time.monotonic() - boundary_start
    discovery["evaluation_boundary_physical_example_calls"] = len(evaluation) * config["boundary_depth"] * 2
    horizons = config["evaluation_horizons"]
    predictions = {name: {} for name in FAMILIES}
    predict_times = dict.fromkeys(FAMILIES, 0.0)
    prediction_errors = {}
    for family in FAMILIES:
        prediction_start = time.monotonic()
        adapter = adapters.get(family)
        for action in EDIT_ACTIONS:
            for horizon in horizons:
                try:
                    if adapter is None:
                        raise RuntimeError(failures[family])
                    if family == "v1":
                        values = np.asarray(adapter.predict(*states, action, horizon, evaluation.query_positions))
                        values = values.reshape(len(evaluation), -1)
                    else:
                        values = np.stack([adapter.predict(features, action, horizon) for features in initial_features])
                    if values.shape != (len(evaluation), len(evaluation.query_positions) * 11):
                        raise ValueError("prediction has wrong full-head dimensions")
                    if not np.isfinite(values).all() or np.max(np.abs(values)) > 1 + 1e-8:
                        raise ValueError("prediction is nonfinite or outside bounded probability-effect domain")
                    for i, case_id in enumerate(evaluation.case_ids):
                        predictions[family][_prediction_row_id(root_id, case_id, action, horizon)] = np.clip(values[i], -1, 1).tolist()
                except Exception as error:
                    for case_id in evaluation.case_ids:
                        key = _prediction_row_id(root_id, case_id, action, horizon)
                        predictions[family][key] = None
                        prediction_errors[f"{family}/{key}"] = f"{type(error).__name__}: {error}"
        predict_times[family] = time.monotonic() - prediction_start
        if adapter is not None:
            fits[family] = _summary(adapter)
            fits[family]["prediction_step_evaluations"] = (len(evaluation) * len(EDIT_ACTIONS) *
                (2 * sum(horizons) if family in {"v2", "v2c"} else len(horizons)))
    commitment = {"root_id": root_id, "predictions": predictions,
                  "adapter_state_sha256": {path.name: sha_file(path) for path in folder.iterdir()
                                           if path.stem in FAMILIES},
                  "evaluation_case_ids": list(evaluation.case_ids), "prediction_errors": prediction_errors,
                  "teacher_future_evaluation_executed": False}
    commitment_sha = write_json(folder / "prediction_commitment.json", commitment)

    # Host controls have privileged derivative access and are excluded from family budgets.
    control_start = time.monotonic()
    jacobian = local_jacobian_effects(teacher, *states, deltas, evaluation.query_positions, horizons)
    jacobian = {key: value.reshape(len(evaluation), -1) for key, value in jacobian.items()}
    control_seconds = time.monotonic() - control_start
    targets = target_effects(teacher, evaluation, states, deltas, horizons)
    if sha_file(folder / "prediction_commitment.json") != commitment_sha:
        raise RuntimeError("prediction commitment changed during target capture")
    rows = {name: [] for name in FAMILIES}
    controls, causal_rows = [], []
    for action in EDIT_ACTIONS:
        for horizon in horizons:
            effects, clean_prob, edited_prob = targets[action, horizon]
            for i, case_id in enumerate(evaluation.case_ids):
                key = _prediction_row_id(root_id, case_id, action, horizon)
                target = effects[i].reshape(-1)
                zero_loss = float(np.mean(target**2))
                controls.append({"root_id": root_id, "case_id": key, "action": action, "horizon": horizon,
                                 "zero_effect_mse": zero_loss,
                                 "local_jacobian_mse": float(np.mean((jacobian[action, horizon][i] - target)**2)),
                                 "local_jacobian_prediction": jacobian[action, horizon][i].tolist()})
                causal_rows.append({"case_id": key, "action": action, "horizon": horizon,
                    **_correctness(clean_prob[i], edited_prob[i], evaluation.gold[i].numpy(),
                                   TASK_SPECS[task]["n_classes"], evaluation.blank_mask[i].numpy())})
                for family in FAMILIES:
                    pred = predictions[family][key]
                    row = {"root_id": root_id, "case_id": key, "action": action, "horizon": horizon,
                           "target_effect": target.tolist(), "predicted_effect": pred,
                           "status": "failed" if pred is None else "ok"}
                    row["loss"] = 4.0 if pred is None else float(np.mean((np.asarray(pred) - target)**2))
                    if pred is None:
                        row["failure_reason"] = prediction_errors[f"{family}/{key}"]
                    rows[family].append(row)
    write_json(folder / "rows.json", rows)
    write_json(folder / "controls.json", {"rows": controls, "control_wall_seconds": control_seconds,
                 "local_jacobian_access": "privileged native future-function derivative; never supplied to entrants",
                 "jvp_calls": 2 * len(horizons), "jvp_horizon_sum": 2 * sum(horizons),
                 "target_physical_example_calls": len(ACTION_DOSES) * max(horizons) * len(evaluation) * 2})
    write_json(folder / "causal_task_changes.json", causal_rows)
    teacher_metrics = task_metrics(teacher, evaluation, tuple(config["teacher_task_depths"]))
    if task == "storyworld":
        teacher_metrics["episodes"] = story_episode_metrics(teacher, seed, config["story_episodes"], max(config["teacher_task_depths"]))
    write_json(folder / "teacher_metrics.json", teacher_metrics)
    write_json(folder / "evaluation.json", {"case_ids": evaluation.case_ids, "group_ids": evaluation.group_ids,
               "inputs": evaluation.inputs.tolist(), "gold": evaluation.gold.tolist(), "metadata": evaluation.metadata})
    usages = {family: _resource_usage(family, training, discovery, fits[family], fit_times[family], predict_times[family],
                                      common_seconds, projection) for family in FAMILIES}
    result = {"root_id": root_id, "task": task, "seed": seed, "phase": phase, "status": "completed",
              "checkpoint_sha256": checkpoint_sha, "prediction_commitment_sha256": commitment_sha,
              "direction": direction_info, "fits": fits, "resources": usages,
              "mean_loss": {family: float(np.mean([row["loss"] for row in rows[family]])) for family in FAMILIES},
              "mean_loss_by_horizon": {family: {str(h): float(np.mean([row["loss"] for row in rows[family] if row["horizon"] == h]))
                                                 for h in horizons} for family in FAMILIES},
              "mean_loss_by_action": {family: {a: float(np.mean([row["loss"] for row in rows[family] if row["action"] == a]))
                                                for a in EDIT_ACTIONS} for family in FAMILIES},
              "control_mse": {name: float(np.mean([row[name] for row in controls])) for name in ("zero_effect_mse", "local_jacobian_mse")},
              "controls_by_horizon": {str(h): {name: float(np.mean([row[name] for row in controls if row["horizon"] == h]))
                                                 for name in ("zero_effect_mse", "local_jacobian_mse")} for h in horizons},
              "failed_cases": {family: sum(row["status"] == "failed" for row in rows[family]) for family in FAMILIES},
              "teacher_task": {depth: {key: value for key, value in metrics.items() if key != "per_case"}
                               for depth, metrics in teacher_metrics["depths"].items()},
              "story_episodes": {key: value for key, value in teacher_metrics.get("episodes", {}).items()
                                 if key not in {"episodes", "source_accesses"}},
              "full_head_max_error": max(row["full_head_max_abs_error"] for row in audit["rows"]),
              "delivered_dose_range": [min(row["delivered_l2"] for row in audit["rows"]), max(row["delivered_l2"] for row in audit["rows"])],
              "total_wall_seconds": time.monotonic() - started}
    result["files_sha256"] = {path.name: sha_file(path) for path in sorted(folder.iterdir()) if path.is_file()}
    write_json(folder / "root_summary.json", result)
    print("BPD_T02_ROOT " + json.dumps(result, sort_keys=True, separators=(",", ":")), flush=True)
    return result


def make_preflight(task, calibration, config, out):
    results = {}
    for left, right in itertools.combinations(FAMILIES, 2):
        pilot = []
        for row in calibration:
            # MSE differences are divided by four to meet EvalMath's [-1,1] domain.
            effect = (row["mean_loss"][right] - row["mean_loss"][left]) / 4
            gain_plus = row["mean_loss_by_action"][right]["random_plus"] - row["mean_loss_by_action"][left]["random_plus"]
            gain_minus = row["mean_loss_by_action"][right]["random_minus"] - row["mean_loss_by_action"][left]["random_minus"]
            pilot.append({"unit_id": row["root_id"], "paired_effect": str(effect),
                          "sham_effects": [str((gain_plus - gain_minus) / 8)]})
        spec = {"schema_version": 1, "experiment_id": f"BPD-T02/{task}/{left}-vs-{right}",
                "independent_unit": "independently_trained_model_root", "alpha": "0.05",
                "scientific_min_effect": str(config["scientific_minimum_mse_difference"] / 4),
                "target_effect": str(config["planning_target_mse_difference"] / 4),
                "measurement_resolution": str(config["measurement_resolution_mse"] / 4),
                "sham_quantile": "0.95", "sham_confidence": "0.95",
                "planned_comparisons": config["multiplicity_family_size"],
                "confirm_units_planned": config["comparison_roots_per_task"],
                "pilot": pilot, "pilot_from_development_only": True, "heldout_sealed": False,
                "units_independent": True}
        results[f"{left}_vs_{right}"] = {"input": spec, "result": preflight(spec)}
    artifact = {"task": task, "results": results,
                "verdict": "REDESIGN_OR_PILOT_ONLY",
                "sham_limits": "random signs match physical dose and protected span; signed future Jacobian response is unmatched",
                "confirmation_roots_created": 0, "confirmation_count_field_is_hypothetical": True}
    write_json(out / "preflight.json", artifact)
    return artifact


def common_receipts(task, roots, calibration, preflight_result, config, execution, source_lock, out):
    rows = {family: [] for family in FAMILIES}
    exposure_cases, exposure_roots, audits, training_hashes, datasets = [], [], {}, {}, {}
    for root in calibration + roots:
        folder = out / root["phase"] / root["root_id"].split("/")[-1]
        data = json.loads((folder / "rows.json").read_text())
        if root["phase"] == "comparison":
            for family in FAMILIES:
                rows[family].extend(data[family])
        training = json.loads((folder / "training.json").read_text())
        discovery = json.loads((folder / "discovery.json").read_text())
        exposure_cases.extend(training["training_case_ids"] + discovery["case_ids"])
        # Record composite IDs as well, so the common schema can detect aliasing.
        exposure_cases.extend(_prediction_row_id(root["root_id"], case, action, horizon)
                              for case in training["training_case_ids"] + discovery["case_ids"]
                              for action in EDIT_ACTIONS for horizon in config["evaluation_horizons"])
        if root["phase"] == "calibration":
            exposure_cases.extend(row["case_id"] for row in data["v1"])
        exposure_roots.append(root["root_id"])
        if root["phase"] == "comparison":
            audits[root["root_id"]] = json.loads((folder / "dose_audit.json").read_text())
        training_hashes[root["root_id"]] = {"training": sha_file(folder / "training.json"), "discovery": sha_file(folder / "native_discovery.pt")}
        if root["phase"] == "comparison":
            datasets[root["root_id"]] = sha_file(folder / "evaluation.json")
    checkpoints = {root["root_id"]: root["checkpoint_sha256"] for root in roots}
    count = len(roots)
    cost_roots = calibration + roots
    caps = {key: value if key in {"peak_memory_bytes", "model_parameters", "adapter_parameters"} else value * count
            for key, value in config["resource_caps_per_root_per_family"].items()}
    for key in caps:
        if key not in {"peak_memory_bytes", "model_parameters", "adapter_parameters"}:
            caps[key] = config["resource_caps_per_root_per_family"][key] * len(cost_roots)
    controls_spec = {"actions": ACTION_DOSES, "physical_dose": config["physical_dose"],
                     "boundary_depth": config["boundary_depth"], "head": list(range(11)),
                     "host_controls": ["zero_effect", "privileged_local_directional_jacobian"],
                     "sham": "random direction, H/L-energy and global-dose matched; signed Jacobian unmatched"}
    controls_sha = write_json(out / "controls_manifest.json", controls_spec)
    plan = {"schema_version": 1, "tournament_id": "BPD-T02", "task": task,
            "phase": "development", "status": "registered_development", "lane": "training",
            "evidence_class": "native_development", "entrants": list(FAMILIES), "failure_loss": 4.0,
            "execution_manifest_sha256": canonical_sha256(execution), "controls_sha256": controls_sha,
            "preflight": {"status": "measured_development", "artifact_sha256": sha_file(out / "preflight.json"),
                          "pilot_manifest_sha256": canonical_sha256(calibration),
                          "planner_source_sha256": sha_file(HERE / "vendor/evalmath_preflight.py"),
                          "verdict": preflight_result["verdict"]},
            "scientific_design": {"minimum_meaningful_effect": config["scientific_minimum_mse_difference"],
                                  "matched_sham_floor": None, "matched_sham_floor_status": "uncalibrated",
                                  "estimated_power": None, "estimated_power_status": "unresolved",
                                  "planned_roots": count, "comparison_family": "18 contrasts: six family pairs within each of three gyms",
                                  "selection_exposure": "fixed source recipe; two separate calibration roots per task; all attempts retained"},
            "identity": {"checkpoint_manifest_sha256": canonical_sha256(checkpoints),
                         "dataset_manifest_sha256": canonical_sha256(datasets),
                         "action_set_sha256": canonical_sha256(ACTION_DOSES),
                         "dose_spec_sha256": controls_sha,
                         "training_data_manifest_sha256": canonical_sha256(training_hashes),
                         "initialization_manifest_sha256": canonical_sha256({root["root_id"]: {family: seed_for(root["seed"], family) for family in FAMILIES} for root in roots}),
                         "metric_id": "bounded_probability_effect_mse", "target_reference": "fixed_teacher_probability_effect",
                         "intervention_family": "boundary_state_patch", "prediction_horizons": config["evaluation_horizons"],
                         "independent_unit": "independently_trained_model_root", "generalization_scope": "within_checkpoint_new_cases"},
            "budgets": caps, "training_allocation": {key: caps[key] for key in ("training_examples", "external_labels", "optimizer_updates")},
            "cases": [{"root_id": row["root_id"], "case_id": row["case_id"]} for row in rows["v1"]]}
    validate_plan(plan, require_runnable=True)
    write_json(out / "plan.json", plan)
    receipts = []
    for family in FAMILIES:
        resources = {key: (max(root["resources"][family][key] for root in cost_roots) if key in {"peak_memory_bytes", "model_parameters", "adapter_parameters"}
                           else sum(root["resources"][family][key] for root in cost_roots)) for key in caps}
        learned_checkpoints = {root["root_id"]: root["files_sha256"].get(f"{family}.pt" if family == "v1" else f"{family}.json",
                               root["files_sha256"].get(f"{family}_failure.json")) for root in roots}
        receipt = {"schema_version": 1, "family": family, "tournament_id": "BPD-T02", "lane": "training",
                   "evidence_class": "native_development", "identity": plan["identity"],
                   "plan_sha256": canonical_sha256(plan), "implementation": f"tournament.trm_ci/{family}",
                   "source_commit": execution["source_commit"], "source_hashes": source_lock["source_hashes"],
                   "resources": resources, "training_allocation": plan["training_allocation"],
                   "exposure_case_ids": sorted(set(exposure_cases)), "exposure_root_ids": sorted(set(exposure_roots)),
                   "model_checkpoints": learned_checkpoints,
                   "evidence": {"manifest_sha256": plan["execution_manifest_sha256"], "controls_sha256": controls_sha,
                                "full_head_parity_sha256": canonical_sha256(audits), "physical_dose_audit_sha256": canonical_sha256(audits),
                                "prediction_commitment_sha256": canonical_sha256({root["root_id"]: root["prediction_commitment_sha256"] for root in roots})},
                   "rows": rows[family]}
        write_json(out / f"receipt_{family}.json", receipt)
        receipts.append(receipt)
    score = score_receipts(receipts, plan)
    write_json(out / "score.json", score)
    return score


def descriptive_statistics(roots, config):
    rng = np.random.default_rng(seed_for(config["root_namespace"], "bootstrap"))
    index = rng.integers(0, len(roots), size=(5000, len(roots)))
    summary = {}
    for family in FAMILIES:
        losses = np.asarray([root["mean_loss"][family] for root in roots])
        zero = np.asarray([root["control_mse"]["zero_effect_mse"] for root in roots])
        summary[family] = {"mean_mse": float(losses.mean()), "root_mse_range": [float(losses.min()), float(losses.max())],
                           "gain_over_zero_mse": float((zero - losses).mean()),
                           "relative_mse_to_zero": float(losses.mean() / zero.mean()) if zero.mean() else None,
                           "marginal_root_bootstrap_95": np.quantile(losses[index].mean(1), [.025, .975]).tolist(),
                           "failed_cases": sum(root["failed_cases"][family] for root in roots)}
    return {"families": summary, "controls": {key: float(np.mean([root["control_mse"][key] for root in roots]))
                                               for key in ("zero_effect_mse", "local_jacobian_mse")},
            "target_effect_rms": math.sqrt(float(np.mean([root["control_mse"]["zero_effect_mse"] for root in roots]))),
            "n_model_roots": len(roots), "bootstrap_replicates": 5000,
            "interpretation": "descriptive; intervals are marginal and only four model roots enter each task"}


def run_task(task, output):
    config = json.loads((HERE / "config.json").read_text())
    if task not in config["tasks"]:
        raise ValueError("task is outside registered scope")
    lock = verify_source_lock()
    torch.set_num_threads(config["torch_threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    output.mkdir(parents=True, exist_ok=False)
    source_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    roots = []
    for phase, count in (("calibration", config["calibration_roots_per_task"]), ("comparison", config["comparison_roots_per_task"])):
        for ordinal in range(count):
            root_id = f"BPD-T02/{task}/{phase}-{ordinal:02d}"
            roots.append({"root_id": root_id, "phase": phase, "ordinal": ordinal,
                          "seed": seed_for(config["root_namespace"], task, phase, ordinal)})
    execution = {"study_id": "BPD-T02", "task": task, "phase": "development", "config": config,
                 "roots": roots, "source_commit": source_commit, "source_lock_sha256": sha_file(HERE / "source_lock.json"),
                 "torch_version": torch.__version__, "numpy_version": np.__version__, "python": platform.python_version(),
                 "host": platform.platform(), "confirmation_roots_created": 0,
                 "resource_units": {"training_examples": "teacher case exposures + shared discovery rows + actual fit row exposures",
                                    "forward_calls": "native physical block example invocations + v2c transition row evaluations",
                                    "model_parameters": "one common frozen teacher; equal across families",
                                    "adapter_parameters": "largest fitted surrogate at one root plus shared fitted normalizer",
                                    "wall_seconds": "shared teacher/discovery preparation plus exclusive family fit and prediction",
                                    "peak_memory_bytes": "conservative whole-process high-water RSS, shared across entrants"}}
    write_json(output / "execution_manifest.json", execution)
    write_json(output / "source_lock.json", lock)
    completed, failures, preflight_result = [], [], None
    for item in roots:
        if item["phase"] == "comparison" and preflight_result is None:
            calibration = [row for row in completed if row["phase"] == "calibration"]
            if len(calibration) != config["calibration_roots_per_task"]:
                raise RuntimeError("calibration incomplete; comparison blocked; all attempts archived")
            preflight_result = make_preflight(task, calibration, config, output)
            print("BPD_T02_PREFLIGHT " + json.dumps(preflight_result, sort_keys=True), flush=True)
        folder = output / item["phase"] / item["root_id"].split("/")[-1]
        try:
            completed.append(run_root(task, item["root_id"], item["seed"], item["phase"], config, folder))
        except Exception as error:
            failure = {**item, "task": task, "status": "failed", "error": f"{type(error).__name__}: {error}",
                       "traceback": traceback.format_exc()}
            failures.append(failure)
            write_json(folder / "root_failure.json", failure)
            print("BPD_T02_ROOT_FAILURE " + json.dumps(failure), flush=True)
    write_json(output / "attempts.json", {"completed": completed, "failures": failures})
    if failures:
        raise RuntimeError("native root failures retained; complete common teacher targets unavailable")
    calibration = [row for row in completed if row["phase"] == "calibration"]
    comparison = [row for row in completed if row["phase"] == "comparison"]
    score = common_receipts(task, comparison, calibration, preflight_result, config, execution, lock, output)
    summary = {"study_id": "BPD-T02", "task": task, "source_commit": source_commit,
               "preflight_verdict": preflight_result["verdict"], "scientific_winner": None,
               "statistics": descriptive_statistics(comparison, config), "score": score,
               "comparison_roots": comparison, "calibration_roots": calibration}
    write_json(output / "summary.json", summary)
    print("BPD_T02_SUMMARY " + json.dumps(summary, sort_keys=True, separators=(",", ":")), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=tuple(TASK_SPECS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run_task(args.task, args.output)


if __name__ == "__main__":
    main()
