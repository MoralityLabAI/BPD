#!/usr/bin/env python3
"""Audit downloaded BPD-T02 artifacts and recompute scores without model execution.

Usage:
    python tools/audit_bpd_t02_results.py --input ARTIFACT_ROOT --output REPORT_DIR

Only JSON, CSV and raw file hashes are read. Torch checkpoints remain opaque.
The audit verifies artifact consistency and the recorded committed source; a
fresh execution of native teacher targets is outside this offline audit.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from tournament.harness import canonical_sha256, load_json, score_receipts  # noqa: E402


FAMILIES = ("v1", "v2", "v2b", "v2c")
ACTIONS = ("component_plus", "component_minus", "random_plus", "random_minus")
MAX_RESOURCES = {"peak_memory_bytes", "model_parameters", "adapter_parameters"}
TEACHER_FIELDS = (
    "token_accuracy", "full11_token_accuracy", "exact_task_accuracy",
    "full_vocab_exact_task_accuracy", "mean_task_class_probability_mass",
    "blank_accuracy", "clue_preservation", "board_legality",
)


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def mean(values):
    values = list(values)
    return math.fsum(values) / len(values) if values else None


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def close(first, second, *, absolute=1e-24):
    return (isinstance(first, (int, float)) and not isinstance(first, bool)
            and isinstance(second, (int, float)) and not isinstance(second, bool)
            and math.isfinite(first) and math.isfinite(second)
            and math.isclose(first, second, rel_tol=1e-10, abs_tol=absolute))


def same_tree(first, second):
    if isinstance(first, dict) and isinstance(second, dict):
        return set(first) == set(second) and all(same_tree(first[key], second[key]) for key in first)
    if isinstance(first, list) and isinstance(second, list):
        return len(first) == len(second) and all(same_tree(a, b) for a, b in zip(first, second))
    if isinstance(first, (int, float)) and not isinstance(first, bool):
        return close(first, second)
    return first == second


def squared_error(prediction, target):
    if len(prediction) != len(target) or not target:
        raise ValueError("probability-effect vectors have inconsistent dimensions")
    if any(not isinstance(value, (int, float)) or isinstance(value, bool)
           or not math.isfinite(value) or not -1 <= value <= 1
           for value in (*prediction, *target)):
        raise ValueError("probability-effect vector contains an invalid coordinate")
    return math.fsum((a - b) ** 2 for a, b in zip(prediction, target)) / len(target)


def child(folder, name):
    """Keep artifact-provided file references inside their declared directory."""
    path = Path(name)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"unsafe artifact path: {name!r}")
    resolved = (folder / path).resolve()
    if not resolved.is_relative_to(folder.resolve()):
        raise ValueError(f"artifact symlink leaves its directory: {name!r}")
    return resolved


def seed_for(*parts):
    return int.from_bytes(hashlib.sha256("/".join(map(str, parts)).encode()).digest()[:4], "big")


class Audit:
    def __init__(self):
        self.checks = 0
        self.errors = []
        self.error_count = 0
        self.files_verified = 0
        self._source_cache = {}

    def check(self, condition, where, message):
        self.checks += 1
        if not condition:
            self.error_count += 1
            if len(self.errors) < 100:
                self.errors.append({"where": str(where), "message": message})
        return bool(condition)

    def equal(self, actual, expected, where, label):
        return self.check(actual == expected, where, f"{label} differs")

    def numeric(self, actual, expected, where, label, absolute=1e-24):
        return self.check(close(actual, expected, absolute=absolute), where, f"{label} differs")

    def file_hash(self, path, expected, where):
        valid = isinstance(expected, str) and bool(re.fullmatch(r"[0-9a-f]{64}", expected))
        if not self.check(valid, where, "invalid SHA-256 reference"):
            return None
        if not self.check(path.is_file(), where, f"missing file: {path.name}"):
            return None
        actual = sha_file(path)
        if self.equal(actual, expected, where, f"SHA-256 for {path.name}"):
            self.files_verified += 1
        return actual

    def source(self, execution, lock, folder):
        commit = execution["source_commit"]
        self.check(isinstance(commit, str) and bool(re.fullmatch(r"[0-9a-f]{40}", commit)),
                   folder, "invalid source commit")
        hashes = lock["source_hashes"]
        self.check(bool(hashes), folder, "empty source lock")
        config_bytes = subprocess.check_output(
            ["git", "show", f"{commit}:tournament/trm_ci/config.json"], cwd=REPO, stderr=subprocess.PIPE)
        self.equal(execution["config"], json.loads(config_bytes), folder, "registered execution configuration")
        cache_key = (commit, canonical_sha256(hashes))
        if cache_key in self._source_cache:
            return self._source_cache[cache_key]
        for name, expected in hashes.items():
            child(REPO, name)
            try:
                content = subprocess.check_output(["git", "show", f"{commit}:{name}"],
                                                  cwd=REPO, stderr=subprocess.PIPE)
            except subprocess.CalledProcessError as error:
                self.check(False, folder, f"committed source unavailable: {name}: {error.returncode}")
                continue
            self.equal(hashlib.sha256(content).hexdigest(), expected, folder, f"committed source {name}")
        self.equal(sha_file(REPO / "tournament/harness.py"), hashes["tournament/harness.py"],
                   folder, "local offline scorer source")
        registry_bytes = subprocess.check_output(["git", "show", f"{commit}:versions.json"],
                                                  cwd=REPO, stderr=subprocess.PIPE)
        registry = {entry["id"]: entry for entry in json.loads(registry_bytes)["families"]}
        committed_lock = subprocess.check_output(
            ["git", "show", f"{commit}:tournament/trm_ci/source_lock.json"], cwd=REPO, stderr=subprocess.PIPE)
        self.equal(hashlib.sha256(committed_lock).hexdigest(), execution["source_lock_sha256"],
                   folder, "committed registration lock")
        self._source_cache[cache_key] = registry
        return registry


def audit_physical(audit, data, cases, config, where):
    rows = data["rows"]
    expected = {(case, action) for case in cases for action in ACTIONS}
    observed = [(row["case_id"], row["action"]) for row in rows]
    audit.equal(set(observed), expected, where, "physical case/action coverage")
    audit.equal(len(observed), len(expected), where, "physical row count")
    audit.equal(data["head_coordinates"], list(range(11)), where, "full-head observer")
    audit.equal(data["includes_all_positions_and_prefix"], True, where, "physical observer positions")
    for row in rows:
        passed = (row["full_head_max_abs_error"] <= config["full_head_parity_tolerance"]
                  and abs(row["delivered_l2"] - config["physical_dose"]) <= 5e-6)
        audit.equal(row["passed"], passed, where, "physical row verdict")
        audit.numeric(math.hypot(row["h_displacement_l2"], row["l_displacement_l2"]),
                      row["delivered_l2"], where, "H/L delivered norm", absolute=2e-6)
    audit.equal(data["all_passed"], all(row["passed"] for row in rows), where, "physical overall verdict")
    audit.check(data["all_passed"], where, "physical audit failed")
    return {"all_passed": data["all_passed"], "n_rows": len(rows),
            "full_head_max_abs_error": max(row["full_head_max_abs_error"] for row in rows),
            "delivered_l2_min": min(row["delivered_l2"] for row in rows),
            "delivered_l2_max": max(row["delivered_l2"] for row in rows)}


def audit_teacher(audit, data, evaluation, root, where):
    audit.equal(data["case_ids"], evaluation["case_ids"], where, "teacher evaluation cases")
    audit.equal(data["group_ids"], evaluation["group_ids"], where, "teacher evaluation groups")
    audit.equal(data["full_observer_vocab_ids"], list(range(11)), where, "teacher full observer")
    result = {}
    for depth, metrics in data["depths"].items():
        rows = metrics["per_case"]
        audit.equal([row["case_id"] for row in rows], evaluation["case_ids"], where, f"depth {depth} cases")
        task_correct, full_correct, exact, full_exact = [], [], [], []
        for index, row in enumerate(rows):
            audit.equal(row["gold"], evaluation["gold"][index], where, f"depth {depth} host labels")
            correct = [guess == gold for guess, gold in zip(row["predictions"], row["gold"])]
            full = [guess == gold + 2 for guess, gold in zip(row["full_vocab_predictions"], row["gold"])]
            audit.equal(len(row["predictions"]), len(row["gold"]), where, "task prediction width")
            audit.equal(len(row["full_vocab_predictions"]), len(row["gold"]), where, "full prediction width")
            audit.equal(row["exact_task"], all(correct), where, "case exact task outcome")
            audit.equal(row["full_vocab_exact_task"], all(full), where, "case full-vocabulary outcome")
            audit.numeric(row["token_accuracy"], mean(correct), where, "case token accuracy", absolute=2e-7)
            task_correct.extend(correct)
            full_correct.extend(full)
            exact.append(all(correct))
            full_exact.append(all(full))
        computed = {"token_accuracy": mean(task_correct), "full11_token_accuracy": mean(full_correct),
                    "exact_task_accuracy": mean(exact), "full_vocab_exact_task_accuracy": mean(full_exact),
                    "mean_task_class_probability_mass": mean(row["mean_task_class_probability_mass"] for row in rows)}
        for key, value in computed.items():
            if key != "full11_token_accuracy":
                audit.numeric(metrics[key], value, where, f"depth {depth} {key}", absolute=2e-7)
        for key in ("blank_accuracy", "clue_preservation", "board_legality"):
            if metrics.get(key) is not None:
                row_key = "board_legal" if key == "board_legality" else key
                value = mean(row[row_key] for row in rows)
                audit.numeric(metrics[key], value, where, f"depth {depth} {key}", absolute=2e-7)
                computed[key] = value
            else:
                computed[key] = None
        audit.equal(root["teacher_task"][depth], {key: value for key, value in metrics.items() if key != "per_case"},
                    where, f"teacher root summary depth {depth}")
        result[depth] = computed
    episodes = data.get("episodes")
    episode_summary = None
    if episodes:
        observed = episodes["episodes"]
        successes = sum(row["terminal_success"] for row in observed)
        audit.equal(len(observed), episodes["n"], where, "story episode count")
        audit.equal(dict(Counter(row["ending"] for row in observed)), episodes["ending_histogram"],
                    where, "story ending histogram")
        for row in observed:
            audit.equal(row["terminal_success"], row["ending"] != "unfinished", where, "story terminal success")
            audit.equal(len(row["trajectory"]), episodes["horizon"], where, "story complete trajectory")
        audit.numeric(episodes["host_ending_success_rate"], successes / len(observed), where, "story success rate")
        episode_summary = {"n": len(observed), "successes": successes,
                           "host_ending_success_rate": successes / len(observed),
                           "ending_histogram": episodes["ending_histogram"], "depth": episodes["depth"]}
    return result, episode_summary


def audit_root(audit, folder, expected, execution):
    before_errors, before_files = audit.error_count, audit.files_verified
    root = load_json(folder / "root_summary.json")
    root_id = root["root_id"]
    for key in ("root_id", "phase", "seed"):
        audit.equal(root[key], expected[key], root_id, key)
    audit.equal(root["task"], execution["task"], root_id, "task")
    config = execution["config"]
    registered = root["files_sha256"]
    actual = {path.name for path in folder.iterdir() if path.is_file() and path.name != "root_summary.json"}
    audit.equal(set(registered), actual, root_id, "root file manifest coverage")
    for name, digest in registered.items():
        audit.file_hash(child(folder, name), digest, root_id)
    audit.file_hash(folder / "teacher.pt", root["checkpoint_sha256"], root_id)
    audit.file_hash(folder / "prediction_commitment.json", root["prediction_commitment_sha256"], root_id)
    commitment = load_json(folder / "prediction_commitment.json")
    audit.equal(commitment["root_id"], root_id, root_id, "commitment root")
    audit.equal(commitment["teacher_future_evaluation_executed"], False, root_id, "commitment future-access declaration")
    for name, digest in commitment["adapter_state_sha256"].items():
        audit.file_hash(child(folder, name), digest, root_id)
        audit.equal(registered.get(name), digest, root_id, "committed adapter hash")
    evaluation, training = load_json(folder / "evaluation.json"), load_json(folder / "training.json")
    discovery = load_json(folder / "discovery.json")
    audit.equal(training["task"], execution["task"], root_id, "trained task")
    audit.equal(training["model_root_seed"], expected["seed"], root_id, "teacher root seed")
    audit.equal(training["optimizer_updates"], config["teacher_updates"], root_id, "teacher update count")
    audit.equal(training["parameter_count"], config["resource_caps_per_root_per_family"]["model_parameters"],
                root_id, "teacher parameter count")
    audit.equal(commitment["evaluation_case_ids"], evaluation["case_ids"], root_id, "committed evaluation IDs")
    for key, training_key in (("case_ids", "training_case_ids"), ("group_ids", "training_group_ids")):
        audit.check(not (set(evaluation[key]) & (set(training[training_key]) | set(discovery[key]))),
                    root_id, f"evaluation {key} overlap fitting exposure")
    cases = evaluation["case_ids"]
    audit.equal(len(cases), config["evaluation_cases"], root_id, "evaluation case count")
    audit.equal(len(set(cases)), len(cases), root_id, "unique evaluation case count")
    expected_keys = {f"{root_id}/{case}/{action}/h{h}": (case, action, h)
                     for case in cases for action in ACTIONS for h in config["evaluation_horizons"]}
    rows = load_json(folder / "rows.json")
    control_data = load_json(folder / "controls.json")
    controls = {row["case_id"]: row for row in control_data["rows"]}
    audit.equal(set(controls), set(expected_keys), root_id, "control coverage")
    audit.equal(len(controls), len(control_data["rows"]), root_id, "unique control rows")
    audit.equal(set(rows), set(FAMILIES), root_id, "family coverage")
    reference_targets = {row["case_id"]: row["target_effect"] for row in rows["v1"]}
    recomputed_controls = {}
    for key, control in controls.items():
        target = reference_targets[key]
        zero = squared_error([0.] * len(target), target)
        jvp = squared_error(control["local_jacobian_prediction"], target)
        audit.numeric(control["zero_effect_mse"], zero, key, "zero-effect loss")
        audit.numeric(control["local_jacobian_mse"], jvp, key, "Jacobian loss")
        audit.equal((control["action"], control["horizon"]), expected_keys[key][1:], key, "control action/horizon")
        recomputed_controls[key] = {"zero_effect_mse": zero, "local_jacobian_mse": jvp}
    family_stats, flat_rows, learned = {}, [], {}
    for family in FAMILIES:
        family_rows = {row["case_id"]: row for row in rows[family]}
        audit.equal(set(family_rows), set(expected_keys), root_id, f"{family} prediction coverage")
        audit.equal(len(family_rows), len(rows[family]), root_id, f"{family} unique rows")
        audit.equal(set(commitment["predictions"][family]), set(expected_keys), root_id, f"{family} commitment coverage")
        losses, failed = {}, 0
        for key, row in family_rows.items():
            audit.equal(row["root_id"], root_id, key, "row root")
            audit.equal((row["action"], row["horizon"]), expected_keys[key][1:], key, "row action/horizon")
            audit.equal(row["target_effect"], reference_targets[key], key, "shared teacher target")
            audit.equal(row["predicted_effect"], commitment["predictions"][family][key], key, "sealed prediction")
            if row["status"] == "failed":
                failed += 1
                audit.equal(row["predicted_effect"], None, key, "failed prediction")
                audit.equal(row["failure_reason"], commitment["prediction_errors"].get(f"{family}/{key}"),
                            key, "committed failure reason")
                losses[key] = 4.
            else:
                audit.equal(row["status"], "ok", key, "prediction status")
                losses[key] = squared_error(row["predicted_effect"], row["target_effect"])
            audit.numeric(row["loss"], losses[key], key, "family loss")
        audit.numeric(root["mean_loss"][family], mean(losses.values()), root_id, f"{family} root mean")
        audit.equal(root["failed_cases"][family], failed, root_id, f"{family} failure count")
        family_stats[family] = {"mse": mean(losses.values()), "failed_cases": failed, "n_rows": len(losses)}
        for action in ACTIONS:
            value = mean(losses[key] for key in losses if expected_keys[key][1] == action)
            audit.numeric(root["mean_loss_by_action"][family][action], value, root_id, f"{family}/{action} mean")
        for horizon in config["evaluation_horizons"]:
            keys = [key for key in losses if expected_keys[key][2] == horizon]
            value = mean(losses[key] for key in keys)
            zero = mean(recomputed_controls[key]["zero_effect_mse"] for key in keys)
            jvp = mean(recomputed_controls[key]["local_jacobian_mse"] for key in keys)
            audit.numeric(root["mean_loss_by_horizon"][family][str(horizon)], value,
                          root_id, f"{family}/h{horizon} mean")
            flat_rows.append({"task": execution["task"], "phase": root["phase"], "root_id": root_id,
                              "seed": root["seed"], "family": family, "horizon": horizon,
                              "absolute_depth": config["boundary_depth"] + horizon, "n_rows": len(keys),
                              "failed_cases": sum(family_rows[key]["status"] == "failed" for key in keys),
                              "mse": value, "zero_effect_mse": zero, "local_jacobian_mse": jvp,
                              "mse_to_zero": ratio(value, zero), "mse_to_jvp": ratio(value, jvp),
                              "jvp_to_zero": ratio(jvp, zero), "gain_over_zero_mse": zero - value,
                              "target_effect_rms": math.sqrt(zero)})
        name = f"{family}.pt" if family == "v1" else f"{family}.json"
        if name in registered:
            learned[family] = registered[name]
            audit.equal(commitment["adapter_state_sha256"].get(name), registered[name], root_id, f"{family} learned artifact")
        else:
            learned[family] = registered[f"{family}_failure.json"]
            audit.equal(failed, len(expected_keys), root_id, f"{family} failed-fit complete coverage")
    control_means = {name: mean(row[name] for row in recomputed_controls.values())
                     for name in ("zero_effect_mse", "local_jacobian_mse")}
    for name, value in control_means.items():
        audit.numeric(root["control_mse"][name], value, root_id, name)
        for horizon in config["evaluation_horizons"]:
            value = mean(row[name] for key, row in recomputed_controls.items() if expected_keys[key][2] == horizon)
            audit.numeric(root["controls_by_horizon"][str(horizon)][name], value, root_id, f"{name}/h{horizon}")
    physical = audit_physical(audit, load_json(folder / "dose_audit.json"), cases, config, root_id)
    audit_physical(audit, discovery["dose_audit"], discovery["case_ids"], config, f"{root_id}/discovery")
    audit.numeric(root["full_head_max_error"], physical["full_head_max_abs_error"], root_id, "maximum parity error")
    audit.equal(root["delivered_dose_range"], [physical["delivered_l2_min"], physical["delivered_l2_max"]],
                root_id, "delivered dose range")
    teacher, episodes = audit_teacher(audit, load_json(folder / "teacher_metrics.json"), evaluation, root, root_id)
    for row in flat_rows:
        row.update({f"teacher_{key}": value for key, value in teacher.get(str(row["absolute_depth"]), {}).items()})
        row.update({"physical_n_rows" if key == "n_rows" else key: value for key, value in physical.items()})
    return {"root": root, "folder": folder, "rows": rows, "training": training, "discovery": discovery,
            "evaluation": evaluation, "families": family_stats, "controls": control_means,
            "teacher": teacher, "episodes": episodes, "physical": physical, "learned": learned,
            "flat_rows": flat_rows, "audit": {"root_id": root_id, "phase": root["phase"],
                "status": "pass" if audit.error_count == before_errors else "fail",
                "files_verified": audit.files_verified - before_files, "prediction_rows_per_family": len(expected_keys),
                "teacher_checkpoint_sha256": root["checkpoint_sha256"],
                "prediction_commitment_sha256": root["prediction_commitment_sha256"]}}


def summarize_phase(records):
    if not records:
        return {"n_model_roots": 0}
    zero = mean(record["controls"]["zero_effect_mse"] for record in records)
    jvp = mean(record["controls"]["local_jacobian_mse"] for record in records)
    families = {}
    for family in FAMILIES:
        values = [record["families"][family]["mse"] for record in records]
        loss = mean(values)
        families[family] = {"mean_mse": loss, "root_mse_min": min(values), "root_mse_max": max(values),
                            "mse_to_zero": ratio(loss, zero), "mse_to_jvp": ratio(loss, jvp),
                            "gain_over_zero_mse": zero - loss,
                            "failed_cases": sum(record["families"][family]["failed_cases"] for record in records),
                            "roots_with_failed_cases": sum(record["families"][family]["failed_cases"] > 0 for record in records)}
    horizons = sorted({row["horizon"] for record in records for row in record["flat_rows"]})
    by_horizon = {}
    for horizon in horizons:
        by_horizon[str(horizon)] = {}
        for family in FAMILIES:
            rows = [row for record in records for row in record["flat_rows"]
                    if row["horizon"] == horizon and row["family"] == family]
            loss, baseline, jacobian = (mean(row[key] for row in rows)
                                        for key in ("mse", "zero_effect_mse", "local_jacobian_mse"))
            by_horizon[str(horizon)][family] = {"mean_mse": loss, "zero_effect_mse": baseline,
                "local_jacobian_mse": jacobian, "mse_to_zero": ratio(loss, baseline),
                "mse_to_jvp": ratio(loss, jacobian), "failed_cases": sum(row["failed_cases"] for row in rows)}
    depths = sorted({depth for record in records for depth in record["teacher"]}, key=int)
    teacher = {depth: {key: mean(record["teacher"][depth][key] for record in records
                                     if record["teacher"][depth].get(key) is not None)
                       for key in TEACHER_FIELDS} for depth in depths}
    episodes = [record["episodes"] for record in records if record["episodes"]]
    episode_summary = None
    if episodes:
        histogram = Counter()
        for row in episodes:
            histogram.update(row["ending_histogram"])
        episode_summary = {"n_episodes": sum(row["n"] for row in episodes),
                           "successes": sum(row["successes"] for row in episodes),
                           "mean_root_success_rate": mean(row["host_ending_success_rate"] for row in episodes),
                           "ending_histogram": dict(histogram)}
    return {"n_model_roots": len(records), "families": families, "by_horizon": by_horizon,
            "controls": {"zero_effect_mse": zero, "local_jacobian_mse": jvp,
                         "jvp_to_zero": ratio(jvp, zero), "target_effect_rms": math.sqrt(zero)},
            "teacher_task_by_absolute_depth": teacher, "story_episodes": episode_summary,
            "physical": {"all_passed": all(record["physical"]["all_passed"] for record in records),
                         "full_head_max_abs_error": max(record["physical"]["full_head_max_abs_error"] for record in records),
                         "delivered_l2_min": min(record["physical"]["delivered_l2_min"] for record in records),
                         "delivered_l2_max": max(record["physical"]["delivered_l2_max"] for record in records)}}


def audit_task(audit, folder):
    before = audit.error_count
    execution, lock = load_json(folder / "execution_manifest.json"), load_json(folder / "source_lock.json")
    task = execution["task"]
    audit.equal(execution["study_id"], "BPD-T02", task, "study")
    audit.equal(execution["phase"], "development", task, "development phase")
    audit.equal(execution["confirmation_roots_created"], 0, task, "confirmation root count")
    expected_roots = [
        {"root_id": f"BPD-T02/{task}/{phase}-{ordinal:02d}", "phase": phase, "ordinal": ordinal,
         "seed": seed_for(execution["config"]["root_namespace"], task, phase, ordinal)}
        for phase in ("calibration", "comparison")
        for ordinal in range(execution["config"][f"{phase}_roots_per_task"])]
    audit.equal(execution["roots"], expected_roots, task, "registered model roots")
    audit.file_hash(folder / "source_lock.json", execution["source_lock_sha256"], task)
    registry = audit.source(execution, lock, folder)
    records, failed_roots = [], []
    for expected in execution["roots"]:
        if expected["phase"] not in {"calibration", "comparison"}:
            raise ValueError("unexpected root phase")
        root_folder = child(folder, f"{expected['phase']}/{expected['root_id'].split('/')[-1]}")
        if not (root_folder / "root_summary.json").is_file():
            failure = load_json(root_folder / "root_failure.json") if (root_folder / "root_failure.json").is_file() else None
            failed_roots.append({"root_id": expected["root_id"], "failure": failure})
            audit.check(False, expected["root_id"], "complete root summary unavailable")
            continue
        try:
            records.append(audit_root(audit, root_folder, expected, execution))
        except (ValueError, KeyError, TypeError, OSError, ZeroDivisionError) as error:
            audit.check(False, expected["root_id"], f"root audit stopped: {type(error).__name__}: {error}")
            failed_roots.append({"root_id": expected["root_id"], "audit_error": str(error)})
    attempts, summary = load_json(folder / "attempts.json"), load_json(folder / "summary.json")
    attempt_roots = {row["root_id"]: row for row in attempts["completed"]}
    copied_roots = {row["root_id"]: row for phase in ("calibration", "comparison") for row in summary[f"{phase}_roots"]}
    audit.equal(set(attempt_roots), {record["root"]["root_id"] for record in records}, task, "completed root coverage")
    audit.equal(set(copied_roots), set(attempt_roots), task, "summary root coverage")
    for record in records:
        root_id = record["root"]["root_id"]
        audit.equal(record["root"], attempt_roots.get(root_id), task, "attempt/root summary copy")
        audit.equal(record["root"], copied_roots.get(root_id), task, "task/root summary copy")
    audit.equal(attempts["failures"], [], task, "failed native root attempts")
    calibration = [record for record in records if record["root"]["phase"] == "calibration"]
    comparison = [record for record in records if record["root"]["phase"] == "comparison"]
    for phase, selected in (("calibration", calibration), ("comparison", comparison)):
        audit.equal(len(selected), execution["config"][f"{phase}_roots_per_task"], task, f"{phase} root count")
    plan = load_json(folder / "plan.json")
    receipts = [load_json(folder / f"receipt_{family}.json") for family in FAMILIES]
    score = score_receipts(receipts, plan, family_registry=registry)
    audit.check(same_tree(score, load_json(folder / "score.json")), task, "offline score differs from saved score")
    audit.check(same_tree(score, summary["score"]), task, "offline score differs from task summary")
    audit.equal(plan["execution_manifest_sha256"], canonical_sha256(execution), task, "execution identity")
    audit.file_hash(folder / "controls_manifest.json", plan["controls_sha256"], task)
    audit.file_hash(folder / "preflight.json", plan["preflight"]["artifact_sha256"], task)
    audit.equal(plan["preflight"]["planner_source_sha256"],
                lock["source_hashes"]["tournament/trm_ci/vendor/evalmath_preflight.py"], task, "preflight planner source")
    audit.equal(plan["preflight"]["pilot_manifest_sha256"], canonical_sha256([record["root"] for record in calibration]),
                task, "calibration manifest identity")
    teacher_checkpoints = {record["root"]["root_id"]: record["root"]["checkpoint_sha256"] for record in comparison}
    audit.equal(plan["identity"]["checkpoint_manifest_sha256"], canonical_sha256(teacher_checkpoints), task, "teacher manifest")
    training_hashes = {record["root"]["root_id"]: {"training": sha_file(record["folder"] / "training.json"),
                       "discovery": sha_file(record["folder"] / "native_discovery.pt")} for record in records}
    datasets = {record["root"]["root_id"]: sha_file(record["folder"] / "evaluation.json") for record in comparison}
    audit.equal(plan["identity"]["training_data_manifest_sha256"], canonical_sha256(training_hashes), task, "training manifest")
    audit.equal(plan["identity"]["dataset_manifest_sha256"], canonical_sha256(datasets), task, "evaluation manifest")
    controls_manifest = load_json(folder / "controls_manifest.json")
    audit.equal(plan["identity"]["action_set_sha256"], canonical_sha256(controls_manifest["actions"]), task, "action-set identity")
    audit.equal(plan["identity"]["dose_spec_sha256"], plan["controls_sha256"], task, "physical dose identity")
    initializations = {record["root"]["root_id"]: {family: seed_for(record["root"]["seed"], family)
                       for family in FAMILIES} for record in comparison}
    audit.equal(plan["identity"]["initialization_manifest_sha256"], canonical_sha256(initializations),
                task, "surrogate initialization identity")
    exposure_cases = set()
    for record in records:
        root_id = record["root"]["root_id"]
        used = record["training"]["training_case_ids"] + record["discovery"]["case_ids"]
        exposure_cases.update(used)
        exposure_cases.update(f"{root_id}/{case}/{action}/h{horizon}" for case in used for action in ACTIONS
                              for horizon in execution["config"]["evaluation_horizons"])
        if record["root"]["phase"] == "calibration":
            exposure_cases.update(row["case_id"] for row in record["rows"]["v1"])
    parity = {record["root"]["root_id"]: load_json(record["folder"] / "dose_audit.json") for record in comparison}
    commitments = {record["root"]["root_id"]: record["root"]["prediction_commitment_sha256"] for record in comparison}
    for family, receipt in zip(FAMILIES, receipts):
        audit.equal(receipt["source_commit"], execution["source_commit"], task, f"{family} source commit")
        audit.equal(receipt["source_hashes"], lock["source_hashes"], task, f"{family} source hashes")
        audit.equal(receipt["rows"], [row for record in comparison for row in record["rows"][family]], task, f"{family} receipt rows")
        audit.equal(receipt["model_checkpoints"], {record["root"]["root_id"]: record["learned"][family] for record in comparison},
                    task, f"{family} learned checkpoint references")
        for key in receipt["resources"]:
            values = [record["root"]["resources"][family][key] for record in records]
            value = max(values) if key in MAX_RESOURCES else sum(values)
            audit.numeric(receipt["resources"][key], value, task, f"{family} total resource {key}")
        audit.equal(receipt["evidence"]["prediction_commitment_sha256"], canonical_sha256(commitments), task, "commitment evidence")
        for key in ("full_head_parity_sha256", "physical_dose_audit_sha256"):
            audit.equal(receipt["evidence"][key], canonical_sha256(parity), task, key)
        audit.equal(set(receipt["exposure_root_ids"]), {record["root"]["root_id"] for record in records}, task, "exposure roots")
        audit.equal(set(receipt["exposure_case_ids"]), exposure_cases, task, "complete exposure case ledger")
    phases = {"comparison": summarize_phase(comparison), "calibration": summarize_phase(calibration)}
    for family in FAMILIES:
        audit.numeric(summary["statistics"]["families"][family]["mean_mse"],
                      phases["comparison"]["families"][family]["mean_mse"], task, f"{family} published task mean")
    return {"audit": {"task": task, "artifact_directory": str(folder), "source_commit": execution["source_commit"],
                       "status": "pass" if audit.error_count == before else "fail", "registered_roots": len(execution["roots"]),
                       "completed_roots": len(records), "failed_roots": failed_roots,
                       "roots": [record["audit"] for record in records], "score_recomputed": True,
                       "score_sha256": canonical_sha256(score)},
            "means": {"task": task, "source_commit": execution["source_commit"], "phases": phases,
                      "audit_status": "pass" if audit.error_count == before else "fail",
                      "preflight_verdict": summary["preflight_verdict"], "scientific_winner": score["scientific_winner"]},
            "flat_rows": [row for record in records for row in record["flat_rows"]]}


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def write_csv(path, rows):
    if not rows:
        path.write_text("")
        return
    names = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Extracted artifact root; searched recursively")
    parser.add_argument("--output", type=Path, required=True, help="Directory for JSON and CSV audit reports")
    args = parser.parse_args(argv)
    source, destination = args.input.resolve(), args.output.resolve()
    task_dirs = sorted({path.parent for path in source.rglob("execution_manifest.json")
                        if not path.is_relative_to(destination)})
    destination.mkdir(parents=True, exist_ok=True)
    audit, results = Audit(), []
    audit.check(bool(task_dirs), source, "no execution manifests found")
    for folder in task_dirs:
        try:
            results.append(audit_task(audit, folder))
        except (ValueError, KeyError, TypeError, OSError, ZeroDivisionError, subprocess.CalledProcessError) as error:
            audit.check(False, folder, f"task audit stopped: {type(error).__name__}: {error}")
            results.append({"audit": {"artifact_directory": str(folder), "status": "fail",
                                       "error": str(error)}, "means": None, "flat_rows": []})
    tasks = [result["audit"].get("task") for result in results if result["audit"].get("task")]
    audit.equal(len(tasks), len(set(tasks)), source, "unique task artifact count")
    report = {"schema": "BPD-T02/offline-artifact-audit/v1", "status": "pass" if not audit.error_count else "fail",
              "input": str(source), "task_count": len(task_dirs), "checks": audit.checks,
              "auditor_sha256": sha_file(Path(__file__)), "scorer_sha256": sha_file(REPO / "tournament/harness.py"),
              "files_verified": audit.files_verified, "error_count": audit.error_count, "errors": audit.errors,
              "errors_truncated": audit.error_count > len(audit.errors), "tasks": [result["audit"] for result in results],
              "scope": "Recorded artifacts and committed scorer; checkpoints remain opaque and teacher targets are consumed as saved.",
              "commitment_limit": "File agreement is audited; temporal ordering is supported by the committed runner and its source tests."}
    write_json(destination / "audit.json", report)
    means = [result["means"] for result in results if result["means"] is not None]
    write_json(destination / "task_means.json", {"audit_status": report["status"],
                                                 "aggregation": "equal model-root weight within each phase; ratios of mean losses",
                                                 "tasks": means})
    write_csv(destination / "root_family_horizon.csv", [row for result in results for row in result["flat_rows"]])
    task_rows = []
    for item in means:
        for phase, phase_stats in item["phases"].items():
            for family, values in phase_stats.get("families", {}).items():
                task_rows.append({"task": item["task"], "phase": phase, "family": family,
                                  "n_model_roots": phase_stats["n_model_roots"], **values,
                                  **phase_stats["controls"], **phase_stats["physical"]})
    write_csv(destination / "task_means.csv", task_rows)
    print(json.dumps({"status": report["status"], "tasks": report["task_count"], "checks": audit.checks,
                      "files_verified": audit.files_verified, "errors": audit.error_count,
                      "output": str(destination)}, sort_keys=True))
    return 0 if not audit.error_count else 1


if __name__ == "__main__":
    raise SystemExit(main())
