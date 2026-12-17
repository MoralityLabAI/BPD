#!/usr/bin/env python3
"""Package and replay BPD-T02 numerical evidence without loading any model.

Examples, from the repository root::

    python tools/package_bpd_t02_evidence.py pack --artifacts /path/to/artifacts
    python tools/package_bpd_t02_evidence.py verify \
        --archive tournament/trm_ci/results/evidence.npz

Verification optionally accepts ``--artifacts`` to repeat the exact roundtrip
comparison against the downloaded JSON. NumPy is the sole external dependency.
Every archive member uses a numeric, boolean or Unicode dtype. JSON metadata
is stored as UTF-8 bytes, so loading always uses ``allow_pickle=False``.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


SCHEMA = "BPD-T02/numerical-evidence/v1"
FAMILIES = ("v1", "v2", "v2b", "v2c")
FAILURE_LOSS = 4.0
DEFAULT_ARCHIVE = Path(__file__).resolve().parents[1] / "tournament/trm_ci/results/evidence.npz"
TASK_DOCUMENTS = (
    "execution_manifest.json", "source_lock.json", "preflight.json", "plan.json",
    "score.json", "controls_manifest.json", "summary.json", "attempts.json",
)
ROOT_DOCUMENTS = (
    "root_summary.json", "evaluation.json", "teacher_metrics.json", "dose_audit.json",
    "causal_task_changes.json", "discovery.json",
)
DOSE_COLUMNS = (
    "delivered_l2", "full_head_max_abs_error", "h_displacement_l2", "l_displacement_l2",
    "h_radius_before", "h_radius_after", "l_radius_before", "l_radius_after",
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha(array: np.ndarray) -> str:
    digest = hashlib.sha256(canonical_json({"dtype": array.dtype.str, "shape": list(array.shape)}))
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def exact_array(actual: np.ndarray, expected: np.ndarray, label: str) -> None:
    require(actual.dtype == expected.dtype, f"{label}: dtype changed")
    require(actual.shape == expected.shape, f"{label}: shape changed")
    require(actual.tobytes(order="C") == expected.tobytes(order="C"), f"{label}: array bits changed")


def f64(value: Any) -> np.ndarray:
    return np.asarray(value, dtype="<f8")


def i64(value: Any) -> np.ndarray:
    return np.asarray(value, dtype="<i8")


def indexed_rows(rows: list[dict], root_id: str, label: str) -> dict[str, dict]:
    result = {row["case_id"]: row for row in rows}
    require(len(result) == len(rows), f"{root_id}/{label}: duplicate row case IDs")
    require(all(row.get("root_id", root_id) == root_id for row in rows),
            f"{root_id}/{label}: mixed root IDs")
    return result


def source_file_hashes(folder: Path) -> dict[str, str]:
    return {path.name: sha_file(path) for path in sorted(folder.iterdir()) if path.is_file()}


def collect_root(folder: Path, item: dict, task: str, prefix: str,
                 arrays: dict[str, np.ndarray]) -> dict:
    root_id = item["root_id"]
    documents = {name: read_json(folder / name) for name in ROOT_DOCUMENTS}
    summary, evaluation, teacher = (documents[name] for name in
                                    ("root_summary.json", "evaluation.json", "teacher_metrics.json"))
    require(summary["root_id"] == root_id and summary["task"] == task, f"{root_id}: root identity differs")
    require(summary["phase"] == item["phase"], f"{root_id}: root phase differs")
    hashes = source_file_hashes(folder)
    for name, expected in summary["files_sha256"].items():
        require(hashes.get(name) == expected, f"{root_id}/{name}: original file hash differs")
    require(hashes.get("teacher.pt") == summary["checkpoint_sha256"], f"{root_id}: checkpoint hash differs")
    require(hashes.get("prediction_commitment.json") == summary["prediction_commitment_sha256"],
            f"{root_id}: prediction commitment hash differs")

    rows = read_json(folder / "rows.json")
    controls = read_json(folder / "controls.json")
    commitment = read_json(folder / "prediction_commitment.json")
    require(set(rows) == set(FAMILIES), f"{root_id}: expected all four families")
    reference = rows[FAMILIES[0]]
    row_ids = [row["case_id"] for row in reference]
    require(len(set(row_ids)) == len(row_ids) and len(row_ids) > 0, f"{root_id}: invalid reference row IDs")
    case_ids = evaluation["case_ids"]
    case_index = {case_id: index for index, case_id in enumerate(case_ids)}
    require(len(case_index) == len(case_ids), f"{root_id}: duplicate evaluation case IDs")
    require(commitment["evaluation_case_ids"] == case_ids, f"{root_id}: committed case IDs differ")
    actions, horizons, row_case_index = [], [], []
    for row in reference:
        action, horizon = row["action"], row["horizon"]
        matches = [i for case_id, i in case_index.items()
                   if row["case_id"] == f"{root_id}/{case_id}/{action}/h{horizon}"]
        require(len(matches) == 1, f"{root_id}: row does not identify exactly one raw evaluation case")
        actions.append(action)
        horizons.append(horizon)
        row_case_index.append(matches[0])

    def put(name: str, value: Any, dtype: Any = None) -> np.ndarray:
        array = np.asarray(value, dtype=dtype)
        require(not array.dtype.hasobject, f"{root_id}/{name}: object dtype is forbidden")
        arrays[f"{prefix}__{name}"] = array
        return array

    put("case_ids", case_ids, str)
    put("group_ids", evaluation["group_ids"], str)
    put("row_case_ids", row_ids, str)
    put("row_case_index", row_case_index, "<i8")
    put("actions", actions, str)
    put("horizons", horizons, "<i8")
    target = put("target_effect", [row["target_effect"] for row in reference], "<f8")
    require(target.ndim == 2 and target.shape[1] % 11 == 0 and np.isfinite(target).all(),
            f"{root_id}: invalid full-head targets")
    predicted = np.full((len(FAMILIES), *target.shape), np.nan, dtype="<f8")
    present = np.zeros((len(FAMILIES), len(reference)), dtype=bool)
    status, reasons, reason_present, recorded_loss, original_order, extra_fields = [], [], [], [], {}, {}
    excluded_fields = {"root_id", "case_id", "action", "horizon", "target_effect", "predicted_effect",
                       "status", "failure_reason", "loss"}
    for family_index, family in enumerate(FAMILIES):
        mapping = indexed_rows(rows[family], root_id, family)
        require(set(mapping) == set(row_ids), f"{root_id}/{family}: case coverage differs")
        original_order[family] = [row_ids.index(row["case_id"]) for row in rows[family]]
        family_status, family_reasons, family_reason_present, family_loss, family_extras = [], [], [], [], []
        for row_index, row_id in enumerate(row_ids):
            row = mapping[row_id]
            require(row["action"] == actions[row_index] and row["horizon"] == horizons[row_index],
                    f"{root_id}/{family}: row action or horizon differs")
            exact_array(f64(row["target_effect"]), target[row_index], f"{root_id}/{family}/target")
            require(row["status"] in ("ok", "failed"), f"{root_id}/{family}: undeclared row status")
            value = row["predicted_effect"]
            committed = commitment["predictions"][family][row_id]
            require((value is None) == (committed is None), f"{root_id}/{family}: commitment presence differs")
            if value is not None:
                candidate = f64(value)
                require(candidate.shape == target[row_index].shape and np.isfinite(candidate).all(),
                        f"{root_id}/{family}: invalid predicted effect")
                exact_array(candidate, f64(committed), f"{root_id}/{family}/committed_prediction")
                predicted[family_index, row_index] = candidate
                present[family_index, row_index] = True
            require((row["status"] == "ok") == (value is not None), f"{root_id}/{family}: status disagrees with prediction")
            reason = row.get("failure_reason", "")
            require(isinstance(reason, str), f"{root_id}/{family}: failure reason must be text")
            family_status.append(row["status"])
            family_reasons.append(reason)
            family_reason_present.append("failure_reason" in row)
            family_loss.append(row["loss"])
            family_extras.append({key: value for key, value in row.items() if key not in excluded_fields})
        status.append(family_status)
        reasons.append(family_reasons)
        reason_present.append(family_reason_present)
        recorded_loss.append(family_loss)
        extra_fields[family] = family_extras
    put("predicted_effect", predicted)
    put("prediction_present", present)
    put("status", status, str)
    put("failure_reason", reasons, str)
    put("failure_reason_present", reason_present, bool)
    put("recorded_loss", recorded_loss, "<f8")

    control_rows = indexed_rows(controls["rows"], root_id, "controls")
    require(set(control_rows) == set(row_ids), f"{root_id}: control case coverage differs")
    aligned_controls = [control_rows[row_id] for row_id in row_ids]
    for index, row in enumerate(aligned_controls):
        require(row["action"] == actions[index] and row["horizon"] == horizons[index],
                f"{root_id}: control action or horizon differs")
    put("local_jacobian_prediction", [row["local_jacobian_prediction"] for row in aligned_controls], "<f8")
    put("recorded_zero_effect_mse", [row["zero_effect_mse"] for row in aligned_controls], "<f8")
    put("recorded_local_jacobian_mse", [row["local_jacobian_mse"] for row in aligned_controls], "<f8")
    put("inputs", evaluation["inputs"], "<i8")
    gold = put("gold", evaluation["gold"], "<i8")
    depths = sorted(int(depth) for depth in teacher["depths"])
    put("teacher_depths", depths, "<i8")
    task_predictions, full_predictions, exact, full_exact, accuracy = [], [], [], [], []
    for depth in depths:
        per_case = indexed_rows(teacher["depths"][str(depth)]["per_case"], root_id, f"teacher_depth_{depth}")
        require(set(per_case) == set(case_ids), f"{root_id}: teacher case coverage differs")
        ordered = [per_case[case_id] for case_id in case_ids]
        exact_array(i64([row["gold"] for row in ordered]), gold, f"{root_id}/teacher_gold")
        task_predictions.append([row["predictions"] for row in ordered])
        full_predictions.append([row["full_vocab_predictions"] for row in ordered])
        exact.append([row["exact_task"] for row in ordered])
        full_exact.append([row["full_vocab_exact_task"] for row in ordered])
        accuracy.append([row["token_accuracy"] for row in ordered])
    put("teacher_predictions", task_predictions, "<i8")
    put("teacher_full_vocab_predictions", full_predictions, "<i8")
    put("teacher_exact_task", exact, bool)
    put("teacher_full_vocab_exact_task", full_exact, bool)
    put("teacher_token_accuracy", accuracy, "<f8")
    dose = documents["dose_audit.json"]["rows"]
    put("dose_case_ids", [row["case_id"] for row in dose], str)
    put("dose_actions", [row["action"] for row in dose], str)
    put("dose_values", [[row[column] for column in DOSE_COLUMNS] for row in dose], "<f8")
    put("dose_passed", [row["passed"] for row in dose], bool)
    return {
        **item, "task": task, "array_prefix": prefix,
        "n_cases": len(case_ids), "n_effect_rows": len(reference), "effect_width": target.shape[1],
        "checkpoint_sha256": summary["checkpoint_sha256"],
        "source_file_sha256": hashes,
        "documents": documents,
        "original_row_order_by_family": original_order,
        "row_extra_fields_by_family": extra_fields,
        "control_row_order": [row_ids.index(row["case_id"]) for row in controls["rows"]],
        "control_metadata": {key: value for key, value in controls.items() if key != "rows"},
        "prediction_commitment_metadata": {key: value for key, value in commitment.items() if key != "predictions"},
    }


def build_arrays(artifacts: Path) -> dict[str, np.ndarray]:
    manifests = sorted(artifacts.rglob("execution_manifest.json"))
    require(bool(manifests), "No execution_manifest.json files found")
    metadata = {
        "schema": SCHEMA, "families": list(FAMILIES), "failure_loss": FAILURE_LOSS,
        "float_storage": "IEEE-754 little-endian float64; source JSON float values preserved bit for bit",
        "missing_prediction": "NaN fill with explicit prediction_present=False; recorded failed loss is 4.0",
        "head_coordinates": list(range(11)), "dose_columns": list(DOSE_COLUMNS),
        "array_keys": "<root array_prefix>__<field>; metadata_json is UTF-8 in a uint8 array",
        "tasks": {}, "roots": [],
    }
    arrays: dict[str, np.ndarray] = {}
    seen_roots: set[str] = set()
    for path in manifests:
        execution = read_json(path)
        task, folder = execution["task"], path.parent
        require(task not in metadata["tasks"], f"Duplicate task execution manifest: {task}")
        require(execution["study_id"] == "BPD-T02", f"{task}: unexpected study")
        documents = {name: read_json(folder / name) for name in TASK_DOCUMENTS}
        hashes = {name: sha_file(folder / name) for name in TASK_DOCUMENTS}
        require(hashes["source_lock.json"] == execution["source_lock_sha256"], f"{task}: source-lock hash differs")
        receipts = {}
        for family in FAMILIES:
            name = f"receipt_{family}.json"
            receipt = read_json(folder / name)
            require(receipt["family"] == family, f"{task}: receipt family differs")
            receipts[family] = {key: value for key, value in receipt.items() if key != "rows"}
            hashes[name] = sha_file(folder / name)
        metadata["tasks"][task] = {
            "artifact_relative_directory": folder.relative_to(artifacts).as_posix(),
            "source_commit": execution["source_commit"], "source_file_sha256": hashes,
            "documents": documents, "receipt_metadata_without_rows": receipts,
        }
        for item in execution["roots"]:
            require(item["root_id"] not in seen_roots, f"Duplicate root: {item['root_id']}")
            seen_roots.add(item["root_id"])
            root_folder = folder / item["phase"] / item["root_id"].rsplit("/", 1)[1]
            root = collect_root(root_folder, item, task, f"r{len(metadata['roots']):03d}", arrays)
            metadata["roots"].append(root)
    metadata["counts"] = {
        "tasks": len(metadata["tasks"]), "roots": len(metadata["roots"]),
        "roots_by_phase": dict(sorted(Counter(root["phase"] for root in metadata["roots"]).items())),
        "evaluation_cases": sum(root["n_cases"] for root in metadata["roots"]),
        "effect_rows": sum(root["n_effect_rows"] for root in metadata["roots"]),
        "family_predictions": len(FAMILIES) * sum(root["n_effect_rows"] for root in metadata["roots"]),
        "target_coordinates": sum(root["n_effect_rows"] * root["effect_width"] for root in metadata["roots"]),
    }
    arrays["metadata_json"] = np.frombuffer(canonical_json(metadata), dtype=np.uint8).copy()
    return arrays


def load_archive(path: Path) -> tuple[dict[str, np.ndarray], dict]:
    with np.load(path, allow_pickle=False) as source:
        arrays = {name: source[name] for name in source.files}
    require(all(not array.dtype.hasobject for array in arrays.values()), "Archive contains an object dtype")
    require(arrays["metadata_json"].dtype == np.dtype("uint8"), "Metadata must be a uint8 UTF-8 array")
    metadata = json.loads(arrays["metadata_json"].tobytes().decode("utf-8"))
    require(metadata["schema"] == SCHEMA and metadata["families"] == list(FAMILIES), "Unsupported evidence schema")
    return arrays, metadata


def check_recorded(actual: np.ndarray, recorded: np.ndarray, label: str) -> float:
    require(actual.shape == recorded.shape, f"{label}: recorded shape differs")
    require(np.isfinite(actual).all() and np.isfinite(recorded).all(), f"{label}: nonfinite loss")
    require(np.allclose(actual, recorded, rtol=1e-12, atol=0), f"{label}: recomputed MSE differs")
    return float(np.max(np.abs(actual - recorded))) if actual.size else 0.0


def replay_mse(arrays: dict[str, np.ndarray], metadata: dict) -> dict:
    roots, largest_delta = [], 0.0
    for root in metadata["roots"]:
        prefix = root["array_prefix"] + "__"
        get = lambda field: arrays[prefix + field]
        target, predicted, present = get("target_effect"), get("predicted_effect"), get("prediction_present")
        require(target.dtype == np.dtype("<f8") and predicted.dtype == np.dtype("<f8"), "Effect dtype must remain float64")
        require(target.shape == (root["n_effect_rows"], root["effect_width"]), "Target geometry differs")
        require(predicted.shape == (len(FAMILIES), *target.shape), "Prediction geometry differs")
        require(present.shape == predicted.shape[:2], "Presence mask geometry differs")
        require(np.isfinite(target).all() and np.isfinite(predicted[present]).all(), "Nonfinite available effect")
        require(np.array_equal(get("status") == "ok", present), "Status disagrees with prediction presence")
        losses = np.full(present.shape, FAILURE_LOSS, dtype=np.float64)
        for family_index in range(len(FAMILIES)):
            available = present[family_index]
            losses[family_index, available] = np.mean(
                (predicted[family_index, available] - target[available]) ** 2, axis=-1,
            )
        zero = np.mean(target ** 2, axis=-1)
        jacobian = np.mean((get("local_jacobian_prediction") - target) ** 2, axis=-1)
        for actual, recorded, label in (
            (losses, get("recorded_loss"), "family"),
            (zero, get("recorded_zero_effect_mse"), "zero"),
            (jacobian, get("recorded_local_jacobian_mse"), "Jacobian"),
        ):
            largest_delta = max(largest_delta, check_recorded(actual, recorded, root["root_id"] + "/" + label))
        means = losses.mean(axis=1)
        source_summary = root["documents"]["root_summary.json"]
        largest_delta = max(largest_delta, check_recorded(
            means, f64([source_summary["mean_loss"][family] for family in FAMILIES]), root["root_id"] + "/root_means",
        ))
        root_result = {
            "root_id": root["root_id"], "task": root["task"], "phase": root["phase"],
            "rows": root["n_effect_rows"], "mean_mse": dict(zip(FAMILIES, map(float, means))),
            "zero_effect_mse": float(zero.mean()), "local_jacobian_mse": float(jacobian.mean()),
            "failed_predictions": {family: int((~present[i]).sum()) for i, family in enumerate(FAMILIES)},
        }
        root_result["mean_mse_by_horizon"] = {
            str(int(horizon)): {family: float(losses[i, get("horizons") == horizon].mean())
                               for i, family in enumerate(FAMILIES)}
            for horizon in np.unique(get("horizons"))
        }
        roots.append(root_result)
    tasks = {}
    for task in metadata["tasks"]:
        tasks[task] = {}
        for phase in sorted({root["phase"] for root in roots if root["task"] == task}):
            chosen = [root for root in roots if root["task"] == task and root["phase"] == phase]
            tasks[task][phase] = {
                "independent_model_roots": len(chosen),
                "root_equal_mean_mse": {
                    family: float(np.mean([root["mean_mse"][family] for root in chosen])) for family in FAMILIES
                },
                "zero_effect_mse": float(np.mean([root["zero_effect_mse"] for root in chosen])),
                "local_jacobian_mse": float(np.mean([root["local_jacobian_mse"] for root in chosen])),
            }
    return {"counts": metadata["counts"], "all_recorded_mse_recomputed": True,
            "maximum_absolute_mse_roundoff": largest_delta, "tasks": tasks, "roots": roots}


def verify_archive(archive: Path, manifest: Path | None = None,
                   artifacts: Path | None = None) -> tuple[dict, dict[str, np.ndarray], dict]:
    arrays, metadata = load_archive(archive)
    if manifest is not None:
        expected = read_json(manifest)
        require(expected["schema"] == SCHEMA, "Manifest schema differs")
        require(expected["archive_sha256"] == sha_file(archive), "Archive SHA-256 differs from manifest")
        require(expected["archive_bytes"] == archive.stat().st_size, "Archive size differs from manifest")
        require(set(expected["array_sha256"]) == set(arrays), "Manifest array coverage differs")
        for name, array in arrays.items():
            require(expected["array_sha256"][name] == array_sha(array), f"{name}: array digest differs")
    exact_source = False
    if artifacts is not None:
        original = build_arrays(artifacts)
        require(set(original) == set(arrays), "Source roundtrip array coverage differs")
        for name, value in original.items():
            exact_array(arrays[name], value, name)
        exact_source = True
    replay = replay_mse(arrays, metadata)
    replay.update(archive_sha256=sha_file(archive), archive_bytes=archive.stat().st_size,
                  array_count=len(arrays), allow_pickle=False, exact_source_json_roundtrip=exact_source)
    return replay, arrays, metadata


def pack(artifacts: Path, output: Path, manifest: Path) -> dict:
    arrays = build_arrays(artifacts)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    with temporary.open("wb") as destination:
        np.savez_compressed(destination, **arrays)
    temporary.replace(output)
    loaded, metadata = load_archive(output)
    require(set(arrays) == set(loaded), "Roundtrip array coverage differs")
    for name, original in arrays.items():
        exact_array(loaded[name], original, name)
    replay = replay_mse(loaded, metadata)
    document = {
        "schema": SCHEMA, "archive": output.name, "archive_sha256": sha_file(output),
        "archive_bytes": output.stat().st_size, "uncompressed_array_bytes": sum(array.nbytes for array in arrays.values()),
        "array_count": len(arrays), "array_sha256": {name: array_sha(value) for name, value in sorted(arrays.items())},
        "packer": "tools/package_bpd_t02_evidence.py", "packer_sha256": sha_file(Path(__file__)),
        "source_commits": sorted({task["source_commit"] for task in metadata["tasks"].values()}),
        "roundtrip": {"all_source_json_arrays_bit_exact": True, "metadata_exact": True,
                      "float_dtype": "float64", "allow_pickle": False,
                      "source_file_and_checkpoint_hashes_verified": True},
        "preserved": {
            "numerical_arrays": "raw case and group IDs, row IDs, actions, horizons, full11 target and four family effects, status/failure reasons, JVP effects, original MSE, teacher gold and categorical outcomes, physical dose audit",
            "root_json": list(ROOT_DOCUMENTS),
            "task_json": list(TASK_DOCUMENTS),
            "other_metadata": "full source/checkpoint/artifact hashes, receipt headers, commitment headers, control metadata and original row order",
            "model_checkpoints": "hashes retained; binary model weights remain in the original CI artifacts",
        },
        "verification_command": "python tools/package_bpd_t02_evidence.py verify --archive tournament/trm_ci/results/evidence.npz",
        "replay": replay,
    }
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(document, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    verified, _, _ = verify_archive(output, manifest)
    verified["exact_source_json_roundtrip"] = True
    return verified


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    packaging = subparsers.add_parser("pack", help="Package downloaded artifacts and verify exact roundtrip")
    packaging.add_argument("--artifacts", type=Path, required=True)
    packaging.add_argument("--output", type=Path, default=DEFAULT_ARCHIVE)
    packaging.add_argument("--manifest", type=Path)
    verification = subparsers.add_parser("verify", help="Recompute every MSE from numerical evidence")
    verification.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    verification.add_argument("--manifest", type=Path)
    verification.add_argument("--artifacts", type=Path, help="Also compare every array bit with original JSON")
    args = parser.parse_args()
    if args.command == "pack":
        manifest = args.manifest or args.output.with_name("EVIDENCE_MANIFEST.json")
        result = pack(args.artifacts.resolve(), args.output.resolve(), manifest.resolve())
    else:
        manifest = args.manifest or args.archive.with_name("EVIDENCE_MANIFEST.json")
        result, _, _ = verify_archive(args.archive.resolve(), manifest.resolve() if manifest.exists() else None,
                                      args.artifacts.resolve() if args.artifacts is not None else None)
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
