"""Read-only arithmetic and source audit of retained CTC-01 evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(root: Path) -> dict:
    results = root / "results"
    failures, source_checks = [], {}
    for name in ("finite_manifest.json", "implicit_registration.json"):
        manifest = json.loads((results / name).read_text())
        for path, expected in manifest["source_sha256"].items():
            observed = sha(root / path)
            source_checks[path] = observed
            if expected != observed:
                failures.append(f"source identity changed: {path}")
    cases = {r["case_id"]: r for r in
             map(json.loads, (results / "finite_cases.jsonl").read_text().splitlines())}
    rows = list(map(json.loads, (results / "finite_results.jsonl").read_text().splitlines()))
    manifest = json.loads((results / "finite_manifest.json").read_text())
    z = manifest["z"]
    largest_residual_delta = 0.0
    for row in rows:
        case = cases[row["case_id"]]
        P, state, p0, target = (np.array(case["P"]), np.array(row["state"]),
                                 np.array(case["p0"]), np.array(case["target"]))
        actual = (float(np.abs(state - P @ state).sum()),
                  float(np.abs(state - z * p0 - (1 - z) * P @ state).sum()),
                  float(np.abs(state - target).sum() / 2))
        stored = (row["stationary_l1_residual"], row["restart_l1_residual"],
                  row["half_l1_error_to_selected_limit"])
        delta = max(abs(a - b) for a, b in zip(actual, stored))
        largest_residual_delta = max(largest_residual_delta, delta)
        if delta > 1e-12:
            failures.append(f"serialized state arithmetic mismatch: {row['case_id']} {row['arm']}")
    for case in cases.values():
        P, target = np.array(case["P"]), np.array(case["target"])
        if np.max(np.abs(P @ target - target)) > 1e-12:
            failures.append(f"stored target violates its recurrence: {case['case_id']}")
    implicit = json.loads((results / "implicit.json").read_text())
    root_methods = {}
    for row in implicit["rows"]:
        root_methods.setdefault(row["root_id"], set()).add(row["method"])
        if row["status"] != "completed":
            failures.append(f"training failure retained: {row['root_id']} {row['method']}")
        split_hashes = row["input_sha256"]
        if len(set(split_hashes.values())) != len(split_hashes):
            failures.append(f"training input split collision: {row['root_id']}")
    expected_methods = set(implicit["config"]["methods"])
    if any(methods != expected_methods for methods in root_methods.values()):
        failures.append("incomplete paired training root")
    addendum = json.loads((results / "stationary_addendum.json").read_text())
    if sha(root / "stationary.py") != addendum["source_sha256"]:
        failures.append("stationary source identity changed")
    if sha(results / "finite_cases.jsonl") != addendum["primary_cases_sha256"]:
        failures.append("stationary addendum case binding changed")
    replay = json.loads((results / "finite_replay_audit.json").read_text())
    if replay["numerical_row_mismatches"] or not replay["trained_parameter_arrays_exactly_equal"]:
        failures.append("replay discrepancy")
    result = {"schema": "CTC01/parent-arithmetic-audit/v1",
              "source_hashes_match": not any("source identity" in s for s in failures),
              "source_checks": source_checks, "case_count": len(cases),
              "finite_rows_checked": len(rows),
              "largest_serialized_arithmetic_difference": largest_residual_delta,
              "paired_training_roots": len(root_methods),
              "completed_training_fits": len(implicit["rows"]),
              "stationary_addendum_cases": addendum["n_cases"],
              "failures": failures,
              "status": "passed" if not failures else "failed",
              "scope": "Source binding and independent arithmetic on stored states; same-host numerical evidence",
              "receipt_sha256": {p.name: sha(p) for p in sorted(results.glob("*.json"))
                                  if p.name != "validation.json"}}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).parent)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    receipt = audit(args.root)
    payload = json.dumps(receipt, indent=2) + "\n"
    if args.output:
        args.output.write_text(payload)
    print(json.dumps({k: v for k, v in receipt.items()
                      if k not in {"receipt_sha256", "source_checks"}}, indent=2))
    raise SystemExit(0 if receipt["status"] == "passed" else 1)
