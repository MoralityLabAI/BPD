"""Run source-pinned EvalMath on constructed ISP-04 results, preserving scope."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

EVALMATH_COMMIT = "3c9afc089d4e3ef57b876d19952a270fe44944dc"
PREFLIGHT_SHA256 = "c2621a7900930f81ed53799ce439ee1c8f2d7006918a04ef57b5381630d15494"


def specification(rows):
    roots = [row for row in rows if row["variant"] == "open"]
    return {
        "schema_version": 1,
        "experiment_id": "ISP-04-finite-fixture-scope",
        "independent_unit": "constructed operator setting; no sampled model root",
        "alpha": "1/20", "scientific_min_effect": "1/10", "target_effect": "1/5",
        "measurement_resolution": "0", "sham_quantile": "19/20", "sham_confidence": "19/20",
        "planned_comparisons": 5, "confirm_units_planned": 59,
        "pilot_from_development_only": True,
        "heldout_sealed": False, "units_independent": False,
        "pilot": [{"unit_id": row["root"],
                   "paired_effect": str(int(row["methods"]["rescaled_float64"]["replay"]["accepted"])
                                        - int(row["methods"]["physical_norm_matched_random"]["replay"]["accepted"])),
                   "sham_effects": [str(int(row["methods"]["physical_norm_matched_random"]["replay"]["accepted"]))]}
                  for row in roots],
        "scope": "finite structural fixtures; no confirmation is planned or authorized by this record",
        "hypothetical_confirmation_count": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", required=True, type=Path)
    parser.add_argument("--evalmath-script", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if hashlib.sha256(args.evalmath_script.read_bytes()).hexdigest() != PREFLIGHT_SHA256:
        parser.error("EvalMath script differs from the pinned source")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("output must be new or empty")
    rows = [json.loads(line) for line in args.cases.read_text().splitlines()]
    args.output.mkdir(parents=True, exist_ok=True)
    pilot = args.output / "pilot.json"
    pilot.write_text(json.dumps(specification(rows), indent=2) + "\n")
    report = args.output / "preflight.json"
    result = subprocess.run([sys.executable, str(args.evalmath_script), "--pilot", str(pilot),
                             "--out", str(report), "--strict"], timeout=20, check=False)
    if result.returncode != 2 or json.loads(report.read_text())["decision"] != "REDESIGN_OR_PILOT_ONLY":
        raise RuntimeError("finite fixture scope must reject a mechanistic confirmation label")
    receipt = {"evalmath_commit": EVALMATH_COMMIT, "script_sha256": PREFLIGHT_SHA256,
               "cases_sha256": hashlib.sha256(args.cases.read_bytes()).hexdigest(),
               "expected_strict_exit": 2, "actual_strict_exit": result.returncode,
               "evidence_class": "exact finite domain with floating numerical diagnostics",
               "confirmation_authorized": False}
    (args.output / "source_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(report.read_text())


if __name__ == "__main__":
    main()
