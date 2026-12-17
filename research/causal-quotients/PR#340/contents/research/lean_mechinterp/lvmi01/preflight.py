"""Build strict EvalMath inputs from measured LVMI01 development roots.

Seed-level contrasts preserve the paired design. Exhaustive donor cases never
increase the count of independent training roots. Outputs retain the planner's
pilot-only decision and its raw exit code.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from model import write_json

HERE = Path(__file__).resolve().parent


def build_spec(summary: dict, architecture: str) -> dict:
    roots = [r for r in summary["roots"] if r["architecture"] == architecture]
    seeds = sorted({row["seed"] for row in roots})
    pilot = []
    for seed in seeds:
        selected = {r["arm"]: r for r in roots if r["seed"] == seed}
        if not {"causal_iit", "state_aux"} <= set(selected):
            raise ValueError(f"seed {seed}: missing registered paired arms")
        causal, aux = selected["causal_iit"], selected["state_aux"]
        if not causal.get("kernel_checked") or not aux.get("kernel_checked"):
            raise ValueError(f"seed {seed}: incomplete exact certificates")
        shams = causal["sham_label_change_correct"]
        if len(shams) != 3:
            raise ValueError("all three equal-dose sham coordinate counts required")
        pilot.append({
            "unit_id": f"{architecture}-seed-{seed}",
            "paired_effect": str(Fraction(causal["interchange_correct"] - aux["interchange_correct"], 64)),
            "sham_effects": [str(Fraction(shams[i] - shams[j], 32))
                             for i in range(3) for j in range(i + 1, 3)],
        })
    if not pilot:
        raise ValueError("measured development roots required")
    return {
        "schema_version": 1, "experiment_id": f"LVMI01-{architecture}",
        "independent_unit": "paired training seed within one architecture",
        "alpha": "0.05", "scientific_min_effect": "0.10", "target_effect": "0.20",
        "measurement_resolution": "1/64", "sham_quantile": "0.95", "sham_confidence": "0.95",
        "planned_comparisons": 4, "confirm_units_planned": 64,
        "pilot_from_development_only": True, "heldout_sealed": False,
        "units_independent": True, "pilot": pilot,
        "confirmation_plan_status": "hypothetical planning input only; no confirmation allocation or authorization",
        "sham_source": "within-root equal-dose coordinate sham differences on the 32 label-changing donor pairs",
        "selection_exposure": "all finite cases exposed; method development only",
    }


def run_preflight(summary_path: Path, planner: Path, output_dir: Path) -> dict:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = json.loads(summary_path.read_text())
    results = {}
    for architecture in sorted({r["architecture"] for r in summary["roots"]}):
        spec = build_spec(summary, architecture)
        pilot_path = output_dir / f"{architecture}_pilot.json"
        result_path = output_dir / f"{architecture}_preflight.json"
        write_json(pilot_path, spec)
        process = subprocess.run([sys.executable, str(planner), "--pilot", str(pilot_path),
                                  "--out", str(result_path), "--strict"], capture_output=True, text=True)
        (output_dir / f"{architecture}.log").write_text(process.stdout + process.stderr)
        if process.returncode not in (0, 2) or not result_path.exists():
            raise RuntimeError(f"EvalMath planner failed: {process.returncode}")
        result = json.loads(result_path.read_text())
        results[architecture] = {"decision": result["decision"], "reasons": result["reasons"],
                                 "strict_exit_code": process.returncode, "pilot_worlds": result["pilot_worlds"]}
    receipt = {
        "schema": "LVMI01/EvalMath-receipt/v1", "results": results,
        "planner_sha256": hashlib.sha256(planner.read_bytes()).hexdigest(),
        "input_summary_sha256": hashlib.sha256(summary_path.read_bytes()).hexdigest(),
        "scope": "planning from development roots; finite correctness proofs remain a separate evidence class",
    }
    write_json(output_dir / "receipt.json", receipt)
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--planner", type=Path, default=HERE / "vendor" / "evalmath_preflight.py")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run_preflight(args.summary, args.planner, args.out)
    print(json.dumps(result, indent=2))
    return 2 if any(r["decision"] != "READY_FOR_CONFIRMATION" for r in result["results"].values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
