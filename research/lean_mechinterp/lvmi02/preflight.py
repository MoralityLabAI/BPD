"""Build pinned EvalMath --report --strict inputs from LVMI02 development roots.

Strictly preserves independent model roots as the statistical unit (never
counting repeated pairs or continuations as new roots) and preserves exact
v2 reports and raw --strict exit codes.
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


def build_pilot_spec(
    dev_roots: list[dict],
    architecture: str,
    *,
    delivery_failed: bool = False,
    delivery_evidence_ref: str | None = None,
) -> dict:
    selected = sorted(
        [r for r in dev_roots if r["architecture"] == architecture and r["treatment"] == "v1_causal_iit" and r["depth"] == 3],
        key=lambda r: r["seed"],
    )
    if not selected:
        raise ValueError(f"no development roots for architecture={architecture}")

    pilot = []
    for row in selected:
        ev = row["evaluation"]
        n = ev["arms"]["transported_shift_int"]["n_pairs"]
        trans_ok = ev["arms"]["transported_shift_int"]["rev_sim_correct"]
        raw_ok = ev["arms"]["raw_shift"]["rev_sim_correct"]
        paired_effect = Fraction(trans_ok - raw_ok, n)
        shams = ev["arms"]["shuffled_map_shams"]
        if len(shams) != 4:
            raise ValueError(f"seed {row['seed']}: expected 4 shuffled-map shams")
        sham_counts = [s["rev_sim_correct"] for s in shams]
        # Prospectively registered sham rule:
        # [Y(sham_k) for k in 0..3] + [Y(sham_i) - Y(sham_j) for i < j]
        sham_effects = [str(Fraction(c, n)) for c in sham_counts] + [
            str(Fraction(sham_counts[i] - sham_counts[j], n))
            for i in range(4) for j in range(i + 1, 4)
        ]
        pilot.append({
            "unit_id": f"{architecture}-seed-{row['seed']}",
            "paired_effect": str(paired_effect),
            "sham_effects": sham_effects,
        })

    spec: dict = {
        "schema_version": 1,
        "experiment_id": f"LVMI02-{architecture}-transport-vs-raw",
        "independent_unit": "independently initialized and trained 3-visit model root within one architecture",
        "alpha": "0.05",
        "scientific_min_effect": "0.15",
        "target_effect": "0.25",
        "measurement_resolution": f"1/{selected[0]['evaluation']['arms']['transported_shift_int']['n_pairs']}",
        "sham_quantile": "0.95",
        "sham_confidence": "0.95",
        "planned_comparisons": 4,
        "confirm_units_planned": 64,
        "pilot_from_development_only": True,
        "heldout_sealed": False,
        "units_independent": True,
        "pilot": pilot,
        "confirmation_plan_status": "hypothetical planning input only; no confirmation cohort created or authorized",
        "sham_source": "4 exact rank- and displacement-matched derangement shuffled-map shams per independent development root (both false-positive recovery and inter-sham differences)",
        "selection_exposure": "transport map fit strictly on disjoint training roots [10..17] and disjoint TRANSPORT_FIT_OPS [REF0..3, RST1, RST3]; evaluated once on development roots [101..112] and DEV_OPS; no sealed confirmation cohort exists.",
    }
    if delivery_failed and delivery_evidence_ref:
        spec["allocation_diagnostics"] = {
            "delivery_failed": True,
            "evidence_ref": delivery_evidence_ref,
        }
    return spec


def run_preflight(dev_summary_path: Path, planner_path: Path, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    dev_data = json.loads(dev_summary_path.read_text(encoding="utf-8"))
    dev_roots = dev_data["roots"]
    results = {}
    for arch in ("tied", "untied"):
        # Check audited delivery integrity across this architecture's roots
        arch_roots = [r for r in dev_roots if r["architecture"] == arch and r["treatment"] == "v1_causal_iit" and r["depth"] == 3]
        mean_delivery = sum(r["evaluation"]["arms"]["transported_shift_int"]["nonzero_delivery_rate"] for r in arch_roots) / len(arch_roots)
        delivery_failed = mean_delivery < 0.95
        spec = build_pilot_spec(
            dev_roots,
            arch,
            delivery_failed=delivery_failed,
            delivery_evidence_ref=f"results/ANALYSIS.json#{arch}.gates.G6_delivery_integrity" if delivery_failed else None,
        )
        pilot_path = output_dir / f"{arch}_pilot.json"
        report_path = output_dir / f"{arch}_report_v2.json"
        write_json(pilot_path, spec)
        proc = subprocess.run(
            [sys.executable, str(planner_path), "--pilot", str(pilot_path), "--out", str(report_path), "--report", "--strict"],
            capture_output=True, text=True,
        )
        (output_dir / f"{arch}.log").write_bytes((proc.stdout + proc.stderr).replace("\r\n", "\n").encode("utf-8"))
        if proc.returncode not in (0, 2) or not report_path.exists():
            raise RuntimeError(f"EvalMath planner failed for {arch}: rc={proc.returncode}, stderr={proc.stderr}")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        results[arch] = {
            "schema": report["schema"],
            "verdict": report["verdict"],
            "next_action": report["next_action"],
            "pilot_observation": report["pilot_observation"],
            "statistical_gate": report["statistical_gate"],
            "confirmation_authorized": report["confirmation_authorized"],
            "reasons": report["reasons"],
            "strict_exit_code": proc.returncode,
            "pilot_worlds": report["pilot_worlds"],
            "mean_pilot_effect": report["mean_pilot_effect"],
            "mechanistic_variation_floor": report["mechanistic_variation_floor"],
            "observed_worst_sham": report["observed_worst_sham"],
            "approx_worlds_for_80pct_power": report["approx_worlds_for_80pct_power"],
            "report_file": report_path.name,
        }
    receipt = {
        "schema": "LVMI02/EvalMath-receipt/v1",
        "planner_commit": "641088594873f15eb01d3880449c56867b6d788a",
        "planner_sha256": hashlib.sha256(planner_path.read_bytes()).hexdigest(),
        "input_summary_sha256": hashlib.sha256(dev_summary_path.read_bytes()).hexdigest(),
        "cli_flags": ["--report", "--strict"],
        "results": results,
        "overall_strict_exit_code": 2 if any(r["strict_exit_code"] != 0 for r in results.values()) else 0,
    }
    write_json(output_dir / "receipt.json", receipt)
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--planner", type=Path, default=HERE / "vendor" / "evalmath_preflight.py")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    receipt = run_preflight(args.summary, args.planner, args.out)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return int(receipt["overall_strict_exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
