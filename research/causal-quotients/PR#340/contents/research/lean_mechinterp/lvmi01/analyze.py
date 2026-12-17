"""Reproduce descriptive LVMI01 counts without treating cases as new roots."""
from __future__ import annotations

import json
from pathlib import Path
import statistics

from model import ARMS, write_json

HERE = Path(__file__).resolve().parent


def analyze() -> dict:
    rows = []
    for phase in ("calibration", "development_101", "development_202"):
        folder = HERE / "results" / phase
        summary = json.loads((folder / "summary.json").read_text())
        for record in summary["roots"]:
            row = dict(record)
            row["phase"] = phase
            row["root_path"] = str((folder / row["path"]).relative_to(HERE))
            if row.get("kernel_checked") is not True:
                raise ValueError(f"incomplete certificate: {row['root_path']}")
            rows.append(row)
    development = [r for r in rows if r["seed"] != 0]
    write_json(HERE / "results" / "development_summary.json", {"roots": development})
    grouped = []
    for architecture in ("untied", "tied"):
        for arm in ARMS:
            selected = sorted([r for r in development if r["architecture"] == architecture and r["arm"] == arm],
                              key=lambda row: row["seed"])
            grouped.append({
                "architecture": architecture, "arm": arm, "seeds": [r["seed"] for r in selected],
                "task_correct": sum(r["task_correct"] for r in selected), "task_total": 8 * len(selected),
                "interchange_correct": sum(r["interchange_correct"] for r in selected),
                "interchange_total": 64 * len(selected),
                "per_seed_interchange_correct": [r["interchange_correct"] for r in selected],
                "certified_models": sum(r["accepted"] for r in selected),
                "n_models": len(selected), "parameter_count": selected[0]["parameter_count"],
                "mean_label_change_causal_minus_strongest_sham": statistics.mean(r["causal_minus_strongest_sham"] for r in selected),
            })
    feedback = []
    for row in rows:
        if row["arm"] != "cegis_iit":
            continue
        record = json.loads((HERE / row["root_path"] / "feedback.json").read_text())
        counterpart = next(r for r in rows if r["architecture"] == row["architecture"] and
                           r["seed"] == row["seed"] and r["arm"] == "causal_iit")
        feedback.append({"seed": row["seed"], "architecture": row["architecture"],
                         "task_errors_at_midpoint": len(record["certificate"]["task_wrong_indices"]),
                         "interchange_errors_at_midpoint": len(record["certificate"]["interchange_wrong_indices"]),
                         "final_model_identical_to_causal_iit": row["model_sha256"] == counterpart["model_sha256"]})
    parities = [json.loads(p.read_text()) for p in (HERE / "results").rglob("execution_parity.json")]
    certificates = [json.loads(p.read_text()) for p in (HERE / "results").rglob("certificate.json")]
    result = {
        "schema": "LVMI01/analysis/v1", "evidence_class": "exact finite domain and exposed development pilot",
        "training_runs": len(rows), "paired_initialization_seeds": [0, 101, 202],
        "main_development_seeds": [101, 202], "task_families": 1,
        "successful_final_contracts": sum(r["accepted"] for r in rows),
        "certificate_count": len(certificates),
        "all_certificates_kernel_checked": all(r.get("kernel_checked") for r in certificates),
        "lean_checked_case_logits": 72 * len(certificates),
        "parity_checkpoints": len(parities), "parity_logit_comparisons": sum(p["n_compared"] for p in parities),
        "all_execution_parity_passed": all(p["exact_logit_equality"] for p in parities),
        "all_parity_integer_sums_below_2pow53": all(p["integer_sum_bound_below_2pow53"] for p in parities),
        "max_recorded_integer_sum_bound": max(p["max_sum_absolute_integer_products_or_terms"] for p in parities),
        "optimizer_steps": sum(r["optimizer_steps"] for r in rows),
        "main_development": grouped, "feedback": feedback, "all_roots": rows,
        "statistical_admission": "REDESIGN_OR_PILOT_ONLY; separate strict planner receipts",
    }
    write_json(HERE / "results" / "ANALYSIS.json", result)
    return result


if __name__ == "__main__":
    summary = analyze()
    print(json.dumps({k: v for k, v in summary.items() if k != "all_roots"}, indent=2))
