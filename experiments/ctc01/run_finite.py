"""Run CTC-01 finite CPU development diagnostics after the repository preflight."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import platform
import resource
import time
from typing import Any

import numpy as np

from .finite import make_suite
from .learned import RidgePredictor
from .solvers import ARMS, score, solve


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name, subrows in (("all", rows), *((f"{s}/{f}", [r for r in rows if r["split"] == s and r["family"] == f])
                                          for s in sorted({r["split"] for r in rows})
                                          for f in sorted({r["family"] for r in rows}))):
        group: dict[str, Any] = {}
        for arm in (*ARMS, "F_learned"):
            subset = [r for r in subrows if r["arm"] == arm]
            if not subset:
                continue
            valid_tv = [r["tv_to_selected_limit"] for r in subset if r["tv_to_selected_limit"] is not None]
            group[arm] = {
                "cases": len(subset),
                "valid_distributions": sum(r["distribution_valid"] for r in subset),
                "task_correct": sum(r["task_correct"] for r in subset),
                "selected_limit_task_correct_cases": sum(r["selected_limit_task_correct"] for r in subset),
                "task_correct_among_selected_limit_task_correct": sum(r["task_correct"] and r["selected_limit_task_correct"] for r in subset),
                "task_correct_among_selected_limit_task_incorrect": sum(r["task_correct"] and not r["selected_limit_task_correct"] for r in subset),
                "selected_limit_recovered": sum(r["selected_limit_recovered"] for r in subset),
                "low_residual_wrong": sum(r["low_residual_wrong"] for r in subset),
                "median_tv_valid_only": float(np.median(valid_tv)) if valid_tv else None,
                "median_stationary_l1_residual": float(np.median([r["stationary_l1_residual"] for r in subset])),
                "median_restart_l1_residual": float(np.median([r["restart_l1_residual"] for r in subset])),
                "total_operator_evaluations": sum(r["work"]["operator_evaluations"] for r in subset),
                "total_flops_estimate": sum(r["work"]["total_flops_estimate"] for r in subset),
                "total_solver_seconds": sum(r["solver_seconds"] for r in subset),
                "max_working_bytes_estimate": max(r["work"]["working_bytes_estimate"] for r in subset),
            }
        result[name] = group
    return result


def run(output_dir: str | Path, roots_per_family: int = 16, n: int = 32,
        budget: int = 256, z: float = 1e-3, include_sudoku: bool = True) -> dict[str, Any]:
    started = time.perf_counter()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    all_cases = {split: make_suite(split, roots_per_family, n, include_sudoku)
                 for split in ("train", "development", "evaluation")}
    ids = [case.case_id for cases in all_cases.values() for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("Root IDs overlap between splits")
    fit_cases = [c for c in all_cases["train"] if c.metadata.get("learned_fit_allowed", True)]
    source_dir = Path(__file__).parent
    source_names = ["__init__.py", "finite.py", "solvers.py", "learned.py", "run_finite.py"]
    if include_sudoku:
        source_names.append("sudoku.py")
    source_hashes = {name: hashlib.sha256((source_dir / name).read_bytes()).hexdigest() for name in source_names}
    manifest = {
        "experiment_id": "CTC-01", "evidence_class": "exact finite domain and synthetic development diagnostics",
        "native_model_claim": False, "confirmation": False,
        "selection_exposure": "fixed recipe; development and evaluation become exposed on this run",
        "independent_unit": "fresh generator root; all arms and z measurements within a root are repeated measures",
        "roots_per_family_per_split": roots_per_family, "dimension": n,
        "budget_operator_evaluations": budget, "z": z, "arms": [*ARMS, "F_learned"],
        "task_threshold": "mass: >=2/3 valid answer probability; expectation: declared absolute tolerance",
        "distribution_recovery_tolerance": 1e-6,
        "low_residual_threshold": 1e-6,
        "abel_main": "probability-preserving finite restart recurrence with tail carried at final P^T p0",
        "truncated_abel_diagnostic": "C0 raw substochastic partial sum, no renormalization; missing mass scored separately",
        "algorithmic_program_fit_excluded": True,
        "comparison_scope": "all methods retained; no significance or neural speedup claim",
        "source_sha256": source_hashes,
        "splits": {split: [{"case_id": c.case_id, "case_sha256": c.record()["case_sha256"],
                            "family": c.family, "seed": c.metadata.get("seed"),
                            "preprocessing": {k: v for k, v in c.metadata.items() if "preprocessing" in k or "oracle" in k}}
                           for c in cases] for split, cases in all_cases.items()},
    }
    manifest["manifest_sha256"] = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    _write_json(output / "finite_manifest.json", manifest)
    with (output / "finite_cases.jsonl").open("w") as handle:
        for cases in all_cases.values():
            for case in cases:
                handle.write(json.dumps(case.record(), sort_keys=True, separators=(",", ":")) + "\n")
    model = RidgePredictor.fit(fit_cases)
    model.save(str(output / "finite_learned_model.npz"))
    _write_json(output / "finite_learned_training.json", model.training_receipt)
    rows: list[dict[str, Any]] = []
    with (output / "finite_results.jsonl").open("w") as handle:
        for split in ("development", "evaluation"):
            for case in all_cases[split]:
                for arm in (*ARMS, "F_learned"):
                    result = model.predict(case) if arm == "F_learned" else solve(case, arm, budget, z)
                    row = score(case, result, z)
                    row["case_sha256"] = case.record()["case_sha256"]
                    rows.append(row)
                    handle.write(json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
    summary = {
        "experiment_id": "CTC-01", "manifest_sha256": manifest["manifest_sha256"],
        "evidence_class": manifest["evidence_class"], "native_model_claim": False,
        "training_roots_generated": len(all_cases["train"]), "training_roots_fitted": len(fit_cases),
        "scored_roots": sum(len(all_cases[s]) for s in ("development", "evaluation")),
        "scored_rows": len(rows), "family_names": sorted({r["family"] for r in rows}),
        "aggregates": aggregate(rows), "training_cost": model.training_receipt,
        "preprocessing": {
            "scope": "all generated roots, separate from online solvers; Sudoku materializes its propagation trajectory",
            "oracle_edge_reads": sum(c.metadata.get("oracle_edge_reads", 0) for cases in all_cases.values() for c in cases),
            "sudoku_propagation_calls": sum(c.metadata.get("propagation_calls_preprocessing", 0) for cases in all_cases.values() for c in cases),
            "sudoku_preprocessing_seconds": sum(c.metadata.get("preprocessing_seconds", 0) for cases in all_cases.values() for c in cases),
            "explicit_matrix_bytes_stored": sum(c.P.nbytes for cases in all_cases.values() for c in cases),
        },
        "wall_seconds_including_generation_training_scoring": time.perf_counter() - started,
        "process_max_rss_kib_linux": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "platform": platform.system()},
        "limits": [
            "Small explicit matrices hide no exponentially sized circuit state space; their dense construction is charged.",
            "Finite-z methods solve a restarted equation and retain a bias against the stationary target.",
            "A stationary solution may be task-incorrect on deliberately ill-posed attractor or Sudoku cases.",
            "Root IDs are disjoint; derived state-label permutations share a generator family and do not establish family-level generalization.",
            "Learned preprocessing and oracle labels have a separate training ledger; inference-only work is not total deployment cost.",
        ],
    }
    _write_json(output / "finite_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="experiments/ctc01/results")
    parser.add_argument("--roots-per-family", type=int, default=16)
    parser.add_argument("--dimension", type=int, default=32)
    parser.add_argument("--budget", type=int, default=256)
    parser.add_argument("--z", type=float, default=1e-3)
    parser.add_argument("--without-sudoku", action="store_true")
    args = parser.parse_args()
    summary = run(args.output, args.roots_per_family, args.dimension, args.budget, args.z, not args.without_sudoku)
    print(json.dumps({"scored_roots": summary["scored_roots"], "scored_rows": summary["scored_rows"],
                      "families": summary["family_names"], "aggregate": summary["aggregates"]["all"]}, indent=2))


if __name__ == "__main__":
    main()

