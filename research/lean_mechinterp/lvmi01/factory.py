"""Run matched training roots, certify their models, and feed back proved errors.

This is a CPU development runner for the finite LVMI01 integer semantics.
Every attempt gets a separate directory. A failed proof remains a failed run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

from certify import certify_model
from model import ARCHITECTURES, ARMS, write_json
from train import train_root

HERE = Path(__file__).resolve().parent
CHECKED = {"EXACT_FINITE_DOMAIN", "CERTIFIED_COUNTEREXAMPLES"}


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hashes() -> dict:
    paths = [HERE / name for name in ("model.py", "train.py", "certify.py", "factory.py")]
    paths += [HERE / "formal" / "Factory.lean", HERE / "REGISTRATION.json"]
    return {str(path.relative_to(HERE)): file_sha(path) for path in sorted(paths)}


def feedback_hook(lean: str, timeout: int):
    def check(model_path: Path, evaluation_path: Path, step: int) -> dict:
        output = model_path.parent / "certificate"
        receipt = certify_model(model_path, output, lean, timeout)
        path = output / "certificate.json"
        if receipt.get("status") not in CHECKED or receipt.get("kernel_checked") is not True:
            raise RuntimeError(f"step {step}: uncertified feedback: {receipt.get('status')}")
        return {
            "verified": True,
            "certificate_sha256": file_sha(path),
            "certificate_path": str(path.resolve()),
            "model_sha256": file_sha(model_path),
            "task_wrong_indices": receipt["task_wrong_indices"],
            "interchange_wrong_indices": receipt["interchange_wrong_indices"],
        }
    return check


def run_factory(output_dir: Path, lean: str, seeds: list[int], architectures: list[str],
                arms: list[str], *, steps: int = 400, timeout: int = 240) -> dict:
    output_dir = output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite a run: {output_dir}")
    version = subprocess.run([lean, "--version"], capture_output=True, text=True, check=True).stdout.strip()
    if not version.startswith("Lean (version 4.19.0,"):
        raise RuntimeError(f"this registered run requires Lean 4.19.0; received {version}")
    if len(set(seeds)) != len(seeds) or not seeds:
        raise ValueError("seeds must be unique and nonempty")
    if not architectures or any(x not in ARCHITECTURES for x in architectures):
        raise ValueError("unsupported architecture")
    if not arms or any(x not in ARMS for x in arms):
        raise ValueError("unsupported training arm")
    output_dir.mkdir(parents=True)
    frozen_sources = source_hashes()
    plan = {
        "schema": "LVMI01/factory-run/v1", "seeds": seeds,
        "architectures": architectures, "arms": arms, "steps": steps,
        "phase": "development calibration" if seeds == [0] else "development pilot",
        "registration_sha256": file_sha(HERE / "REGISTRATION.json"),
        "source_sha256": frozen_sources, "lean_version": version,
        "python": sys.version, "platform": platform.platform(),
        "device": "cpu", "paid_compute_used": False,
        "outcome_policy": "Keep failed roots. All model certificates are bounded exact proofs; statistical claims remain pilot-only.",
    }
    write_json(output_dir / "run.json", plan)
    rows = []
    start = time.monotonic()
    for seed in seeds:
        for architecture in architectures:
            for arm in arms:
                root = output_dir / f"seed_{seed}" / architecture / arm
                row = {"seed": seed, "architecture": architecture, "arm": arm,
                       "path": str(root.relative_to(output_dir))}
                try:
                    if source_hashes() != frozen_sources:
                        raise RuntimeError("source changed during the registered run")
                    summary = train_root(architecture, arm, seed, root, steps=steps,
                                         feedback_hook=feedback_hook(lean, timeout) if arm == "cegis_iit" else None)
                    receipt = certify_model(root / "final" / "model.json", root / "final" / "certificate", lean, timeout)
                    row.update(summary)
                    row.update(certificate_status=receipt["status"],
                               kernel_checked=receipt.get("kernel_checked", False),
                               accepted=receipt.get("accepted", False),
                               certificate_seconds=receipt.get("elapsed_seconds"),
                               certificate_sha256=file_sha(root / "final" / "certificate" / "certificate.json"))
                    print(json.dumps({"completed": row["path"], "task": row["task_correct"],
                                      "interchanges": row["interchange_correct"], "certificate": row["certificate_status"]}), flush=True)
                except Exception as exc:
                    row.update(certificate_status="RUN_FAILED", accepted=False, kernel_checked=False,
                               failure_type=type(exc).__name__, failure=str(exc))
                    root.mkdir(parents=True, exist_ok=True)
                    write_json(root / "factory_failure.json", row)
                    print(json.dumps({"failed": row["path"], "reason": str(exc)}), flush=True)
                rows.append(row)
                write_json(output_dir / "progress.json", {"roots": rows})
    result = {
        "schema": "LVMI01/factory-summary/v1", "roots": rows,
        "n_training_runs": len(rows), "n_paired_seeds_per_architecture": len(seeds),
        "accepted_exact_contracts": sum(row.get("accepted", False) for row in rows),
        "kernel_checked_final_models": sum(row.get("kernel_checked", False) for row in rows),
        "failed_runs": sum(row["certificate_status"] == "RUN_FAILED" for row in rows),
        "elapsed_seconds": time.monotonic() - start,
        "source_sha256": frozen_sources, "scientific_verdict": "DEVELOPMENT_PILOT_ONLY",
        "finite_case_warning": "The eight inputs and 64 interventions are exhaustive cases within each model, not independent training worlds.",
    }
    write_json(output_dir / "summary.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lean", default="lean")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--architectures", nargs="+", choices=ARCHITECTURES, default=list(ARCHITECTURES))
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--timeout", type=int, default=240)
    args = parser.parse_args()
    result = run_factory(args.out, args.lean, args.seeds, args.architectures,
                         args.arms, steps=args.steps, timeout=args.timeout)
    print(json.dumps({k: v for k, v in result.items() if k != "roots"}, sort_keys=True))
    return 1 if result["failed_runs"] or result["kernel_checked_final_models"] != result["n_training_runs"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
