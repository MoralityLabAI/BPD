"""Run bounded CPU fixtures and export immutable ISP-04 receipts."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from fractions import Fraction as F
from pathlib import Path


def experiment():
    import numpy as np

    from experiments.isp04_nullspace_recovery.recovery import (
        exact_minimum_update,
        numerical_update,
        replay_update,
    )
    rows = []
    for exponent in (0, 8, 24, 48, 80, 160):
        for variant in ("open", "budget", "broken"):
            weight = F(0) if variant == "broken" else F(1, 2**exponent)
            old = [[1, 0, 0]]
            new = [[0, 1, 0], [0, 0, weight]]
            rhs = [[1], [1]]
            budget = 2**(exponent + 1) if variant != "budget" else F(2**exponent, 2)
            oracle = exact_minimum_update(old, new, rhs, norm_budget=budget)
            numeric_new = [[float(x) for x in row] for row in new]
            methods = {}
            for dtype in ("float32", "float64"):
                for rescale in (False, True):
                    proposal = numerical_update(old, numeric_new, rhs, dtype=dtype, rescale=rescale)
                    receipt = replay_update(old, numeric_new, rhs, proposal.delta, norm_budget=float(budget))
                    methods[proposal.method] = {"diagnostics": proposal.diagnostics, "replay": receipt}
            # Equal-norm random orientation in the protected two-dimensional plane.
            rng = np.random.default_rng(20261203 + exponent)
            delta = np.zeros((3, 1))
            random = rng.normal(size=2)
            random /= np.linalg.norm(random)
            dose = float(budget)
            if oracle["minimum_norm_squared"] is not None:
                dose = min(dose, float(F(oracle["minimum_norm_squared"])) ** 0.5)
            delta[1:, 0] = random * dose
            methods["physical_norm_matched_random"] = {
                "replay": replay_update(old, numeric_new, rhs, delta, norm_budget=float(budget)),
                "dose": dose,
            }
            rows.append({"root": f"dyadic-{exponent}", "variant": variant,
                         "weak_exponent": exponent, "budget": str(budget),
                         "oracle": oracle, "methods": methods})
    # A redundant action map exposes the metric error of naive normalization.
    redundant = numerical_update([[1, 0, 0]], [[0, 1, 2]], [[1]], rescale=True)
    minimum = exact_minimum_update([[1, 0, 0]], [[0, 1, 2]], [[1]], norm_budget=1)
    summary = {"schema": "isp04.v1", "evidence": "constructed_finite_linear_systems",
               "roots": 6, "cases": len(rows), "learned_models_evaluated": 0,
               "training_updates": 0, "native_mechanism_claim": False,
               "statuses": {s: sum(r["oracle"]["status"] == s for r in rows)
                            for s in ("reachable", "budget_limited", "unreachable")},
               "methods": {name: {
                   "verified_recoveries": sum(row["methods"][name]["replay"]["accepted"] for row in rows),
                   "reachable_cases": sum(row["oracle"]["status"] == "reachable" for row in rows),
                   "false_acceptances": sum(row["methods"][name]["replay"]["accepted"]
                                             and row["oracle"]["status"] != "reachable" for row in rows),
               } for name in rows[0]["methods"]},
               "redundant_map_metric_check": {
                   "rescaled_candidate_squared_norm": float(np.square(redundant.delta).sum()),
                   "exact_minimum_squared_norm": minimum["minimum_norm_squared"]},
               "python": platform.python_version(), "numpy": np.__version__}
    if any(m["false_acceptances"] for m in summary["methods"].values()):
        raise AssertionError("a verifier accepted an impossible or overbudget fixture")
    return summary, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        import resource
        if resource.getrlimit(resource.RLIMIT_AS) != (1024**3, 1024**3):
            raise RuntimeError("worker requires the launcher's active 1-GiB address-space cap")
        if resource.getrlimit(resource.RLIMIT_CPU) != (20, 20):
            raise RuntimeError("worker requires the launcher's active CPU cap")
        started = time.monotonic()
        summary, rows = experiment()
        summary.update(elapsed_seconds=time.monotonic() - started,
                       peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                       resource_caps={"address_space_mib": 1024, "cpu_seconds": 20, "wall_seconds": 25})
        print(json.dumps({"summary": summary, "cases": rows}, allow_nan=False))
        return
    if args.output is None:
        parser.error("--output is required")
    if os.name != "posix" or sys.platform == "darwin":
        parser.error("this launcher requires Linux RLIMIT_AS; use a Linux CPU runner")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("output must be new or empty")

    def limits():
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (1024**3, 1024**3))
        resource.setrlimit(resource.RLIMIT_CPU, (20, 20))

    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    run = subprocess.run([sys.executable, "-m", "experiments.isp04_nullspace_recovery.run", "--worker"],
                         env=env, capture_output=True, text=True, timeout=25, preexec_fn=limits, check=False)
    if run.returncode:
        sys.stderr.write(run.stderr)
        raise SystemExit(run.returncode)
    payload = json.loads(run.stdout)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(payload["summary"], indent=2) + "\n")
    (args.output / "cases.jsonl").write_text("".join(json.dumps(row) + "\n" for row in payload["cases"]))
    manifest = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in args.output.iterdir()}
    root = Path(__file__).resolve().parents[2]
    sources = [*sorted(Path(__file__).parent.glob("*.py")),
               root / "mechinterp/bpd/experiments/efd01/energy_fibers.py"]
    manifest["source_sha256"] = {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sources
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(payload["summary"], indent=2))


if __name__ == "__main__":
    main()
