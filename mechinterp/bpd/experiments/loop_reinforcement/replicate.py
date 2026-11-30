"""Fresh-seed replication of the frozen native pilot (public development only)."""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from .native_pilot import run

SEEDS = (101, 103, 107, 109, 113, 127, 131, 137)
ARMS = ("scalar", "immediate", "delayed", "shuffled")


def replicate(seeds=SEEDS):
    rows = []
    for seed in seeds:
        result = run(seed, 1200, 64, 128, 2048)
        rows.append(result)
        print(json.dumps({
            "seed": seed, "status": result["status"], "dev_accuracy": result["dev_accuracy"],
            "metrics": result.get("frozen_gate_results"),
        }), flush=True)
    completed = [r for r in rows if r["status"] == "development_completed"]
    summary = {}
    for arm in ARMS:
        if completed:
            metrics = [r["frozen_gate_results"][arm] for r in completed]
            summary[arm] = {
                key: statistics.mean(m[key] for m in metrics)
                for key in ("accuracy", "utility", "dense_utility", "oracle_utility", "initial_gradient_variance")
            }
    paired = []
    for r in completed:
        a = r["frozen_gate_results"]
        paired.append({
            "seed": r["seed"],
            "variance_ratio": a["delayed"]["initial_gradient_variance"] / a["scalar"]["initial_gradient_variance"],
            "utility_vs_scalar": a["delayed"]["utility"] - a["scalar"]["utility"],
            "utility_vs_shuffled": a["delayed"]["utility"] - a["shuffled"]["utility"],
            "utility_vs_dense": a["delayed"]["utility"] - a["delayed"]["dense_utility"],
            "all_stale_banks_rejected": all(u["stale_bank_rejected"] for u in r["joint_updates"].values()),
        })
    return {
        "campaign": "BPD-LOOP-RL-03R",
        "registered_seeds": list(seeds),
        "source_protocol": "native_pilot.run unchanged; shared fixed data partition; independent initializations",
        "qualification_policy": "retain all failures; no replacement seeds; report completed subset separately",
        "registered_variance_gate": "all eight completed and >=7 delayed/scalar variance ratios below 1",
        "registered_utility_gate": "all eight completed, mean paired utility exceeds scalar, shuffled and dense",
        "completed": len(completed), "summary": summary, "paired": paired, "runs": rows,
        "variance_gate": len(completed) == len(SEEDS) and sum(p["variance_ratio"] < 1 for p in paired) >= 7,
        "utility_gate": len(completed) == len(SEEDS) and all(
            statistics.mean(p[k] for p in paired) > 0
            for k in ("utility_vs_scalar", "utility_vs_shuffled", "utility_vs_dense")
        ),
        "scope": "initialization-seed replication on fixed public synthetic roots; no confirmation or wall-cost advantage",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    result = replicate()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("REPLICATION_SUMMARY=" + json.dumps({k: v for k, v in result.items() if k != "runs"}), flush=True)


if __name__ == "__main__":
    main()
