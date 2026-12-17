"""Issue Lean 4.19.0 certificates for all 34 registered LVMI02 models.

Registered scope (REGISTRATION.json):
- All 12 tied main 3-visit development models (seeds 101..112)
- All 12 untied main 3-visit development models (seeds 101..112)
- 6 paired tied_2visit extrapolation models (seeds 101..106, certified at 2 & 3 visits)
- 4 paired task_only split-control models (seeds 101..102 tied & untied)
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

from certify import certify_model
from model import write_json

HERE = Path(__file__).resolve().parent


def planned_targets(results_dir: Path) -> list[dict]:
    tf_dir = results_dir / "transport_fit"
    targets = []
    for arch in ("tied", "untied"):
        tspec = tf_dir / f"{arch}_transport_spec_lean.json"
        for seed in range(101, 113):
            root = results_dir / "development" / arch / "v1_causal_iit" / f"seed_{seed}" / "final"
            targets.append({
                "label": f"dev/{arch}/v1_causal_iit/seed_{seed}",
                "model": root / "model.json",
                "transport": tspec,
                "out": root / "certificate",
                "include_2visit": False,
            })
        for seed in (101, 102):
            root = results_dir / "development" / arch / "task_only" / f"seed_{seed}" / "final"
            targets.append({
                "label": f"dev/{arch}/task_only/seed_{seed}",
                "model": root / "model.json",
                "transport": tspec,
                "out": root / "certificate",
                "include_2visit": False,
            })
    tspec2 = tf_dir / "tied_2visit_transport_spec_lean.json"
    for seed in range(101, 107):
        root = results_dir / "extrapolation_2visit" / "tied_2visit" / f"seed_{seed}" / "final"
        targets.append({
            "label": f"extrap/tied_2visit/seed_{seed}",
            "model": root / "model.json",
            "transport": tspec2,
            "out": root / "certificate",
            "include_2visit": True,
        })
    return targets


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=HERE / "results")
    parser.add_argument("--lean", required=True)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--lean-threads", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()

    targets = planned_targets(args.results_dir.resolve())
    print(f"Certifying {len(targets)} registered LVMI02 models with {args.lean} (jobs={args.jobs}, lean_threads={args.lean_threads})...", flush=True)
    t0 = time.monotonic()

    def run_one(item):
        idx, t = item
        if (t["out"] / "certificate.json").exists():
            rec = json.loads((t["out"] / "certificate.json").read_text(encoding="utf-8"))
            if rec.get("kernel_checked") is True:
                print(f"[{idx+1:02d}/{len(targets)}] CACHED {t['label']}", flush=True)
                return {"label": t["label"], "status": rec["status"], "kernel_checked": True, "elapsed": rec.get("elapsed_seconds", 0.0)}
        rec = certify_model(
            t["model"], t["transport"], t["out"], args.lean,
            timeout=args.timeout, include_2visit=t["include_2visit"], lean_threads=args.lean_threads,
        )
        row = {
            "label": t["label"],
            "status": rec.get("status"),
            "kernel_checked": rec.get("kernel_checked", False),
            "elapsed": round(rec.get("elapsed_seconds", 0.0), 2),
            "clean_wrong": len(rec.get("clean_wrong_indices", [])),
            "raw_rev_sim": rec.get("raw_rev_sim_correct"),
            "trans_rev_sim": rec.get("trans_rev_sim_correct"),
            "sham_rev_sim": rec.get("sham_rev_sim_correct"),
            "bundle_v2_rev_sim": rec.get("bundle_v2_rev_sim_correct"),
        }
        print(f"[{idx+1:02d}/{len(targets)}] {row['status']} ({row['elapsed']}s) {row['label']} raw={row['raw_rev_sim']}/12 trans={row['trans_rev_sim']}/12 sham={row['sham_rev_sim']}/12 bv2={row['bundle_v2_rev_sim']}/12", flush=True)
        return row

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(run_one, enumerate(targets)))

    elapsed = round(time.monotonic() - t0, 2)
    passed = sum(1 for r in rows if r["kernel_checked"])
    summary = {
        "schema": "LVMI02/certification-batch/v1",
        "n_targets": len(targets),
        "n_kernel_checked": passed,
        "all_passed": passed == len(targets),
        "elapsed_seconds": elapsed,
        "rows": rows,
    }
    write_json(args.results_dir / "certification_summary.json", summary)
    print(f"DONE: {passed}/{len(targets)} kernel-checked in {elapsed}s", flush=True)
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
