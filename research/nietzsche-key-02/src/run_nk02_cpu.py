"""CLI entry point for NIETZSCHE-KEY-02 reproducible CPU-only evaluation & counterexample verification."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from src.two_clock_eval import run_full_two_clock_evaluation
from src.verify_counterexamples import run_all_counterexamples


def verify_lean_receipt(study_dir: Path, lean_bin: str | None) -> dict | None:
    lean_file = study_dir / "lean" / "NietzscheKey02" / "MeasurementLimitation.lean"
    if not lean_file.is_file() or not lean_bin:
        return None
    ver = subprocess.run([lean_bin, "--version"], capture_output=True, text=True, check=False)
    chk = subprocess.run([lean_bin, str(lean_file)], capture_output=True, text=True, check=False)
    receipt = {
        "schema": "NIETZSCHE-KEY-02-LEAN-VERIFICATION/v1",
        "lean_version": ver.stdout.strip(),
        "source_file": "lean/NietzscheKey02/MeasurementLimitation.lean",
        "exit_code": int(chk.returncode),
        "sorry_free_verified": (chk.returncode == 0) and ("sorryAx" not in chk.stdout) and ("sorryAx" not in chk.stderr),
        "stdout": chk.stdout.strip().splitlines(),
        "stderr": chk.stderr.strip().splitlines(),
    }
    assert receipt["exit_code"] == 0 and receipt["sorry_free_verified"], f"Lean check failed: {receipt}"
    out = study_dir / "receipts" / "lean_verification.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


def main() -> None:
    ap = argparse.ArgumentParser(description="Run NIETZSCHE-KEY-02 CPU-only evaluation pipeline.")
    ap.add_argument("--study-dir", type=Path, required=True)
    ap.add_argument("--nk01-dir", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--evalmath-preflight", type=Path, default=None)
    ap.add_argument("--lean-bin", type=str, default=None)
    args = ap.parse_args()

    receipts_dir = args.study_dir / "receipts"
    ce = run_all_counterexamples(receipts_dir / "counterexamples_verified.json")
    print(f"[CE] Verified {len(ce['counterexamples'])}/5 exact counterexamples (all_passed={ce['all_assertions_passed']})")

    if args.lean_bin:
        lr = verify_lean_receipt(args.study_dir, args.lean_bin)
        if lr:
            print(f"[LEAN] {lr['lean_version']} | rc={lr['exit_code']} | sorry_free={lr['sorry_free_verified']}")

    verdict = run_full_two_clock_evaluation(
        nk01_dir=args.nk01_dir,
        work_dir=args.work_dir,
        out_receipts_dir=receipts_dir,
        evalmath_preflight_py=args.evalmath_preflight,
    )
    print(f"[VERDICT] {verdict['verdict']} | wall={verdict['total_cpu_analysis_wall_seconds']}s | GPU=0 MiB")
    for k, v in verdict["evalmath_preflight_summary"].items():
        print(f"  [EvalMath] {k:46s} | gate={v['statistical_gate']} verdict={v['verdict']} mean={v['mean_pilot_effect']:+.4f} floor={v['mechanistic_variation_floor']:.4f}")
    for sname, mf in verdict["mam02_certified_global_frontiers"].items():
        print(f"  [MAM-02 {sname}] certified_global_frontier={mf['certified_global_frontier']}")


if __name__ == "__main__":
    main()
