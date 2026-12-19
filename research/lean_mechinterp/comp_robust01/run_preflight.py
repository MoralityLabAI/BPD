"""Run pinned EvalMath --report --strict on BPD-COMP-ROBUST-01 primary matched-dose contrasts.

Preserves independent model roots (n=12) as statistical unit, labels evidence as
exposed development only (heldout_sealed=False), and preserves raw --strict exit codes.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess
import sys

COMP_DIR = Path(__file__).resolve().parent
LVMI_DIR = COMP_DIR.parent / "lvmi02"
if str(COMP_DIR) not in sys.path:
    sys.path.insert(0, str(COMP_DIR))

from core import write_json_lf  # noqa: E402

PINNED_EVALMATH_COMMIT = "641088594873f15eb01d3880449c56867b6d788a"
PINNED_EVALMATH_SHA256 = "9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602"


def _build_pilot_spec(
    roots: list[dict],
    arch: str,
    contrast_id: str,
    *,
    scope: str | None = None,
) -> dict:
    pilot = []
    for r in sorted(roots, key=lambda x: x["seed"]):
        n = 48
        if scope is None:
            broad_ok = r["module_a_width_vs_dose"]["v2_broad_24d_at_narrow_dose"]["rev_sim_correct"]
            narrow_ok = r["module_a_width_vs_dose"]["v2_narrow_2d"]["rev_sim_correct"]
            sham_counts = [r["module_a_width_vs_dose"][f"v2_narrow_sham_{k}"]["rev_sim_correct"] for k in range(4)]
            sham_src = "4 exact integer L2^2-matched random writes at narrow dose per independent root (no complement perturbation)"
        else:
            broad_ok = r["module_b_complement_challenge"]["v2_broad_24d_at_narrow_dose"]["scopes"][scope]["eps_0.15"]["comp_exhaustive_joint"]["rev_sim_correct"]
            narrow_ok = r["module_b_complement_challenge"]["v2_narrow_2d"]["scopes"][scope]["eps_0.15"]["comp_exhaustive_joint"]["rev_sim_correct"]
            sham_counts = [
                r["module_b_complement_challenge"][f"v2_narrow_sham_{k}"]["scopes"][scope]["eps_0.15"]["comp_exhaustive_joint"]["rev_sim_correct"]
                for k in range(4)
            ]
            sham_src = f"4 exact integer L2^2-matched random writes at narrow dose challenged under identical comp_exhaustive_joint ({scope}, eps=0.15)"

        paired_effect = Fraction(broad_ok - narrow_ok, n)
        sham_effects = [str(Fraction(c, n)) for c in sham_counts] + [
            str(Fraction(sham_counts[i] - sham_counts[j], n))
            for i in range(4)
            for j in range(i + 1, 4)
        ]
        pilot.append({
            "unit_id": f"{arch}-seed-{r['seed']}",
            "paired_effect": str(paired_effect),
            "sham_effects": sham_effects,
        })

    return {
        "schema_version": 1,
        "experiment_id": f"BPD-COMP-ROBUST-01-{arch}-{contrast_id}",
        "independent_unit": "independently initialized and trained 3-visit LVMI-02 model root within one architecture (exposed development cohort)",
        "alpha": "0.05",
        "scientific_min_effect": "0.10",
        "target_effect": "0.20",
        "measurement_resolution": "1/48",
        "sham_quantile": "0.95",
        "sham_confidence": "0.95",
        "planned_comparisons": 4,
        "confirm_units_planned": 64,
        "pilot_from_development_only": True,
        "heldout_sealed": False,
        "units_independent": True,
        "pilot": pilot,
        "confirmation_plan_status": "hypothetical planning input only; reused LVMI-02 development roots are exposed development evidence, no confirmation cohort created or authorized",
        "sham_source": sham_src,
        "selection_exposure": "Reused public synthetic LVMI-02 development roots [101..112] (exposed development evidence); no training or confirmation data.",
    }


def run_preflight(per_root_path: Path, planner_path: Path, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    actual_sha = hashlib.sha256(planner_path.read_bytes()).hexdigest()
    if actual_sha != PINNED_EVALMATH_SHA256:
        raise RuntimeError(f"EvalMath planner SHA-256 mismatch: {actual_sha} != {PINNED_EVALMATH_SHA256}")

    data = json.loads(per_root_path.read_text(encoding="utf-8"))
    contrasts = [
        ("matched_dose_clean", None),
        ("matched_dose_comp15_v1_only", "v1_only"),
        ("matched_dose_comp15_joint_v1_v2", "joint_v1_v2"),
    ]
    results: dict = {}
    for arch in ("tied", "untied"):
        roots = data["architectures"][arch]
        arch_res = {}
        for cid, scope in contrasts:
            spec = _build_pilot_spec(roots, arch, cid, scope=scope)
            pilot_path = output_dir / f"{arch}_{cid}_pilot.json"
            report_path = output_dir / f"{arch}_{cid}_report_v2.json"
            log_path = output_dir / f"{arch}_{cid}.log"
            write_json_lf(pilot_path, spec)
            proc = subprocess.run(
                [sys.executable, str(planner_path), "--pilot", str(pilot_path), "--out", str(report_path), "--report", "--strict"],
                capture_output=True,
                text=True,
            )
            log_path.write_bytes((proc.stdout + proc.stderr).replace("\r\n", "\n").encode("utf-8"))
            if proc.returncode not in (0, 2) or not report_path.exists():
                raise RuntimeError(f"EvalMath planner failed for {arch}/{cid}: rc={proc.returncode}, stderr={proc.stderr}")
            report = json.loads(report_path.read_text(encoding="utf-8"))
            arch_res[cid] = {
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
        results[arch] = arch_res

    all_rcs = [c["strict_exit_code"] for a in results.values() for c in a.values()]
    receipt = {
        "schema": "BPD-COMP-ROBUST-01/EvalMath-receipt/v1",
        "planner_commit": PINNED_EVALMATH_COMMIT,
        "planner_sha256": actual_sha,
        "input_per_root_sha256": hashlib.sha256(per_root_path.read_bytes()).hexdigest(),
        "cli_flags": ["--report", "--strict"],
        "results": results,
        "overall_strict_exit_code": 2 if any(rc != 0 for rc in all_rcs) else 0,
    }
    write_json_lf(output_dir / "receipt.json", receipt)
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-root", type=Path, default=COMP_DIR / "results" / "per_root_results.json")
    parser.add_argument("--planner", type=Path, default=LVMI_DIR / "vendor" / "evalmath_preflight.py")
    parser.add_argument("--out", type=Path, default=COMP_DIR / "results" / "preflight")
    args = parser.parse_args()
    receipt = run_preflight(args.per_root, args.planner, args.out)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return int(receipt["overall_strict_exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
