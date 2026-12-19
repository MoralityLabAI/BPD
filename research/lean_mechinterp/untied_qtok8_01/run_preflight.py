"""Run pinned EvalMath --report --strict on BPD-UNTIED-QTOK8-01 primary fresh-root contrasts."""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
LVMI_DIR = HERE.parent / "lvmi02"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from gpu_engine import write_json_lf  # noqa: E402

PINNED_EVALMATH_COMMIT = "641088594873f15eb01d3880449c56867b6d788a"
PINNED_EVALMATH_SHA256 = "9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602"


def _build_pilot(roots: list[dict], contrast_id: str, *, mode: str, comp002: bool) -> dict:
    pilot = []
    n = 48
    for r in sorted(roots, key=lambda x: x["seed"]):
        if not comp002:
            q8 = r["module_1_location_and_dose"]["v2_qtok_8d_at_narrow_dose"]["rev_sim_correct"]
            if mode == "vs_narrow2d":
                ref_f = Fraction(r["module_1_location_and_dose"]["v2_narrow_2d"]["rev_sim_correct"], n)
            else:
                ref_sum = sum(r["module_1_location_and_dose"][f"v2_rand8d_uncon_{k}"]["rev_sim_correct"] for k in range(8))
                ref_f = Fraction(ref_sum, 8 * n)
            paired = Fraction(q8, n) - ref_f
            shams = [r["module_1_location_and_dose"][f"v2_rand_dir_sham_{k}"]["rev_sim_correct"] for k in range(4)]
            sham_src = "4 exact integer L2^2-matched random-direction writes at narrow dose per fresh untied root"
        else:
            q8 = r["module_2_complement_challenge"]["v2_qtok_8d_at_narrow_dose"]["scopes"]["v2_only"]["eps_0.02"]["comp_adversarial_coord"]["rev_sim_correct"]
            if mode == "vs_narrow2d":
                ref_f = Fraction(r["module_2_complement_challenge"]["v2_narrow_2d"]["scopes"]["v2_only"]["eps_0.02"]["comp_adversarial_coord"]["rev_sim_correct"], n)
            else:
                ref_sum = sum(
                    r["module_2_complement_challenge"][f"v2_rand8d_uncon_{k}"]["scopes"]["v2_only"]["eps_0.02"]["comp_adversarial_coord"]["rev_sim_correct"]
                    for k in range(8)
                )
                ref_f = Fraction(ref_sum, 8 * n)
            paired = Fraction(q8, n) - ref_f
            shams = [
                r["module_2_complement_challenge"][f"v2_rand_dir_sham_{k}"]["scopes"]["v2_only"]["eps_0.02"]["comp_adversarial_coord"]["rev_sim_correct"]
                for k in range(4)
            ]
            sham_src = "4 exact integer L2^2-matched random-direction writes challenged under calibrated v2_only comp_adversarial_coord (eps=0.02)"

        sham_effects = [str(Fraction(c, n)) for c in shams] + [
            str(Fraction(shams[i] - shams[j], n)) for i in range(4) for j in range(i + 1, 4)
        ]
        pilot.append({"unit_id": f"untied-fresh-seed-{r['seed']}", "paired_effect": str(paired), "sham_effects": sham_effects})

    return {
        "schema_version": 1,
        "experiment_id": f"BPD-UNTIED-QTOK8-01-{contrast_id}",
        "independent_unit": "independently initialized and trained fresh 3-visit untied v1_causal_iit model root",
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
        "confirmation_plan_status": "hypothetical planning input only; no confirmation cohort created or authorized",
        "sham_source": sham_src,
        "selection_exposure": "Fresh untied development roots [201..224] (n=24, disjoint from LVMI-02 [0,1,10..17,101..112]); clean complement budget eps=0.02 calibrated strictly on disjoint [10..17] clean runs prior to training fresh roots.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-root", type=Path, default=HERE / "results" / "per_root_results.json")
    parser.add_argument("--planner", type=Path, default=LVMI_DIR / "vendor" / "evalmath_preflight.py")
    parser.add_argument("--out", type=Path, default=HERE / "results" / "preflight")
    args = parser.parse_args()

    actual_sha = hashlib.sha256(args.planner.read_bytes()).hexdigest()
    if actual_sha != PINNED_EVALMATH_SHA256:
        raise RuntimeError(f"EvalMath planner SHA-256 mismatch: {actual_sha}")

    data = json.loads(args.per_root.read_text(encoding="utf-8"))
    roots = data["roots"]
    args.out.mkdir(parents=True, exist_ok=True)
    specs = [
        ("qtok8_vs_narrow2d_unchal", "vs_narrow2d", False),
        ("qtok8_vs_narrow2d_comp002_coord192", "vs_narrow2d", True),
        ("qtok8_vs_mean_rand8d_uncon_unchal", "vs_rand8d", False),
        ("qtok8_vs_mean_rand8d_uncon_comp002_coord192", "vs_rand8d", True),
    ]
    results = {}
    for cid, mode, comp002 in specs:
        spec = _build_pilot(roots, cid, mode=mode, comp002=comp002)
        pilot_p = args.out / f"{cid}_pilot.json"
        report_p = args.out / f"{cid}_report_v2.json"
        log_p = args.out / f"{cid}.log"
        write_json_lf(pilot_p, spec)
        proc = subprocess.run(
            [sys.executable, str(args.planner), "--pilot", str(pilot_p), "--out", str(report_p), "--report", "--strict"],
            capture_output=True, text=True,
        )
        log_p.write_bytes((proc.stdout + proc.stderr).replace("\r\n", "\n").encode("utf-8"))
        if proc.returncode not in (0, 2) or not report_p.exists():
            raise RuntimeError(f"EvalMath failed for {cid}: rc={proc.returncode} {proc.stderr}")
        rep = json.loads(report_p.read_text(encoding="utf-8"))
        results[cid] = {
            "schema": rep["schema"],
            "verdict": rep["verdict"],
            "next_action": rep["next_action"],
            "pilot_observation": rep["pilot_observation"],
            "statistical_gate": rep["statistical_gate"],
            "confirmation_authorized": rep["confirmation_authorized"],
            "reasons": rep["reasons"],
            "strict_exit_code": proc.returncode,
            "pilot_worlds": rep["pilot_worlds"],
            "mean_pilot_effect": rep["mean_pilot_effect"],
            "mechanistic_variation_floor": rep["mechanistic_variation_floor"],
            "observed_worst_sham": rep["observed_worst_sham"],
            "approx_worlds_for_80pct_power": rep["approx_worlds_for_80pct_power"],
            "report_file": report_p.name,
        }

    receipt = {
        "schema": "BPD-UNTIED-QTOK8-01/EvalMath-receipt/v1",
        "planner_commit": PINNED_EVALMATH_COMMIT,
        "planner_sha256": actual_sha,
        "input_per_root_sha256": hashlib.sha256(args.per_root.read_bytes()).hexdigest(),
        "cli_flags": ["--report", "--strict"],
        "results": results,
        "overall_strict_exit_code": 2 if any(v["strict_exit_code"] != 0 for v in results.values()) else 0,
    }
    write_json_lf(args.out / "receipt.json", receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return int(receipt["overall_strict_exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
