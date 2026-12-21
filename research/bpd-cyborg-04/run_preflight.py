"""Run pinned EvalMath@64108859 --report --strict on BPD-CYBORG-04 (n=256 sealed confirmation).

Truthfully distinguishes two modes:
  - confirmation (default): runs on [501..756] with heldout_sealed=True,
    pilot_from_development_only=False, confirm_units_planned=256. Because
    evalmath_preflight.py@64108859 is strictly a development-pilot planner,
    this yields development_pilot_unverified (raw exit code 2); exit code is
    preserved faithfully without falsifying inputs.
  - planning-from-cyborg03-dev: runs on #431's actual development cohort
    [401..464] with heldout_sealed=True, pilot_from_development_only=True,
    confirm_units_planned=256.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
PLANNER_PATH = REPO_ROOT / "research" / "lean_mechinterp" / "lvmi02" / "vendor" / "evalmath_preflight.py"
CYBORG03_DIR = REPO_ROOT / "research" / "bpd-cyborg-03"
for p in (str(CYBORG03_DIR), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from interface_24d import write_json_lf  # noqa: E402

PINNED_EVALMATH_COMMIT = "641088594873f15eb01d3880449c56867b6d788a"
PINNED_EVALMATH_SHA256 = "9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602"

CONTRAST_SPECS = [
    ("v2_cal_24d_io_vs_shared", "visit2_full_24d", "shared", "0.10"),
    ("v2_cal_24d_io_vs_maxsham", "visit2_full_24d", "max_sham", "0.50"),
    ("v2_cal_24d_io_vs_max_wrong_rules", "visit2_full_24d", "max_wrong_rules", "0.50"),
    ("v3_cal_24d_io_vs_shared", "visit3_direct_full_24d", "shared", "0.20"),
    ("v3_cal_24d_io_vs_cyborg02", "visit3_direct_full_24d", "cyborg02", "0.20"),
    ("v3_cal_24d_io_vs_maxsham", "visit3_direct_full_24d", "max_sham", "0.50"),
    ("v3_cal_24d_io_vs_max_wrong_rules", "visit3_direct_full_24d", "max_wrong_rules", "0.50"),
]


def build_spec(
    roots: list[dict],
    contrast_id: str,
    v_key: str,
    comparator: str,
    target_effect: str,
    *,
    mode: str,
) -> dict:
    pilot = []
    n = 32
    is_planning = mode == "planning-from-cyborg03-dev"
    prefix = "tied-fresh-seed" if is_planning else "tied-confirm-seed"
    for r in sorted(roots, key=lambda x: x["seed"]):
        suite = r[v_key]
        cal_ok = int(suite["fsm_cal_24d_io_n16"]["rev_sim_correct"])
        shams = [int(s["rev_sim_correct"]) for s in suite["matched_dose_shams"]]
        if comparator == "shared":
            ref_ok = int(suite["fsm_shared_proto"]["rev_sim_correct"])
        elif comparator == "cyborg02":
            ref_ok = int(suite["fsm_cyborg02_v2_cal_n16"]["rev_sim_correct"])
        elif comparator == "max_sham":
            ref_ok = max(shams)
        elif comparator == "max_wrong_rules":
            ref_ok = max(
                int(suite["fsm_wrong_rules_swap_ops_cal_n16"]["rev_sim_correct"]),
                int(suite["fsm_wrong_rules_row_shift_cal_n16"]["rev_sim_correct"]),
            )
        else:
            raise ValueError(comparator)

        paired = Fraction(cal_ok - ref_ok, n)
        sham_effects = [str(Fraction(c, n)) for c in shams] + [
            str(Fraction(shams[i] - shams[j], n)) for i in range(4) for j in range(i + 1, 4)
        ]
        pilot.append({
            "unit_id": f"{prefix}-{r['seed']}",
            "paired_effect": str(paired),
            "sham_effects": sham_effects,
        })

    if is_planning:
        exp_id = f"BPD-CYBORG-04-PLANNING-{contrast_id}"
        indep_unit = "independently initialized and trained disjoint fresh 3-visit tied v1_causal_iit model root (BPD-CYBORG-03 development seeds 401..464)"
        status_note = "pre-readout planning receipt using BPD-CYBORG-03 development cohort (n=64) to verify planned sealed confirmation size n=256"
        sel_exp = "Development pilot [401..464] evaluated prior to training confirmation cohort [501..756]."
    else:
        exp_id = f"BPD-CYBORG-04-{contrast_id}"
        indep_unit = "independently initialized and trained sealed confirmation 3-visit tied v1_causal_iit model root (seeds 501..756)"
        status_note = "sealed confirmation cohort (n=256) explicitly authorized; evalmath_preflight.py is a development-pilot planner so pilot_from_development_only=false truthfully yields development_pilot_unverified (exit 2)"
        sel_exp = "Frozen #428 4-state transition rules and V1 2D centroids from LVMI-02 fit roots [10..17]; per-root unlabeled 24D I/O interface calibrated strictly on 16 disjoint TRANSPORT_FIT_OPS prefixes (zero DEV_OPS, zero oracle labels, zero readout-head queries); evaluated once on 256 sealed confirmation tied roots [501..756]."

    return {
        "schema_version": 1,
        "experiment_id": exp_id,
        "independent_unit": indep_unit,
        "alpha": "0.05",
        "scientific_min_effect": "0.10",
        "target_effect": target_effect,
        "measurement_resolution": "1/32",
        "sham_quantile": "0.95",
        "sham_confidence": "0.95",
        "planned_comparisons": 6,
        "confirm_units_planned": 256,
        "pilot_from_development_only": is_planning,
        "heldout_sealed": True,
        "units_independent": True,
        "pilot": pilot,
        "confirmation_plan_status": status_note,
        "sham_source": "4 exact integer L2^2-matched coordinate derangement shams of fsm_cal_24d_io_n16 per independent tied root",
        "selection_exposure": sel_exp,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("confirmation", "planning-from-cyborg03-dev"),
        default="confirmation",
    )
    parser.add_argument("--fresh-eval", type=Path, default=None)
    parser.add_argument("--planner", type=Path, default=PLANNER_PATH)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    is_planning = args.mode == "planning-from-cyborg03-dev"
    fresh_eval = args.fresh_eval or (
        CYBORG03_DIR / "results" / "fresh_evaluation.json"
        if is_planning
        else HERE / "results" / "fresh_evaluation.json"
    )
    out_dir = args.out or (
        HERE / "results" / "preflight_planning_from_cyborg03_dev"
        if is_planning
        else HERE / "results" / "preflight"
    )

    actual_sha = hashlib.sha256(args.planner.read_bytes()).hexdigest()
    if actual_sha != PINNED_EVALMATH_SHA256:
        raise RuntimeError(f"EvalMath SHA mismatch: {actual_sha}")

    data = json.loads(fresh_eval.read_text(encoding="utf-8"))
    roots = data["roots"]
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for cid, vk, comp, tgt in CONTRAST_SPECS:
        spec = build_spec(roots, cid, vk, comp, tgt, mode=args.mode)
        pilot_p = out_dir / f"{cid}_pilot.json"
        report_p = out_dir / f"{cid}_report_v2.json"
        log_p = out_dir / f"{cid}.log"
        write_json_lf(pilot_p, spec)
        proc = subprocess.run(
            [sys.executable, str(args.planner), "--pilot", str(pilot_p), "--out", str(report_p), "--report", "--strict"],
            capture_output=True, text=True,
        )
        log_p.write_bytes((proc.stdout + proc.stderr).replace("\r\n", "\n").encode("utf-8"))
        if proc.returncode not in (0, 2) or not report_p.exists():
            raise RuntimeError(f"EvalMath failed for {cid}: rc={proc.returncode} {proc.stderr}")
        rep = json.loads(report_p.read_text(encoding="utf-8"))
        write_json_lf(report_p, rep)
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
            "planned_confirmation_worlds": rep["planned_confirmation_worlds"],
            "mean_pilot_effect": rep["mean_pilot_effect"],
            "mechanistic_variation_floor": rep["mechanistic_variation_floor"],
            "observed_worst_sham": rep["observed_worst_sham"],
            "upper_sham_quantile": rep["upper_sham_quantile"],
            "approx_worlds_for_80pct_power": rep["approx_worlds_for_80pct_power"],
            "report_file": report_p.name,
        }

    receipt = {
        "schema": "BPD-CYBORG-04/EvalMath-receipt/v1",
        "mode": args.mode,
        "planner_commit": PINNED_EVALMATH_COMMIT,
        "planner_sha256": actual_sha,
        "input_fresh_eval_sha256": hashlib.sha256(fresh_eval.read_bytes()).hexdigest(),
        "cli_flags": ["--report", "--strict"],
        "heldout_sealed_input": True,
        "pilot_from_development_only_input": is_planning,
        "confirm_units_planned_input": 256,
        "results": results,
        "overall_strict_exit_code": 2 if any(v["strict_exit_code"] != 0 for v in results.values()) else 0,
    }
    write_json_lf(out_dir / "receipt.json", receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return int(receipt["overall_strict_exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
