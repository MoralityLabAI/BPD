"""Run pinned EvalMath@64108859 --report --strict on BPD-CYBORG-SCALE-CONF-01 sealed cohorts."""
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
SCALE01_DIR = REPO_ROOT / "research" / "bpd-cyborg-scale-01"
PLANNER_PATH = REPO_ROOT / "research" / "lean_mechinterp" / "lvmi02" / "vendor" / "evalmath_preflight.py"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(SCALE01_DIR) not in sys.path:
    sys.path.insert(1, str(SCALE01_DIR))

import run_scale_conf01 as rsc  # noqa: E402
import scale_interface as si  # noqa: E402
import scale_tasks as st  # noqa: E402

PINNED_EVALMATH_COMMIT = "641088594873f15eb01d3880449c56867b6d788a"
PINNED_EVALMATH_SHA256 = "9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602"


def _scrub_local_paths(text: str) -> str:
    return text.replace(str(REPO_ROOT), "<REPO_ROOT>").replace(REPO_ROOT.as_posix(), "<REPO_ROOT>")


def _build_spec(
    rid: str,
    spec_obj: st.RegimeSpec,
    roots: list[dict],
    contrast_id: str,
    v_key: str,
    comparator: str,
    target_effect: str,
) -> dict:
    n_pref = len(st.make_eval_prefixes(spec_obj))
    n_prim = spec_obj.primary_n_cal
    prim_arm = f"fsm_cal_bundle_io_n{n_prim}"
    wrong_names = list(spec_obj.wrong_rule_tables().keys())
    pilot = []
    for r in sorted(roots, key=lambda x: x["seed"]):
        suite = r["visits"][v_key]
        cal_ok = int(suite[prim_arm]["rev_sim_correct"])
        shams = [int(s["rev_sim_correct"]) for s in suite["matched_dose_shams"]]
        if comparator == "shared":
            ref_ok = int(suite["fsm_shared_proto"]["rev_sim_correct"])
        elif comparator == "max_sham":
            ref_ok = max(shams)
        elif comparator == "max_wrong_rules":
            ref_ok = max(int(suite[f"fsm_wrong_rules_{wn}_cal_n{n_prim}"]["rev_sim_correct"]) for wn in wrong_names)
        else:
            raise ValueError(comparator)
        paired = Fraction(cal_ok - ref_ok, n_pref)
        sham_effects = [str(Fraction(c, n_pref)) for c in shams] + [
            str(Fraction(shams[i] - shams[j], n_pref)) for i in range(4) for j in range(i + 1, 4)
        ]
        pilot.append({
            "unit_id": f"{rid}-confirm-seed-{r['seed']}",
            "paired_effect": str(paired),
            "sham_effects": sham_effects,
        })
    return {
        "schema_version": 1,
        "experiment_id": f"BPD-CYBORG-SCALE-CONF-01-{rid}-{contrast_id}",
        "independent_unit": f"independently initialized and trained tied {spec_obj.group_name} depth={spec_obj.depth} d_model={spec_obj.d_model} sealed confirmation root",
        "alpha": "0.05",
        "scientific_min_effect": "0.10",
        "target_effect": target_effect,
        "measurement_resolution": f"1/{n_pref}",
        "sham_quantile": "0.95",
        "sham_confidence": "0.95",
        "planned_comparisons": 5,
        "confirm_units_planned": len(roots),
        "pilot_from_development_only": False,
        "heldout_sealed": True,
        "units_independent": True,
        "pilot": pilot,
        "confirmation_plan_status": "separate sealed confirmation cohort (n=64/regime); pilot_from_development_only=false truthfully triggers development_pilot_unverified under pilot-only EvalMath@64108859",
        "sham_source": f"4 exact integer L2^2-matched coordinate derangement shams in Z^{spec_obj.persistent_dim}",
        "selection_exposure": f"Reused frozen #435 canonical table T and shared c_v1/P_shared from disjoint n=8 fit roots; per-root unlabeled {spec_obj.persistent_dim}D I/O calibrated strictly on N_cal={n_prim} TRANSPORT_FIT_OPS prefixes (zero refitting).",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-json", type=Path, default=HERE / "results" / "confirmation_evaluation.json")
    parser.add_argument("--planner", type=Path, default=PLANNER_PATH)
    parser.add_argument("--out", type=Path, default=HERE / "results" / "preflight")
    args = parser.parse_args()

    actual_sha = hashlib.sha256(args.planner.read_bytes()).hexdigest()
    if actual_sha != PINNED_EVALMATH_SHA256:
        raise RuntimeError(f"EvalMath SHA mismatch: {actual_sha}")

    reg = json.loads((HERE / "REGISTRATION.json").read_text(encoding="utf-8"))
    regimes = rsc.build_confirmation_regimes(reg)
    data = json.loads(args.eval_json.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)

    results = {}
    for rid, spec_obj in regimes.items():
        roots = data["regimes"][rid]["roots"]
        vk_d = f"v{spec_obj.depth}"
        for cid, vk, comp, tgt in (
            (f"{vk_d}_cal_vs_shared", vk_d, "shared", "0.15"),
            (f"{vk_d}_cal_vs_maxsham", vk_d, "max_sham", "0.50"),
            (f"{vk_d}_cal_vs_max_wrong_rules", vk_d, "max_wrong_rules", "0.50"),
            ("v2_cal_vs_max_wrong_rules", "v2", "max_wrong_rules", "0.50"),
        ):
            key = f"{rid}__{cid}"
            spec_d = _build_spec(rid, spec_obj, roots, cid, vk, comp, tgt)
            pilot_p = args.out / f"{key}_pilot.json"
            report_p = args.out / f"{key}_report_v2.json"
            log_p = args.out / f"{key}.log"
            si.write_json_lf(pilot_p, spec_d)
            proc = subprocess.run(
                [sys.executable, str(args.planner), "--pilot", str(pilot_p), "--out", str(report_p), "--report", "--strict"],
                capture_output=True, text=True,
            )
            log_text = _scrub_local_paths((proc.stdout + proc.stderr).replace("\r\n", "\n"))
            log_p.write_bytes(log_text.encode("utf-8"))
            if proc.returncode not in (0, 2) or not report_p.exists():
                raise RuntimeError(f"EvalMath failed for {key}: rc={proc.returncode} {proc.stderr}")
            rep = json.loads(report_p.read_text(encoding="utf-8"))
            si.write_json_lf(report_p, rep)
            results[key] = {
                "schema": rep["schema"],
                "verdict": rep["verdict"],
                "statistical_gate": rep["statistical_gate"],
                "confirmation_authorized": rep["confirmation_authorized"],
                "next_action": rep["next_action"],
                "strict_exit_code": proc.returncode,
                "pilot_worlds": rep["pilot_worlds"],
                "planned_confirmation_worlds": rep["planned_confirmation_worlds"],
                "mean_pilot_effect": rep["mean_pilot_effect"],
                "mechanistic_variation_floor": rep["mechanistic_variation_floor"],
                "observed_worst_sham": rep["observed_worst_sham"],
                "upper_sham_quantile": rep["upper_sham_quantile"],
                "approx_worlds_for_80pct_power": rep["approx_worlds_for_80pct_power"],
                "reasons": rep["reasons"],
                "report_file": report_p.name,
            }

    receipt = {
        "schema": "BPD-CYBORG-SCALE-CONF-01/EvalMath-receipt/v1",
        "mode": "confirmation",
        "heldout_sealed_input": True,
        "pilot_from_development_only_input": False,
        "confirm_units_planned_input": int(reg["n_confirm_roots_per_regime"]),
        "planner_commit": PINNED_EVALMATH_COMMIT,
        "planner_sha256": actual_sha,
        "input_eval_sha256": hashlib.sha256(args.eval_json.read_bytes()).hexdigest(),
        "cli_flags": ["--report", "--strict"],
        "results": results,
        "overall_strict_exit_code": 2 if any(v["strict_exit_code"] != 0 for v in results.values()) else 0,
    }
    si.write_json_lf(args.out / "receipt.json", receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return int(receipt["overall_strict_exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
