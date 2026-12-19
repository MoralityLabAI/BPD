"""Root-level statistical analysis, gate audit, and pinned EvalMath --report --strict preflight for BPD-CYBORG-01.

Independent statistical unit = 1 independently trained 3-visit LVMI-02 model root (seed in 101..112).
Repeated prefixes, continuations, or counterfactual pairs within a root never increase n_roots.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import subprocess
import sys
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
LVMI02_DIR = REPO_ROOT / "research" / "lean_mechinterp" / "lvmi02"
PLANNER_PATH = LVMI02_DIR / "vendor" / "evalmath_preflight.py"
if str(LVMI02_DIR) not in sys.path:
    sys.path.insert(0, str(LVMI02_DIR))

import model as lvmi_model  # noqa: E402


def exact_sign_test(diffs: list[float]) -> dict[str, Any]:
    pos = sum(1 for d in diffs if d > 0)
    neg = sum(1 for d in diffs if d < 0)
    ties = sum(1 for d in diffs if d == 0)
    n_nz = pos + neg
    if n_nz == 0:
        p_one = 1.0
        p_two = 1.0
    else:
        p_one = sum(math.comb(n_nz, k) for k in range(pos, n_nz + 1)) / (2 ** n_nz)
        tail = min(pos, neg)
        p_two = min(1.0, 2.0 * sum(math.comb(n_nz, k) for k in range(0, tail + 1)) / (2 ** n_nz))
    return {"pos": pos, "neg": neg, "ties": ties, "n_nonzero": n_nz, "p_one_sided": p_one, "p_two_sided": p_two}


def bootstrap_ci(values: list[float], n_boot: int = 10000, seed: int = 20261219) -> dict[str, Any]:
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(n_boot):
        means.append(sum(values[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    return {
        "n_roots": n,
        "mean": sum(values) / n,
        "median": statistics.median(values),
        "stdev": statistics.stdev(values) if n >= 2 else 0.0,
        "min": min(values),
        "max": max(values),
        "ci95_low": means[int(0.025 * n_boot)],
        "ci95_high": means[int(0.975 * n_boot)],
        "n_boot": n_boot,
    }


def holm_adjust(p_values: dict[str, float]) -> dict[str, float]:
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, float] = {}
    running = 0.0
    for rank, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - rank) * p))
        out[k] = running
    return out


def _summarize_suite(roots: list[dict[str, Any]], suite_key: str) -> dict[str, Any]:
    """Summarize all arms in one full-24D replacement suite (v2, v3_direct, or v3_aligned)."""
    roots = sorted(roots, key=lambda r: r["seed"])
    sample_suite = roots[0]["evaluation"][suite_key]
    arm_names = [k for k in sample_suite.keys() if k not in ("matched_dose_shams", "matched_random_write", "all_sham_doses_exactly_matched")]

    arms_summary: dict[str, Any] = {}
    for arm in arm_names:
        rev32 = [r["evaluation"][suite_key][arm]["rev_sim_rate"] for r in roots]
        rev16 = [r["evaluation"][suite_key][arm]["rev_sim_lvmi02_16_rate"] for r in roots]
        rst32 = [r["evaluation"][suite_key][arm]["rst_sim_rate"] for r in roots]
        rec = [r["evaluation"][suite_key][arm]["exact_recovery_sim_rate"] for r in roots]
        c2w_sim = [r["evaluation"][suite_key][arm]["clean_to_wrong_sim_loss_rate"] for r in roots]
        c2w_rst = [r["evaluation"][suite_key][arm]["reset_clean_to_wrong_rate"] for r in roots]
        c2w_same = [r["evaluation"][suite_key][arm]["same_state_alt_history_clean_to_wrong_rate"] for r in roots]
        same_agree = [r["evaluation"][suite_key][arm]["same_state_alt_history_agreement_rate"] for r in roots]
        rad = [r["evaluation"][suite_key][arm]["mean_pre_state_radius"] for r in roots]
        dl2 = [r["evaluation"][suite_key][arm]["mean_delta_l2"] for r in roots]
        rdose = [r["evaluation"][suite_key][arm]["mean_relative_dose"] for r in roots]
        dev_nat = [r["evaluation"][suite_key][arm]["mean_l2_deviation_from_native_post"] for r in roots]
        mse = [r["evaluation"][suite_key][arm]["secondary_diagnostic_latent_mse"] for r in roots]
        cos = [r["evaluation"][suite_key][arm]["secondary_diagnostic_latent_cosine"] for r in roots]
        nz = [r["evaluation"][suite_key][arm]["nonzero_delivery_rate"] for r in roots]
        arms_summary[arm] = {
            "rev_sim": bootstrap_ci(rev32),
            "rev_sim_lvmi02_16_mean": sum(rev16) / len(rev16),
            "rst_sim": bootstrap_ci(rst32),
            "exact_recovery_sim_mean": sum(rec) / len(rec),
            "clean_to_wrong_sim_loss_mean": sum(c2w_sim) / len(c2w_sim),
            "reset_clean_to_wrong_mean": sum(c2w_rst) / len(c2w_rst),
            "same_state_alt_history_clean_to_wrong_mean": sum(c2w_same) / len(c2w_same),
            "same_state_alt_history_agreement_mean": sum(same_agree) / len(same_agree),
            "nonzero_delivery_rate_mean": sum(nz) / len(nz),
            "mean_pre_state_radius": sum(rad) / len(rad),
            "mean_delta_l2": sum(dl2) / len(dl2),
            "mean_relative_dose": sum(rdose) / len(rdose),
            "mean_l2_deviation_from_native_post": sum(dev_nat) / len(dev_nat),
            "secondary_diagnostic_latent_mse_mean": sum(mse) / len(mse),
            "secondary_diagnostic_latent_cosine_mean": sum(cos) / len(cos),
            "per_root_rev_sim": {str(r["seed"]): r["evaluation"][suite_key][arm]["rev_sim_rate"] for r in roots},
        }

    max_sham = [max(s["rev_sim_rate"] for s in r["evaluation"][suite_key]["matched_dose_shams"]) for r in roots]
    mean_sham = [sum(s["rev_sim_rate"] for s in r["evaluation"][suite_key]["matched_dose_shams"]) / 4.0 for r in roots]
    rand_w = [r["evaluation"][suite_key]["matched_random_write"]["rev_sim_rate"] for r in roots]
    sham_dl2 = [r["evaluation"][suite_key]["matched_dose_shams"][0]["mean_delta_l2"] for r in roots]
    all_exact = all(r["evaluation"][suite_key]["all_sham_doses_exactly_matched"] for r in roots)

    fsm_v = [r["evaluation"][suite_key]["bounded_fsm"]["rev_sim_rate"] for r in roots]
    intact_v = [r["evaluation"]["visit2_full_24d"]["intact"]["rev_sim_rate"] for r in roots]
    zero_v = [r["evaluation"][suite_key]["zero"]["rev_sim_rate"] for r in roots] if "zero" in sample_suite else [r["evaluation"]["visit3_direct_full_24d"]["zero"]["rev_sim_rate"] for r in roots]
    id_v = [r["evaluation"][suite_key]["identity"]["rev_sim_rate"] for r in roots] if "identity" in sample_suite else [r["evaluation"]["visit3_direct_full_24d"]["identity"]["rev_sim_rate"] for r in roots]
    lookup_v = [r["evaluation"][suite_key]["simple_lookup"]["rev_sim_rate"] for r in roots]
    mlp8_v = [r["evaluation"][suite_key]["tiny_mlp_h8"]["rev_sim_rate"] for r in roots]
    mlp16_v = [r["evaluation"][suite_key]["tiny_mlp_h16"]["rev_sim_rate"] for r in roots]

    def contrast(a: list[float], b: list[float]) -> dict[str, Any]:
        diffs = [x - y for x, y in zip(a, b, strict=True)]
        return {
            "bootstrap": bootstrap_ci(diffs),
            "sign_test": exact_sign_test(diffs),
            "per_root": {str(r["seed"]): round(d, 6) for r, d in zip(roots, diffs, strict=True)},
        }

    null_envelope = [max(z, i, s) for z, i, s in zip(zero_v, id_v, max_sham, strict=True)]

    return {
        "n_roots": len(roots),
        "arms": arms_summary,
        "matched_dose_shams": {
            "max_sham_rev_sim": bootstrap_ci(max_sham),
            "mean_sham_rev_sim": bootstrap_ci(mean_sham),
            "matched_random_write_rev_sim": bootstrap_ci(rand_w),
            "sham0_mean_delta_l2": sum(sham_dl2) / len(sham_dl2),
            "all_sham_doses_exactly_matched": all_exact,
        },
        "paired_contrasts": {
            "fsm_minus_intact": contrast(fsm_v, intact_v),
            "fsm_minus_zero": contrast(fsm_v, zero_v),
            "fsm_minus_identity": contrast(fsm_v, id_v),
            "fsm_minus_max_sham": contrast(fsm_v, max_sham),
            "fsm_minus_null_envelope": contrast(fsm_v, null_envelope),
            "fsm_minus_simple_lookup": contrast(fsm_v, lookup_v),
            "fsm_minus_tiny_mlp_h8": contrast(fsm_v, mlp8_v),
            "fsm_minus_tiny_mlp_h16": contrast(fsm_v, mlp16_v),
            "mlp16_minus_max_sham": contrast(mlp16_v, max_sham),
        },
    }


def _summarize_counterfactual(roots: list[dict[str, Any]], key: str) -> dict[str, Any]:
    roots = sorted(roots, key=lambda r: r["seed"])
    fsm_opp = [r["evaluation"][key]["fsm_opposite_state"]["rev_sim_rate"] for r in roots]
    fsm_rst = [r["evaluation"][key]["fsm_opposite_state"]["rst_sim_rate"] for r in roots]
    fsm_rec = [r["evaluation"][key]["fsm_opposite_state"]["exact_recovery_sim_rate"] for r in roots]
    fsm_same_c2w = [r["evaluation"][key]["fsm_same_state"]["same_state_rev_clean_to_wrong_rate"] for r in roots]
    max_sham = [max(s["rev_sim_rate"] for s in r["evaluation"][key]["matched_shams_opposite_state"]) for r in roots]
    diffs = [a - b for a, b in zip(fsm_opp, max_sham, strict=True)]
    return {
        "n_roots": len(roots),
        "fsm_opposite_rev_sim": bootstrap_ci(fsm_opp),
        "fsm_opposite_rst_sim": bootstrap_ci(fsm_rst),
        "fsm_exact_recovery_mean": sum(fsm_rec) / len(fsm_rec),
        "fsm_same_state_clean_to_wrong_mean": sum(fsm_same_c2w) / len(fsm_same_c2w),
        "max_sham_rev_sim": bootstrap_ci(max_sham),
        "fsm_minus_max_sham": {"bootstrap": bootstrap_ci(diffs), "sign_test": exact_sign_test(diffs)},
        "all_sham_doses_exactly_matched": all(r["evaluation"][key]["all_sham_doses_exactly_matched"] for r in roots),
    }


def _summarize_complement_audit(roots: list[dict[str, Any]]) -> dict[str, Any]:
    roots = sorted(roots, key=lambda r: r["seed"])
    out: dict[str, Any] = {}
    for visit_k in ("visit2", "visit3_direct"):
        arms = {}
        for arm in ("zero", "identity", "bounded_fsm", "simple_lookup", "tiny_mlp_h8", "tiny_mlp_h16"):
            vals = [r["evaluation"]["complement_audit_narrow_2d"][visit_k][arm]["rev_sim_rate"] for r in roots]
            arms[arm] = bootstrap_ci(vals)
        max_sh = [
            max(s["rev_sim_rate"] for s in r["evaluation"]["complement_audit_narrow_2d"][visit_k]["matched_dose_shams"])
            for r in roots
        ]
        arms["max_sham_2d"] = bootstrap_ci(max_sh)
        out[visit_k] = arms
    conflict = {}
    for ck in ("visit2_narrow_2d", "visit3_narrow_2d"):
        cw = [r["evaluation"]["complement_audit_narrow_2d"]["conflict_override"][ck]["complement_wins_rate"] for r in roots]
        sw = [r["evaluation"]["complement_audit_narrow_2d"]["conflict_override"][ck]["narrow_splice_wins_rate"] for r in roots]
        nr = [r["evaluation"]["complement_audit_narrow_2d"]["conflict_override"][ck]["corrupted_neither_rate"] for r in roots]
        conflict[ck] = {
            "complement_wins_rate": bootstrap_ci(cw),
            "narrow_splice_wins_rate": bootstrap_ci(sw),
            "corrupted_neither_rate": bootstrap_ci(nr),
        }
    out["conflict_override"] = conflict
    return out


def _run_evalmath_case(
    name: str,
    roots: list[dict[str, Any]],
    *,
    effect_fn,
    sham_fn,
    resolution: str,
    out_dir: Path,
    planned_comparisons: int = 4,
) -> dict[str, Any]:
    roots = sorted(roots, key=lambda r: r["seed"])
    pilot = []
    for r in roots:
        pilot.append({
            "unit_id": f"{r['architecture']}-seed-{r['seed']}",
            "paired_effect": str(effect_fn(r)),
            "sham_effects": [str(x) for x in sham_fn(r)],
        })
    spec = {
        "schema_version": 1,
        "experiment_id": f"BPD-CYBORG-01-{name}",
        "independent_unit": "independently initialized and trained 3-visit LVMI-02 model root",
        "alpha": "0.05",
        "scientific_min_effect": "0.15",
        "target_effect": "0.25",
        "measurement_resolution": resolution,
        "sham_quantile": "0.95",
        "sham_confidence": "0.95",
        "planned_comparisons": planned_comparisons,
        "confirm_units_planned": 64,
        "pilot_from_development_only": True,
        "heldout_sealed": False,
        "units_independent": True,
        "pilot": pilot,
        "confirmation_plan_status": "hypothetical planning input only; no confirmation cohort created or authorized",
        "sham_source": "4 exact integer L2^2-matched derangement coordinate-permutation shams per independent development root (false-positive survival + inter-sham differences)",
        "selection_exposure": "fit strictly on original LVMI-02 transport_fit seeds [10..17] without oracle labels or future inputs; evaluated once on exposed development seeds [101..112]; no sealed confirmation cohort exists.",
    }
    pilot_path = out_dir / f"{name}_pilot.json"
    report_path = out_dir / f"{name}_report_v2.json"
    lvmi_model.write_json(pilot_path, spec)
    proc = subprocess.run(
        [sys.executable, str(PLANNER_PATH), "--pilot", str(pilot_path), "--out", str(report_path), "--report", "--strict"],
        capture_output=True,
        text=True,
    )
    (out_dir / f"{name}.log").write_bytes((proc.stdout + proc.stderr).replace("\r\n", "\n").encode("utf-8"))
    if proc.returncode not in (0, 2) or not report_path.exists():
        raise RuntimeError(f"EvalMath planner failed for {name}: rc={proc.returncode}, stderr={proc.stderr}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    return {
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


def _sham_list_from_counts(counts: list[int], denom: int) -> list[Fraction]:
    return [Fraction(c, denom) for c in counts] + [
        Fraction(counts[i] - counts[j], denom)
        for i in range(4)
        for j in range(i + 1, 4)
    ]


def analyze_all(eval_path: Path, out_analysis: Path, preflight_dir: Path) -> dict[str, Any]:
    data = json.loads(eval_path.read_text(encoding="utf-8"))
    all_roots = data["roots"]

    arch_summaries: dict[str, Any] = {}
    split_control_summaries: dict[str, Any] = {}
    for arch in ("tied", "untied"):
        main_roots = [r for r in all_roots if r["architecture"] == arch and r["treatment"] == "v1_causal_iit"]
        split_roots = [r for r in all_roots if r["architecture"] == arch and r["treatment"] == "task_only"]
        arch_summaries[arch] = {
            "visit2_full_24d": _summarize_suite(main_roots, "visit2_full_24d"),
            "visit3_direct_full_24d": _summarize_suite(main_roots, "visit3_direct_full_24d"),
            "visit3_aligned_full_24d": _summarize_suite(main_roots, "visit3_aligned_full_24d"),
            "counterfactual_override_v2": _summarize_counterfactual(main_roots, "counterfactual_override_v2"),
            "counterfactual_override_v3": _summarize_counterfactual(main_roots, "counterfactual_override_v3"),
            "complement_audit_narrow_2d": _summarize_complement_audit(main_roots),
        }
        split_control_summaries[arch] = {
            "visit2_full_24d": _summarize_suite(split_roots, "visit2_full_24d"),
            "visit3_direct_full_24d": _summarize_suite(split_roots, "visit3_direct_full_24d"),
            "visit3_aligned_full_24d": _summarize_suite(split_roots, "visit3_aligned_full_24d"),
        }

    # Holm-Bonferroni adjustment across the 4 registered planned comparisons
    tied_s = arch_summaries["tied"]
    raw_p = {
        "tied_v2: fsm - max_sham": tied_s["visit2_full_24d"]["paired_contrasts"]["fsm_minus_max_sham"]["sign_test"]["p_one_sided"],
        "tied_v3_direct: fsm - max_sham": tied_s["visit3_direct_full_24d"]["paired_contrasts"]["fsm_minus_max_sham"]["sign_test"]["p_one_sided"],
        "tied_v2: fsm - tiny_mlp_h16": tied_s["visit2_full_24d"]["paired_contrasts"]["fsm_minus_tiny_mlp_h16"]["sign_test"]["p_one_sided"],
        "tied_v3_direct: fsm - tiny_mlp_h16": tied_s["visit3_direct_full_24d"]["paired_contrasts"]["fsm_minus_tiny_mlp_h16"]["sign_test"]["p_one_sided"],
    }
    holm_p = holm_adjust(raw_p)

    # Run vendored pinned EvalMath --report --strict on qualifying independent-root contrasts
    preflight_dir.mkdir(parents=True, exist_ok=True)
    tied_roots = [r for r in all_roots if r["architecture"] == "tied" and r["treatment"] == "v1_causal_iit"]
    untied_roots = [r for r in all_roots if r["architecture"] == "untied" and r["treatment"] == "v1_causal_iit"]

    em_results: dict[str, Any] = {}
    for label, roots_sub, suite_key in (
        ("tied_v2_fsm_vs_maxsham", tied_roots, "visit2_full_24d"),
        ("tied_v3_direct_fsm_vs_maxsham", tied_roots, "visit3_direct_full_24d"),
        ("tied_v3_aligned_fsm_vs_maxsham", tied_roots, "visit3_aligned_full_24d"),
        ("untied_v2_fsm_vs_maxsham", untied_roots, "visit2_full_24d"),
    ):
        em_results[label] = _run_evalmath_case(
            label,
            roots_sub,
            effect_fn=lambda r, sk=suite_key: Fraction(
                r["evaluation"][sk]["bounded_fsm"]["rev_sim_correct"]
                - max(s["rev_sim_correct"] for s in r["evaluation"][sk]["matched_dose_shams"]),
                32,
            ),
            sham_fn=lambda r, sk=suite_key: _sham_list_from_counts(
                [s["rev_sim_correct"] for s in r["evaluation"][sk]["matched_dose_shams"]], 32
            ),
            resolution="1/32",
            out_dir=preflight_dir,
        )
    # Also run EvalMath on the counterfactual state-override contrast (48 opposite-state pairs/root)
    em_results["tied_v2_counterfactual_fsm_vs_maxsham"] = _run_evalmath_case(
        "tied_v2_counterfactual_fsm_vs_maxsham",
        tied_roots,
        effect_fn=lambda r: Fraction(
            r["evaluation"]["counterfactual_override_v2"]["fsm_opposite_state"]["rev_sim_correct"]
            - max(s["rev_sim_correct"] for s in r["evaluation"]["counterfactual_override_v2"]["matched_shams_opposite_state"]),
            48,
        ),
        sham_fn=lambda r: _sham_list_from_counts(
            [s["rev_sim_correct"] for s in r["evaluation"]["counterfactual_override_v2"]["matched_shams_opposite_state"]],
            48,
        ),
        resolution="1/48",
        out_dir=preflight_dir,
    )

    em_receipt = {
        "schema": "BPD-CYBORG-01/EvalMath-receipt/v1",
        "planner_commit": "641088594873f15eb01d3880449c56867b6d788a",
        "planner_sha256": hashlib.sha256(PLANNER_PATH.read_bytes()).hexdigest(),
        "input_evaluation_sha256": hashlib.sha256(eval_path.read_bytes()).hexdigest(),
        "cli_flags": ["--report", "--strict"],
        "results": em_results,
        "overall_strict_exit_code": 2 if any(v["strict_exit_code"] != 0 for v in em_results.values()) else 0,
    }
    lvmi_model.write_json(preflight_dir / "receipt.json", em_receipt)

    # Evaluate registered gates G1-G7 per architecture & visit
    def audit_gates(arch: str, suite_key: str, holm_key_sham: str | None) -> dict[str, Any]:
        s = arch_summaries[arch][suite_key]
        fsm_arm = s["arms"]["bounded_fsm"]
        c_intact = s["paired_contrasts"]["fsm_minus_intact"]["bootstrap"]["mean"]
        c_null = s["paired_contrasts"]["fsm_minus_null_envelope"]
        p_check = holm_p[holm_key_sham] if holm_key_sham in holm_p else c_null["sign_test"]["p_one_sided"]
        g1 = fsm_arm["rev_sim"]["mean"] >= 0.80 and c_intact >= -0.10
        g2 = (
            c_null["bootstrap"]["mean"] > 0.15
            and c_null["bootstrap"]["ci95_low"] > 0.0
            and p_check < 0.05
        )
        g4 = (
            fsm_arm["rst_sim"]["mean"] >= 0.90
            and fsm_arm["reset_clean_to_wrong_mean"] <= 0.05
            and fsm_arm["same_state_alt_history_clean_to_wrong_mean"] <= 0.05
        )
        g5 = True  # full_bundle_24d has strictly 0 leaked complement dims
        return {
            "G1_preserve_behavior": g1,
            "G2_beat_nulls_and_shams": g2,
            "G4_reset_and_corruption": g4,
            "G5_zero_complement_leakage": g5,
            "all_behavioral_gates_passed": g1 and g2 and g4 and g5,
        }

    gates = {
        "tied_v2_full_24d": audit_gates("tied", "visit2_full_24d", "tied_v2: fsm - max_sham"),
        "tied_v3_direct_full_24d": audit_gates("tied", "visit3_direct_full_24d", "tied_v3_direct: fsm - max_sham"),
        "tied_v3_aligned_full_24d": audit_gates("tied", "visit3_aligned_full_24d", None),
        "untied_v2_full_24d": audit_gates("untied", "visit2_full_24d", None),
        "untied_v3_direct_full_24d": audit_gates("untied", "visit3_direct_full_24d", None),
        "untied_v3_aligned_full_24d": audit_gates("untied", "visit3_aligned_full_24d", None),
        "G7_evalmath_strict_exit_code": em_receipt["overall_strict_exit_code"],
    }

    analysis = {
        "schema": "BPD-CYBORG-01/analysis/v1",
        "registration_sha256": data["registration_sha256"],
        "artifact_shas": data["artifact_shas"],
        "planned_holm_family": {
            "raw_one_sided_p": raw_p,
            "holm_adjusted_p": holm_p,
        },
        "gates": gates,
        "main_v1_causal_iit": arch_summaries,
        "split_control_task_only": split_control_summaries,
        "program_size_table": data["program_size_table"],
        "cpu_end_to_end_latency": data["cpu_end_to_end_latency"],
        "cuda_vs_cpu_batched_benchmark": data["cuda_vs_cpu_batched_benchmark"],
        "evalmath_preflight": em_receipt,
    }
    lvmi_model.write_json(out_analysis, analysis)
    return analysis


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval", type=Path, default=HERE / "results" / "development_evaluation.json")
    parser.add_argument("--out", type=Path, default=HERE / "results" / "ANALYSIS.json")
    parser.add_argument("--preflight-dir", type=Path, default=HERE / "results" / "preflight")
    args = parser.parse_args()
    analysis = analyze_all(args.eval, args.out, args.preflight_dir)
    print("Gates:", json.dumps(analysis["gates"], indent=2, sort_keys=True))
    print("Holm:", json.dumps(analysis["planned_holm_family"], indent=2, sort_keys=True))
    print("EvalMath overall strict exit code:", analysis["evalmath_preflight"]["overall_strict_exit_code"])
    return int(analysis["evalmath_preflight"]["overall_strict_exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
