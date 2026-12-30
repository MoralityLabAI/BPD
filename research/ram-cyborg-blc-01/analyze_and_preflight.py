"""Statistical analysis, gate scorecard, Spearman diagnostics, and pinned EvalMath preflight for RAM-CYBORG-BLC-01."""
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
CYBORG02_DIR = REPO_ROOT / "research" / "bpd-cyborg-02"
CYBORG03_DIR = REPO_ROOT / "research" / "bpd-cyborg-03"
PLANNER_PATH = LVMI02_DIR / "vendor" / "evalmath_preflight.py"
for p in (str(HERE), str(LVMI02_DIR), str(CYBORG02_DIR), str(CYBORG03_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import interface_24d as io24  # noqa: E402

PINNED_EVALMATH_COMMIT = "641088594873f15eb01d3880449c56867b6d788a"
PINNED_EVALMATH_SHA256 = "9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602"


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


def bootstrap_ci(values: list[float], n_boot: int = 10000, seed: int = 20261230) -> dict[str, Any]:
    rng = random.Random(seed)
    n = len(values)
    means = [sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot)]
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


def _rank_average_ties(xs: list[float]) -> list[float]:
    indexed = sorted(enumerate(xs), key=lambda kv: kv[1])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_r
        i = j + 1
    return ranks


def spearman_rho(xs: list[float], ys: list[float]) -> float:
    if len(xs) != len(ys) or len(xs) < 2:
        return 0.0
    rx = _rank_average_ties(xs)
    ry = _rank_average_ties(ys)
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx == 0.0 or dy == 0.0:
        return 0.0
    return num / (dx * dy)


def _summarize_cohort_visit(roots: list[dict[str, Any]], visit_key: str, sigmas: list[int]) -> dict[str, Any]:
    roots = sorted(roots, key=lambda r: r["seed"])
    by_sigma: dict[str, Any] = {}
    arm_keys = [
        "intact_noisy",
        "cyborg_shared_fsm",
        "cyborg_cal_24d_io",
        "vc_gated_cyborg",
        "tiny_mlp_h16",
        "wrong_rules_swap_ops_cal",
        "wrong_rules_row_shift_cal",
    ]
    if visit_key == "visit2_full_24d":
        arm_keys.insert(2, "cyborg_cal_24d_io_2d_enc")

    for s in sigmas:
        sk = str(s)
        arms_summary: dict[str, Any] = {}
        for arm in arm_keys:
            revs = [r[visit_key][sk][arm]["rev_sim_rate"] for r in roots]
            per_ops = [r[visit_key][sk][arm]["per_op_rev_accuracy"] for r in roots]
            rsts = [r[visit_key][sk][arm]["rst_sim_rate"] for r in roots]
            w2rs = [r[visit_key][sk][arm]["wrong_to_right_sim_rate"] for r in roots]
            c2ws = [r[visit_key][sk][arm]["clean_to_wrong_sim_rate"] for r in roots]
            c2w_ok = [r[visit_key][sk][arm]["clean_to_wrong_given_intact_ok"] for r in roots]
            dl2 = [r[visit_key][sk][arm]["mean_delta_l2"] for r in roots]
            rad = [r[visit_key][sk][arm]["mean_pre_state_radius"] for r in roots]
            rec: dict[str, Any] = {
                "rev_sim": bootstrap_ci(revs),
                "per_op_rev_mean": sum(per_ops) / len(per_ops),
                "rst_sim": bootstrap_ci(rsts),
                "wrong_to_right_mean": sum(w2rs) / len(w2rs),
                "clean_to_wrong_mean": sum(c2ws) / len(c2ws),
                "clean_to_wrong_given_intact_ok_mean": sum(c2w_ok) / len(c2w_ok),
                "mean_pre_state_radius": sum(rad) / len(rad),
                "mean_delta_l2": sum(dl2) / len(dl2),
                "per_root_rev_sim": {str(r["seed"]): r[visit_key][sk][arm]["rev_sim_rate"] for r in roots},
            }
            if arm == "cyborg_cal_24d_io":
                rec["encoder_clean_state_agreement_mean"] = sum(r[visit_key][sk][arm]["encoder_clean_state_agreement_rate"] for r in roots) / len(roots)
                rec["geometric_false_consistency_mean"] = sum(r[visit_key][sk][arm]["geometric_false_consistency_rate"] for r in roots) / len(roots)
            if arm == "vc_gated_cyborg":
                rec["invocation_rate_mean"] = sum(r[visit_key][sk][arm]["invocation_rate"] for r in roots) / len(roots)
                rec["v_exc_mean"] = sum(r[visit_key][sk][arm]["v_exc_mean"] for r in roots) / len(roots)
                rec["v_raw_mean"] = sum(r[visit_key][sk][arm]["v_raw_mean"] for r in roots) / len(roots)
                rec["tp_repair_invocations_total"] = sum(r[visit_key][sk][arm]["true_positive_repair_invocations"] for r in roots)
                rec["fa_clean_invocations_total"] = sum(r[visit_key][sk][arm]["false_alarm_clean_invocations"] for r in roots)
            arms_summary[arm] = rec

        max_shams = [max(sh["rev_sim_rate"] for sh in r[visit_key][sk]["matched_dose_shams"]) for r in roots]
        mean_shams = [sum(sh["rev_sim_rate"] for sh in r[visit_key][sk]["matched_dose_shams"]) / 4.0 for r in roots]
        max_wrongs = [
            max(
                r[visit_key][sk]["wrong_rules_swap_ops_cal"]["rev_sim_rate"],
                r[visit_key][sk]["wrong_rules_row_shift_cal"]["rev_sim_rate"],
            )
            for r in roots
        ]
        max_wrong_and_sham = [max(w, sh) for w, sh in zip(max_wrongs, max_shams, strict=True)]
        cal_v = [r[visit_key][sk]["cyborg_cal_24d_io"]["rev_sim_rate"] for r in roots]
        int_v = [r[visit_key][sk]["intact_noisy"]["rev_sim_rate"] for r in roots]
        gt_v = [r[visit_key][sk]["vc_gated_cyborg"]["rev_sim_rate"] for r in roots]
        sh_v = [r[visit_key][sk]["cyborg_shared_fsm"]["rev_sim_rate"] for r in roots]
        mlp_v = [r[visit_key][sk]["tiny_mlp_h16"]["rev_sim_rate"] for r in roots]

        def paired(a: list[float], b: list[float]) -> dict[str, Any]:
            diffs = [x - y for x, y in zip(a, b, strict=True)]
            return {
                "bootstrap": bootstrap_ci(diffs),
                "sign_test": exact_sign_test(diffs),
                "per_root": {str(r["seed"]): round(d, 6) for r, d in zip(roots, diffs, strict=True)},
            }

        by_sigma[sk] = {
            "sigma": s,
            "all_sham_doses_exactly_matched": all(r[visit_key][sk]["all_sham_doses_exactly_matched"] for r in roots),
            "arms": arms_summary,
            "max_matched_sham": bootstrap_ci(max_shams),
            "mean_matched_sham": bootstrap_ci(mean_shams),
            "max_wrong_rules_cal": bootstrap_ci(max_wrongs),
            "paired_contrasts": {
                "cal24d_minus_intact": paired(cal_v, int_v),
                "gated_minus_intact": paired(gt_v, int_v),
                "cal24d_minus_shared": paired(cal_v, sh_v),
                "cal24d_minus_mlp16": paired(cal_v, mlp_v),
                "cal24d_minus_max_wrong": paired(cal_v, max_wrongs),
                "cal24d_minus_max_sham": paired(cal_v, max_shams),
                "cal24d_minus_max_wrong_and_sham": paired(cal_v, max_wrong_and_sham),
            },
        }

    # Across-noise Spearman rho(V_exc, repair_gain) per root & pooled
    per_root_rhos = []
    pooled_v_exc = []
    pooled_gain = []
    for r in roots:
        xs = [r[visit_key][str(s)]["vc_gated_cyborg"]["v_exc_mean"] for s in sigmas]
        ys = [
            r[visit_key][str(s)]["cyborg_cal_24d_io"]["rev_sim_rate"]
            - r[visit_key][str(s)]["intact_noisy"]["rev_sim_rate"]
            for s in sigmas
        ]
        per_root_rhos.append(spearman_rho(xs, ys))
        pooled_v_exc.extend(xs)
        pooled_gain.extend(ys)

    return {
        "n_roots": len(roots),
        "by_sigma": by_sigma,
        "spearman_v_exc_vs_repair_gain": {
            "per_root": {str(r["seed"]): round(rho, 6) for r, rho in zip(roots, per_root_rhos, strict=True)},
            "mean_per_root_rho": sum(per_root_rhos) / len(per_root_rhos),
            "bootstrap_per_root_rho": bootstrap_ci(per_root_rhos),
            "pooled_rho": spearman_rho(pooled_v_exc, pooled_gain),
        },
    }


def _run_evalmath_suite(primary_roots: list[dict[str, Any]], preflight_dir: Path, eval_path: Path) -> dict[str, Any]:
    actual_sha = hashlib.sha256(PLANNER_PATH.read_bytes()).hexdigest()
    if actual_sha != PINNED_EVALMATH_SHA256:
        raise RuntimeError(f"EvalMath planner SHA mismatch: {actual_sha}")

    preflight_dir.mkdir(parents=True, exist_ok=True)
    primary_roots = sorted(primary_roots, key=lambda r: r["seed"])
    sk = "32"  # Frozen primary repair stress point sigma=32

    specs = [
        ("v2_s32_cal24d_vs_intact", "visit2_full_24d", "cal24d", "intact", "0.40"),
        ("v3_s32_cal24d_vs_intact", "visit3_full_24d", "cal24d", "intact", "0.40"),
        ("v2_s32_cal24d_vs_mlp16", "visit2_full_24d", "cal24d", "mlp16", "0.25"),
        ("v3_s32_cal24d_vs_mlp16", "visit3_full_24d", "cal24d", "mlp16", "0.25"),
        ("v2_s32_cal24d_vs_max_wrong_and_sham", "visit2_full_24d", "cal24d", "max_wrong_and_sham", "0.40"),
        ("v3_s32_cal24d_vs_max_wrong_and_sham", "visit3_full_24d", "cal24d", "max_wrong_and_sham", "0.40"),
        ("v2_s32_vc_gated_vs_intact", "visit2_full_24d", "gated", "intact", "0.35"),
        ("v3_s32_vc_gated_vs_intact", "visit3_full_24d", "gated", "intact", "0.25"),
    ]

    results: dict[str, Any] = {}
    for cid, vk, arm_code, ref_code, target_eff in specs:
        pilot = []
        for r in primary_roots:
            block = r[vk][sk]
            a_cnt = int(block["cyborg_cal_24d_io"]["rev_sim_correct"] if arm_code == "cal24d" else block["vc_gated_cyborg"]["rev_sim_correct"])
            shams = [int(s["rev_sim_correct"]) for s in block["matched_dose_shams"]]
            if ref_code == "intact":
                ref_cnt = int(block["intact_noisy"]["rev_sim_correct"])
            elif ref_code == "mlp16":
                ref_cnt = int(block["tiny_mlp_h16"]["rev_sim_correct"])
            elif ref_code == "max_wrong_and_sham":
                ref_cnt = max(
                    int(block["wrong_rules_swap_ops_cal"]["rev_sim_correct"]),
                    int(block["wrong_rules_row_shift_cal"]["rev_sim_correct"]),
                    max(shams),
                )
            else:
                raise ValueError(ref_code)
            paired = Fraction(a_cnt - ref_cnt, 32)
            sham_effects = [str(Fraction(c, 32)) for c in shams] + [
                str(Fraction(shams[i] - shams[j], 32)) for i in range(4) for j in range(i + 1, 4)
            ]
            pilot.append({
                "unit_id": f"tied-v1-causal-iit-seed-{r['seed']}",
                "paired_effect": str(paired),
                "sham_effects": sham_effects,
            })

        spec = {
            "schema_version": 1,
            "experiment_id": f"RAM-CYBORG-BLC-01-{cid}",
            "independent_unit": "independently initialized and trained 3-visit LVMI-02 tied v1_causal_iit model root (seeds 101..112)",
            "alpha": "0.05",
            "scientific_min_effect": "0.15",
            "target_effect": target_eff,
            "measurement_resolution": "1/32",
            "sham_quantile": "0.95",
            "sham_confidence": "0.95",
            "planned_comparisons": 6,
            "confirm_units_planned": 64,
            "pilot_from_development_only": True,
            "heldout_sealed": False,
            "units_independent": True,
            "pilot": pilot,
            "confirmation_plan_status": "hypothetical planning input only; exposed development unified pilot (n=12 < 59 sham-calibration minimum); no sealed confirmation cohort created or authorized",
            "sham_source": "4 exact integer L2^2-matched coordinate derangement shams of cyborg_cal_24d_io per independent development root at sigma=32",
            "selection_exposure": "Frozen #428 FSM/MLP and fit-only gate thresholds tau_v2/tau_v3 calibrated strictly on LVMI-02 transport_fit [10..17]; unlabeled per-root 24D I/O calibrated on 16 disjoint TRANSPORT_FIT_OPS prefixes; evaluated once on exposed LVMI-02 development seeds [101..112].",
        }
        pilot_p = preflight_dir / f"{cid}_pilot.json"
        report_p = preflight_dir / f"{cid}_report_v2.json"
        log_p = preflight_dir / f"{cid}.log"
        io24.write_json_lf(pilot_p, spec)
        proc = subprocess.run(
            [sys.executable, str(PLANNER_PATH), "--pilot", str(pilot_p), "--out", str(report_p), "--report", "--strict"],
            capture_output=True, text=True,
        )
        log_p.write_bytes((proc.stdout + proc.stderr).replace("\r\n", "\n").encode("utf-8"))
        if proc.returncode not in (0, 2) or not report_p.exists():
            raise RuntimeError(f"EvalMath planner failed for {cid}: rc={proc.returncode} stderr={proc.stderr}")
        rep = json.loads(report_p.read_text(encoding="utf-8"))
        io24.write_json_lf(report_p, rep)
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
        "schema": "RAM-CYBORG-BLC-01/EvalMath-receipt/v1",
        "planner_commit": PINNED_EVALMATH_COMMIT,
        "planner_sha256": actual_sha,
        "input_eval_sha256": hashlib.sha256(eval_path.read_bytes()).hexdigest(),
        "cli_flags": ["--report", "--strict"],
        "results": results,
        "overall_strict_exit_code": 2 if any(v["strict_exit_code"] != 0 for v in results.values()) else 0,
    }
    io24.write_json_lf(preflight_dir / "receipt.json", receipt)
    return receipt


def analyze_all(eval_path: Path, out_analysis: Path, preflight_dir: Path) -> dict[str, Any]:
    data = json.loads(eval_path.read_text(encoding="utf-8"))
    reg = json.loads((HERE / "REGISTRATION.json").read_text(encoding="utf-8"))
    sigmas = list(data["noise_sigmas"])
    all_roots = data["roots"]

    cohorts_summary: dict[str, Any] = {}
    for cid in ("tied_v1_causal_iit", "untied_v1_causal_iit", "tied_task_only"):
        c_roots = [r for r in all_roots if r["cohort"] == cid]
        cohorts_summary[cid] = {
            "n_roots": len(c_roots),
            "visit2_full_24d": _summarize_cohort_visit(c_roots, "visit2_full_24d", sigmas),
            "visit3_full_24d": _summarize_cohort_visit(c_roots, "visit3_full_24d", sigmas),
        }

    # Primary 6-test Holm-Bonferroni family on tied_v1_causal_iit at sigma=32
    prim_v2_s32 = cohorts_summary["tied_v1_causal_iit"]["visit2_full_24d"]["by_sigma"]["32"]
    prim_v3_s32 = cohorts_summary["tied_v1_causal_iit"]["visit3_full_24d"]["by_sigma"]["32"]
    raw_p = {
        "H1_v2_cal24d_gt_intact_noisy": prim_v2_s32["paired_contrasts"]["cal24d_minus_intact"]["sign_test"]["p_one_sided"],
        "H2_v3_cal24d_gt_intact_noisy": prim_v3_s32["paired_contrasts"]["cal24d_minus_intact"]["sign_test"]["p_one_sided"],
        "H3_v2_cal24d_gt_tiny_mlp_h16": prim_v2_s32["paired_contrasts"]["cal24d_minus_mlp16"]["sign_test"]["p_one_sided"],
        "H4_v3_cal24d_gt_tiny_mlp_h16": prim_v3_s32["paired_contrasts"]["cal24d_minus_mlp16"]["sign_test"]["p_one_sided"],
        "H5_v2_cal24d_gt_max_wrong_and_sham": prim_v2_s32["paired_contrasts"]["cal24d_minus_max_wrong_and_sham"]["sign_test"]["p_one_sided"],
        "H6_v3_cal24d_gt_max_wrong_and_sham": prim_v3_s32["paired_contrasts"]["cal24d_minus_max_wrong_and_sham"]["sign_test"]["p_one_sided"],
    }
    holm_p = holm_adjust(raw_p)

    # Run pinned EvalMath preflight on primary tied_v1_causal_iit roots
    primary_roots = [r for r in all_roots if r["cohort"] == "tied_v1_causal_iit"]
    evalmath_receipt = _run_evalmath_suite(primary_roots, preflight_dir, eval_path)

    # Evaluate frozen gates G1..G6 cleanly with zero post-readout retuning
    g = reg["gates"]
    prim_v2_s0 = cohorts_summary["tied_v1_causal_iit"]["visit2_full_24d"]["by_sigma"]["0"]
    prim_v3_s0 = cohorts_summary["tied_v1_causal_iit"]["visit3_full_24d"]["by_sigma"]["0"]

    g1_v2_gain = prim_v2_s32["paired_contrasts"]["cal24d_minus_intact"]["bootstrap"]["mean"] * 100.0
    g1_v3_gain = prim_v3_s32["paired_contrasts"]["cal24d_minus_intact"]["bootstrap"]["mean"] * 100.0
    g1_v2_rst = prim_v2_s32["arms"]["cyborg_cal_24d_io"]["rst_sim"]["mean"]
    g1_v3_rst = prim_v3_s32["arms"]["cyborg_cal_24d_io"]["rst_sim"]["mean"]
    g1_pass = (
        g1_v2_gain >= g["G1_min_repair_gain_pp"]
        and g1_v3_gain >= g["G1_min_repair_gain_pp"]
        and holm_p["H1_v2_cal24d_gt_intact_noisy"] < 0.05
        and holm_p["H2_v3_cal24d_gt_intact_noisy"] < 0.05
        and g1_v2_rst >= g["G1_min_rst_sim"]
        and g1_v3_rst >= g["G1_min_rst_sim"]
    )

    g2_v2_gain = prim_v2_s32["paired_contrasts"]["cal24d_minus_mlp16"]["bootstrap"]["mean"] * 100.0
    g2_v3_gain = prim_v3_s32["paired_contrasts"]["cal24d_minus_mlp16"]["bootstrap"]["mean"] * 100.0
    g2_pass = (
        g2_v2_gain >= g["G2_min_gain_over_mlp_pp"]
        and g2_v3_gain >= g["G2_min_gain_over_mlp_pp"]
        and holm_p["H3_v2_cal24d_gt_tiny_mlp_h16"] < 0.05
        and holm_p["H4_v3_cal24d_gt_tiny_mlp_h16"] < 0.05
    )

    g3_v2_gain = prim_v2_s32["paired_contrasts"]["cal24d_minus_max_wrong_and_sham"]["bootstrap"]["mean"] * 100.0
    g3_v3_gain = prim_v3_s32["paired_contrasts"]["cal24d_minus_max_wrong_and_sham"]["bootstrap"]["mean"] * 100.0
    g3_shams_exact = (
        all(cohorts_summary["tied_v1_causal_iit"]["visit2_full_24d"]["by_sigma"][str(s)]["all_sham_doses_exactly_matched"] for s in sigmas)
        and all(cohorts_summary["tied_v1_causal_iit"]["visit3_full_24d"]["by_sigma"][str(s)]["all_sham_doses_exactly_matched"] for s in sigmas)
    )
    g3_pass = (
        g3_v2_gain >= g["G3_min_gain_over_wrong_and_sham_pp"]
        and g3_v3_gain >= g["G3_min_gain_over_wrong_and_sham_pp"]
        and holm_p["H5_v2_cal24d_gt_max_wrong_and_sham"] < 0.05
        and holm_p["H6_v3_cal24d_gt_max_wrong_and_sham"] < 0.05
        and g3_shams_exact
    )

    g4_v2_c2w = prim_v2_s0["arms"]["vc_gated_cyborg"]["clean_to_wrong_mean"]
    g4_v3_c2w = prim_v3_s0["arms"]["vc_gated_cyborg"]["clean_to_wrong_mean"]
    g4_v2_inv0 = prim_v2_s0["arms"]["vc_gated_cyborg"]["invocation_rate_mean"]
    g4_v3_inv0 = prim_v3_s0["arms"]["vc_gated_cyborg"]["invocation_rate_mean"]
    g4_v2_gain32 = prim_v2_s32["paired_contrasts"]["gated_minus_intact"]["bootstrap"]["mean"] * 100.0
    g4_v3_gain32 = prim_v3_s32["paired_contrasts"]["gated_minus_intact"]["bootstrap"]["mean"] * 100.0
    g4_v2_rho = cohorts_summary["tied_v1_causal_iit"]["visit2_full_24d"]["spearman_v_exc_vs_repair_gain"]["mean_per_root_rho"]
    g4_v3_rho = cohorts_summary["tied_v1_causal_iit"]["visit3_full_24d"]["spearman_v_exc_vs_repair_gain"]["mean_per_root_rho"]
    g4_pass = (
        g4_v2_c2w <= g["G4_max_clean_c2w"]
        and g4_v3_c2w <= g["G4_max_clean_c2w"]
        and g4_v2_inv0 <= g["G4_max_clean_invocation_rate"]
        and g4_v3_inv0 <= g["G4_max_clean_invocation_rate"]
        and g4_v2_gain32 >= g["G4_min_gated_v2_gain_sigma32_pp"]
        and g4_v3_gain32 >= g["G4_min_gated_v3_gain_sigma32_pp"]
        and g4_v2_rho >= g["G4_min_spearman_rho"]
        and g4_v3_rho >= g["G4_min_spearman_rho"]
    )

    bench = data.get("cpu_breakeven_benchmark")
    if bench is not None:
        v2_b = bench["visit2_e2e_with_v3_and_head"]["cyborg_cal_24d_io"]
        v3_b = bench["visit3_e2e_with_head"]["cyborg_cal_24d_io"]
        g5_pass = (
            v2_b["horizons"]["Q_1"]["speedup"] < 1.0
            and v3_b["horizons"]["Q_1"]["speedup"] < 1.0
            and v2_b["horizons"]["Q_1000"]["speedup"] >= g["G5_min_amortized_q1000_speedup"]
            and v3_b["horizons"]["Q_1000"]["speedup"] >= g["G5_min_amortized_q1000_speedup"]
            and v2_b["breakeven_Q_star"] is not None
            and v3_b["breakeven_Q_star"] is not None
        )
        g5_detail = {
            "v2_Q1_speedup": v2_b["horizons"]["Q_1"]["speedup"],
            "v2_Q1000_speedup": v2_b["horizons"]["Q_1000"]["speedup"],
            "v2_Q_star": v2_b["breakeven_Q_star"],
            "v3_Q1_speedup": v3_b["horizons"]["Q_1"]["speedup"],
            "v3_Q1000_speedup": v3_b["horizons"]["Q_1000"]["speedup"],
            "v3_Q_star": v3_b["breakeven_Q_star"],
        }
    else:
        g5_pass = False
        g5_detail = {"skipped": True}

    g6_pass = (
        evalmath_receipt["planner_sha256"] == PINNED_EVALMATH_SHA256
        and evalmath_receipt["overall_strict_exit_code"] == 2
        and all(v["confirmation_authorized"] is False for v in evalmath_receipt["results"].values())
    )

    gate_scorecard = {
        "G1_ram_support_mismatch_repair": {
            "pass": g1_pass,
            "v2_gain_pp": round(g1_v2_gain, 3),
            "v3_gain_pp": round(g1_v3_gain, 3),
            "v2_rst_sim": round(g1_v2_rst, 4),
            "v3_rst_sim": round(g1_v3_rst, 4),
            "holm_p_H1": holm_p["H1_v2_cal24d_gt_intact_noisy"],
            "holm_p_H2": holm_p["H2_v3_cal24d_gt_intact_noisy"],
        },
        "G2_discrete_beats_continuous_mlp": {
            "pass": g2_pass,
            "v2_gain_pp": round(g2_v2_gain, 3),
            "v3_gain_pp": round(g2_v3_gain, 3),
            "holm_p_H3": holm_p["H3_v2_cal24d_gt_tiny_mlp_h16"],
            "holm_p_H4": holm_p["H4_v3_cal24d_gt_tiny_mlp_h16"],
        },
        "G3_algorithmic_necessity_and_exact_shams": {
            "pass": g3_pass,
            "v2_gain_pp": round(g3_v2_gain, 3),
            "v3_gain_pp": round(g3_v3_gain, 3),
            "all_shams_exact_l2_sq": g3_shams_exact,
            "holm_p_H5": holm_p["H5_v2_cal24d_gt_max_wrong_and_sham"],
            "holm_p_H6": holm_p["H6_v3_cal24d_gt_max_wrong_and_sham"],
        },
        "G4_blc15_gold_free_gate_and_clean_safety": {
            "pass": g4_pass,
            "v2_sigma0_c2w": round(g4_v2_c2w, 4),
            "v3_sigma0_c2w": round(g4_v3_c2w, 4),
            "v2_sigma0_inv_rate": round(g4_v2_inv0, 4),
            "v3_sigma0_inv_rate": round(g4_v3_inv0, 4),
            "v2_sigma32_gated_gain_pp": round(g4_v2_gain32, 3),
            "v3_sigma32_gated_gain_pp": round(g4_v3_gain32, 3),
            "v2_mean_spearman_rho": round(g4_v2_rho, 4),
            "v3_mean_spearman_rho": round(g4_v3_rho, 4),
        },
        "G5_blc15_cold_vs_amortized_breakeven": {
            "pass": g5_pass,
            **g5_detail,
        },
        "G6_evalmath_strict_integrity": {
            "pass": g6_pass,
            "overall_strict_exit_code": evalmath_receipt["overall_strict_exit_code"],
            "n_contrasts": len(evalmath_receipt["results"]),
        },
    }

    analysis = {
        "schema": "RAM-CYBORG-BLC-01/analysis/v1",
        "evidence_status": data["evidence_status"],
        "heldout_sealed": False,
        "confirmation_authorized": False,
        "primary_stress_sigma": 32,
        "holm_family_sigma32": {
            "raw_one_sided_p": raw_p,
            "holm_adjusted_p": holm_p,
        },
        "gate_scorecard": gate_scorecard,
        "n_gates_passed": sum(1 for v in gate_scorecard.values() if v["pass"]),
        "n_gates_total": len(gate_scorecard),
        "cohorts": cohorts_summary,
        "cpu_breakeven_benchmark": bench,
        "evalmath_preflight": evalmath_receipt,
    }
    io24.write_json_lf(out_analysis, analysis)
    return analysis


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-json", type=Path, default=HERE / "results" / "development_evaluation.json")
    parser.add_argument("--out-analysis", type=Path, default=HERE / "results" / "ANALYSIS.json")
    parser.add_argument("--preflight-dir", type=Path, default=HERE / "results" / "preflight")
    args = parser.parse_args()
    an = analyze_all(args.eval_json, args.out_analysis, args.preflight_dir)
    print(json.dumps({
        "n_gates_passed": an["n_gates_passed"],
        "n_gates_total": an["n_gates_total"],
        "gate_scorecard": an["gate_scorecard"],
        "evalmath_overall_strict_exit_code": an["evalmath_preflight"]["overall_strict_exit_code"],
    }, indent=2))
    return int(an["evalmath_preflight"]["overall_strict_exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
