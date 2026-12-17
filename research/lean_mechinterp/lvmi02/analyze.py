"""Root-level statistical analysis, gate audit, and diagnostic synthesis for LVMI02.

Independent statistical unit = independently trained model root (seed) within an
architecture. Repeated counterfactual pairs and continuations within a root never
increase the independent root count.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import statistics
from typing import Any

from model import write_json

HERE = Path(__file__).resolve().parent


def _exact_sign_test_one_sided(diffs: list[float]) -> dict[str, Any]:
    """Exact one-sided sign test (H1: median > 0), dropping zero ties per standard sign test."""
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


def _root_bootstrap_ci(values: list[float], n_boot: int = 10000, seed: int = 20261217) -> dict[str, Any]:
    """Nonparametric root-level percentile bootstrap 95% CI (10,000 resamples)."""
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(n_boot):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[int(0.975 * n_boot)]
    return {
        "n_roots": n,
        "mean": sum(values) / n,
        "median": statistics.median(values),
        "stdev": statistics.stdev(values) if n >= 2 else 0.0,
        "min": min(values),
        "max": max(values),
        "ci95_low": lo,
        "ci95_high": hi,
        "n_boot": n_boot,
    }


def _holm_adjust(p_values: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni step-down adjustment across the registered comparison family."""
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank, (name, p) in enumerate(items):
        val = min(1.0, (m - rank) * p)
        running_max = max(running_max, val)
        adjusted[name] = running_max
    return adjusted


def _summarize_architecture(roots: list[dict[str, Any]], split_roots: list[dict[str, Any]],
                            preflight_arch: dict[str, Any] | None) -> dict[str, Any]:
    roots = sorted(roots, key=lambda r: r["seed"])
    split_roots = sorted(split_roots, key=lambda r: r["seed"])
    n = len(roots)

    def mean_of(fn) -> float:
        return sum(fn(r) for r in roots) / n

    # Per-root core metrics
    raw_rev = [r["evaluation"]["arms"]["raw_shift"]["rev_sim_rate"] for r in roots]
    trans_rev = [r["evaluation"]["arms"]["transported_shift_int"]["rev_sim_rate"] for r in roots]
    trans_float_rev = [r["evaluation"]["arms"]["transported_shift_float"]["rev_sim_rate"] for r in roots]
    trans_q_rev = [r["evaluation"]["arms"]["transported_query_only_8d"]["rev_sim_rate"] for r in roots]
    max_sham_rev = [max(s["rev_sim_rate"] for s in r["evaluation"]["arms"]["shuffled_map_shams"]) for r in roots]
    mean_sham_rev = [sum(s["rev_sim_rate"] for s in r["evaluation"]["arms"]["shuffled_map_shams"]) / 4.0 for r in roots]
    rand_raw_rev = [r["evaluation"]["arms"]["random_write_raw_matched"]["rev_sim_rate"] for r in roots]
    rand_trans_rev = [r["evaluation"]["arms"]["random_write_transport_matched"]["rev_sim_rate"] for r in roots]
    bundle_v2_rev = [r["evaluation"]["arms"]["upstream_bundle_v2_donor"]["rev_sim_rate"] for r in roots]
    bundle_v2_same_rev = [r["evaluation"]["arms"]["upstream_bundle_v2_same_state"]["rev_sim_rate"] for r in roots]
    bundle_v1_rev = [r["evaluation"]["arms"]["upstream_bundle_v1_donor"]["rev_sim_rate"] for r in roots]
    v1_pos_rev = [r["evaluation"]["same_visit_v1_positive_control"]["rev_sim_rate"] for r in roots]
    clean_overall = [r["evaluation"]["clean_baseline"]["overall_acc"] for r in roots]
    clean_rev_sim = [r["evaluation"]["clean_baseline"]["rev_sim_rate"] for r in roots]
    clean_eligible_frac = [r["evaluation"]["clean_baseline"]["eligible_fraction"] for r in roots]

    trans_minus_raw = [t - x for t, x in zip(trans_rev, raw_rev)]
    trans_minus_max_sham = [t - s for t, s in zip(trans_rev, max_sham_rev)]
    bundle_v2_minus_trans = [b - t for b, t in zip(bundle_v2_rev, trans_rev)]
    bundle_v2_minus_raw = [b - x for b, x in zip(bundle_v2_rev, raw_rev)]

    # Eligible-only conditional rates (retaining all roots; reporting count of roots with >=1 eligible recipient)
    elig_raw = [r["evaluation"]["arms"]["raw_shift"]["rev_sim_eligible_rate"] for r in roots if r["evaluation"]["arms"]["raw_shift"]["rev_sim_eligible_rate"] is not None]
    elig_trans = [r["evaluation"]["arms"]["transported_shift_int"]["rev_sim_eligible_rate"] for r in roots if r["evaluation"]["arms"]["transported_shift_int"]["rev_sim_eligible_rate"] is not None]
    elig_bundle_v2 = [r["evaluation"]["arms"]["upstream_bundle_v2_donor"]["rev_sim_eligible_rate"] for r in roots if r["evaluation"]["arms"]["upstream_bundle_v2_donor"]["rev_sim_eligible_rate"] is not None]

    # Reset & clean-to-wrong corruption metrics
    trans_rst_sim = [r["evaluation"]["arms"]["transported_shift_int"]["rst_sim_rate"] for r in roots]
    trans_rst_corrupt = [r["evaluation"]["arms"]["transported_shift_int"]["reset_clean_to_wrong_rate"] for r in roots]
    raw_rst_sim = [r["evaluation"]["arms"]["raw_shift"]["rst_sim_rate"] for r in roots]
    raw_rst_corrupt = [r["evaluation"]["arms"]["raw_shift"]["reset_clean_to_wrong_rate"] for r in roots]
    trans_same_corrupt = [r["evaluation"]["arms"]["transported_shift_same_state"]["same_state_rev_clean_to_wrong_rate"] for r in roots]
    bundle_v2_same_corrupt = [r["evaluation"]["arms"]["upstream_bundle_v2_same_state"]["same_state_rev_clean_to_wrong_rate"] for r in roots]
    bundle_v2_rst_sim = [r["evaluation"]["arms"]["upstream_bundle_v2_donor"]["rst_sim_rate"] for r in roots]
    bundle_v2_rst_corrupt = [r["evaluation"]["arms"]["upstream_bundle_v2_donor"]["reset_clean_to_wrong_rate"] for r in roots]

    # Delivery integrity & physical doses (kept strictly separate for narrow vs upstream bundle!)
    raw_delivery = [r["evaluation"]["arms"]["raw_shift"]["nonzero_delivery_rate"] for r in roots]
    trans_delivery = [r["evaluation"]["arms"]["transported_shift_int"]["nonzero_delivery_rate"] for r in roots]

    dose_summary = {
        "raw_shift_mean_l2": mean_of(lambda r: r["evaluation"]["arms"]["raw_shift"]["mean_delta_l2"]),
        "raw_shift_mean_rel_dose": mean_of(lambda r: r["evaluation"]["arms"]["raw_shift"]["mean_relative_dose"]),
        "transported_shift_mean_l2": mean_of(lambda r: r["evaluation"]["arms"]["transported_shift_int"]["mean_delta_l2"]),
        "transported_shift_mean_rel_dose": mean_of(lambda r: r["evaluation"]["arms"]["transported_shift_int"]["mean_relative_dose"]),
        "shuffled_sham0_mean_l2": mean_of(lambda r: r["evaluation"]["arms"]["shuffled_map_shams"][0]["mean_delta_l2"]),
        "all_sham_doses_exactly_matched": all(r["evaluation"]["arms"]["all_sham_doses_exactly_matched"] for r in roots),
        "upstream_bundle_v2_mean_l2_SEPARATE_NOT_DOSE_MATCHED": mean_of(lambda r: r["evaluation"]["arms"]["upstream_bundle_v2_donor"]["mean_delta_l2"]),
        "upstream_bundle_v2_mean_rel_dose_SEPARATE": mean_of(lambda r: r["evaluation"]["arms"]["upstream_bundle_v2_donor"]["mean_relative_dose"]),
        "upstream_bundle_v1_mean_l2_SEPARATE_NOT_DOSE_MATCHED": mean_of(lambda r: r["evaluation"]["arms"]["upstream_bundle_v1_donor"]["mean_delta_l2"]),
        "mean_v2_base_state_radius": mean_of(lambda r: r["evaluation"]["arms"]["raw_shift"]["mean_base_radius"]),
    }

    # Upstream bundle component ablations
    abl_keys = list(roots[0]["evaluation"]["arms"]["upstream_bundle_v2_ablations"].keys())
    ablation_summary = {}
    for ak in abl_keys:
        ablation_summary[ak] = {
            "mean_rev_sim": mean_of(lambda r, k=ak: r["evaluation"]["arms"]["upstream_bundle_v2_ablations"][k]["rev_sim_rate"]),
            "mean_rst_sim": mean_of(lambda r, k=ak: r["evaluation"]["arms"]["upstream_bundle_v2_ablations"][k]["rst_sim_rate"]),
            "mean_delta_l2": mean_of(lambda r, k=ak: r["evaluation"]["arms"]["upstream_bundle_v2_ablations"][k]["mean_delta_l2"]),
            "mean_rel_dose": mean_of(lambda r, k=ak: r["evaluation"]["arms"]["upstream_bundle_v2_ablations"][k]["mean_relative_dose"]),
        }

    # Float-to-integer transport bridge mismatch summary
    bridge = {
        "total_coord_mismatches": sum(r["evaluation"]["transport_bridge_audit"]["coord_mismatches"] for r in roots),
        "total_coords": sum(r["evaluation"]["transport_bridge_audit"]["total_coords"] for r in roots),
        "max_coord_abs_diff": max(r["evaluation"]["transport_bridge_audit"]["max_coord_abs_diff_integer"] for r in roots),
        "total_pred_mismatches": sum(r["evaluation"]["transport_bridge_audit"]["pred_mismatches"] for r in roots),
        "total_op_checks": sum(r["evaluation"]["transport_bridge_audit"]["total_op_checks"] for r in roots),
        "mean_rev_sim_int_minus_float": mean_of(lambda r: r["evaluation"]["transport_bridge_audit"]["rev_sim_int_minus_float"]),
    }

    # Before-vs-after commutation audit
    comm_summary = {}
    for arm_name in ("transported_int", "raw_shift", "sham_0"):
        comm_summary[arm_name] = {
            "mean_pred_agreement": mean_of(lambda r, a=arm_name: r["evaluation"]["commutation_audit"][a]["pred_agreement_rate"]),
            "mean_both_oracle_correct": mean_of(lambda r, a=arm_name: r["evaluation"]["commutation_audit"][a]["both_oracle_correct_rate"]),
            "mean_rev_sim_agreement": mean_of(lambda r, a=arm_name: r["evaluation"]["commutation_audit"][a]["rev_sim_agreement_rate"]),
            "mean_rev_sim_both_correct": mean_of(lambda r, a=arm_name: r["evaluation"]["commutation_audit"][a]["rev_sim_both_oracle_correct_rate"]),
            "mean_scaled_logit_l1_gap": mean_of(lambda r, a=arm_name: r["evaluation"]["commutation_audit"][a]["mean_scaled_logit_l1_gap"]),
        }

    # Observational linear probe (segregated as non-causal)
    probe_summary = {
        "evidence_class": "observational_only_not_causal",
        "mean_v1_query_2d_loo": mean_of(lambda r: r["evaluation"]["observational_linear_probe"]["v1_query_subspace_2d_loo_acc"]),
        "mean_v1_query_8d_loo": mean_of(lambda r: r["evaluation"]["observational_linear_probe"]["v1_query_full_8d_loo_acc"]),
        "mean_v2_query_2d_loo": mean_of(lambda r: r["evaluation"]["observational_linear_probe"]["v2_query_subspace_2d_loo_acc"]),
        "mean_v2_query_8d_loo": mean_of(lambda r: r["evaluation"]["observational_linear_probe"]["v2_query_full_8d_loo_acc"]),
        "mean_v2_bundle_24d_loo": mean_of(lambda r: r["evaluation"]["observational_linear_probe"]["v2_upstream_bundle_24d_loo_acc"]),
    }

    # Clean-vs-intervention split comparator (task_only on same seeds)
    task_only_summary = {
        "n_roots": len(split_roots),
        "mean_clean_overall_acc": sum(r["evaluation"]["clean_baseline"]["overall_acc"] for r in split_roots) / len(split_roots),
        "mean_clean_rev_sim": sum(r["evaluation"]["clean_baseline"]["rev_sim_rate"] for r in split_roots) / len(split_roots),
        "mean_v1_pos_ctrl_rev_sim": sum(r["evaluation"]["same_visit_v1_positive_control"]["rev_sim_rate"] for r in split_roots) / len(split_roots),
        "mean_v2_raw_rev_sim": sum(r["evaluation"]["arms"]["raw_shift"]["rev_sim_rate"] for r in split_roots) / len(split_roots),
        "mean_v2_bundle_v2_rev_sim": sum(r["evaluation"]["arms"]["upstream_bundle_v2_donor"]["rev_sim_rate"] for r in split_roots) / len(split_roots),
    }

    per_root_table = []
    for r in roots:
        ev = r["evaluation"]
        t_r = ev["arms"]["transported_shift_int"]["rev_sim_rate"]
        raw_r = ev["arms"]["raw_shift"]["rev_sim_rate"]
        s_max = max(s["rev_sim_rate"] for s in ev["arms"]["shuffled_map_shams"])
        per_root_table.append({
            "seed": r["seed"],
            "clean_overall": ev["clean_baseline"]["overall_acc"],
            "clean_eligible_frac": ev["clean_baseline"]["eligible_fraction"],
            "v1_pos_rev_sim": ev["same_visit_v1_positive_control"]["rev_sim_rate"],
            "raw_rev_sim": raw_r,
            "trans_int_rev_sim": t_r,
            "trans_float_rev_sim": ev["arms"]["transported_shift_float"]["rev_sim_rate"],
            "trans_query8d_rev_sim": ev["arms"]["transported_query_only_8d"]["rev_sim_rate"],
            "max_sham_rev_sim": s_max,
            "rand_trans_rev_sim": ev["arms"]["random_write_transport_matched"]["rev_sim_rate"],
            "bundle_v2_rev_sim": ev["arms"]["upstream_bundle_v2_donor"]["rev_sim_rate"],
            "bundle_v1_rev_sim": ev["arms"]["upstream_bundle_v1_donor"]["rev_sim_rate"],
            "trans_minus_raw": t_r - raw_r,
            "trans_minus_max_sham": t_r - s_max,
            "trans_rst_sim": ev["arms"]["transported_shift_int"]["rst_sim_rate"],
            "trans_rst_corrupt": ev["arms"]["transported_shift_int"]["reset_clean_to_wrong_rate"],
            "trans_same_corrupt": ev["arms"]["transported_shift_same_state"]["same_state_rev_clean_to_wrong_rate"],
            "trans_exact_recovery": ev["arms"]["transported_shift_int"]["exact_recovery_sim_rate"],
            "raw_exact_recovery": ev["arms"]["raw_shift"]["exact_recovery_sim_rate"],
            "trans_nonzero_delivery": ev["arms"]["transported_shift_int"]["nonzero_delivery_rate"],
        })

    return {
        "n_roots": n,
        "parameter_count": roots[0]["training_summary"]["parameter_count"],
        "learning_rate": roots[0]["training_summary"]["learning_rate"],
        "iit_weight": roots[0]["training_summary"]["iit_weight"],
        "all_execution_parity_exact": all(r["training_summary"]["parity_exact_equality"] for r in roots),
        "failed_clean_fit_roots": [r["seed"] for r in roots if r["evaluation"]["clean_baseline"]["overall_acc"] < 0.90],
        "failed_v1_pos_ctrl_roots": [r["seed"] for r in roots if r["evaluation"]["same_visit_v1_positive_control"]["rev_sim_rate"] < 0.80],
        "failed_delivery_roots": [r["seed"] for r in roots if r["evaluation"]["arms"]["transported_shift_int"]["nonzero_delivery_rate"] < 0.95],
        "means": {
            "clean_overall_acc": _root_bootstrap_ci(clean_overall),
            "clean_rev_sim": _root_bootstrap_ci(clean_rev_sim),
            "clean_eligible_frac": _root_bootstrap_ci(clean_eligible_frac),
            "v1_pos_ctrl_rev_sim": _root_bootstrap_ci(v1_pos_rev),
            "raw_shift_rev_sim": _root_bootstrap_ci(raw_rev),
            "transported_int_rev_sim": _root_bootstrap_ci(trans_rev),
            "transported_float_rev_sim": _root_bootstrap_ci(trans_float_rev),
            "transported_query8d_rev_sim": _root_bootstrap_ci(trans_q_rev),
            "max_shuffled_sham_rev_sim": _root_bootstrap_ci(max_sham_rev),
            "mean_shuffled_sham_rev_sim": _root_bootstrap_ci(mean_sham_rev),
            "random_write_raw_matched_rev_sim": _root_bootstrap_ci(rand_raw_rev),
            "random_write_transport_matched_rev_sim": _root_bootstrap_ci(rand_trans_rev),
            "upstream_bundle_v2_rev_sim": _root_bootstrap_ci(bundle_v2_rev),
            "upstream_bundle_v2_same_state_rev_sim": _root_bootstrap_ci(bundle_v2_same_rev),
            "upstream_bundle_v1_rev_sim": _root_bootstrap_ci(bundle_v1_rev),
            "transported_rst_sim": _root_bootstrap_ci(trans_rst_sim),
            "transported_rst_clean_to_wrong": _root_bootstrap_ci(trans_rst_corrupt),
            "raw_rst_sim": _root_bootstrap_ci(raw_rst_sim),
            "raw_rst_clean_to_wrong": _root_bootstrap_ci(raw_rst_corrupt),
            "transported_same_state_clean_to_wrong": _root_bootstrap_ci(trans_same_corrupt),
            "bundle_v2_rst_sim": _root_bootstrap_ci(bundle_v2_rst_sim),
            "bundle_v2_rst_clean_to_wrong": _root_bootstrap_ci(bundle_v2_rst_corrupt),
            "bundle_v2_same_state_clean_to_wrong": _root_bootstrap_ci(bundle_v2_same_corrupt),
            "raw_nonzero_delivery": _root_bootstrap_ci(raw_delivery),
            "transported_nonzero_delivery": _root_bootstrap_ci(trans_delivery),
        },
        "eligible_only_conditional": {
            "n_roots_with_eligible": len(elig_raw),
            "raw_mean": sum(elig_raw) / len(elig_raw) if elig_raw else None,
            "transported_mean": sum(elig_trans) / len(elig_trans) if elig_trans else None,
            "upstream_bundle_v2_mean": sum(elig_bundle_v2) / len(elig_bundle_v2) if elig_bundle_v2 else None,
        },
        "contrasts": {
            "transported_minus_raw": {
                **_root_bootstrap_ci(trans_minus_raw),
                "sign_test": _exact_sign_test_one_sided(trans_minus_raw),
            },
            "transported_minus_max_sham": {
                **_root_bootstrap_ci(trans_minus_max_sham),
                "sign_test": _exact_sign_test_one_sided(trans_minus_max_sham),
            },
            "upstream_bundle_v2_minus_transported": {
                **_root_bootstrap_ci(bundle_v2_minus_trans),
                "sign_test": _exact_sign_test_one_sided(bundle_v2_minus_trans),
            },
            "upstream_bundle_v2_minus_raw": {
                **_root_bootstrap_ci(bundle_v2_minus_raw),
                "sign_test": _exact_sign_test_one_sided(bundle_v2_minus_raw),
            },
        },
        "dose_summary": dose_summary,
        "upstream_bundle_ablations": ablation_summary,
        "transport_bridge_audit": bridge,
        "commutation_audit": comm_summary,
        "observational_linear_probe": probe_summary,
        "task_only_split_control": task_only_summary,
        "evalmath_preflight": preflight_arch,
        "per_root": per_root_table,
    }


def _evaluate_gates(arch_summary: dict[str, Any], holm_p_raw: float, holm_p_sham: float) -> dict[str, Any]:
    c_raw = arch_summary["contrasts"]["transported_minus_raw"]
    c_sham = arch_summary["contrasts"]["transported_minus_max_sham"]
    m = arch_summary["means"]

    g1 = (c_raw["mean"] > 0.15) and (c_raw["ci95_low"] > 0.0) and (holm_p_raw < 0.05)
    g2 = (c_sham["mean"] > 0.15) and (holm_p_sham < 0.05)
    g3 = (m["transported_rst_sim"]["mean"] >= 0.90) and (m["transported_rst_clean_to_wrong"]["mean"] <= 0.05)
    g4 = (m["clean_overall_acc"]["mean"] >= 0.90) and (m["transported_same_state_clean_to_wrong"]["mean"] <= 0.05)
    g5 = m["v1_pos_ctrl_rev_sim"]["mean"] >= 0.80
    g6 = m["transported_nonzero_delivery"]["mean"] >= 0.95
    em = arch_summary.get("evalmath_preflight") or {}
    g7_ready = em.get("statistical_gate") == "READY_FOR_REVIEW"

    # Interpretive classification strictly matching REGISTRATION.json & prompt rules
    raw_works = (m["raw_shift_rev_sim"]["mean"] >= 0.70) and (m["raw_rst_sim"]["mean"] >= 0.90)
    trans_positive = g1 and g2 and g3 and g4 and g5 and g6
    bundle_works = (
        m["upstream_bundle_v2_rev_sim"]["mean"] >= 0.70
        and m["bundle_v2_rst_sim"]["mean"] >= 0.90
        and m["bundle_v2_same_state_clean_to_wrong"]["mean"] <= 0.05
    )

    if trans_positive and not raw_works:
        interp = "COORDINATE_CHANGE_SUPPORTED_BY_DEV_TRANSPORT (only transported works; raw fails)"
    elif raw_works and not trans_positive:
        interp = "COORDINATES_PERSIST_ACROSS_VISITS (raw shift already works; transport did not improve over raw)"
    elif raw_works and trans_positive:
        interp = "PARTIAL_COORDINATE_SHIFT_IMPROVED_BY_TRANSPORT (raw partially works and transport clears +15pp gate)"
    elif bundle_works and not raw_works and not trans_positive:
        interp = "NARROW_WRITE_OMITTED_RELEVANT_STATE (only upstream bundle works; not proof of overwrite)"
    else:
        interp = "UNRESOLVED_LOCALIZATION_RESULT (neither narrow write nor upstream bundle cleared criteria; not 'no algorithm')"

    gates = {
        "G1_primary_over_raw": {"passed": g1, "mean_diff": c_raw["mean"], "ci95_low": c_raw["ci95_low"], "holm_p": holm_p_raw},
        "G2_beat_shuffled_sham": {"passed": g2, "mean_diff": c_sham["mean"], "holm_p": holm_p_sham},
        "G3_reset_preservation": {"passed": g3, "rst_sim": m["transported_rst_sim"]["mean"], "rst_corrupt": m["transported_rst_clean_to_wrong"]["mean"]},
        "G4_clean_preservation": {"passed": g4, "clean_acc": m["clean_overall_acc"]["mean"], "same_state_corrupt": m["transported_same_state_clean_to_wrong"]["mean"]},
        "G5_v1_positive_control": {"passed": g5, "v1_pos_rev_sim": m["v1_pos_ctrl_rev_sim"]["mean"]},
        "G6_delivery_integrity": {"passed": g6, "nonzero_delivery": m["transported_nonzero_delivery"]["mean"]},
        "G7_evalmath_strict": {
            "statistical_gate": em.get("statistical_gate"),
            "verdict": em.get("verdict"),
            "next_action": em.get("next_action"),
            "strict_exit_code": em.get("strict_exit_code"),
            "reasons": em.get("reasons"),
            "confirmation_authorized": em.get("confirmation_authorized", False),
            "ready_for_confirmation": g7_ready,
        },
        "all_transport_positive_gates_G1_to_G6_passed": trans_positive,
        "failed_gates": [k for k, v in (
            ("G1_primary_over_raw", g1), ("G2_beat_shuffled_sham", g2),
            ("G3_reset_preservation", g3), ("G4_clean_preservation", g4),
            ("G5_v1_positive_control", g5), ("G6_delivery_integrity", g6),
        ) if not v] + (["G7_evalmath_strict_blocked"] if not g7_ready else []),
        "scientific_interpretation": interp,
    }
    return gates


def analyze(results_dir: Path) -> dict[str, Any]:
    dev_summary = json.loads((results_dir / "development_summary.json").read_text(encoding="utf-8"))
    extrap_summary = json.loads((results_dir / "extrapolation_2visit_summary.json").read_text(encoding="utf-8"))
    preflight_path = results_dir / "preflight" / "receipt.json"
    preflight_receipt = json.loads(preflight_path.read_text(encoding="utf-8")) if preflight_path.exists() else None

    dev_roots = dev_summary["roots"]
    arch_out = {}
    for arch in ("tied", "untied"):
        main_r = [r for r in dev_roots if r["architecture"] == arch and r["treatment"] == "v1_causal_iit" and r["depth"] == 3]
        split_r = [r for r in dev_roots if r["architecture"] == arch and r["treatment"] == "task_only" and r["depth"] == 3]
        pf_arch = preflight_receipt["results"][arch] if preflight_receipt else None
        arch_out[arch] = _summarize_architecture(main_r, split_r, pf_arch)

    # 4-comparison Holm-Bonferroni family across tied & untied
    raw_p_family = {
        "tied_trans_vs_raw": arch_out["tied"]["contrasts"]["transported_minus_raw"]["sign_test"]["p_one_sided"],
        "untied_trans_vs_raw": arch_out["untied"]["contrasts"]["transported_minus_raw"]["sign_test"]["p_one_sided"],
        "tied_trans_vs_sham": arch_out["tied"]["contrasts"]["transported_minus_max_sham"]["sign_test"]["p_one_sided"],
        "untied_trans_vs_sham": arch_out["untied"]["contrasts"]["transported_minus_max_sham"]["sign_test"]["p_one_sided"],
    }
    holm_p = _holm_adjust(raw_p_family)
    for arch in ("tied", "untied"):
        arch_out[arch]["gates"] = _evaluate_gates(
            arch_out[arch],
            holm_p[f"{arch}_trans_vs_raw"],
            holm_p[f"{arch}_trans_vs_sham"],
        )

    # Separate 2-visit extrapolation diagnostic summary (never mixed into main 3-visit contrast!)
    ex_roots = sorted(extrap_summary["roots"], key=lambda r: r["seed"])
    extrap_out = {
        "note": "SEPARATE extrapolation diagnostic: 2-visit tied checkpoints evaluated at both 2 inference visits (in-distribution) and 3 inference visits (extrapolation). Never mixed into main 3-visit contrast.",
        "n_roots": len(ex_roots),
        "at_2_inference_visits_in_distribution": {
            "clean_overall_acc": _root_bootstrap_ci([r["evaluation_2visit"]["clean_overall_acc"] for r in ex_roots]),
            "clean_rev_sim": _root_bootstrap_ci([r["evaluation_2visit"]["clean_rev_sim_rate"] for r in ex_roots]),
            "v1_pos_ctrl_rev_sim": _root_bootstrap_ci([r["evaluation_2visit"]["v1_positive_control_rev_sim_rate"] for r in ex_roots]),
        },
        "at_3_inference_visits_extrapolation": {
            "clean_overall_acc": _root_bootstrap_ci([r["evaluation_3visit_extrapolation"]["clean_baseline"]["overall_acc"] for r in ex_roots]),
            "clean_rev_sim": _root_bootstrap_ci([r["evaluation_3visit_extrapolation"]["clean_baseline"]["rev_sim_rate"] for r in ex_roots]),
            "v1_pos_ctrl_rev_sim": _root_bootstrap_ci([r["evaluation_3visit_extrapolation"]["same_visit_v1_positive_control"]["rev_sim_rate"] for r in ex_roots]),
            "raw_shift_rev_sim": _root_bootstrap_ci([r["evaluation_3visit_extrapolation"]["arms"]["raw_shift"]["rev_sim_rate"] for r in ex_roots]),
            "transported_int_rev_sim": _root_bootstrap_ci([r["evaluation_3visit_extrapolation"]["arms"]["transported_shift_int"]["rev_sim_rate"] for r in ex_roots]),
            "max_sham_rev_sim": _root_bootstrap_ci([max(s["rev_sim_rate"] for s in r["evaluation_3visit_extrapolation"]["arms"]["shuffled_map_shams"]) for r in ex_roots]),
            "upstream_bundle_v2_rev_sim": _root_bootstrap_ci([r["evaluation_3visit_extrapolation"]["arms"]["upstream_bundle_v2_donor"]["rev_sim_rate"] for r in ex_roots]),
            "upstream_bundle_v1_rev_sim": _root_bootstrap_ci([r["evaluation_3visit_extrapolation"]["arms"]["upstream_bundle_v1_donor"]["rev_sim_rate"] for r in ex_roots]),
            "transported_rst_sim": _root_bootstrap_ci([r["evaluation_3visit_extrapolation"]["arms"]["transported_shift_int"]["rst_sim_rate"] for r in ex_roots]),
        },
        "per_root": [
            {
                "seed": r["seed"],
                "v2_clean_overall": r["evaluation_2visit"]["clean_overall_acc"],
                "v2_v1_pos_rev_sim": r["evaluation_2visit"]["v1_positive_control_rev_sim_rate"],
                "v3_extrap_clean_overall": r["evaluation_3visit_extrapolation"]["clean_baseline"]["overall_acc"],
                "v3_extrap_v1_pos_rev_sim": r["evaluation_3visit_extrapolation"]["same_visit_v1_positive_control"]["rev_sim_rate"],
                "v3_extrap_raw_rev_sim": r["evaluation_3visit_extrapolation"]["arms"]["raw_shift"]["rev_sim_rate"],
                "v3_extrap_trans_rev_sim": r["evaluation_3visit_extrapolation"]["arms"]["transported_shift_int"]["rev_sim_rate"],
                "v3_extrap_bundle_v2_rev_sim": r["evaluation_3visit_extrapolation"]["arms"]["upstream_bundle_v2_donor"]["rev_sim_rate"],
            }
            for r in ex_roots
        ],
    }

    # Check certificates if already issued
    certs = sorted(results_dir.rglob("certificate.json"), key=lambda p: p.as_posix())
    cert_summary = {
        "n_certificates": len(certs),
        "all_kernel_checked": all(json.loads(c.read_text(encoding="utf-8")).get("kernel_checked") is True for c in certs) if certs else False,
        "total_logit_vectors_certified": sum(json.loads(c.read_text(encoding="utf-8")).get("total_logit_vectors_certified", 0) for c in certs),
    }

    analysis = {
        "schema": "LVMI02/analysis/v1",
        "registration_sha256": dev_summary["registration_sha256"],
        "selected_hparams": dev_summary["selected_hparams"],
        "transport_map_shas": dev_summary["transport_map_shas"],
        "planned_comparison_family_p_one_sided_raw": raw_p_family,
        "planned_comparison_family_p_one_sided_holm": holm_p,
        "main_3visit_contrast": arch_out,
        "extrapolation_2visit_diagnostic": extrap_out,
        "lean_certificates": cert_summary,
    }
    write_json(results_dir / "ANALYSIS.json", analysis)
    return analysis


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=HERE / "results")
    args = parser.parse_args()
    out = analyze(args.results_dir)
    for arch in ("tied", "untied"):
        a = out["main_3visit_contrast"][arch]
        print(f"=== {arch.upper()} (n={a['n_roots']}, params={a['parameter_count']}) ===")
        print(f"  clean={a['means']['clean_overall_acc']['mean']:.4f}  v1_pos={a['means']['v1_pos_ctrl_rev_sim']['mean']:.4f}")
        print(f"  raw={a['means']['raw_shift_rev_sim']['mean']:.4f}  trans={a['means']['transported_int_rev_sim']['mean']:.4f}  "
              f"sham_max={a['means']['max_shuffled_sham_rev_sim']['mean']:.4f}  rand_t={a['means']['random_write_transport_matched_rev_sim']['mean']:.4f}")
        print(f"  bundle_v2={a['means']['upstream_bundle_v2_rev_sim']['mean']:.4f}  bundle_v1={a['means']['upstream_bundle_v1_rev_sim']['mean']:.4f}")
        print(f"  trans-raw={a['contrasts']['transported_minus_raw']['mean']:+.4f} "
              f"CI95=[{a['contrasts']['transported_minus_raw']['ci95_low']:+.4f}, {a['contrasts']['transported_minus_raw']['ci95_high']:+.4f}]")
        print(f"  gates failed={a['gates']['failed_gates']}")
        print(f"  interpretation={a['gates']['scientific_interpretation']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
