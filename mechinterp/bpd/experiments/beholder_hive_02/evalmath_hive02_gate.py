#!/usr/bin/env python3
"""BEHOLDER-HIVE-02 Pillar B: Real-Activation EvalMath, MAM-02 Frontier & Dual-Regime Anti-Theta Gate.

Strictly CPU-only (`0 MiB` GPU VRAM, zero paid compute, zero reads on all 13 protected sealed reserves,
zero modifications to `evalmath_preflight.py`).

Ingests `receipts/real_observer_head_to_head.json` and computes:
  1. Hard integrity verification of unmodified `evalmath_preflight.py` git blob SHA-1
     (`bc45006d675378ab963aae42dd3270939e25e150`) and 100% exact CLI subprocess `--strict --report`
     v2 JSON parity on `Nanbeige4.3-3B` `dev` (`N = 100 >= 59`, where an exact 95%/95% nonparametric
     sham order statistic exists!) across all 9 primary controls x 3 metrics (27 contrasts),
     strictly preserving `confirmation_authorized = false` with zero floor relaxation.
  2. Paired independent-root bootstrap 95% CIs + Holm-Bonferroni exact two-sided sign tests
     across all 4 real splits (`nb43_dev`, `nb43_holdout`, `inky_dev`, `inky_holdout`) plus
     cross-architecture transfer (`Nanbeige4.3-3B -> Inkling-2-Mini`).
  3. Non-compensatory 3D `MAM-02` frontiers (`transition_acc`, `one_minus_brier`, `-cost_ms` AND
     `intervention_fidelity`, `resolve_vs_wrong_score`, `-cost_ms`, plus sensitivity frontier)
     with exact rational verification of the MAM-02 §7.2 witness.
  4. Dual-regime `arXiv:2612.32780` Anti-Theta Gate evaluated separately against:
       (a) `CTRL_cheap_spectral_hidden` (hidden-only apples-to-apples, 0 logit access)
       (b) `CTRL_cheap_spectral_with_margins` (toughest full-information cheap ceiling)
     on BOTH `dev` and `holdout` (`EXISTING_PUBLISHED_CENTIPEDE_HOLDOUT`, `confirmation_authorized = false`)
     for BOTH `Nanbeige4.3-3B` and `Inkling-2-Mini`.

Banks every honest win, parity, and negative finding verbatim — zero floor relaxation.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import eval_stats  # noqa: E402
import evalmath_preflight  # noqa: E402
import mam02_frontier  # noqa: E402


PREFLIGHT_PATH = THIS_DIR / "evalmath_preflight.py"
EXPECTED_PREFLIGHT_BLOB_SHA1 = "bc45006d675378ab963aae42dd3270939e25e150"
DEFAULT_INPUT = THIS_DIR / "receipts" / "real_observer_head_to_head.json"
DEFAULT_OUT = THIS_DIR / "receipts" / "evalmath_hive02_qualification.json"

TREATMENT_METHOD = "Beholder_P2R6x2C2_looped"

PRIMARY_CONTROLS_9: tuple[str, ...] = (
    "CTRL_cheap_spectral_hidden",
    "CTRL_cheap_spectral_with_margins",
    "CTRL_cheap_pca_ridge",
    "CTRL_non_looped_param_matched",
    "CTRL_non_looped_flop_matched",
    "CTRL_sae_static",
    "CTRL_bae_fwd_only",
    "CTRL_shuffled_visit",
    "CTRL_output_confidence",
)

ALL_CONTROLS_10: tuple[str, ...] = PRIMARY_CONTROLS_9 + ("Beholder_P2R6x2C2_no_pass_cal",)

# Non-compensatory hard qualification floors (NEVER relaxed).
HARD_FLOORS: dict[str, float] = {
    "min_intervention_fidelity": 0.70,
    "min_transition_acc": 0.70,
    "min_resolve_vs_wrong_score": 0.70,
    "min_one_minus_brier": 0.80,
    "max_cost_ms_per_root": 150.0,
    "anti_theta_min_margin_over_cheap": 0.05,
    "loop_justification_min_non_inferior_tol": -0.01,
    "evalmath_scientific_min_effect": 0.05,
    "evalmath_target_effect": 0.10,
    "evalmath_measurement_resolution": 0.005,
    "evalmath_alpha": 0.05,
    "evalmath_sham_quantile": 0.95,
    "evalmath_sham_confidence": 0.95,
}

PROTECTED_SEALED_RESERVES_13: tuple[str, ...] = (
    "nk01_confirm_seen_72",
    "nk01_confirm_unseen_72",
    "blc17_72world_reserve",
    "gauge05_conf_split_sealed",
    "nk03_confirm_24",
    "gimme_confirm_sealed_64001_64128",
    "bae02_eval_holdout_930001_930064",
    "basil_bae01_sealed_confirm_144",
    "positron02_conf_fresh_sealed_64",
    "bae03_fresh_confirm_970001_970060",
    "bae04_inky_eval_980001_980102",
    "bae05_nanbeige_confirm_sealed",
    "bae_corpus_01_confirm_sealed_256",
)


def verify_preflight_blob_sha1() -> str:
    """Verify exact git blob SHA-1 of unmodified `evalmath_preflight.py`."""
    raw = PREFLIGHT_PATH.read_bytes()
    blob_sha1 = hashlib.sha1(f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest()
    assert blob_sha1 == EXPECTED_PREFLIGHT_BLOB_SHA1, (
        f"CRITICAL: evalmath_preflight.py blob SHA-1 mismatch! "
        f"Got {blob_sha1}, expected {EXPECTED_PREFLIGHT_BLOB_SHA1}"
    )
    return blob_sha1


def _to_dec_str(x: float) -> str:
    v = max(-1.0, min(1.0, float(x)))
    return f"{v:.6f}"


def _assert_hygiene_no_local_paths(payload_text: str) -> None:
    forbidden = [
        r"(?<![A-Za-z0-9_])[A-Za-z]:\\",
        r"(?<![A-Za-z0-9_])[A-Za-z]:/",
        r"Users[/\\]patri",
        r"(^|[\s\"'])/home/",
    ]
    for pat in forbidden:
        m = re.search(pat, payload_text)
        assert m is None, f"Hygiene violation: forbidden local path pattern {pat!r} matched {m.group(0)!r}"


# ---------------------------------------------------------------------------
# Unmodified EvalMath Preflight CLI Subprocess v2 JSON Parity Runner
# ---------------------------------------------------------------------------


def run_evalmath_preflight_v2_cli_parity(
    contrast_id: str,
    unit_ids: list[str],
    paired_effects: list[float],
    sham_effects_per_root: list[list[float]],
    *,
    independent_unit: str = "independent_real_centipede_root",
    scientific_min_effect: float = HARD_FLOORS["evalmath_scientific_min_effect"],
    target_effect: float = HARD_FLOORS["evalmath_target_effect"],
    measurement_resolution: float = HARD_FLOORS["evalmath_measurement_resolution"],
    planned_comparisons: int = 9,
    confirm_units_planned: int = 200,
    heldout_sealed: bool = False,
    verify_cli_parity: bool = True,
) -> dict[str, Any]:
    """Run unmodified `evalmath_preflight.py --strict --report` via subprocess and assert exact v2 JSON parity."""
    blob_sha1 = verify_preflight_blob_sha1()
    assert len(unit_ids) == len(paired_effects) == len(sham_effects_per_root)
    assert len(set(unit_ids)) == len(unit_ids), "Independent root unit_ids must be strictly unique"
    # Never relax EvalMath floors.
    assert scientific_min_effect >= HARD_FLOORS["evalmath_scientific_min_effect"] - 1e-12
    assert target_effect >= HARD_FLOORS["evalmath_target_effect"] - 1e-12

    spec: dict[str, Any] = {
        "schema_version": 1,
        "experiment_id": contrast_id,
        "independent_unit": independent_unit,
        "pilot_from_development_only": True,
        "heldout_sealed": bool(heldout_sealed),
        "units_independent": True,
        "alpha": _to_dec_str(HARD_FLOORS["evalmath_alpha"]),
        "scientific_min_effect": _to_dec_str(scientific_min_effect),
        "target_effect": _to_dec_str(target_effect),
        "measurement_resolution": _to_dec_str(measurement_resolution),
        "sham_quantile": _to_dec_str(HARD_FLOORS["evalmath_sham_quantile"]),
        "sham_confidence": _to_dec_str(HARD_FLOORS["evalmath_sham_confidence"]),
        "planned_comparisons": int(planned_comparisons),
        "confirm_units_planned": int(confirm_units_planned),
        "pilot": [
            {
                "unit_id": str(uid),
                "paired_effect": _to_dec_str(eff),
                "sham_effects": [_to_dec_str(s) for s in shams],
            }
            for uid, eff, shams in zip(unit_ids, paired_effects, sham_effects_per_root)
        ],
    }

    in_proc_v1 = evalmath_preflight.preflight(spec)
    in_proc_v2 = evalmath_preflight.report_view(in_proc_v1)
    assert in_proc_v2.get("schema") == "EvalMath/mechinterp-power-report/v2"
    assert in_proc_v2.get("confirmation_authorized") is False

    cli_v2: dict[str, Any] | None = None
    strict_exit_code: int | None = None
    exact_v2_json_parity = False

    if verify_cli_parity:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8", newline="\n") as tf:
            json.dump(spec, tf, indent=2, sort_keys=True)
            tf.write("\n")
            tmp_path = Path(tf.name)
        try:
            proc = subprocess.run(
                [sys.executable, str(PREFLIGHT_PATH), "--pilot", str(tmp_path), "--strict", "--report"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            strict_exit_code = int(proc.returncode)
            cli_v2 = json.loads(proc.stdout)
        finally:
            tmp_path.unlink(missing_ok=True)

        expected_exit = 2 if in_proc_v1["decision"] != "READY_FOR_CONFIRMATION" else 0
        exact_v2_json_parity = bool(cli_v2 == in_proc_v2 and strict_exit_code == expected_exit)
        assert exact_v2_json_parity, (
            f"CLI subprocess v2 JSON parity FAILED for {contrast_id}: "
            f"exit={strict_exit_code} (expected {expected_exit}), json_equal={cli_v2 == in_proc_v2}"
        )
        assert cli_v2["confirmation_authorized"] is False

    rep = cli_v2 if cli_v2 is not None else in_proc_v2
    return {
        "contrast_id": contrast_id,
        "evalmath_preflight_blob_sha1": blob_sha1,
        "schema": rep["schema"],
        "n_independent_roots": len(unit_ids),
        "verdict": rep["verdict"],
        "pilot_observation": rep["pilot_observation"],
        "statistical_gate": rep["statistical_gate"],
        "compute_allocation_verdict": rep["compute_allocation_verdict"],
        "compute_allocation_reason": rep["compute_allocation_reason"],
        "confirmation_authorized": bool(rep["confirmation_authorized"]),
        "strict_exit_code": strict_exit_code,
        "cli_subprocess_v2_json_parity": exact_v2_json_parity,
        "mean_pilot_effect": rep["mean_pilot_effect"],
        "pilot_world_sigma": rep["pilot_world_sigma"],
        "observed_worst_sham": rep["observed_worst_sham"],
        "upper_sham_quantile": rep["upper_sham_quantile"],
        "order_statistic_rank": rep["order_statistic_rank"],
        "mechanistic_variation_floor": rep["mechanistic_variation_floor"],
        "target_effect": rep["target_effect"],
        "minimum_exact_sign_test_roots": rep["minimum_exact_sign_test_roots"],
        "approx_worlds_for_80pct_power": rep["approx_worlds_for_80pct_power"],
        "approx_resolvable_effect": rep["approx_resolvable_effect"],
        "reasons": rep["reasons"],
    }


# ---------------------------------------------------------------------------
# Paired Contrasts, Dual-Regime Anti-Theta Gate & Non-Compensatory MAM-02
# ---------------------------------------------------------------------------


def compute_paired_contrast_table(
    by_method: dict[str, Any],
    *,
    treatment: str = TREATMENT_METHOD,
    controls: tuple[str, ...] = ALL_CONTROLS_10,
    metrics: tuple[str, ...] = (
        "intervention_fidelity",
        "transition_acc",
        "one_minus_brier",
        "resolve_vs_wrong_score",
        "paraphrase_m_snr_diff",
        "masked_patch_r2",
        "next_state_r2",
    ),
    seed: int = 20261228,
) -> dict[str, dict[str, Any]]:
    """Compute paired independent-root bootstrap 95% CIs + Holm-Bonferroni sign tests per metric."""
    out: dict[str, dict[str, Any]] = {}
    for mi, mk in enumerate(metrics):
        t_vec = [float(x) for x in by_method[treatment]["per_root"][mk]]
        rows: list[dict[str, Any]] = []
        raw_p: list[float] = []
        for ci, ctrl in enumerate(controls):
            c_vec = [float(x) for x in by_method[ctrl]["per_root"][mk]]
            st = eval_stats.summarize_paired_contrast(
                f"{treatment}__vs__{ctrl}", t_vec, c_vec, seed=seed + mi * 1009 + ci * 31
            )
            raw_p.append(float(st["two_sided_sign_p"]))
            rows.append(st)
        holm = eval_stats.holm_bonferroni(raw_p)
        by_ctrl: dict[str, Any] = {}
        for ctrl, row, hp in zip(controls, rows, holm):
            ci_lo, ci_hi = row["bootstrap_95_ci"]
            by_ctrl[ctrl] = {
                "contrast": row["contrast"],
                "n_roots": int(row["n_roots"]),
                "treatment_mean": round(float(row["treatment_mean"]), 6),
                "control_mean": round(float(row["control_mean"]), 6),
                "mean_diff": round(float(row["mean_diff"]), 6),
                "std_diff": round(float(row["std_diff"]), 6),
                "bootstrap_95_ci": [round(float(ci_lo), 6), round(float(ci_hi), 6)],
                "wins": int(row["wins"]),
                "ties": int(row["ties"]),
                "losses": int(row["losses"]),
                "two_sided_sign_p": round(float(row["two_sided_sign_p"]), 6),
                "holm_bonferroni_p": round(float(hp), 6),
                "strictly_positive_ci95": bool(ci_lo > 1e-12),
                "holm_sig_0p05": bool(hp < 0.05),
            }
        out[mk] = by_ctrl
    return out


def evaluate_anti_theta_regime(
    by_method: dict[str, Any],
    *,
    spectral_control: str,
    regime_label: str,
    treatment: str = TREATMENT_METHOD,
    seed: int = 20261228,
) -> dict[str, Any]:
    """Evaluate arXiv:2612.32780 Anti-Theta Gate against either spectral_hidden OR spectral_with_margins."""
    min_cheap = HARD_FLOORS["anti_theta_min_margin_over_cheap"]
    tol = HARD_FLOORS["loop_justification_min_non_inferior_tol"]

    checks_spec: list[tuple[str, str, str, float]] = [
        ("vs_spectral__intervention", spectral_control, "intervention_fidelity", min_cheap),
        ("vs_spectral__resolve_vs_wrong", spectral_control, "resolve_vs_wrong_score", min_cheap),
        ("vs_spectral__transition_acc", spectral_control, "transition_acc", 0.0),
        ("vs_spectral__one_minus_brier", spectral_control, "one_minus_brier", 0.0),
        ("vs_pca_ridge__intervention", "CTRL_cheap_pca_ridge", "intervention_fidelity", min_cheap),
        ("vs_pca_ridge__resolve_vs_wrong", "CTRL_cheap_pca_ridge", "resolve_vs_wrong_score", min_cheap),
        ("vs_pca_ridge__transition_acc", "CTRL_cheap_pca_ridge", "transition_acc", 0.0),
        ("vs_non_looped__intervention", "CTRL_non_looped_param_matched", "intervention_fidelity", 0.0),
        ("vs_non_looped__transition_acc", "CTRL_non_looped_param_matched", "transition_acc", 0.0),
        ("vs_non_looped__resolve_vs_wrong", "CTRL_non_looped_param_matched", "resolve_vs_wrong_score", 0.0),
        ("vs_non_looped__one_minus_brier", "CTRL_non_looped_param_matched", "one_minus_brier", 0.0),
        ("vs_shuffled_visit__intervention", "CTRL_shuffled_visit", "intervention_fidelity", 0.0),
        ("vs_shuffled_visit__transition_acc", "CTRL_shuffled_visit", "transition_acc", 0.0),
        ("vs_output_conf__intervention", "CTRL_output_confidence", "intervention_fidelity", 0.0),
        ("vs_output_conf__transition_acc", "CTRL_output_confidence", "transition_acc", 0.0),
        ("vs_output_conf__resolve_vs_wrong", "CTRL_output_confidence", "resolve_vs_wrong_score", 0.0),
    ]

    raw_rows: list[dict[str, Any]] = []
    raw_p: list[float] = []
    for idx, (cid, ctrl, metric, req_m) in enumerate(checks_spec):
        t_v = [float(x) for x in by_method[treatment]["per_root"][metric]]
        c_v = [float(x) for x in by_method[ctrl]["per_root"][metric]]
        st = eval_stats.summarize_paired_contrast(cid, t_v, c_v, seed=seed + idx * 31)
        raw_p.append(float(st["two_sided_sign_p"]))
        raw_rows.append(
            {
                "check_id": cid,
                "treatment": treatment,
                "control": ctrl,
                "metric": metric,
                "required_min_margin": float(req_m),
                **st,
            }
        )

    holm_ps = eval_stats.holm_bonferroni(raw_p)
    by_id: dict[str, dict[str, Any]] = {}
    for row, hp in zip(raw_rows, holm_ps):
        ci_lo, ci_hi = row["bootstrap_95_ci"]
        row["holm_adjusted_sign_p"] = round(float(hp), 6)
        row["strictly_positive_ci95"] = bool(ci_lo > 1e-12)
        row["holm_sig_0p05"] = bool(hp < 0.05)
        row["clears_margin_floor"] = bool(row["mean_diff"] >= row["required_min_margin"] - 1e-12)
        row["passed_individual_check"] = bool(
            row["strictly_positive_ci95"] and row["holm_sig_0p05"] and row["clears_margin_floor"]
        )
        for fk in ("treatment_mean", "control_mean", "mean_diff", "std_diff"):
            row[fk] = round(float(row[fk]), 6)
        row["bootstrap_95_ci"] = [round(float(ci_lo), 6), round(float(ci_hi), 6)]
        row["two_sided_sign_p"] = round(float(row["two_sided_sign_p"]), 6)
        by_id[row["check_id"]] = row

    beats_spectral = bool(
        by_id["vs_spectral__intervention"]["passed_individual_check"]
        and by_id["vs_spectral__resolve_vs_wrong"]["passed_individual_check"]
    )
    beats_pca = bool(
        by_id["vs_pca_ridge__intervention"]["passed_individual_check"]
        and by_id["vs_pca_ridge__resolve_vs_wrong"]["passed_individual_check"]
    )
    nl_iv = by_id["vs_non_looped__intervention"]
    nl_ta = by_id["vs_non_looped__transition_acc"]
    nl_rw = by_id["vs_non_looped__resolve_vs_wrong"]
    nl_br = by_id["vs_non_looped__one_minus_brier"]
    non_inf_all = bool(
        nl_iv["mean_diff"] >= tol
        and nl_ta["mean_diff"] >= tol
        and nl_rw["mean_diff"] >= tol
        and nl_br["mean_diff"] >= tol
    )
    beats_non_looped = bool(
        non_inf_all
        and (
            nl_iv["passed_individual_check"]
            or nl_ta["passed_individual_check"]
            or nl_rw["passed_individual_check"]
            or nl_br["passed_individual_check"]
        )
    )
    beats_shuffled = bool(
        by_id["vs_shuffled_visit__intervention"]["passed_individual_check"]
        and by_id["vs_shuffled_visit__transition_acc"]["passed_individual_check"]
    )
    beats_output_conf = bool(
        by_id["vs_output_conf__intervention"]["passed_individual_check"]
        and by_id["vs_output_conf__transition_acc"]["passed_individual_check"]
        and by_id["vs_output_conf__resolve_vs_wrong"]["passed_individual_check"]
    )

    components = {
        f"beats_{spectral_control}_both_axes_ge_0p05": beats_spectral,
        "beats_CTRL_cheap_pca_ridge_both_axes_ge_0p05": beats_pca,
        "beats_CTRL_non_looped_param_matched_loop_justified": beats_non_looped,
        "beats_CTRL_shuffled_visit_order_sensitive": beats_shuffled,
        "beats_CTRL_output_confidence_internal_gain": beats_output_conf,
    }
    failed = [k for k, v in components.items() if not v]
    passed = len(failed) == 0

    return {
        "regime": regime_label,
        "spectral_control": spectral_control,
        "treatment": treatment,
        "non_compensatory": True,
        "passed": passed,
        "status": "PASS_ANTI_THETA_GATE" if passed else "FAIL_ANTI_THETA_GATE",
        "strict_spectral_ceiling_cleared": beats_spectral,
        "gate_components": components,
        "failed_components": failed,
        "paired_root_checks": raw_rows,
    }


def evaluate_split_floors_and_frontiers(
    by_method: dict[str, Any],
    anti_theta_hidden: dict[str, Any],
    anti_theta_margins: dict[str, Any],
    *,
    seed: int = 20261228,
) -> dict[str, Any]:
    """Evaluate hard non-compensatory floors and 3D MAM-02 frontiers on a real split."""
    method_names = sorted(by_method.keys())
    floor_audit: dict[str, dict[str, Any]] = {}

    for m in method_names:
        pr = by_method[m]["per_root"]
        iv_m = float(np.mean(pr["intervention_fidelity"]))
        ta_m = float(np.mean(pr["transition_acc"]))
        rw_m = float(np.mean(pr["resolve_vs_wrong_score"]))
        omb_m = float(np.mean(pr["one_minus_brier"]))
        cost_m = float(np.mean(pr["cost_ms"]))

        checks = {
            "intervention_fidelity_ge_0p70": iv_m >= HARD_FLOORS["min_intervention_fidelity"],
            "transition_acc_ge_0p70": ta_m >= HARD_FLOORS["min_transition_acc"],
            "resolve_vs_wrong_score_ge_0p70": rw_m >= HARD_FLOORS["min_resolve_vs_wrong_score"],
            "one_minus_brier_ge_0p80": omb_m >= HARD_FLOORS["min_one_minus_brier"],
            "cost_ms_le_150": cost_m <= HARD_FLOORS["max_cost_ms_per_root"],
        }
        num_ok = all(checks.values())
        failed = [k for k, v in checks.items() if not v]

        if m == TREATMENT_METHOD:
            at_hid = bool(anti_theta_hidden["passed"])
            at_mrg = bool(anti_theta_margins["passed"])
            checks["anti_theta_hidden_only_passed"] = at_hid
            checks["anti_theta_with_margins_passed"] = at_mrg
            if not at_hid:
                failed.append("anti_theta_hidden_only_passed")
            if not at_mrg:
                failed.append("anti_theta_with_margins_passed")
            # For frontier feasibility: track numerical_floors_feasible separately from full anti-theta
            status = (
                "FEASIBLE_PASS_ALL_FLOORS_AND_BOTH_ANTI_THETA"
                if (num_ok and at_hid and at_mrg)
                else "FEASIBLE_NUMERICAL_PASS_HIDDEN_ANTI_THETA_ONLY"
                if (num_ok and at_hid and not at_mrg)
                else "NUMERICAL_FLOORS_PASS_FAIL_ANTI_THETA"
                if num_ok
                else "INFEASIBLE_NON_COMPENSATORY"
            )
        else:
            status = "FEASIBLE_PASS_FLOORS" if num_ok else "INFEASIBLE_NON_COMPENSATORY"

        floor_audit[m] = {
            "means": {
                "intervention_fidelity": round(iv_m, 6),
                "transition_acc": round(ta_m, 6),
                "resolve_vs_wrong_score": round(rw_m, 6),
                "resolve_vs_wrong_auroc": round(float(by_method[m]["resolve_vs_wrong_auroc"]), 6),
                "term_ok_auroc": round(float(by_method[m]["term_ok_auroc"]), 6),
                "one_minus_brier": round(omb_m, 6),
                "brier_score": round(float(by_method[m]["brier_score"]), 6),
                "cost_ms_per_root": round(cost_m, 6),
            },
            "floor_checks": checks,
            "failed_floors": failed,
            "numerical_floors_feasible": num_ok,
            "floor_status": status,
        }

    def _run_3d(
        coord_keys: tuple[str, str, str],
        coord_names: tuple[str, str, str],
        *,
        enforce_numerical_floors: bool,
        run_seed: int,
    ) -> dict[str, Any]:
        cands: dict[str, dict[str, Any]] = {}
        feas_list: list[str] = []
        for m in method_names:
            pr = by_method[m]["per_root"]
            cols = []
            for ck in coord_keys:
                if ck == "neg_cost_ms":
                    cols.append(-np.asarray(pr["cost_ms"], dtype=np.float64))
                else:
                    cols.append(np.asarray(pr[ck], dtype=np.float64))
            mat = np.column_stack(cols)
            feas = bool(floor_audit[m]["numerical_floors_feasible"]) if enforce_numerical_floors else True
            if feas:
                feas_list.append(m)
            cands[m] = {
                "per_root_F": mat.tolist(),
                "feasible": feas,
                "meta": {"floor_status": floor_audit[m]["floor_status"]},
            }
        nbrs = {m: [o for o in feas_list if o != m] for m in feas_list}
        res = mam02_frontier.analyze_mam02_frontier(
            cands, nbrs, coord_names=coord_names, alpha=HARD_FLOORS["evalmath_alpha"], seed=run_seed
        )
        res["floors_enforced"] = enforce_numerical_floors
        res["feasible_candidates"] = feas_list
        res["disqualified_candidates"] = [m for m in method_names if m not in feas_list]
        return res

    return {
        "per_method_floor_audit": floor_audit,
        "frontier_transition_brier_cost": _run_3d(
            ("transition_acc", "one_minus_brier", "neg_cost_ms"),
            ("transition_acc", "one_minus_brier", "neg_cost_ms"),
            enforce_numerical_floors=True,
            run_seed=seed,
        ),
        "frontier_intervention_rvw_cost": _run_3d(
            ("intervention_fidelity", "resolve_vs_wrong_score", "neg_cost_ms"),
            ("intervention_fidelity", "resolve_vs_wrong_score", "neg_cost_ms"),
            enforce_numerical_floors=True,
            run_seed=seed + 101,
        ),
        "frontier_intervention_transition_cost_sensitivity": _run_3d(
            ("intervention_fidelity", "transition_acc", "neg_cost_ms"),
            ("intervention_fidelity", "transition_acc", "neg_cost_ms"),
            enforce_numerical_floors=True,
            run_seed=seed + 202,
        ),
        "diagnostic_unconstrained_transition_brier_cost": _run_3d(
            ("transition_acc", "one_minus_brier", "neg_cost_ms"),
            ("transition_acc", "one_minus_brier", "neg_cost_ms"),
            enforce_numerical_floors=False,
            run_seed=seed + 303,
        ),
    }


def evaluate_cross_arch_transfer_contrasts(
    transfer_split: dict[str, Any],
    inky_split: dict[str, Any],
    *,
    seed: int = 20261228,
) -> dict[str, Any]:
    """Paired root-bootstrap & exact sign tests for NB43 -> INKY cross-architecture transfer."""
    tb = transfer_split["by_method"]
    ib = inky_split["by_method"]
    treat_arm = "Transfer_Beholder_pass_calibrated"
    pairs = [
        ("vs_zero_shot_beholder", tb["Transfer_Beholder_zero_shot"]),
        ("vs_inky_native_beholder", ib["Beholder_P2R6x2C2_looped"]),
        ("vs_transfer_non_looped_param_cal", tb["Transfer_NonLoopedParam_pass_calibrated"]),
        ("vs_inky_cheap_spectral_hidden", ib["CTRL_cheap_spectral_hidden"]),
        ("vs_inky_cheap_spectral_with_margins", ib["CTRL_cheap_spectral_with_margins"]),
        ("vs_inky_output_confidence", ib["CTRL_output_confidence"]),
    ]
    metrics = ("transition_acc", "intervention_fidelity", "one_minus_brier", "resolve_vs_wrong_score", "paraphrase_m_snr_diff")
    out: dict[str, dict[str, Any]] = {}
    for mi, mk in enumerate(metrics):
        t_v = [float(x) for x in tb[treat_arm]["per_root"][mk]]
        rows, raw_p = [], []
        for ci, (cname, c_obj) in enumerate(pairs):
            c_v = [float(x) for x in c_obj["per_root"][mk]]
            st = eval_stats.summarize_paired_contrast(f"{treat_arm}__{cname}", t_v, c_v, seed=seed + mi * 97 + ci * 19)
            raw_p.append(float(st["two_sided_sign_p"]))
            rows.append((cname, st))
        holm = eval_stats.holm_bonferroni(raw_p)
        out[mk] = {}
        for (cname, row), hp in zip(rows, holm):
            ci_lo, ci_hi = row["bootstrap_95_ci"]
            out[mk][cname] = {
                "n_roots": int(row["n_roots"]),
                "treatment_mean": round(float(row["treatment_mean"]), 6),
                "control_mean": round(float(row["control_mean"]), 6),
                "mean_diff": round(float(row["mean_diff"]), 6),
                "bootstrap_95_ci": [round(float(ci_lo), 6), round(float(ci_hi), 6)],
                "wins": int(row["wins"]),
                "ties": int(row["ties"]),
                "losses": int(row["losses"]),
                "two_sided_sign_p": round(float(row["two_sided_sign_p"]), 6),
                "holm_bonferroni_p": round(float(hp), 6),
            }
    return out


# ---------------------------------------------------------------------------
# Full Qualification Orchestrator
# ---------------------------------------------------------------------------


def evaluate_hive02_receipt(
    raw_in: dict[str, Any],
    *,
    verify_cli_parity: bool = True,
    seed: int = 20261228,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    blob_sha1 = verify_preflight_blob_sha1()
    witness = mam02_frontier.verify_mam02_rational_witness()
    assert witness["exact_rational_witness_verified"] is True

    split_reports: dict[str, Any] = {}
    for ci, cname in enumerate(("nb43", "inky")):
        cohort = raw_in["cohorts"][cname]
        for si, sp in enumerate(("dev", "holdout")):
            skey = f"{cname}_{sp}"
            sp_obj = cohort["splits"][sp]
            bm = sp_obj["by_method"]
            s_seed = seed + ci * 10000 + si * 1000

            paired = compute_paired_contrast_table(bm, seed=s_seed)
            at_hidden = evaluate_anti_theta_regime(
                bm,
                spectral_control="CTRL_cheap_spectral_hidden",
                regime_label="hidden_only_apples_to_apples",
                seed=s_seed + 100,
            )
            at_margins = evaluate_anti_theta_regime(
                bm,
                spectral_control="CTRL_cheap_spectral_with_margins",
                regime_label="full_information_cheap_ceiling",
                seed=s_seed + 200,
            )
            frontiers = evaluate_split_floors_and_frontiers(bm, at_hidden, at_margins, seed=s_seed + 300)

            split_reports[skey] = {
                "cohort": cname,
                "split": sp,
                "split_role": sp_obj["split_role"],
                "confirmation_authorized": False,
                "n_independent_roots": int(sp_obj["n_roots"]),
                "anti_theta_hidden_only": at_hidden,
                "anti_theta_with_margins": at_margins,
                "paired_contrasts_vs_beholder": paired,
                "mam02_frontiers_and_floors": frontiers,
            }

    # Cross-architecture transfer contrasts (NB43 -> INKY)
    transfer_in = raw_in["cross_architecture_transfer_nb43_to_inky"]
    transfer_contrasts = {
        "dev": evaluate_cross_arch_transfer_contrasts(
            transfer_in["splits"]["dev"], raw_in["cohorts"]["inky"]["splits"]["dev"], seed=seed + 50000
        ),
        "holdout": evaluate_cross_arch_transfer_contrasts(
            transfer_in["splits"]["holdout"], raw_in["cohorts"]["inky"]["splits"]["holdout"], seed=seed + 60000
        ),
    }

    # Unmodified `evalmath_preflight.py --strict --report` via CLI subprocess on Nanbeige4.3-3B `dev` (N=100 >= 59!)
    nb_dev = raw_in["cohorts"]["nb43"]["splits"]["dev"]
    nb_dev_bm = nb_dev["by_method"]
    nb_dev_uids = [str(u) for u in nb_dev["root_ids"]]
    nb_dev_shams = nb_dev["sham_effects_fit_seed_null"]
    assert len(nb_dev_uids) == 100, f"Expected N=100 independent dev roots on nb43, got {len(nb_dev_uids)}"

    evalmath_families: dict[str, list[dict[str, Any]]] = {}
    all_preflight: list[dict[str, Any]] = []
    for metric_k in ("intervention_fidelity", "transition_acc", "one_minus_brier"):
        fam_rows: list[dict[str, Any]] = []
        t_arr = np.asarray(nb_dev_bm[TREATMENT_METHOD]["per_root"][metric_k], dtype=np.float64)
        for ctrl in PRIMARY_CONTROLS_9:
            c_arr = np.asarray(nb_dev_bm[ctrl]["per_root"][metric_k], dtype=np.float64)
            diffs = (t_arr - c_arr).tolist()
            cid = f"BEHOLDER_HIVE_02__nb43_dev__{TREATMENT_METHOD}__vs__{ctrl}__{metric_k}"
            rep = run_evalmath_preflight_v2_cli_parity(
                cid,
                nb_dev_uids,
                diffs,
                nb_dev_shams[metric_k],
                planned_comparisons=len(PRIMARY_CONTROLS_9),
                confirm_units_planned=200,
                heldout_sealed=False,
                verify_cli_parity=verify_cli_parity,
            )
            assert rep["order_statistic_rank"] is not None, (
                f"Expected exact 95%/95% sham order statistic for N=100 >= 59 on {cid}"
            )
            fam_rows.append(rep)
            all_preflight.append(rep)
        evalmath_families[metric_k] = fam_rows

    all_cli_parity = all(r["cli_subprocess_v2_json_parity"] for r in all_preflight)
    all_blocked = all(r["statistical_gate"] == "BLOCKED" for r in all_preflight)
    any_conf_auth = any(r["confirmation_authorized"] for r in all_preflight)
    assert all_cli_parity, "CRITICAL: CLI subprocess v2 JSON parity failed!"
    assert not any_conf_auth, "CRITICAL: confirmation_authorized must NEVER be True!"

    verdict_hist: dict[str, int] = {}
    for r in all_preflight:
        v = str(r["verdict"])
        verdict_hist[v] = verdict_hist.get(v, 0) + 1

    anti_theta_matrix = {
        skey: {
            "split_role": split_reports[skey]["split_role"],
            "n_roots": split_reports[skey]["n_independent_roots"],
            "hidden_only_status": split_reports[skey]["anti_theta_hidden_only"]["status"],
            "hidden_only_beats_spectral_hidden": split_reports[skey]["anti_theta_hidden_only"]["strict_spectral_ceiling_cleared"],
            "hidden_only_failed_components": split_reports[skey]["anti_theta_hidden_only"]["failed_components"],
            "with_margins_status": split_reports[skey]["anti_theta_with_margins"]["status"],
            "with_margins_beats_spectral_margins": split_reports[skey]["anti_theta_with_margins"]["strict_spectral_ceiling_cleared"],
            "with_margins_failed_components": split_reports[skey]["anti_theta_with_margins"]["failed_components"],
            "frontier_transition_brier_cost_certified": split_reports[skey]["mam02_frontiers_and_floors"][
                "frontier_transition_brier_cost"
            ]["certified_global_frontier"],
            "frontier_intervention_rvw_cost_certified": split_reports[skey]["mam02_frontiers_and_floors"][
                "frontier_intervention_rvw_cost"
            ]["certified_global_frontier"],
            "beholder_floor_status": split_reports[skey]["mam02_frontiers_and_floors"]["per_method_floor_audit"][
                TREATMENT_METHOD
            ]["floor_status"],
        }
        for skey in ("nb43_dev", "nb43_holdout", "inky_dev", "inky_holdout")
    }

    return {
        "schema_version": "beholder_hive_02.evalmath_qualification.v1",
        "experiment_id": "BEHOLDER-HIVE-02-PILLAR-B",
        "source_receipt_schema": str(raw_in.get("schema_version", "unknown")),
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "execution_envelope": {
            "mode": "CPU_ONLY_ZERO_VRAM",
            "gpu_vram_mib": 0,
            "paid_compute_usd": 0.0,
            "protected_sealed_reserves_count": len(PROTECTED_SEALED_RESERVES_13),
            "protected_sealed_reserves_reads": 0,
            "evalmath_preflight_blob_sha1": blob_sha1,
            "evalmath_preflight_unmodified": True,
            "verify_cli_parity_enabled": bool(verify_cli_parity),
            "wall_seconds": round(time.perf_counter() - t0, 3),
        },
        "effective_n_rule": "independent_roots_only_never_pool_quad_plays_visits_or_seeds",
        "hard_floors": HARD_FLOORS,
        "mam02_rational_witness": witness,
        "summary": {
            "confirmation_authorized": False,
            "holdout_disclosure": (
                "CENTIPEDE confirm splits (`nb43` N=200 roots, `inky` N=48 roots) are explicitly "
                "labeled EXISTING_PUBLISHED_CENTIPEDE_HOLDOUT and evaluated strictly out-of-sample "
                "with frozen train-only models; confirmation_authorized remains strictly false."
            ),
            "evalmath_nb43_dev_n_roots": 100,
            "evalmath_exact_95_95_sham_order_stat_available": True,
            "evalmath_total_contrasts_checked": len(all_preflight),
            "evalmath_cli_subprocess_v2_json_parity_all": all_cli_parity,
            "evalmath_all_contrasts_blocked": all_blocked,
            "evalmath_verdict_histogram": verdict_hist,
            "anti_theta_and_frontier_matrix": anti_theta_matrix,
        },
        "evalmath_preflight_nb43_dev_cli_v2": evalmath_families,
        "splits": split_reports,
        "cross_architecture_transfer_contrasts": transfer_contrasts,
    }


def run_self_test() -> dict[str, Any]:
    """Quick CPU self-test verifying blob SHA-1, rational witness, and CLI subprocess v2 parity."""
    blob_sha1 = verify_preflight_blob_sha1()
    witness = mam02_frontier.verify_mam02_rational_witness()
    assert witness["exact_rational_witness_verified"] is True
    uids = [f"st_root_{i:03d}" for i in range(100)]
    rng = np.random.default_rng(2026)
    r = run_evalmath_preflight_v2_cli_parity(
        "HIVE02_SELF_TEST_N100",
        uids,
        (0.18 + rng.normal(0.0, 0.02, size=100)).tolist(),
        [[0.015, -0.012] for _ in range(100)],
        planned_comparisons=9,
        confirm_units_planned=200,
        heldout_sealed=False,
        verify_cli_parity=True,
    )
    assert r["cli_subprocess_v2_json_parity"] is True
    assert r["confirmation_authorized"] is False
    assert r["order_statistic_rank"] is not None
    assert r["verdict"] == "SEAL_FRESH_CONFIRMATION"
    assert r["statistical_gate"] == "BLOCKED"
    return {
        "self_test_passed": True,
        "evalmath_preflight_blob_sha1": blob_sha1,
        "mam02_rational_witness_verified": True,
        "n100_order_statistic_rank": r["order_statistic_rank"],
        "cli_v2_parity": r["cli_subprocess_v2_json_parity"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--verify-cli-parity", action="store_true", default=True)
    args = parser.parse_args()

    if args.self_test:
        print(json.dumps(run_self_test(), indent=2, sort_keys=True))
        return 0

    if not args.input.exists():
        print(json.dumps({"status": "INPUT_MISSING", "expected": args.input.name}), file=sys.stderr)
        return 2

    raw_in = json.loads(args.input.read_text(encoding="utf-8"))
    receipt = evaluate_hive02_receipt(raw_in, verify_cli_parity=args.verify_cli_parity)
    serialized = json.dumps(receipt, indent=2, sort_keys=False) + "\n"
    _assert_hygiene_no_local_paths(serialized)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(serialized, encoding="utf-8", newline="\n")
    out_sha = hashlib.sha256(args.out.read_bytes()).hexdigest()

    print(
        json.dumps(
            {
                "status": "OK",
                "out_file": args.out.name,
                "out_sha256": out_sha,
                "summary": receipt["summary"],
            },
            indent=2,
            sort_keys=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
