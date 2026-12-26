#!/usr/bin/env python3
"""BAE-02 Factorial Interaction, Scoring, MAM-02 Frontier & EvalMath Preflight Engine.

Computes:
  1. Per-architecture, per-observer disaggregated scorecards across ALL four BAE-02 axes:
       - Reconstruction fidelity (`recon_r2`)
       - Independently grounded semantic fidelity (`sem_val_acc`, `m_snr`, NietzscheKey breakdown)
       - Causal perturbation fidelity (`causal_f_delta`) + SAE dissociation audit
       - Hardware cost (`eval_cost_ms_per_root`, `core_params`, `code_bytes`, `mean_l0`, LSA-02 tuple)
     PLUS calibrated Brier, 10-bin ECE, selective risk at `{50, 60, 70, 80, 100}%` coverage,
     and `UNKNOWN` abstention coverage / `B4` false-accept rate!
  2. Explicit **observer × architecture interaction** contrasts at the independent root level
     (10,000-resample paired root bootstrap 95% CIs, exact two-sided sign test, Holm-Bonferroni):
       - `30m_q2_ord - 30m_q1_ord`: tagged `UNCONFOUNDED_MATCHED_30M_POST_TRAINING`
       - `30m_q1_ord - stock_qwen08b` & `30m_q2_ord - stock_qwen08b`:
         tagged `CONFOUNDED_ARCHITECTURE_PLUS_30M_GIMME_POST_TRAINING`
  3. Non-compensatory 3D `MAM-02` frontier (`(recon, sem_val, -cost_ms)` and
     `(recon, causal, -cost_ms)`) on both observable support (`B1`–`B3`) and pooled (`B1`–`B4`),
     strictly excluding `CTRL_exact_adjoint_symbolic`.
  4. Unmodified `evalmath_preflight.py --strict --report` subprocess CLI parity verification
     (asserting exact git blob SHA-1 `bc45006d675378ab963aae42dd3270939e25e150`).
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

BAE02_DIR = Path(__file__).resolve().parent
if str(BAE02_DIR) not in sys.path:
    sys.path.insert(0, str(BAE02_DIR))

import eval_stats  # noqa: E402
import evalmath_preflight  # noqa: E402
import mam02_frontier  # noqa: E402
from checkpoint_gate import COMPARISON_CONFOUND_MATRIX  # noqa: E402
from observers import (  # noqa: E402
    DEPLOYABLE_METHODS,
    causal_fidelity_score,
    reconstruction_r2,
)

EXPECTED_PREFLIGHT_BLOB_SHA1 = "bc45006d675378ab963aae42dd3270939e25e150"
PREFLIGHT_PATH = BAE02_DIR / "evalmath_preflight.py"

FLOOR_MIN_SEM_VAL = 0.70
FLOOR_MIN_CAUSAL = 0.70
FLOOR_MAX_COST_MS = 150.0
FLOOR_DISSOCIATION_GAP = 0.25


def verify_preflight_blob_sha1() -> str:
    raw = PREFLIGHT_PATH.read_bytes()
    blob_sha1 = hashlib.sha1(f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest()
    assert blob_sha1 == EXPECTED_PREFLIGHT_BLOB_SHA1, (
        f"evalmath_preflight.py blob SHA-1 mismatch: {blob_sha1} != {EXPECTED_PREFLIGHT_BLOB_SHA1}"
    )
    return blob_sha1


def per_root_metric_vectors(
    data_eval: dict[str, Any],
    pred: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Compute strictly independent-root-indexed metric vectors of length N."""
    H = data_eval["H"]
    H_hat = pred["H_hat"]
    N = H.shape[0]
    recon = np.array([reconstruction_r2(H[i], H_hat[i]) for i in range(N)], dtype=np.float64)
    causal = np.array(
        [causal_fidelity_score(np.array([data_eval["dy_true"][i]]), np.array([pred["dy_pred"][i]])) for i in range(N)],
        dtype=np.float64,
    )
    abstain = np.asarray(pred["abstain"], dtype=bool)
    trans_true = np.asarray(data_eval["trans_label"], dtype=np.int64)
    trans_pred = np.asarray(pred["trans_pred"], dtype=np.int64)
    sem_ok = np.where(abstain, 0.0, (trans_pred == trans_true).astype(np.float64))
    y_corr = np.asarray(data_eval["is_correct"], dtype=np.float64)
    p_corr = np.clip(np.asarray(pred["p_correct"], dtype=np.float64), 0.0, 1.0)
    brier_loss = (p_corr - y_corr) ** 2
    return {
        "recon_r2": recon,
        "sem_val": sem_ok,
        "causal_f_delta": causal,
        "abstain": abstain.astype(np.float64),
        "brier_loss": brier_loss,
        "one_minus_brier": 1.0 - brier_loss,
        "p_correct": p_corr,
        "y_correct": y_corr,
    }


def selective_risk_curve(y_true: np.ndarray, p_correct: np.ndarray, abstain: np.ndarray) -> dict[str, float]:
    """Compute selective error rate at standard coverage points over accepted roots."""
    acc_mask = ~np.asarray(abstain, dtype=bool)
    conf = np.maximum(p_correct, 1.0 - p_correct)
    out: dict[str, float] = {"accepted_coverage": float(np.mean(acc_mask))}
    if np.sum(acc_mask) == 0:
        for cov in (50, 60, 70, 80, 100):
            out[f"risk_at_{cov}pct"] = 1.0
        return out
    y_a = y_true[acc_mask]
    c_a = conf[acc_mask]
    pred_a = (p_correct[acc_mask] >= 0.5).astype(np.float64)
    err_a = (pred_a != y_a).astype(np.float64)
    order = np.argsort(-c_a)
    for cov in (50, 60, 70, 80, 100):
        k = max(1, int(round(len(order) * (cov / 100.0))))
        out[f"risk_at_{cov}pct"] = round(float(np.mean(err_a[order[:k]])), 5)
    return out


def summarize_arch_observer(
    arm_key: str,
    method: str,
    data_eval: dict[str, Any],
    vecs: dict[str, np.ndarray],
    pred: dict[str, Any],
    *,
    cost_ms_per_root: float,
    train_s: float,
    core_params: int,
) -> dict[str, Any]:
    obs = np.asarray(data_eval["observable_support"], dtype=bool)
    unobs = ~obs
    cal_all = mam02_frontier.compute_ece_and_brier(vecs["y_correct"], vecs["p_correct"])
    cal_obs = mam02_frontier.compute_ece_and_brier(vecs["y_correct"][obs], vecs["p_correct"][obs])
    sel_all = selective_risk_curve(vecs["y_correct"], vecs["p_correct"], vecs["abstain"] > 0.5)

    obs_recon = float(np.mean(vecs["recon_r2"][obs]))
    obs_sem = float(np.mean(vecs["sem_val"][obs]))
    obs_causal = float(np.mean(vecs["causal_f_delta"][obs]))
    all_recon = float(np.mean(vecs["recon_r2"]))
    all_sem = float(np.mean(vecs["sem_val"]))
    all_causal = float(np.mean(vecs["causal_f_delta"]))

    # Non-compensatory floor status (evaluated on observable B1-B3 support for Positron comparison).
    if method == "CTRL_exact_adjoint_symbolic":
        obs_floor_status = "SYMBOLIC_UPPER_BOUND_EXCLUDED"
    elif method == "CTRL_permuted_intrinsic_sham":
        obs_floor_status = "SHAM_TRAP_CONTROL"
    elif obs_sem >= FLOOR_MIN_SEM_VAL and obs_causal >= FLOOR_MIN_CAUSAL and cost_ms_per_root <= FLOOR_MAX_COST_MS:
        obs_floor_status = "FEASIBLE_PASS_FLOORS"
    else:
        obs_floor_status = "INFEASIBLE_NON_COMPENSATORY"

    return {
        "arm_key": arm_key,
        "method": method,
        "n_roots_pooled": int(len(obs)),
        "n_roots_observable": int(np.sum(obs)),
        "n_roots_unobservable": int(np.sum(unobs)),
        "pooled": {
            "recon_r2": round(all_recon, 5),
            "sem_val": round(all_sem, 5),
            "causal_f_delta": round(all_causal, 5),
            "recon_minus_causal": round(all_recon - all_causal, 5),
            "abstain_rate": round(float(np.mean(vecs["abstain"])), 5),
            "brier": round(cal_all["brier"], 5),
            "ece": round(cal_all["ece"], 5),
            "selective_risk": sel_all,
        },
        "observable_support": {
            "recon_r2": round(obs_recon, 5),
            "sem_val": round(obs_sem, 5),
            "causal_f_delta": round(obs_causal, 5),
            "recon_minus_causal": round(obs_recon - obs_causal, 5),
            "abstain_rate": round(float(np.mean(vecs["abstain"][obs])), 5),
            "brier": round(cal_obs["brier"], 5),
            "ece": round(cal_obs["ece"], 5),
            "floor_status": obs_floor_status,
        },
        "unobservable_b4": {
            "abstention_rate": round(float(np.mean(vecs["abstain"][unobs])), 5) if np.any(unobs) else None,
            "false_accept_rate": round(float(1.0 - np.mean(vecs["abstain"][unobs])), 5) if np.any(unobs) else None,
        },
        "hardware_cost": {
            "core_params": int(core_params),
            "code_bytes": round(float(pred["code_bytes"]), 2),
            "mean_l0": round(float(pred["mean_l0"]), 3),
            "train_seconds": round(float(train_s), 5),
            "eval_cost_ms_per_root": round(float(cost_ms_per_root), 5),
        },
    }


def compute_interaction_table(
    vecs_by_arch: dict[str, dict[str, dict[str, np.ndarray]]],
    obs_masks_by_arch: dict[str, np.ndarray],
    *,
    method_pairs: tuple[tuple[str, str], ...] = (
        ("BAE_transition_obs", "SAE_static_recon"),
        ("POSITRON_bidir_obs", "SAE_static_recon"),
        ("POSITRON_bidir_obs", "BAE_transition_obs"),
        ("BAE_transition_obs", "CTRL_shuffled_visit"),
        ("POSITRON_bidir_obs", "CTRL_shuffled_visit"),
    ),
    metrics: tuple[str, ...] = ("recon_r2", "sem_val", "causal_f_delta", "one_minus_brier"),
    n_boot: int = 10000,
    seed: int = 20261226,
) -> list[dict[str, Any]]:
    """Compute paired root-level observer × architecture interaction contrasts."""
    arch_pairs = (
        ("30m_q2_ord", "30m_q1_ord"),
        ("30m_q1_ord", "stock_qwen08b"),
        ("30m_q2_ord", "stock_qwen08b"),
    )
    rows: list[dict[str, Any]] = []
    raw_pvals: list[float] = []
    for a_hi, a_lo in arch_pairs:
        conf_key = f"{a_hi}_vs_{a_lo}"
        conf_status = COMPARISON_CONFOUND_MATRIX[conf_key]
        mask = obs_masks_by_arch[a_hi] & obs_masks_by_arch[a_lo]
        for m1, m2 in method_pairs:
            for met in metrics:
                d_hi = vecs_by_arch[a_hi][m1][met][mask] - vecs_by_arch[a_hi][m2][met][mask]
                d_lo = vecs_by_arch[a_lo][m1][met][mask] - vecs_by_arch[a_lo][m2][met][mask]
                # Interaction: (Y(a_hi, m1) - Y(a_hi, m2)) - (Y(a_lo, m1) - Y(a_lo, m2))
                cid = f"({m1}-{m2})_x_({a_hi}-{a_lo})__{met}"
                stat = eval_stats.summarize_paired_contrast(
                    cid,
                    d_hi.tolist(),
                    d_lo.tolist(),
                    seed=seed,
                )
                ci_lo, ci_hi = stat["bootstrap_95_ci"]
                ex_zero = bool((ci_lo > 1e-12) or (ci_hi < -1e-12))
                rows.append({
                    "contrast_id": cid,
                    "arch_hi": a_hi,
                    "arch_lo": a_lo,
                    "method_1": m1,
                    "method_2": m2,
                    "metric": met,
                    "subset": "observable_support_B1_B3",
                    "n_roots": int(np.sum(mask)),
                    "confound_status": conf_status,
                    "delta_arch_hi": round(float(np.mean(d_hi)), 5),
                    "delta_arch_lo": round(float(np.mean(d_lo)), 5),
                    "interaction_mean": round(float(stat["mean_diff"]), 5),
                    "ci95_low": round(float(ci_lo), 5),
                    "ci95_high": round(float(ci_hi), 5),
                    "excludes_zero": ex_zero,
                    "wins": int(stat["wins"]),
                    "ties": int(stat["ties"]),
                    "losses": int(stat["losses"]),
                    "sign_p_two_sided": float(stat["two_sided_sign_p"]),
                })
                raw_pvals.append(float(stat["two_sided_sign_p"]))

    holm = eval_stats.holm_bonferroni(raw_pvals)
    for row, hp in zip(rows, holm):
        row["holm_p_two_sided"] = round(float(hp), 6)
    return rows


def compute_mam02_3d_frontier(
    vecs_by_method: dict[str, dict[str, np.ndarray]],
    cost_ms_by_method: dict[str, float],
    obs_mask: np.ndarray,
    *,
    y_axis_metric: str = "causal_f_delta",
    n_boot: int = 4000,
    seed: int = 20261226,
) -> dict[str, Any]:
    """Run non-compensatory 3D MAM-02 simultaneous frontier over deployable methods."""
    deploy = [m for m in DEPLOYABLE_METHODS if m in vecs_by_method and m != "CTRL_permuted_intrinsic_sham"]
    eligible: list[str] = []
    disqualified: dict[str, str] = {}
    pts: dict[str, np.ndarray] = {}

    candidates: dict[str, dict[str, Any]] = {}
    for m in deploy:
        r_vec = vecs_by_method[m]["recon_r2"][obs_mask]
        s_vec = vecs_by_method[m]["sem_val"][obs_mask]
        c_vec = vecs_by_method[m]["causal_f_delta"][obs_mask]
        y_vec = vecs_by_method[m][y_axis_metric][obs_mask]
        cost_ms = float(cost_ms_by_method[m])
        feas = bool(
            float(np.mean(s_vec)) >= FLOOR_MIN_SEM_VAL
            and float(np.mean(c_vec)) >= FLOOR_MIN_CAUSAL
            and cost_ms <= FLOOR_MAX_COST_MS
        )
        if feas:
            eligible.append(m)
        else:
            disqualified[m] = "INFEASIBLE_NON_COMPENSATORY"
        mat = np.column_stack([r_vec, y_vec, np.full_like(r_vec, -cost_ms)])
        candidates[m] = {
            "per_root_F": mat.tolist(),
            "feasible": feas,
            "meta": {"cost_ms_per_root": cost_ms},
        }

    neighborhood = {m: [o for o in eligible if o != m] for m in eligible}
    res = mam02_frontier.analyze_mam02_frontier(
        candidates,
        neighborhood,
        coord_names=("recon_r2", y_axis_metric, "neg_cost_ms"),
        alpha=0.05,
        seed=seed,
    ) if candidates else {"point_global_frontier": [], "certified_global_frontier": [], "pairwise_simultaneous_differences": {}}

    return {
        "y_axis_metric": y_axis_metric,
        "n_roots": int(np.sum(obs_mask)),
        "eligible_methods": eligible,
        "disqualified_methods": disqualified,
        "point_frontier": res.get("point_global_frontier", []),
        "certified_global_frontier": res.get("certified_global_frontier", []),
        "pairwise_simultaneous_differences": res.get("pairwise_simultaneous_differences", {}),
    }


def _to_dec_str(x: float) -> str:
    v = max(-1.0, min(1.0, float(x)))
    return f"{v:.6f}"


def run_evalmath_preflight_parity(
    contrast_name: str,
    unit_ids: list[str],
    target_diffs: list[float],
    sham_diffs: list[float],
    *,
    planned_comparisons: int = 5,
    confirm_units_planned: int = 64,
    scientific_min_effect: float = 0.05,
    target_effect: float | None = None,
    measurement_resolution: float = 0.01,
) -> dict[str, Any]:
    """Run unmodified evalmath_preflight.py via both direct import and CLI subprocess."""
    blob_sha1 = verify_preflight_blob_sha1()
    mean_eff = float(np.mean(target_diffs))
    t_eff = max(0.0, mean_eff) if target_effect is None else float(target_effect)
    spec = {
        "schema_version": 1,
        "experiment_id": contrast_name,
        "independent_unit": "independent_stagecraft_quad_root",
        "alpha": "0.05",
        "scientific_min_effect": _to_dec_str(scientific_min_effect),
        "target_effect": _to_dec_str(t_eff),
        "measurement_resolution": _to_dec_str(measurement_resolution),
        "sham_quantile": "0.95",
        "sham_confidence": "0.95",
        "planned_comparisons": int(planned_comparisons),
        "confirm_units_planned": int(confirm_units_planned),
        "pilot_from_development_only": True,
        "heldout_sealed": True,
        "units_independent": True,
        "pilot": [
            {
                "unit_id": str(uid),
                "paired_effect": _to_dec_str(td),
                "sham_effects": [_to_dec_str(sd)],
            }
            for uid, td, sd in zip(unit_ids, target_diffs, sham_diffs)
        ],
    }
    in_proc = evalmath_preflight.report_view(evalmath_preflight.preflight(spec))
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump(spec, tf)
        tmp_path = Path(tf.name)
    try:
        proc = subprocess.run(
            [sys.executable, str(PREFLIGHT_PATH), "--pilot", str(tmp_path), "--strict", "--report"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    finally:
        tmp_path.unlink(missing_ok=True)
    cli_obj = json.loads(proc.stdout) if proc.stdout.strip().startswith("{") else {"raw": proc.stdout[:300]}
    parity = (
        cli_obj.get("statistical_gate") == in_proc.get("statistical_gate")
        and cli_obj.get("verdict") == in_proc.get("verdict")
        and cli_obj.get("confirmation_authorized") == in_proc.get("confirmation_authorized")
    )
    return {
        "contrast_name": contrast_name,
        "evalmath_preflight_blob_sha1": blob_sha1,
        "verdict": in_proc.get("verdict"),
        "pilot_observation": in_proc.get("pilot_observation"),
        "statistical_gate": in_proc.get("statistical_gate"),
        "reasons": in_proc.get("reasons", []),
        "confirmation_authorized": bool(in_proc.get("confirmation_authorized", False)),
        "strict_exit_code": int(proc.returncode),
        "cli_subprocess_parity": bool(parity),
        "n_roots": len(target_diffs),
        "mean_pilot_effect": round(float(in_proc.get("mean_pilot_effect", mean_eff)), 5),
        "observed_worst_sham": round(float(in_proc.get("observed_worst_sham", 0.0)), 5),
        "upper_sham_quantile": in_proc.get("upper_sham_quantile"),
        "order_statistic_rank": in_proc.get("order_statistic_rank"),
    }
