"""EvalMath MAM-02 (§7.2-7.3) simultaneous paired-difference 3D frontier & paired root statistics.

Cross-referenced to MoralityLabAI/EvalMath PR #149 @ dc5a0d28b731c2d25cfff02d5b08ec0062767577
and MoralityLabAI/BPD BLC-16 @ 1b1b92b0dd49b9bfb941a6f0fbf4ea2cd75029ed.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np


def exact_two_sided_sign_p(diffs: list[float] | np.ndarray, tol: float = 1e-12) -> tuple[int, int, int, float]:
    arr = [float(x) for x in diffs]
    wins = sum(1 for d in arr if d > tol)
    losses = sum(1 for d in arr if d < -tol)
    ties = len(arr) - wins - losses
    n = wins + losses
    if n == 0:
        return wins, ties, losses, 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, j) for j in range(k + 1)) / (2.0 ** n)
    return wins, ties, losses, float(min(1.0, 2.0 * tail))


def holm_bonferroni(p_values: list[float]) -> list[float]:
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p_values[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def paired_root_bootstrap_ci(
    diffs: list[float] | np.ndarray, n_boot: int = 20000, seed: int = 20261225
) -> tuple[float, float]:
    arr = np.asarray(diffs, dtype=np.float64)
    n = arr.shape[0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def summarize_paired_contrast(
    name: str,
    treatment_per_root: list[float] | np.ndarray,
    control_per_root: list[float] | np.ndarray,
    seed: int = 20261225,
) -> dict[str, Any]:
    a = np.asarray(treatment_per_root, dtype=np.float64)
    b = np.asarray(control_per_root, dtype=np.float64)
    diffs = a - b
    wins, ties, losses, sign_p = exact_two_sided_sign_p(diffs)
    ci_lo, ci_hi = paired_root_bootstrap_ci(diffs, seed=seed)
    return {
        "contrast": name,
        "n_roots": int(len(diffs)),
        "treatment_mean": round(float(a.mean()), 6),
        "control_mean": round(float(b.mean()), 6),
        "mean_diff": round(float(diffs.mean()), 6),
        "std_diff": round(float(diffs.std(ddof=1)) if len(diffs) >= 2 else 0.0, 6),
        "bootstrap_95_ci": [round(ci_lo, 6), round(ci_hi, 6)],
        "wins": int(wins),
        "ties": int(ties),
        "losses": int(losses),
        "two_sided_sign_p": round(float(sign_p), 6),
    }


def simultaneous_paired_diff_intervals(
    y_mat: np.ndarray,
    x_mat: np.ndarray,
    *,
    alpha: float = 0.05,
    n_boot: int = 20000,
    seed: int = 20261225,
) -> dict[str, Any]:
    """Simultaneous Bonferroni-adjusted paired root-bootstrap intervals for F_j(y) - F_j(x) (MAM-02 §7.3)."""
    diffs = np.asarray(y_mat, dtype=np.float64) - np.asarray(x_mat, dtype=np.float64)
    n, k = diffs.shape
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs[idx].mean(axis=1)

    q_lo = alpha / (2.0 * k)
    q_hi = 1.0 - q_lo
    los = np.quantile(boot_means, q_lo, axis=0)
    his = np.quantile(boot_means, q_hi, axis=0)
    means = diffs.mean(axis=0)

    tol = 1e-12
    if bool(np.all(los >= -tol) and np.any(los > tol)):
        status = "CERTIFIED_DOMINATES"
    elif bool(np.any(his < -tol)):
        status = "CANNOT_DOMINATE"
    else:
        status = "UNRESOLVED"

    return {
        "n_roots": int(n),
        "alpha_family": float(alpha),
        "per_coord_quantile": [round(float(q_lo), 6), round(float(q_hi), 6)],
        "mean_diff": [round(float(v), 6) for v in means],
        "simultaneous_ci_low": [round(float(v), 6) for v in los],
        "simultaneous_ci_high": [round(float(v), 6) for v in his],
        "dominance_status": status,
    }


def analyze_mam02_frontier(
    candidates: dict[str, dict[str, Any]],
    neighborhood: dict[str, list[str]],
    *,
    coord_names: tuple[str, str, str] = (
        "one_minus_brier",
        "one_minus_accepted_fcr",
        "neg_measurement_cost_ms",
    ),
    alpha: float = 0.05,
    seed: int = 20261225,
) -> dict[str, Any]:
    """Compute MAM-02 point Pareto frontier + simultaneous paired finite-sample certified frontier."""
    names = sorted(candidates.keys())
    feasible_names = [m for m in names if candidates[m].get("feasible", True)]
    infeasible_names = [m for m in names if not candidates[m].get("feasible", True)]
    mats = {m: np.asarray(candidates[m]["per_root_F"], dtype=np.float64) for m in names}
    means = {m: mats[m].mean(axis=0) for m in names}

    def _point_dominates(a: str, b: str, tol: float = 1e-12) -> bool:
        va, vb = means[a], means[b]
        return bool(np.all(va >= vb - tol) and np.any(va > vb + tol))

    point_global_nondominated = [
        m for m in feasible_names if not any(_point_dominates(o, m) for o in feasible_names if o != m)
    ]

    pairwise: dict[str, dict[str, Any]] = {}
    pair_idx = 0
    for y in feasible_names:
        for x in feasible_names:
            if y == x:
                continue
            pair_idx += 1
            pairwise[f"{y}__vs__{x}"] = simultaneous_paired_diff_intervals(
                mats[y], mats[x], alpha=alpha, seed=seed + pair_idx * 17
            )

    cert_dominated_by: dict[str, list[str]] = {m: [] for m in feasible_names}
    unresolved_against: dict[str, list[str]] = {m: [] for m in feasible_names}
    for m in feasible_names:
        for o in feasible_names:
            if o == m:
                continue
            st = pairwise[f"{o}__vs__{m}"]["dominance_status"]
            if st == "CERTIFIED_DOMINATES":
                cert_dominated_by[m].append(o)
            elif st == "UNRESOLVED":
                unresolved_against[m].append(o)

    cert_global_frontier = [m for m in feasible_names if not cert_dominated_by[m]]

    # Local neighborhood status (MAM-02 §7.2)
    local_status: dict[str, dict[str, Any]] = {}
    for m in feasible_names:
        nbrs = [n for n in neighborhood.get(m, []) if n in feasible_names and n != m]
        dom_by_nbr = [o for o in nbrs if pairwise[f"{o}__vs__{m}"]["dominance_status"] == "CERTIFIED_DOMINATES"]
        unres_nbr = [o for o in nbrs if pairwise[f"{o}__vs__{m}"]["dominance_status"] == "UNRESOLVED"]
        local_status[m] = {
            "neighbors_examined": nbrs,
            "locally_nondominated_certified": len(dom_by_nbr) == 0,
            "local_dominators": dom_by_nbr,
            "local_unresolved": unres_nbr,
            "globally_nondominated_certified": len(cert_dominated_by[m]) == 0,
            "global_dominators": cert_dominated_by[m],
        }

    return {
        "schema": "EvalMath-MAM-02-Frontier/v1",
        "coord_names": list(coord_names),
        "feasible_candidates": feasible_names,
        "infeasible_candidates": infeasible_names,
        "candidate_means": {
            m: {coord_names[j]: round(float(means[m][j]), 6) for j in range(len(coord_names))}
            for m in names
        },
        "point_global_nondominated": point_global_nondominated,
        "certified_global_frontier": cert_global_frontier,
        "certified_dominated_by": cert_dominated_by,
        "unresolved_against": unresolved_against,
        "local_neighborhood_status": local_status,
        "pairwise_simultaneous_intervals": pairwise,
    }


def to_rational_str(x: float, denom: int = 10000) -> str:
    clamped = max(-1.0, min(1.0, float(x)))
    num = int(round(clamped * denom))
    f = Fraction(num, denom)
    return f"{f.numerator}/{f.denominator}" if f.denominator != 1 else str(f.numerator)


def run_evalmath_preflight(
    *,
    evalmath_preflight_py: Path,
    experiment_id: str,
    unit_ids: list[str],
    paired_effects: list[float],
    sham_matrix_draws_by_root: list[list[float]],
    scientific_min_effect: str = "0.02",
    target_effect: str = "0.05",
    measurement_resolution: str = "1/1000",
    planned_comparisons: int = 4,
    confirm_units_planned: int = 72,
    out_input_json: Path,
    out_report_json: Path,
) -> dict[str, Any]:
    """Invoke frozen upstream EvalMath preflight.py --pilot ... --out ... --strict --report."""
    n_roots = len(unit_ids)
    pilot_rows = []
    for i in range(n_roots):
        shams_i = [to_rational_str(draw[i]) for draw in sham_matrix_draws_by_root]
        pilot_rows.append({
            "unit_id": unit_ids[i],
            "paired_effect": to_rational_str(paired_effects[i]),
            "sham_effects": shams_i,
        })

    payload = {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "independent_unit": "procedural_task_root",
        "alpha": "0.05",
        "scientific_min_effect": scientific_min_effect,
        "target_effect": target_effect,
        "measurement_resolution": measurement_resolution,
        "sham_quantile": "0.95",
        "sham_confidence": "0.95",
        "planned_comparisons": int(planned_comparisons),
        "confirm_units_planned": int(confirm_units_planned),
        "pilot_from_development_only": True,
        "heldout_sealed": True,
        "units_independent": True,
        "pilot": pilot_rows,
    }
    out_input_json.parent.mkdir(parents=True, exist_ok=True)
    out_input_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    proc = subprocess.run(
        [
            sys.executable,
            str(evalmath_preflight_py),
            "--pilot",
            str(out_input_json),
            "--out",
            str(out_report_json),
            "--strict",
            "--report",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode not in (0, 2) or not out_report_json.is_file():
        raise RuntimeError(
            f"EvalMath preflight.py failed (rc={proc.returncode}): {proc.stderr}\n{proc.stdout}"
        )
    rep = json.loads(out_report_json.read_text(encoding="utf-8"))
    rep["_strict_exit_code"] = int(proc.returncode)
    out_report_json.write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return rep
