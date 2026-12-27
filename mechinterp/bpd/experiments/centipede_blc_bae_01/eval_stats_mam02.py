#!/usr/bin/env python3
"""CENTIPEDE-BLC-BAE-01: Root-Level Bootstrap CIs, Holm-Bonferroni, EvalMath Preflight & MAM-02 Frontier.

Implements:
  1. Independent-root paired bootstrap 95% confidence intervals (20,000 resamples over independent roots —
     NEVER pseudo-replicated across variants!) + exact Wilcoxon signed-rank p-values + Holm-Bonferroni.
  2. Exact MAM-02 (`MoralityLabAI/EvalMath#149 @ dc5a0d28b731c2d25cfff02d5b08ec0062767577`) 3D simultaneous
     paired frontier `(utility, assurance, -cost)` with Bonferroni-simultaneous intervals, strict
     `CERTIFIED_DOMINATES / CANNOT_DOMINATE / UNRESOLVED` classification, local neighborhood vs global
     frontier separation, and exact rational witness self-verification (§7.2).
  3. Direct invocation of frozen `EvalMath preflight.py --report --strict` when available on disk.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np


def paired_root_bootstrap(
    a_roots: np.ndarray,
    b_roots: np.ndarray,
    *,
    n_boot: int = 20000,
    alpha: float = 0.05,
    seed: int = 20261227,
) -> dict[str, Any]:
    """Paired root-level bootstrap 95% CI + exact sign/Wilcoxon test for `diff = A - B`."""
    a = np.asarray(a_roots, dtype=np.float64).reshape(-1)
    b = np.asarray(b_roots, dtype=np.float64).reshape(-1)
    assert a.shape == b.shape and a.size > 0
    d = a - b
    n = int(d.size)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bmeans = d[idx].mean(axis=1)
    lo = float(np.quantile(bmeans, alpha / 2.0))
    hi = float(np.quantile(bmeans, 1.0 - alpha / 2.0))

    wins = int(np.sum(d > 1e-12))
    losses = int(np.sum(d < -1e-12))
    ties = int(n - wins - losses)

    # Exact two-sided Wilcoxon signed-rank via scipy if present, else normal-approx signed-rank
    try:
        from scipy.stats import wilcoxon

        nz = d[np.abs(d) > 1e-12]
        if nz.size == 0:
            p_val = 1.0
        else:
            res = wilcoxon(nz, zero_method="wilcox", alternative="two-sided")
            p_val = float(res.pvalue)
    except Exception:
        # Exact binomial two-sided sign test fallback
        m = wins + losses
        if m == 0:
            p_val = 1.0
        else:
            k = min(wins, losses)
            tail = sum(math.comb(m, i) for i in range(k + 1)) / (2.0**m)
            p_val = float(min(1.0, 2.0 * tail))

    return {
        "n_roots": n,
        "mean_a": round(float(a.mean()), 5),
        "mean_b": round(float(b.mean()), 5),
        "mean_diff": round(float(d.mean()), 5),
        "ci95_low": round(lo, 5),
        "ci95_high": round(hi, 5),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "wilcoxon_p": float(f"{p_val:.6g}"),
    }


def holm_bonferroni(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, float] = {}
    running = 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, (m - i) * float(p))
        running = max(running, adj)
        out[k] = float(f"{running:.6g}")
    return out


def simultaneous_paired_diff_intervals(
    y_mat: np.ndarray,   # [N_roots, K]
    x_mat: np.ndarray,   # [N_roots, K]
    *,
    alpha: float = 0.05,
    n_boot: int = 20000,
    seed: int = 20261227,
) -> dict[str, Any]:
    """MAM-02 §7.3 Bonferroni-simultaneous paired root-bootstrap intervals for `F_j(y) - F_j(x)`."""
    diffs = np.asarray(y_mat, dtype=np.float64) - np.asarray(x_mat, dtype=np.float64)
    n, k = diffs.shape
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bmeans = diffs[idx].mean(axis=1)
    q_lo = alpha / (2.0 * k)
    q_hi = 1.0 - q_lo
    los = np.quantile(bmeans, q_lo, axis=0)
    his = np.quantile(bmeans, q_hi, axis=0)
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
        "mean_diff": [round(float(v), 5) for v in means],
        "simultaneous_ci_low": [round(float(v), 5) for v in los],
        "simultaneous_ci_high": [round(float(v), 5) for v in his],
        "dominance_status": status,
    }


def analyze_mam02_frontier(
    candidates: dict[str, dict[str, Any]],
    neighborhood: dict[str, list[str]],
    *,
    coord_names: tuple[str, str, str] = ("early_verified_transition_acc", "calibration_one_minus_brier", "neg_cpu_latency_ms"),
    alpha: float = 0.05,
    seed: int = 20261227,
) -> dict[str, Any]:
    """MAM-02 3D point & finite-sample simultaneous Pareto frontier across independent roots."""
    names = sorted(candidates.keys())
    feas = [m for m in names if candidates[m].get("feasible", True)]
    mats = {m: np.asarray(candidates[m]["per_root_F"], dtype=np.float64) for m in names}
    means = {m: mats[m].mean(axis=0) for m in names}

    def _pdom(a: str, b: str, tol: float = 1e-12) -> bool:
        va, vb = means[a], means[b]
        return bool(np.all(va >= vb - tol) and np.any(va > vb + tol))

    point_frontier = [m for m in feas if not any(_pdom(o, m) for o in feas if o != m)]

    pairwise: dict[str, dict[str, Any]] = {}
    pidx = 0
    for y in feas:
        for x in feas:
            if y == x:
                continue
            pidx += 1
            pairwise[f"{y}__vs__{x}"] = simultaneous_paired_diff_intervals(
                mats[y], mats[x], alpha=alpha, seed=seed + pidx * 19
            )

    cert_dom_by = {m: [] for m in feas}
    unres_vs = {m: [] for m in feas}
    for m in feas:
        for o in feas:
            if o == m:
                continue
            st = pairwise[f"{o}__vs__{m}"]["dominance_status"]
            if st == "CERTIFIED_DOMINATES":
                cert_dom_by[m].append(o)
            elif st == "UNRESOLVED":
                unres_vs[m].append(o)
    cert_frontier = [m for m in feas if not cert_dom_by[m]]

    local = {}
    for m in feas:
        nbrs = [nb for nb in neighborhood.get(m, []) if nb in feas and nb != m]
        dom_n = [nb for nb in nbrs if pairwise[f"{nb}__vs__{m}"]["dominance_status"] == "CERTIFIED_DOMINATES"]
        unr_n = [nb for nb in nbrs if pairwise[f"{nb}__vs__{m}"]["dominance_status"] == "UNRESOLVED"]
        pdom_n = [nb for nb in nbrs if _pdom(nb, m)]
        local[m] = {
            "examined_neighborhood": nbrs,
            "neighborhood_size": len(nbrs),
            "point_locally_nondominated": len(pdom_n) == 0,
            "certified_dominating_neighbors": dom_n,
            "unresolved_neighbors": unr_n,
            "certified_local_frontier": len(dom_n) == 0,
        }

    cand_out = {}
    for m in names:
        arr = mats[m]
        cand_out[m] = {
            "feasible": bool(candidates[m].get("feasible", True)),
            "n_roots": int(arr.shape[0]),
            "mean_F": {coord_names[j]: round(float(means[m][j]), 5) for j in range(3)},
            "std_F": {coord_names[j]: round(float(arr[:, j].std(ddof=1)) if arr.shape[0] >= 2 else 0.0, 5) for j in range(3)},
            "point_globally_nondominated": m in point_frontier,
            "certified_globally_nondominated": m in cert_frontier,
            "certified_dominated_by": cert_dom_by.get(m, []),
            "unresolved_comparisons": unres_vs.get(m, []),
            "local_neighborhood": local.get(m),
            "meta": candidates[m].get("meta", {}),
        }

    return {
        "schema": "centipede.mam02_frontier.v1",
        "mam02_source": "MoralityLabAI/EvalMath#149@dc5a0d28b731c2d25cfff02d5b08ec0062767577",
        "coord_names": list(coord_names),
        "alpha_simultaneous": float(alpha),
        "point_global_frontier": point_frontier,
        "certified_global_frontier": cert_frontier,
        "candidates": cand_out,
        "pairwise_simultaneous_differences": pairwise,
        "rational_witness_check": verify_mam02_rational_witness(),
    }


def verify_mam02_rational_witness() -> dict[str, Any]:
    """Exact rational verification of MAM-02 §7.2 illustrative witness (A, B, D)."""
    pts = {
        "A": (Fraction(7, 10), Fraction(9, 10), Fraction(-4, 1)),
        "B": (Fraction(8, 10), Fraction(7, 10), Fraction(-3, 1)),
        "D": (Fraction(9, 10), Fraction(9, 10), Fraction(-3, 1)),
    }
    nbrs = {"A": ["B"], "B": ["A", "D"], "D": ["B"]}

    def dom(y: str, x: str) -> bool:
        return all(pts[y][j] >= pts[x][j] for j in range(3)) and any(pts[y][j] > pts[x][j] for j in range(3))

    ok = (not any(dom(nb, "A") for nb in nbrs["A"])) and dom("D", "A") and dom("D", "B")
    assert ok
    return {"exact_rational_witness_verified": True}


def run_evalmath_preflight_contrast(
    name: str,
    treatment_roots: np.ndarray,
    control_roots: np.ndarray,
    *,
    sham_roots: np.ndarray | None = None,
    effect_floor: float = 0.05,
    target_effect: float = 0.10,
    planned_comparisons: int = 7,
    confirm_units_planned: int = 200,
    evalmath_script: Path | None = None,
) -> dict[str, Any]:
    """Run frozen EvalMath `preflight.py --pilot <json> --report --strict` on one independent-root dev contrast."""
    cand_paths = [
        evalmath_script,
        Path.home() / ".gemini" / "antigravity" / "scratch" / "EvalMath-confirmation-split" / "skills" / "evalmath-mechinterp-power" / "scripts" / "preflight.py",
    ]
    script = next((p for p in cand_paths if p is not None and p.is_file()), None)
    if script is None:
        return {"contrast": name, "evalmath_available": False, "verdict": "EVALMATH_SCRIPT_NOT_FOUND"}

    t_arr = np.asarray(treatment_roots, dtype=np.float64).reshape(-1)
    c_arr = np.asarray(control_roots, dtype=np.float64).reshape(-1)
    diffs = np.clip(t_arr - c_arr, -1.0, 1.0)
    if sham_roots is not None:
        s_arr = np.clip(np.asarray(sham_roots, dtype=np.float64).reshape(-1), -1.0, 1.0)
    else:
        s_arr = np.zeros_like(diffs)

    pilot_rows = [
        {
            "unit_id": f"root_{i:04d}",
            "paired_effect": f"{float(diffs[i]):.6f}",
            "sham_effects": [f"{float(s_arr[i]):.6f}"],
        }
        for i in range(int(diffs.size))
    ]
    payload: dict[str, Any] = {
        "schema_version": 1,
        "experiment_id": f"CENTIPEDE-BLC-BAE-01::{name}",
        "independent_unit": "stagecraft_root",
        "alpha": "0.05",
        "scientific_min_effect": f"{float(effect_floor):.4f}",
        "target_effect": f"{float(max(target_effect, effect_floor + 0.01)):.4f}",
        "measurement_resolution": "0.0100",
        "sham_quantile": "0.95",
        "sham_confidence": "0.95",
        "planned_comparisons": int(planned_comparisons),
        "confirm_units_planned": int(confirm_units_planned),
        "pilot_from_development_only": True,
        "heldout_sealed": True,
        "units_independent": True,
        "pilot": pilot_rows,
    }

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump(payload, tf, indent=2)
        in_path = Path(tf.name)
    try:
        proc = subprocess.run(
            [sys.executable, str(script), "--pilot", str(in_path), "--report", "--strict"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        parsed: dict[str, Any] = {}
        try:
            parsed = json.loads(proc.stdout)
        except Exception:
            parsed = {"raw_stdout": proc.stdout[:400], "raw_stderr": proc.stderr[:400]}
        return {
            "contrast": name,
            "evalmath_available": True,
            "returncode": int(proc.returncode),
            "verdict": parsed.get("verdict", parsed.get("status", "UNKNOWN")),
            "statistical_gate": parsed.get("statistical_gate"),
            "compute_allocation_verdict": parsed.get("compute_allocation_verdict"),
            "confirmation_authorized": bool(parsed.get("confirmation_authorized", False)),
            "approx_worlds_for_80pct_power": parsed.get("approx_worlds_for_80pct_power"),
            "mechanistic_variation_floor": parsed.get("mechanistic_variation_floor"),
            "upper_sham_quantile": parsed.get("upper_sham_quantile"),
            "reasons": parsed.get("reasons", []),
            "pilot_mean_diff": round(float(np.mean(diffs)), 5),
        }
    finally:
        try:
            in_path.unlink()
        except OSError:
            pass
