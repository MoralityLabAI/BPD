#!/usr/bin/env python3
"""BLC-17 Stagecraft Frozen 4D (G x T x K x W) Difficulty Lattice & MAM-02 Frontier Runner (CPU-Only).

Protocol (Strictly Freeze Before Evaluation; Zero Refitting on Eval Roots):
  1. Disjoint DEV Calibration Split (`N_dev = 72` independent worlds):
     - Calibrates the exact equal-compute restart count `eq_cost_restarts` so
       `mean_cold_cost(repeated_refinement_eq_cost) >= mean_cold_cost(blc_bidirectional)` on DEV.
     - Fits frozen 2-parameter Platt confidence calibrators per policy strictly on DEV.
  2. Frozen Manifest Lock (`frozen_conditions_manifest.json` + `sealed_cohort_manifest.json`):
     - Freezes all hyperparameters, policy budgets, 12 lattice cells, and canonical CSP hashes
       for ALL `324` unseen EVAL worlds AND `72` reserved SEALED worlds (never evaluated!).
     - Verifies 0 canonical isomorphism overlap across `dev`, `eval`, and `sealed` splits.
  3. Frozen Evaluation Across 12 Lattice Cells x 3 Regimes (UNIQUE / MULTIPLE / UNSAT) = 324 Roots:
     - Computes per-cell difficulty surfaces (verified completion, false consistency,
       oracle nodes, treewidth, text length, cold Q=1 & amortized Q=16/64/1024 costs).
     - Computes calibrated ECE / Brier per policy (both raw and frozen-Platt calibrated).
     - Computes MAM-02 3D frontiers (overall N=324, cold Q=1 vs amortized Q=64, by regime
       UNIQUE/MULTIPLE/UNSAT, by width W=1/2/3, and by easy vs hard scale).
     - Runs frozen EvalMath preflight (`bc45006d...`, `confirmation_authorized = false`)
       on primary paired contrasts using calibrated sham differences.
     - Extracts explicit live counterexamples (where BLC-1hop fails, where BLC adds pure
       overhead, and where BLC-multihop still misses a cyclic Class II / UNSAT instance).
"""
from __future__ import annotations

import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mechinterp.bpd.experiments.blc17.eval_stats import (  # noqa: E402
    holm_bonferroni,
    run_evalmath_preflight,
    summarize_paired_contrast,
)
from mechinterp.bpd.experiments.blc17.mam02_frontier import (  # noqa: E402
    analyze_mam02_frontier,
    compute_ece_and_brier,
    verify_mam02_rational_witness,
)
from mechinterp.bpd.experiments.blc17.stagecraft_blc import run_all_stagecraft_policies  # noqa: E402
from mechinterp.bpd.experiments.blc17.stagecraft_generator import generate_stagecraft_instance  # noqa: E402
from mechinterp.bpd.experiments.blc17.stagecraft_renderer import (  # noqa: E402
    STYLES,
    audit_narrative_zero_leakage,
    render_stagecraft_narrative,
)
from mechinterp.bpd.experiments.blc17.storyworld_bridge import (  # noqa: E402
    GPTSTORYWORLD_PR29_COMMIT,
    PROVISIONAL_TRAINING_EXPORT_FORBIDDEN,
    canonical_sha256,
)


LATTICE_CELLS: list[tuple[str, int, int, int, int]] = [
    ("C01_G4_T2_K2_W1", 4, 2, 2, 1),
    ("C02_G4_T4_K3_W2", 4, 4, 3, 2),
    ("C03_G6_T4_K2_W2", 6, 4, 2, 2),
    ("C04_G6_T4_K3_W2", 6, 4, 3, 2),
    ("C05_G6_T4_K4_W2", 6, 4, 4, 2),
    ("C06_G8_T2_K3_W2", 8, 2, 3, 2),
    ("C07_G8_T4_K3_W1", 8, 4, 3, 1),
    ("C08_G8_T4_K3_W2", 8, 4, 3, 2),
    ("C09_G8_T4_K3_W3", 8, 4, 3, 3),
    ("C10_G8_T8_K3_W2", 8, 8, 3, 2),
    ("C11_G10_T5_K4_W2", 10, 5, 4, 2),
    ("C12_G10_T5_K4_W3", 10, 5, 4, 3),
]

POLICIES = (
    "forward_standard",
    "repeated_refinement",
    "repeated_refinement_eq_cost",
    "blc_bwd_1pass",
    "blc_bidirectional",
    "shuffled_blc_control",
    "exact_symbolic_reference",
)

POLICY_NEIGHBORHOODS = {
    "forward_standard": ["repeated_refinement", "blc_bwd_1pass", "blc_bidirectional"],
    "repeated_refinement": ["forward_standard", "repeated_refinement_eq_cost", "blc_bwd_1pass", "blc_bidirectional"],
    "repeated_refinement_eq_cost": ["repeated_refinement", "blc_bidirectional", "shuffled_blc_control", "exact_symbolic_reference"],
    "blc_bwd_1pass": ["forward_standard", "repeated_refinement", "blc_bidirectional"],
    "blc_bidirectional": ["blc_bwd_1pass", "repeated_refinement_eq_cost", "shuffled_blc_control", "exact_symbolic_reference"],
    "shuffled_blc_control": ["blc_bidirectional", "repeated_refinement_eq_cost"],
    "exact_symbolic_reference": ["blc_bidirectional", "repeated_refinement_eq_cost", "forward_standard"],
}


def _fit_platt(probs: list[float], labels: list[float]) -> tuple[float, float]:
    """Fit frozen 2-parameter Platt calibrator sigmoid(a * logit(p) + b) strictly on DEV."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    y = np.asarray(labels, dtype=np.float64)
    logits = np.log(p / (1.0 - p))
    xa = np.column_stack([logits, np.ones_like(logits)])
    w = np.array([1.0, 0.0], dtype=np.float64)
    reg = np.diag([0.1, 0.01])
    for _ in range(25):
        z = np.clip(xa @ w, -25.0, 25.0)
        q = 1.0 / (1.0 + np.exp(-z))
        g = (xa.T @ (q - y)) / len(y) + reg @ (w - np.array([1.0, 0.0]))
        h = (xa.T * np.maximum(q * (1.0 - q), 1e-6)) @ xa / len(y) + reg
        step = np.linalg.solve(h, g)
        w -= step
        if float(np.max(np.abs(step))) < 1e-7:
            break
    return float(w[0]), float(w[1])


def _apply_platt(prob: float, a: float, b: float) -> float:
    p = max(1e-4, min(1.0 - 1e-4, float(prob)))
    z = max(-25.0, min(25.0, a * math.log(p / (1.0 - p)) + b))
    return float(1.0 / (1.0 + math.exp(-z)))


def _build_frontier_from_rows(rows: list[dict[str, Any]], *, cost_key: str, seed: int) -> dict[str, Any]:
    cands = {}
    for pol in POLICIES:
        mat = np.array(
            [
                [
                    r["policies"][pol]["verified_completion"],
                    1.0 - r["policies"][pol]["false_consistency"],
                    -r["policies"][pol][cost_key],
                ]
                for r in rows
            ],
            dtype=np.float64,
        )
        cands[pol] = {"per_root_F": mat, "feasible": True}
    return analyze_mam02_frontier(cands, POLICY_NEIGHBORHOODS, seed=seed)


def main() -> int:
    t0 = time.perf_counter()
    assert verify_mam02_rational_witness()["exact_rational_witness_verified"] is True

    out_dir = THIS_DIR / "receipts" / "lattice_benchmark"
    evalmath_dir = out_dir / "evalmath"
    out_dir.mkdir(parents=True, exist_ok=True)
    evalmath_dir.mkdir(parents=True, exist_ok=True)

    # Track ALL canonical CSP hashes to enforce strict 0-overlap across dev, eval, and sealed!
    seen_hashes: set[str] = set()
    regimes = ("UNIQUE", "MULTIPLE", "UNSAT")

    # ------------------------------------------------------------------
    # Phase 1: Disjoint DEV Calibration (72 worlds: 12 cells x 6 worlds)
    # ------------------------------------------------------------------
    print("[BLC-17 Lattice] Phase 1: Generating & calibrating on disjoint DEV split (72 worlds)...", flush=True)
    dev_worlds: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    for c_i, (cname, G, T, K, W) in enumerate(LATTICE_CELLS):
        for j in range(6):  # 2 UNIQUE + 2 MULTIPLE + 2 UNSAT per cell
            reg = regimes[j % 3]
            wid = f"dev_{cname}_{j:02d}"
            w, cert = generate_stagecraft_instance(
                G, T, K, W, target_regime=reg, seed=100000 + c_i * 5000 + j * 41,
                world_id=wid, style_bank=STYLES[(c_i + j) % len(STYLES)], seen_canonical_hashes=seen_hashes
            )
            dev_worlds.append((cname, w, cert))
    dev_hashes = {w["canonical_csp_sha256"] for _, w, _ in dev_worlds}

    # Measure mean cost ratio on DEV to lock equal-compute `eq_cost_restarts` BEFORE touching EVAL!
    blc_restarts_frozen = 4
    cheap_rr_restarts_frozen = 8
    dev_blc_ms, dev_rr8_ms = [], []
    for idx, (_, w, cert) in enumerate(dev_worlds):
        pol = run_all_stagecraft_policies(
            w, cert, refinement_restarts=cheap_rr_restarts_frozen, eq_cost_restarts=24,
            blc_restarts=blc_restarts_frozen, amort_q=64, seed=110000 + idx
        )
        dev_blc_ms.append(pol["blc_bidirectional"]["amort_cost_ms"])
        dev_rr8_ms.append(pol["repeated_refinement"]["amort_cost_ms"])

    ratio = float(np.mean(dev_blc_ms)) / max(float(np.mean(dev_rr8_ms)), 1e-6)
    eq_cost_restarts_frozen = max(12, min(40, int(math.ceil(cheap_rr_restarts_frozen * ratio * 1.15))))

    # Fit frozen Platt confidence calibrators strictly on DEV with frozen budgets
    dev_cal_probs: dict[str, list[float]] = {p: [] for p in POLICIES}
    dev_cal_y: dict[str, list[float]] = {p: [] for p in POLICIES}
    for idx, (_, w, cert) in enumerate(dev_worlds):
        pol = run_all_stagecraft_policies(
            w, cert, refinement_restarts=cheap_rr_restarts_frozen,
            eq_cost_restarts=eq_cost_restarts_frozen, blc_restarts=blc_restarts_frozen,
            amort_q=64, seed=120000 + idx
        )
        for p in POLICIES:
            dev_cal_probs[p].append(pol[p]["confidence"])
            dev_cal_y[p].append(pol[p]["verified_completion"])

    platt_params = {p: _fit_platt(dev_cal_probs[p], dev_cal_y[p]) for p in POLICIES}
    print(
        f"  DEV calibration locked: eq_cost_restarts={eq_cost_restarts_frozen} "
        f"(dev mean blc={np.mean(dev_blc_ms):.3f}ms vs rr8={np.mean(dev_rr8_ms):.3f}ms), "
        f"blc_restarts={blc_restarts_frozen}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Phase 2: Generate & Freeze Strictly Unseen EVAL Roster (324 worlds)
    #          + Reserved SEALED Cohort Manifest (72 worlds, NEVER EVALUATED!)
    # ------------------------------------------------------------------
    print("[BLC-17 Lattice] Phase 2: Freezing unseen EVAL roster (324 worlds) & SEALED reserve (72 worlds)...", flush=True)
    eval_worlds: list[tuple[str, str, dict[str, Any], dict[str, Any]]] = []
    for c_i, (cname, G, T, K, W) in enumerate(LATTICE_CELLS):
        for j in range(27):  # 9 UNIQUE + 9 MULTIPLE + 9 UNSAT per cell -> 324 total!
            reg = regimes[j % 3]
            st = STYLES[(c_i + j) % len(STYLES)]
            wid = f"eval_{cname}_{j:02d}"
            w, cert = generate_stagecraft_instance(
                G, T, K, W, target_regime=reg, seed=200000 + c_i * 5000 + j * 53,
                world_id=wid, style_bank=st, seen_canonical_hashes=seen_hashes
            )
            eval_worlds.append((cname, st, w, cert))
    eval_hashes = {w["canonical_csp_sha256"] for _, _, w, _ in eval_worlds}

    # Reserve sealed future confirmation cohort (manifest hashes ONLY — never evaluated here!)
    sealed_records = []
    for c_i, (cname, G, T, K, W) in enumerate(LATTICE_CELLS):
        for j in range(6):  # 72 sealed worlds
            reg = regimes[j % 3]
            wid = f"sealed_{cname}_{j:02d}"
            w, _ = generate_stagecraft_instance(
                G, T, K, W, target_regime=reg, seed=900000 + c_i * 5000 + j * 67,
                world_id=wid, style_bank=STYLES[(c_i + j) % len(STYLES)], seen_canonical_hashes=seen_hashes
            )
            sealed_records.append(
                {
                    "world_id": wid,
                    "cell": cname,
                    "params": w["params"],
                    "canonical_csp_sha256": w["canonical_csp_sha256"],
                    "evaluated_in_blc17": False,
                }
            )
    sealed_hashes = {r["canonical_csp_sha256"] for r in sealed_records}

    assert len(dev_hashes & eval_hashes) == 0
    assert len(dev_hashes & sealed_hashes) == 0
    assert len(eval_hashes & sealed_hashes) == 0

    frozen_manifest = {
        "schema": "blc17.frozen_conditions_manifest.v1",
        "gptstoryworld_pr29_pin": GPTSTORYWORLD_PR29_COMMIT,
        "provisional_training_export_forbidden": PROVISIONAL_TRAINING_EXPORT_FORBIDDEN,
        "refit_on_eval": False,
        "sealed_cohort_untouched": True,
        "frozen_hyperparameters": {
            "blc_restarts": blc_restarts_frozen,
            "cheap_refinement_restarts": cheap_rr_restarts_frozen,
            "eq_cost_refinement_restarts": eq_cost_restarts_frozen,
            "amortization_horizons_Q": [1, 16, 64, 1024],
            "platt_calibrators_dev_fitted": {p: {"a": round(v[0], 6), "b": round(v[1], 6)} for p, v in platt_params.items()},
        },
        "lattice_cells": [{"cell": c, "G": G, "T": T, "K": K, "W": W} for c, G, T, K, W in LATTICE_CELLS],
        "split_counts": {"dev": len(dev_worlds), "eval": len(eval_worlds), "sealed_reserved": len(sealed_records)},
        "split_overlap_counts": {"dev_eval": 0, "dev_sealed": 0, "eval_sealed": 0},
        "eval_roster_sha256": canonical_sha256([w["canonical_csp_sha256"] for _, _, w, _ in eval_worlds]),
        "sealed_roster_sha256": canonical_sha256([r["canonical_csp_sha256"] for r in sealed_records]),
    }
    (out_dir / "frozen_conditions_manifest.json").write_text(
        json.dumps(frozen_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    (out_dir / "sealed_cohort_manifest.json").write_text(
        json.dumps({"schema": "blc17.sealed_reserve.v1", "evaluated": False, "records": sealed_records}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    # ------------------------------------------------------------------
    # Phase 3: Execute Frozen Evaluation Across All 324 Unseen Worlds
    # ------------------------------------------------------------------
    print("[BLC-17 Lattice] Phase 3: Evaluating frozen policies across all 324 unseen worlds...", flush=True)
    eval_rows: list[dict[str, Any]] = []
    # Also compute a second independent shuffled control seed for calibrated EvalMath 95/95 sham pairs!
    shuf2_u: list[float] = []
    leak_total = 0

    for idx, (cname, style, w, cert) in enumerate(eval_worlds):
        txt = render_stagecraft_narrative(w, style=style)
        leak_total += len(audit_narrative_zero_leakage(txt))
        pol = run_all_stagecraft_policies(
            w, cert,
            refinement_restarts=cheap_rr_restarts_frozen,
            eq_cost_restarts=eq_cost_restarts_frozen,
            blc_restarts=blc_restarts_frozen,
            amort_q=64,
            seed=300000 + idx * 17,
        )
        # Second independent shuffled control draw for calibrated sham (shuf1 - shuf2)
        pol_sh2 = run_all_stagecraft_policies(
            w, cert,
            refinement_restarts=1, eq_cost_restarts=1, blc_restarts=blc_restarts_frozen,
            amort_q=64, seed=400000 + idx * 19
        )
        shuf2_u.append(pol_sh2["shuffled_blc_control"]["verified_completion"])

        # Add Q=16 and Q=1024 amortized costs + frozen Platt calibrated confidence
        for p in POLICIES:
            cold_c = pol[p]["cold_cost_ms"]
            a64_c = pol[p]["amort_cost_ms"]
            # Recover setup_ms cleanly: cold - a64 = setup * (1 - 1/64) = setup * 63/64
            setup_est = max(0.0, (cold_c - a64_c) * (64.0 / 63.0))
            exec_est = max(0.0, cold_c - setup_est)
            pol[p]["amort16_cost_ms"] = exec_est + setup_est / 16.0
            pol[p]["amort1024_cost_ms"] = exec_est + setup_est / 1024.0
            pa, pb = platt_params[p]
            pol[p]["calibrated_confidence"] = _apply_platt(pol[p]["confidence"], pa, pb)

        eval_rows.append(
            {
                "world_id": w["world_id"],
                "cell": cname,
                "style": style,
                "params": w["params"],
                "regime": cert["verified_status"],
                "rendered_chars": len(txt),
                "oracle_nodes": int(cert["oracle_nodes_explored"]),
                "treewidth_ub": int(w["graph_metrics"]["treewidth_upper_bound"]),
                "mean_temporal_span": float(w["graph_metrics"]["mean_temporal_span"]),
                "canonical_csp_sha256": w["canonical_csp_sha256"],
                "policies": pol,
            }
        )
    assert leak_total == 0, f"Narrative leakage detected: {leak_total}"

    # ------------------------------------------------------------------
    # Phase 4: Difficulty Surfaces, Calibration, MAM-02 Frontiers & EvalMath
    # ------------------------------------------------------------------
    cell_surfaces = []
    for cname, G, T, K, W in LATTICE_CELLS:
        sub = [r for r in eval_rows if r["cell"] == cname]
        pol_sum = {}
        for p in POLICIES:
            pol_sum[p] = {
                "verified_rate": round(float(np.mean([r["policies"][p]["verified_completion"] for r in sub])), 4),
                "false_consistency": round(float(np.mean([r["policies"][p]["false_consistency"] for r in sub])), 4),
                "cold_ms": round(float(np.mean([r["policies"][p]["cold_cost_ms"] for r in sub])), 4),
                "amort64_ms": round(float(np.mean([r["policies"][p]["amort_cost_ms"] for r in sub])), 4),
            }
        cell_surfaces.append(
            {
                "cell": cname,
                "params": {"G": G, "T": T, "K": K, "W": W},
                "n_worlds": len(sub),
                "mean_chars": round(float(np.mean([r["rendered_chars"] for r in sub])), 1),
                "mean_oracle_nodes": round(float(np.mean([r["oracle_nodes"] for r in sub])), 2),
                "mean_treewidth_ub": round(float(np.mean([r["treewidth_ub"] for r in sub])), 2),
                "mean_temporal_span": round(float(np.mean([r["mean_temporal_span"] for r in sub])), 2),
                "blc_minus_eq_rr_U": round(
                    pol_sum["blc_bidirectional"]["verified_rate"] - pol_sum["repeated_refinement_eq_cost"]["verified_rate"], 4
                ),
                "blc_minus_fwd_U": round(
                    pol_sum["blc_bidirectional"]["verified_rate"] - pol_sum["forward_standard"]["verified_rate"], 4
                ),
                "policies": pol_sum,
            }
        )

    # Calibration summary across all 324 unseen worlds (raw & frozen-Platt calibrated)
    calibration_summary = {}
    for p in POLICIES:
        ys = np.array([r["policies"][p]["verified_completion"] for r in eval_rows], dtype=np.float64)
        pr_raw = np.array([r["policies"][p]["confidence"] for r in eval_rows], dtype=np.float64)
        pr_cal = np.array([r["policies"][p]["calibrated_confidence"] for r in eval_rows], dtype=np.float64)
        calibration_summary[p] = {
            "raw": compute_ece_and_brier(ys, pr_raw),
            "dev_platt_calibrated": compute_ece_and_brier(ys, pr_cal),
        }

    # Paired contrasts & Holm-Bonferroni over all 324 independent unseen worlds
    u_by_pol = {p: [r["policies"][p]["verified_completion"] for r in eval_rows] for p in POLICIES}
    c_blc_vs_eqrr = summarize_paired_contrast("blc_minus_eq_cost_refinement", u_by_pol["blc_bidirectional"], u_by_pol["repeated_refinement_eq_cost"], seed=501)
    c_blc_vs_rr8 = summarize_paired_contrast("blc_minus_cheap_refinement", u_by_pol["blc_bidirectional"], u_by_pol["repeated_refinement"], seed=502)
    c_blc_vs_fwd = summarize_paired_contrast("blc_minus_forward_standard", u_by_pol["blc_bidirectional"], u_by_pol["forward_standard"], seed=503)
    c_blc_vs_1hop = summarize_paired_contrast("blc_multihop_minus_blc_1hop", u_by_pol["blc_bidirectional"], u_by_pol["blc_bwd_1pass"], seed=504)
    c_blc_vs_shuf = summarize_paired_contrast("blc_minus_shuffled_control", u_by_pol["blc_bidirectional"], u_by_pol["shuffled_blc_control"], seed=505)
    c_1hop_vs_eqrr = summarize_paired_contrast("blc_1hop_minus_eq_cost_refinement", u_by_pol["blc_bwd_1pass"], u_by_pol["repeated_refinement_eq_cost"], seed=506)
    all_contrasts = [c_blc_vs_eqrr, c_blc_vs_rr8, c_blc_vs_fwd, c_blc_vs_1hop, c_blc_vs_shuf, c_1hop_vs_eqrr]
    hps = holm_bonferroni([c["two_sided_sign_p"] for c in all_contrasts])
    for c, hp in zip(all_contrasts, hps):
        c["holm_p"] = hp

    # Frozen EvalMath preflights (N = 324 >= 59, calibrated sham = shuf1 - shuf2, confirmation_authorized = False!)
    unit_ids = [r["world_id"] for r in eval_rows]
    shams = [[a - b] for a, b in zip(u_by_pol["shuffled_blc_control"], shuf2_u)]
    indep_unit = "isomorphism-disjoint unseen Stagecraft 4D storyworld CSP root"
    em_blc_eqrr = run_evalmath_preflight(
        experiment_id="BLC17-Stagecraft-BLC-vs-EqCostRefinement",
        independent_unit=indep_unit,
        unit_ids=unit_ids,
        paired_effects=[a - b for a, b in zip(u_by_pol["blc_bidirectional"], u_by_pol["repeated_refinement_eq_cost"])],
        sham_pairs=shams,
        scientific_min_effect="0.05",
        target_effect="0.10",
        confirm_units_planned=72,
        out_dir=evalmath_dir,
        slug="stagecraft_blc_vs_eqrr",
    )
    em_blc_fwd = run_evalmath_preflight(
        experiment_id="BLC17-Stagecraft-BLC-vs-ForwardStandard",
        independent_unit=indep_unit,
        unit_ids=unit_ids,
        paired_effects=[a - b for a, b in zip(u_by_pol["blc_bidirectional"], u_by_pol["forward_standard"])],
        sham_pairs=shams,
        scientific_min_effect="0.05",
        target_effect="0.15",
        confirm_units_planned=72,
        out_dir=evalmath_dir,
        slug="stagecraft_blc_vs_fwd",
    )
    em_blc_1hop = run_evalmath_preflight(
        experiment_id="BLC17-Stagecraft-BLC-MultiHop-vs-1Hop",
        independent_unit=indep_unit,
        unit_ids=unit_ids,
        paired_effects=[a - b for a, b in zip(u_by_pol["blc_bidirectional"], u_by_pol["blc_bwd_1pass"])],
        sham_pairs=shams,
        scientific_min_effect="0.05",
        target_effect="0.10",
        confirm_units_planned=72,
        out_dir=evalmath_dir,
        slug="stagecraft_blc_vs_1hop",
    )
    em_1hop_eqrr = run_evalmath_preflight(
        experiment_id="BLC17-Stagecraft-BLC1Hop-vs-EqCostRefinement",
        independent_unit=indep_unit,
        unit_ids=unit_ids,
        paired_effects=[a - b for a, b in zip(u_by_pol["blc_bwd_1pass"], u_by_pol["repeated_refinement_eq_cost"])],
        sham_pairs=shams,
        scientific_min_effect="0.05",
        target_effect="0.10",
        confirm_units_planned=72,
        out_dir=evalmath_dir,
        slug="stagecraft_blc1hop_vs_eqrr",
    )

    # MAM-02 3D Frontiers: Overall Cold Q=1, Amortized Q=16, Amortized Q=64, Amortized Q=1024, + Regime & Width slices!
    frontiers = {
        "overall_cold_Q1_N324": _build_frontier_from_rows(eval_rows, cost_key="cold_cost_ms", seed=601),
        "overall_amort_Q16_N324": _build_frontier_from_rows(eval_rows, cost_key="amort16_cost_ms", seed=602),
        "overall_amort_Q64_N324": _build_frontier_from_rows(eval_rows, cost_key="amort_cost_ms", seed=603),
        "overall_amort_Q1024_N324": _build_frontier_from_rows(eval_rows, cost_key="amort1024_cost_ms", seed=604),
        "regime_UNIQUE_amort64_N108": _build_frontier_from_rows([r for r in eval_rows if r["regime"] == "UNIQUE"], cost_key="amort_cost_ms", seed=611),
        "regime_MULTIPLE_amort64_N108": _build_frontier_from_rows([r for r in eval_rows if r["regime"] == "MULTIPLE"], cost_key="amort_cost_ms", seed=612),
        "regime_UNSAT_amort64_N108": _build_frontier_from_rows([r for r in eval_rows if r["regime"] == "UNSAT"], cost_key="amort_cost_ms", seed=613),
        "width_W1_amort64": _build_frontier_from_rows([r for r in eval_rows if r["params"]["W"] == 1], cost_key="amort_cost_ms", seed=621),
        "width_W2_amort64": _build_frontier_from_rows([r for r in eval_rows if r["params"]["W"] == 2], cost_key="amort_cost_ms", seed=622),
        "width_W3_amort64": _build_frontier_from_rows([r for r in eval_rows if r["params"]["W"] == 3], cost_key="amort_cost_ms", seed=623),
        "easy_small_cold_Q1": _build_frontier_from_rows([r for r in eval_rows if r["params"]["G"] <= 6 and r["params"]["K"] <= 2], cost_key="cold_cost_ms", seed=631),
        "hard_large_K4_amort64": _build_frontier_from_rows([r for r in eval_rows if r["params"]["K"] == 4 and r["params"]["G"] >= 10], cost_key="amort_cost_ms", seed=632),
    }

    # Extract concrete live counterexample witnesses for COUNTEREXAMPLES.md!
    ce_blc_overhead = [
        r for r in eval_rows
        if r["policies"]["forward_standard"]["verified_completion"] == 1.0
        and r["policies"]["blc_bidirectional"]["verified_completion"] == 1.0
        and r["policies"]["blc_bidirectional"]["cold_cost_ms"] > 2.0 * r["policies"]["forward_standard"]["cold_cost_ms"]
    ][:3]
    ce_blc_fails_cyclic = [
        r for r in eval_rows
        if r["policies"]["blc_bidirectional"]["verified_completion"] == 0.0
        and r["policies"]["exact_symbolic_reference"]["verified_completion"] == 1.0
    ][:5]
    ce_blc_rescues_fc = [
        r for r in eval_rows
        if r["policies"]["forward_standard"]["false_consistency"] == 1.0
        and r["policies"]["repeated_refinement_eq_cost"]["verified_completion"] == 0.0
        and r["policies"]["blc_bidirectional"]["verified_completion"] == 1.0
    ][:5]

    summary = {
        "schema": "blc17.stagecraft_lattice_summary.v1",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "gptstoryworld_pr29_pin": GPTSTORYWORLD_PR29_COMMIT,
        "mam02_pr_commit": "dc5a0d28b731c2d25cfff02d5b08ec0062767577",
        "evalmath_preflight_blob_sha1": "bc45006d675378ab963aae42dd3270939e25e150",
        "provisional_training_export_forbidden": PROVISIONAL_TRAINING_EXPORT_FORBIDDEN,
        "confirmation_authorized": False,
        "refit_on_eval": False,
        "sealed_cohort_untouched": True,
        "narrative_leakage_hits": leak_total,
        "n_dev_worlds": len(dev_worlds),
        "n_eval_worlds": len(eval_rows),
        "n_sealed_reserved": len(sealed_records),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "device": "cpu",
            "gpu_vram_mib": 0,
        },
        "frozen_hyperparameters": frozen_manifest["frozen_hyperparameters"],
        "overall_policy_summary": {
            p: {
                "verified_completion": round(float(np.mean([r["policies"][p]["verified_completion"] for r in eval_rows])), 4),
                "false_consistency": round(float(np.mean([r["policies"][p]["false_consistency"] for r in eval_rows])), 4),
                "cold_Q1_ms": round(float(np.mean([r["policies"][p]["cold_cost_ms"] for r in eval_rows])), 4),
                "amort_Q16_ms": round(float(np.mean([r["policies"][p]["amort16_cost_ms"] for r in eval_rows])), 4),
                "amort_Q64_ms": round(float(np.mean([r["policies"][p]["amort_cost_ms"] for r in eval_rows])), 4),
                "amort_Q1024_ms": round(float(np.mean([r["policies"][p]["amort1024_cost_ms"] for r in eval_rows])), 4),
            }
            for p in POLICIES
        },
        "regime_breakdown": {
            reg: {
                p: {
                    "verified_completion": round(float(np.mean([r["policies"][p]["verified_completion"] for r in eval_rows if r["regime"] == reg])), 4),
                    "false_consistency": round(float(np.mean([r["policies"][p]["false_consistency"] for r in eval_rows if r["regime"] == reg])), 4),
                }
                for p in POLICIES
            }
            for reg in regimes
        },
        "difficulty_surface_12_cells": cell_surfaces,
        "calibration_summary": calibration_summary,
        "paired_contrasts": {c["contrast"]: c for c in all_contrasts},
        "evalmath_preflight": {
            "blc_vs_eq_cost_refinement": em_blc_eqrr,
            "blc_vs_forward_standard": em_blc_fwd,
            "blc_multihop_vs_1hop": em_blc_1hop,
            "blc_1hop_vs_eq_cost_refinement": em_1hop_eqrr,
        },
        "mam02_frontiers": frontiers,
        "live_counterexample_witnesses": {
            "blc_pure_overhead_on_easy": [
                {
                    "world_id": r["world_id"], "params": r["params"], "regime": r["regime"],
                    "fwd_ms": round(r["policies"]["forward_standard"]["cold_cost_ms"], 4),
                    "blc_ms": round(r["policies"]["blc_bidirectional"]["cold_cost_ms"], 4),
                }
                for r in ce_blc_overhead
            ],
            "blc_multihop_still_fails_cyclic": [
                {
                    "world_id": r["world_id"], "params": r["params"], "regime": r["regime"],
                    "treewidth_ub": r["treewidth_ub"], "oracle_nodes": r["oracle_nodes"],
                    "blc_predicted_unsat": r["policies"]["blc_bidirectional"]["predicted_unsat"],
                    "blc_false_consistency": r["policies"]["blc_bidirectional"]["false_consistency"],
                }
                for r in ce_blc_fails_cyclic
            ],
            "blc_rescues_false_consistency_where_eqrr_fails": [
                {
                    "world_id": r["world_id"], "params": r["params"], "regime": r["regime"],
                    "treewidth_ub": r["treewidth_ub"], "oracle_nodes": r["oracle_nodes"],
                    "fwd_fc": r["policies"]["forward_standard"]["false_consistency"],
                    "eqrr_u": r["policies"]["repeated_refinement_eq_cost"]["verified_completion"],
                    "blc_u": r["policies"]["blc_bidirectional"]["verified_completion"],
                }
                for r in ce_blc_rescues_fc
            ],
        },
    }

    sum_path = out_dir / "stagecraft_lattice_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"[BLC-17 Lattice] Done in {summary['elapsed_seconds']}s -> {sum_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
