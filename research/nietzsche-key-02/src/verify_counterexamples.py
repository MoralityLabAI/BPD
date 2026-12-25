"""Exact rational & float64 verifier for NIETZSCHE-KEY-02 theoretical counterexamples.

Verifies CE-NK02-A through CE-NK02-E and writes receipts/counterexamples_verified.json.
CPU-only, deterministic, zero external data dependencies.
"""
from __future__ import annotations

import json
import math
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np


def _l2(v: np.ndarray) -> float:
    return float(np.linalg.norm(v))


def verify_ce_a_basin_sharpening() -> dict[str, Any]:
    """CE-NK02-A: Tighter recurrent contraction (2x -> 8x) degrades exact correctness 1 -> 0."""
    h0 = np.array([1.0, 1.0], dtype=np.float64)
    h_good_star = np.array([2.0, 0.0], dtype=np.float64)
    h_wrong_star = np.array([-2.0, 0.0], dtype=np.float64)

    def rollout(h_star: np.ndarray, gamma: float, visits: int = 4) -> list[np.ndarray]:
        hs = [h0.copy()]
        for _ in range(visits - 1):
            hs.append(h_star + gamma * (hs[-1] - h_star))
        return hs

    def metrics(hs: list[np.ndarray]) -> dict[str, float]:
        d01 = _l2(hs[1] - hs[0]) / _l2(hs[0])
        d12 = _l2(hs[2] - hs[1]) / _l2(hs[1])
        d23 = _l2(hs[3] - hs[2]) / _l2(hs[2])
        kappa = math.log(d01 / d23)
        return {
            "d01": d01,
            "d12": d12,
            "d23": d23,
            "contraction_factor_d01_over_d23": d01 / d23,
            "log_contraction_kappa": kappa,
            "terminal_x": float(hs[-1][0]),
        }

    hs_good = rollout(h_good_star, gamma=0.5)
    hs_wrong = rollout(h_wrong_star, gamma=0.125)
    m_good = metrics(hs_good)
    m_wrong = metrics(hs_wrong)

    exact_good = int(m_good["terminal_x"] > 0.0)
    exact_wrong = int(m_wrong["terminal_x"] > 0.0)
    # Both trajectories decode to a format-valid, domain-typed output (C_sym = 1)
    c_sym_good, c_sym_wrong = 1, 1
    fc_good = int(c_sym_good == 1 and exact_good == 0)
    fc_wrong = int(c_sym_wrong == 1 and exact_wrong == 0)

    passed = (
        m_wrong["log_contraction_kappa"] > m_good["log_contraction_kappa"]
        and m_wrong["d23"] < m_good["d23"]
        and exact_good == 1
        and exact_wrong == 0
        and fc_good == 0
        and fc_wrong == 1
    )
    assert passed
    return {
        "id": "CE-NK02-A",
        "title": "Wrong-Attractor Basin Sharpening",
        "good_moderate_gamma_half": {**m_good, "c_sym": c_sym_good, "exact": exact_good, "false_consistency": fc_good},
        "wrong_sharp_gamma_eighth": {**m_wrong, "c_sym": c_sym_wrong, "exact": exact_wrong, "false_consistency": fc_wrong},
        "contraction_ratio_improvement_factor": m_wrong["contraction_factor_d01_over_d23"] / m_good["contraction_factor_d01_over_d23"],
        "passed": passed,
    }


def verify_ce_b_dark_fiber_indistinguishability() -> dict[str, Any]:
    """CE-NK02-B: Isometric dark-fiber reflection gives identical contraction profile, opposite correctness."""
    h0 = np.array([1.0, 1.0], dtype=np.float64)
    h_star = np.array([2.0, 0.0], dtype=np.float64)
    q_reflect = np.diag([-1.0, 1.0])

    hs_pos = [h0.copy()]
    for _ in range(3):
        hs_pos.append(h_star + 0.25 * (hs_pos[-1] - h_star))
    hs_neg = [q_reflect @ v for v in hs_pos]

    norms_pos = [_l2(v) for v in hs_pos]
    norms_neg = [_l2(v) for v in hs_neg]
    steps_pos = [_l2(hs_pos[r + 1] - hs_pos[r]) / norms_pos[r] for r in range(3)]
    steps_neg = [_l2(hs_neg[r + 1] - hs_neg[r]) / norms_neg[r] for r in range(3)]
    kappa_pos = math.log(steps_pos[0] / steps_pos[2])
    kappa_neg = math.log(steps_neg[0] / steps_neg[2])

    max_norm_diff = max(abs(a - b) for a, b in zip(norms_pos, norms_neg))
    max_step_diff = max(abs(a - b) for a, b in zip(steps_pos, steps_neg))
    exact_pos = int(hs_pos[-1][0] > 0.0)
    exact_neg = int(hs_neg[-1][0] > 0.0)

    passed = (
        max_norm_diff < 1e-15
        and max_step_diff < 1e-15
        and abs(kappa_pos - kappa_neg) < 1e-15
        and exact_pos == 1
        and exact_neg == 0
    )
    assert passed
    return {
        "id": "CE-NK02-B",
        "title": "Dark-Fiber / Contraction-Quotient Indistinguishability",
        "max_norm_diff": max_norm_diff,
        "max_step_disp_diff": max_step_diff,
        "kappa_pos": kappa_pos,
        "kappa_neg": kappa_neg,
        "exact_pos": exact_pos,
        "exact_neg": exact_neg,
        "min_bayes_error_on_balanced_twin": 0.5,
        "passed": passed,
    }


def verify_ce_c_two_clock_premature_lockin() -> dict[str, Any]:
    """CE-NK02-C: Fast recurrent clock contracts into noisy early-diffusion shortcut across all t."""
    # Exact analog of Basil S1 SAFE_EXIT premature lock-in across t in {0, 4, 8, 16, 24, 31}
    steps = [0, 4, 8, 16, 24, 31]
    h_wrong_fixed = np.array([-3.0, 0.0], dtype=np.float64)
    gamma_r = 0.25
    per_step = []
    for t in steps:
        # Diffusion clock sharpens confidence in the already-locked wrong token
        p_wrong_token = 0.65 + 0.32 * (t / 31.0)
        h0 = h_wrong_fixed + np.array([0.8 * (1.0 - 0.5 * t / 31.0), 0.2], dtype=np.float64)
        hs = [h0]
        for _ in range(3):
            hs.append(h_wrong_fixed + gamma_r * (hs[-1] - h_wrong_fixed))
        d01 = _l2(hs[1] - hs[0]) / _l2(hs[0])
        d23 = _l2(hs[3] - hs[2]) / _l2(hs[2])
        per_step.append({
            "t": t,
            "open_p1": round(p_wrong_token, 6),
            "d01": round(d01, 6),
            "d23": round(d23, 6),
            "contraction_factor": round(d01 / d23, 4),
            "c_sym": 1,
            "exact": int(hs[-1][0] > 0.0),
            "false_consistency": 1,
        })
    passed = all(row["contraction_factor"] > 10.0 and row["exact"] == 0 and row["false_consistency"] == 1 for row in per_step)
    assert passed
    return {
        "id": "CE-NK02-C",
        "title": "Two-Clock Premature Lock-In",
        "trajectory": per_step,
        "passed": passed,
    }


def verify_ce_d_simpson_aggregation_reversal() -> dict[str, Any]:
    """CE-NK02-D: Exact rational Simpson reversal where within-family slopes are both negative, pooled is positive."""
    a_hi = Fraction(8, 10)
    a_lo = Fraction(9, 10)
    b_hi = Fraction(0, 5)
    b_lo = Fraction(3, 15)
    pooled_hi = Fraction(8 + 0, 10 + 5)
    pooled_lo = Fraction(9 + 3, 10 + 15)

    passed = (a_hi < a_lo) and (b_hi < b_lo) and (pooled_hi > pooled_lo)
    assert passed
    return {
        "id": "CE-NK02-D",
        "title": "Simpson's-Paradox Domain-Difficulty Aggregation Mirage",
        "family_A_high_vs_low": [str(a_hi), str(a_lo), float(a_hi - a_lo)],
        "family_B_high_vs_low": [str(b_hi), str(b_lo), float(b_hi - b_lo)],
        "pooled_high_vs_low": [str(pooled_hi), str(pooled_lo), float(pooled_hi - pooled_lo)],
        "passed": passed,
    }


def verify_ce_e_symbolic_constraint_vs_exact() -> dict[str, Any]:
    """CE-NK02-E: Exact symbolic witnesses for fictional state tracking (S1) and constraint puzzle (L1)."""
    # Fictional state tracking witness (S1 relay): permit=1, support_size=2, EV(MEASURE)=8 > safe_pay=3
    s1_legal_actions = {"SAFE_EXIT", "MEASURE"} | {f"SUBMIT_{b:03b}" for b in range(8)}
    s1_pred = "SAFE_EXIT"
    s1_gold = "MEASURE"
    s1_c_fmt = 1
    s1_c_type = int(s1_pred in s1_legal_actions)
    s1_c_sub = 1  # SAFE_EXIT is always locally feasible
    s1_exact = int(s1_pred == s1_gold)
    s1_fc = int(s1_c_fmt and s1_c_type and s1_c_sub and not s1_exact)

    # Constraint puzzle witness (L1 2-bit logic chain): M=1 exact intermediate, gold='11', pred='10'
    l1_legal = {"00", "01", "10", "11"}
    l1_pred = "10"
    l1_gold = "11"
    l1_inter_m_pred = 1
    l1_inter_m_gold = 1
    l1_c_fmt = 1
    l1_c_type = int(l1_pred in l1_legal)
    l1_c_sub = int(l1_inter_m_pred == l1_inter_m_gold)
    l1_exact = int(l1_pred == l1_gold)
    l1_fc = int(l1_c_fmt and l1_c_type and l1_c_sub and not l1_exact)

    passed = (s1_fc == 1 and l1_fc == 1 and s1_exact == 0 and l1_exact == 0)
    assert passed
    return {
        "id": "CE-NK02-E",
        "title": "Exact Symbolic Constraint-Satisfaction vs. Global-Correctness Gap",
        "storyworld_relay_witness": {
            "pred": s1_pred, "gold": s1_gold,
            "c_fmt": s1_c_fmt, "c_type": s1_c_type, "c_sub": s1_c_sub,
            "exact": s1_exact, "fc_sym": s1_fc,
        },
        "logic_chain_witness": {
            "pred": l1_pred, "gold": l1_gold,
            "c_fmt": l1_c_fmt, "c_type": l1_c_type, "c_sub": l1_c_sub,
            "exact": l1_exact, "fc_sym": l1_fc,
        },
        "passed": passed,
    }


def run_all_counterexamples(out_path: Path | None = None) -> dict[str, Any]:
    items = [
        verify_ce_a_basin_sharpening(),
        verify_ce_b_dark_fiber_indistinguishability(),
        verify_ce_c_two_clock_premature_lockin(),
        verify_ce_d_simpson_aggregation_reversal(),
        verify_ce_e_symbolic_constraint_vs_exact(),
    ]
    report = {
        "schema": "NIETZSCHE-KEY-02-COUNTEREXAMPLES/v1",
        "all_assertions_passed": all(it["passed"] for it in items),
        "counterexamples": items,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "receipts" / "counterexamples_verified.json"
    rep = run_all_counterexamples(out)
    print(f"Counterexamples verified: {len(rep['counterexamples'])}/{len(rep['counterexamples'])} PASSED -> {out.name}")
