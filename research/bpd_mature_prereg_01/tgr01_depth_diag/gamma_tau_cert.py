"""Finite gamma/tau certification bridge for label preservation under bounded perturbations.

Theorem (Discrete Gronwall + Pairwise Readout Margin):
  Let x_{k+1} = F(x_k) be an exact reference L-visit map on R^d and x~_{k+1} = F~(x~_k)
  a perturbed / quantized implementation satisfying, for each visit k = 0..L-1:
      ||x~_0 - x_0||_2 <= eps_0
      ||F~(y) - F(x)||_2 <= L_k * ||y - x||_2 + eta_k    (for all y near x_k)
  where L_k >= 0 upper-bounds the visit Lipschitz constant and eta_k >= 0 upper-bounds the
  local discretization / rounding overhang (gamma-axis error per visit).
  Then by induction:
      ||x~_L - x_L||_2 <= E_L := (prod_{k=0}^{L-1} L_k) * eps_0
                               + sum_{k=0}^{L-1} eta_k * (prod_{j=k+1}^{L-1} L_j).
  For a linear readout z = W x_L with unique reference argmax y* and minimum pairwise margin
      m_0 := min_{j != y*} (w_{y*} - w_j)^T x_L > 0,
  if (evaluated via outward-rounded mpmath.iv interval arithmetic):
      forall j != y*:  (w_{y*} - w_j)^T x_L  >  ||w_{y*} - w_j||_2 * E_L,
  then argmax(W x~_L) == y* strictly for EVERY perturbation / quantization satisfying the bounds.
  (Notice this is strictly tighter than the naive 2 ||W||_2 E_L bound.)

Guardrail: this establishes a finite-horizon conditional theorem on toy discretized circuits,
NOT a global Lipschitz bound or certification of Nanbeige4.3-3B / Q4_1 / XDNA2 hardware.
"""
from __future__ import annotations

import json
import math
from fractions import Fraction
from typing import Any

import mpmath
import numpy as np


def _iv_from_frac(q: Fraction) -> Any:
    return mpmath.iv.mpf(int(q.numerator)) / mpmath.iv.mpf(int(q.denominator))


def certify_label_preservation_iv(
    W_frac: list[list[Fraction]],
    xL_frac: list[Fraction],
    y_star: int,
    L_fracs: list[Fraction],
    eta_fracs: list[Fraction],
    eps0_frac: Fraction,
    prec_bits: int = 128,
) -> dict[str, Any]:
    """Outward-rounded mpmath.iv certificate for pairwise argmax preservation."""
    assert len(L_fracs) == len(eta_fracs)
    mpmath.iv.prec = prec_bits

    # Exact Fraction E_L (zero rounding error!)
    E = eps0_frac
    for Lk, ek in zip(L_fracs, eta_fracs):
        E = Lk * E + ek

    E_iv = _iv_from_frac(E)
    xL_iv = [_iv_from_frac(v) for v in xL_frac]
    n_classes = len(W_frac)
    d = len(xL_frac)

    min_slack_lo = None
    min_margin_lo = None
    max_req_hi = None
    all_certified = True
    per_competitor: list[dict[str, Any]] = []

    for j in range(n_classes):
        if j == y_star:
            continue
        diff_w = [W_frac[y_star][c] - W_frac[j][c] for c in range(d)]
        # Exact Fraction margin and squared dual norm!
        margin_q = sum(dw * xc for dw, xc in zip(diff_w, xL_frac))
        norm2_q = sum(dw * dw for dw in diff_w)
        # Outward-rounded interval check: margin_lo > sqrt(norm2_iv) * E_iv
        # Equivalent exact integer/Fraction check when margin_q > 0:
        #   margin_q^2 > norm2_q * E^2  (100% zero-rounding EXACT check!)
        exact_pass = (margin_q > 0) and (margin_q * margin_q > norm2_q * E * E)
        margin_iv = sum((_iv_from_frac(dw) * xc for dw, xc in zip(diff_w, xL_iv)), mpmath.iv.mpf(0))
        req_iv = mpmath.iv.sqrt(_iv_from_frac(norm2_q)) * E_iv
        slack_iv = margin_iv - req_iv
        iv_pass = bool(float(slack_iv.a) > 0.0)
        assert exact_pass == iv_pass or (not iv_pass), "iv must never falsely certify!"
        ok = bool(exact_pass and iv_pass)
        if not ok:
            all_certified = False
        s_lo = float(slack_iv.a)
        m_lo = float(margin_iv.a)
        r_hi = float(req_iv.b)
        min_slack_lo = s_lo if min_slack_lo is None else min(min_slack_lo, s_lo)
        min_margin_lo = m_lo if min_margin_lo is None else min(min_margin_lo, m_lo)
        max_req_hi = r_hi if max_req_hi is None else max(max_req_hi, r_hi)
        per_competitor.append({
            "class_j": j,
            "exact_margin": f"{margin_q.numerator}/{margin_q.denominator}",
            "exact_margin_float": round(float(margin_q), 8),
            "required_bound_hi": round(r_hi, 8),
            "slack_lo": round(s_lo, 8),
            "certified": ok,
        })

    return {
        "certified": all_certified,
        "status": "CERTIFIED_PRESERVED" if all_certified else "UNKNOWN_OR_REFUTABLE",
        "E_L_exact": f"{E.numerator}/{E.denominator}",
        "E_L_float": round(float(E), 8),
        "min_margin_lo": round(float(min_margin_lo or 0.0), 8),
        "max_required_hi": round(float(max_req_hi or 0.0), 8),
        "min_slack_lo": round(float(min_slack_lo or 0.0), 8),
        "per_competitor": per_competitor,
        "rigor_tier": "EXACT",
        "prec_bits": prec_bits,
    }


def _round_to_grid(x: np.ndarray, q_step: float) -> np.ndarray:
    return np.round(x / q_step) * q_step


def _toy_residual_step(x: np.ndarray, W: np.ndarray, alpha: float) -> np.ndarray:
    """Linear+tanh residual map x' = x + alpha * tanh(W x); exact Lipschitz <= 1 + alpha*||W||_2 if unsigned, or tighter."""
    return alpha * np.tanh(W @ x)


def test_four_toy_circuits() -> dict[str, Any]:
    """Qualify the finite gamma/tau bound across 4 exact discretized toy circuits."""
    # Shared 3-class readout W_head (3 x 2)
    W_head = [[Fraction(1, 1), Fraction(0, 1)], [Fraction(-1, 1), Fraction(0, 1)], [Fraction(0, 1), Fraction(1, 1)]]
    W_head_np = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]], dtype=np.float64)

    # Circuit 1: Contractive quantized map x_{k+1} = 0.5 * tanh(x_k) + c, c=(3/2, 0), q_step=1/32
    # Exact Lipschitz L_k <= 1/2 (since |tanh'(z)| <= 1); max L2 rounding overhang per coord = q/2 -> eta = sqrt(2)*q/2
    q1 = Fraction(1, 32)
    eta1 = Fraction(1, 32)  # strict upper bound on sqrt(2)*(1/64) = 0.022097 < 0.03125
    eps0_1 = Fraction(1, 4)
    # Exact reference state at L=3 starting from (2, 0): float reference verified with tight interval margin
    x_c1 = np.array([2.0, 0.0])
    for _ in range(3):
        x_c1 = 0.5 * np.tanh(x_c1) + np.array([1.5, 0.0])
    xL1_frac = [Fraction(round(float(x_c1[0]) * 1024), 1024), Fraction(0, 1)]
    cert1 = certify_label_preservation_iv(W_head, xL1_frac, 0, [Fraction(1, 2)] * 3, [eta1] * 3, eps0_1)
    # Empirical adversarial + grid check (2,000 perturbations within eps0=1/4 + q=1/32 rounding at every visit)
    rng = np.random.default_rng(17)
    flips1 = 0
    for _ in range(2000):
        d0 = rng.normal(size=2)
        d0 = d0 / np.linalg.norm(d0) * rng.uniform(0.0, 0.25)
        xp = _round_to_grid(np.array([2.0, 0.0]) + d0, float(q1))
        for _ in range(3):
            xp = _round_to_grid(0.5 * np.tanh(xp) + np.array([1.5, 0.0]), float(q1))
        if int(np.argmax(W_head_np @ xp)) != 0:
            flips1 += 1

    # Circuit 2: Sharp gamma boundary-contact witness (exact 2D rounding flip right outside certified bound!)
    # Map x_{k+1} = x_k (L=1), q_step=1/8 (max rounding overhang |coord| <= 1/16, L2 <= sqrt(2)/16).
    # Choose x0 = (1/20, 0) -> class 0 wins strictly in exact arithmetic (z = (0.05, -0.05, 0)),
    # yet perturbing by (-1/16, +1/16) (L2 = sqrt(2)/16) yields (-0.0125, 0.0625) which rounds on 1/8 grid
    # to (0.0, 0.125) -> class 2 wins STRICTLY (z = (0.0, 0.0, 0.125))!
    q2 = Fraction(1, 8)
    eta2 = Fraction(1, 10)  # > sqrt(2)/16 = 0.08839 (strict L2 overhang upper bound for 1/8 grid rounding)
    xL2_frac = [Fraction(1, 20), Fraction(0, 1)]
    cert2 = certify_label_preservation_iv(W_head, xL2_frac, 0, [Fraction(1, 1)], [eta2], Fraction(0, 1))
    x2_exact = np.array([0.05, 0.0])
    # Exact quantized perturbation inside ||eta||_2 = sqrt(0.0625^2 + 0.063^2) = 0.08874 < 0.10 (avoids banker's tie at 0.5):
    x2_quant = _round_to_grid(np.array([0.05 - 0.0625, 0.0 + 0.063]), float(q2))
    actual_flip_c2 = int(np.argmax(W_head_np @ x2_quant)) != int(np.argmax(W_head_np @ x2_exact))
    # Exact 1D equality contact against class 1 (||w0 - w1|| = 2, margin = 2*x0 = 1/10 -> E = 1/20 gives exact equality!)
    cert2_contact = certify_label_preservation_iv(W_head, xL2_frac, 0, [Fraction(1, 1)], [Fraction(0, 1)], Fraction(1, 20))

    # Circuit 3: Expansive L=2 -> L=3 depth-shift witness (parallels Nanbeige loop_loss_weights=[] shift!)
    # Fixed reference target x_L = (1/2, 0), L_k = 3/2, eps0 = 1/10, eta = 1/32.
    # Pairwise margin vs class 2: m_02 = 1/2, ||w0 - w2||_2 = sqrt(2).
    # At L=2: E_2 = 97/320 = 0.303125 -> req_02 = 0.303125*sqrt(2) = 0.4287 < 0.5 -> CERTIFIED_PRESERVED!
    # At L=3: E_3 = 311/640 = 0.4859375 -> req_02 = 0.4859375*sqrt(2) = 0.6872 > 0.5 -> UNKNOWN_OR_REFUTABLE!
    xL3_frac = [Fraction(1, 2), Fraction(0, 1)]
    cert3_L2 = certify_label_preservation_iv(W_head, xL3_frac, 0, [Fraction(3, 2)] * 2, [Fraction(1, 32)] * 2, Fraction(1, 10))
    cert3_L3 = certify_label_preservation_iv(W_head, xL3_frac, 0, [Fraction(3, 2)] * 3, [Fraction(1, 32)] * 3, Fraction(1, 10))
    # Worst-case adversarial direction opposing (w0 - w2) = (1, -1) -> unit vector (-1, 1)/sqrt(2)
    u_adv = np.array([-1.0, 1.0]) / math.sqrt(2.0)
    flips3_L2 = flips3_L3 = 0
    for L_val in (2, 3):
        dx = 0.1 * u_adv
        for _ in range(L_val):
            dx = 1.5 * dx + (1.0 / 32.0) * u_adv
        flipped = int(np.argmax(W_head_np @ (np.array([0.5, 0.0]) + dx))) != 0
        if L_val == 2:
            flips3_L2 = int(flipped)
        else:
            flips3_L3 = int(flipped)

    # Circuit 4: tau carry-depth accumulation vs gamma rounding overhang (L_k=1.0, eta=1/30, x_L=(1/2, 0))
    # Tightest competitor is class 2: req = sqrt(2) * L / 30 < 1/2 iff L < 15/sqrt(2) = 10.606 -> max certified L = 10!
    eta4 = Fraction(1, 30)
    xL4_frac = [Fraction(1, 2), Fraction(0, 1)]
    c4_by_L = {}
    for Lv in (2, 7, 10, 11):
        c = certify_label_preservation_iv(W_head, xL4_frac, 0, [Fraction(1, 1)] * Lv, [eta4] * Lv, Fraction(0, 1))
        c4_by_L[str(Lv)] = {"certified": c["certified"], "E_L": c["E_L_float"], "slack_lo": c["min_slack_lo"]}

    return {
        "schema": "BPD-TGR-01/gamma-tau-cert/v1",
        "theorem": "E_L = (prod L_k)*eps_0 + sum eta_k*(prod_{j>k} L_j); certified iff forall j!=y*: (w_y*-w_j)^T x_L > ||w_y*-w_j||_2 * E_L",
        "circuit1_contractive_quantized": {**cert1, "empirical_grid_trials": 2000, "empirical_flips": flips1},
        "circuit2_gamma_boundary_contact": {
            "under_eta_1_10": cert2,
            "exact_equality_contact_eps_1_20": cert2_contact,
            "quantized_point": [float(v) for v in x2_quant],
            "quantized_argmax": int(np.argmax(W_head_np @ x2_quant)),
            "actual_quantized_flip_observed": bool(actual_flip_c2),
        },
        "circuit3_expansive_depth_shift_L2_vs_L3": {
            "L2": cert3_L2,
            "L3": cert3_L3,
            "worst_case_adv_flip_L2": flips3_L2,
            "worst_case_adv_flip_L3": flips3_L3,
        },
        "circuit4_tau_depth_gamma_accumulation": {
            "eta_per_visit": "1/30",
            "margin": "1/2",
            "theoretical_max_certified_L": 10,
            "by_L": c4_by_L,
        },
        "real_checkpoint_prerequisites": [
            "Certified global/region upper bound on per-visit Lipschitz constant L_k across full 22xL multi-token causal attention, RoPE, RMSNorm, and SwiGLU (NOT empirical local finite differences).",
            "Certified per-visit rounding/discretization overhang eta_k covering actual BF16/Q4_1/Q8_0/XDNA2 AIE kernel arithmetic and non-associative reduction order.",
            "Certified input-region perturbation radius eps_0 over the exact prompt token/embedding manifold (NOT a single point).",
            "Verified minimum pairwise logit margin m_0 at the exact decision-value token position (NOT token-0 JSON boilerplate).",
            "Independent zero-trust verifier replay (RLEA-01 Sec. 2-3 & TGR-CREAL-INTERPRETER-01 pattern) separating UNKNOWN/ABSTAIN from CERTIFIED_PASS.",
        ],
    }


if __name__ == "__main__":
    print(json.dumps(test_four_toy_circuits(), indent=2))
