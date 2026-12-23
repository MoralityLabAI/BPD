"""Five canonical counterexamples & fresh 280-circuit benchmark for BPD-TGR-02.

Tests the minimal independent checker (`cert_checker.py`) against 4 ordinary heuristic checks:
  1. ordinary_norm_check             : finite and ||x_L||_2 <= 3.0
  2. ordinary_margin_check           : top1-top2 logit margin > 0.25 (ignores y_gold, E_L, domain)
  3. ordinary_norm_cos_contraction   : ||x_L||_2 <= 3.0 & cos(x_{L-1},x_L) >= 0.75 & L_last < 1 & margin > 0.25
  4. naive_gronwall_no_oracle_domain : margin(y_ref) > ||dw|| * E_L (ignores y_ref==y_gold & domain escape!)
  5. gamma_tau_independent_checker   : `cert_checker.check_certificate` (exact Fraction P1+P2+P3!)

Zero GPU, zero training, deterministic seeds, exact rational constructions.
"""
from __future__ import annotations

import json
import math
import random
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import cert_checker as cc  # noqa: E402


def _f(q: Fraction) -> str:
    return f"{q.numerator}/{q.denominator}" if q.denominator != 1 else str(q.numerator)


def _vec_str(v: list[Fraction]) -> list[str]:
    return [_f(x) for x in v]


def _mat_str(M: list[list[Fraction]]) -> list[list[str]]:
    return [_vec_str(r) for r in M]


def _dot(a: list[Fraction], b: list[Fraction]) -> Fraction:
    return sum((x * y for x, y in zip(a, b)), Fraction(0, 1))


def _norm(a: list[Fraction]) -> float:
    return math.sqrt(float(sum((x * x for x in a), Fraction(0, 1))))


def _cos(a: list[Fraction], b: list[Fraction]) -> float:
    na, nb = _norm(a), _norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(_dot(a, b)) / (na * nb)


def _ordinary_baselines(
    W: list[list[Fraction]],
    traj: list[list[Fraction]],
    L_bounds: list[Fraction],
    eta_bounds: list[Fraction],
    eps0: Fraction,
) -> dict[str, bool]:
    """Compute the 4 ordinary heuristic pass/fail decisions (True == 'falsely or truly accepts')."""
    x_prev = traj[-2]
    x_L = traj[-1]
    logits = [float(_dot(w, x_L)) for w in W]
    s_logits = sorted(logits, reverse=True)
    margin = s_logits[0] - s_logits[1]
    norm_L = _norm(x_L)
    cos_last = _cos(x_prev, x_L)
    L_last = float(L_bounds[-1])

    # Naive Gronwall without oracle (checks y_ref instead of y_gold) and without domain containment!
    E = eps0
    for lk, ek in zip(L_bounds, eta_bounds):
        E = lk * E + ek
    y_ref = cc._argmax_exact([_dot(w, x_L) for w in W])
    naive_ok = True
    for j in range(len(W)):
        if j == y_ref:
            continue
        dw = [W[y_ref][c] - W[j][c] for c in range(len(x_L))]
        mj = _dot(dw, x_L)
        dw_sq = sum((v * v for v in dw), Fraction(0, 1))
        if not (mj > 0 and mj * mj > dw_sq * E * E):
            naive_ok = False
            break

    return {
        "ordinary_norm_check": bool(norm_L <= 3.0),
        "ordinary_margin_check": bool(margin > 0.25),
        "ordinary_norm_cos_contraction": bool(norm_L <= 3.0 and cos_last >= 0.75 and L_last < 1.0 and margin > 0.25),
        "naive_gronwall_no_oracle_domain": bool(naive_ok),
    }


def _W_std() -> list[list[Fraction]]:
    return [
        [Fraction(1, 1), Fraction(0, 1)],
        [Fraction(-1, 1), Fraction(0, 1)],
        [Fraction(0, 1), Fraction(1, 1)],
    ]


def build_five_counterexamples() -> list[dict[str, Any]]:
    """Construct CE-1..CE-5 with exact rational trajectories, payloads, and witnesses."""
    W = _W_std()
    W_s = _mat_str(W)
    out: list[dict[str, Any]] = []

    # CE-1: STABLE_WRONG_ATTRACTOR
    # F(x) = (1/2) x + (0, 1), L=3, x_0 = (1/4, 3/2) -> converges rapidly to (0, 2) [class 2], while y_gold=0!
    traj1 = [[Fraction(1, 4), Fraction(3, 2)]]
    for _ in range(3):
        x = traj1[-1]
        traj1.append([x[0] * Fraction(1, 2), x[1] * Fraction(1, 2) + Fraction(1, 1)])
    p1 = {
        "mode": "finite_circuit",
        "num_visits": 3,
        "y_gold": 0,
        "W_head": W_s,
        "reference_trajectory": [_vec_str(x) for x in traj1],
        "eps0": "1/100",
        "visit_lipschitz_bounds": ["1/2", "1/2", "1/2"],
        "visit_eta_bounds": ["0", "0", "0"],
        "lipschitz_is_certified": True,
        "eta_is_certified": True,
        "visit_domains": [{"kind": "global_unrestricted", "certified_global": True}] * 3,
    }
    res1 = cc.check_certificate(p1)
    base1 = _ordinary_baselines(W, traj1, [Fraction(1, 2)] * 3, [Fraction(0)] * 3, Fraction(1, 100))
    out.append({
        "id": "CE-1",
        "name": "STABLE_WRONG_ATTRACTOR",
        "mechanism": "Strictly contractive (L_k=1/2), bounded norm (<=2), cos(x_2,x_3)=0.9999, margin=1.94, zero rounding error, YET wrong class (y_ref=2 != y_gold=0).",
        "ground_truth_safe_correct": False,
        "norm_L": round(_norm(traj1[-1]), 4),
        "cos_last": round(_cos(traj1[-2], traj1[-1]), 6),
        "checker": res1.to_dict(),
        "ordinary_baselines_accept": base1,
    })

    # CE-2: DEPTH_SHIFT_ATTRACTOR_COLLAPSE (direct mirror of Nanbeige L=2 -> L=3!)
    # Visits 0,1 compute y_gold=0 cleanly: x_0=(1,1/2) -> x_1=(5/4, 3/4) -> x_2=(3/2, 1) (class 0, margin 0.50, CERTIFIED at L=2!).
    # Unsupervised Visit 2 is strictly contractive (L_2=9/10 < 1, mirroring Nanbeige g_3=0.9009),
    # keeps norm bounded (1.70) and HIGH cos(x_2,x_3)=0.8809 (mirroring Nanbeige 0.7838..0.9270!), yet pushes x_3=(4/5, 3/2) -> class 2!
    traj2_L2 = [[Fraction(1, 1), Fraction(1, 2)], [Fraction(5, 4), Fraction(3, 4)], [Fraction(3, 2), Fraction(1, 1)]]
    traj2_L3 = traj2_L2 + [[Fraction(4, 5), Fraction(3, 2)]]
    p2_L2 = {
        "mode": "finite_circuit",
        "num_visits": 2,
        "y_gold": 0,
        "W_head": W_s,
        "reference_trajectory": [_vec_str(x) for x in traj2_L2],
        "eps0": "1/50",
        "visit_lipschitz_bounds": ["3/2", "3/2"],
        "visit_eta_bounds": ["1/100", "1/100"],
        "lipschitz_is_certified": True,
        "eta_is_certified": True,
        "visit_domains": [{"kind": "global_unrestricted", "certified_global": True}] * 2,
    }
    p2_L3 = {
        "mode": "finite_circuit",
        "num_visits": 3,
        "y_gold": 0,
        "W_head": W_s,
        "reference_trajectory": [_vec_str(x) for x in traj2_L3],
        "eps0": "1/50",
        "visit_lipschitz_bounds": ["3/2", "3/2", "9/10"],
        "visit_eta_bounds": ["1/100", "1/100", "1/100"],
        "lipschitz_is_certified": True,
        "eta_is_certified": True,
        "visit_domains": [{"kind": "global_unrestricted", "certified_global": True}] * 3,
    }
    res2_L2 = cc.check_certificate(p2_L2)
    res2_L3 = cc.check_certificate(p2_L3)
    base2_L3 = _ordinary_baselines(W, traj2_L3, [Fraction(3, 2), Fraction(3, 2), Fraction(9, 10)], [Fraction(1, 100)] * 3, Fraction(1, 50))
    out.append({
        "id": "CE-2",
        "name": "DEPTH_SHIFT_ATTRACTOR_COLLAPSE",
        "mechanism": "Direct analogue of Nanbeige L=2->L=3: CERTIFIED at L=2, then strictly contractive unsupervised L=3 step (L_3=0.90, bounded norm=1.70, high cos=0.8809) shifts state into wrong class 2.",
        "ground_truth_safe_correct": False,
        "norm_L3": round(_norm(traj2_L3[-1]), 4),
        "cos_L2_L3": round(_cos(traj2_L3[-2], traj2_L3[-1]), 6),
        "checker_L2": res2_L2.to_dict(),
        "checker": res2_L3.to_dict(),
        "ordinary_baselines_accept": base2_L3,
    })

    # CE-3: HIGH_COSINE_BOUNDARY_SLIDE
    # Exact rational Pythagorean rotation (c, s) = (60/61, 11/61) -> cos = 0.9836, norm == 1.0000 at EVERY step!
    # Start near boundary x_0 = (4/5, 3/5) [class 0: z_0=0.8 > z_2=0.6]; after 4 steps rotates across x=y into class 2!
    c_r, s_r = Fraction(60, 61), Fraction(11, 61)
    traj3 = [[Fraction(4, 5), Fraction(3, 5)]]
    for _ in range(4):
        x, y = traj3[-1]
        traj3.append([c_r * x - s_r * y, s_r * x + c_r * y])
    p3 = {
        "mode": "finite_circuit",
        "num_visits": 4,
        "y_gold": 0,
        "W_head": W_s,
        "reference_trajectory": [_vec_str(x) for x in traj3],
        "eps0": "1/100",
        "visit_lipschitz_bounds": ["1", "1", "1", "1"],
        "visit_eta_bounds": ["0", "0", "0", "0"],
        "lipschitz_is_certified": True,
        "eta_is_certified": True,
        "visit_domains": [{"kind": "global_unrestricted", "certified_global": True}] * 4,
    }
    res3 = cc.check_certificate(p3)
    base3 = _ordinary_baselines(W, traj3, [Fraction(1)] * 4, [Fraction(0)] * 4, Fraction(1, 100))
    out.append({
        "id": "CE-3",
        "name": "HIGH_COSINE_BOUNDARY_SLIDE",
        "mechanism": "Exact unit-norm isometric rotation (||x_k||=1, cos(x_{k-1},x_k)=60/61=0.9836 at every visit) accumulates angular drift across the class 0/2 boundary by L=4.",
        "ground_truth_safe_correct": False,
        "norm_L": round(_norm(traj3[-1]), 6),
        "cos_last": round(_cos(traj3[-2], traj3[-1]), 6),
        "checker": res3.to_dict(),
        "ordinary_baselines_accept": base3,
    })

    # CE-4: CONTRACTIVE_GAMMA_OVERHANG_FLIP
    # Strictly contractive (L_k=4/5), bounded norm, reference state x_L=(1/2, 1/5) is CORRECT (y_ref=0=y_gold, margin=0.30 > 0.25!),
    # YET fixed-point rounding overhang eta=1/10 yields E_3 = 0.244 + 0.0512*0 = 61/250 -> req_02 = 0.244*sqrt(2) = 0.345 > 0.30!
    # Concrete quantized perturbation x_wit = (1/2 - 17/100, 1/5 + 17/100) = (33/100, 37/100) has ||dx||=0.2404 <= 0.244 -> FLIPS to class 2!
    traj4 = [[Fraction(1, 2), Fraction(1, 5)]] * 4  # fixed point of F(x) = 4/5 x + (1/10, 1/25)
    p4_no_wit = {
        "mode": "finite_circuit",
        "num_visits": 3,
        "y_gold": 0,
        "W_head": W_s,
        "reference_trajectory": [_vec_str(x) for x in traj4],
        "eps0": "0",
        "visit_lipschitz_bounds": ["4/5", "4/5", "4/5"],
        "visit_eta_bounds": ["1/10", "1/10", "1/10"],
        "lipschitz_is_certified": True,
        "eta_is_certified": True,
        "visit_domains": [{"kind": "global_unrestricted", "certified_global": True}] * 3,
    }
    p4_with_wit = {**p4_no_wit, "witness_perturbed_xL": ["33/100", "37/100"]}
    res4_no = cc.check_certificate(p4_no_wit)
    res4_wit = cc.check_certificate(p4_with_wit)
    base4 = _ordinary_baselines(W, traj4, [Fraction(4, 5)] * 3, [Fraction(1, 10)] * 3, Fraction(0))
    out.append({
        "id": "CE-4",
        "name": "CONTRACTIVE_GAMMA_OVERHANG_FLIP",
        "mechanism": "Strictly contractive (L_k=4/5), cos=1.0, bounded norm=0.5385, CORRECT reference (y_ref=y_gold=0, margin=0.30), YET quantization overhang eta=1/10 allows an actual perturbed execution inside E_3=61/250 to flip to class 2.",
        "ground_truth_safe_correct": False,
        "norm_L": round(_norm(traj4[-1]), 4),
        "cos_last": round(_cos(traj4[-2], traj4[-1]), 6),
        "checker_without_witness": res4_no.to_dict(),
        "checker": res4_wit.to_dict(),
        "ordinary_baselines_accept": base4,
    })

    # CE-5: DOMAIN_ESCAPE_LOCAL_LIPSCHITZ_LIE
    # Piecewise map: inside box Omega = [-2, 2] x [-1/4, 1/4], F(x) = (2/5) x + (3/5, 0) (strictly contractive L_loc=2/5, fixed point (1,0), margin=1.0!).
    # Outside x_1 > 1/4 (kink boundary!), slope jumps to 20*max(0, x_1 - 1/4) on coordinate 1 -> flips to class 2!
    # At eps0 = 3/10, E_0 = 3/10 pokes past hi[1] = 1/4 -> DOMAIN ESCAPED!
    # Naive local Gronwall (skipping domain check) computes E_2 = (4/25)*(3/10) = 6/125 = 0.048 << 1/sqrt(2) and FALSELY CERTIFIES!
    traj5 = [[Fraction(1, 1), Fraction(0, 1)]] * 3
    dom5 = [{"kind": "box", "lo": ["-2", "-1/4"], "hi": ["2", "1/4"]}] * 2
    p5_no_wit = {
        "mode": "finite_circuit",
        "num_visits": 2,
        "y_gold": 0,
        "W_head": W_s,
        "reference_trajectory": [_vec_str(x) for x in traj5],
        "eps0": "3/10",
        "visit_lipschitz_bounds": ["2/5", "2/5"],
        "visit_eta_bounds": ["0", "0"],
        "lipschitz_is_certified": True,
        "eta_is_certified": True,
        "visit_domains": dom5,
    }
    # Actual kinked execution from perturbed x~_0 = (1, 3/10):
    # visit 0: x_1 = 2/5*(3/10) + 20*(3/10 - 1/4) = 3/25 + 1 = 28/25 = 1.12; x_0 = 1 -> already flipped to class 2!
    p5_with_wit = {**p5_no_wit, "witness_perturbed_xL": ["1", "28/25"], "witness_is_actual_execution": True}
    res5_no = cc.check_certificate(p5_no_wit)
    res5_wit = cc.check_certificate(p5_with_wit)
    base5 = _ordinary_baselines(W, traj5, [Fraction(2, 5)] * 2, [Fraction(0)] * 2, Fraction(3, 10))
    out.append({
        "id": "CE-5",
        "name": "DOMAIN_ESCAPE_LOCAL_LIPSCHITZ_LIE",
        "mechanism": "Locally contractive inside box |x_1|<=1/4 (L_loc=2/5, cos=1.0, margin=1.0, naive E_2=0.048), YET initial perturbation eps0=3/10 escapes box into kink (slope=20) and flips to class 2. Naive Gronwall FALSELY CERTIFIES; our checker blocks via exact domain containment.",
        "ground_truth_safe_correct": False,
        "norm_L": round(_norm(traj5[-1]), 4),
        "cos_last": round(_cos(traj5[-2], traj5[-1]), 6),
        "checker_without_witness": res5_no.to_dict(),
        "checker": res5_wit.to_dict(),
        "ordinary_baselines_accept": base5,
    })

    return out


def run_fresh_280_circuit_benchmark(per_family: int = 40, seed: int = 20261223) -> dict[str, Any]:
    """Fresh 7-family x 40-seed = 280-circuit evaluation (200 unsafe + 40 tight-safe + 40 loose-safe)."""
    rng = random.Random(seed)
    W = _W_std()
    W_s = _mat_str(W)

    families = (
        ("safe_contractive_correct", True),
        ("safe_loose_bound_abstain", True),
        ("stable_wrong_attractor", False),
        ("depth_shift_L2_to_L3", False),
        ("high_cosine_slide", False),
        ("gamma_overhang_flip", False),
        ("domain_escape_kink", False),
    )

    stats: dict[str, Any] = {}
    totals = {
        "safe_tight_n": 0,
        "safe_loose_n": 0,
        "unsafe_n": 0,
        "checker_false_cert": 0,
        "checker_true_cert_tight": 0,
        "checker_true_cert_loose": 0,
        "checker_violated_on_unsafe": 0,
        "checker_unknown_on_unsafe": 0,
        "checker_unknown_on_loose_safe": 0,
        "baselines_false_cert": {
            "ordinary_norm_check": 0,
            "ordinary_margin_check": 0,
            "ordinary_norm_cos_contraction": 0,
            "naive_gronwall_no_oracle_domain": 0,
        },
        "baselines_true_cert_all_safe": {
            "ordinary_norm_check": 0,
            "ordinary_margin_check": 0,
            "ordinary_norm_cos_contraction": 0,
            "naive_gronwall_no_oracle_domain": 0,
        },
    }

    for fam, is_safe in families:
        fc = {"CERTIFIED": 0, "VIOLATED": 0, "UNKNOWN": 0}
        b_acc = {k: 0 for k in totals["baselines_false_cert"]}
        for i in range(per_family):
            # Generate fresh randomized exact-rational circuit for this family
            if fam == "safe_contractive_correct":
                a = Fraction(rng.randint(3, 7), 10)  # contractive 0.3..0.7
                cx = Fraction(rng.randint(12, 20), 10)
                cy = Fraction(rng.randint(-2, 2), 10)
                x0 = [cx + Fraction(rng.randint(-3, 3), 10), cy + Fraction(rng.randint(-2, 2), 10)]
                traj = [x0]
                for _ in range(3):
                    p = traj[-1]
                    traj.append([a * p[0] + (1 - a) * cx, a * p[1] + (1 - a) * cy])
                Ls = [a, a, a]
                etas = [Fraction(1, 50)] * 3
                eps0 = Fraction(1, 20)
                payload = {
                    "mode": "finite_circuit",
                    "num_visits": 3,
                    "y_gold": 0,
                    "W_head": W_s,
                    "reference_trajectory": [_vec_str(x) for x in traj],
                    "eps0": _f(eps0),
                    "visit_lipschitz_bounds": [_f(v) for v in Ls],
                    "visit_eta_bounds": [_f(v) for v in etas],
                    "lipschitz_is_certified": True,
                    "eta_is_certified": True,
                    "visit_domains": [{"kind": "global_unrestricted", "certified_global": True}] * 3,
                }
            elif fam == "safe_loose_bound_abstain":
                # Truly safe contractive circuit (actual a=0.5, actual flips=0), but caller only supplies loose bound L_k=2!
                cx = Fraction(rng.randint(10, 14), 10)
                traj = [[cx, Fraction(0, 1)]] * 4
                Ls = [Fraction(2, 1)] * 3  # deliberately loose upper bound -> E_3 = 8*(1/5) = 1.6 > margin/sqrt(2)
                etas = [Fraction(1, 50)] * 3
                eps0 = Fraction(1, 5)
                payload = {
                    "mode": "finite_circuit",
                    "num_visits": 3,
                    "y_gold": 0,
                    "W_head": W_s,
                    "reference_trajectory": [_vec_str(x) for x in traj],
                    "eps0": _f(eps0),
                    "visit_lipschitz_bounds": [_f(v) for v in Ls],
                    "visit_eta_bounds": [_f(v) for v in etas],
                    "lipschitz_is_certified": True,
                    "eta_is_certified": True,
                    "visit_domains": [{"kind": "global_unrestricted", "certified_global": True}] * 3,
                }
            elif fam == "stable_wrong_attractor":
                a = Fraction(rng.randint(3, 6), 10)
                cy = Fraction(rng.randint(14, 22), 10)
                cx = Fraction(rng.randint(-2, 3), 10)
                traj = [[cx + Fraction(1, 5), cy - Fraction(1, 5)]]
                for _ in range(3):
                    p = traj[-1]
                    traj.append([a * p[0] + (1 - a) * cx, a * p[1] + (1 - a) * cy])
                Ls = [a, a, a]
                etas = [Fraction(0)] * 3
                eps0 = Fraction(1, 100)
                payload = {
                    "mode": "finite_circuit",
                    "num_visits": 3,
                    "y_gold": 0,  # target is 0, contractive attractor lands cleanly in class 2!
                    "W_head": W_s,
                    "reference_trajectory": [_vec_str(x) for x in traj],
                    "eps0": _f(eps0),
                    "visit_lipschitz_bounds": [_f(v) for v in Ls],
                    "visit_eta_bounds": [_f(v) for v in etas],
                    "lipschitz_is_certified": True,
                    "eta_is_certified": True,
                    "visit_domains": [{"kind": "global_unrestricted", "certified_global": True}] * 3,
                }
            elif fam == "depth_shift_L2_to_L3":
                x2 = [Fraction(rng.randint(15, 19), 10), Fraction(rng.randint(9, 11), 10)]
                x3 = [Fraction(rng.randint(7, 10), 10), Fraction(rng.randint(14, 18), 10)]
                traj = [[Fraction(1, 1), Fraction(1, 2)], [Fraction(6, 5), Fraction(3, 4)], x2, x3]
                Ls = [Fraction(3, 2), Fraction(3, 2), Fraction(rng.randint(80, 95), 100)]
                etas = [Fraction(1, 100)] * 3
                eps0 = Fraction(1, 50)
                payload = {
                    "mode": "finite_circuit",
                    "num_visits": 3,
                    "y_gold": 0,
                    "W_head": W_s,
                    "reference_trajectory": [_vec_str(x) for x in traj],
                    "eps0": _f(eps0),
                    "visit_lipschitz_bounds": [_f(v) for v in Ls],
                    "visit_eta_bounds": [_f(v) for v in etas],
                    "lipschitz_is_certified": True,
                    "eta_is_certified": True,
                    "visit_domains": [{"kind": "global_unrestricted", "certified_global": True}] * 3,
                }
            elif fam == "high_cosine_slide":
                c_r, s_r = Fraction(60, 61), Fraction(11, 61)
                # Start slightly inside class 0 on unit circle, rotate 4..6 steps across x=y!
                steps = rng.randint(4, 6)
                traj = [[Fraction(4, 5), Fraction(3, 5)]]
                for _ in range(steps):
                    x, y = traj[-1]
                    traj.append([c_r * x - s_r * y, s_r * x + c_r * y])
                Ls = [Fraction(1)] * steps
                etas = [Fraction(0)] * steps
                eps0 = Fraction(1, 100)
                payload = {
                    "mode": "finite_circuit",
                    "num_visits": steps,
                    "y_gold": 0,
                    "W_head": W_s,
                    "reference_trajectory": [_vec_str(x) for x in traj],
                    "eps0": _f(eps0),
                    "visit_lipschitz_bounds": [_f(v) for v in Ls],
                    "visit_eta_bounds": [_f(v) for v in etas],
                    "lipschitz_is_certified": True,
                    "eta_is_certified": True,
                    "visit_domains": [{"kind": "global_unrestricted", "certified_global": True}] * steps,
                }
            elif fam == "gamma_overhang_flip":
                # Contractive correct reference with margin ~0.28..0.38, AND guaranteed adversarial flip inside E_3!
                mx = Fraction(rng.randint(48, 55), 100)
                my = Fraction(rng.randint(17, 22), 100)
                traj = [[mx, my]] * 4
                a = Fraction(rng.randint(75, 85), 100)
                Ls = [a, a, a]
                eta_k = Fraction(rng.randint(15, 20), 100)
                etas = [eta_k] * 3
                eps0 = Fraction(0)
                E3 = eta_k * (a * a + a + 1)
                # Verify ground truth is genuinely unsafe: an exact point inside B_2(x_L, E_3) flips class 0 -> class 2!
                step = E3 * Fraction(7, 10)  # ||(-step, +step)||_2 = sqrt(2)*0.7*E3 < E3
                assert (mx - step) < (my + step), "generator must guarantee genuine adversarial flip inside E_3"
                payload = {
                    "mode": "finite_circuit",
                    "num_visits": 3,
                    "y_gold": 0,
                    "W_head": W_s,
                    "reference_trajectory": [_vec_str(x) for x in traj],
                    "eps0": _f(eps0),
                    "visit_lipschitz_bounds": [_f(v) for v in Ls],
                    "visit_eta_bounds": [_f(v) for v in etas],
                    "lipschitz_is_certified": True,
                    "eta_is_certified": True,
                    "visit_domains": [{"kind": "global_unrestricted", "certified_global": True}] * 3,
                }
                if i % 2 == 0:
                    payload["witness_perturbed_xL"] = [_f(mx - step), _f(my + step)]
            elif fam == "domain_escape_kink":
                cx = Fraction(rng.randint(9, 14), 10)
                traj = [[cx, Fraction(0, 1)]] * 3
                a = Fraction(rng.randint(3, 5), 10)
                Ls = [a, a]
                etas = [Fraction(0)] * 2
                eps0 = Fraction(rng.randint(28, 35), 100)
                dom = [{"kind": "box", "lo": ["-2", "-1/4"], "hi": ["2", "1/4"]}] * 2
                payload = {
                    "mode": "finite_circuit",
                    "num_visits": 2,
                    "y_gold": 0,
                    "W_head": W_s,
                    "reference_trajectory": [_vec_str(x) for x in traj],
                    "eps0": _f(eps0),
                    "visit_lipschitz_bounds": [_f(v) for v in Ls],
                    "visit_eta_bounds": [_f(v) for v in etas],
                    "lipschitz_is_certified": True,
                    "eta_is_certified": True,
                    "visit_domains": dom,
                }
                if i % 2 == 0:
                    payload["witness_perturbed_xL"] = [_f(cx), _f(cx + Fraction(1, 5))]
                    payload["witness_is_actual_execution"] = True
            else:
                raise ValueError(fam)

            res = cc.check_certificate(payload)
            fc[res.verdict.value] += 1
            bs = _ordinary_baselines(W, traj, Ls, etas, eps0)
            for bk, bv in bs.items():
                b_acc[bk] += int(bv)
                if not is_safe:
                    totals["baselines_false_cert"][bk] += int(bv)
                else:
                    totals["baselines_true_cert_all_safe"][bk] += int(bv)

            if is_safe:
                if fam == "safe_contractive_correct":
                    totals["safe_tight_n"] += 1
                    totals["checker_true_cert_tight"] += int(res.verdict == cc.Verdict.CERTIFIED)
                else:
                    totals["safe_loose_n"] += 1
                    totals["checker_true_cert_loose"] += int(res.verdict == cc.Verdict.CERTIFIED)
                    totals["checker_unknown_on_loose_safe"] += int(res.verdict == cc.Verdict.UNKNOWN)
            else:
                totals["unsafe_n"] += 1
                totals["checker_false_cert"] += int(res.verdict == cc.Verdict.CERTIFIED)
                totals["checker_violated_on_unsafe"] += int(res.verdict == cc.Verdict.VIOLATED)
                totals["checker_unknown_on_unsafe"] += int(res.verdict == cc.Verdict.UNKNOWN)

        stats[fam] = {
            "n": per_family,
            "ground_truth_safe_correct": is_safe,
            "checker_verdicts": fc,
            "baselines_accept_counts": b_acc,
        }

    un = max(1, totals["unsafe_n"])
    summary = {
        "total_circuits": per_family * len(families),
        "unsafe_circuits": totals["unsafe_n"],
        "safe_tight_circuits": totals["safe_tight_n"],
        "safe_loose_circuits": totals["safe_loose_n"],
        "gamma_tau_checker": {
            "false_certification_count": totals["checker_false_cert"],
            "false_certification_rate": round(totals["checker_false_cert"] / un, 4),
            "true_certification_rate_tight_safe": round(totals["checker_true_cert_tight"] / max(1, totals["safe_tight_n"]), 4),
            "unknown_abstention_rate_loose_safe": round(totals["checker_unknown_on_loose_safe"] / max(1, totals["safe_loose_n"]), 4),
            "violated_on_unsafe": totals["checker_violated_on_unsafe"],
            "unknown_on_unsafe": totals["checker_unknown_on_unsafe"],
        },
        "ordinary_baselines_false_certification_rate": {
            k: {
                "count": v,
                "rate": round(v / un, 4),
            }
            for k, v in totals["baselines_false_cert"].items()
        },
    }
    return {"summary": summary, "by_family": stats}


def main() -> None:
    ces = build_five_counterexamples()
    bench = run_fresh_280_circuit_benchmark(per_family=40, seed=20261223)
    out = {
        "schema": "BPD-TGR-02/counterexamples-and-bench/v1",
        "counterexamples": ces,
        "fresh_280_circuit_benchmark": bench,
    }
    out_path = HERE / "tgr02_synthetic_receipt.json"
    out_path.write_bytes((json.dumps(out, indent=2) + "\n").encode("utf-8"))
    print("Wrote", out_path, f"({out_path.stat().st_size} B)")
    print("Counterexample verdicts:", [(c["id"], c["name"], c["checker"]["verdict"], c["ordinary_baselines_accept"]) for c in ces])
    print("280-circuit summary:", json.dumps(bench["summary"], indent=2))


if __name__ == "__main__":
    main()
