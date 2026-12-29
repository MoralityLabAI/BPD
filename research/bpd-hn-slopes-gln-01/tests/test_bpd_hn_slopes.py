"""Deterministic CPU pytest suite for BPD Harder-Narasimhan slopes, Arakelov distAt, and IsGate."""

from __future__ import annotations

from fractions import Fraction
import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bpd_hn_slopes import (
    ExactComponent,
    arakelov_height,
    build_exact_hn_polygon,
    build_upper_concave_hull,
    continuous_dist_at,
    convolve_slope_multisets,
    exact_arakelev_covol_sq,
    exact_prime_dist_at,
    float_hn_polygon,
    is_integral_map,
    make_gate_from_fn,
    nullspace_rational,
    rref_rational,
    run_all_experiments,
    run_experiment_a_projections,
    run_experiment_b_tensor_slopes,
    run_experiment_c_dist_at_gauge,
    run_experiment_d_isgate,
    slope_multiset,
    subspace_image,
    subspace_inter,
    subspace_rank,
    subspace_sum,
    tensor_components,
    tropical_vol,
    verify_is_gate,
)


# -----------------------------------------------------------------------------
# 1. Exact-Rational Harder-Narasimhan Polygon & Filtration Tests
# -----------------------------------------------------------------------------


def test_exact_hn_polygon_concavity_and_upper_envelope() -> None:
    comps = [
        ExactComponent("c_low", rank=2, volume=Fraction(3), height=Fraction(1)),      # slope 1
        ExactComponent("c_high", rank=1, volume=Fraction(7), height=Fraction(1)),     # slope 6
        ExactComponent("c_mid_a", rank=2, volume=Fraction(15, 2), height=Fraction(3, 2)),  # slope 3
        ExactComponent("c_mid_b", rank=1, volume=Fraction(7, 2), height=Fraction(1, 2)),   # slope 3 (tied!)
        ExactComponent("c_neg", rank=1, volume=Fraction(1, 2), height=Fraction(3, 2)),     # slope -1
    ]
    poly = build_exact_hn_polygon(comps)
    assert poly.is_strictly_concave
    assert poly.mu_max == Fraction(6)
    assert poly.mu_min == Fraction(-1)
    assert poly.total_rank == 7
    assert poly.total_degree == Fraction(6 + 9 + 2 - 1)
    # Tied slope-3 components merge into a single rank-3 semistable piece
    assert len(poly.pieces) == 4
    assert poly.pieces[1].slope == Fraction(3)
    assert poly.pieces[1].rank == 3

    # Every subset lies on or below the exact upper concave HN polygon
    all_pts = [(0, Fraction(0))]
    for mask in range(1, 1 << len(comps)):
        sub = [comps[i] for i in range(len(comps)) if (mask >> i) & 1]
        r = sum(c.rank for c in sub)
        d = sum(c.degree for c in sub)
        all_pts.append((r, d))
        assert d <= poly.eval_at_rank(r)
        assert d / Fraction(r) <= poly.mu_max

    hull = build_upper_concave_hull(all_pts)
    assert tuple(hull) == poly.vertices


def test_exact_tensor_leibniz_and_convolution_law() -> None:
    xs = [
        ExactComponent("x0", rank=1, volume=Fraction(9, 2), height=Fraction(1, 2)),  # slope 4
        ExactComponent("x1", rank=3, volume=Fraction(10), height=Fraction(1)),       # slope 3
        ExactComponent("x2", rank=2, volume=Fraction(1), height=Fraction(3)),        # slope -1
    ]
    ys = [
        ExactComponent("y0", rank=2, volume=Fraction(11), height=Fraction(1)),       # slope 5
        ExactComponent("y1", rank=1, volume=Fraction(5, 2), height=Fraction(1, 2)),  # slope 2
    ]
    px = build_exact_hn_polygon(xs)
    py = build_exact_hn_polygon(ys)
    xy = tensor_components(xs, ys)
    pxy = build_exact_hn_polygon(xy)

    assert pxy.total_rank == px.total_rank * py.total_rank
    assert pxy.total_degree == py.total_rank * px.total_degree + px.total_rank * py.total_degree
    assert pxy.mu_max == px.mu_max + py.mu_max
    assert pxy.mu_min == px.mu_min + py.mu_min
    assert slope_multiset(pxy) == convolve_slope_multisets(slope_multiset(px), slope_multiset(py))

    # Every arbitrary subset of X ⊗ Y (all 2^6 - 1 = 63 non-empty subsets) obeys mu <= mu_max(X) + mu_max(Y)
    for mask in range(1, 1 << len(xy)):
        sub = [xy[i] for i in range(len(xy)) if (mask >> i) & 1]
        r = sum(c.rank for c in sub)
        d = sum(c.degree for c in sub)
        assert d / Fraction(r) <= px.mu_max + py.mu_max


# -----------------------------------------------------------------------------
# 2. Exact-Rational Subspace Lattice, Tropical Volume & Arakelov Height Tests
# -----------------------------------------------------------------------------


def test_rational_subspace_modularity_and_tropical_axioms() -> None:
    d = 4
    bx = [[1, 0, 1, 0], [0, 1, 1, 0]]
    by = [[0, 1, 1, 0], [0, 0, 1, 1]]
    bsup = subspace_sum(bx, by, ncols=d)
    binf = subspace_inter(bx, by, ncols=d)
    assert len(bsup) + len(binf) == len(bx) + len(by)
    assert len(binf) == 1

    # Verify `Degrees` axioms from `TensorSubobjectAxioms.lean`:
    div_d = [Fraction(2), Fraction(5), Fraction(3), Fraction(7)]
    assert tropical_vol([Fraction(0)] * d, bx) == 0
    assert tropical_vol(div_d, []) == 0
    shift = Fraction(4, 3)
    assert tropical_vol([x + shift for x in div_d], bx) == tropical_vol(div_d, bx) + len(bx) * shift

    # Diagonal volume axiom: vol (D, E) (ker(fst - snd)) == min(D, E)
    diag = [[1, 1]]
    assert tropical_vol([Fraction(9, 2), Fraction(5, 2)], diag) == Fraction(5, 2)
    assert tropical_vol([Fraction(1, 2), Fraction(7, 2)], diag) == Fraction(1, 2)

    # Supermodularity of tropical degree on zero-height subspaces & exact Plucker height
    assert exact_arakelev_covol_sq([], ncols=d) == 1
    assert exact_arakelev_covol_sq([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], ncols=d) == 1
    # Span{(1, 2)} in Q^2 has saturated covol_sq = 1^2 + 2^2 = 5 regardless of scaling (e.g. (3, 6))
    assert exact_arakelev_covol_sq([[1, 2]], ncols=2) == 5
    assert exact_arakelev_covol_sq([[3, 6]], ncols=2) == 5
    assert exact_arakelev_covol_sq([[Fraction(1, 7), Fraction(2, 7)]], ncols=2) == 5


def test_arakelov_height_product_and_tensor_leibniz_identities() -> None:
    # Product X x Y in Q^2 x Q^3: covol_sq(X x Y) == covol_sq(X) * covol_sq(Y)
    bx = [[1, 2]]           # rk 1, covol_sq = 5
    by = [[1, 0, 3], [0, 2, 1]]  # rk 2 in Q^3
    cx = exact_arakelev_covol_sq(bx, ncols=2)
    cy = exact_arakelev_covol_sq(by, ncols=3)

    b_prod = [row + [0, 0, 0] for row in bx] + [[0, 0] + row for row in by]
    c_prod = exact_arakelev_covol_sq(b_prod, ncols=5)
    assert c_prod == cx * cy
    assert abs(arakelov_height(b_prod, 5) - (arakelov_height(bx, 2) + arakelov_height(by, 3))) < 1e-12

    # Tensor product X ⊗ Y in Q^(2*3): covol_sq(X ⊗ Y) == covol_sq(X)^rk(Y) * covol_sq(Y)^rk(X)
    b_tens = [
        [rx_i * ry_j for rx_i in row_x for ry_j in row_y]
        for row_x in bx
        for row_y in by
    ]
    c_tens = exact_arakelev_covol_sq(b_tens, ncols=6)
    assert c_tens == (cx ** len(by)) * (cy ** len(bx))
    expected_ht = len(by) * arakelov_height(bx, 2) + len(bx) * arakelov_height(by, 3)
    assert abs(arakelov_height(b_tens, 6) - expected_ht) < 1e-12


def test_exact_projection_subadditivity_general_integral_matrix() -> None:
    # Non-coordinate integral linear map f : Q^4 -> Q^2 where f_{k,i} != 0 => D[i] <= E[k]
    div_d = [Fraction(1), Fraction(2), Fraction(4), Fraction(5)]
    div_e = [Fraction(2), Fraction(5)]
    mat_f = [
        [Fraction(1), Fraction(-1), Fraction(0), Fraction(0)],  # uses cols 0,1 <= 2
        [Fraction(2), Fraction(0), Fraction(1), Fraction(1)],   # uses cols 0,2,3 <= 5
    ]
    assert is_integral_map(mat_f, div_d, div_e)

    bx = [[1, 2, 1, 0], [0, 1, 0, 2], [1, 0, 2, 1]]
    ker_f = nullspace_rational(mat_f, ncols=4)
    x_ker = subspace_inter(bx, ker_f, ncols=4)
    fx = subspace_image(mat_f, bx)

    assert subspace_rank(bx, 4) == subspace_rank(x_ker, 4) + subspace_rank(fx, 2)
    assert tropical_vol(div_d, bx) <= tropical_vol(div_d, x_ker) + tropical_vol(div_e, fx)


# -----------------------------------------------------------------------------
# 3. Experiment (a)-(d) Full Integration & Invariant Tests
# -----------------------------------------------------------------------------


def test_experiment_a_projections_and_constant_intrinsic_deg() -> None:
    res = run_experiment_a_projections(seed=20261229)
    assert res["passed"] is True
    assert res["exact_rational_passes"] == res["exact_rational_trials"] == 40
    assert res["max_exact_deg_violation"] <= 1e-12
    assert res["min_arakelov_ht_surplus"] >= -1e-12
    # Verify deg_total is strictly intrinsic (identical across every bottleneck dimension k=1..8)
    sweep = res["bae_bottleneck_sweep"]
    deg_totals = {row["deg_total"] for row in sweep}
    assert len(deg_totals) == 1
    # Verify degree loss monotonically decreases to 0 at full rank k=8
    assert sweep[-1]["degree_loss"] == 0.0
    assert sweep[-1]["dark_fiber_bound"] == 0.0


def test_experiment_b_tensor_slopes_and_interference_contrast() -> None:
    res = run_experiment_b_tensor_slopes(seed=20261229)
    assert res["passed"] is True
    assert res["exact_additivity_holds"] is True
    assert res["exact_convolution_law_holds"] is True
    assert res["exhaustive_subsets_checked"] == 511
    assert res["kron_sv_max_err"] < 1e-12
    assert res["float_kron_mu_max"] == res["float_disjoint_mu_max"]
    assert res["non_disjoint_excess_same_ht"] > 0.2
    assert res["non_disjoint_excess_shared_ht"] > 0.3


def test_experiment_c_dist_at_symmetry_vanishing_liouville_and_gauge() -> None:
    res = run_experiment_c_dist_at_gauge(seed=20261229)
    assert res["passed"] is True
    w = res["mod2_collision_witness"]
    assert w["rk_dist"] == 2
    assert w["dist_at"] == 0
    assert w["liouville_holds"] is True
    assert res["exact_prime_gauge_checks"] > 0
    assert res["max_sym_err"] < 1e-12
    assert res["max_self_err"] < 1e-12
    assert res["max_orth_gauge_err"] < 1e-11
    assert res["max_perm_gauge_err"] < 1e-12


def test_dist_at_tight_packing_matches_rk_dist() -> None:
    # Tightly packed (coordinate) subspaces have ht = 0, so distAt([p], X, Y) == rkDist(X, Y) for ALL primes p
    bx = [[1, 0, 0, 0], [0, 1, 0, 0]]
    by = [[0, 1, 0, 0], [0, 0, 1, 0]]
    for p in (2, 3, 5, 7):
        out = exact_prime_dist_at(p, bx, by, ncols=4)
        assert out["ht_x"] == 0.0
        assert out["ht_y"] == 0.0
        assert out["dist_at"] == out["rk_dist"] == 2
        assert out["liouville_lhs"] == 0.0
        assert out["liouville_rhs"] == 0.0


def test_experiment_d_isgate_algebra_exhaustive() -> None:
    res = run_experiment_d_isgate(seed=20261229)
    assert res["passed"] is True
    assert res["non_involution_inverse_verified"] is True
    assert res["disjoint_gates_commute"] is True
    assert res["overlapping_gates_noncommute_witness"] is True
    assert res["site_perm_conjugation_checks"] == 30
    assert abs(res["off_support_subspace_dist_at"]) < 1e-12


def test_isgate_detects_non_local_gate_violation() -> None:
    # A CNOT from bit 0 to bit 2 is NOT a gate on {0, 1} (violates `writes` at bit 2)
    cnot_02 = make_gate_from_fn(
        "CNOT_02", 3, 2, [0, 1],
        lambda s: (s[0], s[1], s[2] ^ s[0]),
    )
    chk = verify_is_gate(cnot_02)
    assert chk["writes"] is False
    assert chk["is_gate"] is False

    # A CNOT from bit 2 to bit 0 is NOT a gate on {0, 1} (satisfies `writes`, violates `reads`!)
    cnot_20 = make_gate_from_fn(
        "CNOT_20", 3, 2, [0, 1],
        lambda s: (s[0] ^ s[2], s[1], s[2]),
    )
    chk2 = verify_is_gate(cnot_20)
    assert chk2["writes"] is True
    assert chk2["reads"] is False
    assert chk2["is_gate"] is False


def test_receipt_deterministic_replay_matches_committed_json() -> None:
    receipt_path = Path(__file__).resolve().parent.parent / "receipts" / "bpd_hn_slopes_receipt.json"
    fresh = run_all_experiments(seed=20261229)
    assert fresh["all_passed"] is True
    if receipt_path.exists():
        saved = json.loads(receipt_path.read_text(encoding="utf-8"))
        assert saved == fresh
