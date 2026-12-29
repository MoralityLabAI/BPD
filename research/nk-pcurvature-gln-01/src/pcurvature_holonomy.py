"""NK-PCURVATURE-GLN-01: Discrete Grothendieck-Katz p-Curvature, Modular Chart Reduction,
Covering-Tower H^1 Trace Audits, and COHOM-COV-SPEC/v1 Gate G5 Diagnostics.

CPU-only (0.0 MiB GPU VRAM), deterministic synthetic transport complexes spanning five
regimes plus a covering-tower H^1 conjugacy audit. No sealed confirmation reserves touched.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import math
from typing import Any, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Section 1: Exact / Floating-Point Discrete Connection & p-Curvature Algebra
# ---------------------------------------------------------------------------

def gauge_conjugate(G: np.ndarray, A: np.ndarray) -> np.ndarray:
    """Compute G @ A @ G^{-1} accurately via linear solve."""
    GA = G @ A
    return np.linalg.solve(G.T, GA.T).T


def discrete_p_curvature(
    Phi: np.ndarray,
    p: int,
    Phi_p: np.ndarray | None = None,
) -> np.ndarray:
    """Discrete p-curvature Psi_p(Phi, Phi_p) = Phi^p - Phi_p (default Phi_p = I)."""
    n = Phi.shape[0]
    ref = np.eye(n, dtype=np.float64) if Phi_p is None else np.asarray(Phi_p, dtype=np.float64)
    return np.linalg.matrix_power(np.asarray(Phi, dtype=np.float64), p) - ref


def normalized_p_curvature(
    Phi: np.ndarray,
    p: int,
    Phi_p: np.ndarray | None = None,
) -> float:
    """Dimension-normalized Frobenius norm ||Psi_p(Phi, Phi_p)||_F / sqrt(n)."""
    n = Phi.shape[0]
    psi = discrete_p_curvature(Phi, p, Phi_p)
    return float(np.linalg.norm(psi, ord="fro") / math.sqrt(n))


def frobenius_defect(Phi: np.ndarray, p: int) -> np.ndarray:
    """Frobenius / orbit-stabilization defect Delta_p(Phi) = Phi^p - Phi."""
    return discrete_p_curvature(Phi, p, Phi)


def normalized_frobenius_defect(Phi: np.ndarray, p: int) -> float:
    """Dimension-normalized Frobenius norm ||Phi^p - Phi||_F / sqrt(n)."""
    n = Phi.shape[0]
    return float(np.linalg.norm(frobenius_defect(Phi, p), ord="fro") / math.sqrt(n))


def cycle_holonomy(edge_ops: Sequence[np.ndarray]) -> np.ndarray:
    """Ordered holonomy Phi_{L-1} @ ... @ Phi_0 along a closed cycle."""
    if not edge_ops:
        raise ValueError("edge_ops must be non-empty")
    n = edge_ops[0].shape[0]
    H = np.eye(n, dtype=np.float64)
    for op in edge_ops:
        H = np.asarray(op, dtype=np.float64) @ H
    return H


def vertex_gauge_transform_cycle(
    edge_ops: Sequence[np.ndarray],
    vertex_gauges: Sequence[np.ndarray],
) -> list[np.ndarray]:
    """Transform cycle edge operators by vertex gauges: Phi'_i = G_{(i+1) mod L} Phi_i G_i^{-1}."""
    L = len(edge_ops)
    if len(vertex_gauges) != L:
        raise ValueError(f"Expected {L} vertex gauges, got {len(vertex_gauges)}")
    out: list[np.ndarray] = []
    for i in range(L):
        g_src = np.asarray(vertex_gauges[i], dtype=np.float64)
        g_dst = np.asarray(vertex_gauges[(i + 1) % L], dtype=np.float64)
        op = np.asarray(edge_ops[i], dtype=np.float64)
        # g_dst @ op @ g_src^{-1}
        transformed = np.linalg.solve(g_src.T, (g_dst @ op).T).T
        out.append(transformed)
    return out


def naive_cycle_coboundary_sum(vertex_potentials: Sequence[float]) -> float:
    """Naive 1-step state-difference cycle sum: sum_i (s_{(i+1) mod L} - s_i) == 0."""
    L = len(vertex_potentials)
    if L == 0:
        return 0.0
    return float(sum(vertex_potentials[(i + 1) % L] - vertex_potentials[i] for i in range(L)))


def wall_nonflatness(
    phi_1: np.ndarray,
    phi_2: np.ndarray,
    phi_3: np.ndarray,
    phi_4: np.ndarray,
) -> float:
    """Latent 2-cell non-flatness ||Phi_2 Phi_1 - Phi_4 Phi_3||_F / max(||Phi_2 Phi_1||_F, ||Phi_4 Phi_3||_F, eps)."""
    lhs = phi_2 @ phi_1
    rhs = phi_4 @ phi_3
    denom = max(float(np.linalg.norm(lhs, "fro")), float(np.linalg.norm(rhs, "fro")), 1e-12)
    return float(np.linalg.norm(lhs - rhs, "fro") / denom)


# ---------------------------------------------------------------------------
# Section 2: Exact Modular Z/pZ Matrix Arithmetic & Fixed-Point Quantization
# ---------------------------------------------------------------------------

def mod_p_mat_mul(A: list[list[int]], B: list[list[int]], p: int) -> list[list[int]]:
    """Exact matrix multiplication over Z/pZ using arbitrary-precision Python ints."""
    n = len(A)
    C = [[0] * n for _ in range(n)]
    for i in range(n):
        row_a = A[i]
        row_c = C[i]
        for k in range(n):
            aik = row_a[k] % p
            if aik == 0:
                continue
            row_b = B[k]
            for j in range(n):
                row_c[j] = (row_c[j] + aik * row_b[j]) % p
    return C


def mod_p_eye(n: int, p: int) -> list[list[int]]:
    return [[1 % p if i == j else 0 for j in range(n)] for i in range(n)]


def mod_p_mat_pow(A: list[list[int]], k: int, p: int) -> list[list[int]]:
    """Binary exponentiation of A^k over Z/pZ."""
    n = len(A)
    res = mod_p_eye(n, p)
    base = [[x % p for x in row] for row in A]
    exp = k
    while exp > 0:
        if exp & 1:
            res = mod_p_mat_mul(res, base, p)
        base = mod_p_mat_mul(base, base, p)
        exp >>= 1
    return res


def mod_p_mat_sub(A: list[list[int]], B: list[list[int]], p: int) -> list[list[int]]:
    n = len(A)
    return [[(A[i][j] - B[i][j]) % p for j in range(n)] for i in range(n)]


def mod_p_is_zero(A: list[list[int]], p: int) -> bool:
    return all((x % p) == 0 for row in A for x in row)


def mod_p_unital_p_curvature(A: list[list[int]], k: int, p: int) -> list[list[int]]:
    """Exact unital k-curvature (A^k - I) mod p over Z/pZ."""
    n = len(A)
    return mod_p_mat_sub(mod_p_mat_pow(A, k, p), mod_p_eye(n, p), p)


def mod_p_frobenius_defect(A: list[list[int]], k: int, p: int) -> list[list[int]]:
    """Exact Frobenius defect (A^k - A) mod p over Z/pZ."""
    return mod_p_mat_sub(mod_p_mat_pow(A, k, p), [[x % p for x in row] for row in A], p)


def mod_p_multiplicative_order(A: list[list[int]], p: int, max_order: int = 128) -> int | None:
    """Smallest m in [1, max_order] such that A^m == I (mod p), else None."""
    n = len(A)
    eye = mod_p_eye(n, p)
    cur = [[x % p for x in row] for row in A]
    for m in range(1, max_order + 1):
        if cur == eye:
            return m
        cur = mod_p_mat_mul(cur, A, p)
    return None


def quantize_chart_fixed_point(
    Phi: np.ndarray,
    bits: int,
    frac_bits: int | None = None,
) -> tuple[list[list[int]], int, np.ndarray]:
    """Symmetric signed fixed-point chart quantization (INT4 / INT8).

    Uses power-of-2 fractional scale S = 2^frac_bits (default frac_bits=2 -> S=4 for INT4;
    frac_bits=6 -> S=64 for INT8), clipped to [-(2^(bits-1)-1), 2^(bits-1)-1].
    Because S is a power of 2, S is invertible modulo every odd prime p >= 3.
    """
    if frac_bits is None:
        frac_bits = 2 if bits == 4 else 6
    scale = 1 << frac_bits
    qmax = (1 << (bits - 1)) - 1
    q_arr = np.clip(np.rint(Phi * scale), -qmax, qmax).astype(np.int64)
    dequant = q_arr.astype(np.float64) / float(scale)
    return q_arr.tolist(), scale, dequant


def quantized_mod_p_matrix(q_int: list[list[int]], scale: int, p: int) -> list[list[int]]:
    """Exact Z/pZ reduction of fixed-point matrix (scale^{-1} * q_int) mod p (requires gcd(scale, p) = 1)."""
    inv_scale = pow(scale % p, -1, p)
    return [[(inv_scale * x) % p for x in row] for row in q_int]


# ---------------------------------------------------------------------------
# Section 3: COHOM-COV-SPEC/v1 Gate G5 (Iterated p-Curvature / Finite Monodromy)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GateG5Result:
    status: str
    g5_passed: bool
    combined_g0_g5_passed: bool
    sigma_min: float
    sigma_max: float
    cond_number: float
    min_unital_p_curv: float
    detected_cover_order: int | None
    prime_unital_p_curv: dict[str, float]
    prime_frobenius_defect: dict[str, float]
    shear_growth_ratio: float
    modular_collapse_warning: bool
    modular_audit: dict[str, Any] | None


def evaluate_gate_g5(
    Phi: np.ndarray,
    *,
    g0_g4_passed: bool = True,
    max_cover_order: int = 12,
    primes: Sequence[int] = (2, 3, 5, 7, 11, 13),
    tau_sigma_min: float = 1e-2,
    tau_unital: float = 1e-6,
    quant_bits: int | None = None,
    mod_primes: Sequence[int] = (3, 5, 7, 11, 13),
) -> GateG5Result:
    """Evaluate COHOM-COV-SPEC/v1 Gate G5 (Iterated p-Curvature / Finite-Monodromy Gate).

    Non-compensatory: passing G5 never overrides a G0-G4 failure, and failing G5 blocks
    finite-cover trivializability certification even when linear G0-G4 pass.
    """
    Phi = np.asarray(Phi, dtype=np.float64)
    svals = np.linalg.svd(Phi, compute_uv=False)
    sigma_min = float(svals[-1])
    sigma_max = float(svals[0])
    cond_number = float(sigma_max / max(sigma_min, 1e-15))

    prime_unital = {str(p): normalized_p_curvature(Phi, p) for p in primes}
    prime_frob = {str(p): normalized_frobenius_defect(Phi, p) for p in primes}

    unital_by_m = {m: normalized_p_curvature(Phi, m) for m in range(1, max_cover_order + 1)}
    detected_order: int | None = None
    for m in range(1, max_cover_order + 1):
        if unital_by_m[m] <= tau_unital:
            detected_order = m
            break
    min_unital = min(unital_by_m.values())

    psi_1 = unital_by_m[1]
    psi_high = prime_unital[str(primes[-1])]
    shear_growth_ratio = float(psi_high / max(psi_1, 1e-12)) if psi_1 > 1e-12 else 0.0

    # Optional quantized mod-p audit
    modular_warning = False
    modular_audit: dict[str, Any] | None = None
    if quant_bits is not None:
        q_int, scale, dequant = quantize_chart_fixed_point(Phi, bits=quant_bits)
        per_p: dict[str, Any] = {}
        for p in mod_primes:
            if math.gcd(scale, p) != 1:
                continue
            Ap = quantized_mod_p_matrix(q_int, scale, p)
            mod_ord = mod_p_multiplicative_order(Ap, p, max_order=max(max_cover_order * 2, p))
            psi_p_zero = mod_p_is_zero(mod_p_unital_p_curvature(Ap, p, p), p)
            coprime_q = 2 if p != 2 else 3
            psi_q_zero = mod_p_is_zero(mod_p_unital_p_curvature(Ap, coprime_q, p), p)
            # Collapse occurs if real operator is non-finite (detected_order is None) yet
            # mod-p chart collapses to trivial order 1 or resonant order p, OR if real
            # cover order m drops strictly mod p.
            collapsed = (
                (detected_order is None and (mod_ord == 1 or psi_p_zero))
                or (detected_order is not None and mod_ord is not None and mod_ord < detected_order)
            )
            if collapsed:
                modular_warning = True
            per_p[str(p)] = {
                "mod_order": mod_ord,
                "psi_p_zero_mod_p": psi_p_zero,
                "coprime_q": coprime_q,
                "psi_q_zero_mod_p": psi_q_zero,
                "modular_collapse": collapsed,
            }
        modular_audit = {
            "bits": quant_bits,
            "scale": scale,
            "dequant_error_fro": float(np.linalg.norm(Phi - dequant, "fro")),
            "per_prime": per_p,
        }

    # Gate decision (fail-closed ordering)
    if sigma_min < tau_sigma_min:
        status = "FAIL_SINGULAR_CONTRACTION_DARK_FIBER"
        g5_passed = False
    elif detected_order is not None:
        status = "PASS_FINITE_COVER_TRIVIALIZABLE"
        g5_passed = True
    else:
        status = "FAIL_NONFINITE_MONODROMY_UNIPOTENT_OR_DRIFT"
        g5_passed = False

    if not g0_g4_passed:
        combined_passed = False
    else:
        combined_passed = g5_passed

    return GateG5Result(
        status=status,
        g5_passed=g5_passed,
        combined_g0_g5_passed=combined_passed,
        sigma_min=sigma_min,
        sigma_max=sigma_max,
        cond_number=cond_number,
        min_unital_p_curv=min_unital,
        detected_cover_order=detected_order,
        prime_unital_p_curv=prime_unital,
        prime_frobenius_defect=prime_frob,
        shear_growth_ratio=shear_growth_ratio,
        modular_collapse_warning=modular_warning,
        modular_audit=modular_audit,
    )


# ---------------------------------------------------------------------------
# Section 4: Synthetic Generators & Five-Regime + Covering-Tower Benchmark
# ---------------------------------------------------------------------------

def _random_well_conditioned_gauge(rng: np.random.Generator, n: int, scale_jump: float = 10.0) -> np.ndarray:
    """Construct invertible chart gauge G = U @ diag(s) @ V^T with controlled condition number."""
    A = rng.standard_normal((n, n))
    U, _, Vt = np.linalg.svd(A)
    s = np.geomspace(1.0, scale_jump, n)
    return U @ np.diag(s) @ Vt


def _block_rotation_matrix(n: int, order: int) -> np.ndarray:
    """Orthogonal matrix in SO(n) with exact finite multiplicative order `order`."""
    theta = 2.0 * math.pi / float(order)
    c, s = math.cos(theta), math.sin(theta)
    M = np.eye(n, dtype=np.float64)
    # Place exact order-m 2x2 rotation blocks on leading 2x2 pairs (for order=2 use -1 diag)
    if order == 2:
        M[0, 0] = -1.0
        M[1, 1] = -1.0
    else:
        M[0, 0], M[0, 1] = c, -s
        M[1, 0], M[1, 1] = s, c
    return M


def run_five_regimes_and_tower(seed: int = 20261229) -> dict[str, Any]:
    """Run all 5 synthetic looped-transformer transport regimes + covering-tower H^1 audit."""
    rng = np.random.default_rng(seed)
    n = 8
    primes = (2, 3, 5, 7, 11, 13)

    # ------------------------------------------------------------------
    # Regime 1: Flat / Trivializable Gauge-Shifted Loop (9x - 21.6x jump)
    # ------------------------------------------------------------------
    # Models Nanbeige 21.59x InterLoopRMSNorm reset under flat transport.
    L = 4
    base_edges = [np.eye(n, dtype=np.float64) for _ in range(L)]
    vertex_gauges = [
        _random_well_conditioned_gauge(rng, n, scale_jump=jump)
        for jump in (1.0, 21.59, 1.05, 8.4)
    ]
    shifted_edges = vertex_gauge_transform_cycle(base_edges, vertex_gauges)
    H_flat_orig = cycle_holonomy(base_edges)
    H_flat_shifted = cycle_holonomy(shifted_edges)
    H_flat_expected = gauge_conjugate(vertex_gauges[0], H_flat_orig)

    # Also test exact gauge equivariance of p-curvature on a generic non-trivial matrix
    G_test = _random_well_conditioned_gauge(rng, n, scale_jump=9.0)
    A_gen = 0.6 * np.eye(n) + 0.15 * rng.standard_normal((n, n))
    A_ref = 0.4 * np.eye(n) + 0.10 * rng.standard_normal((n, n))
    max_equivariance_err = 0.0
    max_trace_invariance_err = 0.0
    for p in (2, 3, 5, 7):
        lhs = discrete_p_curvature(gauge_conjugate(G_test, A_gen), p, gauge_conjugate(G_test, A_ref))
        rhs = gauge_conjugate(G_test, discrete_p_curvature(A_gen, p, A_ref))
        max_equivariance_err = max(max_equivariance_err, float(np.linalg.norm(lhs - rhs, "fro")))
        max_trace_invariance_err = max(
            max_trace_invariance_err,
            abs(float(np.trace(lhs)) - float(np.trace(discrete_p_curvature(A_gen, p, A_ref)))),
        )

    g5_flat = evaluate_gate_g5(H_flat_shifted, primes=primes)
    regime_1 = {
        "name": "flat_gauge_shifted_loop",
        "dim": n,
        "cycle_length": L,
        "scale_jumps": [1.0, 21.59, 1.05, 8.4],
        "cycle_holonomy_equivariance_err": float(np.linalg.norm(H_flat_shifted - H_flat_expected, "fro")),
        "max_unital_p_curv": max(g5_flat.prime_unital_p_curv.values()),
        "max_general_p_curv_equivariance_err": max_equivariance_err,
        "max_general_p_curv_trace_invariance_err": max_trace_invariance_err,
        "gate_g5": asdict(g5_flat),
    }

    # ------------------------------------------------------------------
    # Regime 2: Finite-Order Periodic Covers (m = 2, 3, 4) under Gauge Shift
    # ------------------------------------------------------------------
    periodic_results: dict[str, Any] = {}
    for m in (2, 3, 4):
        G_m = _random_well_conditioned_gauge(rng, n, scale_jump=10.0)
        R_m = _block_rotation_matrix(n, order=m)
        Phi_m = gauge_conjugate(G_m, R_m)
        g5_m = evaluate_gate_g5(Phi_m, primes=primes)
        psi_at_m = normalized_p_curvature(Phi_m, m)
        psi_at_2m = normalized_p_curvature(Phi_m, 2 * m)
        non_div_p = 3 if m != 3 else 2
        psi_non_div = normalized_p_curvature(Phi_m, non_div_p)
        periodic_results[f"order_{m}"] = {
            "true_order": m,
            "detected_cover_order": g5_m.detected_cover_order,
            "psi_at_m": psi_at_m,
            "psi_at_2m": psi_at_2m,
            "non_div_step": non_div_p,
            "psi_at_non_div": psi_non_div,
            "gate_g5_status": g5_m.status,
            "g5_passed": g5_m.g5_passed,
            "sigma_min": g5_m.sigma_min,
        }
    regime_2 = {
        "name": "finite_order_periodic_covers",
        "dim": n,
        "orders": periodic_results,
    }

    # ------------------------------------------------------------------
    # Regime 3: Non-Flat 2-Cell & Unipotent Shear Drift (Nanbeige / Basil)
    # ------------------------------------------------------------------
    # Square-zero nilpotent N with eps = 0.05 conjugated by a 7.4x gauge shift
    # (modeling Basil 7.38x contraction / Nanbeige scale reset + non-flat wall).
    eps = 0.05
    N = np.zeros((n, n), dtype=np.float64)
    N[0, 1] = 1.0
    N[2, 3] = 1.0
    assert np.allclose(N @ N, 0.0)
    G_shear = _random_well_conditioned_gauge(rng, n, scale_jump=7.38)
    Phi_shear = gauge_conjugate(G_shear, np.eye(n) + eps * N)

    # Naive 1-step coboundary test around a 4-vertex cycle is identically 0
    potentials = rng.standard_normal(4).tolist()
    naive_sum = naive_cycle_coboundary_sum(potentials)

    # Non-flat 2-cell wall test: 1-step wall non-flatness slips below G4's 0.25 threshold,
    # while p=11 iterated wall non-flatness crosses into NK-COHOMOLOGY-02's 0.30-0.93 band.
    G_wall = _random_well_conditioned_gauge(rng, n, scale_jump=3.5)
    Phi_cross = gauge_conjugate(G_wall, _block_rotation_matrix(n, order=4))
    Phi_shear_next = gauge_conjugate(G_shear, np.eye(n) + 1.5 * eps * N)
    wall_nf_1step = wall_nonflatness(Phi_shear, Phi_cross, Phi_cross, Phi_shear_next)
    wall_nf_p11 = wall_nonflatness(
        np.linalg.matrix_power(Phi_shear, 11),
        Phi_cross,
        Phi_cross,
        np.linalg.matrix_power(Phi_shear_next, 11),
    )

    # Verify linear growth law ||Phi_shear^p - I||_F == p * ||Phi_shear - I||_F
    psi_1_shear = normalized_p_curvature(Phi_shear, 1)
    linear_ratios = {
        str(p): float(normalized_p_curvature(Phi_shear, p) / psi_1_shear)
        for p in primes
    }
    max_linearity_err = max(abs(linear_ratios[str(p)] - float(p)) for p in primes)
    trace_diffs = {
        str(p): abs(float(np.trace(np.linalg.matrix_power(Phi_shear, p))) - float(n))
        for p in primes
    }
    g5_shear = evaluate_gate_g5(Phi_shear, primes=primes)
    regime_3 = {
        "name": "nonflat_2cell_unipotent_shear_drift",
        "dim": n,
        "eps": eps,
        "gauge_scale_jump": 7.38,
        "naive_1step_cycle_sum": naive_sum,
        "latent_2cell_wall_nonflatness_1step": wall_nf_1step,
        "latent_2cell_wall_nonflatness_iterated_p11": wall_nf_p11,
        "psi_1": psi_1_shear,
        "psi_p_over_psi_1": linear_ratios,
        "max_linear_growth_err": max_linearity_err,
        "max_power_trace_diff_from_identity": max(trace_diffs.values()),
        "gate_g5": asdict(g5_shear),
    }

    # ------------------------------------------------------------------
    # Regime 4: Near-Singular Contraction (sigma_min ~ 1e-3, NK-COHOMOLOGY-02)
    # ------------------------------------------------------------------
    # Matches Nanbeige P4xC4 sigma_min = 0.00099 and Dory sigma_min = 0.00271.
    U_s, _, Vt_s = np.linalg.svd(rng.standard_normal((n, n)))
    s_diag = np.array([1.0, 1.0, 1.0, 0.99, 0.98, 0.95, 0.92, 0.001], dtype=np.float64)
    Phi_sing = U_s @ np.diag(s_diag) @ U_s.T
    g5_sing = evaluate_gate_g5(Phi_sing, primes=primes)
    smin_by_p = {
        str(p): float(np.linalg.svd(np.linalg.matrix_power(Phi_sing, p), compute_uv=False)[-1])
        for p in (1, 2, 3, 5)
    }
    regime_4 = {
        "name": "near_singular_contraction_dark_fiber",
        "dim": n,
        "target_sigma_min": 0.001,
        "sigma_min_of_powers": smin_by_p,
        "gate_g5": asdict(g5_sing),
    }

    # ------------------------------------------------------------------
    # Regime 5: Quantized INT4 / INT8 Mod-p Chart Reduction
    # ------------------------------------------------------------------
    # 5a: Exact integer unipotent shear [[1,1],[0,1]] mod p (resonant collapse vs coprime preservation)
    shear_int = [[1, 1], [0, 1]]
    exact_shear_mod_p: dict[str, Any] = {}
    for p in (3, 5, 7, 11):
        resonant_zero = mod_p_is_zero(mod_p_unital_p_curvature(shear_int, p, p), p)
        coprime_q = 2
        coprime_zero = mod_p_is_zero(mod_p_unital_p_curvature(shear_int, coprime_q, p), p)
        exact_shear_mod_p[str(p)] = {
            "mod_order": mod_p_multiplicative_order(shear_int, p),
            "psi_p_zero_resonant_collapse": resonant_zero,
            "coprime_q": coprime_q,
            "psi_q_zero_coprime": coprime_zero,
        }

    # 5b: Exact order-4 integer rotation [[0,-1],[1,0]] mod p (collapse mod 2 vs preservation mod 3,5,7,13)
    rot4_int = [[0, -1], [1, 0]]
    exact_rot4_mod_p: dict[str, Any] = {}
    for p in (2, 3, 5, 7, 13):
        ord_p = mod_p_multiplicative_order(rot4_int, p)
        exact_rot4_mod_p[str(p)] = {
            "mod_order": ord_p,
            "order_collapsed": (ord_p is not None and ord_p < 4),
            "psi_2_zero": mod_p_is_zero(mod_p_unital_p_curvature(rot4_int, 2, p), p),
            "psi_4_zero": mod_p_is_zero(mod_p_unital_p_curvature(rot4_int, 4, p), p),
        }

    # 5c: Real unipotent shear Phi = I_2 + 0.05 * E_01 under INT4 vs INT8 fixed-point chart quantization
    Phi_real_small_shear = np.array([[1.0, 0.05], [0.0, 1.0]], dtype=np.float64)
    g5_int4 = evaluate_gate_g5(Phi_real_small_shear, primes=primes, quant_bits=4, mod_primes=(3, 5, 7, 11, 13))
    g5_int8 = evaluate_gate_g5(Phi_real_small_shear, primes=primes, quant_bits=8, mod_primes=(3, 5, 7, 11, 13))

    regime_5 = {
        "name": "quantized_int4_int8_mod_p_reduction",
        "subcase_5a_exact_int_shear_mod_p": exact_shear_mod_p,
        "subcase_5b_exact_int_rot4_mod_p": exact_rot4_mod_p,
        "subcase_5c_small_real_shear_eps_0p05": {
            "int4_gate_g5": asdict(g5_int4),
            "int8_gate_g5": asdict(g5_int8),
        },
    }

    # ------------------------------------------------------------------
    # Covering-Tower H^1 Outer-Conjugacy & Trace Audit (gln CoveringTowers)
    # ------------------------------------------------------------------
    # Level-1 representation (order 4) and outer-conjugate isomorphic lift via G_lift.
    # Plus Level-2 representation (order 12) requiring a 12-sheeted cover.
    G_lift = _random_well_conditioned_gauge(rng, 4, scale_jump=6.0)
    R4 = _block_rotation_matrix(4, order=4)
    R12 = _block_rotation_matrix(4, order=12)
    gen_a_lift1 = R4
    gen_b_lift1 = gauge_conjugate(_random_well_conditioned_gauge(rng, 4, scale_jump=2.0), _block_rotation_matrix(4, order=3))
    gen_a_lift2 = gauge_conjugate(G_lift, gen_a_lift1)
    gen_b_lift2 = gauge_conjugate(G_lift, gen_b_lift1)

    words_1 = [gen_a_lift1, gen_b_lift1, gen_a_lift1 @ gen_b_lift1, gen_b_lift1 @ gen_a_lift1]
    words_2 = [gen_a_lift2, gen_b_lift2, gen_a_lift2 @ gen_b_lift2, gen_b_lift2 @ gen_a_lift2]
    max_tower_trace_diff = max(
        abs(float(np.trace(w1)) - float(np.trace(w2)))
        for w1, w2 in zip(words_1, words_2)
    )
    max_tower_pcurv_equiv_err = max(
        float(np.linalg.norm(
            discrete_p_curvature(w2, p) - gauge_conjugate(G_lift, discrete_p_curvature(w1, p)),
            ord="fro",
        ))
        for w1, w2 in zip(words_1, words_2)
        for p in (2, 3, 5)
    )

    # Trace-blind separation: I_4 vs G_lift (I_4 + 0.05 E_01) G_lift^{-1}
    N4 = np.zeros((4, 4), dtype=np.float64)
    N4[0, 1] = 0.05
    Phi_tr_flat = np.eye(4, dtype=np.float64)
    Phi_tr_unip = gauge_conjugate(G_lift, np.eye(4, dtype=np.float64) + N4)
    max_trace_blind_diff = max(
        abs(float(np.trace(np.linalg.matrix_power(Phi_tr_flat, k))) - float(np.trace(np.linalg.matrix_power(Phi_tr_unip, k))))
        for k in range(1, 14)
    )

    # 2-level cyclic covering tower C_12 -> C_4 -> C_1
    Phi_lvl1 = gauge_conjugate(G_lift, R4)
    Phi_lvl2 = gauge_conjugate(G_lift, R12)

    covering_tower = {
        "isomorphic_lift_max_h1_trace_diff": max_tower_trace_diff,
        "isomorphic_lift_max_pcurv_equiv_err": max_tower_pcurv_equiv_err,
        "trace_blind_pair": {
            "max_power_trace_diff_k1_to_13": max_trace_blind_diff,
            "flat_psi_7": normalized_p_curvature(Phi_tr_flat, 7),
            "unipotent_psi_7": normalized_p_curvature(Phi_tr_unip, 7),
        },
        "two_level_cyclic_tower_C12_to_C4_to_C1": {
            "level1_order4_psi_4": normalized_p_curvature(Phi_lvl1, 4),
            "level1_order4_psi_12": normalized_p_curvature(Phi_lvl1, 12),
            "level2_order12_psi_4": normalized_p_curvature(Phi_lvl2, 4),
            "level2_order12_psi_12": normalized_p_curvature(Phi_lvl2, 12),
        },
    }

    return {
        "schema": "NK-PCURVATURE-GLN-01-SYNTHETIC-BENCHMARK/v1",
        "seed": seed,
        "gpu_vram_mib": 0.0,
        "sealed_reserves_touched": 0,
        "production_safety_claim": False,
        "confirmation_authorized": False,
        "regimes": {
            "regime_1_flat_gauge_shifted": regime_1,
            "regime_2_finite_order_covers": regime_2,
            "regime_3_unipotent_shear_nonflat": regime_3,
            "regime_4_near_singular_contraction": regime_4,
            "regime_5_quantized_int4_int8_mod_p": regime_5,
        },
        "covering_tower_h1_audit": covering_tower,
    }
