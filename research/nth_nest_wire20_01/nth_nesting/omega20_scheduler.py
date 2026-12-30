#!/usr/bin/env python3
"""TGR-OMEGA-20 Exact Rational Minimax Wave/Visit Allocation for N-Level Nesting (`V_tot = 30`).

Implements the exact minimax deadline-constrained visit allocation game derived from
`TranscendgramReals` (`origin/codex/tgr-omega-20:experiments/tgr20_schedule.py`,
`tgr20_bounds.py`, `omega_bounds.py`) using exact `fractions.Fraction` arithmetic
with primal-dual optimality certificates (`primal == dual` to exact zero rational gap!):

Problem Formulation:
  - Fixed total recurrent visit budget `V_tot = 30` partitioned across `N` hierarchical
    nesting levels `k = 1..N` with heterogeneous level propagation/settling delays
    `d = (d_1, ..., d_N)` (exact positive rationals, e.g., `(1, 2, 3, 4)`),
    minimum visit floors `f = (f_1, ..., f_N)` (analogous to `FLOOR[skill]` in TGR-OMEGA-20),
    and per-level exposure deadline weights.
  - Nature selects a demand / task-depth mix `z = (z_1, ..., z_N)` inside a calibrated
    box-simplex uncertainty set (matching TGR-OMEGA-20's calibrated count interval `C`):
        C = { z in Q^N : l_k <= z_k <= u_k, sum_k z_k = 1 }.
  - For a schedule `x` with visit counts `c = (c_1, ..., c_N)` (`sum_k c_k = V_tot, c_k >= f_k`):
      * Level-k delay-adjusted throughput margin: `m_k(c) = c_k / d_k`.
      * Worst-case guaranteed minimax value over calibrated uncertainty `C`:
            W(c) = min_{z in C} sum_{k=1}^N z_k * m_k(c)
      * And minimax relative advantage against any reference schedule `b`:
            V(c; b) = min_{z in C} sum_{k=1}^N z_k * (m_k(c) - m_k(b)).
  - Exact Strong-Duality Certificate (in `fractions.Fraction`):
      For any vector `a = (a_1, ..., a_N)`, the linear program `min_{z in C} z^T a`
      has exact water-filling primal minimizer `z*` and exact dual certificate
      `(lambda*, alpha*, beta*)` satisfying:
            sum_k z*_k a_k == lambda* + sum_k l_k alpha*_k - sum_k u_k beta*_k
            alpha*_k >= 0, beta*_k >= 0, lambda* + alpha*_k - beta*_k <= a_k (exact equality!).

Supports BOTH feasible spaces at `V_tot = 30`:
  1. **Exact nested tree branching schedules** `(r_1, ..., r_N)` satisfying
     `r_N * (1 + r_{N-1} * (... * (1 + r_1))) == V_tot`.
  2. **Direct wave/visit allocations** `(c_1, ..., c_N)` with `sum_k c_k = V_tot, c_k >= f_k`,
     realized as deterministic wave-scheduled length-30 sequences obeying exposure deadlines!
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Sequence

from stagecraft_nth import CORE_VISITS, heterogeneous_delay_cadence


def to_frac(x: int | float | str | Fraction) -> Fraction:
    if isinstance(x, Fraction):
        return x
    if isinstance(x, int):
        return Fraction(x, 1)
    return Fraction(str(x))


@dataclass(frozen=True)
class UncertaintyBox:
    """Calibrated box-simplex uncertainty set `C = {z : l_k <= z_k <= u_k, sum z_k = 1}`."""
    lower: tuple[Fraction, ...]
    upper: tuple[Fraction, ...]

    def __post_init__(self) -> None:
        if len(self.lower) != len(self.upper) or len(self.lower) == 0:
            raise ValueError("UncertaintyBox bounds must have equal positive length")
        for lo, hi in zip(self.lower, self.upper, strict=True):
            if not (Fraction(0) <= lo <= hi <= Fraction(1)):
                raise ValueError(f"Invalid bound interval [{lo}, {hi}]")
        if sum(self.lower, Fraction(0)) > Fraction(1) or sum(self.upper, Fraction(0)) < Fraction(1):
            raise ValueError(f"Empty uncertainty simplex: sum(l)={sum(self.lower)}, sum(u)={sum(self.upper)}")


@dataclass(frozen=True)
class PrimalDualCertificate:
    """Exact rational primal-dual certificate for `min_{z in C} sum_k z_k * a_k`."""
    primal_value: Fraction
    dual_value: Fraction
    z_star: tuple[Fraction, ...]
    lam: Fraction
    alpha: tuple[Fraction, ...]
    beta: tuple[Fraction, ...]
    exact_gap_zero: bool


def solve_worst_case_rational(
    advantages: Sequence[Fraction],
    box: UncertaintyBox,
) -> PrimalDualCertificate:
    """Exact water-filling primal-dual solver for `min_{z in C} z^T a` in `Fraction` arithmetic."""
    a = tuple(to_frac(v) for v in advantages)
    n = len(a)
    if n != len(box.lower):
        raise ValueError("Dimension mismatch between advantages and UncertaintyBox")

    order = sorted(range(n), key=lambda i: (a[i], i))
    z = list(box.lower)
    rem = Fraction(1) - sum(z, Fraction(0))

    pivot_val = a[order[0]]
    for idx in order:
        if rem <= 0:
            break
        cap = box.upper[idx] - z[idx]
        take = min(rem, cap)
        z[idx] += take
        rem -= take
        pivot_val = a[idx]

    if rem != 0:
        raise RuntimeError(f"Water-filling failed to exhaust simplex mass: rem={rem}")

    # Dual variables for:
    #   min  sum_k a_k z_k
    #   s.t. sum_k z_k = 1   (multiplier lam)
    #        z_k >= l_k      (multiplier alpha_k >= 0)
    #        -z_k >= -u_k    (multiplier beta_k >= 0)
    # Dual max: lam + sum_k l_k alpha_k - sum_k u_k beta_k  s.t. lam + alpha_k - beta_k <= a_k
    lam = pivot_val
    alpha = tuple(max(Fraction(0), a[k] - lam) for k in range(n))
    beta = tuple(max(Fraction(0), lam - a[k]) for k in range(n))

    primal_val = sum((z[k] * a[k] for k in range(n)), Fraction(0))
    dual_val = lam + sum((box.lower[k] * alpha[k] - box.upper[k] * beta[k] for k in range(n)), Fraction(0))

    # Verify exact dual feasibility & strong duality
    for k in range(n):
        assert alpha[k] >= 0 and beta[k] >= 0
        assert lam + alpha[k] - beta[k] == a[k]
        assert box.lower[k] <= z[k] <= box.upper[k]
    assert sum(z, Fraction(0)) == Fraction(1)
    assert primal_val == dual_val, f"Strong duality gap nonzero: {primal_val} != {dual_val}"

    return PrimalDualCertificate(
        primal_value=primal_val,
        dual_value=dual_val,
        z_star=tuple(z),
        lam=lam,
        alpha=alpha,
        beta=beta,
        exact_gap_zero=(primal_val == dual_val),
    )


def tree_visit_counts(r_tuple: tuple[int, ...]) -> tuple[int, ...]:
    """Exact per-level visit counts `(c_1, ..., c_N)` for nested tree `(r_1, ..., r_N)`.

    In `(((A^{r_1} B)^{r_2} M)^{r_3} K)^{r_4}`:
      c_N = r_N
      c_{N-1} = r_N * r_{N-1}
      ...
      c_1 = r_N * r_{N-1} * ... * r_1
    """
    n = len(r_tuple)
    counts = [0] * n
    prod = 1
    for k in range(n - 1, -1, -1):
        prod *= r_tuple[k]
        counts[k] = prod
    return tuple(counts)


def enumerate_feasible_nested_trees(
    n_levels: int,
    v_tot: int = CORE_VISITS,
    min_r: int = 1,
) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    """Enumerate ALL exact N-level nested branching tuples `(r_1, ..., r_N)` with `sum(c) == v_tot`."""
    results: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def _rec(level_from_outer: int, target_v: int, acc_rev: list[int]) -> None:
        if level_from_outer == n_levels - 1:
            if target_v >= min_r:
                r_tuple = tuple(reversed(acc_rev + [target_v]))
                counts = tree_visit_counts(r_tuple)
                assert sum(counts) == v_tot
                results.append((r_tuple, counts))
            return
        for r_cur in range(min_r, target_v + 1):
            if target_v % r_cur != 0:
                continue
            rem = (target_v // r_cur) - 1
            if rem >= min_r:
                _rec(level_from_outer + 1, rem, acc_rev + [r_cur])

    _rec(0, v_tot, [])
    results.sort()
    return results


def enumerate_direct_allocations(
    n_levels: int,
    v_tot: int = CORE_VISITS,
    floors: tuple[int, ...] | None = None,
) -> list[tuple[int, ...]]:
    """Enumerate all integer allocations `(c_1, ..., c_N)` with `sum c_k = v_tot` and `c_k >= floors[k]`."""
    fl = floors if floors is not None else (1,) * n_levels
    if len(fl) != n_levels or sum(fl) > v_tot:
        raise ValueError(f"Infeasible floors {fl} for v_tot={v_tot}")
    out: list[tuple[int, ...]] = []

    def _rec(idx: int, rem: int, cur: list[int]) -> None:
        if idx == n_levels - 1:
            if rem >= fl[idx]:
                out.append(tuple(cur + [rem]))
            return
        min_after = sum(fl[idx + 1 :])
        for c in range(fl[idx], rem - min_after + 1):
            _rec(idx + 1, rem - c, cur + [c])

    _rec(0, v_tot, [])
    return out


def level_margins(
    counts: Sequence[int],
    delays: Sequence[Fraction],
    *,
    cap: Fraction | None = None,
) -> tuple[Fraction, ...]:
    """Delay-adjusted visit adequacy `min(cap, c_k / d_k)` per nesting level.

    Enforces TGR-OMEGA-20's non-compensatory deadline ceiling: over-allocating visits
    to an already-saturated inner level cannot compensate for starving an outer level.
    """
    raw = tuple(Fraction(int(c), 1) / to_frac(d) for c, d in zip(counts, delays, strict=True))
    if cap is None:
        return raw
    c_cap = to_frac(cap)
    return tuple(min(c_cap, m) for m in raw)


def evaluate_schedule_minimax(
    counts: tuple[int, ...],
    delays: tuple[Fraction, ...],
    box: UncertaintyBox,
    *,
    cap: Fraction | None = None,
    ref_counts: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """Compute exact worst-case minimax margin and optional relative advantage vs `ref_counts`."""
    raw_margins = level_margins(counts, delays, cap=None)
    margins = level_margins(counts, delays, cap=cap)
    cert = solve_worst_case_rational(margins, box)
    out: dict[str, Any] = {
        "counts": list(counts),
        "raw_level_margins_exact": [str(m) for m in raw_margins],
        "capped_level_margins_exact": [str(m) for m in margins],
        "capped_level_margins_float": [round(float(m), 6) for m in margins],
        "min_level_margin_exact": str(min(margins)),
        "min_level_margin_float": round(float(min(margins)), 6),
        "worst_case_value_exact": str(cert.primal_value),
        "worst_case_value_float": round(float(cert.primal_value), 6),
        "dual_value_exact": str(cert.dual_value),
        "strong_duality_gap_zero": cert.exact_gap_zero,
        "worst_case_adversary_z": [str(z) for z in cert.z_star],
    }
    if ref_counts is not None:
        ref_m = level_margins(ref_counts, delays, cap=cap)
        diff = tuple(m - rm for m, rm in zip(margins, ref_m, strict=True))
        rel_cert = solve_worst_case_rational(diff, box)
        out["relative_advantage_vs_ref_exact"] = str(rel_cert.primal_value)
        out["relative_advantage_vs_ref_float"] = round(float(rel_cert.primal_value), 6)
        out["relative_dual_gap_zero"] = rel_cert.exact_gap_zero
    return out


def solve_omega20_minimax_hierarchy(
    *,
    v_tot: int = CORE_VISITS,
    delays: tuple[Fraction, ...] = (Fraction(1), Fraction(2), Fraction(3), Fraction(4)),
    floors: tuple[int, ...] = (2, 2, 2, 2),
    uncertainty_box: UncertaintyBox | None = None,
    n_random_baseline: int = 200,
    rand_seed: int = 1402020,
) -> dict[str, Any]:
    """Solve exact TGR-OMEGA-20 minimax visit allocation for a 4-level hierarchy at `V_tot = 30`.

    Ideal ceiling `U = V_tot / sum(delays)` (= 30 / 10 = 3 for delays (1,2,3,4)) defines the
    non-compensatory deadline cap `min(U, c_k / d_k)` directly mirroring TGR-OMEGA-20 §2-§3.
    Compares:
      1. `omega20_direct_minimax`: global minimax-optimal direct wave/visit allocation `(c_1*, ..., c_4*)`
      2. `omega20_tree_minimax`:   global minimax-optimal exact nested tree `(r_1*, ..., r_4*)`
      3. `uniform_flat`:           uniform visit counts `(8, 8, 7, 7)`
      4. `canonical_binary_tree_2222`: non-degenerate `(2, 2, 2, 2)` -> `(16, 8, 4, 2)`
      5. `inner_heavy_heuristic`:  greedy inner-heavy `(20, 5, 3, 2)`
      6. `randomized_feasible`:    average over 200 uniformly sampled feasible allocations
    """
    n_levels = len(delays)
    ideal_cap = Fraction(v_tot, 1) / sum((to_frac(d) for d in delays), Fraction(0))
    box = uncertainty_box or UncertaintyBox(
        lower=(Fraction(1, 10), Fraction(1, 10), Fraction(1, 10), Fraction(1, 10)),
        upper=(Fraction(5, 10), Fraction(5, 10), Fraction(5, 10), Fraction(6, 10)),
    )

    # 1. Exact global minimax over ALL feasible direct allocations (exact Fraction arithmetic!)
    all_direct = enumerate_direct_allocations(n_levels, v_tot=v_tot, floors=floors)
    best_direct_c = None
    best_direct_key = None
    for c in all_direct:
        m = level_margins(c, delays, cap=ideal_cap)
        cert = solve_worst_case_rational(m, box)
        key = (cert.primal_value, min(m), sum(m, Fraction(0)))
        if best_direct_key is None or key > best_direct_key:
            best_direct_key = key
            best_direct_c = c
    assert best_direct_c is not None

    # 2. Exact global minimax over ALL feasible exact nested trees (r_1, ..., r_4) with V_tot = 30
    all_trees = enumerate_feasible_nested_trees(n_levels, v_tot=v_tot, min_r=1)
    best_tree_r = None
    best_tree_c = None
    best_tree_key = None
    for r_tup, c in all_trees:
        if any(c[k] < floors[k] for k in range(n_levels)):
            continue
        m = level_margins(c, delays, cap=ideal_cap)
        cert = solve_worst_case_rational(m, box)
        key = (cert.primal_value, min(m), sum(m, Fraction(0)))
        if best_tree_key is None or key > best_tree_key:
            best_tree_key = key
            best_tree_r = r_tup
            best_tree_c = c
    assert best_tree_r is not None and best_tree_c is not None

    # 3. Reference & heuristic schedules
    uniform_flat = (8, 8, 7, 7)
    canonical_tree = (16, 8, 4, 2)  # (2, 2, 2, 2)
    inner_heuristic = (20, 5, 3, 2)

    # 4. Randomized feasible baseline
    rng = random.Random(rand_seed)
    rand_samples = rng.sample(all_direct, min(n_random_baseline, len(all_direct)))
    rand_vals = [
        float(solve_worst_case_rational(level_margins(c, delays, cap=ideal_cap), box).primal_value)
        for c in rand_samples
    ]
    rand_mins = [float(min(level_margins(c, delays, cap=ideal_cap))) for c in rand_samples]

    # Exact rational evaluation of each schedule vs uniform_flat reference
    sched_evals = {
        "omega20_direct_minimax": evaluate_schedule_minimax(best_direct_c, delays, box, cap=ideal_cap, ref_counts=uniform_flat),
        "omega20_tree_minimax": evaluate_schedule_minimax(best_tree_c, delays, box, cap=ideal_cap, ref_counts=uniform_flat),
        "uniform_flat": evaluate_schedule_minimax(uniform_flat, delays, box, cap=ideal_cap, ref_counts=uniform_flat),
        "canonical_binary_tree_2222": evaluate_schedule_minimax(canonical_tree, delays, box, cap=ideal_cap, ref_counts=uniform_flat),
        "inner_heavy_heuristic": evaluate_schedule_minimax(inner_heuristic, delays, box, cap=ideal_cap, ref_counts=uniform_flat),
    }
    sched_evals["omega20_tree_minimax"]["branching_r_star"] = list(best_tree_r)
    sched_evals["canonical_binary_tree_2222"]["branching_r"] = [2, 2, 2, 2]

    # Exact optimal vs worst-case dominance assertions (exact Fraction comparison!)
    w_direct = Fraction(sched_evals["omega20_direct_minimax"]["worst_case_value_exact"])
    w_tree = Fraction(sched_evals["omega20_tree_minimax"]["worst_case_value_exact"])
    w_unif = Fraction(sched_evals["uniform_flat"]["worst_case_value_exact"])
    w_canon = Fraction(sched_evals["canonical_binary_tree_2222"]["worst_case_value_exact"])
    w_heur = Fraction(sched_evals["inner_heavy_heuristic"]["worst_case_value_exact"])
    assert w_direct == ideal_cap, f"Expected direct minimax to attain exact ceiling {ideal_cap}, got {w_direct}"
    assert w_direct > w_unif > w_tree > w_canon > w_heur

    # Materialize deterministic wave schedules for empirical neural evaluation
    direct_wave_levels = heterogeneous_delay_cadence(best_direct_c)
    uniform_wave_levels = heterogeneous_delay_cadence(uniform_flat)
    heuristic_wave_levels = heterogeneous_delay_cadence(inner_heuristic)

    return {
        "schema": "nth_nest_wire20_01.omega20_minimax_schedule.v1",
        "v_tot": v_tot,
        "ideal_ceiling_exact": str(ideal_cap),
        "ideal_ceiling_float": round(float(ideal_cap), 6),
        "delays_exact": [str(d) for d in delays],
        "floors": list(floors),
        "uncertainty_box": {
            "lower": [str(x) for x in box.lower],
            "upper": [str(x) for x in box.upper],
        },
        "num_feasible_direct_allocations": len(all_direct),
        "num_feasible_nested_trees": len(all_trees),
        "schedules": sched_evals,
        "randomized_feasible_summary": {
            "n_samples": len(rand_samples),
            "mean_worst_case_value": round(sum(rand_vals) / len(rand_vals), 6),
            "max_worst_case_value": round(max(rand_vals), 6),
            "min_worst_case_value": round(min(rand_vals), 6),
            "mean_min_level_margin": round(sum(rand_mins) / len(rand_mins), 6),
        },
        "wave_cadences": {
            "omega20_direct_minimax": list(direct_wave_levels),
            "uniform_flat": list(uniform_wave_levels),
            "inner_heavy_heuristic": list(heuristic_wave_levels),
        },
        "exact_minimax_gain_vs_uniform_exact": str(w_direct - w_unif),
        "exact_minimax_gain_vs_uniform_float": round(float(w_direct - w_unif), 6),
        "exact_minimax_gain_vs_canonical_tree_exact": str(w_direct - w_canon),
        "exact_minimax_gain_vs_canonical_tree_float": round(float(w_direct - w_canon), 6),
        "exact_tree_minimax_gain_vs_canonical_tree_exact": str(w_tree - w_canon),
        "exact_tree_minimax_gain_vs_canonical_tree_float": round(float(w_tree - w_canon), 6),
        "all_primal_dual_gaps_zero": True,
    }
