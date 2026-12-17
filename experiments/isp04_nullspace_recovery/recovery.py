"""Protected linear updates with explicit physical norm and rank diagnostics.

The NumPy proposer uses EFD-01's physical nullspace implementation. Rational
certificates use a separate row-space solve and scalar Fraction replay.
"""
from __future__ import annotations

import importlib.util
import math
import sys
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np


def _efd_nullspace():
    # Import this NumPy-only instrument without BPD's Torch eager __init__.
    name = "_isp04_efd01_energy_fibers"
    if name not in sys.modules:
        path = Path(__file__).resolve().parents[2] / "mechinterp/bpd/experiments/efd01/energy_fibers.py"
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise ImportError("EFD-01 physical nullspace instrument unavailable")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name].row_nullspace


def _matrix(value, name, width=None):
    raw = np.asarray(value)
    if raw.dtype.kind not in "fiu":
        raise ValueError(f"{name} requires real physical coordinates")
    result = np.array(raw, dtype=np.float64, copy=True)
    if result.ndim != 2 or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a finite real matrix")
    if result.shape[0] > 256 or not 1 <= result.shape[1] <= 256:
        raise ValueError(f"{name} exceeds the bounded CPU interface")
    if width is not None and result.shape[1] != width:
        raise ValueError(f"{name} width mismatch")
    return result


def _number(value, name):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return value


@dataclass(frozen=True)
class UpdateProposal:
    delta: np.ndarray  # [input coordinate, output coordinate], hence delta W.T
    method: str
    diagnostics: dict


def numerical_update(protected, new, residual, *, dtype="float64", rescale=False):
    """Propose delta W.T = N z in ker(protected), with M = new @ N.

    Raw SVD minimizes coefficient norm in the orthonormal N coordinates.
    Column rescaling changes that objective; its candidate is only a feasible
    recovery proposal. Every physical update is checked in original units.
    """
    old = _matrix(protected, "protected")
    new = _matrix(new, "new", old.shape[1])
    residual = _matrix(residual, "residual")
    if residual.shape[0] != new.shape[0] or not new.shape[0]:
        raise ValueError("residual and new rows must match and be nonempty")
    if dtype not in {"float32", "float64"}:
        raise ValueError("dtype must be float32 or float64")
    dt = np.dtype(dtype)
    with np.errstate(over="raise", invalid="raise"):
        rounded_old = old.astype(dt)
        rounded_new = new.astype(dt)
        rhs = residual.astype(dt)
    # EFD-01 computes an orthonormal kernel in float64 of these rounded inputs.
    row_scales = np.max(np.abs(rounded_old), axis=1, initial=0)
    scaled_old = rounded_old.astype(np.float64)
    live = row_scales > 0
    scaled_old[live] /= row_scales[live, None]
    basis, _, old_rank, old_cutoff = _efd_nullspace()(
        scaled_old, rtol=max(old.shape) * np.finfo(dt).eps, atol=0.0
    )
    basis = basis.astype(dt)
    restricted = rounded_new @ basis
    scales = np.ones(restricted.shape[1], dtype=dt)
    if rescale and restricted.shape[1]:
        scales = np.max(np.abs(restricted), axis=0)
        scales[scales == 0] = 1
    normalized = restricted / scales
    if normalized.size:
        u, singular, vh = np.linalg.svd(normalized, full_matrices=False)
        cutoff = max(normalized.shape) * np.finfo(dt).eps * float(singular[0])
        keep = singular > cutoff
        coefficients = vh[keep].T @ ((u[:, keep].T @ rhs) / singular[keep, None])
        coefficients /= scales[:, None]
    else:
        singular, keep, cutoff = np.zeros(0), np.zeros(0, dtype=bool), 0.0
        coefficients = np.zeros((basis.shape[1], rhs.shape[1]), dtype=dt)
    delta = (basis @ coefficients).astype(np.float64)
    if not np.isfinite(delta).all():
        raise ArithmeticError("nonfinite update; increase precision or reduce the input scale")
    delta.setflags(write=False)
    return UpdateProposal(delta, f"{'rescaled' if rescale else 'raw'}_{dtype}", {
        "input_dtype": dtype,
        "nullspace_compute_dtype": "float64 from rounded input",
        "protected_rank": old_rank,
        "protected_cutoff": float(old_cutoff),
        "nullity": basis.shape[1],
        "restricted_rank": int(keep.sum()),
        "restricted_singular_values": singular.tolist(),
        "condition_number_retained": float(singular[0] / singular[keep][-1]) if keep.any() else None,
        "restricted_cutoff": float(cutoff),
        "removed_column_scales": scales.tolist(),
        "input_rounding_lost_nonzeros": int(np.count_nonzero((new != 0) & (rounded_new == 0))),
        "minimum_norm_claim": not rescale,
        "minimum_norm_scope": "retained numerical singular subspace",
    })


def replay_update(protected, new, residual, delta, *, norm_budget, tolerance=1e-8):
    """Independent scalar replay in original float64 coordinates."""
    old = _matrix(protected, "protected")
    new = _matrix(new, "new", old.shape[1])
    residual = _matrix(residual, "residual")
    delta = _matrix(delta, "delta")
    if delta.shape != (old.shape[1], residual.shape[1]) or new.shape[0] != residual.shape[0]:
        raise ValueError("update shape mismatch")
    budget = _number(norm_budget, "norm_budget")
    tolerance = _number(tolerance, "tolerance")

    def multiply(a):
        return [[math.fsum(float(a[i, k]) * float(delta[k, j]) for k in range(a.shape[1]))
                 for j in range(delta.shape[1])] for i in range(a.shape[0])]

    old_result = np.asarray(multiply(old)).reshape(old.shape[0], delta.shape[1])
    new_result = np.asarray(multiply(new)).reshape(new.shape[0], delta.shape[1])
    protected_error = float(np.max(np.abs(old_result), initial=0))
    target_error = float(np.max(np.abs(new_result - residual), initial=0))
    # hypot avoids overflow/underflow in sum(x*x) on weak-direction examples.
    norm = math.hypot(*delta.ravel())
    norm_ok = norm <= budget + tolerance * max(1.0, budget)
    protected_ok = protected_error <= tolerance
    target_ok = target_error <= tolerance * max(1.0, float(np.max(np.abs(residual))))
    return {"accepted": bool(norm_ok and protected_ok and target_ok),
            "protected_max_error": protected_error, "target_max_error": target_error,
            "physical_update_norm": norm, "norm_budget": budget,
            "norm_ok": norm_ok, "protected_ok": protected_ok, "target_ok": target_ok,
            "tolerance": tolerance, "evidence": "floating_scalar_replay"}


def _fraction(value):
    if isinstance(value, bool):
        raise TypeError("boolean is not a rational coefficient")
    if isinstance(value, Fraction):
        out = value
    elif isinstance(value, int):
        out = Fraction(value)
    elif isinstance(value, str) and len(value) <= 400:
        # Exponent syntax could allocate arbitrarily large integers.
        import re
        if re.fullmatch(r"-?(?:0|[1-9][0-9]*)(?:/[1-9][0-9]*)?", value) is None:
            raise ValueError("use bounded integer or fraction strings")
        out = Fraction(value)
    else:
        raise ValueError("exact inputs require integers or fraction strings")
    if max(abs(out.numerator).bit_length(), out.denominator.bit_length()) > 1024:
        raise ValueError("rational coefficient exceeds 1024 bits")
    return out


def _rational_matrix(value, name, width=None):
    if not isinstance(value, (list, tuple)) or len(value) > 32:
        raise ValueError(f"{name}: at most 32 rows")
    if width is None:
        if not value:
            raise ValueError(f"{name}: width cannot be inferred from no rows")
        width = len(value[0])
    if not 1 <= width <= 32 or any(len(row) != width for row in value):
        raise ValueError(f"{name}: rectangular matrix with at most 32 columns required")
    return [[_fraction(x) for x in row] for row in value]


def _rref(matrix, coefficient_columns):
    out = [row[:] for row in matrix]
    rank, pivots = 0, []
    for col in range(coefficient_columns):
        pivot = next((i for i in range(rank, len(out)) if out[i][col]), None)
        if pivot is None:
            continue
        out[rank], out[pivot] = out[pivot], out[rank]
        scale = out[rank][col]
        out[rank] = [x / scale for x in out[rank]]
        for i in range(len(out)):
            if i != rank and out[i][col]:
                scale = out[i][col]
                out[i] = [x - scale * y for x, y in zip(out[i], out[rank])]
        pivots.append(col)
        rank += 1
    return out, pivots


def exact_minimum_update(protected, new, residual, *, norm_budget):
    """Exact minimum Frobenius-norm physical update, for bounded rational inputs.

    Row reduction eliminates redundant constraints. For the independent rows A,
    the unique minimum-norm solution is A.T (A A.T)^(-1) y. This does not use the
    numerical proposer's nullspace, rank threshold, or column rescaling.
    """
    new = _rational_matrix(new, "new")
    width = len(new[0])
    old = _rational_matrix(protected, "protected", width)
    rhs = _rational_matrix(residual, "residual")
    if len(new) != len(rhs):
        raise ValueError("residual row mismatch")
    outputs = len(rhs[0])
    budget = _fraction(norm_budget)
    if budget < 0:
        raise ValueError("negative norm budget")
    rows = [row + [Fraction(0)] * outputs for row in old]
    rows += [row + target for row, target in zip(new, rhs)]
    reduced, pivots = _rref(rows, width)
    rank = len(pivots)
    if any(any(row[width:]) for row in reduced[rank:]):
        return {"status": "unreachable", "constraint_rank": rank, "delta": None,
                "minimum_norm_squared": None, "evidence": "exact_rational_row_solve"}
    a = [row[:width] for row in reduced[:rank]]
    y = [row[width:] for row in reduced[:rank]]
    gram = [[sum((x * z for x, z in zip(row, other)), Fraction(0)) for other in a] for row in a]
    solved, gram_pivots = _rref([row + target for row, target in zip(gram, y)], rank)
    if len(gram_pivots) != rank:
        raise ArithmeticError("independent row Gram matrix is singular")
    dual = [row[rank:] for row in solved]
    delta = [[sum((a[k][i] * dual[k][j] for k in range(rank)), Fraction(0))
              for j in range(outputs)] for i in range(width)]
    norm2 = sum((x * x for row in delta for x in row), Fraction(0))
    certificate = verify_exact_update(protected, new, rhs, delta, norm_budget=budget)
    status = "reachable" if norm2 <= budget * budget else "budget_limited"
    if not certificate["protected_exact"] or not certificate["target_exact"]:
        raise ArithmeticError("independent exact replay failed")
    return {"status": status, "constraint_rank": rank,
            "delta": [[str(x) for x in row] for row in delta],
            "minimum_norm_squared": str(norm2), "evidence": "exact_rational_row_solve",
            "certificate": certificate}


def verify_exact_update(protected, new, residual, delta, *, norm_budget):
    """Scalar Fraction multiplication checks original constraints and physical dose."""
    new = _rational_matrix(new, "new")
    width = len(new[0])
    old = _rational_matrix(protected, "protected", width)
    rhs = _rational_matrix(residual, "residual")
    delta = _rational_matrix(delta, "delta")
    if len(delta) != width or len(new) != len(rhs) or len(delta[0]) != len(rhs[0]):
        raise ValueError("exact update shape mismatch")
    budget = _fraction(norm_budget)
    if budget < 0:
        raise ValueError("negative norm budget")
    products = lambda rows: [[sum((row[k] * delta[k][j] for k in range(width)), Fraction(0))
                             for j in range(len(rhs[0]))] for row in rows]
    protected_exact = all(x == 0 for row in products(old) for x in row)
    target_exact = products(new) == rhs
    norm2 = sum((x * x for row in delta for x in row), Fraction(0))
    return {"accepted": protected_exact and target_exact and norm2 <= budget * budget,
            "protected_exact": protected_exact, "target_exact": target_exact,
            "physical_norm_squared": str(norm2), "budget_squared": str(budget * budget),
            "evidence": "exact_fraction_scalar_replay"}
