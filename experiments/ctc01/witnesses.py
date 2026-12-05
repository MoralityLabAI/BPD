"""Exact rational witnesses and one-qubit channel checks for CTC-01."""
from __future__ import annotations

import argparse
from fractions import Fraction as Q
import json
from pathlib import Path

import numpy as np


def rational_witnesses() -> dict:
    eps, z = Q(1, 10**9), Q(1, 1000)
    alpha = 1 - z
    p = (alpha * eps / (z + alpha * eps), z / (z + alpha * eps))
    Pp = (p[0] + eps * p[1], (1 - eps) * p[1])
    assert p[0] + p[1] == 1
    assert p[0] == alpha * Pp[0]
    assert p[1] == z + alpha * Pp[1]
    tv = p[1]
    residual_tv = eps * p[1]
    assert residual_tv < Q(1, 10**8) and tv > Q(999, 1000)
    chain = [{"length": length, "z": float(zz),
              "terminal_mass": float((1 - zz)**length),
              "terminal_mass_exact": str((1 - zz)**length),
              "transient_eigenvalues": "all zero"}
             for length in (4, 16, 64, 256)
             for zz in (Q(1, 100), Q(1, 1000))]
    return {
        "slow_absorption": {"epsilon": str(eps), "z": str(z),
            "restart_state_exact": [str(x) for x in p],
            "correct_state_probability": float(p[0]),
            "selected_target_tv": float(tv),
            "stationary_residual_tv": float(residual_tv),
            "stationary_residual_l1": float(2 * residual_tv),
            "restart_residual_exact": "0"},
        "chain": chain,
        "invariant_mean_counterexample": {
            "map": "F(h)=1-h^2", "cycle": [0, 1],
            "invariant_distribution": [0.5, 0.5], "mean": 0.5,
            "F_mean": 0.75, "point_equilibrium_residual": 0.25},
        "opposite_absorption": {"epsilon": str(eps),
            "operator_l1_distance": float(2 * eps),
            "stationary_states_tv": 1.0}}


def quantum_witnesses() -> list[dict]:
    """Row-major vec convention matches Aaronson-Watrous section 4.1."""
    I = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Z = np.diag([1, -1]).astype(complex)
    rho = np.array([[0.2, 0.12 + 0.08j], [0.12 - 0.08j, 0.8]])
    channels = [
        ("bit_flip_unitary", [X], (rho + X @ rho @ X) / 2),
        ("dephasing", [I / np.sqrt(2), Z / np.sqrt(2)], np.diag(np.diag(rho)))
    ]
    for gamma in (0.2, 1e-8):
        A0 = np.diag([1, np.sqrt(1 - gamma)]).astype(complex)
        A1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
        channels.append((f"amplitude_damping_{gamma:g}", [A0, A1], np.diag([1., 0.])))
    rows = []
    for name, kraus, target in channels:
        completeness = sum(A.conj().T @ A for A in kraus)
        np.testing.assert_allclose(completeness, I, atol=1e-14)
        M = sum(np.kron(A, A.conj()) for A in kraus)
        assert np.linalg.norm(M @ target.ravel() - target.ravel()) < 1e-14
        for z in (1e-1, 1e-3, 1e-6):
            state = np.linalg.solve(np.eye(4) - (1 - z) * M,
                                    z * rho.ravel()).reshape(2, 2)
            evolved = (M @ state.ravel()).reshape(2, 2)
            trace_error = float(abs(np.trace(state) - 1))
            eigenvalues = np.linalg.eigvalsh((state + state.conj().T) / 2)
            def trace_distance(A, B):
                return float(np.linalg.svd(A - B, compute_uv=False).sum() / 2)
            rows.append({"channel": name, "z": z,
                         "trace_error": trace_error,
                         "minimum_eigenvalue": float(eigenvalues.min()),
                         "valid_density_matrix": bool(trace_error < 1e-8 and eigenvalues.min() >= -1e-10),
                         "restart_residual_frobenius": float(np.linalg.norm(
                             state - z * rho - (1 - z) * evolved)),
                         "stationary_residual_trace_distance": trace_distance(state, evolved),
                         "target_trace_distance": trace_distance(state, target),
                         "linear_system_condition_2": float(np.linalg.cond(np.eye(4) - (1 - z) * M))})
    return rows


def run(output: Path) -> dict:
    result = {"schema": "ctc01/mathematical-witnesses/v1",
              "evidence": "exact rational identities and finite FP64 quantum-channel diagnostics",
              "classical": rational_witnesses(), "quantum": quantum_witnesses()}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
