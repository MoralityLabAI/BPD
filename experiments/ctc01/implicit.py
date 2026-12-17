"""CPU reference kernels for CTC-01's equilibrium-gradient arm.

All dynamics and gradients use float64 NumPy.  A state has shape
``(batch, hidden)``; operator counters count a call on that whole state.
The separate ``sample_operator_evaluations`` field charges the batch size.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres


@dataclass
class WorkLedger:
    forward_operator_evaluations: int = 0
    sample_operator_evaluations: int = 0
    vector_jacobian_products: int = 0
    sample_vector_jacobian_products: int = 0
    jacobian_vector_products: int = 0
    gmres_iterations: int = 0
    linear_systems: int = 0
    parameter_vjp_evaluations: int = 0
    dense_factorizations: int = 0
    spectral_norm_evaluations: int = 0
    parameter_updates: int = 0
    multiply_add_estimate: int = 0
    peak_tape_values: int = 0
    peak_krylov_values: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class TanhModel:
    W: np.ndarray
    B: np.ndarray
    b: np.ndarray
    H: np.ndarray

    def copy(self) -> "TanhModel":
        return TanhModel(**{k: v.copy() for k, v in vars(self).items()})

    def flatten(self) -> np.ndarray:
        return np.concatenate([getattr(self, k).ravel() for k in ("W", "B", "b", "H")])

    def with_flat(self, values: np.ndarray) -> "TanhModel":
        parts = {}
        offset = 0
        for name in ("W", "B", "b", "H"):
            old = getattr(self, name)
            parts[name] = np.asarray(values[offset:offset + old.size]).reshape(old.shape).copy()
            offset += old.size
        if offset != len(values):
            raise ValueError("parameter vector has the wrong length")
        return TanhModel(**parts)


def scale_operator_norm(W: np.ndarray, radius: float) -> np.ndarray:
    """Set a nonzero matrix's Euclidean operator norm to ``radius``."""
    norm = float(np.linalg.norm(W, ord=2))
    return W * (radius / norm) if norm else W.copy()


def initial_state(model: TanhModel, x: np.ndarray) -> np.ndarray:
    return np.tanh(x @ model.H.T)


def transition(model: TanhModel, x: np.ndarray, h: np.ndarray,
               ledger: WorkLedger | None = None) -> np.ndarray:
    if ledger is not None:
        batch, hidden = h.shape
        ledger.forward_operator_evaluations += 1
        ledger.sample_operator_evaluations += batch
        ledger.multiply_add_estimate += batch * (hidden * hidden + hidden * x.shape[1])
    return np.tanh(h @ model.W.T + x @ model.B.T + model.b)


def solve_fixed_point(F: Callable[[np.ndarray], np.ndarray], h0: np.ndarray,
                      z: float = 0.0, tolerance: float = 1e-11,
                      max_iterations: int = 512) -> tuple[np.ndarray, dict]:
    """Solve h = z*h0 + (1-z)*F(h) by recurrence with a checked residual.

    F owns its operator counter. This generic routine checks convergence,
    and returns a failed status after the fixed cap instead of certifying a
    state solely because its trajectory ran out of iterations.
    """
    if not 0 <= z < 1 or max_iterations < 1 or tolerance <= 0:
        raise ValueError("invalid restart probability, tolerance, or iteration cap")
    h = np.array(h0, dtype=np.float64, copy=True)
    alpha = 1.0 - z
    residual = float("inf")
    for iteration in range(1, max_iterations + 1):
        nxt = z * h0 + alpha * F(h)
        residual = float(np.max(np.abs(nxt - h)))
        h = nxt
        if residual <= tolerance:
            actual_residual = float(np.max(np.abs(z * h0 + alpha * F(h) - h)))
            return h, {"iterations": iteration, "residual_linf": actual_residual,
                       "converged": actual_residual <= tolerance, "z": z}
    actual_residual = float(np.max(np.abs(z * h0 + alpha * F(h) - h)))
    return h, {"iterations": max_iterations, "residual_linf": actual_residual,
               "converged": actual_residual <= tolerance, "z": z}


def solve_adjoint(vjp: Callable[[np.ndarray], np.ndarray], g: np.ndarray,
                  z: float = 0.0, ledger: WorkLedger | None = None,
                  relative_tolerance: float = 1e-10,
                  max_iterations: int = 128, restart: int = 24) -> tuple[np.ndarray, dict]:
    """Matrix-free GMRES for (I - (1-z) J.T) v = g.

    The callable VJP owns its multiplication counter. GMRES uses a bounded
    Krylov history. Every VJP, including the final residual check, is
    evaluated through that callable. A nonzero solver status is retained.
    """
    if not 0 <= z < 1:
        raise ValueError("z must be in [0,1)")
    if max_iterations < 1 or restart < 1 or relative_tolerance <= 0:
        raise ValueError("invalid GMRES budget or tolerance")
    shape = g.shape
    dimension = g.size
    alpha = 1.0 - z
    callback_count = 0

    def matvec(flat: np.ndarray) -> np.ndarray:
        v = np.asarray(flat).reshape(shape)
        return (v - alpha * vjp(v)).ravel()

    def callback(_):
        nonlocal callback_count
        callback_count += 1

    operator = LinearOperator((dimension, dimension), matvec=matvec, dtype=np.float64)
    if ledger is not None:
        ledger.linear_systems += 1
        ledger.peak_krylov_values = max(ledger.peak_krylov_values,
                                      (min(restart, dimension) + 2) * dimension)
    v, info = gmres(operator, g.ravel(), rtol=relative_tolerance, atol=1e-14,
                    restart=min(restart, dimension), maxiter=max_iterations,
                    callback=callback, callback_type="legacy")
    residual = float(np.linalg.norm(matvec(v) - g.ravel()))
    denominator = max(float(np.linalg.norm(g)), 1e-14)
    if ledger is not None:
        ledger.gmres_iterations += callback_count
    return v.reshape(shape), {"converged": bool(info == 0), "info": int(info),
                              "iterations": callback_count,
                              "residual_l2": residual,
                              "relative_residual": residual / denominator,
                              "z": z}


def _gradient_model(model: TanhModel) -> TanhModel:
    return TanhModel(**{k: np.zeros_like(v) for k, v in vars(model).items()})


def unrolled_loss_gradient(model: TanhModel, x: np.ndarray, y: np.ndarray,
                           steps: int, z: float = 0.0,
                           ledger: WorkLedger | None = None) -> tuple[float, TanhModel, dict]:
    """Explicit BPTT, including every use of a parameter-dependent restart."""
    if steps < 1 or not 0 <= z < 1:
        raise ValueError("invalid unroll budget or restart probability")
    ledger = ledger if ledger is not None else WorkLedger()
    h0 = initial_state(model, x)
    states = [h0]
    activations = []
    alpha = 1.0 - z
    for _ in range(steps):
        f = transition(model, x, states[-1], ledger)
        activations.append(f)
        states.append(z * h0 + alpha * f)
    difference = states[-1] - y
    loss = float(0.5 * np.mean(difference ** 2))
    adjoint = difference / difference.size
    initial_adjoint = np.zeros_like(h0)
    grad = _gradient_model(model)
    batch, hidden = h0.shape
    ledger.peak_tape_values = max(ledger.peak_tape_values,
                                (2 * steps + 1) * h0.size)
    for previous, activation in zip(reversed(states[:-1]), reversed(activations)):
        initial_adjoint += z * adjoint
        q = alpha * adjoint * (1.0 - activation ** 2)
        grad.W += q.T @ previous
        grad.B += q.T @ x
        grad.b += q.sum(axis=0)
        adjoint = q @ model.W
        ledger.vector_jacobian_products += 1
        ledger.sample_vector_jacobian_products += batch
        ledger.parameter_vjp_evaluations += 1
        ledger.multiply_add_estimate += batch * (2 * hidden * hidden + hidden * x.shape[1])
    initial_adjoint += adjoint
    grad.H = (initial_adjoint * (1.0 - h0 ** 2)).T @ x
    f_final = transition(model, x, states[-1], ledger)
    residual = float(np.max(np.abs(z * h0 + alpha * f_final - states[-1])))
    return loss, grad, {"state": states[-1], "stationary_residual_linf":
                        float(np.max(np.abs(f_final - states[-1]))),
                        "restart_residual_linf": residual,
                        "forward_iterations": steps, "gradient_target": "finite_unroll"}


def tanh_loss_gradient(model: TanhModel, x: np.ndarray, y: np.ndarray,
                       method: str = "implicit", z: float = 0.1,
                       unroll_steps: int = 8,
                       ledger: WorkLedger | None = None,
                       tolerance: float = 1e-11) -> tuple[float, TanhModel, dict]:
    """Return a loss and the declared method's parameter direction.

    ``restart_implicit`` differentiates its own finite-z objective exactly
    to numerical tolerance. ``regularized_surrogate`` evaluates the original
    equilibrium and changes only its adjoint inverse, so its direction is
    a biased surrogate for that objective. The distinction is in receipts.
    """
    ledger = ledger if ledger is not None else WorkLedger()
    if method == "unroll":
        return unrolled_loss_gradient(model, x, y, unroll_steps, ledger=ledger)
    if method not in {"implicit", "restart_implicit", "regularized_surrogate"}:
        raise ValueError(f"unknown method: {method}")
    forward_z = z if method == "restart_implicit" else 0.0
    adjoint_z = z if method in {"restart_implicit", "regularized_surrogate"} else 0.0
    h0 = initial_state(model, x)
    h, forward_info = solve_fixed_point(
        lambda state: transition(model, x, state, ledger), h0,
        z=forward_z, tolerance=tolerance)
    if not forward_info["converged"]:
        raise ArithmeticError(f"forward solve failed: {forward_info}")
    f = transition(model, x, h, ledger)
    derivative = 1.0 - f ** 2
    difference = h - y
    loss = float(0.5 * np.mean(difference ** 2))
    g = difference / difference.size
    batch, hidden = h.shape

    def vjp(v):
        ledger.vector_jacobian_products += 1
        ledger.sample_vector_jacobian_products += batch
        ledger.multiply_add_estimate += batch * hidden * hidden
        return (v * derivative) @ model.W

    v, adjoint_info = solve_adjoint(vjp, g, z=adjoint_z, ledger=ledger)
    if not adjoint_info["converged"]:
        raise ArithmeticError(f"adjoint solve failed: {adjoint_info}")
    grad = _gradient_model(model)
    q = (1.0 - forward_z) * v * derivative
    grad.W = q.T @ h
    grad.B = q.T @ x
    grad.b = q.sum(axis=0)
    grad.H = (forward_z * v * (1.0 - h0 ** 2)).T @ x
    ledger.parameter_vjp_evaluations += 1
    ledger.multiply_add_estimate += batch * (hidden * hidden + 2 * hidden * x.shape[1])
    return loss, grad, {"state": h,
                        "stationary_residual_linf": float(np.max(np.abs(f - h))),
                        "restart_residual_linf": float(np.max(np.abs(
                            forward_z * h0 + (1.0 - forward_z) * f - h))),
                        "forward_iterations": forward_info["iterations"],
                        "forward": forward_info, "adjoint": adjoint_info,
                        "gradient_target": "biased_surrogate" if method ==
                        "regularized_surrogate" else "numerical_equilibrium"}


def equilibrium_diagnostics(J: np.ndarray, z: float = 0.1) -> dict:
    """Dense diagnostics for small systems; these are charged audit work.

    A spectral-radius estimate alone omits nonnormal amplification. Return
    both radius and singular-value/conditioning information. The resolvent
    norm here includes the z factor in the Abel operator.
    """
    if J.ndim != 2 or J.shape[0] != J.shape[1] or not 0 < z < 1:
        raise ValueError("expected square J and z in (0,1)")
    eye = np.eye(J.shape[0])
    original = eye - J
    restarted = eye - (1.0 - z) * J
    norm = float(np.linalg.norm(J, ord=2))
    commutator = J.T @ J - J @ J.T
    return {"dimension": J.shape[0], "spectral_radius": float(
                np.max(np.abs(np.linalg.eigvals(J)))),
            "operator_norm_2": norm,
            "relative_nonnormality": float(np.linalg.norm(commutator, ord="fro") /
                                           max(norm * norm, 1e-30)),
            "condition_original": float(np.linalg.cond(original)),
            "condition_restart": float(np.linalg.cond(restarted)),
            "abel_resolvent_norm_2": float(np.linalg.norm(
                z * np.linalg.solve(restarted, eye), ord=2)),
            "audit_dense_factorizations": 5,
            "audit_eigendecompositions": 1,
            "audit_dimension": J.shape[0]}


def matrix_free_norm_probe(jvp: Callable[[np.ndarray], np.ndarray],
                           vjp: Callable[[np.ndarray], np.ndarray],
                           dimension: int, iterations: int = 32,
                           seed: int = 0) -> dict:
    """Power iteration on J.T J, suitable for a native LoopScope adapter.

    The result is an estimate from one start and supplies no global bound.
    A caller must keep the state, checkpoint, and stochastic masks fixed.
    """
    if dimension < 1 or iterations < 1:
        raise ValueError("positive dimension and probe iterations required")
    vector = np.random.default_rng(seed).normal(size=dimension)
    vector /= np.linalg.norm(vector)
    used = 0
    for _ in range(iterations):
        transformed = jvp(vector)
        back = vjp(transformed)
        used += 1
        norm = float(np.linalg.norm(back))
        if norm == 0:
            break
        vector = back / norm
    estimate = float(np.linalg.norm(jvp(vector)))
    return {"singular_value_estimate": estimate, "iterations": used,
            "jvp_evaluations": used + 1, "vjp_evaluations": used,
            "is_global_bound": False, "seed": seed}


def finite_difference_gradient(loss: Callable[[TanhModel], float],
                               model: TanhModel, step: float = 1e-5) -> np.ndarray:
    parameters = model.flatten()
    result = np.empty_like(parameters)
    for index in range(parameters.size):
        delta = np.zeros_like(parameters)
        delta[index] = step
        result[index] = (loss(model.with_flat(parameters + delta)) -
                         loss(model.with_flat(parameters - delta))) / (2.0 * step)
    return result
