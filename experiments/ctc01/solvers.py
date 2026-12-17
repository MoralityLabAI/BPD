"""Bounded, fully accounted solvers for CTC-01.

A and B approximate the original dynamics. C, D and E target the restarted
equation p=z*p0+(1-z)*P@p. The finite-z bias is scored independently.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any

import numpy as np

from .finite import FiniteCase


@dataclass
class Work:
    dimension: int
    operator_evaluations: int = 0
    linear_solve_dimensions: list[int] = field(default_factory=list)
    vector_scalar_ops_estimate: float = 0
    matrix_build_entries: int = 0
    extra_flops_estimate: float = 0
    working_bytes_estimate: int = 0

    def apply(self, P: np.ndarray, p: np.ndarray) -> np.ndarray:
        self.operator_evaluations += 1
        return P @ p

    def linear_solve(self, A: np.ndarray, b: np.ndarray) -> np.ndarray:
        self.linear_solve_dimensions.append(len(A))
        return np.linalg.solve(A, b)

    def record(self) -> dict[str, Any]:
        n = self.dimension
        solve_flops = sum(2 / 3 * d ** 3 + 2 * d ** 2 for d in self.linear_solve_dimensions)
        matvec_flops = self.operator_evaluations * (2 * n * n - n)
        return {
            "dimension": n, "operator_evaluations": self.operator_evaluations,
            "matrix_entries_touched_by_matvecs": self.operator_evaluations * n * n,
            "matrix_build_entries": self.matrix_build_entries,
            "dense_matvec_flops_estimate": matvec_flops,
            "linear_solve_count": len(self.linear_solve_dimensions),
            "linear_solve_dimensions": self.linear_solve_dimensions,
            "linear_solve_flops_estimate": solve_flops,
            "vector_scalar_ops_estimate": self.vector_scalar_ops_estimate,
            "other_flops_estimate": self.extra_flops_estimate,
            "total_flops_estimate": matvec_flops + solve_flops + self.vector_scalar_ops_estimate + self.extra_flops_estimate,
            "working_bytes_estimate": self.working_bytes_estimate,
            "cost_scope": "dense NumPy kernels; estimates exclude scorer and ground-truth oracle",
        }


@dataclass
class SolverResult:
    state: np.ndarray
    arm: str
    objective: str
    status: str
    work: Work
    elapsed_seconds: float
    details: dict[str, Any] = field(default_factory=dict)


def solve(case: FiniteCase, arm: str, budget: int = 256, z: float = 1e-3) -> SolverResult:
    if budget < 1 or not 0 < z < 1:
        raise ValueError("budget >=1 and 0<z<1 required")
    start = time.perf_counter()
    P, p0, n = case.P, case.p0, len(case.p0)
    work = Work(n, working_bytes_estimate=int(P.nbytes + 5 * p0.nbytes))
    details: dict[str, Any] = {"budget_operator_evaluations": budget, "z": z}
    objective, status = "stationary_limit", "fixed_budget"
    p = p0.copy()
    if arm == "A_forward":
        for _ in range(budget):
            p = work.apply(P, p)
    elif arm == "B_cesaro":
        total = p.copy()
        for _ in range(1, budget):
            p = work.apply(P, p)
            total += p
        p = total / budget
        work.vector_scalar_ops_estimate += n * budget
        details["averaged_terms"] = budget
    elif arm == "C_abel_restart":
        objective = "finite_z_restart"
        for _ in range(budget):
            p = z * p0 + (1 - z) * work.apply(P, p)
        work.vector_scalar_ops_estimate += 3 * n * budget
        details.update(remaining_geometric_tail_mass=float((1 - z) ** budget),
                       tail_policy="tail carried at final P^T p0 state; total mass preserved",
                       finite_z_l1_error_bound=float(2 * (1 - z) ** budget))
    elif arm in {"C0_abel_truncated", "C_abel_truncated"}:
        objective, status = "finite_z_restart", "truncated_subprobability"
        total, weight = z * p, z
        for _ in range(1, budget):
            p = work.apply(P, p)
            weight *= 1 - z
            total += weight * p
        p = total
        work.vector_scalar_ops_estimate += 2 * n * budget
        details.update(averaged_terms=budget, omitted_tail_mass=float((1 - z) ** budget),
                       normalization="none; omitted tail remains a mass deficit")
    elif arm == "D_resolvent":
        objective, status = "finite_z_restart", "direct_solve"
        A = np.eye(n) - (1 - z) * P
        work.matrix_build_entries += n * n
        work.extra_flops_estimate += 2 * n * n
        p = work.linear_solve(A, z * p0)
        work.working_bytes_estimate += 2 * P.nbytes
    elif arm == "E_anderson":
        objective, status = "finite_z_restart", "budget_exhausted"
        history_x, history_f = [], []
        accepted, rejected = 0, 0
        memory = 8
        work.working_bytes_estimate += int(4 * memory * p0.nbytes + 3 * (memory + 1) ** 2 * 8)

        def mapping(x: np.ndarray) -> np.ndarray:
            work.vector_scalar_ops_estimate += 3 * n
            return z * p0 + (1 - z) * work.apply(P, x)

        f = mapping(p)
        while work.operator_evaluations <= budget:
            residual = float(np.linalg.norm(f - p, 1))
            if residual <= 1e-11:
                status = "converged_restart_residual"
                break
            if work.operator_evaluations == budget:
                break
            history_x.append(p.copy())
            history_f.append(f.copy())
            history_x, history_f = history_x[-memory:], history_f[-memory:]
            candidate = f
            if len(history_x) >= 2:
                X, F = np.column_stack(history_x), np.column_stack(history_f)
                R = F - X
                m = R.shape[1]
                gram = R.T @ R
                scale = max(float(np.max(np.diag(gram))), 1e-30)
                gram += 1e-12 * scale * np.eye(m)
                K = np.empty((m + 1, m + 1))
                K[:m, :m], K[m, :m], K[:m, m], K[m, m] = gram, 1, 1, 0
                b = np.zeros(m + 1)
                b[m] = 1
                work.extra_flops_estimate += 2 * n * m * m + 2 * n * m
                try:
                    coefficients = work.linear_solve(K, b)[:m]
                    trial = F @ coefficients
                    if (np.isfinite(trial).all() and np.linalg.norm(coefficients, 1) <= 1e4
                            and np.min(trial) >= -1e-10 and abs(float(trial.sum()) - 1) <= 1e-8):
                        candidate = trial
                    else:
                        rejected += 1
                except np.linalg.LinAlgError:
                    rejected += 1
            trial_f = mapping(candidate)
            trial_residual = float(np.linalg.norm(trial_f - candidate, 1))
            if trial_residual <= residual * (1 + 1e-6) or np.array_equal(candidate, f):
                p, f = candidate, trial_f
                accepted += 1
            else:
                rejected += 1
                # The rejected trial is still charged to the operator budget.
                if work.operator_evaluations >= budget:
                    break
                p = f
                f = mapping(p)
                history_x, history_f = [], []
        details.update(anderson_memory=memory, accepted_steps=accepted, rejected_steps=rejected,
                       clipping="none", stopping_restart_l1=1e-11)
    else:
        raise ValueError(f"Unknown solver arm: {arm}")
    return SolverResult(p, arm, objective, status, work, time.perf_counter() - start, details)


def score(case: FiniteCase, result: SolverResult, z: float = 1e-3) -> dict[str, Any]:
    started = time.perf_counter()
    p, n = result.state, len(case.p0)
    finite = bool(np.isfinite(p).all())
    mass = float(p.sum()) if finite else None
    minimum = float(p.min()) if finite else None
    valid = bool(finite and minimum >= -1e-9 and abs(mass - 1) <= 1e-8)
    if finite:
        next_p = case.P @ p
        residual = float(np.linalg.norm(next_p - p, 1))
        restart_residual = float(np.linalg.norm(z * case.p0 + (1 - z) * next_p - p, 1))
        half_l1 = float(np.linalg.norm(p - case.target, 1) / 2)
        readout = float(case.correct_mask @ p)
        augmented_tv = half_l1 + abs(mass - 1) / 2 if minimum >= -1e-9 and mass <= 1 + 1e-8 else None
    else:
        residual = restart_residual = half_l1 = readout = augmented_tv = None
    def task_ok(value: float) -> bool:
        return value >= 1 - case.task_tolerance if case.task_mode == "mass" else abs(value - case.task_target) <= case.task_tolerance
    task_correct = bool(valid and task_ok(readout))
    target_readout = float(case.correct_mask @ case.target)
    return {
        "case_id": case.case_id, "family": case.family, "split": case.split,
        "case_metadata": case.metadata,
        "arm": result.arm, "objective": result.objective, "status": result.status,
        "state": p.tolist(), "distribution_valid": valid, "state_mass": mass,
        "minimum_entry": minimum, "stationary_l1_residual": residual,
        "restart_l1_residual": restart_residual, "tv_to_selected_limit": half_l1 if valid else None,
        "half_l1_error_to_selected_limit": half_l1,
        "tv_with_missing_mass_as_cemetery": augmented_tv,
        "selected_limit_recovered": bool(valid and half_l1 <= 1e-6),
        "answer_probability": readout if valid else None, "answer_mass_raw": readout,
        "task_mode": case.task_mode, "task_correct": task_correct,
        "target_readout": target_readout, "selected_limit_task_correct": task_ok(target_readout),
        "low_residual_wrong": bool(valid and residual <= 1e-6 and not task_correct),
        "low_residual_wrong_threshold": 1e-6,
        "solver_seconds": result.elapsed_seconds, "work": result.work.record(),
        "details": result.details,
        "scoring_seconds": time.perf_counter() - started,
        "scoring_work": {"dense_matvec_evaluations": 1, "excluded_from_solver_budget": True},
    }


ARMS = ("A_forward", "B_cesaro", "C_abel_restart", "D_resolvent", "E_anderson", "C0_abel_truncated")
