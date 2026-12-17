"""D_limit: a structural finite-state ceiling evaluated after the primary run.

For a column-stochastic P, write O=P-diag(diag(P)) and
L=diag(1^T O)-O. In exact arithmetic L=I-P. Constructing L from
off-diagonal rates avoids cancellation in 1-P[j,j] when escape is tiny.
Floating-point inputs can differ by roundoff; both that difference and the
residual against the original P are reported. The solver takes only P,p0.

Closed communicating classes supply stationary laws. Backward harmonic
equations supply their absorption weights, preserving the selected Cesaro
limit when the system has several stationary states. Explicit n-state graph
access and dense class/absorption solves are charged. This is an ordinary
CPU algorithm on the explicit finite matrix, with no succinct-circuit claim.
"""
from __future__ import annotations

import argparse
from dataclasses import fields
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .finite import FiniteCase
from .solvers import SolverResult, Work, score


def stationary_limit(P: np.ndarray, p0: np.ndarray) -> SolverResult:
    """Return the selected stationary limit using only the declared dynamics."""
    started = time.perf_counter()
    P, p0 = np.asarray(P, dtype=np.float64), np.asarray(p0, dtype=np.float64)
    n = len(p0)
    if P.shape != (n, n) or n == 0:
        raise ValueError("P,p0 dimensions disagree")
    if not np.isfinite(P).all() or not np.isfinite(p0).all() or min(float(P.min()), float(p0.min())) < 0:
        raise ValueError("Finite nonnegative input is required")
    if np.max(np.abs(P.sum(axis=0) - 1)) > 1e-12 or abs(float(p0.sum()) - 1) > 1e-12:
        raise ValueError("A column-stochastic P and probability p0 are required")
    work = Work(n, matrix_build_entries=3 * n * n)
    off = P.copy()
    np.fill_diagonal(off, 0)
    outflow = off.sum(axis=0)
    L = np.diag(outflow) - off
    graph = csr_matrix(off.T > 0)
    component_count, labels = connected_components(graph, directed=True, connection="strong")
    components = [np.flatnonzero(labels == label) for label in range(component_count)]
    closed, transient = [], []
    for label, indices in enumerate(components):
        outside = labels != label
        if np.any(off[np.ix_(outside, indices)] > 0):
            transient.extend(map(int, indices))
        else:
            closed.append(indices)
    transient = np.array(sorted(transient), dtype=int)
    if not closed:
        raise RuntimeError("A finite stochastic graph must contain a closed class")

    solve_receipts = []
    stationary_laws = []
    normalizations = 0
    for indices in closed:
        d = len(indices)
        if d == 1:
            law = np.ones(1)
        else:
            A = L[np.ix_(indices, indices)].copy()
            A[-1, :] = 1
            b = np.zeros(d)
            b[-1] = 1
            law = work.linear_solve(A, b)
            solve_receipts.append({"kind": "closed_class_stationary", "dimension": d, "right_hand_sides": 1})
            total = float(law.sum())
            if not np.isfinite(law).all() or law.min() < -1e-10 or total <= 0:
                raise ArithmeticError("Invalid stationary class solution")
            law = law / total
            normalizations += 1
            work.vector_scalar_ops_estimate += 2 * d
        stationary_laws.append(law)

    class_weights = np.array([float(p0[indices].sum()) for indices in closed])
    absorption = np.zeros((len(transient), len(closed)))
    if len(transient):
        # h_i = sum_j P[j,i] h_j, with class-c boundary values 1 and
        # other recurrent-class values 0. Thus L_TT^T H = O_CT^T 1_C.
        A = L[np.ix_(transient, transient)].T.copy()
        B = np.column_stack([off[np.ix_(indices, transient)].sum(axis=0) for indices in closed])
        absorption = work.linear_solve(A, B)
        m, k = len(transient), len(closed)
        solve_receipts.append({"kind": "transient_absorption", "dimension": m, "right_hand_sides": k})
        # Work's base dense-solve ledger charges one RHS; charge the rest here.
        work.extra_flops_estimate += 2 * m * m * (k - 1) + 2 * m * k
        if not np.isfinite(absorption).all() or absorption.min() < -1e-9 or absorption.max() > 1 + 1e-9:
            raise ArithmeticError("Invalid absorption probabilities")
        class_weights += absorption.T @ p0[transient]

    p = np.zeros(n)
    for indices, weight, law in zip(closed, class_weights, stationary_laws):
        p[indices] = weight * law
    original_mass = float(p.sum())
    if not np.isfinite(p).all() or p.min() < -1e-9 or abs(original_mass - 1) > 1e-8:
        raise ArithmeticError("Invalid assembled stationary distribution")
    p /= original_mass
    normalizations += 1
    work.vector_scalar_ops_estimate += 3 * n
    work.extra_flops_estimate += 4 * n * n + 2 * int(graph.nnz)
    work.working_bytes_estimate = int(5 * P.nbytes + 8 * p0.nbytes + 3 * absorption.nbytes
                                      + graph.data.nbytes + graph.indices.nbytes + graph.indptr.nbytes)
    details = {
        "input_access": "P and p0 only; target and task readout are scorer-only inputs",
        "component_count": int(component_count),
        "closed_classes": [indices.tolist() for indices in closed],
        "transient_states": transient.tolist(), "class_weights": class_weights.tolist(),
        "class_laws": [law.tolist() for law in stationary_laws],
        "absorption_probabilities": absorption.tolist(),
        "dense_solves": solve_receipts,
        "class_discovery_matrix_entries_read": n * n,
        "offdiagonal_rate_matrix_entries_read": n * n,
        "cross_class_scan_entries_upper_bound": n * n,
        "scc_vertices": n, "scc_edges": int(graph.nnz),
        "normalization_count": normalizations, "pre_normalization_mass": original_mass,
        "clipping": "none",
        "generator_definition": "L = diag(sum(P with zero diagonal, axis=0)) - (P with zero diagonal)",
        "generator_vs_I_minus_P_maxabs": float(np.max(np.abs(L - (np.eye(n) - P)))),
        "generator_l1_residual": float(np.linalg.norm(L @ p, 1)),
        "original_P_l1_residual": float(np.linalg.norm(P @ p - p, 1)),
        "diagnostic_matvecs_separate": 2,
        "diagnostic_flops_estimate": 2 * (2 * n * n - n),
        "roundoff_scope": "off-diagonal rates define a conservative generator; original diagonal may differ at floating-point roundoff",
    }
    # Include diagnostics in elapsed time while keeping their work separate.
    return SolverResult(p, "D_limit", "selected_stationary_limit", "structural_finite_limit",
                        work, time.perf_counter() - started, details)


def run_addendum(primary_cases: str | Path, output_path: str | Path) -> dict:
    input_path, output = Path(primary_cases), Path(output_path)
    records = [json.loads(line) for line in input_path.read_text().splitlines()]
    keys = {field.name for field in fields(FiniteCase)}
    rows, failures = [], []
    for record in records:
        if record["split"] not in {"development", "evaluation"}:
            continue
        kwargs = {key: value for key, value in record.items() if key in keys}
        for key in ("P", "p0", "target", "correct_mask"):
            kwargs[key] = np.array(kwargs[key], dtype=float)
        case = FiniteCase(**kwargs)
        try:
            result = stationary_limit(case.P, case.p0)
            row = score(case, result)
            row["case_sha256"] = record["case_sha256"]
            rows.append(row)
        except Exception as error:
            failures.append({"case_id": case.case_id, "exception": type(error).__name__, "message": str(error)})
    report = {
        "experiment_id": "CTC-01-D_limit",
        "scope": "post-primary exploratory addendum on already exposed primary cases",
        "evidence_class": "structural finite ceiling with floating-point numerical verification",
        "primary_evidence_rewritten": False, "new_training": False,
        "neural_or_succinct_PSPACE_speedup_claim": False,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "primary_cases_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
        "n_cases": len(rows) + len(failures), "successful_solver_calls": len(rows),
        "failures": failures,
        "selected_limit_recovered_at_tv_1e_minus6": sum(row["selected_limit_recovered"] for row in rows),
        "task_correct": sum(row["task_correct"] for row in rows),
        "selected_limit_task_correct_cases": sum(row["selected_limit_task_correct"] for row in rows),
        "low_residual_wrong": sum(row["low_residual_wrong"] for row in rows),
        "max_tv_to_selected_limit": max((row["tv_to_selected_limit"] for row in rows), default=None),
        "max_original_P_l1_residual": max((row["stationary_l1_residual"] for row in rows), default=None),
        "total_solver_seconds_including_diagnostics": sum(row["solver_seconds"] for row in rows),
        "estimated_solver_flops_excluding_diagnostics": sum(row["work"]["total_flops_estimate"] for row in rows),
        "estimated_internal_diagnostic_flops": sum(row["details"]["diagnostic_flops_estimate"] for row in rows),
        "external_scoring_matvecs": len(rows),
        "total_class_discovery_matrix_entries": sum(row["details"]["class_discovery_matrix_entries_read"] for row in rows),
        "estimated_working_bytes_max": max((row["work"]["working_bytes_estimate"] for row in rows), default=None),
        "interpretation": "This explicit-state solver recovers the actual stationary limit independently of the fixed-z restart methods. Task failures can persist at exact stationary states.",
        "rows": rows,
    }
    output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", default="experiments/ctc01/results/finite_cases.jsonl")
    parser.add_argument("--output", default="experiments/ctc01/results/stationary_addendum.json")
    args = parser.parse_args()
    report = run_addendum(args.cases, args.output)
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()

