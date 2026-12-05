"""Fresh, finite transition systems with independent structural ground truth.

Matrices act on column probability vectors.  Ground truth uses cycle enumeration
or a two-state absorption formula; none of the benchmark solvers supplies labels.
The seed namespaces are exclusive to CTC-01 and do not touch historical cohorts.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from typing import Any

import numpy as np


@dataclass
class FiniteCase:
    case_id: str
    family: str
    split: str
    P: np.ndarray
    p0: np.ndarray
    target: np.ndarray
    correct_mask: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)
    task_mode: str = "mass"
    task_target: float = 1.0
    task_tolerance: float = 1 / 3

    def validate(self) -> None:
        n = len(self.p0)
        if self.P.shape != (n, n):
            raise ValueError("P must be a square column-stochastic matrix")
        for a in (self.P, self.p0, self.target, self.correct_mask):
            if not np.isfinite(a).all():
                raise ValueError("All case arrays must be finite")
        if any(a.shape != (n,) for a in (self.target, self.correct_mask)):
            raise ValueError("State and readout dimensions differ")
        if np.min(self.P) < 0 or not np.allclose(self.P.sum(axis=0), 1, atol=1e-13, rtol=0):
            raise ValueError("P is not column stochastic")
        for a in (self.p0, self.target):
            if np.min(a) < 0 or abs(float(a.sum()) - 1) > 1e-12:
                raise ValueError("Initial and target states must be probability vectors")
        if np.max(np.abs(self.P @ self.target - self.target)) > 1e-12:
            raise ValueError("Structural target is not stationary")
        if np.min(self.correct_mask) < 0 or np.max(self.correct_mask) > 1:
            raise ValueError("Readout must be bounded in [0,1]")
        if self.task_mode not in {"mass", "expectation"}:
            raise ValueError("Unknown task mode")

    def record(self) -> dict[str, Any]:
        result = {
            "case_id": self.case_id, "family": self.family, "split": self.split,
            "P": self.P.tolist(), "p0": self.p0.tolist(), "target": self.target.tolist(),
            "correct_mask": self.correct_mask.tolist(), "metadata": self.metadata,
            "task_mode": self.task_mode, "task_target": self.task_target,
            "task_tolerance": self.task_tolerance,
        }
        stable = dict(result)
        stable["metadata"] = {k: v for k, v in self.metadata.items() if not k.endswith("_seconds")}
        result["case_sha256"] = hashlib.sha256(
            json.dumps(stable, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        return result


def transition_matrix(successor: np.ndarray) -> np.ndarray:
    n = len(successor)
    P = np.zeros((n, n), dtype=np.float64)
    P[successor, np.arange(n)] = 1.0
    return P


def deterministic_limit(successor: np.ndarray, p0: np.ndarray) -> tuple[np.ndarray, int]:
    """Enumerate the reachable cycle for each occupied source, without iteration averages."""
    target = np.zeros_like(p0, dtype=np.float64)
    edge_reads = 0
    for source in np.flatnonzero(p0):
        seen: dict[int, int] = {}
        path: list[int] = []
        current = int(source)
        while current not in seen:
            seen[current] = len(path)
            path.append(current)
            current = int(successor[current])
            edge_reads += 1
        cycle = path[seen[current]:]
        target[cycle] += p0[source] / len(cycle)
    return target, edge_reads


def _permuted(case: FiniteCase, rng: np.random.Generator) -> FiniteCase:
    order = rng.permutation(len(case.p0))
    case.P = case.P[np.ix_(order, order)]
    case.p0 = case.p0[order]
    case.target = case.target[order]
    case.correct_mask = case.correct_mask[order]
    case.metadata["state_permutation"] = order.tolist()
    case.validate()
    return case


def make_case(family: str, split: str, root: int, n: int = 32) -> FiniteCase:
    if split not in {"train", "development", "evaluation"}:
        raise ValueError("CTC-01 exposes training and development diagnostics only")
    if n < 16 or n & (n - 1):
        raise ValueError("n must be a power of two at least 16")
    family_index = FAMILIES.index(family)
    seed = 810_000_000 + {"train": 0, "development": 10_000_000, "evaluation": 20_000_000}[split] + 100_000 * family_index + root
    rng = np.random.default_rng(seed)
    p0 = np.zeros(n)
    correct = np.zeros(n)
    metadata: dict[str, Any] = {
        "seed": seed, "root": root, "dimension": n,
        "target_method": "reachable deterministic cycle enumeration",
        "evidence_class": "exact finite domain with floating point solver measurements",
        "learned_fit_allowed": family != "algorithmic_program",
    }
    mode, target_value, tolerance = "mass", 1.0, 1 / 3
    successor = np.zeros(n, dtype=int)
    if family == "pointer_chain":
        length = int(rng.integers(n // 4, n // 2 + 1)) if split == "train" else int(rng.integers(n // 2, n))
        successor[:length] = np.arange(1, length + 1)
        successor[length:] = length
        p0[0] = 1
        correct[length] = 1
        metadata.update(path_edges=length, all_stationary_states_task_correct=True,
                        nontrivial_eigenvalues="all zero; transient block can have large Jordan index")
    elif family == "periodic_boolean":
        stride = int(rng.choice(np.arange(1, n, 2)))
        successor = (np.arange(n) + stride) % n
        p0[int(rng.integers(n))] = 1
        correct = (np.arange(n) % 2).astype(float)
        mode, target_value, tolerance = "expectation", 0.5, 1e-2
        metadata.update(period=n, odd_stride=stride, all_stationary_states_task_correct=True,
                        observable="mean of low Boolean counter bit")
    elif family == "multiple_attractors":
        midpoint = n // 2
        successor[:midpoint - 1] = np.arange(1, midpoint)
        successor[midpoint - 1] = midpoint - 1
        successor[midpoint:n - 1] = np.arange(midpoint + 1, n)
        successor[n - 1] = n - 1
        good_mass = (0.0, 0.25, 0.75, 1.0)[root % 4]
        p0[0], p0[midpoint] = good_mass, 1 - good_mass
        correct[midpoint - 1] = 1
        metadata.update(good_basin_mass=good_mass, all_stationary_states_task_correct=False,
                        negative_control="bad absorbing state is exactly stationary")
    elif family == "near_degenerate":
        exponents = (1, 2, 3, 4) if split == "train" else (2, 4, 8, 10)
        epsilon = float(10.0 ** -exponents[root % len(exponents)])
        P = np.zeros((n, n))
        P[0, :] = 1
        P[0, 1], P[1, 1] = epsilon, 1 - epsilon
        p0[1] = 1
        target = np.zeros(n)
        target[0] = 1
        correct[0] = 1
        metadata.update(epsilon=epsilon, target_method="unique absorbing state by exact positive transition",
                        oracle_edge_reads=n, all_stationary_states_task_correct=True)
        return _permuted(FiniteCase(f"ctc01-{split}-{family}-{root:04d}", family, split,
                                   P, p0, target, correct, metadata), rng)
    elif family == "algorithmic_program":
        # State = (clock, running parity, previous answer).  At the last clock
        # the answer register is updated and the running parity resets to zero.
        # This is a finite instance of the paper's control-register construction.
        length = n // 4
        bits = rng.integers(0, 2, size=length)
        answer = int(np.bitwise_xor.reduce(bits))
        for t in range(length):
            for acc in range(2):
                for old in range(2):
                    source = 4 * t + 2 * acc + old
                    next_acc = acc ^ int(bits[t])
                    successor[source] = (4 * (t + 1) + 2 * next_acc + old) if t + 1 < length else next_acc
        p0[1 - answer] = 1
        correct = ((np.arange(n) % 2) == answer).astype(float)
        metadata.update(program_bits=bits.tolist(), program_length=length, output_bit=answer,
                        all_stationary_states_task_correct=True, family_held_out_from_fit=True)
    else:
        raise ValueError(family)
    target, reads = deterministic_limit(successor, p0)
    metadata["oracle_edge_reads"] = reads
    case = FiniteCase(f"ctc01-{split}-{family}-{root:04d}", family, split,
                      transition_matrix(successor), p0, target, correct,
                      metadata, mode, target_value, tolerance)
    return _permuted(case, rng)


FAMILIES = ("pointer_chain", "periodic_boolean", "multiple_attractors", "near_degenerate", "algorithmic_program")


def make_suite(split: str, roots_per_family: int = 16, n: int = 32,
               include_sudoku: bool = True) -> list[FiniteCase]:
    cases = [make_case(family, split, root, n)
             for family in FAMILIES for root in range(roots_per_family)]
    if include_sudoku:
        from .sudoku import make_sudoku_cases
        cases.extend(make_sudoku_cases(split, roots_per_family, n))
    ids = [c.case_id for c in cases]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate root IDs")
    for case in cases:
        case.validate()
    return cases

