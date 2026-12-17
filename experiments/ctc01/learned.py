"""Training-only ridge predictor of stationary distributions, with explicit costs.

The target labels are exact finite graph calculations. This arm measures an
amortized numerical predictor on synthetic systems; it trains no language model.
"""
from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import numpy as np

from .finite import FiniteCase
from .solvers import SolverResult, Work


def features(case: FiniteCase) -> tuple[np.ndarray, Work]:
    n = len(case.p0)
    work = Work(n, matrix_build_entries=n * n,
                working_bytes_estimate=int(case.P.nbytes + 10 * case.p0.nbytes))
    h = case.p0.copy()
    history = [h]
    for _ in range(4):
        h = work.apply(case.P, h)
        history.append(h)
    # Features expose only P and p0. Neither the readout nor target is accessed.
    feature = np.concatenate([case.P.ravel(), np.diag(case.P), *history])
    work.extra_flops_estimate += len(feature)
    return feature, work


def simplex_projection(v: np.ndarray) -> np.ndarray:
    """Euclidean projection onto the probability simplex, reported as postprocessing."""
    u = np.sort(v)[::-1]
    cumulative = np.cumsum(u)
    indices = np.arange(1, len(v) + 1)
    positive = u - (cumulative - 1) / indices > 0
    rho = int(np.flatnonzero(positive)[-1])
    threshold = (cumulative[rho] - 1) / (rho + 1)
    return np.maximum(v - threshold, 0)


@dataclass
class RidgePredictor:
    feature_mean: np.ndarray
    feature_scale: np.ndarray
    target_mean: np.ndarray
    weights: np.ndarray
    training_receipt: dict[str, Any]

    @classmethod
    def fit(cls, cases: list[FiniteCase], ridge: float = 1.0) -> "RidgePredictor":
        if not cases or ridge <= 0:
            raise ValueError("Nonempty training data and positive ridge required")
        if any(c.split != "train" for c in cases):
            raise ValueError("Predictor fitting is restricted to training roots")
        if any(c.metadata.get("learned_fit_allowed", True) is False for c in cases):
            raise ValueError("A declared held-out family entered predictor fitting")
        started = time.perf_counter()
        feature_rows, feature_work = zip(*(features(case) for case in cases))
        X, Y = np.array(feature_rows), np.array([case.target for case in cases])
        feature_mean, target_mean = X.mean(axis=0), Y.mean(axis=0)
        feature_scale = np.maximum(X.std(axis=0), 0.05)
        X = (X - feature_mean) / feature_scale
        Y = Y - target_mean
        roots, d = X.shape
        n = Y.shape[1]
        gram = X @ X.T + ridge * np.eye(roots)
        coefficients = np.linalg.solve(gram, Y)
        weights = X.T @ coefficients
        fit_flops = 2 * roots * roots * d + 2 / 3 * roots ** 3 + 2 * roots * roots * n + 2 * d * roots * n
        feature_flops = sum(w.record()["total_flops_estimate"] for w in feature_work)
        receipt = {
            "method": "dual ridge with fixed ridge=1 and train-only standardization",
            "ridge": ridge, "fit_roots": roots, "feature_dimension": d,
            "target_dimension": n, "fit_case_ids": [c.case_id for c in cases],
            "fit_case_sha256": [c.record()["case_sha256"] for c in cases],
            "training_operator_evaluations": sum(w.operator_evaluations for w in feature_work),
            "training_dense_flops_estimate": float(fit_flops + feature_flops),
            "training_label_oracle_edge_reads": sum(c.metadata.get("oracle_edge_reads", 0) for c in cases),
            "training_label_oracle_scope": "structural labels generated separately; oracle costs kept explicit",
            "parameter_bytes": int(feature_mean.nbytes + feature_scale.nbytes + target_mean.nbytes + weights.nbytes),
            "working_bytes_estimate": int(2 * X.nbytes + 2 * Y.nbytes + gram.nbytes + coefficients.nbytes + weights.nbytes),
            "training_seconds": time.perf_counter() - started,
            "selection": "fixed feature map, ridge and simplex postprocessing; no dev or evaluation fit",
            "held_out_family": "algorithmic_program",
        }
        return cls(feature_mean, feature_scale, target_mean, weights, receipt)

    def predict(self, case: FiniteCase) -> SolverResult:
        started = time.perf_counter()
        x, work = features(case)
        standardized = (x - self.feature_mean) / self.feature_scale
        raw = self.target_mean + standardized @ self.weights
        p = simplex_projection(raw)
        n, d = len(p), len(x)
        work.extra_flops_estimate += 2 * d + 2 * d * n + 8 * n + n * np.log2(n)
        work.working_bytes_estimate += self.training_receipt["parameter_bytes"]
        return SolverResult(p, "F_learned", "stationary_limit", "fitted_ridge_simplex_projection",
                            work, time.perf_counter() - started,
                            {"raw_mass": float(raw.sum()), "raw_minimum": float(raw.min()),
                             "postprocessing": "explicit Euclidean simplex projection",
                             "fit_roots": self.training_receipt["fit_roots"],
                             "inference_feature_steps": 4,
                             "training_cost_separate": True})

    def save(self, path: str) -> None:
        np.savez_compressed(path, feature_mean=self.feature_mean, feature_scale=self.feature_scale,
                            target_mean=self.target_mean, weights=self.weights)

