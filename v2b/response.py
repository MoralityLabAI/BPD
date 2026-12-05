"""Fit finite edit responses using declared physical coordinates.

The kernel consumes supplied training observations. It never queries a model or
opens a dataset. Coordinates, observer, checkpoint, and edit semantics belong to
the caller's experiment contract; parameter coordinates from different models
are not interchangeable.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real
from typing import Iterable, Sequence

import numpy as np


def _vector(value: Sequence[float], size: int, name: str) -> np.ndarray:
    if any(isinstance(x, (bool, np.bool_)) or not isinstance(x, Real) for x in value):
        raise ValueError(f"{name} must contain real numbers")
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a finite vector of length {size}")
    return result


@dataclass(frozen=True)
class EditDesign:
    """Feature contract for a response relative to the unedited continuation.

    Each response coordinate uses edit monomials times declared context and
    horizon features. Every monomial contains an edit, so zero edit has exactly
    zero predicted response. Squared doses and cross-component terms capture a
    finite quadratic response. Horizon extrapolation is polynomial and is
    identified explicitly by :meth:`ResponseModel.prediction_report`.
    """

    components: tuple[str, ...]
    context_features: tuple[str, ...] = ()
    quadratic: bool = True
    horizon_order: int = 1
    intervention_kind: str = "persistent_parameter_edit"

    def __post_init__(self) -> None:
        for names, label in ((self.components, "components"),
                             (self.context_features, "context_features")):
            if not isinstance(names, tuple) or any(
                not isinstance(name, str) or not name for name in names
            ) or len(names) != len(set(names)):
                raise ValueError(f"{label} must be a tuple of unique nonempty names")
        if not self.components:
            raise ValueError("at least one physical edit coordinate is required")
        if type(self.quadratic) is not bool:
            raise ValueError("quadratic must be a boolean")
        if type(self.horizon_order) is not int or self.horizon_order not in (0, 1, 2):
            raise ValueError("horizon_order must be 0, 1, or 2")
        if self.intervention_kind not in {
            "persistent_parameter_edit", "invocation_edit", "boundary_state_patch"
        }:
            raise ValueError("declare one supported intervention_kind")

    @property
    def n_features(self) -> int:
        c = len(self.components)
        edits = c + (c * (c + 1) // 2 if self.quadratic else 0)
        return edits * (len(self.context_features) + 1) * (self.horizon_order + 1)

    def features(self, doses: Sequence[float], horizon: int,
                 context: Sequence[float] = ()) -> np.ndarray:
        if isinstance(horizon, (bool, np.bool_)) or not isinstance(horizon, Integral) or horizon < 0:
            raise ValueError("horizon must be a nonnegative integer")
        edit = _vector(doses, len(self.components), "doses")
        state = _vector(context, len(self.context_features), "context")
        monomials = list(edit)
        if self.quadratic:
            monomials.extend(edit[i] * edit[j] for i in range(len(edit))
                             for j in range(i, len(edit)))
        horizon_features = [float(horizon) ** power
                            for power in range(self.horizon_order + 1)]
        result = np.kron(np.kron(monomials, np.r_[1.0, state]), horizon_features)
        if not np.isfinite(result).all():
            raise ValueError("feature magnitude overflowed")
        return result


@dataclass(frozen=True)
class EditExample:
    doses: tuple[float, ...]
    horizon: int
    response: tuple[float, ...]
    root_id: str
    context: tuple[float, ...] = ()
    split: str = "train"


class ResponseModel:
    """Ridge least squares with a zero-edit anchor and explicit fit exposure."""

    def __init__(self, design: EditDesign, coefficients: np.ndarray, *,
                 training_roots: tuple[str, ...], n_training_examples: int,
                 training_horizons: tuple[int, ...], design_rank: int,
                 ridge: float) -> None:
        self.design = design
        self._coefficients = np.array(coefficients, dtype=np.float64, copy=True)
        if self._coefficients.ndim != 2 or self._coefficients.shape[0] != design.n_features:
            raise ValueError("coefficient shape does not match design")
        if self._coefficients.shape[1] == 0 or not np.isfinite(self._coefficients).all():
            raise ValueError("coefficients must contain finite response columns")
        self._coefficients.setflags(write=False)
        self.training_roots = training_roots
        self.n_training_examples = n_training_examples
        self.training_horizons = training_horizons
        self.design_rank = design_rank
        self.ridge = ridge

    @classmethod
    def fit(cls, examples: Iterable[EditExample], design: EditDesign, *,
            ridge: float = 1e-8) -> "ResponseModel":
        if isinstance(ridge, (bool, np.bool_)) or not isinstance(ridge, Real) or not isfinite(ridge) or ridge < 0:
            raise ValueError("ridge must be a finite nonnegative number")
        rows = tuple(examples)
        if not rows:
            raise ValueError("training examples are required")
        response_dim = len(rows[0].response)
        if response_dim < 1:
            raise ValueError("at least one response coordinate is required")
        features, targets, roots, horizons = [], [], set(), set()
        for row in rows:
            if row.split != "train":
                raise ValueError("fit only accepts records explicitly labeled train")
            if not isinstance(row.root_id, str) or not row.root_id:
                raise ValueError("every training row needs a root_id")
            features.append(design.features(row.doses, row.horizon, row.context))
            targets.append(_vector(row.response, response_dim, "response"))
            roots.add(row.root_id)
            horizons.add(int(row.horizon))
        x, y = np.asarray(features), np.asarray(targets)
        if ridge:
            augmented_x = np.vstack((x, np.sqrt(ridge) * np.eye(x.shape[1])))
            augmented_y = np.vstack((y, np.zeros((x.shape[1], y.shape[1]))))
        else:
            augmented_x, augmented_y = x, y
        coefficients = np.linalg.lstsq(augmented_x, augmented_y, rcond=None)[0]
        return cls(design, coefficients, training_roots=tuple(sorted(roots)),
                   n_training_examples=len(rows), training_horizons=tuple(sorted(horizons)),
                   design_rank=int(np.linalg.matrix_rank(x)), ridge=float(ridge))

    @property
    def parameter_count(self) -> int:
        return int(self._coefficients.size)

    def predict(self, doses: Sequence[float], horizon: int,
                context: Sequence[float] = ()) -> np.ndarray:
        result = self.design.features(doses, horizon, context) @ self._coefficients
        if not np.isfinite(result).all():
            raise ValueError("predicted response overflowed")
        return result

    def prediction_report(self, doses: Sequence[float], horizon: int,
                          context: Sequence[float] = ()) -> dict:
        response = self.predict(doses, horizon, context)
        return {
            "response": response.tolist(),
            "horizon_seen_in_training": int(horizon) in self.training_horizons,
            "horizon_outside_training_range": (
                horizon < min(self.training_horizons) or horizon > max(self.training_horizons)
            ),
            "intervention_kind": self.design.intervention_kind,
            "evidence_class": "constructed_source_fixture",
            "native_adapter_status": "pending",
        }

    def fit_summary(self) -> dict:
        return {
            "n_training_rows": self.n_training_examples,
            "n_training_roots": len(self.training_roots),
            "training_roots": list(self.training_roots),
            "training_horizons": list(self.training_horizons),
            "n_features": self.design.n_features,
            "design_rank": self.design_rank,
            "parameter_count": self.parameter_count,
            "ridge": self.ridge,
            "evidence_class": "constructed_source_fixture",
            "native_adapter_status": "pending",
        }
