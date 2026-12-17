"""Supplied-coordinate references, with auditable train-only fitting.

The bilinear learner is given a functional family, not its coefficients.
Those coefficients are fitted exclusively to labelled training pairs.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from .splits import validate_split


def digest_json(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def pair_arrays(group, pair_ids):
    ids = np.asarray(pair_ids, dtype=np.int64)
    if ids.ndim != 1 or len(ids) == 0:
        raise ValueError("A nonempty vector of pair IDs is required")
    if np.any(ids < 0) or np.any(ids >= group.order**2):
        raise ValueError("Pair ID outside the group table")
    return ids // group.order, ids % group.order


def bilinear_features(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.ndim < 1:
        raise ValueError("Coordinate arguments must have matching shapes")
    return (a[..., :, None] * b[..., None, :]).reshape(*a.shape[:-1], -1)


def decode(coords, codebook):
    coords = np.asarray(coords)
    if not np.isfinite(coords).all():
        # A numerical failure cannot silently become an accurate class zero.
        raise FloatingPointError("Nonfinite coordinate state")
    distances = ((coords[..., None, :] - codebook) ** 2).sum(axis=-1)
    return np.argmin(distances, axis=-1)


@dataclass
class BilinearOperator:
    coefficients: np.ndarray
    family: str
    metadata: dict

    @property
    def dim(self):
        return self.coefficients.shape[1]

    @property
    def parameters(self):
        return self.coefficients.size

    def step(self, state, operand):
        """Propagate continuous coordinates; never decode or snap a state."""
        return bilinear_features(state, operand) @ self.coefficients

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, coefficients=self.coefficients,
                 metadata=np.array(json.dumps(self.metadata, sort_keys=True)),
                 family=np.array(self.family))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(data["coefficients"].copy(), str(data["family"]),
                       json.loads(str(data["metadata"])))


def fit_bilinear(group, manifest, *, target_transform=None):
    """Fit from the manifest's train rows only.

    target_transform is reserved for an explicitly labelled wrong-law control.
    No oracle composition function is called by the positive learner.
    """
    validate_split(group, manifest)
    ids = sorted(int(x) for x in manifest["train"])
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate training pair ID")
    a, b = pair_arrays(group, ids)
    labels = group.table[a, b]
    x = bilinear_features(group.coords[a], group.coords[b])
    y = group.coords[labels]
    if target_transform is not None:
        y = target_transform(y)
    coefficients, _, rank, singular = np.linalg.lstsq(x, y, rcond=None)
    if int(rank) != group.dim**2:
        raise ValueError("Training features do not identify the bilinear operator")
    prediction = x @ coefficients
    metadata = {
        "schema": "md02.bilinear-fit.v1",
        "family": group.family,
        "parameter": group.parameter,
        "group": group.name,
        "train_pair_ids": ids,
        "train_pair_sha256": digest_json(ids),
        "train_target_sha256": digest_json(labels.tolist()),
        "train_examples": len(ids),
        "development_targets_used": 0,
        "confirmation_targets_used": 0,
        "rank": int(rank),
        "feature_columns": int(x.shape[1]),
        "singular_values": singular.tolist(),
        "condition_number": float(singular[0] / singular[-1]),
        "train_coordinate_mse": float(np.mean((prediction - y) ** 2)),
        "information_contract": "supplied canonical coordinates; labelled train pairs; unconstrained bilinear coefficients",
        "validation_contract": "Split validation checks oracle label coverage; held-out labels do not enter the fitted design or target matrix.",
        "wrong_target_control": target_transform is not None,
    }
    return BilinearOperator(coefficients, group.family, metadata)


class CoordinateOracle:
    def __init__(self, group):
        self.group = group

    def step(self, state, operand):
        return self.group.compose_coords(state, operand)


class ReverseOrderOracle(CoordinateOracle):
    def step(self, state, operand):
        return self.group.compose_coords(operand, state)


class ConstantIdentity:
    def __init__(self, group):
        self.identity = group.coords[group.identity].copy()

    def step(self, state, operand):
        return np.broadcast_to(self.identity, np.asarray(state).shape).copy()


class TrainLookup:
    """Memorize train cells; predict the identity for every missing cell.

    This baseline explicitly uses discrete states and has no length-transfer claim.
    """
    def __init__(self, group, manifest):
        self.group = group
        self.known = {int(i): int(group.table[int(i)//group.order, int(i)%group.order])
                      for i in manifest["train"]}

    def step(self, state, operand):
        a = decode(state, self.group.coords)
        b = decode(operand, self.group.coords)
        shape = np.asarray(a).shape
        keys = (a * self.group.order + b).reshape(-1)
        out = np.array([self.known.get(int(k), self.group.identity) for k in keys])
        return self.group.coords[out.reshape(shape)]


def evaluate_pairs(operator, group, pair_ids):
    a, b = pair_arrays(group, pair_ids)
    target = group.table[a, b]
    z = operator.step(group.coords[a], group.coords[b])
    pred = decode(z, group.coords)
    errors = np.flatnonzero(pred != target)
    return {
        "count": int(len(a)),
        "correct": int((pred == target).sum()),
        "accuracy": float(np.mean(pred == target)),
        "coordinate_mse": float(np.mean((z - group.coords[target])**2)),
        "max_coordinate_error": float(np.max(np.abs(z-group.coords[target]))),
        "first_error_pair_ids": [int(pair_ids[i]) for i in errors[:10]],
    }


def evaluate_episodes(operator, group, episodes):
    """Free-running recurrence with final decoding and diagnostic trace decoding.

    Decoded trace states are measured only; they are never passed to step().
    """
    summaries = []
    for episode in episodes:
        state = group.coords[int(episode["initial"])].copy()
        predicted_trace = [int(episode["initial"])]
        norms = [float(np.linalg.norm(state))]
        max_error = 0.0
        failed_numerically = False
        for i, operand in enumerate(episode["operands"]):
            with np.errstate(over="ignore", invalid="ignore"):
                state = operator.step(state, group.coords[int(operand)])
            if not np.isfinite(state).all() or float(np.max(np.abs(state))) > 1e100:
                failed_numerically = True
                predicted_trace.extend([-1] * (len(episode["operands"])-i))
                break
            predicted_trace.append(int(decode(state, group.coords)))
            norms.append(float(np.linalg.norm(state)))
            max_error = max(max_error, float(np.max(np.abs(
                state-group.coords[int(episode["trace"][i+1])]))))
        matches = [a == b for a,b in zip(predicted_trace, episode["trace"])]
        first_failure = next((i for i,v in enumerate(matches) if not v), None)
        reference_norm = float(np.linalg.norm(group.coords[group.identity]))
        summaries.append({
            "id": episode["id"],
            "length": len(episode["operands"]),
            "family_tag": episode.get("family_tag", "random"),
            "target": int(episode["target"]),
            "prediction": int(predicted_trace[-1]),
            "final_correct": bool(matches[-1]),
            "trace_correct": bool(all(matches)),
            "first_failure_step": first_failure,
            "numerical_failure": failed_numerically,
            "max_coordinate_error": max_error if not failed_numerically else None,
            "max_norm_drift": max(abs(v-reference_norm) for v in norms) if not failed_numerically else None,
        })
    by_length = {}
    for length in sorted({s["length"] for s in summaries}):
        rows = [s for s in summaries if s["length"] == length]
        by_length[str(length)] = {
            "count": len(rows),
            "final_accuracy": sum(s["final_correct"] for s in rows)/len(rows),
            "trace_accuracy": sum(s["trace_correct"] for s in rows)/len(rows),
            "numerical_failures": sum(s["numerical_failure"] for s in rows),
            "max_norm_drift": max((s["max_norm_drift"] for s in rows if s["max_norm_drift"] is not None),default=None),
            "max_coordinate_error": max((s["max_coordinate_error"] for s in rows if s["max_coordinate_error"] is not None),default=None),
        }
    by_family = {}
    for tag in sorted({s["family_tag"] for s in summaries}):
        selected=[s for s in summaries if s["family_tag"] == tag]
        by_family[tag]={"count":len(selected),
            "final_accuracy":sum(s["final_correct"] for s in selected)/len(selected),
            "trace_accuracy":sum(s["trace_correct"] for s in selected)/len(selected)}
    return {"count":len(summaries), "by_length":by_length, "by_family":by_family, "episodes":summaries}
