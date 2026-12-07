"""Train a shared rank-one dictionary inside a small recurrent computation.

This reference model learns W_a = I + sum_c g[a,c] u[c] v[c]^T. Its supervised
states and action labels are explicit inputs. It implements a linear recurrent
model, fixed readouts, full-batch gradient descent, and finite rollout gradients.
It supplies source fixtures for a future native transformer adapter.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from numbers import Real
from typing import Iterable, Sequence

import numpy as np


def _positive_integer(value: int, label: str) -> None:
    if type(value) is not int or value < 1:
        raise ValueError(f"{label} must be a positive integer")


def _finite_vector(value: Sequence[float], width: int, label: str) -> np.ndarray:
    if any(isinstance(x, (bool, np.bool_)) or not isinstance(x, Real) for x in value):
        raise ValueError(f"{label} must contain real numbers")
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (width,) or not np.isfinite(array).all():
        raise ValueError(f"{label} must be a finite vector of length {width}")
    return array


@dataclass(frozen=True)
class TransitionExample:
    state: tuple[float, ...]
    action: str
    next_state: tuple[float, ...]
    root_id: str
    split: str = "train"


@dataclass(frozen=True)
class RolloutExample:
    initial_state: tuple[float, ...]
    actions: tuple[str, ...]
    target_readout: tuple[float, ...]
    root_id: str
    split: str = "train"


@dataclass(frozen=True)
class TrainingConfig:
    steps: int = 300
    learning_rate: float = 0.03
    rollout_weight: float = 1.0
    sparsity_weight: float = 0.0
    gradient_clip: float = 10.0
    checkpoint_every: int = 50

    def __post_init__(self) -> None:
        _positive_integer(self.steps, "steps")
        _positive_integer(self.checkpoint_every, "checkpoint_every")
        for name in ("learning_rate", "rollout_weight", "sparsity_weight", "gradient_clip"):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not isfinite(value):
                raise ValueError(f"{name} must be finite")
            minimum_ok = value > 0 if name in ("learning_rate", "gradient_clip") else value >= 0
            if not minimum_ok:
                raise ValueError(f"invalid {name}")


class OperatorDictionary:
    """Shared rank-one updates with normalized factors and learned action gates.

    Writes and reads are constrained to unit spheres, making the group penalty
    sum_c ||g[:,c]||_2 equal the summed physical norm of each mechanism over
    actions. Directions receive projected gradients; gates use a group-lasso
    proximal update. Component names remain local to this model instance.
    """

    def __init__(self, width: int, actions: tuple[str, ...], n_components: int,
                 *, readout: Sequence[Sequence[float]] | None = None,
                 seed: int = 0) -> None:
        _positive_integer(width, "width")
        _positive_integer(n_components, "n_components")
        if not isinstance(actions, tuple) or not actions or any(
            not isinstance(action, str) or not action for action in actions
        ) or len(actions) != len(set(actions)):
            raise ValueError("actions must be a tuple of unique nonempty names")
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        self.width, self.actions, self.n_components = width, actions, n_components
        self.seed = seed
        self._action_index = {action: i for i, action in enumerate(actions)}
        rng = np.random.default_rng(seed)
        self._writes = rng.normal(size=(n_components, width))
        self._reads = rng.normal(size=(n_components, width))
        self._writes /= np.linalg.norm(self._writes, axis=1, keepdims=True)
        self._reads /= np.linalg.norm(self._reads, axis=1, keepdims=True)
        self._gates = rng.normal(scale=0.05, size=(len(actions), n_components))
        self._readout = np.array(np.eye(width) if readout is None else readout,
                                 dtype=np.float64, copy=True)
        if self._readout.ndim != 2 or self._readout.shape[1] != width or self._readout.shape[0] < 1:
            raise ValueError("readout must have shape [positive output width, state width]")
        if not np.isfinite(self._readout).all():
            raise ValueError("readout must be finite")
        self._readout.setflags(write=False)
        self.updates = 0
        self._training_roots: set[str] = set()
        self._training_rows = 0
        self._gradient_evaluations = 0
        self._transition_evaluations = 0
        self._rollout_evaluations = 0

    @property
    def parameter_count(self) -> int:
        return self.n_components * (2 * self.width + len(self.actions))

    def _index(self, action: str) -> int:
        try:
            return self._action_index[action]
        except (KeyError, TypeError) as exc:
            raise ValueError(f"unknown action: {action!r}") from exc

    def operators(self) -> np.ndarray:
        result = np.eye(self.width)[None, :, :] + np.einsum(
            "ac,ci,cj->aij", self._gates, self._writes, self._reads
        )
        if not np.isfinite(result).all():
            raise FloatingPointError("learned operators are nonfinite")
        return result

    def transition(self, state: Sequence[float], action: str) -> np.ndarray:
        state_array = _finite_vector(state, self.width, "state")
        result = self.operators()[self._index(action)] @ state_array
        if not np.isfinite(result).all():
            raise FloatingPointError("state transition overflowed")
        return result

    def rollout(self, initial_state: Sequence[float], actions: Sequence[str]) -> np.ndarray:
        state = _finite_vector(initial_state, self.width, "initial_state")
        matrices = self.operators()
        for action in actions:
            state = matrices[self._index(action)] @ state
        result = self._readout @ state
        if not np.isfinite(result).all():
            raise FloatingPointError("rollout overflowed")
        return result

    def _prepare(self, transitions, rollouts):
        prepared_transitions, prepared_rollouts, roots = [], [], set()
        for row in (*transitions, *rollouts):
            if row.split != "train":
                raise ValueError("training only accepts records labeled train")
            if not isinstance(row.root_id, str) or not row.root_id:
                raise ValueError("every training record needs a root_id")
            roots.add(row.root_id)
        for row in transitions:
            prepared_transitions.append((
                _finite_vector(row.state, self.width, "state"), self._index(row.action),
                _finite_vector(row.next_state, self.width, "next_state"),
            ))
        for row in rollouts:
            if not row.actions:
                raise ValueError("a training rollout must contain an action")
            prepared_rollouts.append((
                _finite_vector(row.initial_state, self.width, "initial_state"),
                tuple(self._index(action) for action in row.actions),
                _finite_vector(row.target_readout, self._readout.shape[0], "target_readout"),
            ))
        return prepared_transitions, prepared_rollouts, roots

    def _loss_and_gradient(self, transitions, rollouts, rollout_weight):
        matrices = self.operators()
        gradient_w = np.zeros_like(matrices)
        transition_loss, rollout_loss = 0.0, 0.0
        for state, action, target in transitions:
            error = matrices[action] @ state - target
            transition_loss += float(error @ error) / (2 * len(transitions) * self.width)
            gradient_w[action] += np.outer(error, state) / (len(transitions) * self.width)
        for initial_state, actions, target in rollouts:
            states = [initial_state]
            for action in actions:
                states.append(matrices[action] @ states[-1])
            error = self._readout @ states[-1] - target
            scale = rollout_weight / (len(rollouts) * self._readout.shape[0])
            rollout_loss += scale * float(error @ error) / 2
            adjoint = scale * (self._readout.T @ error)
            for index in range(len(actions) - 1, -1, -1):
                action = actions[index]
                gradient_w[action] += np.outer(adjoint, states[index])
                adjoint = matrices[action].T @ adjoint
        gradient_g = np.einsum("ci,aij,cj->ac", self._writes, gradient_w, self._reads)
        gradient_u = np.einsum("ac,aij,cj->ci", self._gates, gradient_w, self._reads)
        gradient_v = np.einsum("ac,aij,ci->cj", self._gates, gradient_w, self._writes)
        values = (transition_loss, rollout_loss, gradient_g, gradient_u, gradient_v)
        if any(not np.isfinite(value).all() for value in values):
            raise FloatingPointError("training loss or gradient is nonfinite")
        return transition_loss, rollout_loss, (gradient_g, gradient_u, gradient_v)

    def train(self, transitions: Iterable[TransitionExample], *,
              rollouts: Iterable[RolloutExample] = (),
              config: TrainingConfig = TrainingConfig()) -> dict:
        """Execute exactly config.steps full-batch updates; return exposure counts."""
        transition_rows, rollout_rows = tuple(transitions), tuple(rollouts)
        if not transition_rows and (not rollout_rows or config.rollout_weight == 0):
            raise ValueError("training requires a positive-weight supervised objective")
        step_rows, path_rows, roots = self._prepare(transition_rows, rollout_rows)
        self._training_roots.update(roots)
        self._training_rows += len(transition_rows) + len(rollout_rows)
        checkpoints, clipped_updates = [], 0
        initial_updates = self.updates
        for step in range(config.steps + 1):
            # Charge the attempted batch before arithmetic can fail. A failure
            # retains its full declared batch cost in the cumulative ledger.
            self._gradient_evaluations += 1
            self._transition_evaluations += len(step_rows)
            self._rollout_evaluations += sum(len(row[1]) for row in path_rows)
            step_loss, path_loss, gradients = self._loss_and_gradient(
                step_rows, path_rows, config.rollout_weight
            )
            penalty = config.sparsity_weight * float(np.linalg.norm(self._gates, axis=0).sum())
            if step % config.checkpoint_every == 0 or step == config.steps:
                checkpoints.append({
                    "update": self.updates, "transition_loss": step_loss,
                    "rollout_loss": path_loss, "group_penalty": penalty,
                    "objective": step_loss + path_loss + penalty,
                    "snapshot": self.snapshot(),
                })
            if step == config.steps:
                break
            gradient_g, gradient_u, gradient_v = gradients
            gradient_u -= np.sum(gradient_u * self._writes, axis=1, keepdims=True) * self._writes
            gradient_v -= np.sum(gradient_v * self._reads, axis=1, keepdims=True) * self._reads
            largest = max(float(np.max(np.abs(g))) for g in gradients)
            if not isfinite(largest):
                raise FloatingPointError("projected gradient is nonfinite")
            scaled_norm = (float(np.sqrt(sum(np.sum((g / largest) ** 2)
                                             for g in gradients))) if largest else 0.0)
            scale = (min(1.0, config.gradient_clip / largest / scaled_norm)
                     if largest else 1.0)
            clipped_updates += int(scale < 1.0)
            self._gates -= config.learning_rate * (scale * gradient_g)
            gate_norms = np.linalg.norm(self._gates, axis=0)
            shrink = np.maximum(0.0, 1.0 - config.learning_rate * config.sparsity_weight /
                                np.maximum(gate_norms, 1e-30))
            self._gates *= shrink
            self._writes -= config.learning_rate * (scale * gradient_u)
            self._reads -= config.learning_rate * (scale * gradient_v)
            self._writes /= np.linalg.norm(self._writes, axis=1, keepdims=True)
            self._reads /= np.linalg.norm(self._reads, axis=1, keepdims=True)
            self.updates += 1
        return {
            "evidence_class": "constructed_source_fixture",
            "native_adapter_status": "pending",
            "exposure_scope": "this_call_with_cumulative_ledger",
            "initial_updates": initial_updates,
            "updates": self.updates - initial_updates,
            "parameter_count": self.parameter_count,
            "n_training_rows": len(transition_rows) + len(rollout_rows),
            "n_training_roots": len(roots), "training_roots": sorted(roots),
            "transition_row_evaluations": (config.steps + 1) * len(step_rows),
            "rollout_transition_evaluations": (config.steps + 1) * sum(len(row[1]) for row in path_rows),
            "gradient_evaluations": config.steps + 1,
            "cumulative_exposure": self.training_exposure(),
            "clipped_updates": clipped_updates,
            "checkpoints": checkpoints,
        }

    def training_exposure(self) -> dict:
        """Return cumulative attempted batch access, including numeric failures."""
        return {
            "updates": self.updates,
            "n_training_rows": self._training_rows,
            "n_training_roots": len(self._training_roots),
            "training_roots": sorted(self._training_roots),
            "gradient_evaluations": self._gradient_evaluations,
            "transition_row_evaluations": self._transition_evaluations,
            "rollout_transition_evaluations": self._rollout_evaluations,
        }

    def snapshot(self) -> dict:
        return {
            "updates": self.updates, "seed": self.seed,
            "width": self.width, "n_components": self.n_components,
            "parameter_count": self.parameter_count,
            "actions": list(self.actions),
            "writes": self._writes.tolist(), "reads": self._reads.tolist(),
            "gates": self._gates.tolist(), "readout": self._readout.tolist(),
            "operators": self.operators().tolist(),
            "component_group_norms": np.linalg.norm(self._gates, axis=0).tolist(),
        }


def compare_snapshots(before: dict, after: dict) -> dict[str, float]:
    """Compare physical operators, which survive component permutation/rescaling."""
    if before["actions"] != after["actions"]:
        raise ValueError("snapshots must use identical action labels and order")
    old, new = np.asarray(before["operators"]), np.asarray(after["operators"])
    if old.shape != new.shape or old.ndim != 3 or old.shape[0] != len(before["actions"]):
        raise ValueError("snapshot operator shapes disagree")
    if not np.isfinite(old).all() or not np.isfinite(new).all():
        raise ValueError("snapshot operators must be finite")
    return {action: float(np.linalg.norm(new[i] - old[i]))
            for i, action in enumerate(before["actions"])}
