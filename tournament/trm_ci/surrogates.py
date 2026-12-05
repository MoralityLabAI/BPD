"""Fit BPD-family response surrogates from a common native-TRM corpus.

The caller captures all teacher states and interventions. This module fits
NumPy/reference models and never calls the teacher or reads evaluation data.
The finite graph in v2 approximates the native dynamics through projection
and quantization; quotient identities apply to that captured graph.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from numbers import Integral
from types import MappingProxyType
from typing import Mapping, Sequence

import numpy as np

from v2 import FiniteSystem, stable_quotient
from v2b import EditDesign, EditExample, ResponseModel
from v2c import OperatorDictionary, TrainingConfig, TransitionExample


ACTIONS = ("clean", "component_plus", "component_minus", "random_plus", "random_minus")


class SurrogateFitError(RuntimeError):
    """Keep attempted optimizer work attached to a failed native surrogate."""

    def __init__(self, message, summary):
        super().__init__(message)
        self.summary = summary


def _default_doses():
    return {"clean": (0.0, 0.0), "component_plus": (0.5, 0.0),
            "component_minus": (-0.5, 0.0), "random_plus": (0.0, 0.5),
            "random_minus": (0.0, -0.5)}


def _array(value, label, ndim):
    result = np.array(value, dtype=np.float64, copy=True)
    if result.ndim != ndim or not np.isfinite(result).all():
        raise ValueError(f"{label} must be a finite {ndim}-dimensional array")
    return result


def _positive_int(value, label):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{label} must be a positive integer")
    return int(value)


@dataclass(frozen=True)
class NativeCorpus:
    """Discovery-only edges and finite response examples from one teacher.

    States use the caller's shared, frozen projection of x_emb, z_H and z_L.
    Their final coordinate is one, allowing affine state/readout maps. The
    native runner owns source/split identity and charges teacher access.
    """

    states: np.ndarray
    next_states: np.ndarray
    actions: Sequence[str]
    probabilities: np.ndarray
    next_probabilities: np.ndarray
    regression_examples: Sequence[Mapping]
    action_names: tuple[str, ...] = ACTIONS
    action_doses: Mapping[str, tuple[float, float]] = field(default_factory=_default_doses)
    probability_group_size: int = 11

    def __post_init__(self):
        states = _array(self.states, "states", 2)
        following = _array(self.next_states, "next_states", 2)
        probabilities = _array(self.probabilities, "probabilities", 2)
        next_probabilities = _array(self.next_probabilities, "next_probabilities", 2)
        if not states.shape[0] or states.shape[1] < 2 or following.shape != states.shape:
            raise ValueError("states require nonempty matching [edges, width >= 2] arrays")
        if not (np.allclose(states[:, -1], 1, rtol=0, atol=1e-12)
                and np.allclose(following[:, -1], 1, rtol=0, atol=1e-12)):
            raise ValueError("the last state feature must be the constant one")
        group = _positive_int(self.probability_group_size, "probability_group_size")
        if (probabilities.shape[0] != len(states) or not probabilities.shape[1]
                or probabilities.shape != next_probabilities.shape
                or probabilities.shape[1] % group):
            raise ValueError("probability rows and class groups must match the edges")
        for array in (probabilities, next_probabilities):
            if np.any(array < 0) or np.any(array > 1):
                raise ValueError("captured probabilities must lie in [0, 1]")
            if not np.allclose(array.reshape(len(states), -1, group).sum(-1), 1,
                               rtol=0, atol=1e-5):
                raise ValueError("each captured class group must sum to one")
        names, actions = tuple(self.action_names), tuple(self.actions)
        if (not names or any(not isinstance(name, str) or not name for name in names)
                or len(set(names)) != len(names) or "clean" not in names):
            raise ValueError("action_names must be unique strings containing clean")
        if len(actions) != len(states) or set(actions) != set(names):
            raise ValueError("edge actions must cover exactly the declared action names")
        if set(self.action_doses) != set(names):
            raise ValueError("action dose map must cover all actions")
        doses = {}
        for action, value in self.action_doses.items():
            array = _array(value, "action dose", 1)
            if array.shape != (2,):
                raise ValueError("actions need two declared physical dose coordinates")
            doses[action] = tuple(float(x) for x in array)
        if doses["clean"] != (0.0, 0.0):
            raise ValueError("clean action requires zero doses")
        examples = []
        for supplied in self.regression_examples:
            row = dict(supplied)
            if row.get("split", "train") != "train":
                raise ValueError("response fitting accepts train observations only")
            if any(not isinstance(row.get(key), str) or not row[key]
                   for key in ("root_id", "case_id")):
                raise ValueError("each response observation needs root_id and case_id")
            initial = _array(row["initial_features"], "initial_features", 1)
            response = _array(row["response"], "response", 1)
            dose = _array(row["doses"], "response doses", 1)
            if initial.shape != states.shape[1:] or response.shape != probabilities.shape[1:]:
                raise ValueError("response example shape disagrees with the discovery corpus")
            if not np.isclose(initial[-1], 1, rtol=0, atol=1e-12) or dose.shape != (2,):
                raise ValueError("response examples need the constant feature and two doses")
            if np.any(np.abs(response) > 1):
                raise ValueError("probability responses must lie in [-1, 1]")
            row["horizon"] = _positive_int(row["horizon"], "response horizon")
            for array in (initial, response):
                array.setflags(write=False)
            row.update(initial_features=initial, response=response,
                       doses=tuple(float(x) for x in dose), split="train")
            examples.append(MappingProxyType(row))
        for array in (states, following, probabilities, next_probabilities):
            array.setflags(write=False)
        for name, value in (("states", states), ("next_states", following),
                            ("probabilities", probabilities), ("next_probabilities", next_probabilities),
                            ("actions", actions), ("action_names", names),
                            ("action_doses", MappingProxyType(doses)),
                            ("regression_examples", tuple(examples)),
                            ("probability_group_size", group)):
            object.__setattr__(self, name, value)


def _probabilities(values, group_size):
    """Project a decoded vector to a probability distribution per class group."""
    vector = np.asarray(values, dtype=np.float64)
    if vector.ndim != 1 or vector.size % group_size or not np.isfinite(vector).all():
        raise FloatingPointError("decoded probability vector is invalid")
    grouped = np.clip(vector, 0, 1).reshape(-1, group_size)
    mass = grouped.sum(axis=1, keepdims=True)
    empty = mass[:, 0] == 0
    grouped[empty] = 1.0 / group_size
    mass[empty] = 1
    return (grouped / mass).reshape(-1)


class _Surrogate:
    def __init__(self, family, corpus, seed):
        self.family, self.width = family, corpus.states.shape[1]
        self.output_width = corpus.probabilities.shape[1]
        self.action_names, self.action_doses = corpus.action_names, dict(corpus.action_doses)
        self.group_size, self.seed = corpus.probability_group_size, int(seed)
        self._prediction_calls = 0
        self._summary = {
            "family": family, "seed": int(seed), "native_edge_rows_available": len(corpus.states),
            "native_response_rows_available": len(corpus.regression_examples),
            "native_edge_rows_by_action": {action: corpus.actions.count(action)
                                           for action in corpus.action_names},
            "native_response_rows_by_horizon": {
                str(horizon): sum(row["horizon"] == horizon for row in corpus.regression_examples)
                for horizon in sorted({row["horizon"] for row in corpus.regression_examples})},
            "projected_state_width": self.width, "probability_width": self.output_width,
            "exposure_case_ids": sorted({row["case_id"] for row in corpus.regression_examples}),
            "exposure_root_ids": sorted({row["root_id"] for row in corpus.regression_examples}),
            "teacher_calls_during_fit_or_prediction": 0,
            "teacher_access_accounting": "runner charges the complete shared discovery corpus",
            "evidence_scope": "fitted approximation of supplied native teacher observations",
        }

    def _query(self, initial_features, action, horizon):
        features = _array(initial_features, "initial_features", 1)
        if features.shape != (self.width,) or not np.isclose(features[-1], 1, rtol=0, atol=1e-12):
            raise ValueError("prediction needs the declared state width and constant feature")
        if action not in self.action_names:
            raise ValueError("unknown intervention action")
        horizon = _positive_int(horizon, "prediction horizon")
        self._prediction_calls += 1
        return features, horizon

    @property
    def summary(self):
        return dict(self._summary, parameter_count=self.parameter_count,
                    prediction_calls=self._prediction_calls,
                    prediction_transition_evaluations=getattr(self, "_prediction_transition_evaluations", 0))


class QuotientSurrogate(_Surrogate):
    """Compose exact transitions in a finite approximation of the native model."""

    def __init__(self, corpus, seed, max_prototypes=24):
        super().__init__("v2", corpus, seed)
        maximum = _positive_int(max_prototypes, "max_prototypes")
        pool = np.concatenate((corpus.states, corpus.next_states))
        outputs = np.concatenate((corpus.probabilities, corpus.next_probabilities))
        self._mean = pool.mean(axis=0)
        self._scale = np.maximum(pool.std(axis=0), 1e-8)
        scaled = (pool - self._mean) / self._scale
        chosen = [int(np.random.default_rng(seed).integers(len(pool)))]
        distances = np.sum((scaled - scaled[chosen[0]]) ** 2, axis=1)
        while len(chosen) < min(maximum, len(pool)) and float(distances.max()) > 1e-24:
            index = int(np.argmax(distances))
            chosen.append(index)
            distances = np.minimum(distances, np.sum((scaled - scaled[index]) ** 2, axis=1))
        self._prototypes = pool[chosen].copy()
        self._scaled_prototypes = scaled[chosen].copy()
        nodes = tuple(range(len(chosen)))
        transitions, source_errors, destination_errors = {}, [], []
        action_rows = np.asarray(corpus.actions)
        for action in self.action_names:
            rows = np.flatnonzero(action_rows == action)
            candidates = (corpus.states[rows] - self._mean) / self._scale
            transitions[action] = {}
            for node in nodes:
                local = int(np.argmin(np.sum((candidates - self._scaled_prototypes[node]) ** 2, axis=1)))
                selected = rows[local]
                destination = self._nearest(corpus.next_states[selected])
                transitions[action][node] = destination
                source_errors.append(float(np.mean((corpus.states[selected] - self._prototypes[node]) ** 2)))
                destination_errors.append(float(np.mean((corpus.next_states[selected] - self._prototypes[destination]) ** 2)))
        self._system = FiniteSystem(nodes, self.action_names, transitions,
                                    {i: tuple(float(x) for x in outputs[chosen[i]]) for i in nodes})
        self._quotient = stable_quotient(self._system)
        classes = len(self._quotient.partition.blocks)
        numerical = self._prototypes.size * 2 + self._mean.size + self._scale.size + len(nodes) * self.output_width
        # Count both retained transition tables and the two partition encodings.
        # StableQuotient's readouts alias the FiniteSystem tuples.
        discrete = (len(nodes) + classes) * len(self.action_names) + 2 * len(nodes)
        self.parameter_count = int(numerical + discrete)
        reconstructed = np.asarray([self._system.readouts[self._nearest(state)] for state in pool])
        self._summary.update(
            reference_kernel="v2.stable_quotient", optimizer_updates=0,
            n_prototypes=len(nodes), quotient_classes=classes,
            source_feature_rmse=float(np.sqrt(np.mean(source_errors))),
            transition_quantization_rmse=float(np.sqrt(np.mean(destination_errors))),
            readout_quantization_rmse=float(np.sqrt(np.mean((reconstructed - outputs) ** 2))),
            finite_graph_scope="stationary quotient of the projected prototype graph only",
            discrete_table_entries=int(discrete), numerical_state_entries=int(numerical),
            parameter_count_basis="retained numerical arrays, transition entries and partition entries",
        )

    def _nearest(self, features):
        transformed = (features - self._mean) / self._scale
        return int(np.argmin(np.sum((self._scaled_prototypes - transformed) ** 2, axis=1)))

    def predict(self, initial_features, action, horizon):
        initial, horizon = self._query(initial_features, action, horizon)
        node = self._nearest(initial)
        clean = self._quotient.predict(node, ("clean",) * horizon)
        edited = self._quotient.predict(node, (action,) + ("clean",) * (horizon - 1))
        return np.asarray(edited) - np.asarray(clean)

    def export_state(self):
        return {"family": self.family, "mean": self._mean.tolist(), "scale": self._scale.tolist(),
                "prototypes": self._prototypes.tolist(), "actions": list(self.action_names),
                "transitions": {a: [self._system.transitions[a][s] for s in self._system.states]
                                for a in self.action_names},
                "readouts": [list(self._system.readouts[s]) for s in self._system.states],
                "quotient_blocks": [list(block) for block in self._quotient.partition.blocks]}


class ResponseSurrogate(_Surrogate):
    def __init__(self, corpus, seed):
        super().__init__("v2b", corpus, seed)
        if not corpus.regression_examples:
            raise ValueError("v2b requires native finite-response discovery observations")
        design = EditDesign(("component", "random"),
                            tuple(f"state_{i}" for i in range(self.width - 1)),
                            quadratic=True, horizon_order=1, intervention_kind="boundary_state_patch")
        examples = [EditExample(row["doses"], row["horizon"], tuple(row["response"]),
                                row["root_id"], tuple(row["initial_features"][:-1]))
                    for row in corpus.regression_examples]
        self._model = ResponseModel.fit(examples, design, ridge=1e-3)
        self.parameter_count = self._model.parameter_count
        fit = self._model.fit_summary()
        # The generic kernel labels its bundled fixture suite. This wrapper's
        # empirical source is the caller-supplied NativeCorpus, described above.
        fit.pop("evidence_class")
        fit.pop("native_adapter_status")
        self._summary.update(reference_kernel="v2b.ResponseModel", optimizer_updates=0,
                             fit=fit, prediction_projection="clip effect to [-1,1]",
                             horizon_rule="degree-one polynomial in remaining outer-loop steps")

    def predict(self, initial_features, action, horizon):
        initial, horizon = self._query(initial_features, action, horizon)
        return np.clip(self._model.predict(self.action_doses[action], horizon, initial[:-1]), -1, 1)

    def export_state(self):
        return {"family": self.family, "coefficients": self._model._coefficients.tolist(),
                "context_features": list(self._model.design.context_features),
                "components": list(self._model.design.components), "horizon_order": 1,
                "quadratic": True, "ridge": 1e-3, "action_doses": self.action_doses}


class DictionarySurrogate(_Surrogate):
    def __init__(self, corpus, seed, steps):
        super().__init__("v2c", corpus, seed)
        self._prediction_transition_evaluations = 0
        steps = _positive_int(steps, "steps")
        ridge = 1e-3
        x = np.vstack((corpus.states, np.sqrt(ridge) * np.eye(self.width)))
        y = np.vstack((corpus.probabilities, np.zeros((self.width, self.output_width))))
        decoder = np.linalg.lstsq(x, y, rcond=None)[0].T
        self._model = OperatorDictionary(self.width, self.action_names, 8, readout=decoder, seed=int(seed))
        roots = self._summary["exposure_root_ids"]
        edge_root = roots[0] if len(roots) == 1 else "shared-discovery"
        rows = [TransitionExample(tuple(state), action, tuple(following), edge_root)
                for state, action, following in zip(corpus.states, corpus.actions, corpus.next_states)]
        self.parameter_count = self._model.parameter_count + int(decoder.size)
        self._summary.update(reference_kernel="v2c.OperatorDictionary",
                             fitted_decoder_parameters=int(decoder.size),
                             decoder_training_rows=len(corpus.states), decoder_ridge=ridge)
        try:
            history = self._model.train(rows, config=TrainingConfig(
                steps=steps, learning_rate=0.01, sparsity_weight=1e-4,
                checkpoint_every=max(1, steps), gradient_clip=10.0))
        except Exception as error:
            access = self._model.training_exposure()
            self._summary.update(optimizer_updates=access["updates"], training_access=access,
                                 fit_failed=f"{type(error).__name__}: {error}")
            raise SurrogateFitError(str(error), self.summary) from error
        first, last = history["checkpoints"][0], history["checkpoints"][-1]
        self._summary.update(
            reference_kernel="v2c.OperatorDictionary", optimizer_updates=history["updates"],
            objective="one-step projected state MSE plus component group penalty",
            initial_objective=first["objective"], final_objective=last["objective"],
            component_group_norms=last["snapshot"]["component_group_norms"],
            fitted_decoder_parameters=int(decoder.size), decoder_ridge=ridge,
            training_access=self._model.training_exposure(),
            prediction_projection="clip decoded probabilities and renormalize each class group",
            constant_coordinate_policy="learned with other state coordinates; free rollouts receive no clamp",
        )

    def predict(self, initial_features, action, horizon):
        initial, horizon = self._query(initial_features, action, horizon)
        self._prediction_transition_evaluations += horizon
        clean = _probabilities(self._model.rollout(initial, ("clean",) * horizon), self.group_size)
        self._prediction_transition_evaluations += horizon
        edited = _probabilities(self._model.rollout(initial, (action,) + ("clean",) * (horizon - 1)),
                                self.group_size)
        return edited - clean

    def export_state(self):
        return {"family": self.family, "model": self._model.snapshot(),
                "probability_group_size": self.group_size}


def fit_surrogate(family, corpus, seed, steps=64):
    """Fit one family with shared teacher access supplied through NativeCorpus."""
    if not isinstance(corpus, NativeCorpus):
        raise TypeError("corpus must be a NativeCorpus")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if family == "v2":
        return QuotientSurrogate(corpus, int(seed))
    if family == "v2b":
        return ResponseSurrogate(corpus, int(seed))
    if family == "v2c":
        return DictionarySurrogate(corpus, int(seed), steps)
    raise ValueError("surrogate family must be v2, v2b or v2c")
