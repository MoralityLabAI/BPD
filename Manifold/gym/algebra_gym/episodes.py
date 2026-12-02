"""Exact recurrent-composition episodes and a strict external-candidate protocol."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from typing import Iterable

import numpy as np

from .groups import FiniteGroup
from .splits import PARTITIONS, validate_split


def _owner(group: FiniteGroup, manifest: dict) -> np.ndarray:
    validate_split(group, manifest)
    result = np.empty(group.order ** 2, dtype=np.int64)
    for index, name in enumerate(PARTITIONS):
        result[manifest[name]] = index
    return result


def make_episode(group: FiniteGroup, manifest: dict, initial: int,
                 operands: Iterable[int], partition: str = "confirm",
                 family_tag: str = "random", sampling: str = "explicit_witness",
                 _owners: np.ndarray | None = None) -> dict:
    """Build an answer-bearing reference episode; use observation() before export."""
    if partition not in PARTITIONS:
        raise ValueError("Unknown partition.")
    initial = group._element(initial)
    operands = [group._element(v) for v in operands]
    if not operands:
        raise ValueError("An episode must contain at least one transition.")
    owner = _owner(group, manifest) if _owners is None else _owners
    state, trace, pair_ids = initial, [initial], []
    for value in operands:
        pair_ids.append(state * group.order + value)
        state = group.multiply(state, value)
        trace.append(state)
    count = Counter(int(owner[v]) for v in pair_ids)
    coverage = {name: {"count": count[index], "fraction": count[index] / len(operands)}
                for index, name in enumerate(PARTITIONS)}
    public = {"family": group.family, "parameter": group.parameter,
              "group": group.name, "initial": initial, "operands": operands,
              "family_tag": family_tag, "partition": partition}
    fingerprint = hashlib.sha256(json.dumps(public, sort_keys=True,
                                           separators=(",", ":")).encode()).hexdigest()[:24]
    return {"id": f"{group.name}-{fingerprint}", **public,
            "target": state, "trace": trace, "transition_pair_ids": pair_ids,
            "coverage": coverage, "requested_transition_count": coverage[partition]["count"],
            "requested_transition_fraction": coverage[partition]["fraction"],
            "sampling": sampling, "split_sha256": manifest["sha256"]}


def generate_episodes(group: FiniteGroup, manifest: dict, partition: str = "confirm",
                      lengths: tuple[int, ...] = (2, 4, 8, 16, 32),
                      per_length: int = 128, seed: int = 20261203) -> list[dict]:
    """Sample mixed-transition evaluation episodes with >=1 requested transition.

    Train episodes use exclusively train transitions. Dev episodes use only
    train+dev transitions, so every labeled prefix excludes confirm cells.
    Each evaluation sequence's measured coverage accompanies its answer record.
    """
    if partition not in PARTITIONS:
        raise ValueError("Unknown partition.")
    if type(per_length) is not int or per_length < 1:
        raise ValueError("per_length must be a positive integer.")
    if not lengths or any(type(length) is not int or length < 1 for length in lengths):
        raise ValueError("Lengths must be positive integers.")
    if len(set(lengths)) != len(lengths):
        raise ValueError("Lengths must be unique.")
    owners = _owner(group, manifest)
    admissible_index = PARTITIONS.index(partition)
    allowed_options = [np.flatnonzero(owners.reshape(group.order, group.order)[state] <= admissible_index)
                       for state in range(group.order)]
    rng, result, seen = np.random.default_rng(seed), [], set()
    for length in lengths:
        accepted, attempts = 0, 0
        while accepted < per_length:
            attempts += 1
            if attempts > max(10000, 1000 * per_length):
                raise ValueError("Requested more unique episodes than sampling can supply.")
            initial = int(rng.integers(group.order))
            if partition in ("train", "dev"):
                operands, state = [], initial
                for _ in range(length):
                    value = int(rng.choice(allowed_options[state]))
                    operands.append(value)
                    state = group.multiply(state, value)
                sampling = ("train_transitions_only" if partition == "train" else
                            "train_and_dev_transitions_conditioned_on_dev")
            else:
                operands = rng.integers(group.order, size=length).tolist()
                sampling = "uniform_conditioned_on_requested_transition"
            episode = make_episode(group, manifest, initial, operands, partition,
                                   f"random_depth_{length}", sampling, owners)
            if episode["requested_transition_count"] < 1 or episode["id"] in seen:
                continue
            result.append(episode)
            seen.add(episode["id"])
            accepted += 1
    return result


def generate_unconditioned_episodes(group: FiniteGroup, manifest: dict,
                                    partition: str = "confirm",
                                    lengths: tuple[int, ...] = (2, 4, 8, 16, 32),
                                    per_length: int = 128, seed: int = 20261204) -> list[dict]:
    """Uniform diagnostic sample; requested-partition coverage can be zero."""
    if partition not in PARTITIONS or per_length < 1 or any(length < 1 for length in lengths):
        raise ValueError("Invalid sampling arguments.")
    owners, rng, result = _owner(group, manifest), np.random.default_rng(seed), []
    admissible_index = PARTITIONS.index(partition)
    allowed_options = [np.flatnonzero(owners.reshape(group.order, group.order)[state] <= admissible_index)
                       for state in range(group.order)]
    for length in lengths:
        for _ in range(per_length):
            initial = int(rng.integers(group.order))
            state, operands = initial, []
            for _ in range(length):
                value = int(rng.choice(allowed_options[state]))
                operands.append(value)
                state = group.multiply(state, value)
            result.append(make_episode(group, manifest, initial, operands, partition,
                                       f"unconditioned_depth_{length}",
                                       "uniform_over_admissible_transitions_unconditioned_on_coverage", owners))
    return result


def generate_adversarial_episodes(group: FiniteGroup, manifest: dict,
                                  partition: str = "confirm",
                                  require_requested: bool = True) -> list[dict]:
    """Named identity, inverse, cancellation, wraparound, and order witnesses.

    Witnesses cover all possible starting states. Filtering by the manifest
    keeps at least one requested-partition transition in each returned episode.
    Requested coverage is measured along the true trajectory, never inferred
    from the operands alone.
    """
    owners, result, seen = _owner(group, manifest), [], set()

    def add(initial: int, operands: list[int], tag: str) -> None:
        row = make_episode(group, manifest, initial, operands, partition, tag,
                           "exhaustive_adversarial_witness", owners)
        if any(row["coverage"][name]["count"] > 0
               for name in PARTITIONS[PARTITIONS.index(partition) + 1:]):
            return
        if (require_requested and row["requested_transition_count"] == 0) or row["id"] in seen:
            return
        result.append(row)
        seen.add(row["id"])

    for state in range(group.order):
        add(state, [group.identity] * 8, "identity_repetition")
        add(state, [int(group.inverse[state])], "inverse_to_identity")
        for value in range(group.order):
            add(state, [value, int(group.inverse[value])] * 4, "inverse_cancellation")
        if group.family == "cyclic":
            add(state, [1] * group.order, "full_wraparound")
            add(state, [group.order - 1] * group.order, "reverse_wraparound")
        elif group.family == "xor":
            add(state, [1 << bit for bit in range(group.parameter)] * 2,
                "bit_toggle_cancellation")
        else:
            add(state, [1] * group.parameter, "rotation_wraparound")
            add(state, [group.parameter] * 8, "reflection_cancellation")
            if state == group.identity:
                for a in range(group.order):
                    for b in range(group.order):
                        if group.table[a, b] != group.table[b, a]:
                            add(state, [a, b], "noncommuting_order")
                            add(state, [a, b, int(group.inverse[a]), int(group.inverse[b])],
                                "nontrivial_commutator")
    return result


def verify_episode(group: FiniteGroup, manifest: dict, episode: dict) -> dict:
    """Rebuild all oracle fields and fail if any stored witness was altered."""
    rebuilt = make_episode(group, manifest, episode["initial"], episode["operands"],
                           episode["partition"], episode["family_tag"], episode["sampling"])
    if rebuilt != episode:
        differing = sorted(key for key in set(rebuilt) | set(episode)
                           if rebuilt.get(key) != episode.get(key))
        raise ValueError(f"Episode mismatch in: {differing}")
    if any(episode["coverage"][name]["count"] > 0
           for name in PARTITIONS[PARTITIONS.index(episode["partition"]) + 1:]):
        raise ValueError("Episode uses transitions reserved for a later partition.")
    return {"valid": True, "id": episode["id"],
            "requested_transition_count": episode["requested_transition_count"]}


def observation(episode: dict) -> dict:
    """Return only the fields an external candidate is allowed to consume."""
    return {key: episode[key] for key in
            ("id", "family", "parameter", "group", "initial", "operands")}


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def parse_prediction(line: str) -> dict:
    """Accept exactly {\"id\": str, \"prediction\": int} with no coercions."""
    try:
        result = json.loads(line, object_pairs_hook=_unique_object,
                            parse_constant=lambda value: (_ for _ in ()).throw(
                                ValueError(f"Invalid JSON constant: {value}")))
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError("Prediction must be a JSON object.") from exc
    if (not isinstance(result, dict) or set(result) != {"id", "prediction"}
            or type(result["id"]) is not str or not result["id"]
            or type(result["prediction"]) is not int):
        raise ValueError("Expected exactly an ID string and an integer prediction.")
    return result


def score_predictions(episodes: list[dict], prediction_lines: Iterable[str]) -> dict:
    """Require one valid response per episode; score final exact state only."""
    references = {row["id"]: row for row in episodes}
    if len(references) != len(episodes):
        raise ValueError("Reference episode IDs must be unique.")
    if not references:
        raise ValueError("A score requires at least one reference episode.")
    predictions = {}
    for line in prediction_lines:
        row = parse_prediction(line)
        if row["id"] not in references:
            raise ValueError("Response contains an unknown episode ID.")
        if row["id"] in predictions:
            raise ValueError("Duplicate response for an episode.")
        ref = references[row["id"]]
        order = 2 ** ref["parameter"] if ref["family"] == "xor" else (
            2 * ref["parameter"] if ref["family"] == "dihedral" else ref["parameter"])
        if not 0 <= row["prediction"] < order:
            raise ValueError("Predicted state lies outside the group.")
        predictions[row["id"]] = row["prediction"]
    if set(predictions) != set(references):
        raise ValueError("Missing predictions.")
    correct = sum(predictions[key] == row["target"] for key, row in references.items())
    by_family = {}
    for name in sorted({row["family_tag"] for row in episodes}):
        subset = [row for row in episodes if row["family_tag"] == name]
        hits = sum(predictions[row["id"]] == row["target"] for row in subset)
        by_family[name] = {"correct": hits, "total": len(subset), "accuracy": hits / len(subset)}
    return {"correct": correct, "total": len(episodes), "accuracy": correct / len(episodes),
            "by_family": by_family}
