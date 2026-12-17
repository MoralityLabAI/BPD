"""Small environment and procedural-data adapters using Python and NumPy only."""
from __future__ import annotations

import copy

import numpy as np

from .episodes import generate_episodes, observation, verify_episode
from .splits import PARTITIONS, validate_split


class MD02Env:
    """One exact-answer episode with a Gymnasium-shaped reset/step interface.

    This class has no Gymnasium dependency. Observations contain the group,
    initial state, and operands. Reset metadata never contains oracle answers.
    """

    def __init__(self, group, manifest, partition="train", episodes=None, *,
                 lengths=(2, 4, 8, 16, 32), per_length=64, seed=0):
        if partition not in PARTITIONS:
            raise ValueError("Unknown partition.")
        validate_split(group, manifest)
        rows = (generate_episodes(group, manifest, partition, lengths, per_length, seed)
                if episodes is None else copy.deepcopy(episodes))
        if not isinstance(rows, list) or not rows:
            raise ValueError("An environment needs a nonempty episode list.")
        seen = set()
        for row in rows:
            verify_episode(group, manifest, row)
            if row["partition"] != partition or row["requested_transition_count"] < 1:
                raise ValueError("Episode does not satisfy the selected partition.")
            if row["id"] in seen:
                raise ValueError("Duplicate episode IDs.")
            seen.add(row["id"])
        self.group, self.manifest, self.partition = group, copy.deepcopy(manifest), partition
        self._episodes = rows
        self._rng = np.random.default_rng(seed)
        self._active_index = None
        self._terminated = True

    @property
    def episode_count(self):
        return len(self._episodes)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        options = {} if options is None else options
        if not isinstance(options, dict) or set(options) - {"index"}:
            raise ValueError("Reset options may contain only an episode index.")
        if "index" in options:
            index = options["index"]
            if type(index) is not int or not 0 <= index < self.episode_count:
                raise ValueError("Invalid episode index.")
        else:
            index = int(self._rng.integers(self.episode_count))
        self._active_index, self._terminated = index, False
        row = self._episodes[index]
        info = {"id": row["id"], "index": index, "partition": self.partition,
                "length": len(row["operands"])}
        return copy.deepcopy(observation(row)), info

    def step(self, action):
        if self._active_index is None or self._terminated:
            raise RuntimeError("Call reset before submitting an answer.")
        if isinstance(action, (bool, np.bool_)) or not isinstance(action, (int, np.integer)):
            raise ValueError("An answer must be an integer state ID.")
        action = int(action)
        if not 0 <= action < self.group.order:
            raise ValueError("Answer lies outside the group.")
        row = self._episodes[self._active_index]
        correct = action == row["target"]
        self._terminated = True
        info = {"id": row["id"], "correct": correct, "prediction": action}
        return copy.deepcopy(observation(row)), float(correct), True, False, info


def procedural_record(group, manifest, episode):
    """Generic verified training record, without a project-specific schema claim."""
    verify_episode(group, manifest, episode)
    if episode["partition"] != "train" or episode["coverage"]["train"]["fraction"] != 1.0:
        raise ValueError("Training export requires exclusively train transitions.")
    if group.family == "cyclic":
        law = f"Compose by addition modulo {group.parameter}."
    elif group.family == "xor":
        law = f"Compose {group.parameter}-bit state IDs by bitwise XOR."
    else:
        law = (f"Decode each ID as r + {group.parameter}*s, with 0 <= r < {group.parameter} "
               f"and s in {{0,1}}. Compose (r,s)*(t,u) as "
               f"((r + (-1)^s*t) modulo {group.parameter}, s XOR u), then encode the result.")
    prompt = (f"Group {group.name}. {law} Start at state {episode['initial']} and compose "
              f"these operands from left to right: {episode['operands']}. Output the final state ID as one integer.")
    return {"schema": "md02.generic-procedural-record.v1", "task_id": episode["id"],
            "prompt": prompt, "completion": str(episode["target"]),
            "trace": list(episode["trace"]), "split": "train", "verified": True,
            "provenance": {"verifier": "finite_group_integer_oracle", "family": group.family,
                           "parameter": group.parameter, "split_sha256": manifest["sha256"],
                           "train_transition_count": len(episode["operands"]),
                           "development_transition_count": 0, "confirmation_transition_count": 0}}
