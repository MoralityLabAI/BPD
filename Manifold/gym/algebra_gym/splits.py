"""Auditable pair splits with reversal orbits kept inside a single partition."""
from __future__ import annotations

import hashlib
import json

import numpy as np

from .groups import FiniteGroup


PARTITIONS = ("train", "dev", "confirm")


def manifest_hash(manifest: dict) -> str:
    payload = {key: value for key, value in manifest.items() if key != "sha256"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _has_alphabet(group: FiniteGroup, ids: list[int], require_labels: bool = True) -> bool:
    if not ids:
        return False
    pairs = np.asarray(ids, dtype=np.int64)
    a, b = pairs // group.order, pairs % group.order
    return (len(np.unique(a)) == group.order and len(np.unique(b)) == group.order
            and (not require_labels or len(np.unique(group.table[a, b])) == group.order))


def make_split(group: FiniteGroup, seed: int = 20261203,
               fractions: tuple[float, float, float] = (.6, .2, .2)) -> dict:
    """Freeze unordered-pair orbits, retaining every input/output symbol per split.

    Deterministic rejection enforces symbol coverage. The attempt number is
    recorded, and no learner scores enter this procedure.
    """
    if len(fractions) != 3 or not all(np.isfinite(f) and f > 0 for f in fractions):
        raise ValueError("Three positive, finite split fractions are required.")
    if not np.isclose(sum(fractions), 1.0, atol=1e-12, rtol=0):
        raise ValueError("Split fractions must sum to one.")
    orbits = [(a, b) for a in range(group.order) for b in range(a, group.order)]
    counts = [int(len(orbits) * fractions[0]), int(len(orbits) * fractions[1])]
    counts.append(len(orbits) - sum(counts))
    if min(counts) < (group.order + 1) // 2:
        raise ValueError("Split is too small to contain every symbol.")
    rng = np.random.default_rng(seed)
    for attempt in range(10000):
        perm = rng.permutation(len(orbits))
        partitions, start = {}, 0
        for name, count in zip(PARTITIONS, counts):
            ids = []
            for index in perm[start:start + count]:
                a, b = orbits[int(index)]
                ids.append(a * group.order + b)
                if a != b:
                    ids.append(b * group.order + a)
            partitions[name] = sorted(ids)
            start += count
        if all(_has_alphabet(group, ids) for ids in partitions.values()):
            break
    else:
        raise ValueError("Unable to draw a split with complete symbol coverage.")
    manifest = {
        "schema_version": 1,
        "family": group.family,
        "parameter": group.parameter,
        "group": group.name,
        "order": group.order,
        "seed": int(seed),
        "fractions": [float(f) for f in fractions],
        "orbit_rule": "unordered_operand_pair",
        "coverage_rejection_attempt": attempt,
        "required_symbol_coverage": "both_operands_and_target_in_each_partition",
        "orbit_counts": dict(zip(PARTITIONS, counts)),
        **partitions,
    }
    manifest["sha256"] = manifest_hash(manifest)
    validate_split(group, manifest)
    return manifest


def validate_split(group: FiniteGroup, manifest: dict) -> dict:
    """Fail closed on corrupted, overlapping, incomplete, or mismatched splits."""
    if (manifest.get("family"), manifest.get("parameter"), manifest.get("order")) != (
            group.family, group.parameter, group.order):
        raise ValueError("Manifest does not describe the requested group.")
    if manifest.get("sha256") != manifest_hash(manifest):
        raise ValueError("Manifest SHA-256 mismatch.")
    owner = np.full(group.order ** 2, -1, dtype=np.int64)
    counts = {}
    for index, name in enumerate(PARTITIONS):
        ids = manifest.get(name)
        if not isinstance(ids, list) or any(type(v) is not int for v in ids):
            raise ValueError("Pair IDs must be a list of integers.")
        if len(set(ids)) != len(ids) or any(v < 0 or v >= len(owner) for v in ids):
            raise ValueError("Duplicate or invalid pair IDs.")
        if np.any(owner[ids] != -1):
            raise ValueError("Partitions overlap.")
        if not _has_alphabet(group, ids):
            raise ValueError(f"Incomplete alphabet or output coverage in {name}.")
        owner[ids] = index
        counts[name] = len(ids)
    if np.any(owner < 0):
        raise ValueError("Pair split does not cover the full Cayley table.")
    if not np.array_equal(owner.reshape(group.order, group.order),
                          owner.reshape(group.order, group.order).T):
        raise ValueError("Reversed pairs cross partitions.")
    return {"valid": True, "sha256": manifest["sha256"], "pair_counts": counts,
            "total_pairs": int(len(owner)), "reversal_orbits_disjoint": True,
            "complete_symbol_coverage": True}
