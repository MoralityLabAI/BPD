"""CAPSPIKE-01 calibrated curricula with exact exhaustive oracles and factorized transfer ablations."""
import hashlib
import json
import random

import gym


class _Curriculum:
    """Deterministic finite recurrence-repair task family with exact exhaustive oracle."""

    def __init__(self, name, splits, spec_fn):
        self.name = name
        self.SPLITS = dict(splits)
        self._spec_fn = spec_fn

    def make_task(self, split, index):
        if split not in self.SPLITS or not 0 <= index < self.SPLITS[split]:
            raise ValueError(f"unregistered root: {self.name}/{split}/{index}")
        root = f"capspike01-{self.name}/{split}/{index}"
        rng = random.Random(int(hashlib.sha256(root.encode()).hexdigest(), 16))
        for _ in range(2000):
            n, p, steps, fmt = self._spec_fn(split, rng)
            base = [rng.randrange(p) for _ in range(n)]
            donor = [(x + rng.randrange(1, p)) % p for x in base]
            task = {
                "p": p,
                "steps": steps,
                "base": base,
                "donor": donor,
                "A": [[rng.randrange(p) for _ in range(n)] for _ in range(n)],
                "bias": [rng.randrange(p) for _ in range(n)],
                "readout": [rng.randrange(p) for _ in range(n)],
            }
            mask = "".join(rng.choice("01") for _ in range(n))
            if "1" not in mask:
                continue
            task["target"] = gym.trace(task, mask)
            best = gym.oracle(task)
            if len(best) == 1 and "1" in best[0]:
                return {
                    "root": root,
                    "split": split,
                    "format": fmt,
                    "task_sha256": gym.digest(task),
                    "task": task,
                }
        raise RuntimeError(f"generator exhausted for {root}")

    def prompt(self, record):
        t = record["task"]
        spec = (
            "Choose a binary mask of length n: 1 takes that coordinate from donor, 0 keeps base. "
            "Starting from the resulting x, repeat x = A*x + bias (mod p), then output readout*x (mod p), "
            "for the specified steps. Match the target trace exactly with the fewest 1s. "
            "The optimum is unique. End with a line Answer: followed by only the mask, preserving leading zeros."
        )
        fmt = record.get("format", "kv_rev" if record["split"] == "transfer" else "json")
        if fmt == "kv_rev":
            data = "\n".join(f"{k}: {json.dumps(v)}" for k, v in reversed(list(t.items())))
        else:
            data = json.dumps(t, sort_keys=True, separators=(",", ":"))
        return spec + "\n" + data

    def grade(self, record, answer, completed=True):
        return gym.grade(record, answer, completed)

    def distill_record(self, record, answer, teacher, completed=True):
        if record["split"] != "train" or not self.grade(record, answer, completed):
            return None
        return {
            "schema": f"capspike01-{self.name}-sft-v1",
            "root": record["root"],
            "task_sha256": record["task_sha256"],
            "teacher": teacher,
            "messages": [
                {"role": "user", "content": self.prompt(record)},
                {"role": "assistant", "content": "Answer: " + gym.oracle(record["task"])[0]},
            ],
        }


def _v2_spec(split, rng):
    """Calibrated curriculum v2:
    - train/dev: n in {3, 4}, p in {3, 5}, steps=2 (compact JSON)
    - transfer: n=5, p=7, steps=2 (reversed key-value lines)
    - transfer_fmt: n in {3, 4}, p in {3, 5}, steps=2 (reversed key-value lines only)
    - transfer_mod: n in {3, 4}, p=7, steps=2 (compact JSON, unseen modulus only)
    - transfer_dim: n=5, p in {3, 5}, steps=2 (compact JSON, unseen dimension only)
    - transfer_steps: n in {3, 4}, p in {3, 5}, steps=3 (compact JSON, unseen horizon only)
    """
    if split in ("train", "dev"):
        return rng.choice([3, 4]), rng.choice([3, 5]), 2, "json"
    if split == "transfer":
        return 5, 7, 2, "kv_rev"
    if split == "transfer_fmt":
        return rng.choice([3, 4]), rng.choice([3, 5]), 2, "kv_rev"
    if split == "transfer_mod":
        return rng.choice([3, 4]), 7, 2, "json"
    if split == "transfer_dim":
        return 5, rng.choice([3, 5]), 2, "json"
    if split == "transfer_steps":
        return rng.choice([3, 4]), rng.choice([3, 5]), 3, "json"
    raise ValueError(f"unknown split {split}")


def _v2_medium_spec(split, rng):
    """Medium difficulty curriculum v2m:
    - train/dev: n=4, p in {5, 7}, steps=2 (compact JSON)
    - transfer: n=5, p=11, steps=2 (reversed key-value lines)
    - transfer_steps: n=4, p in {5, 7}, steps=3 (compact JSON -> bridges to v1!)
    """
    if split in ("train", "dev"):
        return 4, rng.choice([5, 7]), 2, "json"
    if split == "transfer":
        return 5, 11, 2, "kv_rev"
    if split == "transfer_steps":
        return 4, rng.choice([5, 7]), 3, "json"
    raise ValueError(f"unknown split {split}")


CURRICULA = {
    "v2": _Curriculum(
        "v2",
        {
            "train": 960,
            "dev": 96,
            "transfer": 96,
            "transfer_fmt": 48,
            "transfer_mod": 48,
            "transfer_dim": 48,
            "transfer_steps": 48,
        },
        _v2_spec,
    ),
    "v2m": _Curriculum(
        "v2m",
        {"train": 960, "dev": 96, "transfer": 96, "transfer_steps": 48},
        _v2_medium_spec,
    ),
}


def get_curriculum(name):
    if name == "v1":
        return gym
    if name not in CURRICULA:
        raise ValueError(f"unknown curriculum {name!r}; expected one of v1, {', '.join(sorted(CURRICULA))}")
    return CURRICULA[name]
