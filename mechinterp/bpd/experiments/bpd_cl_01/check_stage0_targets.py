"""Check frozen world targets without importing the corpus generator or parser."""

import argparse
import hashlib
import json
import subprocess
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

ROOTS = "1e475e737972ed33e6ca61462aacb6e0ad8720d9a78fb27cc93fe0c5a3e6a29a"
PROOFS = "cdc3ef44dc1978cd712c700f5462e28bb0260733ee30336d31ab69cd3f8302c0"
LEAN = "Lean (version 4.19.0, x86_64-w64-windows-gnu, commit 6caaee842e94, Release)"


def targets(family, world):
    if family == "boolean_world_repair":
        bits, edits, fault, left, right = world
        state = sum(bit << (7 - i) for i, bit in enumerate(bits))
        for i in (*edits, fault):
            state ^= 1 << (7 - i)
        before_swap = (state >> (7 - left)) & 1
        unequal = before_swap ^ ((state >> (7 - right)) & 1)
        swapped = state ^ (unequal << (7 - left)) ^ (unequal << (7 - right))
        return before_swap, swapped ^ (1 << (7 - fault))
    if family == "pointer_chase":
        successor, start, hops = world
        permutation = list(range(len(successor)))
        for _ in range(hops - 1):
            permutation = [successor[dest] for dest in permutation]
        return permutation[start], successor[permutation[start]]
    if family == "multihop":
        keys, bins, query = world
        [(room, answer)] = [
            (room, value)
            for key, room in keys
            for found, value in bins
            if key == query and found == room
        ]
        return room, answer
    if family == "nullspace":
        a, b, x, y, steps = world
        for _ in range(steps):
            x, y = x + b, y - a
        return a * x + b * y, a * (x + 1) + b * y
    if family == "arithmetic":
        a, b, subtract, add = world
        middle = sum(a for _ in range(b)) - subtract
        return middle, middle + add
    if family == "lean":
        a, b, c = world
        return sum([a, b]), sum([a, b, c])
    raise ValueError(f"Unknown family {family}")


def check(archive_path, lean_path):
    with zipfile.ZipFile(archive_path) as archive:
        roots = archive.read("roots.jsonl")
        proofs = archive.read("proofs.lean")
    if (
        hashlib.sha256(roots).hexdigest() != ROOTS
        or hashlib.sha256(proofs).hexdigest() != PROOFS
    ):
        raise ValueError("Original roots or formal proofs differ")
    counts = Counter()
    for line in roots.splitlines():
        row = json.loads(line)
        family = row["task_family"]
        observed = targets(family, row["world"])
        if observed != (
            row["verified_intermediate_target"],
            row["verified_final_target"],
        ):
            raise ValueError(f"Independent target differs for {row['root_id']}")
        counts[family] += 1
        if (
            family == "lean"
            and b"theorem root_" + row["root_id"].encode() + b" :" not in proofs
        ):
            raise ValueError("Missing per-world theorem")
    if counts != dict.fromkeys(
        [
            "arithmetic",
            "boolean_world_repair",
            "lean",
            "multihop",
            "nullspace",
            "pointer_chase",
        ],
        128,
    ):
        raise ValueError("Missing or extra worlds")
    version = subprocess.check_output([lean_path, "--version"], text=True).strip()
    if version != LEAN:
        raise ValueError(f"Original Lean toolchain required; received {version}")
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "proofs.lean"
        source.write_bytes(proofs)
        subprocess.run([lean_path, str(source)], check=True)
    return {
        "independently_matched_intermediate_and_final": dict(sorted(counts.items())),
        "original_roots_sha256": ROOTS,
        "original_lean_theorems": counts["lean"],
        "original_lean_source_sha256": PROOFS,
        "lean_exit_code": 0,
        "lean_version": version,
        "target_checker_sha256": hashlib.sha256(
            Path(__file__).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, required=True)
    cli.add_argument("--lean", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    data = json.dumps(check(args.archive, args.lean), indent=2) + "\n"
    args.output.write_bytes(data.encode("utf-8"))
