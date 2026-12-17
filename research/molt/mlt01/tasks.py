"""A finite one-bit unary task with a frozen prefix split and 20 continuations."""
from __future__ import annotations

import hashlib
import itertools
import json
import random
from pathlib import Path

import numpy as np

BOS, ZERO, ONE, IDENTITY, FLIP, RESET0, RESET1, READ = range(8)
SYMBOLS = "IXZO"
OP_IDS = dict(zip(SYMBOLS, [IDENTITY, FLIP, RESET0, RESET1]))
CONTINUATIONS = list(SYMBOLS) + ["".join(w) for w in itertools.product(SYMBOLS, repeat=2)]
SPLIT_ENCODING = "SHA256(UTF-8('MLT01/v1/' + five-letter word)), big-endian integer modulo 5"
SPLIT_SEED = 20261209


def transition(state: int, op: str) -> int:
    if op == "I":
        return state
    if op == "X":
        return 1 - state
    if op == "Z":
        return 0
    if op == "O":
        return 1
    raise ValueError(op)


def execute(initial: int, word: str) -> int:
    state = initial
    for op in word:
        state = transition(state, op)
    return state


def split_word(word: str) -> str:
    digest = hashlib.sha256(("MLT01/v1/" + word).encode()).digest()
    return "development" if int.from_bytes(digest, "big") % 5 == 0 else "training"


def prefix(initial: int, word: str) -> list[int]:
    return [BOS, ZERO + initial, *[OP_IDS[x] for x in word], READ]


def example(initial: int, word: str, continuation: str) -> tuple[list[int], list[int]]:
    tokens = prefix(initial, word) + [OP_IDS[x] for x in continuation] + [READ]
    labels = [-1, ZERO + initial]
    state = initial
    for op in word:
        state = transition(state, op)
        labels.append(ZERO + state)
    labels.append(ZERO + state)
    for op in continuation:
        state = transition(state, op)
        labels.append(ZERO + state)
    labels.append(ZERO + state)
    return tokens, labels


def dataset(n_pairs: int = 64) -> dict:
    all_words = ["".join(w) for w in itertools.product(SYMBOLS, repeat=5)]
    train = [w for w in all_words if split_word(w) == "training"]
    dev = [w for w in all_words if split_word(w) == "development"]
    pools = {s: [(b, w) for b in (0, 1) for w in dev if execute(b, w) == s]
             for s in (0, 1)}
    rng = random.Random(SPLIT_SEED)
    for pool in pools.values():
        rng.shuffle(pool)
    if n_pairs > min(map(len, pools.values())):
        raise ValueError("not enough distinct development prefixes")
    pairs = []
    for i in range(n_pairs):
        s = i % 2
        rb, rw = pools[s][i]
        db, dw = pools[1 - s][i]
        pairs.append({
            "pair_id": f"dev-{i:03d}",
            "recipient": {"initial": rb, "word": rw, "state": s,
                          "tokens": prefix(rb, rw)},
            "donor": {"initial": db, "word": dw, "state": 1 - s,
                      "tokens": prefix(db, dw)},
        })
    body = {
        "schema": "MLT01/task-roster/v1", "split_encoding": SPLIT_ENCODING,
        "split_seed": SPLIT_SEED, "vocabulary": {
            "BOS": BOS, "bit0": ZERO, "bit1": ONE, "I": IDENTITY,
            "X": FLIP, "Z": RESET0, "O": RESET1, "READ": READ},
        "prefix_operations": 5, "prefix_tokens": 8,
        "continuations": CONTINUATIONS,
        "training_words": train, "development_word_count": len(dev),
        "development_pairs": pairs,
    }
    body["content_sha256"] = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return body


def training_arrays(roster: dict) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for bit in (0, 1):
        for word in roster["training_words"]:
            for continuation in CONTINUATIONS:
                x, y = example(bit, word, continuation)
                xs.append(x + [READ] * (11 - len(x)))
                ys.append(y + [-1] * (11 - len(y)))
    return np.asarray(xs, dtype=np.int64), np.asarray(ys, dtype=np.int64)


def evaluation_arrays(roster: dict) -> dict[str, np.ndarray]:
    pairs = roster["development_pairs"]
    suffixes = [[*[OP_IDS[x] for x in w], READ] for w in CONTINUATIONS]
    return {
        "recipient": np.asarray([p["recipient"]["tokens"] for p in pairs]),
        "donor": np.asarray([p["donor"]["tokens"] for p in pairs]),
        "suffixes": np.asarray([x + [READ] * (3 - len(x)) for x in suffixes]),
        "read_positions": np.asarray([len(x) - 1 for x in suffixes]),
        "recipient_truth": np.asarray([[ZERO + execute(p["recipient"]["state"], w)
                                        for w in CONTINUATIONS] for p in pairs]),
        "donor_truth": np.asarray([[ZERO + execute(p["donor"]["state"], w)
                                    for w in CONTINUATIONS] for p in pairs]),
        "reset_mask": np.asarray(["Z" in w or "O" in w for w in CONTINUATIONS]),
    }


def write_roster(path: Path) -> dict:
    roster = dataset()
    encoded = json.dumps(roster, indent=2, sort_keys=True) + "\n"
    if path.exists() and path.read_text() != encoded:
        raise ValueError(f"existing frozen roster differs: {path}")
    path.write_text(encoded)
    return roster


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    roster = write_roster(args.out)
    print(json.dumps({"sha256": roster["content_sha256"],
                      "training_words": len(roster["training_words"]),
                      "development_words": roster["development_word_count"],
                      "development_pairs": len(roster["development_pairs"])}))
