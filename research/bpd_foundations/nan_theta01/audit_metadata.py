"""Audit pinned Nanbeige tensor headers and exact Theta LAPE metadata keys."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import struct

LOCK = Path(__file__).with_name("nanbeige43_lock.json")
THETA_REVISION = "0c0c5ffcf657ee1239c92edbdcfc9d912e87f8b5"
LAPE_INDEX_SHA256 = "b654ac413a57ae8324119bc1677ed066efb83c6dc8bc9f43325d25a91784d535"


def read_json(path, sha256):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"Wrong SHA-256 for {path.name}")
    return json.loads(data)


def audit_header(path, record, expected_keys):
    with path.open("rb") as handle:
        prefix = handle.read(8)
        (length,) = struct.unpack("<Q", prefix)
        if length != record["header_json_bytes"]:
            raise ValueError("Unexpected safetensors header length")
        data = handle.read(length)
    if hashlib.sha256(prefix + data).hexdigest() != record["header_sha256"]:
        raise ValueError("Safetensors header SHA-256 mismatch")
    entries = json.loads(data)
    entries.pop("__metadata__", None)
    if set(entries) != expected_keys:
        raise ValueError("Safetensors header keys differ from the model index")
    offset = 0
    for key, spec in sorted(entries.items(), key=lambda item: item[1]["data_offsets"][0]):
        stop = offset + 2 * math.prod(spec["shape"])
        if spec["dtype"] != "BF16" or spec["data_offsets"] != [offset, stop]:
            raise ValueError(f"Unexpected dtype or offset for {key}")
        offset = stop
    if offset + len(prefix) + len(data) != record["bytes"]:
        raise ValueError("Safetensors offsets do not account for the published shard size")
    return entries, offset // 2


def match_lape(path, entries):
    # Same key convention as theta.lape.layer_string and PR #326 collect_pairs.py.
    canonical = {
        f"name: {key}, shape: {tuple(spec['shape'])}": key
        for key, spec in entries.items() if key.startswith("model.layers.") and len(spec["shape"]) == 2
    }
    index = read_json(path, LAPE_INDEX_SHA256)
    counts = Counter(key for key in index if key in canonical)
    matched = {}
    for row, key in enumerate(index):
        if counts[key] == 1:
            matched[canonical[key]] = row
    return {"theta_revision": THETA_REVISION, "lape_index_sha256": LAPE_INDEX_SHA256,
            "index_rows": len(index), "candidate_matrices": len(canonical), "exact_unique_matches": len(matched),
            "ambiguous_keys": sorted(canonical[key] for key, count in counts.items() if count > 1),
            "matched_rows": dict(sorted(matched.items()))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-index", required=True, type=Path)
    parser.add_argument("--shard-headers", required=True, type=Path, nargs=2, metavar=("SHARD1", "SHARD2"))
    parser.add_argument("--lape-index", type=Path)
    args = parser.parse_args()
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    index = read_json(args.model_index, lock["files"]["model.safetensors.index.json"]["sha256"])["weight_map"]
    if set(index.values()) != set(lock["weights"]):
        raise ValueError("Model index shard set differs from the pins")
    metadata, by_shard = {}, {}
    for name, path in zip(sorted(lock["weights"]), args.shard_headers, strict=True):
        record = lock["weights"][name]
        entries, count = audit_header(path, record, {key for key, shard in index.items() if shard == name})
        metadata.update(entries)
        by_shard[name] = {"tensor_count": len(entries), "parameter_count": count,
                          "header_sha256": record["header_sha256"]}
    total = sum(shard["parameter_count"] for shard in by_shard.values())
    if total != lock["parameter_count"]:
        raise ValueError("Tensor headers disagree with the parameter-count lock")
    receipt = {"model": lock["model"], "revision": lock["revision"], "parameter_count": total,
               "dtype": "BF16", "shards": by_shard}
    if args.lape_index:
        receipt["lape"] = match_lape(args.lape_index, metadata)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
