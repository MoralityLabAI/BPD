"""Measure full-vocabulary changes on the tournament's paired native SQUID captures."""

import argparse
import collections
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
PREVIOUS = PROJECT.parents[1] / "2026-12-04" / "deadline-saturday-dec-5-7-59"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_reader(path):
    spec = importlib.util.spec_from_file_location("lens_trace", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def probabilities(path, reader, roots, token_ids, recorded):
    with path.open("rb") as stream:
        if stream.read(len(reader.MAGIC)) != reader.MAGIC:
            raise ValueError(f"Invalid SQUID trace header in {path}")
        result = {}
        for seq, (root, ids) in enumerate(zip(roots, token_ids, strict=True), start=1):
            record = reader.read_record(stream, ids)
            expected = recorded[root]
            assert record["sequence"] == seq and record["token"] == expected["token"]
            assert record["payload_sha256"] == expected["native_payload_sha256"]
            assert record["prompt_ids_sha256"] == expected["input_ids_sha256"]
            end = stream.tell()
            stream.seek(record["payload_offset"] + reader.VECTOR_BYTES)
            logits = np.frombuffer(stream.read(4 * reader.VOCAB), dtype="<f4").astype(np.float64)
            assert stream.tell() == end and np.isfinite(logits).all()
            logprobs = logits - np.logaddexp.reduce(logits)
            probs = np.exp(logprobs)
            assert math.isclose(probs.sum(), 1.0, abs_tol=1e-10)
            assert math.isclose(logprobs[record["token"]], expected["top_token_logprob"], abs_tol=1e-9)
            result[root] = (probs, logprobs)
        if stream.read(1):
            raise ValueError(f"Unexpected trailing bytes in {path}")
    return result


def distribution_shift(dense, edited):
    p, log_p = dense
    q, log_q = edited
    log_mid = np.logaddexp(log_p, log_q) - math.log(2)
    js = 0.5 * (np.sum(p * (log_p - log_mid)) + np.sum(q * (log_q - log_mid)))
    tv = 0.5 * np.abs(p - q).sum()
    assert -1e-12 <= js <= math.log(2) + 1e-12 and 0 <= tv <= 1 + 1e-12
    return {"js_nats": max(float(js), 0.0), "total_variation": float(tv)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reader", type=Path, default=PREVIOUS / "outputs/SQUID/tools/lens_trace.py")
    args = parser.parse_args()
    reader = load_reader(args.reader)
    native_dir = PROJECT / "work/squid-nvfp4"
    raw_dir = PROJECT / "work/gpu-contenders"
    tournament = PROJECT / "outputs/tournament"
    summary = json.loads((tournament / "gpu/summary.json").read_bytes())
    records = collections.defaultdict(dict)
    for line in (tournament / "gpu/paired.jsonl").read_text().splitlines():
        row = json.loads(line)
        assert row["root"] not in records[row["arm"]]
        records[row["arm"]][row["root"]] = row
    assert records.keys() == summary["arm_stats"].keys()
    roots = json.loads((native_dir / "run.json").read_bytes())["roots"]
    tokens = native_dir / "tokens"
    assert sha256(tokens) == summary["tokens_sha256"]
    token_ids = [list(map(int, line.split(","))) for line in tokens.read_text().splitlines()]
    dense_path = native_dir / "activations.lens"
    dense = probabilities(dense_path, reader, roots, token_ids, records["dense"])
    assert sha256(dense_path) == summary["arm_stats"]["dense"]["trace_sha256"]
    arms = {}
    for name, receipt in summary["arm_stats"].items():
        if name == "dense":
            continue
        trace = raw_dir / f"{name}.lens"
        assert sha256(trace) == receipt["trace_sha256"]
        edited = probabilities(trace, reader, roots, token_ids, records[name])
        paired = {root: distribution_shift(dense[root], edited[root]) for root in roots}
        arms[name] = {
            "trace_sha256": receipt["trace_sha256"],
            "roots": paired,
            "mean_js_nats": float(np.mean([v["js_nats"] for v in paired.values()])),
            "mean_total_variation": float(np.mean([v["total_variation"] for v in paired.values()])),
        }
    result = {
        "endpoint": "Jensen–Shannon divergence in nats and total variation from the clean, dense next-token distribution",
        "population": "Eight paired development prompts, each given equal weight",
        "vocabulary_size": reader.VOCAB,
        "tokens_sha256": summary["tokens_sha256"],
        "dense_trace_sha256": summary["arm_stats"]["dense"]["trace_sha256"],
        "reader_sha256": sha256(args.reader),
        "arms": arms,
    }
    output = json.dumps(result, indent=2, allow_nan=False) + "\n"
    (tournament / "gpu-distributions.json").write_bytes(output.encode("utf-8"))
    print(f"Verified {len(roots)} distributions per arm for {len(arms)} arms against dense.")


if __name__ == "__main__":
    main()
