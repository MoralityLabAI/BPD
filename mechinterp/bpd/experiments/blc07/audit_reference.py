"""Compare the CPU replay with the checked-in BLC-07 structural receipts."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import runner


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("replay", type=Path)
    args = p.parse_args()
    receipts = Path(__file__).with_name("receipts")
    runs = {}
    seen = set()
    for directory, manifest in (
        ("reference", "depth_reference_manifest.json"),
        ("same_depth", "same_depth_reference_manifest.json"),
        ("train", "train_manifest.json"),
    ):
        out = args.replay / directory
        old = json.loads((receipts / manifest).read_bytes())
        actual_bytes = (out / "manifest.json").read_bytes()
        actual = json.loads(actual_bytes)
        for name, digest in actual["files"].items():
            assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest
        changed = [k for k in old["files"] if old["files"][k] != actual["files"][k]]
        allowed = ["receipts.jsonl"] if directory != "train" else []
        assert set(changed) <= set(allowed)
        assert {k: v for k, v in old.items() if k != "files"} == {
            k: v for k, v in actual.items() if k != "files"
        }
        cases = [
            json.loads(line) for line in (out / "cases.jsonl").read_text().splitlines()
        ]
        graphs = {
            runner.gym.graph_hash(c[k])
            for c in cases
            for k in ("graph", "causal", "nuisance")
        }
        assert len(graphs) == actual["graph_hashes"] == 3 * len(cases)
        assert not (graphs & seen)
        seen.update(graphs)
        expected = {row["id"]: row for row in runner.requests(cases)}
        assert len(expected) == actual["requests"]
        if directory == "train":
            observed = set()
            for line in (out / "sft.jsonl").read_text().splitlines():
                sft = json.loads(line)
                q = expected[sft["id"]]
                assert q["id"] not in observed and sft["split"] == "train"
                observed.add(q["id"])
                assert sft["messages"][0]["content"] == runner.prompt(q["task"])
                assert runner.reference(q["task"]) == runner.parse(
                    sft["messages"][1]["content"], q["expected"]
                )
            assert observed == expected.keys()
        else:
            observed = Counter()
            for line in (out / "receipts.jsonl").read_text().splitlines():
                r = json.loads(line)
                q = expected[r["id"]]
                assert r["status"] == "ok" and r["output"] == q[
                    "expected"
                ] == runner.reference(q["task"])
                observed[r["id"]] += 1
            assert observed == Counter({key: 1 for key in expected})
        runs[directory] = {
            "requests": actual["requests"],
            "graph_hashes": actual["graph_hashes"],
            "manifest_sha256": hashlib.sha256(actual_bytes).hexdigest(),
            "changed_file_hashes": changed,
        }
    print(json.dumps({"runs": runs, "cross_split_graph_overlap": 0}, indent=2))


if __name__ == "__main__":
    main()
