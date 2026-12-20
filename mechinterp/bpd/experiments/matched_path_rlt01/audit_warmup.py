"""Audit all fresh-panel hits and trace outcomes without loading model weights."""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from audit import as_rows, walk


def summarize(folder, out):
    if not __debug__:
        raise ValueError("assertions disabled")
    cases = json.loads((folder / "panels.json").read_text())
    rows = as_rows(folder / "scores.csv")
    seen = set()
    stats = defaultdict(dict)
    assert len(rows) == 336
    for row in rows:
        tag = tuple(row[k] for k in ("kind", "arm", "mode", "seed"))
        panel = row["panel"]
        assert (*tag, panel) not in seen and len(cases[panel]) == 96
        seen.add((*tag, panel))
        arms = (
            ("restore", "divert")
            if panel == "double"
            else ("graph", "causal", "nuisance")
        )
        gold = np.array([[walk(c, k)[-1] for k in arms] for c in cases[panel]])
        with np.load(
            folder / ("pred-" + "-".join(tag) + ".npz"), allow_pickle=False
        ) as archive:
            np.testing.assert_array_equal(archive[panel + "_gold"], gold)
            hit = (archive[panel + "_answers"] == gold).all(1)
            assert hit.sum() == int(row["passed"])
            if panel != "double":
                tr = archive[panel + "_traces"]
                rd = archive[panel + "_reads"]
                actual = [walk(c, "graph") for c in cases[panel]]
                assert int(row["trace"]) == sum(
                    hit[i] and list(tr[i, : len(t) - 1]) == t[1:]
                    for i, t in enumerate(actual)
                )
                assert int(row["read"]) == sum(
                    rd[i, c["boundary"] - 1] == actual[i][c["boundary"] - 1]
                    for i, c in enumerate(cases[panel])
                )
        stats[tag[:3]].setdefault(panel, []).append(int(row["passed"]))
    assert len(stats) == 14
    with out.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "kind",
                "arm",
                "mode",
                "same",
                "long",
                "double",
                "seeds_80_or_more",
                "long_by_seed",
            ]
        )
        for tag, p in sorted(stats.items()):
            assert all(len(v) == 8 for v in p.values())
            writer.writerow(
                [
                    *tag,
                    sum(p["same"]),
                    sum(p["long"]),
                    sum(p["double"]),
                    sum(x >= 80 for x in p["long"]),
                    " ".join(map(str, p["long"])),
                ]
            )
    print("Recounted all 336 secondary comparisons.")


if __name__ == "__main__":
    summarize(Path(sys.argv[1]), Path(sys.argv[2]))
