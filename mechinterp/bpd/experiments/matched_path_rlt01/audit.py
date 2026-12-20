"""Recount paired decisions independently from archived NumPy predictions."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def as_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def walk(c, field):
    seq = [c["start"]]
    for mapping in c[field]:
        seq.append(mapping[seq[-1]])
    return seq


def verify(data, result):
    if not __debug__:
        raise RuntimeError("enable assertions")
    panels = {
        p: json.loads((data / "bank" / (p + ".json")).read_text())
        for p in ("same", "native", "long", "double")
    }
    scores = as_rows(result / "seeds.csv")
    assert len(scores) == 768
    totals = defaultdict(Counter)
    seen = set()
    for r in scores:
        tag = (r["arm"], r["mode"], r["seed"])
        panel = r["panel"]
        assert (*tag, panel) not in seen
        seen.add((*tag, panel))
        path = result / ("-".join(tag) + ".npz")
        assert r["predictions"] == digest(path)
        cases = panels[panel]
        with np.load(path, allow_pickle=False) as store:
            ans = store[panel + "_answers"]
            fields = (
                ("restore", "divert")
                if panel == "double"
                else ("graph", "causal", "nuisance")
            )
            truth = np.array([[walk(c, k)[-1] for k in fields] for c in cases])
            np.testing.assert_array_equal(truth, store[panel + "_gold"])
            correct = ans == truth
            a, b = correct[:, 0], correct[:, 1]
            d = {"n": len(cases), "exact": a.sum()}
            if panel == "double":
                d.update(both=(a & b).sum(), diverted=b.sum())
            else:
                n = correct[:, 2]
                trace = store[panel + "_traces"]
                reads = store[panel + "_reads"]
                seq = [walk(c, "graph") for c in cases]
                same = np.array(
                    [
                        list(row[: len(t) - 1]) == t[1:]
                        for row, t in zip(trace, seq, strict=True)
                    ]
                )
                hits = sum(
                    sum(i == j for i, j in zip(row, t[1:]))
                    for row, t in zip(trace, seq, strict=True)
                )
                choices = sum(
                    reads[i, c["boundary"] - 1] == seq[i][c["boundary"] - 1]
                    for i, c in enumerate(cases)
                )
                complete = a & b & n
                binary = sum(
                    int((row[j] == gold[k]) == (j == k))
                    for row, gold in zip(ans, truth, strict=True)
                    for j in range(2)
                    for k in range(2)
                )
                d.update(
                    trace_exact=same.sum(),
                    trace_steps=hits,
                    trace_total=sum(len(t) - 1 for t in seq),
                    causal_both=(a & b).sum(),
                    nuisance_both=(a & n).sum(),
                    causal_change=(ans[:, 0] != ans[:, 1]).sum(),
                    nuisance_change=(ans[:, 0] != ans[:, 2]).sum(),
                    read_correct=choices,
                    patch_exact=(store[panel + "_patched"] == truth[:, 1]).sum(),
                    corruption=(a & ~b).sum() + (a & ~n).sum(),
                    recovery=(~a & b).sum() + (~a & n).sum(),
                    complete=complete.sum(),
                    binary_correct=binary,
                    binary_n=4 * len(cases),
                    all_with_trace=(complete & same).sum(),
                )
                if panel == "same":

                    def normalized(x):
                        return x / np.maximum(
                            np.linalg.norm(x, axis=1, keepdims=True), 1e-5
                        )

                    cos = (
                        normalized(store["same_student_delta"])
                        * normalized(store["same_teacher_delta"])
                    ).sum()
                    assert abs(float(r["response_cosine_sum"]) - cos) < 1e-4
            assert all(int(r[k]) == v for k, v in d.items()), (tag, panel, d)
            totals[r["arm"], r["mode"], panel].update(d)
    aggregate = as_rows(result / "scores.csv")
    assert len(aggregate) == len(totals) == 96
    for r in aggregate:
        tally = totals.pop((r["arm"], r["mode"], r["panel"]))
        assert all(int(r[k]) == v for k, v in tally.items())
    assert not totals
    print("Recomputed 768 model-panel records and 96 aggregates across 192 students.")


if __name__ == "__main__":
    verify(Path(sys.argv[1]), Path(sys.argv[2]))
