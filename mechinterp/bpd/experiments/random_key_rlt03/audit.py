"""Recompute predictions with NumPy and check the physical problem directly."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

from score import JOBS, SEEDS, STOPS, grader, tests

RATES = {"rlt": [1 / 3, 1 / 2, 1], "direct": [1, 1, 1], "damped": [5 / 12, 5 / 12, 1]}


def reach(inputs):
    q, k, values, start = inputs
    addr = (q @ k.swapaxes(-1, -2)).argmax(-1)
    state = np.eye(8, dtype=bool)[start]
    path = []
    for t in range(values.shape[1]):
        layer = np.take_along_axis(values[:, t], addr[:, t, :, None], axis=1)
        state = (state[:, :, None] * layer).any(1)
        path.append(state)
    return np.stack(path, 1)


def forward(w, m, position, inputs):
    q, k, g, s = inputs
    score = (q @ w["match"]) @ k.swapaxes(-1, -2) / np.float32(24**0.5)
    if position:
        score.fill(0)
    score += w["bias"]
    h = np.zeros_like(g)
    for r in RATES[m]:
        logits = score + 0.25 * (h @ score)
        p = np.exp(logits - logits.max(-1, keepdims=True))
        h += r * ((p / p.sum(-1, keepdims=True)) @ g - h)
    state = np.eye(8, dtype=np.float32)[s]
    answers = []
    for u in h.transpose(1, 0, 2, 3):
        mass = (state[:, None, :] @ u)[:, 0]
        x = mass[..., None] * w["decoder.0.weight"][:, 0] + w["decoder.0.bias"]
        z = (x / (1 + np.exp(-x))) @ w["decoder.2.weight"][0] + w["decoder.2.bias"][0]
        state = 1 / (1 + np.exp(-z))
        answers.append(z >= 0)
    return np.stack(answers, 1), score.argmax(-1)


def audit(root):
    torch.set_num_threads(1)
    bank = {}
    for name, (_, inputs, y, _) in tests(root).items():
        x = tuple(t.numpy() for t in inputs)
        np.testing.assert_array_equal(reach(x).reshape(y.shape), y)
        bank[name] = (x, y)
    eg, _, _ = grader(root)
    exam = tuple(t.numpy() for t in eg)
    with (root / "results/seeds.csv").open() as f:
        rows = {
            (r["arm"], r["mode"], int(r["seed"]), int(r["step"]), r["panel"]): r
            for r in csv.DictReader(f)
        }
    total = bad = addr_errors = slots = 0
    for a, m in JOBS:
        for seed in SEEDS:
            tag = f"{a}-{m}-{seed}"
            with np.load(root / "results" / (tag + ".npz"), allow_pickle=False) as ar:
                saved = dict(ar)
            for step in STOPS:
                with np.load(
                    root / "models" / f"{tag}-{step}.npz", allow_pickle=False
                ) as ar:
                    w = dict(ar)
                for name, (x, y) in bank.items():
                    if name != "long" and step != 320:
                        continue
                    label = f"{name}_{step}"
                    pred, addr = forward(w, m, a == "position", x)
                    ref = saved[label]
                    bad += int((pred.reshape(y.shape) != ref).sum())
                    addr_errors += int((addr != saved[label + "_slot"]).sum())
                    slots += addr.size
                    total += pred.size
                    r = rows.pop((a, m, seed, step, name))
                    if (
                        int(r["complete"])
                        != (ref[:, :, -1] == y[:, :, -1]).all((1, 2)).sum()
                        or int(r["trace"]) != (ref == y).all((1, 2, 3)).sum()
                    ):
                        raise ValueError(tag)
            pred, _ = forward(w, m, a == "position", exam)
            bad += int((pred != saved["exam"]).sum())
            total += pred.size
    print(
        json.dumps(
            {
                "membership": total,
                "mismatched": bad,
                "addresses": slots,
                "address_mismatches": addr_errors,
            }
        )
    )
    if bad or addr_errors or rows:
        raise ValueError("disagreement")


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
