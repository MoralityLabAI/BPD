"""Cross topology with code similarity for the frozen readers."""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from keys import WIDTH, matched, read
from score import JOBS, SEEDS, TESTS, csv_write, metrics, model, predict


def center(x):
    return F.normalize(x - x.mean(2, keepdim=True), dim=-1) * WIDTH**0.5


@torch.inference_mode()
def run(root, models, out):
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=False)
    records = []
    for name in ("long", "dense"):
        cases = read(root / "bank", name)
        for shared in (False, True):
            (q, k, g, s), y, slots = matched(cases, TESTS[name], shared)
            y = y.numpy().reshape(len(cases), 3, 6, 8)
            for norm in (False, True):
                x, z = (center(q), center(k)) if norm else (q, k)
                for a, m in JOBS:
                    for seed in SEEDS:
                        net = model(models, a, m, seed, 320)
                        logits = net.scores(x, z)
                        pred = predict(net, (x, z, g, s)).reshape(y.shape)
                        counts, _ = metrics(cases, pred, y)
                        p = (
                            logits.softmax(-1)
                            .gather(-1, slots[..., None])
                            .mean()
                            .item()
                        )
                        records.append(
                            {
                                "panel": name,
                                "shared": int(shared),
                                "center": int(norm),
                                "arm": a,
                                "mode": m,
                                "seed": seed,
                                "confidence": p,
                                "accuracy": float(
                                    (logits.argmax(-1) == slots).float().mean()
                                ),
                                **counts,
                            }
                        )
                        if not norm and shared == (name == "dense"):
                            with np.load(
                                models.parent / "results" / f"{a}-{m}-{seed}.npz",
                                allow_pickle=False,
                            ) as archive:
                                np.testing.assert_array_equal(
                                    pred, archive[f"{name}_320"]
                                )
    csv_write(out / "diagnostic.csv", records)


if __name__ == "__main__":
    run(*(Path(p) for p in sys.argv[1:]))
