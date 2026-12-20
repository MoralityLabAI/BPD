"""Fixed-time comparisons on matched key swaps and two physical encodings."""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from fit import JOBS, SEEDS, STOPS, Reader
from keys import layout, matched, read, reorder

# isort: split
from branch_gym import canonical, digest
from transfer import comparison, csv_write, exam, metrics

TESTS = {"same": 812437, "long": 823741, "dense": 853773, "rekey": 882011}


def tests(root):
    out = {}
    for name, seed in TESTS.items():
        cases = read(root / "bank", "long" if name == "rekey" else name)
        data, y, slots = matched(cases, seed, name == "dense")
        out[name] = (cases, data, y.numpy().reshape(len(cases), 3, -1, 8), slots)
    return out


def grader(root):
    g, s, targets, truth = exam(root)
    q, p = layout(72, 3, torch.Generator().manual_seed(489437))
    q, p = (v.repeat_interleave(4, 0) for v in (q, p))
    return (q, reorder(q, p), reorder(g, p), s), targets, truth


def model(folder, arm, mode, seed, step):
    tag = f"{arm}-{mode}-{seed}"
    path = folder / f"{tag}-{step}.npz"
    if (
        digest(path)
        != json.loads((folder / (tag + ".json")).read_text())["snapshots"][str(step)]
    ):
        raise ValueError("checkpoint")
    net = Reader(mode, arm == "position").eval()
    with np.load(path, allow_pickle=False) as arrays:
        net.load_state_dict(
            {k: torch.from_numpy(v) for k, v in arrays.items()}, strict=True
        )
    return net


def predict(net, inputs):
    logits = net(*inputs)
    if not torch.isfinite(logits).all():
        raise ValueError("nonfinite readout")
    return (logits >= 0).numpy()


@torch.inference_mode()
def evaluate(root, models, out):
    torch.set_num_threads(1)
    test = tests(root)
    eg, target, truth = grader(root)
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    totals = defaultdict(Counter)
    primary = defaultdict(list)
    for arm, mode in JOBS:
        for seed in SEEDS:
            tag = f"{arm}-{mode}-{seed}"
            arrays = {}
            for step in STOPS:
                net = model(models, arm, mode, seed, step)
                for panel, (cases, data, y, slots) in test.items():
                    if panel != "long" and step != 320:
                        continue
                    prefix = f"{panel}_{step}"
                    addr = net.scores(*data[:2]).argmax(-1)
                    arrays[prefix + "_slot"] = addr.numpy().astype(np.uint8)
                    pred = predict(net, data).reshape(y.shape)
                    arrays[prefix] = pred
                    counts, events = metrics(cases, pred, y)
                    counts.update(read=int((addr == slots).sum()), reads=slots.numel())
                    if arm == "position" and (
                        counts["complete"] or counts["questions"] != 2 * len(cases)
                    ):
                        raise ValueError("position leak")
                    if panel == "long" and step == 160 and mode == "rlt":
                        primary[arm].append(events.astype(int))
                    if panel == "long" and step == 320:
                        a = predict(net, eg)
                        arrays["exam"] = a
                        hit = a[np.arange(len(a)), -1, target] == truth
                        counts.update(
                            exam=int(hit.reshape(-1, 4).all(1).sum()), exam_n=72
                        )
                    if panel == "rekey":
                        same = arrays["long_320"] == pred
                        counts.update(
                            invariant=int(same.all((1, 2, 3)).sum()),
                            joint=int(
                                (
                                    events
                                    & (arrays["long_320"][:, :, -1] == y[:, :, -1]).all(
                                        (1, 2)
                                    )
                                ).sum()
                            ),
                        )
                    rows.append(
                        {
                            "arm": arm,
                            "mode": mode,
                            "seed": seed,
                            "step": step,
                            "panel": panel,
                            **counts,
                        }
                    )
                    totals[arm, mode, step, panel].update(counts)
            with (out / (tag + ".npz")).open("xb") as f:
                np.savez_compressed(f, **arrays)
    for line in rows:
        for k in ("exam", "exam_n", "invariant", "joint"):
            line.setdefault(k, "")
    csv_write(out / "seeds.csv", rows)
    summary = []
    for (arm, mode, t, name), counts in totals.items():
        row = {"arm": arm, "mode": mode, "step": t, "panel": name, **counts}
        for k in ("exam", "exam_n", "invariant", "joint"):
            row.setdefault(k, "")
        summary.append(row)
    csv_write(out / "scores.csv", summary)
    comparison(test["long"][0], {k: np.stack(v) for k, v in primary.items()}, out)
    for name in ("input", "shuffle"):
        file = out / (name + "-pilot.json")
        spec = json.loads(file.read_text())
        spec["experiment_id"] = "random-key-03-step160-patch-minus-" + name
        file.write_text(canonical(spec) + "\n")


if __name__ == "__main__":
    evaluate(*(Path(p) for p in sys.argv[1:]))
