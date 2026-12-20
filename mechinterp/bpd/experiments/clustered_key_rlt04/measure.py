"""Score 10 prespecified settings and save paired forecasts and decisions."""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from cluster import ARMS, RANGES, base, gym, layout, panel, reorder
from regulate import SEEDS, read

# isort: split
from transfer import comparison, csv_write, exam, metrics

MODES = (
    "adaptive",
    "scalar",
    "one",
    "four",
    "sixteen",
    "center",
    "mean",
    "roll1",
    "roll5",
    "hard",
)


def center(x):
    return F.normalize(x - x.mean(2, keepdim=True), dim=-1) * 24**0.5


def trials(net, inputs, fit):
    q, k, g, s = inputs
    score = net.scores(q, k)
    options = {
        "adaptive": torch.tensor(fit["adaptive"]),
        "scalar": torch.tensor(fit["scalar"]),
        "one": 1.0,
        "four": 4.0,
        "sixteen": 16.0,
        "center": 1.0,
        "mean": fit["mean"],
        "hard": "hard",
    }
    observed = []
    for mode in MODES:
        current = net.scores(center(q), center(k)) if mode == "center" else score
        if mode.startswith("roll"):
            # Reassign the realized adaptive gains, including those from later visits.
            ctrl = [b.roll(int(mode[-1]), dims=2) for b in observed]
        else:
            ctrl = options[mode]
        z, bs, logits, prob = read(net, current, g, s, ctrl, True)
        if mode == "adaptive":
            observed = bs
        if not torch.isfinite(z).all():
            raise ValueError("nonfinite predictions")
        yield mode, (z >= 0).numpy(), bs, logits, prob


def details(bs, logits, prob, slots):
    row = {}
    for j, label in ((0, "first"), (-1, "last")):
        row[label + "_hit"] = int((logits[j].argmax(-1) == slots).sum())
        row[label + "_mass"] = (
            prob[j].gather(-1, slots[..., None]).double().mean().item()
        )
        v = bs[j]
        if isinstance(v, torch.Tensor):
            row[label + "_beta"] = v.double().mean().item()
            row[label + "_sd"] = v.double().std(unbiased=False).item()
        elif isinstance(v, str):
            row[label + "_beta"] = row[label + "_sd"] = ""
        else:
            row[label + "_beta"], row[label + "_sd"] = v, 0.0
    return row


def grader(root):
    g, s, target, truth = exam(root)
    q, p = layout(72, 3, torch.Generator().manual_seed(930041), "shift")
    q, p = (v.repeat_interleave(4, 0) for v in (q, p))
    return (q, reorder(q, p), reorder(g, p), s), target, truth


def contrasts(cases, events, out):
    # Reuse the validated sign, bootstrap and unit accounting from study 02.
    names = {"input": "scalar", "shuffle": "roll"}
    mapping = {
        "patch": "adaptive",
        "input": "scalar",
        "shuffle1": "roll1",
        "shuffle2": "roll5",
    }
    comparison(cases, {a: np.stack(events[b]) for a, b in mapping.items()}, out)
    effects = json.loads((out / "effects.json").read_text())
    (out / "effects.json").write_text(
        gym.canonical({names[k]: v for k, v in effects.items()}) + "\n"
    )
    for k, tag in names.items():
        f = out / (k + "-pilot.json")
        x = json.loads(f.read_text())
        x["experiment_id"] = "clustered-04-patch-adaptive-vs-" + tag
        f.rename(out / (tag + "-pilot.json"))
        (out / (tag + "-pilot.json")).write_text(gym.canonical(x) + "\n")


@torch.inference_mode()
def score(root, controls, out):
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=False)
    panels = {r: panel(root, "long", r) for r in RANGES}
    panels["dense"] = panel(root, "dense", "shift")
    eg, target, truth = grader(root)
    rows = []
    totals = defaultdict(Counter)
    events = defaultdict(list)
    exams = []
    for arm in ARMS:
        for seed in SEEDS:
            net = base(root, arm, seed)
            tag = f"{arm}-{seed}"
            fit = json.loads((controls / (tag + ".json")).read_text())
            if (fit["arm"], fit["seed"]) != (arm, seed):
                raise ValueError("wrong fit")
            pred = {}
            for name, (cases, data, slots, y) in panels.items():
                for mode, a, bs, raw, prob in trials(net, data, fit):
                    guess = a.reshape(y.shape)
                    counts, ok = metrics(cases, guess, y)
                    counts["reads"] = slots.numel()
                    info = details(bs, raw, prob, slots)
                    rows.append(
                        {
                            "arm": arm,
                            "seed": seed,
                            "panel": name,
                            "mode": mode,
                            **counts,
                            **info,
                        }
                    )
                    totals[arm, name, mode].update(counts)
                    totals[arm, name, mode].update(
                        {
                            k: v if isinstance(v, int) else v / 8
                            for k, v in info.items()
                            if v != ""
                        }
                    )
                    pred[name + "_" + mode] = np.packbits(
                        guess, axis=-1, bitorder="little"
                    )
                    if name == "shift" and arm == "patch":
                        events[mode].append(ok.astype(int))
            for mode, a, *_ in trials(net, eg, fit):
                hit = a[np.arange(len(a)), -1, target] == truth
                exams.append(
                    {
                        "arm": arm,
                        "seed": seed,
                        "mode": mode,
                        "questions": int(hit.sum()),
                        "families": int(hit.reshape(-1, 4).all(1).sum()),
                    }
                )
                pred["exam_" + mode] = np.packbits(a, axis=-1, bitorder="little")
            with (out / (tag + ".npz")).open("xb") as f:
                np.savez_compressed(f, **pred)
            print(tag, flush=True)
    csv_write(out / "seeds.csv", rows)
    csv_write(
        out / "scores.csv",
        [{"arm": a, "panel": p, "mode": m, **v} for (a, p, m), v in totals.items()],
    )
    csv_write(out / "exam.csv", exams)
    contrasts(panels["shift"][0], events, out)


if __name__ == "__main__":
    score(*(Path(p) for p in sys.argv[1:]))
