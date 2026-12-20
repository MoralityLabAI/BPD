"""Forward each view in isolation and evaluate coupled decisions only after inference."""

import csv
import json
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from math import comb
from pathlib import Path

import numpy as np
import torch

from branch_gym import PANELS, VIEWS, canonical, check, digest, save
from frontier import CONTROLS, JOBS, SEEDS, Frontier, as_sets, tensorize

EXAM_SHA = "2a8a72bfe95e407d5de85b2291ff98d0ab3f86ce37a5281387f838a8123ddc29"
EVAL = ("same", "long", "dense")


def csv_write(path, rows):
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def panels(root):
    seen = set()
    for panel, (count, depth, _, _) in PANELS.items():
        cases = json.loads((root / "bank" / (panel + ".json")).read_text())
        if len(cases) != count or len({c["id"] for c in cases}) != count:
            raise ValueError("panel size or ID collision")
        for c in cases:
            check(c, panel)
            for f in VIEWS:
                graph = canonical(c[f])
                if graph in seen:
                    raise ValueError("graph reused")
                seen.add(graph)
        if panel == "train":
            continue
        adj, s, y, d = tensorize([(c[k], c["start"]) for c in cases for k in VIEWS])
        if not torch.all(d == depth):
            raise ValueError("depth mismatch")
        yield panel, (cases, adj, s, y.numpy().reshape(count, 3, depth, 8).astype(bool))


def exam(root):
    path = root / "exam.json"
    if digest(path) != EXAM_SHA:
        raise ValueError("unexpected public exam")
    cases = json.loads(path.read_text())
    g, s, y, _d = tensorize([(as_sets([c["table"]] * 3), c["start"]) for c in cases])
    target = np.array([c["target"] for c in cases])
    truth = np.array([c["truth"] for c in cases])
    if len(cases) != 288 or not np.array_equal(
        y.numpy()[np.arange(288), -1, target], truth
    ):
        raise ValueError("wrong structured exam")
    return g, s, target, truth


def metrics(cases, pred, y):
    n = len(cases)
    ok = pred == y
    full = ok[:, :, -1, :].all((1, 2))
    which = np.array([[c["lost"], c["gained"]] for c in cases])
    pairs = np.take_along_axis(ok[:, :2, -1], which[:, None], axis=-1)
    return {
        "n": n,
        "complete": int(full.sum()),
        "trace": int(ok.all((1, 2, 3)).sum()),
        "base": int(ok[:, 0, -1].all(1).sum()),
        "flip": int(ok[:, 1, -1].all(1).sum()),
        "off": int(ok[:, 2, -1].all(1).sum()),
        "questions": int(pairs.sum()),
        "both": int(pairs.all((1, 2)).sum()),
        "bits": int(ok[:, :, -1].sum()),
    }, full


def comparison(cases, events, out):
    effects = {}
    rng = np.random.default_rng(7712381)
    sham = events["shuffle1"] - events["shuffle2"]
    for name in ("input", "shuffle"):
        if name == "input":
            delta = events["patch"] - events["input"]
            scale = 8
        else:
            delta = 2 * events["patch"] - events["shuffle1"] - events["shuffle2"]
            scale = 16
        counts = delta.sum(0)
        w = int((counts > 0).sum())
        l = int((counts < 0).sum())
        p = min(
            1.0, 2 * sum(comb(w + l, j) for j in range(min(w, l) + 1)) / 2 ** (w + l)
        )
        boot = rng.choice(counts, (20000, len(counts))).mean(1) / scale
        effects[name] = {
            "effect": float(counts.mean() / scale),
            "wins": w,
            "losses": l,
            "ties": len(counts) - w - l,
            "seed_differences": (delta.mean(1) * 8 / scale).tolist(),
            "sign_p": p,
            "bootstrap95": np.quantile(boot, [0.025, 0.975]).tolist(),
        }
        units = [
            {
                "unit_id": c["id"],
                "paired_effect": str(Fraction(int(counts[j]), scale)),
                "sham_effects": [str(Fraction(int(sham[:, j].sum()), 8))],
            }
            for j, c in enumerate(cases)
        ]
        save(
            out / f"{name}-pilot.json",
            {
                "schema_version": 1,
                "experiment_id": "hidden-path-02-patch-minus-" + name,
                "independent_unit": "six-layer development graph, conditional on the fitted readers",
                "alpha": "0.05",
                "scientific_min_effect": "0.08",
                "target_effect": "0.12",
                "measurement_resolution": f"1/{scale}",
                "sham_quantile": "0.95",
                "sham_confidence": "0.95",
                "planned_comparisons": 2,
                "confirm_units_planned": 128,
                "pilot_from_development_only": True,
                "heldout_sealed": False,
                "units_independent": True,
                "pilot": units,
            },
        )
    running = 0.0
    for i, d in enumerate(sorted(effects.values(), key=lambda r: r["sign_p"])):
        running = max(running, min(1.0, (2 - i) * d["sign_p"]))
        d["holm_p"] = running
    save(out / "effects.json", effects)


def validate(root, run):
    for kind in ("controls", "distill"):
        folder = run / kind
        index = json.loads((folder / "index.json").read_text())
        reports = {
            f"{a}-{m}-{s}.json"
            for a, m in JOBS
            for s in SEEDS
            if (a in CONTROLS) == (kind == "controls")
        }
        expected = {
            "bank": digest(root / "bank/train.json"),
            "archive": digest(root / "blc07.zip"),
            "source": digest(Path(__file__).with_name("frontier.py")),
            "part": kind,
            "labels": None if kind == "controls" else digest(run / "stage/train.json"),
            "reports": {p: digest(folder / p) for p in reports},
        }
        if expected != index:
            raise ValueError("mismatched fit inventory")


def load(path, mode):
    record = json.loads(path.with_suffix(".json").read_text())
    if (
        path.stem != "{arm}-{mode}-{seed}".format(**record)
        or digest(path) != record["sha256"]
        or not np.isfinite(record["losses"]).all()
        or len(record["losses"]) != 320
    ):
        raise ValueError("unexpected student")
    net = Frontier(mode).eval()
    with np.load(path, allow_pickle=False) as w:
        net.load_state_dict({k: torch.from_numpy(w[k]) for k in w.files}, strict=True)
    if not np.array_equal(record["address320"], net.scores().detach().numpy()):
        raise ValueError("readout mismatch")
    return net, record


def predict(net, g, s):
    logits = net(g, s)
    if not torch.isfinite(logits).all():
        raise ValueError("nonfinite output")
    return (logits >= 0).numpy()


def run(root, fit, out):
    torch.set_num_threads(1)
    validate(root, fit)
    tests = dict(panels(root))
    eg, es, target, truth = exam(root)
    out.mkdir(parents=True, exist_ok=False)
    route = []
    for panel, (cases, adj, s, y) in tests.items():
        # A single deterministic route can choose at most one terminal.
        front = torch.nn.functional.one_hot(s, 8).float()
        track = []
        for layer in adj.unbind(1):
            route_edges = torch.nn.functional.one_hot(layer.argmax(-1), 8).float()
            front = torch.bmm(front[:, None], route_edges)[:, 0]
            track.append(front)
        answer = torch.stack(track, 1).numpy().reshape(y.shape).astype(bool)
        route.append({"panel": panel, **metrics(cases, answer, y)[0]})
    csv_write(out / "single.csv", route)
    seeds = []
    total = defaultdict(Counter)
    events = defaultdict(list)
    for arm, mode in JOBS:
        kind = "controls" if arm in CONTROLS else "distill"
        for seed in SEEDS:
            tag = f"{arm}-{mode}-{seed}"
            net, record = load(fit / kind / (tag + ".npz"), mode)
            preds = {}
            with torch.inference_mode():
                for panel, (cases, g, s, y) in tests.items():
                    preds[panel] = predict(net, g, s).reshape(y.shape)
                preds["exam"] = predict(net, eg, es)
            path = out / (tag + ".npz")
            with path.open("xb") as f:
                np.savez_compressed(f, **preds)
            correct = preds["exam"][np.arange(len(truth)), -1, target] == truth
            row = {
                "arm": arm,
                "mode": mode,
                "seed": seed,
                "checkpoint": record["sha256"],
                "predictions": digest(path),
            }
            info = {
                "exam": int(correct.reshape(-1, 4).all(1).sum()),
                "exam_questions": int(correct.sum()),
            }
            for t in ("address80", "address320"):
                info[t] = int((np.argmax(record[t], 1) == np.arange(8)).sum())
            for panel, (cases, _, _, y) in tests.items():
                counts, full = metrics(cases, preds[panel], y)
                if panel == "long" and mode == "rlt":
                    events[arm].append(full.astype(int))
                seeds.append({**row, "panel": panel, **counts, **info})
                total[arm, mode, panel].update({**counts, **info})
    csv_write(out / "seeds.csv", seeds)
    csv_write(
        out / "scores.csv",
        [
            {"arm": a, "mode": m, "panel": p, **counts}
            for (a, m, p), counts in total.items()
        ],
    )
    comparison(tests["long"][0], {k: np.stack(v) for k, v in events.items()}, out)


if __name__ == "__main__":
    run(*(Path(arg) for arg in sys.argv[1:]))
