"""Secondary study using one-hop attention training before end-to-end graph supervision."""

from __future__ import annotations

import argparse
import csv
import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from evaluate import score_net
from path_gym import FIELDS, native, sample
from train import (
    BATCH,
    LOCAL,
    SEEDS,
    STEPS,
    N,
    Reader,
    assignments,
    canonical,
    dataset,
    digest,
    locate,
    read_measures,
)

ARMS = [(a, "rlt") for a in LOCAL] + [("loc_patch", "direct"), ("loc_patch", "damped")]


def fresh(bank):
    seen = {
        native.graph_hash(c[f])
        for name in ("train", "same", "long", "native", "calibration")
        for c in json.loads((bank / (name + ".json")).read_text())
        for f in FIELDS
    }
    seen.update(
        native.graph_hash(c[f])
        for c in json.loads((bank / "double.json").read_text())
        for f in ("base", "broken", "restore", "divert")
    )
    same = sample(891031, "dev", 96, seen)
    more = sample(897211, "depth_dev", 96, seen)
    # Choose two adjacent middle matchings for a second, independent stress test.
    rng = random.Random(990173)
    doubles = []
    while len(doubles) < 96:
        depth = 5 + len(doubles) % 2
        s = rng.randrange(N)
        g = [rng.sample(range(N), N) for _ in range(depth)]
        mid = rng.randint(1, depth - 3)
        path = native.trace(g, s)
        first = path[mid]
        other = (first + rng.randint(1, N - 1)) % N
        broken = native.swap(g, mid, first, other)
        i, j = g[mid][first], g[mid][other]
        k = rng.choice([a for a in range(N) if a not in (i, j)])
        a = native.swap(broken, mid + 1, i, j)
        b = native.swap(broken, mid + 1, k, j)
        if not all(native.split_ok(q, "depth_dev") for q in (a, b)):
            continue
        keys = {native.graph_hash(q) for q in (a, b, g, broken)}
        if (
            len(keys) != 4
            or seen & keys
            or native.trace(a, s)[-1] != path[-1]
            or native.trace(b, s)[-1] == path[-1]
        ):
            raise ValueError("bad dual perturbation")
        seen.update(keys)
        doubles.append({"start": s, "base": g, "broken": broken, "restore": a, "divert": b})
    return {"same": same, "long": more, "double": doubles}


def fit(parts, data, seed, arm, mode, out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cases, ((g, s), gold, lengths), boundary = parts
    torch.manual_seed(seed)
    net = Reader(mode)
    opt = torch.optim.Adam(net.parameters(), lr=0.015)
    rng = np.random.default_rng(seed + 3901)
    roots = torch.from_numpy(rng.integers(len(cases), size=(STEPS, BATCH)))
    shared = 3 * len(cases) + torch.from_numpy(rng.integers(48, size=(STEPS, 4)))
    source = gold[torch.arange(len(cases)) * 3, boundary - 1]
    if arm == "address":
        targets = F.one_hot(source, N).float()
    elif arm == "candidates":
        targets = locate(cases, torch.zeros(len(cases), N))
    elif arm == "loc_shuffle":
        targets = locate(
            cases, data["patch"][assignments(seed, "shuffle1", len(cases))]
        )
    else:
        targets = data[arm]
    losses = []
    for step, (ids, extra) in enumerate(zip(roots, shared, strict=True)):
        rows = (ids[:, None] * 3 + torch.arange(3)).flatten()
        if step < 80:
            reads = []
            layer = g[rows, boundary[ids].repeat_interleave(3)]
            net(layer[:, None], source[ids].repeat_interleave(3), reads=reads)
            loss = F.cross_entropy(reads[0], targets[ids].repeat_interleave(3, 0))
        else:
            ids = torch.cat((rows, extra))
            stop = lengths[ids] - 1
            logits = net(g[ids], s[ids])
            loss = F.cross_entropy(
                logits[torch.arange(len(ids)), stop], gold[ids, stop]
            )
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    if not np.isfinite(losses).all():
        raise ValueError("nonfinite loss")
    path = out / f"{arm}-{mode}-{seed}.npz"
    np.savez(path, **{k: p.detach().numpy() for k, p in net.named_parameters()})
    path.with_suffix(".json").write_text(
        canonical({"steps": STEPS, "loss": losses, "sha256": digest(path)}) + "\n"
    )
    print(path.stem, flush=True)


def run(bank, anchors, stage, stage_sha, original, out):
    torch.set_num_threads(1)
    parts = dataset(bank / "train.json", anchors)
    data = read_measures(stage, stage_sha, bank / "train.json", parts[0])
    out.mkdir(parents=True, exist_ok=False)
    panels = fresh(bank)
    (out / "panels.json").write_text(canonical(panels) + "\n")
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = [
            pool.submit(fit, parts, data, s, a, m, out) for s in SEEDS for a, m in ARMS
        ]
        for job in jobs:
            job.result()
    rows = []
    for arm, mode in ARMS:
        for seed in SEEDS:
            for kind, folder in (("warm", out), ("previous", original)):
                name = f"{arm}-{mode}-{seed}"
                path = folder / (name + ".npz")
                if (
                    digest(path)
                    != json.loads(path.with_suffix(".json").read_text())["sha256"]
                ):
                    raise ValueError("unbound weights")
                model = Reader(mode)
                with np.load(path, allow_pickle=False) as w:
                    model.load_state_dict(
                        {k: torch.from_numpy(v) for k, v in w.items()}
                    )
                predictions = {}
                with torch.inference_mode():
                    for k, cases in panels.items():
                        scores, payload, ok = score_net(
                            model, cases, k, torch.zeros(len(cases), N)
                        )
                        scores.pop("response_cosine_sum", None)
                        rows.append(
                            {
                                "kind": kind,
                                "arm": arm,
                                "mode": mode,
                                "seed": seed,
                                "panel": k,
                                "passed": int(ok.sum()),
                                "read": scores.get("read_correct"),
                                "trace": scores.get("all_with_trace"),
                                "n": len(cases),
                                "checkpoint": digest(path),
                            }
                        )
                        for col, y in payload.items():
                            if col not in ("teacher_delta", "student_delta"):
                                predictions[k + "_" + col] = y
                np.savez_compressed(out / f"pred-{kind}-{name}.npz", **predictions)
    with (out / "scores.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("bank", "anchors", "stage", "original", "out"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--stage-sha", required=True)
    run(**vars(parser.parse_args()))
