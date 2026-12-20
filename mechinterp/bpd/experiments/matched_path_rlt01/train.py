"""Fit a compact tied pointer RLT with matched views and optional intervention targets."""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from path_gym import FIELDS, N, check, native

SEEDS = (7, 19, 91, 137, 311, 419, 557, 661)
SHARED = ("repeated", "matched", "trace", "patch")
JOBS = [(a, m) for m in ("direct", "rlt", "damped") for a in SHARED]
JOBS += [(a, "rlt") for a in ("input", "shuffle1", "shuffle2")]
LOCAL = ("address", "candidates", "loc_patch", "loc_input", "loc_shuffle")
JOBS += [(a, "rlt") for a in LOCAL] + [
    (a, m) for a in ("address", "loc_patch") for m in ("direct", "damped")
]
ANCHOR_SHA = "e118189a47960e819445471359380bb222dbc246824ce9b2c9183589207c5b09"
WEIGHTS_SHA = "6138776ddfd940be37e54de8de7d2aee19f658fb267565d8b67e2f11ee7ac786"
STEPS, BATCH, WIDTH, VISITS = 320, 24, 24, 3
SCHEDULE = {
    "direct": (1.0, 1.0, 1.0),
    "rlt": (1 / 3, 1 / 2, 1.0),
    "damped": (5 / 12, 5 / 12, 1.0),
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def key(obj):
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


def anchors(path, seen):
    if digest(path) != ANCHOR_SHA:
        raise ValueError("wrong BLC-07 release")
    with zipfile.ZipFile(path) as archive:
        items = [json.loads(s) for s in archive.read("sft.jsonl").splitlines()]
    out = []
    for r in items:
        if r["split"] != "train":
            raise ValueError("off-split anchor corpus")
        if (
            r["arm"] not in ("forward", "causal", "nuisance")
            or r["provenance"]["source"] != "inkling"
        ):
            continue
        q = json.loads(r["messages"][0]["content"].splitlines()[-1])
        y = json.loads(r["messages"][1]["content"])
        g, s = q["graph"], q["start"]
        h = native.graph_hash(g)
        trace = native.trace(g, s)[1:]
        if (
            not native.split_ok(g, "train")
            or h in seen
            or h != r["graph_sha256"]
            or r["provenance"]["provider_model"]
            != "thinkingmachines/Inkling-2-Mini:peft:65536:free"
            or y["trace"] != trace
            or y["answer"] != trace[-1]
        ):
            raise ValueError("unverified anchor")
        out.append((g, s))
        seen.add(h)
    if len(out) != 48:
        raise ValueError("incomplete BLC-07 anchor set")
    return out


class Reader(nn.Module):
    """Three updates of the same attention block at every graph layer."""

    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.node = nn.Parameter(torch.randn(N, WIDTH))
        self.keys = nn.Parameter(torch.randn(N, WIDTH))
        self.query = nn.Parameter(torch.randn(WIDTH, WIDTH) / WIDTH**0.5)
        self.readout = nn.Parameter(torch.randn(WIDTH, N) / WIDTH**0.5)

    def forward(self, graph, start, replacement=None, reads=None):
        state = self.node[start]
        z = []
        projection = (self.query @ self.keys.T) / WIDTH**0.5
        for j, mapping in enumerate(graph.unbind(1), 1):
            values = self.node[mapping]
            h = torch.zeros_like(state)
            for visit, rate in enumerate(SCHEDULE[self.mode]):
                read = (state + 0.25 * h) @ projection
                if reads is not None and visit == 0:
                    reads.append(read)
                weights = read.softmax(-1)
                candidate = torch.bmm(weights[:, None, :], values).squeeze(1)
                h = h + rate * (candidate - h)
            if replacement is not None:
                boundary, donor = replacement
                h = torch.where((boundary == j)[:, None], self.node[donor], h)
            state = h
            z.append(h @ self.readout)
        return torch.stack(z, 1)


def tensorize(items):
    m = max(len(g) for g, s in items)
    padded = [g + [list(range(N))] * (m - len(g)) for g, s in items]
    inputs = (torch.tensor(padded), torch.tensor([s for g, s in items]))
    labels = torch.tensor(
        [native.trace(g, s)[1:] + [-1] * (m - len(g)) for g, s in items]
    )
    length = torch.tensor([len(g) for g, s in items])
    return inputs, labels, length


def dataset(train, anchor_file):
    cases = json.loads(train.read_text())
    seen = set()
    for c in cases:
        ids = check(c, "train")
        if seen.intersection(ids):
            raise ValueError("training duplicate")
        seen.update(ids)
    if len(cases) != 192 or len({c["id"] for c in cases}) != 192:
        raise ValueError("unregistered training count")
    extra = anchors(anchor_file, seen)
    items = [(c[k], c["start"]) for c in cases for k in FIELDS] + extra
    return cases, tensorize(items), torch.tensor([c["boundary"] - 1 for c in cases])


def read_measures(stage, stage_sha, train, cases):
    p = stage / "stage.json"
    if digest(p) != stage_sha:
        raise ValueError("untrusted stage")
    manifest = json.loads(p.read_text())
    data = stage / "train.jsonl"
    if (
        manifest["role"] != "train"
        or manifest["bank"] != digest(train)
        or manifest["targets"] != digest(data)
        or manifest["weights"] != WEIGHTS_SHA
        or manifest["schema"] != "distillfall.path.v1"
    ):
        raise ValueError("stage inputs changed")
    rows = [json.loads(x) for x in data.read_text().splitlines()]
    for c, r in zip(cases, rows, strict=True):
        if r["split"] != "train" or r["case_sha256"] != key(c):
            raise ValueError("unbound intervention target")
    result = {
        x: torch.tensor([r[x + "_delta"] for r in rows], dtype=torch.float32)
        for x in ("input", "patch")
    }
    for v in result.values():
        if (
            v.shape != (len(cases), N)
            or not torch.isfinite(v).all()
            or v.abs().max() > 1
            or v.sum(1).abs().max() > 1e-5
        ):
            raise ValueError("invalid probability contrast")
    if torch.equal(result["input"], result["patch"]):
        raise ValueError("collapsed demonstration control")
    for k in ("input", "patch"):
        supplied = torch.tensor([r[k + "_location"] for r in rows], dtype=torch.float32)
        if not torch.equal(supplied, locate(cases, result[k])):
            raise ValueError("incorrect teacher read targets")
        result["loc_" + k] = supplied
    return result


def locate(cases, deltas):
    # Independently replay the source-address calculation from the two swap destinations.
    old = torch.tensor([c["graph"][c["boundary"] - 1] for c in cases])
    new = torch.tensor([c["causal"][c["boundary"] - 1] for c in cases])
    gain = deltas.gather(1, new) - deltas.gather(1, old)
    gain[old == new] = -torch.inf
    best = (gain == gain.amax(1, keepdim=True)).float()
    return best / best.sum(1, keepdim=True)


def assignments(seed, arm, n):
    order = np.arange(n)
    if arm.startswith("shuffle"):
        rng = np.random.default_rng(seed + 74000 + int(arm[-1]))
        perm = rng.permutation(n)
        order[perm] = np.roll(perm, 1)
    return torch.from_numpy(order)


def fit(parts, targets, seed, arm, mode, out):
    cases, ((g, s), gold, lengths), boundary = parts
    torch.manual_seed(seed)
    net = Reader(mode)
    initial = hashlib.sha256(
        b"".join(v.detach().numpy().tobytes() for v in net.parameters())
    ).hexdigest()
    opt = torch.optim.Adam(net.parameters(), lr=0.015)
    rng = np.random.default_rng(seed + 3901)
    roots = torch.from_numpy(rng.integers(len(cases), size=(STEPS, BATCH)))
    shared = 3 * len(cases) + torch.from_numpy(rng.integers(48, size=(STEPS, 4)))
    view = torch.zeros(3, dtype=torch.long) if arm == "repeated" else torch.arange(3)
    order = assignments(seed, "shuffle1" if arm == "loc_shuffle" else arm, len(cases))
    supervision = None
    if arm in ("input", "patch", "shuffle1", "shuffle2"):
        supervision = targets["input" if arm == "input" else "patch"][order]
    if arm == "address":
        supervision = F.one_hot(
            gold[torch.arange(len(cases)) * 3, boundary - 1], N
        ).float()
    if arm == "candidates":
        supervision = locate(cases, torch.zeros(len(cases), N))
    if arm in ("loc_patch", "loc_input"):
        supervision = targets[arm]
    if arm == "loc_shuffle":
        supervision = locate(cases, targets["patch"][order])
    losses = []
    rows = torch.arange(BATCH * 3 + 4)
    slots = torch.arange(BATCH)
    for ids, neighbours in zip(roots, shared, strict=True):
        idx = torch.cat(((ids[:, None] * 3 + view).flatten(), neighbours))
        reads = [] if arm in LOCAL else None
        logits = net(g[idx], s[idx], reads=reads)
        end = lengths[idx] - 1
        task = F.cross_entropy(logits[rows, end], gold[idx, end])
        aux = task.new_zeros(())
        if arm == "trace":
            mask = torch.arange(g.size(1))[None, :] < end[:-4, None]
            aux = F.cross_entropy(logits[:-4][mask], gold[idx[:-4]][mask])
        if reads is not None:
            chosen = torch.stack(reads, 1)[:-4].reshape(BATCH, 3, g.size(1), N)[
                slots, :, boundary[ids]
            ]
            aux = F.cross_entropy(
                chosen.reshape(-1, N), supervision[ids].repeat_interleave(3, 0)
            )
        elif supervision is not None:
            loc = logits[:-4].reshape(BATCH, 3, g.size(1), N)[slots, :, boundary[ids]]
            prob = loc.softmax(-1)
            aux = (
                1
                - F.cosine_similarity(
                    prob[:, 1] - prob[:, 2], supervision[ids], eps=1e-5
                ).mean()
            )
        opt.zero_grad()
        (task + aux).backward()
        opt.step()
        losses.append((task.item(), aux.item()))
    if not np.isfinite(losses).all() or not all(
        torch.isfinite(x).all() for x in net.parameters()
    ):
        raise ValueError("nonfinite parameters or loss")
    name = f"{arm}-{mode}-{seed}"
    path = out / (name + ".npz")
    np.savez(path, **{k: v.detach().numpy() for k, v in net.named_parameters()})
    info = {
        "arm": arm,
        "mode": mode,
        "seed": seed,
        "file": path.name,
        "sha256": digest(path),
        "initial": initial,
        "steps": STEPS,
        "examples": STEPS * (3 * BATCH + 4),
        "parameters": sum(v.numel() for v in net.parameters()),
        "batches": key([roots.tolist(), shared.tolist()]),
        "order": key(order.tolist()),
        "targets": key(supervision.tolist()) if supervision is not None else None,
        "losses": losses,
    }
    (out / (name + ".json")).write_text(canonical(info) + "\n")
    print(name, flush=True)
    return {k: v for k, v in info.items() if k != "losses"}


def run(train, anchor_file, phase, out, stage=None, stage_sha=None, workers=1):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    parts = dataset(train, anchor_file)
    targets = (
        read_measures(stage, stage_sha, train, parts[0]) if phase == "distill" else None
    )
    out.mkdir(parents=True, exist_ok=False)
    jobs = [
        (a, m)
        for a, m in JOBS
        if (a in ("repeated", "matched", "trace")) == (phase == "controls")
    ]
    if workers == 1:
        records = [
            fit(parts, targets, seed, a, m, out) for seed in SEEDS for a, m in jobs
        ]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            tasks = [
                pool.submit(fit, parts, targets, seed, a, m, out)
                for seed in SEEDS
                for a, m in jobs
            ]
            records = [t.result() for t in tasks]
    result = {
        "phase": phase,
        "train": digest(train),
        "anchors": digest(anchor_file),
        "stage": stage_sha,
        "records": records,
    }
    (out / "index.json").write_text(canonical(result) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for field in ("train", "anchor-file", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--phase", choices=["controls", "distill"], required=True)
    parser.add_argument("--stage", type=Path)
    parser.add_argument("--stage-sha")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    run(**vars(parser.parse_args()))
