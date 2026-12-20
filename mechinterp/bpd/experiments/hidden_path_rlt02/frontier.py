"""Train a tied attention reader for a set-valued frontier, without feeding edits."""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from branch_gym import PANELS, VIEWS, N, check, digest, save, trace

PRIOR = Path(__file__).resolve().parents[1] / "matched_path_rlt01"
sys.path.insert(0, str(PRIOR))
from train import SCHEDULE, SEEDS, anchors

WIDTH = 24
STEPS = 320
BATCH = 72
ARMS = (
    "patch",
    "input",
    "shuffle1",
    "shuffle2",
    "uniform",
    "exact",
    "terminal",
    "trace",
)
JOBS = [(t, "rlt") for t in ARMS] + [("patch", m) for m in ("direct", "damped")]
CONTROLS = {"uniform", "exact", "terminal", "trace"}


class Frontier(nn.Module):
    """Read an unordered set of destinations for each query, then propagate soft membership."""

    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.node = nn.Parameter(torch.randn(N, WIDTH))
        self.keys = nn.Parameter(torch.randn(N, WIDTH))
        self.query = nn.Parameter(torch.randn(WIDTH, WIDTH) / WIDTH**0.5)
        self.decoder = nn.Sequential(nn.Linear(1, 16), nn.SiLU(), nn.Linear(16, 1))

    def scores(self):
        return (self.node @ self.query) @ self.keys.T / WIDTH**0.5

    def forward(self, graph, start):
        # One query per possible source. The graph contains adjacency rows only.
        score = self.scores()
        h = torch.zeros_like(graph)
        for rate in SCHEDULE[self.mode]:
            weights = (score + 0.25 * (h @ score)).softmax(-1)
            h = h + rate * (weights @ graph - h)
        frontier = F.one_hot(start, N).float()
        logits = []
        for step in h.unbind(1):
            mass = torch.bmm(frontier[:, None, :], step).squeeze(1)
            out = self.decoder(mass[..., None]).squeeze(-1)
            logits.append(out)
            frontier = out.sigmoid()
        return torch.stack(logits, 1)


def tensorize(graphs):
    count = len(graphs)
    depth = max(len(g) for g, _ in graphs)
    adj = torch.zeros(count, depth, N, N)
    starts = torch.tensor([s for _, s in graphs])
    target = torch.full((count, depth, N), -1.0)
    lengths = torch.tensor([len(g) for g, _ in graphs])
    for i, (g, s) in enumerate(graphs):
        for t, (layer, nodes) in enumerate(zip(g, trace(g, s)[0][1:], strict=True)):
            for src, row in enumerate(layer):
                adj[i, t, src, row] = 1.0
            target[i, t] = 0.0
            target[i, t, list(nodes)] = 1.0
    return adj, starts, target, lengths


def as_sets(g):
    return [[[dest] for dest in layer] for layer in g]


@lru_cache(maxsize=1)
def training(bank, archive):
    cases = json.loads(bank.read_text())
    if len(cases) != PANELS["train"][0]:
        raise ValueError("training size")
    for c in cases:
        check(c, "train")
    items = [(c[name], c["start"]) for c in cases for name in VIEWS]
    # Interior edit metadata and evaluation questions end here.
    items.extend((as_sets(g), s) for g, s in anchors(archive, set()))
    return tensorize(items)


def labels(arm, data):
    # One instance of each of eight lookup keys per balanced cycle in expectation.
    if arm in CONTROLS:
        source = torch.arange(N).repeat(16)
        y = source
    else:
        if data is None or len(data) != 128:
            raise ValueError("teacher labels required")
        arr = torch.tensor(data)
        if (
            arr.shape != (128, 3)
            or not ((arr >= 0) & (arr < N)).all()
            or not (arr[:, 0].bincount(minlength=N) == 16).all()
        ):
            raise ValueError("invalid training probe layout")
        source = arr[:, 0]
        y = arr[:, 1 if arm == "input" else 2]
        if arm.startswith("shuffle"):
            rng = np.random.default_rng({"shuffle1": 575671, "shuffle2": 848647}[arm])
            y = y[rng.permutation(len(y))]
    if arm == "uniform":
        return source, torch.full((128, N), 1 / N)
    return source, F.one_hot(y, N).float()


def fit(job):
    arm, mode, seed, out, bank, archive, data = job
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    g, s, y, lengths = training(bank, archive)
    x, target = labels(arm, data)
    torch.manual_seed(seed)
    net = Frontier(mode)
    opt = torch.optim.Adam(net.parameters(), lr=0.015)
    rng = np.random.default_rng(seed + 8821)
    # A permutation of the same balanced probes aligns controls and measurements.
    order = x.argsort(stable=True)
    x, target = x[order], target[order]
    local = torch.from_numpy(rng.integers(128, size=(80, BATCH)))
    rows = len(g) - 48
    draws = torch.from_numpy(
        np.concatenate(
            (
                rng.integers(rows, size=(STEPS, BATCH)),
                rows + rng.integers(48, size=(STEPS, 4)),
            ),
            axis=1,
        )
    )
    losses = []
    warm = arm not in {"terminal", "trace"}
    for step, ix in enumerate(draws):
        if step < 80 and warm:
            ids = local[step]
            loss = F.cross_entropy(net.scores()[x[ids]], target[ids])
        else:
            pred = net(g[ix], s[ix])
            if arm == "trace":
                valid = y[ix] >= 0
                loss = F.binary_cross_entropy_with_logits(pred[valid], y[ix][valid])
            else:
                stop = lengths[ix] - 1
                batch = torch.arange(len(ix))
                loss = F.binary_cross_entropy_with_logits(
                    pred[batch, stop], y[ix, stop]
                )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        losses.append(loss.item())
        if step == 79:
            early = net.scores().detach().numpy()
    final = net.scores().detach().numpy()
    path = out / f"{arm}-{mode}-{seed}.npz"
    with path.open("xb") as f:
        np.savez_compressed(
            f, **{k: v.detach().numpy() for k, v in net.state_dict().items()}
        )
    save(
        path.with_suffix(".json"),
        {
            "arm": arm,
            "mode": mode,
            "seed": seed,
            "sha256": digest(path),
            "losses": losses,
            "address80": early.tolist(),
            "address320": final.tolist(),
            "n_parameters": sum(p.numel() for p in net.parameters()),
        },
    )
    return path.name


def run(bank, archive, out, workers, part="all", teacher=None, sha=None):
    if part not in ("controls", "distill", "all"):
        raise ValueError("unknown part")
    data = None
    if part != "controls":
        if not teacher or digest(teacher) != sha:
            raise ValueError("wrong all-row targets")
        data = json.loads(teacher.read_text())
    out.mkdir(parents=True, exist_ok=False)
    jobs = [
        (arm, mode, seed, out, bank, archive, data if arm not in CONTROLS else None)
        for seed in SEEDS
        for arm, mode in JOBS
        if part == "all" or ((arm in CONTROLS) == (part == "controls"))
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for name in pool.map(fit, jobs):
            print(name, flush=True)
    save(
        out / "index.json",
        {
            "bank": digest(bank),
            "archive": digest(archive),
            "labels": sha,
            "source": digest(__file__),
            "part": part,
            "reports": {p.name: digest(p) for p in sorted(out.glob("*.json"))},
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("bank", "archive", "out", "teacher"):
        p.add_argument("--" + name, type=Path, required=name != "teacher")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--part", default="all")
    p.add_argument("--sha")
    run(**vars(p.parse_args()))
