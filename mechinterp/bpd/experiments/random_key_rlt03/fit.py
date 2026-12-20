"""Train from scratch with new source codes and storage layouts on every presentation."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from keys import WIDTH, layout, read, reorder

# isort: split
from branch_gym import digest, save
from frontier import JOBS as BASE
from frontier import SCHEDULE, SEEDS, labels, training
from torch import nn

JOBS = BASE + [("position", "rlt")]
STOPS = (80, 120, 160, 320)
LABEL_SHA = "d1b97616535a669cad6a3e92fb1a2b9085262aebb6c25d25dfa76f93b52b6241"


class Reader(nn.Module):
    def __init__(self, mode, position=False):
        super().__init__()
        self.mode = mode
        self.position = position
        self.match = nn.Parameter(torch.randn(WIDTH, WIDTH) / WIDTH**0.5)
        self.bias = nn.Parameter(torch.zeros(8, 8))
        self.decoder = nn.Sequential(nn.Linear(1, 16), nn.SiLU(), nn.Linear(16, 1))

    def scores(self, q, k):
        if self.position:
            return self.bias.expand(*q.shape[:2], 8, 8)
        return self.bias + (q @ self.match) @ k.transpose(-1, -2) / WIDTH**0.5

    def forward(self, q, k, values, start):
        scores = self.scores(q, k)
        h = torch.zeros_like(values)
        for rate in SCHEDULE[self.mode]:
            weights = (scores + 0.25 * h @ scores).softmax(-1)
            h = h + rate * (weights @ values - h)
        state = F.one_hot(start, 8).float()
        logits = []
        for step in h.unbind(1):
            mass = torch.bmm(state[:, None], step).squeeze(1)
            out = self.decoder(mass[..., None]).squeeze(-1)
            logits.append(out)
            state = out.sigmoid()
        return torch.stack(logits, 1)


@lru_cache(maxsize=1)
def inputs(root):
    read(root / "bank", "train")
    return training(root / "bank/train.json", root / "blc07.zip")


def fit(job):
    root, out, arm, mode, seed = job
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    g, s, y, lengths = inputs(root)
    local = arm not in ("position", "trace", "terminal")
    if local:
        source, target = labels(
            arm, json.loads((root / "stage/train.json").read_text())
        )
        order = source.argsort(stable=True)
        source, target = source[order], target[order]
    torch.manual_seed(seed)
    net = Reader(mode, arm == "position")
    opt = torch.optim.Adam(net.parameters(), lr=0.015)
    rng = torch.Generator().manual_seed(7000 + seed)
    ix = torch.randint(128, (80, 72), generator=rng)
    rows = len(g) - 48
    draws = torch.cat(
        (
            torch.randint(rows, (320, 72), generator=rng),
            rows + torch.randint(48, (320, 4), generator=rng),
        ),
        1,
    )
    tag = f"{arm}-{mode}-{seed}"
    losses = []
    snapshots = {}
    for t, ids in enumerate(draws, 1):
        rng.manual_seed(seed * 10000 + t)
        if local and t <= 80:
            q, p = layout(72, 1, rng)
            i = ix[t - 1]
            scores = net.scores(q, reorder(q, p))[torch.arange(72), 0, source[i]]
            loss = F.cross_entropy(scores, target[i].gather(1, p[:, 0]))
        else:
            q, p = layout(len(ids), g.shape[1], rng)
            pred = net(q, reorder(q, p), reorder(g[ids], p), s[ids])
            if arm == "trace":
                valid = y[ids] >= 0
                loss = F.binary_cross_entropy_with_logits(pred[valid], y[ids][valid])
            else:
                stop = lengths[ids] - 1
                loss = F.binary_cross_entropy_with_logits(
                    pred[torch.arange(len(ids)), stop], y[ids, stop]
                )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        losses.append(loss.item())
        if t in STOPS:
            path = out / f"{tag}-{t}.npz"
            with path.open("xb") as f:
                np.savez_compressed(
                    f, **{k: v.detach().numpy() for k, v in net.state_dict().items()}
                )
            snapshots[str(t)] = digest(path)
    save(out / (tag + ".json"), {"snapshots": snapshots, "losses": losses})
    return tag


def run(root, out, workers):
    if digest(root / "stage/train.json") != LABEL_SHA:
        raise ValueError("wrong probe labels")
    out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for tag in pool.map(
            fit, [(root, out, a, m, s) for s in SEEDS for a, m in JOBS]
        ):
            print(tag, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
