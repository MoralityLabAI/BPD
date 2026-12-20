"""Fit an inverse-temperature controller with the underlying RLT frozen."""

import math
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F

from cluster import ARMS, base, gym, keys, layout, reorder, tensorize

# isort: split
from fit import SCHEDULE, SEEDS


def gain(logits, w, visit):
    # A 1/15 sigmoid offset starts both controllers at beta = 2.
    z = w[0] - math.log(14.0)
    if w.numel() == 4:
        pair = logits.topk(2).values
        gap = pair[..., 0:1] - pair[..., 1:2]
        lp = logits.log_softmax(-1)
        ent = -(lp.exp() * lp).sum(-1, keepdim=True) / math.log(8)
        z = z + gap * w[1] + ent * w[2] + visit * w[3]
    return 1 + 15 * z.sigmoid()


def read(net, score, values, start, control, record=False):
    h = torch.zeros_like(values)
    gains = []
    raw = []
    probs = []
    for i, rate in enumerate(SCHEDULE["rlt"]):
        logits = score + 0.25 * h @ score
        if isinstance(control, list):
            b = control[i]
        elif isinstance(control, torch.Tensor):
            b = gain(logits, control, i)
        else:
            b = control
        if isinstance(b, str):
            weights = F.one_hot(logits.argmax(-1), 8).float()
        else:
            weights = (b * logits).softmax(-1)
        h = h + rate * (weights @ values - h)
        gains.append(b)
        if record:
            raw.append(logits)
            probs.append(weights)
    state = F.one_hot(start, 8).float()
    out = []
    for step in h.unbind(1):
        v = torch.bmm(state[:, None], step).squeeze(1)
        z = net.decoder(v[..., None]).squeeze(-1)
        out.append(z)
        state = z.sigmoid()
    return torch.stack(out, 1), gains, raw, probs


@lru_cache(maxsize=1)
def train_data(root):
    cases = keys.read(root / "bank", "train")
    return tensorize([(c[f], c["start"]) for c in cases for f in gym.VIEWS])[:3]


def fit(job):
    root, out, arm, seed = job
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net = base(root, arm, seed)
    g, s, y = train_data(root)
    rng = torch.Generator().manual_seed(371234 + seed)
    w = {
        "scalar": torch.zeros(1, requires_grad=True),
        "adaptive": torch.zeros(4, requires_grad=True),
    }
    opt = torch.optim.Adam(list(w.values()), lr=0.04)
    logs = []
    for _ in range(160):
        idx = torch.randint(len(g), (64,), generator=rng)
        q, p = layout(64, 4, rng, "mild")
        score = net.scores(q, reorder(q, p))
        values = reorder(g[idx], p)
        opt.zero_grad(set_to_none=True)
        row = {}
        for kind, theta in w.items():
            output, bs, _, _ = read(net, score, values, s[idx], theta)
            loss = F.binary_cross_entropy_with_logits(output[:, -1], y[idx, -1])
            loss.backward()
            row[kind] = [loss.item(), float(torch.stack(bs).detach().mean())]
        opt.step()
        logs.append(row)
    result = {k: v.detach().tolist() for k, v in w.items()}
    result.update(
        seed=seed,
        arm=arm,
        mean=sum(r["adaptive"][1] for r in logs) / len(logs),
        history=logs,
    )
    tag = f"{arm}-{seed}"
    gym.save(out / (tag + ".json"), result)
    return tag


def train(root, out, workers):
    out.mkdir(exist_ok=False, parents=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for name in pool.map(fit, [(root, out, a, s) for s in SEEDS for a in ARMS]):
            print(name, flush=True)


if __name__ == "__main__":
    train(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
