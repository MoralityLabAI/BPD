"""Keyed tables for BPD, including matched value-identical counterfactuals."""

import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "hidden_path_rlt02"))
import branch_gym as gym
from branch_gym import PANELS, VIEWS, canonical, save
from frontier import tensorize

WIDTH = 24


def change(c, view):
    t = c["layer"]
    a, b = c["base"][t], c[view][t]
    u, v = [i for i in range(8) if a[i] != b[i]]
    if a[u] != b[v] or a[v] != b[u]:
        raise ValueError("not a whole-row swap")
    return u, v


def generate(folder):
    folder.mkdir(parents=True, exist_ok=False)
    seen = set()
    for role in PANELS:
        gym.panel(role, seen)

    def eligible(g, t, rows):
        for u, v in rows:
            a, b = g[t][u], g[t][v]
            if len(a) == len(b) and len(set(a) ^ set(b)) == 2:
                layer = g[t].copy()
                layer[u], layer[v] = b, a
                yield g[:t] + [layer] + g[t + 1 :]

    # Reuse the native rejection sampler with stricter eligibility.
    native = gym.swaps
    try:
        gym.swaps = eligible
        for j, (role, spec) in enumerate(PANELS.items()):
            n, d, k, _ = spec
            PANELS[role] = (n, d, k, 7342861 + 100 * j)
            try:
                chosen = gym.panel(role, seen)
            finally:
                PANELS[role] = spec
            save(folder / (role + ".json"), chosen)
            print(role, n, chosen[-1]["id"])
    finally:
        gym.swaps = native


def layout(n, d, rng, dense=False):
    # Random orthonormal columns. Fix the sign of each QR diagonal.
    a = torch.randn(n, d, WIDTH, 9, generator=rng)
    q, r = torch.linalg.qr(a, mode="reduced")
    q = (q * r.diagonal(dim1=-2, dim2=-1).sign().unsqueeze(-2)).transpose(-1, -2)
    codes = (
        (q[:, :, :8] + q[:, :, 8:9]) * (WIDTH / 2) ** 0.5
        if dense
        else q[:, :, :8] * WIDTH**0.5
    )
    slots = torch.rand(n, d, 8, generator=rng).argsort(-1)
    return codes, slots


def reorder(a, p):
    return a.gather(2, p[..., None].expand(*p.shape, a.shape[-1]))


def matched(cases, seed, dense=False):
    adj, s, y, _ = tensorize([(c[f], c["start"]) for c in cases for f in VIEWS])
    q, p = layout(len(cases), adj.size(1), torch.Generator().manual_seed(seed), dense)
    q = q.repeat_interleave(3, 0)
    p = p.repeat_interleave(3, 0)
    for i, c in enumerate(cases):
        for j, f in enumerate(VIEWS[1:], 1):
            u, v = change(c, f)
            row = p[3 * i + j, c["layer"]]
            m, n = row == u, row == v
            row[m], row[n] = v, u
    values = reorder(adj, p)
    keys = reorder(q, p)
    if not torch.equal(values, values[::3].repeat_interleave(3, 0)):
        raise ValueError("value leak")
    dose = (
        (keys - keys[::3].repeat_interleave(3, 0)).square().sum((1, 2, 3)).view(-1, 3)
    )
    torch.testing.assert_close(
        dose[:, 1:], torch.full_like(dose[:, 1:], 48 if dense else 96)
    )
    return (q, keys, values, s), y.bool(), p.argsort(-1)


def read(bank, role):
    cases = json.loads((bank / (role + ".json")).read_text())
    if len(cases) != PANELS[role][0] or len(
        {canonical(c[f]) for c in cases for f in VIEWS}
    ) != 3 * len(cases):
        raise ValueError("panel coverage")
    for c in cases:
        gym.check(c, role)
        for f in VIEWS[1:]:
            change(c, f)
    return cases


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
