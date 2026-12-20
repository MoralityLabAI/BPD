"""New graphs with equal-dose key-only interventions and heterogeneous clusters."""

import json
import sys
from pathlib import Path

import torch

PREV = Path(__file__).resolve().parent.parent / "random_key_rlt03"
sys.path.insert(0, str(PREV))
import keys
from fit import Reader
from keys import WIDTH, change, gym, reorder, tensorize

ARMS = ("patch", "input", "terminal")
RANGES = {
    "orthogonal": (0.0, 0.0),
    "mild": (0.10, 0.75),
    "shift": (0.55, 0.89),
    "extreme": (0.86, 0.98),
}
HASHES = {
    name: h
    for h, name in [
        line.split() for line in (PREV / "receipts/run.sha256").read_text().splitlines()
    ]
}


def base(root, arm, seed):
    path = root / "base" / f"{arm}-rlt-{seed}-320.npz"
    if gym.digest(path) != HASHES["models/" + path.name]:
        raise ValueError("unverified study 03 weights")
    import numpy as np

    net = Reader("rlt").eval()
    with np.load(path, allow_pickle=False) as w:
        net.load_state_dict({k: torch.from_numpy(v) for k, v in w.items()})
    return net.requires_grad_(False)


def generate(root):
    root.mkdir(parents=True, exist_ok=False)
    seen = set()
    for name in gym.PANELS:
        gym.panel(name, seen)

    # Reproduce the 03 eligibility conditions and exclude every prior graph.
    def eligible(g, t, rows):
        for u, v in rows:
            a, b = g[t][u], g[t][v]
            if len(a) == len(b) and len(set(a) ^ set(b)) == 2:
                row = g[t].copy()
                row[u], row[v] = b, a
                yield g[:t] + [row] + g[t + 1 :]

    native = gym.swaps
    gym.swaps = eligible
    try:
        for study, seed in [(3, 7342861), (4, 9517631)]:
            for j, (role, spec) in enumerate(gym.PANELS.items()):
                if study == 4 and role == "same":
                    continue
                gym.PANELS[role] = (*spec[:3], seed + j * 100)
                try:
                    cases = gym.panel(role, seen)
                finally:
                    gym.PANELS[role] = spec
                if study == 4:
                    gym.save(root / (role + ".json"), cases)
                elif (
                    gym.digest(PREV / "receipts/lock.json")
                    != "2f18efe0ba6769e605b9e649ac34139fbc225ff3cad5262c9e9986a7505c793a"
                ):
                    raise ValueError("unexpected base lock")
                else:
                    import hashlib

                    h = hashlib.sha256(
                        (gym.canonical(cases) + "\n").encode()
                    ).hexdigest()
                    if (
                        h
                        != json.loads((PREV / "receipts/lock.json").read_text())[
                            "inputs"
                        ][f"bank/{role}.json"]
                    ):
                        raise ValueError("previous split mismatch")
    finally:
        gym.swaps = native


def layout(n, d, rng, regime, cases=None):
    raw = torch.randn(n, d, WIDTH, 11, generator=rng)
    q, r = torch.linalg.qr(raw, mode="reduced")
    basis = (q * r.diagonal(dim1=-2, dim2=-1).sign().unsqueeze(-2)).transpose(-1, -2)
    groups = torch.rand(n, d, 8, generator=rng).argsort(-1) // 3
    if cases is not None:
        for i, c in enumerate(cases):
            group = groups[i, c["layer"]]
            pairs = [change(c, f) for f in gym.VIEWS[1:]]
            while any(group[u] == group[v] for u, v in pairs):
                group.copy_(torch.randperm(8, generator=rng) // 3)
    lo, hi = RANGES[regime]
    rho = lo + (hi - lo) * torch.rand(n, d, 8, 1, generator=rng)
    codes = (
        basis[:, :, :8] * (1 - rho).sqrt()
        + reorder(basis[:, :, 8:], groups) * rho.sqrt()
    ) * WIDTH**0.5
    p = torch.rand(n, d, 8, generator=rng).argsort(-1)
    return codes, p


def panel(root, name, regime):
    cases = keys.read(root / "bank", name)
    g, s, y, _ = tensorize([(c[f], c["start"]) for c in cases for f in gym.VIEWS])
    q, p = layout(
        len(cases),
        6,
        torch.Generator().manual_seed(4501 if name == "long" else 4502),
        regime,
        cases,
    )
    q, p = q.repeat_interleave(3, 0), p.repeat_interleave(3, 0)
    for i, c in enumerate(cases):
        for j, f in enumerate(gym.VIEWS[1:], 1):
            u, v = change(c, f)
            a = p[3 * i + j, c["layer"]]
            left, right = a == u, a == v
            a[left], a[right] = v, u
    k, x = reorder(q, p), reorder(g, p)
    if not torch.equal(x, x[::3].repeat_interleave(3, 0)):
        raise ValueError("value leak")
    dose = (k - k[::3].repeat_interleave(3, 0)).square().sum((1, 2, 3)).view(-1, 3)
    torch.testing.assert_close(dose[:, 1:], torch.full_like(dose[:, 1:], 96.0))
    return cases, (q, k, x, s), p.argsort(-1), y.bool().numpy().reshape(-1, 3, 6, 8)


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
