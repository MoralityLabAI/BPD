"""FDN-02: observational one-bit streaming TRM development pilot."""
import argparse
import hashlib
import itertools
import json
import platform
from pathlib import Path
import time

import torch
import torch.nn.functional as F
from mechinterp.loopscope02.scripts.trm_sudoku import PureSudokuTRM

OPS = ("I", "X", "R0", "R1")
TABLE = ((0, 1), (1, 0), (0, 0), (1, 1))
IDEAL = ((1., 0.), (-1., 0.), (0., -1.), (0., 1.))
SEEDS = (1260801, 1260802, 1260803)


def roster(length):
    return [(s, w) for s in range(2) for w in itertools.product(range(4), repeat=length)]


def rollout(model, rows, reset=False):
    start = [s for s, _ in rows]
    w = [word for _, word in rows]
    h, l = model.init_states(len(rows))
    states = torch.tensor(start, dtype=torch.long)
    out = []
    for j in range(len(w[0]) + 1):
        if j == 0:
            tokens = states + 1
        else:
            ops = torch.tensor([word[j - 1] for word in w])
            states = torch.tensor(TABLE)[ops, states]
            tokens = ops + 5
            if reset:
                h, l = model.init_states(len(rows))
        h, l = model.act_step(h, l, model.encode_inputs(tokens[:, None]))
        logits = model.lm_head(h[:, -1])
        z = torch.cat((h.flatten(1), l.flatten(1)), dim=1)
        out.append((logits, states, z))
    return out


def collect(model, length, reset=False):
    rows = roster(length)
    parts = []
    with torch.no_grad():
        for i in range(0, len(rows), 64):
            parts.append(rollout(model, rows[i:i+64], reset)[-1])
    logits, state, z = (torch.cat(x) for x in zip(*parts))
    assert all(torch.isfinite(x).all() for x in (logits, z))
    return rows, logits, state, z


def axis_fit(z, y):
    a, b = z[y == 0].mean(0), z[y == 1].mean(0)
    d = b - a
    assert d.square().sum() > 1e-12
    return (a + b) / 2, 2 * d / d.square().sum()


def encode(z, center, axis):
    return (z - center) @ axis


def fraction(pred, y):
    return int((pred == y).sum())


def fit(seed, steps):
    torch.manual_seed(seed)
    model = PureSudokuTRM(hidden_size=32, num_heads=4, l_layers=1,
                          h_cycles=1, l_cycles=1, puzzle_emb_len=1,
                          seq_len=1).cpu().float()
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    losses = []
    for _ in range(steps):
        out = rollout(model, roster(2))
        loss = sum(F.cross_entropy(logits, y + 1) for logits, y, _ in out) / len(out)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
        opt.step()
        losses.append(float(loss.detach()))
    model.eval()
    data = [collect(model, j) for j in range(5)]
    train_z = torch.cat([d[3] for d in data[:3]])
    train_y = torch.cat([d[2] for d in data[:3]])
    center, axis = axis_fit(train_z, train_y)
    gen = torch.Generator().manual_seed(seed + 1000)
    sham_center, sham_axis = axis_fit(train_z, train_y[torch.randperm(len(train_y), generator=gen)])
    codes = [encode(d[3], center, axis) for d in data]
    maps = []
    for op in range(4):
        src, dst = [], []
        for j in (1, 2):
            idx = [i for i, (_, w) in enumerate(data[j][0]) if w[-1] == op]
            src.append(codes[j-1].repeat_interleave(4)[idx])
            dst.append(codes[j][idx])
        x, y = torch.cat(src).double(), torch.cat(dst).double()
        A = torch.stack((x, torch.ones_like(x)), 1)
        maps.append(torch.linalg.lstsq(A, y).solution.tolist())
    metrics, raw = {}, {}
    for j in (0, 1, 2, 3, 4):
        rows, logits, y, z = data[j]
        v = codes[j]
        sham = encode(z, sham_center, sham_axis)
        m = dict(n=len(rows), native_correct=fraction(logits.argmax(-1), y+1),
                 axis_correct=fraction((v>0).long(), y), sham_axis_correct=fraction((sham>0).long(), y),
                 code_mae=float((v-(2*y-1)).abs().mean()),
                 code_mean_0=float(v[y==0].mean()), code_mean_1=float(v[y==1].mean()))
        if j:
            op = torch.tensor([w[-1] for _, w in rows])
            old = codes[j-1].repeat_interleave(4)
            a, b = torch.tensor(maps)[op].T
            p = a * old + b
            a, b = torch.tensor(IDEAL)[op].T
            q = a * old + b
            m.update(affine_correct=fraction((p>0).long(), y), ideal_correct=fraction((q>0).long(), y),
                     affine_mae=float((p-v).abs().mean()), ideal_mae=float((q-v).abs().mean()),
                     no_memory_correct=fraction(collect(model, j, True)[1].argmax(-1), y+1))
        metrics[str(j)] = m
        raw[str(j)] = {"native_pred": logits.argmax(-1).tolist(), "state": y.tolist(), "code": v.tolist()}
    # Evaluate actual, rather than fitted, law residuals after two fresh operations.
    # The 32 length-two prefixes are shared across these descriptive contrasts.
    v2, v3, v4 = codes[2], codes[3].reshape(-1,4), codes[4].reshape(-1,4,4)
    laws = {"I": float((v3[:,0]-v2).abs().mean()),
            "XX": float((v4[:,1,1]-v2).abs().mean()),
            "R0R0": float((v4[:,2,2]-v3[:,2]).abs().mean()),
            "R1R1": float((v4[:,3,3]-v3[:,3]).abs().mean()),
            "XR0_vs_R0X_separation": float((v4[:,1,2]-v4[:,2,1]).abs().mean())}
    weights = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        weights.update(name.encode()); weights.update(value.contiguous().numpy().tobytes())
    return dict(seed=seed, parameters=sum(p.numel() for p in model.parameters()),
                losses=[losses[0],losses[-1]], weight_sha256=weights.hexdigest(),
                maps=dict(zip(OPS,maps)), metrics=metrics, law_defects=laws), raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=128, choices=range(1,129))
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    assert [len(roster(j)) for j in range(5)] == [2,8,32,128,512]
    assert set(roster(2)).isdisjoint(roster(3))
    assert all(TABLE[1][TABLE[1][s]] == s for s in (0,1))
    start = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=False)
    results = []
    for seed in SEEDS:
        result, raw = fit(seed,args.steps)
        results.append(result)
        (args.out / f"raw-{seed}.json").write_text(json.dumps(raw,separators=(",",":"))+"\n")
        print(seed, result["metrics"]["4"], flush=True)
    raw_sha = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(args.out.glob("raw-*.json"))}
    receipt = dict(scope="observational development; three fit seeds on one shared finite algebra",
                   python=platform.python_version(), torch=str(torch.__version__), threads=1,
                   steps=args.steps, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   native_source_blob="bd77914c409e997bd343d47b1f6f0ba4d9915913",
                   raw_sha256=raw_sha, wall_seconds=time.monotonic()-start, roots=results)
    (args.out/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")


if __name__ == "__main__":
    main()
