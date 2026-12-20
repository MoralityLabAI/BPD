"""Offline BPD observations on recorded native projections, never a masking claim."""
import sys
import hashlib
from pathlib import Path

import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch import nn
from mechinterp.bpd import components

from records import HERE, N, WORK, emit, read, sha256_file, sources

RANKS = [2**j for j in range(11)]


def cache(role, split):
    receipt = read(role + "-" + split)
    file = WORK / f"{role}-{split}.safetensors"
    assert sha256_file(file) == receipt["cache"]
    t = load_file(file)
    w = t.pop("w")
    assert hashlib.sha256(w.view(torch.uint8).numpy()).hexdigest() == receipt["weights"]
    assert receipt["weights"] == read(role+"-cal")["weights"]
    if role == "receiver":
        # Select exactly the sign measured on each actual sender row.
        sign = (torch.tensor(read("sender-"+split)["signal"]) > 0).long()
        for key, val in t.items():
            t[key] = val.gather(2, sign[:, None, :, None].expand_as(val))
        assert torch.equal(t["x"][:, 0, 0], t["x"][:, 0, 1])
    return w.float(), {k: v.float() for k, v in t.items()}


def tied(w, n, role, split):
    file = WORK / (role + "-basis.safetensors")
    layer = nn.Linear(w.size(1), w.size(0), bias=False)
    layer.weight.copy_(w)
    block = components.TiedComponentLinear(layer, max(RANKS)+1, max_passes=n,
                                          init_svd=(split == "cal"))
    if split == "cal":
        save_file(dict(V=block.V.contiguous(), U=block.U.contiguous()), file)
    else:
        assert sha256_file(file) == read("factors-"+role+"-cal")["basis"]
        uv = load_file(file)
        block.V.copy_(uv["V"])
        block.U.copy_(uv["U"])
    return block, sha256_file(file)


def probe(features, split, params, name):
    # Only fit on calibration. Centers and weights then remain frozen.
    x = features.flatten(0, 1).double()
    labels = torch.tensor([-1., 1.], dtype=x.dtype).repeat(len(x)//2)
    if split == "cal":
        mu = x.mean(0)
        xc = x - mu
        gram = xc @ xc.T
        penalty = .01 * gram.diag().mean()
        gram.diagonal().add_(penalty)
        beta = xc.T @ torch.linalg.solve(gram, labels) if penalty > 0 else torch.zeros_like(mu)
        params[name] = torch.stack((mu, beta))
    mu, beta = params[name]
    score = (x - mu) @ beta
    return ((1 + score.sign()*labels)/2).view(-1, 2).mean(1)


def delta(t):
    return (t[:, 1] - t[:, 0]).double()


def square(t):
    return t.square().sum(-1)


def visit(block, x, y, z, split, params, i):
    a = block.component_acts(x)
    d, real, actual = map(delta, (x, y, z))
    full = d @ block.W_target.double().T
    num = dict(total=square(full), clean=square(real), actual=square(actual),
               roundoff=square(real-full), adapter=square(actual-real), input=square(d))
    columns = []
    for k in RANKS:
        pred = delta(a[..., :k]) @ block.U[:k].double()
        tail = block.U[k].double().square().sum()
        bound = square(d)*tail.square()
        residual = square(full-pred)
        assert torch.all(residual <= bound*1.0001+1e-11)
        columns.append(dict(projected=square(pred), residual=residual, bound=bound,
                            missing=square(actual-pred), aware=square(real-pred),
                            accuracy=probe(a[..., :k], split, params, f"p{i}_k{k}")))
    for key in columns[0]:
        num[key] = torch.stack([s[key] for s in columns], 1)
    return {k: v.numpy() for k, v in num.items()}


@torch.no_grad()
def main(role, split):
    assert role in ("receiver", "sender") and split in ("cal", "test")
    assert read("gate")["report"]["verdict"] == "READY_FOR_CONFIRMATION"
    if split == "test":
        assert read("forecast")["inputs"][role] == read("factors-"+role+"-cal")["receipt_sha256"]
    w, t = cache(role, split)
    trace = t["x"]
    n = trace.size(1)
    assert trace.shape[:3] == (N, 2 if role == "receiver" else 3, 2)
    block, digest = tied(w, n, role, split)
    print(role, "decomposed", w.shape)
    # Account explicitly for the weight residual. Tied calls use identical factors.
    block.record_inputs = True
    result = {}
    probes = WORK / (role + "-ridge.safetensors")
    if split == "test":
        assert sha256_file(probes) == read("factors-"+role+"-cal")["probes"]
    params = {} if split == "cal" else load_file(probes)
    max_err = 0.
    dw = block.weight_delta()
    for i in range(n):
        x = trace[:, i]
        direct = block(x)
        complete = block.component_acts(x) @ block.U + x @ dw.T
        err = (complete-direct).norm() / direct.norm()
        max_err = max(max_err, err.item())
        assert err < 1e-4
        v = visit(block, x, t["y"][:, i], t.get("z", t["y"])[:, i], split, params, i)
        result.update({f"v{i+1}_{k}": value for k, value in v.items()})
    assert block.calls == len(block.recorded_inputs) == n
    if split == "cal":
        save_file(params, probes)
    name = f"factors-{role}-{split}"
    file = HERE / (name + ".npz")
    assert not file.exists()
    np.savez_compressed(file, **result)
    emit(name, source=sources("factors.py", "OBSERVABLES.md"), torch=torch.__version__,
         bpd=sha256_file(Path(components.__file__)), basis=digest, probes=sha256_file(probes),
         model=read(role+"-"+split)["receipt_sha256"], signal=read("sender-"+split)["receipt_sha256"],
         visits=n, shape=list(w.shape), calls=block.calls, max_closure_error=max_err, ranks=RANKS,
         tail_singular_values=[block.U[k].double().square().sum().item() for k in RANKS],
         data=sha256_file(file))


if __name__ == "__main__":
    main(*sys.argv[1:])
