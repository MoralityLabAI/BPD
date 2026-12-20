"""Privileged observation builder. No adapter, meter or wiring input is read here."""
import hashlib
from pathlib import Path

import torch
from torch import nn
from safetensors.torch import load_file, save_file
from mechinterp.bpd import components

from study import BASE, PRIOR, WORK, K, get, sha256_file

VIEWS = ("router", "innovation", "upstream", "output", "early")


def digest(x):
    return hashlib.sha256(x.contiguous().view(torch.uint8).numpy()).hexdigest()


def read_native(role, part):
    f = WORK / (role+"-"+part+".safetensors")
    doc = get(role+"-"+part)
    assert sha256_file(f) == doc["cache"]
    z = load_file(f)
    assert digest(z["w"]) == doc["weight"]
    if role == "tx":
        assert digest(z["router"]) == doc["router"]
    return {key: value.float() for key, value in z.items()}


def block(w, name, part):
    lin = nn.Linear(w.shape[1], w.shape[0], bias=False)
    lin.weight.copy_(w)
    route = name == "router"
    model = components.TiedComponentLinear(lin, K, max_passes=2 if name=="receiver" else 3,
                                            init_svd=route and part=="dev")
    if route:
        file = WORK / "router.safetensors"
        if part == "dev":
            save_file(dict(V=model.V.contiguous(), U=model.U.contiguous()), file)
        else:
            assert sha256_file(file) == get("lock")["basis"][name]
    else:
        file = BASE / (name+"-basis.safetensors")
        assert sha256_file(file) == get("factors-"+name+"-cal", PRIOR)["basis"]
    factors = load_file(file)
    model.V.copy_(factors["V"][:, :K])
    model.U.copy_(factors["U"][:K])
    return model, sha256_file(file)


@torch.no_grad()
def observe(part):
    a, b = read_native("tx", part), read_native("rx", part)
    basis = {}
    sender, basis["sender"] = block(a["w"], "sender", part)
    router, basis["router"] = block(a["router"], "router", part)
    receiver, basis["receiver"] = block(b["w"], "receiver", part)
    x = a["x"]
    pre = sender.component_acts(x)
    # Reconstruct the *physical* linear map. Include the truncated residual.
    reconstructed = pre @ sender.U + x @ sender.weight_delta().T
    err = (sender(x)-reconstructed).norm()/reconstructed.norm()
    assert err < 1.e-4
    left = nn.functional.normalize(sender.U, dim=1).T
    innovation = (a["z"] - reconstructed[:, None]) @ left
    projected = a["z"] @ left
    gates = router.component_acts(a["gate"])
    rx = [receiver.component_acts(b["x"][:, t]) for t in range(2)]
    assert torch.equal(rx[0][:, 0], rx[0][:, 1])
    upstream = pre[:, None].expand(-1, 2, -1)
    # Axes are root, private event, receiver endpoint, view, side, component.
    tx = torch.stack((gates, innovation, upstream, projected, innovation), 2)
    target = torch.stack((rx[1], rx[1], rx[1], rx[1], rx[0]), 2)
    pair = torch.stack(torch.broadcast_tensors(tx[:, :, None], target[:, None]), -2)
    assert pair.isfinite().all() and pair.shape[1:] == (2, 2, len(VIEWS), 2, K)
    audit = dict(basis=basis, closure_error=err.item(), bpd=sha256_file(Path(components.__file__)),
                 torch=torch.__version__, raw_observations=digest(pair))
    return pair.double().numpy(), audit
