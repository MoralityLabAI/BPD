"""Apply the previously locked physical factors without any new SVD."""
from pathlib import Path
import torch
from safetensors.torch import load_file
from mechinterp.bpd import components
from observe import block, digest
from binding import WORK, read, check_old, sha256_file


def cache(key):
    file = WORK / (key+".safetensors")
    doc = read(key)
    assert sha256_file(file) == doc["cache"]
    data = load_file(file)
    assert digest(data["w"]) == doc["weight"]
    if key == "tx":
        assert digest(data["router"]) == doc["router"]
    return data


@torch.no_grad()
def extract():
    lock = check_old()
    tx, rx = cache("tx"), cache("rx")
    basis = {}
    sender, basis["sender"] = block(tx["w"].float(), "sender", "test")
    router, basis["router"] = block(tx["router"].float(), "router", "test")
    receiver, basis["receiver"] = block(rx["w"].float(), "receiver", "test")
    bpd = sha256_file(Path(components.__file__))
    assert bpd == lock["bpd"] and basis == lock["basis"]
    x = tx["x"].float()
    pre = sender.component_acts(x)
    reconstructed = pre @ sender.U + x @ sender.weight_delta().T
    err = (sender(x)-reconstructed).norm() / reconstructed.norm()
    assert err < 1.e-4
    left = torch.nn.functional.normalize(sender.U, dim=1).T
    upstream = pre[:, None].expand(-1, 2, -1)
    observations = []
    for z, gate in zip(tx["z"], tx["gate"], strict=True):
        innovation = (z.float() - reconstructed[:, None]) @ left
        projected = z.float() @ left
        downstream = router.component_acts(gate.float())
        observations.append(torch.stack((downstream, innovation, upstream, projected), 2))
    target = torch.stack([receiver.component_acts(rx["x"][:, t].float()) for t in range(2)], 2)
    return dict(sender=torch.stack(observations).numpy(), receiver=target.numpy()), dict(
        closure=float(err), basis=basis, bpd=bpd, torch=torch.__version__)
