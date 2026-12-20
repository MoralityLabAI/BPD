"""Replay native layer 17 from a common third-visit input for all fits."""
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from ledger import WORK, PRIOR, FITS, emit, read, ready, get, pins, sha256_file
from capture_tx import rollout
from worlds import panel, tokens
from sender import load, digest, evaluate, adapt, M, PINS


class RouterReached(Exception):
    pass


def inputs(model, layer, ids):
    raw, _ = evaluate(model, ids, observe=False)
    visits = []

    def record(module, args, kwargs):
        assert kwargs.get("cache") is None
        visits.append((args, kwargs))

    with layer.register_forward_pre_hook(record, with_kwargs=True):
        same, (x, y, identity) = evaluate(model, ids)
    assert len(visits)==3 and torch.equal(raw, same) and torch.equal(y, identity)
    return visits[-1], x[:, -1].contiguous().cuda(), y[:, -1].contiguous().cuda(), digest(raw)


def local_pass(layer, state, x, y, params, keep):
    out = {}
    proj, router = layer.self_attn.o_proj.linear, layer.mlp.gate
    direction = params["write"]

    def update(mod, args, z):
        assert torch.equal(x, args[0][:, -1]) and torch.equal(y, z[:, -1])
        base = adapt(x, y, params)
        f = base.float()
        reflected = (f-2*(f @ direction)[:, None]*direction).to(base.dtype)
        modified = torch.where(keep[:, None], base, reflected)
        out.update(base=base, z=modified)
        changed = z.clone()
        changed[:, -1] = modified
        return changed

    def readout(mod, args, result):
        out["router"] = args[0].reshape(len(x), -1, y.shape[-1])[:, -1].clone()
        raise RouterReached()

    with proj.register_forward_hook(update), router.register_forward_hook(readout):
        try:
            layer(*state[0], **state[1])
        except RouterReached:
            assert set(out)=={"base", "z", "router"}
            return out
    raise RuntimeError("router not reached")


@torch.inference_mode()
def run():
    t = time.monotonic()
    frozen = ready()
    fits = read("fits")
    bank = WORK/"adapter-bank.safetensors"
    assert sha256_file(bank)==fits["bank"]
    params = load_file(bank, device="cuda")
    assert params["write"].shape[0] == 2*FITS+1
    model, tok = load()
    assert PINS == fits["model"] and sha256_file(Path(M.__file__)) == fits["modeling"]
    rows = panel()
    for row in rows:
        row["ids"] = tokens(tok, row["family"], row["trial"], row["cue"])
    ids = torch.tensor([r["ids"] for r in rows], device="cuda")
    keep = torch.tensor([r["keep"] for r in rows], device="cuda")
    layer = model.model.language_model.layers[17]
    proj = layer.self_attn.o_proj.linear
    assert digest(proj.weight) == get("sender-cal", PRIOR)["weights"]
    assert digest(layer.mlp.gate.weight) == get("tx-dev")["router"]
    state, x, y, head = inputs(model, layer, ids)
    print("exact clean head parity", len(rows))
    results, writes, gates, checks = [], [], [], []
    for j in range(2*FITS+1):
        p = {k: v[j] for k, v in params.items()}
        expected = fits["original"] if not j else fits["fits"][(j-1)//2]["new" if j%2 else "familiar"]["meter"]
        assert digest(p["write"]) == expected
        values = [local_pass(layer, state, x, y, p, flag) for flag in keep.T]
        assert torch.equal(values[0]["base"], values[1]["base"])
        # One native full rollout for each event on the first unseen adapter.
        if j==1:
            for i, flag in enumerate(keep.T):
                full = rollout(model, ids, p, flag)
                assert torch.equal(values[i]["z"], full["output"])
                assert torch.equal(values[i]["router"], full["gate"][:, -1])
                checks.append(digest(full["head"]))
            print("full native vs replay: two exact event captures")
        z = torch.stack([v["z"] for v in values], 1)
        base = values[0]["base"].float()
        radius = (z.float().norm(dim=-1)/base.norm(dim=1, keepdim=True)-1).abs()
        chord = (z.float()-base[:, None]).norm(dim=-1)
        strength = z.float() @ p["write"]
        assert strength.isfinite().all() and radius.max() <= .002
        route = (strength > 0).long()
        target = torch.tensor([int(r["cue"]=="B") for r in rows], device="cuda")
        if j==0:
            for i, row in enumerate(rows):
                row.update(route=route[i].tolist(), radius_error=radius[i].tolist(), chord=chord[i].tolist())
        results.append(dict(index=j, max_radius=float(radius.max()),
                            mean_displacement=float(chord[~keep].mean()),
                            max_displacement=float(chord.max()), zero=int((strength==0).sum()),
                            opposite=int((route[:, 0]!=route[:, 1]).sum()),
                            cue_correct=int((route[keep]==target).sum()), route=route.tolist()))
        writes.append(z.cpu())
        gates.append(torch.stack([v["router"] for v in values], 1).cpu())
        if j % 32 == 0:
            print("replayed", j, round(time.monotonic()-t, 1))
    file = WORK/"tx.safetensors"
    save_file(dict(w=proj.weight.cpu(), x=x.cpu(), z=torch.stack(writes),
                   gate=torch.stack(gates), router=layer.mlp.gate.weight.cpu()), file)
    emit("tx", rows=rows, adapters=results, cache=sha256_file(file), weight=digest(proj.weight),
         router=digest(layer.mlp.gate.weight), source=pins("sender_panel.py", "worlds.py",
            "../sender.py", "../blind/capture_tx.py", "../relay.py", "../stream_inky.py"),
         frozen=frozen, fits=fits["receipt_sha256"], identity_max=0, head=head, full_checks=checks,
         replay_max=0, elapsed=time.monotonic()-t, peak_reserved=torch.cuda.max_memory_reserved())


if __name__ == "__main__":
    run()
