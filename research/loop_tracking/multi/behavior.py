"""Direct BPD of rank-one updates and full-vocabulary behavior, outside the blind test."""
from pathlib import Path
import time

import torch
from safetensors.torch import load_file
from mechinterp.bpd import components

from ledger import FITS, WORK, read, emit, pins, ready, sha256_file
from sender import load, adapt, digest, PINS, M
from worlds import panel, tokens

INDEX = [0, 1, 16, 17, 32, 33, 48, 49]


def inspect_update(x, base, p):
    # Factor the learned increment itself. Keep its affine offset separate.
    v, u = p["read"], p["write"]
    layer = torch.nn.Linear(v.numel(), u.numel(), bias=False, device=x.device)
    layer.weight.copy_(u[:, None]*v[None, :])
    block = components.TiedComponentLinear(layer, 1, max_passes=3, init_svd=False).to(x.device)
    block.V.copy_(v[:, None])
    block.U.copy_(u[None])
    a = block.component_acts(x)+p["bias"]
    edit = (base.float()+a*block.U).to(base.dtype)
    actual = adapt(x, base, p)
    residual = block.weight_delta().abs().amax()
    diff = (actual.float()-edit.float()).abs().amax()
    assert residual < 1.e-6 and torch.isfinite(a).all()
    return actual, dict(coefficient=a.flatten().tolist(), weight_error=float(residual),
                        write_error=float(diff), actual_norm=(actual.float()-base.float()).norm(dim=1).tolist())


def compare(h, g):
    a, b = h.float(), g.float()
    tv = .5*(a.softmax(-1)-b.softmax(-1)).abs().sum(-1)
    flips = a.argmax(-1) != b.argmax(-1)
    return dict(tv=tv.tolist(), flips=flips.tolist(), max_logit=(a-b).abs().amax(-1).tolist())


@torch.inference_mode()
def measure():
    t = time.monotonic()
    lock = ready()
    fits = read("fits")
    assert lock == fits["frozen"]
    bank = WORK/"adapter-bank.safetensors"
    assert sha256_file(bank) == fits["bank"]
    params = load_file(bank, device="cuda")
    model, tok = load()
    assert PINS == fits["model"] and sha256_file(Path(M.__file__)) == fits["modeling"]
    bpd = sha256_file(Path(components.__file__))
    assert bpd == read("freeze")["bpd"]
    rows = [panel()[i] for i in INDEX]
    codes = [tokens(tok, r["family"], r["trial"], r["cue"]) for r in rows]
    # Disabled control, 96 unseen fits, repeated first fit, repeated disabled control.
    ids = torch.tensor(codes, device="cuda").repeat(FITS+3, 1)
    n = len(rows)
    proj = model.model.language_model.layers[17].self_attn.o_proj.linear
    visits, acts = [], []

    def update(mod, args, z):
        visits.append(mod.weight.data_ptr())
        if len(visits) != 3:
            return z
        result = z.clone()
        x, base = args[0][:, -1], z[:, -1]
        for v in (x, base):
            assert torch.equal(v, v[:n].repeat(FITS+3, 1))
        for i in range(FITS):
            p = {k: v[1+2*i] for k, v in params.items()}
            fit = fits["fits"][i]["new"]
            assert digest(p["write"]) == fit["meter"] and digest(p["read"]) == fit["read"]
            idx = slice(n*(i+1), n*(i+2))
            result[idx, -1], audit = inspect_update(x[idx], base[idx], p)
            acts.append(audit)
        result[-2*n:-n, -1] = result[n:2*n, -1]
        return result

    with proj.register_forward_hook(update):
        logits = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[:, 0]
    assert logits.shape == (len(ids), 200058) and logits.isfinite().all()
    assert len(visits)==3 and len(set(visits))==1 and len(acts)==FITS
    heads = logits.reshape(FITS+3, n, -1)
    fresh = heads[1:-2]
    base = [compare(h, heads[0]) for h in fresh]
    pairs = [compare(h, g) for h, g in zip(fresh[::2], fresh[1::2], strict=True)]
    duplicates = [compare(heads[0], heads[-1]), compare(fresh[0], heads[-2])]
    emit("behavior", source=pins("behavior.py", "../stream_inky.py", "../sender.py", "../relay.py"),
         frozen=lock, fits=fits["receipt_sha256"], ids=codes, indices=INDEX, bpd=bpd, audit=acts,
         base=base, pairs=pairs, duplicates=duplicates, argmax=heads.argmax(-1).tolist(),
         logits=digest(logits), vocabulary=logits.shape[-1], elapsed=time.monotonic()-t,
         peak_reserved=torch.cuda.max_memory_reserved())


if __name__ == "__main__":
    measure()
