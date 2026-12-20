"""Run the real frozen prefix to layer 17 visit 3 on each training example."""
import gc
import json
import time
from pathlib import Path

import torch
import transformers
from safetensors.torch import load_file, save_file
from safetensors import safe_open
from tracefixer.schema import canonical_sha256

from adapters import train_pair
from worlds import training, tokens
from ledger import parent, BASE, PRIOR, WORK, FITS, PAIRS, emit, get, ready, pins, sha256_file
from sender import load, digest, adapt, PINS, M


class Captured(Exception):
    pass


def prefix(model, ids):
    proj = model.model.language_model.layers[17].self_attn.o_proj.linear
    values = []
    ptr = proj.weight.data_ptr()

    def hook(mod, args, y):
        assert mod.weight.data_ptr() == ptr
        values.append(None)
        if len(values)==3:
            values[-1] = (args[0][:, -1].cpu().clone(), y[:, -1].cpu().clone())
            raise Captured()

    with proj.register_forward_hook(hook):
        try:
            model(input_ids=ids, use_cache=False, logits_to_keep=1)
        except Captured:
            assert len(values)==3
            return values[-1]
    raise RuntimeError("missing third visit")


def capture(model, ids, log):
    try:
        pair = prefix(model, ids.cuda())
    except torch.cuda.OutOfMemoryError:
        if len(ids) <= 2*PAIRS:
            raise
    else:
        log.append(len(ids))
        return pair
    gc.collect()
    torch.cuda.empty_cache()
    size = max(1, len(ids)//(4*PAIRS)) * 2*PAIRS
    print("Reduce memory batch", len(ids), size)
    parts = [capture(model, chunk, log) for chunk in ids.split(size)]
    return [torch.cat(v) for v in zip(*parts, strict=True)]


def source():
    return pins("fit_panel.py", "../transfer/adapters.py", "worlds.py", "../stream_inky.py", "../sender.py", "../relay.py")


def train(model, tok, start, group, familiar, batch):
    codes = [tokens(tok, "Trial", v, cue) for values in group for v in values for cue in "AB"]
    ids = torch.tensor(codes)
    unique = {tuple(x) for x in codes}
    assert len(unique) == len(codes)
    for part in ["cal", "test"]:
        assert not unique.intersection(map(tuple, get("sender-"+part, PRIOR)["ids"]))
    file = WORK / f"training-{start:03d}.safetensors"
    expected = canonical_sha256(dict(ids=codes, source=source(), model=PINS))
    if file.exists():
        with safe_open(file, framework="pt", device="cpu") as stream:
            meta = stream.metadata()
            assert meta["bindings"] == expected
            batch.extend(json.loads(meta["batch"]))
        data = load_file(file)
        x, y = data["x"], data["y"]
    else:
        x, y = capture(model, ids, batch)
        assert torch.isfinite(x).all() and torch.isfinite(y).all()
        save_file(dict(x=x, y=y), file, metadata={"bindings": expected, "batch": json.dumps(batch)})
    records, fitted = [], []
    for j, (xx, yy) in enumerate(zip(x.split(2*PAIRS), y.split(2*PAIRS), strict=True)):
        i = start+j
        seed = 39083600+i
        pair = train_pair(xx, yy, familiar[i], seed)
        assert torch.equal(pair[1]["write"], familiar[i])
        results = []
        for p in pair:
            output = adapt(xx, yy, p)
            correct = ((output.float()@p["write"]).sign() == torch.tensor([-1, 1]).repeat(PAIRS))
            results.append(dict(correct=int(correct.sum()), meter=digest(p["write"]),
                                read=digest(p["read"]), bias=float(p["bias"])))
            fitted.append(p)
        records.append(dict(index=i, trial_sha=canonical_sha256(group[j]), seed=seed,
                            gamma=float(pair[0]["target"]), ridge=float(pair[0]["ridge"]),
                            cosine=float(pair[0]["write"]@familiar[i]),
                            new=results[0], familiar=results[1]))
    return records, fitted, sha256_file(file)


@torch.no_grad()
def run():
    t = time.monotonic()
    freeze = ready()
    model, tok = load()
    proj = model.model.language_model.layers[17].self_attn.o_proj.linear
    assert digest(proj.weight) == get("sender-cal", PRIOR)["weights"]
    old = load_file(BASE/"private-fit.safetensors")
    previous = parent.WORK/"adapter-bank.safetensors"
    dev = parent.read("fits")
    assert sha256_file(previous) == dev["bank"] == parent.get("freeze", Path(__file__).parent)["bank"]
    familiar = load_file(previous)["write"][1::2]
    assert [digest(b) for b in familiar] == [r["new"]["meter"] for r in dev["fits"]]
    tables = training()
    records, fitted, batches = [], [old], []
    for j in range(0, FITS, 12):
        batch = []
        group, params, sha = train(model, tok, j, tables[j:j+12], familiar, batch)
        records.extend(group)
        fitted.extend(params)
        batches.append(dict(start=j, used=batch, cache=sha))
        print("completed pairs", len(records), batch, "elapsed", round(time.monotonic()-t, 1))
    path = WORK/"adapter-bank.safetensors"
    tensors = {k:torch.stack([p[k] for p in fitted]) for k in old}
    assert len(records)==FITS and all(v.isfinite().all() for v in tensors.values())
    save_file(tensors, path)
    meters = tensors["write"][1::2].double()
    similarity = meters@meters.T
    similarity.fill_diagonal_(0.)
    cross = (meters @ familiar.double().T).abs().max()
    assert cross < .99 and similarity.abs().max() < .99
    emit("fits", previous=dev["receipt_sha256"], largest_train_cosine=float(cross), frozen=freeze, source=source(), fits=records, batches=batches,
         bank=sha256_file(path), original=digest(old["write"]), model=PINS,
         largest_pair_cosine=float(similarity.abs().max()), elapsed=time.monotonic()-t,
         peak_reserved=torch.cuda.max_memory_reserved(), torch=torch.__version__,
         transformers=transformers.__version__, modeling=sha256_file(Path(M.__file__)),
         gpu=torch.cuda.get_device_name())


if __name__ == "__main__":
    run()
