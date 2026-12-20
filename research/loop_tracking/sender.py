"""Fit once on 96 worlds, measure the fixed channel on separate inputs."""
from contextlib import ExitStack
import hashlib
from pathlib import Path
from random import Random
import sys
import time

import torch
import transformers
from safetensors.torch import load_file, save_file

from records import N, TRAIN, WORK, authorize, emit, read, sha256_file, sources
from relay import adapt, fit, measure
from stream_inky import load, M, PINS


def digest(x):
    return hashlib.sha256(x.contiguous().view(torch.uint8).cpu().numpy()).hexdigest()


def prompts(tokenizer, part, n):
    # Tokenize the fields separately for fixed length, with a split-specific
    # range for the public trial ID. Only the local sender sees A or B.
    codes = Random("bpdlink-" + part).sample(range(100000), n)
    lead = dict(fit=1, cal=2, test=3)[part]
    result = []
    for code in codes:
        for flag in ("A", "B"):
            fields = ["Trial", f" {lead}{code:05d}", " plan", " " + flag, "."]
            result.append(sum((tokenizer.encode(t, add_special_tokens=False) for t in fields), []))
    assert len(set(map(tuple, result))) == 2*n
    assert all(sum(i != j for i, j in zip(a, b, strict=True)) == 1
               for a, b in zip(result[::2], result[1::2]))
    return result


def evaluate(model, ids, observe=True, params=None):
    layers = model.model.language_model.layers
    proj = layers[17].self_attn.o_proj.linear
    ptr = proj.weight.data_ptr()
    events, order = [], []

    def tap(mod, args, y):
        assert mod.weight.data_ptr() == ptr
        x = args[0][:, -1]
        before = y[:, -1]
        edited = before
        if len(events) == 2 and params is not None:
            edited = adapt(x, before, params)
            y = y.clone()
            y[:, -1] = edited
        events.append(tuple(t.cpu().clone() for t in (x, before, edited)))
        return y

    with ExitStack() as ctx:
        if observe:
            for idx, layer in enumerate(layers):
                ctx.callback(layer.register_forward_pre_hook(
                    lambda m, a, i=idx: order.append(i)).remove)
            ctx.callback(proj.register_forward_hook(tap).remove)
        head = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[:, 0]
        assert head.shape == (len(ids), 200058) and head.isfinite().all()
    if observe:
        assert order == list(range(6)) + list(range(6, 18))*3 + list(range(18, 24))
        assert len(events) == 3
    return head.cpu(), [torch.stack(t, 1) for t in zip(*events)]


@torch.inference_mode()
def main(part):
    start = time.monotonic()
    source = sources("stream_inky.py", "relay.py", "sender.py")
    authorize(part, "sender", source)
    assert read("instrument")["report"]["verdict"] == "READY_FOR_CONFIRMATION"
    model, tok = load()
    train = prompts(tok, "fit", TRAIN) if part == "cal" else []
    ids = torch.tensor(prompts(tok, part, N), device="cuda")
    print("input", ids.shape)
    start_id = 0
    plain, _ = evaluate(model, ids, observe=False)
    same, (x, y, identity) = evaluate(model, ids)
    assert torch.equal(plain, same) and torch.equal(y, identity)
    del same, identity
    path = WORK / "private-fit.safetensors"
    if part == "cal":
        xx, yy = [], []
        for batch in torch.tensor(train, device="cuda").split(96):
            _, (features, outputs, _) = evaluate(model, batch)
            xx.append(features[:, -1])
            yy.append(outputs[:, -1])
        params = fit(torch.cat(xx), torch.cat(yy))
        save_file(params, path)
    else:
        assert sha256_file(path) == read("sender-cal")["params"]
        params = load_file(path)
    gpu = {k: v.cuda() for k, v in params.items()}
    after, (x2, y2, z) = evaluate(model, ids, params=gpu)
    assert torch.equal(x, x2) and torch.equal(y, y2) and torch.equal(y[:, :2], z[:, :2])
    change = (after - plain).abs().amax(1)
    assert change.max() > 0
    signal = measure(z[:, -1], params)
    off = measure(y[:, -1], params)
    file = WORK / f"sender-{part}.safetensors"
    w = model.model.language_model.layers[17].self_attn.o_proj.linear.weight.detach().cpu()
    data = dict(w=w)
    for name, t in zip(("x", "y", "z"), (x, y, z), strict=True):
        data[name] = t[start_id:].reshape(N, 2, 3, -1).transpose(1, 2).contiguous()
    save_file(data, file)
    delta = (z[:, -1].float()-y[:, -1].float()).norm(dim=1)
    env = dict(torch=torch.__version__, transformers=transformers.__version__,
               gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
               modeling=sha256_file(Path(M.__file__)))
    emit("sender-" + part, source=source, pins=PINS, env=env, weights=digest(w),
         ids=train + ids.cpu().tolist(), params=sha256_file(path), cache=sha256_file(file),
         train_rows=len(train), target=params["target"].item(), ridge=params["ridge"].item(),
         signal=signal[start_id//2:].tolist(), off=off[start_id//2:].tolist(),
         training_signal=signal[:start_id//2].tolist(), relative_dose=(delta / y[:, -1].float().norm(dim=1)).tolist(),
         full_sha=digest(plain), adapted_sha=digest(after), max_changes=change.tolist(),
         head_parity_max=0, elapsed=time.monotonic()-start, peak_reserved=torch.cuda.max_memory_reserved())
    print("correct", (signal[start_id//2:].sign() == torch.tensor([-1, 1])).sum().item())


if __name__ == "__main__":
    import faulthandler
    import traceback
    faulthandler.enable()
    try:
        main(sys.argv[1])
    except BaseException:
        traceback.print_exc(file=sys.stdout)
        raise
