"""Measure the complete two-point response of a frozen offline receiver."""
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from native import Native, ROOT, encode, margin, match, tensor_hash
from records import N, WORK, authorize, emit, sha256_file, sources
from worlds import draw

J = 318
DOSE = 22.661096572875977
AXIS = "b6e6c5fd0e0e524ec8e38fbee33a069cbb33d7f470e311e62f067514ca7f8e7d"


def suffix(model, state):
    # Exactly one row, as in the full BF16 run. No batched approximation.
    pos = torch.arange(len(state), device=state.device)
    x = state[None]
    for layer in model.net.layers:
        x = layer(x, position_ids=pos[None], attention_mask=None, use_cache=False,
                  output_attentions=False, past_key_value=None, cache_position=pos)[0]
    head = model.lm.lm_head(model.net.norm(x)[:, -1:]).float()[0, 0]
    assert head.numel() == 166144 and torch.isfinite(head).all()
    return head


def paired(m, split, i, axis):
    case, other = draw("bpdlink-" + split, i)
    row, ids = encode(m.tokenizer, case)
    _, twin = encode(m.tokenizer, other)
    assert row["host"] == 1 and len(ids) == 359
    assert [k for k, (a, b) in enumerate(zip(ids, twin, strict=True)) if a != b] == [J]
    proj = m.net.layers[17].self_attn.o_proj
    ptr = proj.weight.data_ptr()
    events, states = [], []

    def tap(mod, args, y):
        assert ptr == mod.weight.data_ptr()
        events.append((args[0][0, J].clone(), y[0, J].clone()))

    def norm(mod, args, y):
        states.append(y[0].clone())

    with proj.register_forward_hook(tap), m.net.norm.register_forward_hook(norm):
        clean = m.run(ids)
    assert len(events) == len(states) == 2
    h = states[0]
    early = m.lm.lm_head(h[-1:])
    assert torch.equal(suffix(m, h), clean)
    audited, first, prefix, _ = m.audit(ids)
    assert torch.equal(audited, clean) and torch.equal(prefix[0], h[:-1])
    assert torch.equal(first, early.float()[0])
    row.update(clean=margin(clean), full_sha=tensor_hash(clean), early_sha=tensor_hash(first))
    base = h[J:-1]
    seed = (100000 if split == "cal" else 200000) + i
    rng = torch.Generator(device="cuda").manual_seed(seed)
    arms = []
    for j in range(7):
        direction = axis if not j else torch.randn(base.shape, generator=rng, device="cuda")
        pair = []
        for sign in (-1, 1):
            q, stats = match(base, sign * direction, DOSE)
            z = h.clone()
            z[J:-1] = q
            assert torch.equal(z[:J], h[:J]) and torch.equal(z[-1], h[-1])
            assert torch.equal(m.lm.lm_head(z[-1:]), early)
            if j == 0:
                with proj.register_forward_hook(tap):
                    final = suffix(m, z)
                if i == 0:
                    raw, early2, _, _ = m.audit(ids, z[None, :-1])
                    assert torch.equal(final, raw) and torch.equal(first, early2)
            else:
                final = suffix(m, z)
            pair.append(dict(margin=margin(final), **stats))
        arms.append(pair)
    assert len(events) == 4
    # Visit one is upstream of the intervention for both potential outcomes.
    row.update(arms=arms, seed=seed)
    data = [torch.stack([events[0][k], events[0][k], events[2][k], events[3][k]])
            .view(2, 2, -1).cpu().clone() for k in range(2)]
    return row, data


@torch.inference_mode()
def main(split):
    source = sources("receiver.py")
    authorize(split, "receiver", source)
    start = time.monotonic()
    path = ROOT.parent / "quote43.safetensors"
    assert sha256_file(path) == AXIS
    m = Native(24)
    m.place(torch.bfloat16)
    axis = load_file(str(path), device="cuda")["axis"]
    assert axis.shape == (40, 3072)
    rows, traces = [], []
    for i in range(N):
        row, trace = paired(m, split, i, axis)
        rows.append(row)
        traces.append(trace)
        if i % 8 == 0 or i + 1 == N:
            print(split, i + 1, "elapsed", round(time.monotonic() - start, 1))
    file = WORK / f"receiver-{split}.safetensors"
    w = m.net.layers[17].self_attn.o_proj.weight.detach().cpu()
    save_file(dict(w=w, x=torch.stack([t[0] for t in traces]), y=torch.stack([t[1] for t in traces])), file)
    emit("receiver-" + split, rows=rows, env=m.meta(), axis_file=AXIS, source=source,
         elapsed=time.monotonic()-start, peak_reserved=torch.cuda.max_memory_reserved(),
         weights=tensor_hash(w), cache=sha256_file(file), head_parity_max=0, early_max=0)


if __name__ == "__main__":
    main(sys.argv[1])
