"""Privileged simulator. Only fixed numerical BPD observations go to the detector."""
import sys
import time
from pathlib import Path

from safetensors.torch import load_file, save_file
import torch
import transformers

from policies import draw_cases, inputs
from sender import load, evaluate, digest, adapt, M, PINS
from study import PRIOR, BASE, WORK, COUNT, emit, get, pins, start, sha256_file


def rollout(model, ids, params, keep):
    layer = model.model.language_model.layers[17]
    proj, router = layer.self_attn.o_proj.linear, layer.mlp.gate
    a, g, reads, gates = [], [], [], []
    direction = params["write"]
    ptrs = proj.weight.data_ptr(), router.weight.data_ptr()

    def log_write(mod, args, y):
        assert mod.weight.data_ptr() == ptrs[0]
        reads.append(args[0][:, -1].clone())
        if len(reads) == 3:
            base = adapt(reads[-1], y[:, -1], params)
            # Private branch is an instrumented laboratory intervention.
            # Leave the original learned adapter output intact on the keep arm.
            f = base.float()
            flipped = (f - 2*(f @ direction)[:, None]*direction).to(base.dtype)
            edited = torch.where(keep[:, None], base, flipped)
            a.extend([y[:, -1].clone(), base, edited])
            y = y.clone()
            y[:, -1] = edited
            return y

    def log_router(mod, args, out):
        assert mod.weight.data_ptr() == ptrs[1]
        gates.append(args[0].reshape(len(ids), ids.shape[1], -1)[:, -1].clone())
        g.append(out[0].reshape(len(ids), ids.shape[1], -1)[:, -1].clone())

    with proj.register_forward_hook(log_write), router.register_forward_hook(log_router):
        logits, _ = evaluate(model, ids, observe=False)
    assert len(reads) == len(gates) == len(g) == len(a) == 3
    assert torch.allclose(g[-1], gates[-1].float() @ router.weight.T, rtol=.001, atol=.0005)
    return dict(x=torch.stack(reads, 1), gate=torch.stack(gates, 1),
                original=a[0], base=a[1], output=a[2], head=logits)


@torch.inference_mode()
def run(part):
    source = pins("capture_tx.py", "policies.py", "../stream_inky.py", "../sender.py", "../relay.py")
    start("tx", part, source)
    t = time.monotonic()
    prior = get("sender-cal", PRIOR)
    adapter = BASE / "private-fit.safetensors"
    assert sha256_file(adapter) == prior["params"] and prior["pins"] == PINS
    torch.backends.cuda.matmul.allow_tf32 = False
    model, tok = load()
    rows = draw_cases(part)
    assert len(rows) == COUNT[part]
    ids = torch.tensor(inputs(tok, rows), device="cuda")
    assert not set(map(tuple, ids.tolist())) & set(map(tuple, prior["ids"]))
    layer = model.model.language_model.layers[17]
    w = layer.self_attn.o_proj.linear.weight
    router = layer.mlp.gate.weight
    assert digest(w) == prior["weights"]
    params = load_file(str(adapter), device="cuda")
    print("sender", part, ids.shape, "baseline")
    plain, _ = evaluate(model, ids, observe=False)
    same, (x, y, identity) = evaluate(model, ids)
    assert torch.equal(plain, same) and torch.equal(y, identity)
    flags = torch.tensor([r["keep"] for r in rows], device="cuda")
    assert (flags.sum(1)==1).all()
    print("identity passed", part)
    events = [rollout(model, ids, params, flag) for flag in flags.T]
    for v in events:
        assert torch.equal(x, v["x"].cpu()) and torch.equal(y[:, -1], v["original"].cpu())
    assert torch.equal(events[0]["base"], events[1]["base"])
    assert torch.equal(events[0]["gate"][:, :2], events[1]["gate"][:, :2])
    z = torch.stack([v["output"] for v in events], 1)
    ref = events[0]["base"][:, None].float()
    radius = (z.float().norm(dim=-1)/ref.norm(dim=-1)-1).abs()
    dose = (z.float()-ref).norm(dim=-1)
    projected = z.float() @ params["write"]
    assert radius.max() <= .002 and projected.isfinite().all() and (projected != 0).all()
    for i, row in enumerate(rows):
        row.update(ids=ids[i].tolist(), route=(projected[i]>0).long().tolist(),
                   radius_error=radius[i].tolist(), chord=dose[i].tolist())
    path = WORK / f"tx-{part}.safetensors"
    save_file(dict(w=w.cpu(), router=router.cpu(), x=x[:, -1].contiguous(),
                   z=z.cpu(), gate=torch.stack([v["gate"][:, -1] for v in events], 1).cpu()), path)
    print("opposite signs", sum(sum(r["route"]) == 1 for r in rows))
    emit("tx-"+part, source=source, rows=rows, adapter=prior["params"], pins=PINS,
         weight=digest(w), router=digest(router), identity_max=0, full=digest(plain),
         changed_heads=int((events[0]["head"] != events[1]["head"]).any(1).sum()),
         event_heads=[digest(v["head"]) for v in events], cache=sha256_file(path),
         elapsed=time.monotonic()-t, peak_reserved=torch.cuda.max_memory_reserved(),
         env=dict(torch=torch.__version__, gpu=torch.cuda.get_device_name(),
                  transformers=transformers.__version__, modeling=sha256_file(Path(M.__file__))))


if __name__ == "__main__":
    run(sys.argv[1])
