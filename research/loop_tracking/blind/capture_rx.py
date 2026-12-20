"""Native Nanbeige response table on untouched worlds, including all shams."""
import sys
import time

import torch
from safetensors.torch import load_file, save_file

from receiver import Native, ROOT, AXIS, paired, tensor_hash
from study import PRIOR, WORK, COUNT, emit, get, pins, start, sha256_file


@torch.inference_mode()
def run(split):
    src = pins("capture_rx.py", "../receiver.py")
    start("rx", split, src)
    t = time.monotonic()
    prior = get("receiver-cal", PRIOR)
    path = ROOT.parent / "quote43.safetensors"
    assert sha256_file(path) == AXIS == prior["axis_file"]
    m = Native(24)
    m.place(torch.bfloat16)
    assert m.meta()["source_sha256"] == prior["env"]["source_sha256"]
    axis = load_file(str(path), device="cuda")["axis"]
    data, rows = [], []
    offset = 1000 if split == "dev" else 2000
    for i in range(COUNT[split]):
        row, trace = paired(m, "use-"+split, i+offset, axis)
        rows.append(row)
        data.append(trace[0])
        if i % 16 == 0 or i+1 == COUNT[split]:
            print(split, i+1, "elapsed", round(time.monotonic()-t, 1))
    w = m.net.layers[17].self_attn.o_proj.weight.detach().cpu()
    assert tensor_hash(w) == prior["weights"]
    file = WORK / f"rx-{split}.safetensors"
    save_file(dict(x=torch.stack(data), w=w), file)
    emit("rx-"+split, rows=rows, source=src, model=m.meta(), cache=sha256_file(file),
         axis=AXIS, weight=tensor_hash(w), elapsed=time.monotonic()-t, identity_max=0,
         early_max=0, peak_reserved=torch.cuda.max_memory_reserved())


if __name__ == "__main__":
    run(sys.argv[1])
