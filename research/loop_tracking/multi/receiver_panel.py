"""One fresh panel shared across meter fits."""
import os
from pathlib import Path
import sys
import time

# Let the receiver import PianoKeyNeckTie's worlds before our sender-only namesake.
sys.path.insert(0, str(Path(os.environ["PKNT_ROOT"])/"research"/"nanbeige43_bitagent"))
try:
    from receiver import Native, ROOT, AXIS, paired, tensor_hash
finally:
    sys.path.pop(0)
from ledger import ROOTS, PRIOR, WORK, emit, get, pins, ready, sha256_file

from safetensors.torch import load_file, save_file
import torch


@torch.inference_mode()
def run():
    frozen = ready()
    t = time.monotonic()
    prior = get("receiver-cal", PRIOR)
    path = ROOT.parent / "quote43.safetensors"
    assert sha256_file(path) == AXIS == prior["axis_file"]
    m = Native(24)
    m.place(torch.bfloat16)
    assert m.meta()["source_sha256"] == prior["env"]["source_sha256"]
    axis = load_file(str(path), device="cuda")["axis"]
    data, rows = [], []
    for i in range(ROOTS):
        row, trace = paired(m, "multi-transfer", 6000+i, axis)
        rows.append(row)
        data.append(trace[0])
        if i % 8 == 0 or i+1 == ROOTS:
            print("panel", i+1, "elapsed", round(time.monotonic()-t, 1))
    w = m.net.layers[17].self_attn.o_proj.weight.detach().cpu()
    assert tensor_hash(w) == prior["weights"]
    file = WORK / "rx.safetensors"
    save_file(dict(x=torch.stack(data), w=w), file)
    emit("rx", rows=rows, source=pins("receiver_panel.py", "../receiver.py"), frozen=frozen,
         model=m.meta(), cache=sha256_file(file), axis=AXIS, weight=tensor_hash(w),
         elapsed=time.monotonic()-t, identity_max=0, early_max=0,
         peak_reserved=torch.cuda.max_memory_reserved())


if __name__ == "__main__":
    run()
