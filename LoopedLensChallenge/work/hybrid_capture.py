"""Capture three same-visit inputs to the frozen BPD/coda ensemble and a matched coda reference."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

import numpy as np

from bpd_capture import PREVIOUS, PROJECT, sha


SOURCE = PROJECT / "outputs/coda-source"
OUT = PROJECT / "work/bpd-hybrid"
VISITS = [12,17,24,29,36,41,42,44,46,47]
CODA = [12,17,24,29,36,41]
MIX = [17,29,41]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("credential", type=Path)
    args = parser.parse_args()
    registration = json.loads((PROJECT / "outputs/original-local-freeze.json").read_bytes())
    assert VISITS == registration["challenger"] and CODA == registration["core_coda"]
    assert all(sha(SOURCE/name)==value for name,value in registration["arms"]["B"]["False"].items())
    data = PREVIOUS / "work/diagnostics/development/inputs"
    assert sha(data/"questions.jsonl")==registration["data"]["development/inputs"]
    OUT.mkdir(parents=True,exist_ok=True)
    setting = next(line for line in args.credential.read_text().splitlines() if "set_default_api_key(" in line)
    key = re.search(r"\b[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}\b",setting).group()
    os.environ.update(NDIF_API_KEY=key, NDIF_HOST="https://api.ndif.us", DATASET_NAME="development",
                      MODEL_ID="thinkingmachines/Inkling-2-Mini",DATASET_PATH=str(data), OUTPUT_DIR=str(OUT),
                      HF_HUB_DISABLE_IMPLICIT_TOKEN="1",PYTHONDONTWRITEBYTECODE="1")
    for var in ("HF_TOKEN","OPENAI_API_KEY","OPENROUTER_API_KEY","TINKER_API_KEY"):
        os.environ.pop(var,None)
    sys.path.insert(0,str(SOURCE))
    import lenses
    import nnsight
    import questions
    import torch
    from nnsight import TransformersModel
    from transformers import AutoTokenizer

    started = time.monotonic()
    nnsight.register(lenses)
    tokenizer = AutoTokenizer.from_pretrained(os.environ["MODEL_ID"])
    items = questions.load(tokenizer)
    assert len(items)==72
    model = TransformersModel(os.environ["MODEL_ID"])
    addresses = [lenses.visit_address(model.config.text_config,v) for v in VISITS]
    packs = []
    for start in range(0,len(items),24):
        chunk = OUT / f"chunk-{start}.npz"
        items_here = items[start:start+24]
        ids_here = [item.id for item in items_here]
        if not chunk.exists():
            inputs = [(torch.tensor([item.ids]),item.position) for item in items_here]
            best, states, logits = [], [], []
            with model.session(remote=True):
                for ids,position in inputs:
                    with model.trace({"input_ids":ids,"attention_mask":torch.ones_like(ids)}) as tracer:
                        row_best, row_states, row_logits = [], [], []
                        for visit,(layer,run) in zip(VISITS,addresses):
                            for _ in tracer.iter[run]:
                                h = lenses.layers(model)[layer].input
                                if visit in CODA:
                                    scores = lenses.coda_lens(model,h,position)
                                else:
                                    scores = lenses.logit_lens(model,h[0,position])
                                assert scores.ndim==1 and torch.isfinite(scores).all().item()
                                row_best.append(scores.float().topk(10).indices.cpu())
                                if visit in MIX:
                                    row_states.append(h[0,position].float().cpu())
                                    row_logits.append(scores[:200058].cpu())
                    best.append(row_best)
                    states.append(row_states)
                    logits.append(row_logits)
                nnsight.save(best)
                nnsight.save(states)
                nnsight.save(logits)
            coda_logits = torch.stack([torch.stack(row) for row in logits])
            if coda_logits.dtype == torch.bfloat16:
                raw = coda_logits.contiguous().view(torch.int16).numpy().view(np.uint16)
            else:
                assert coda_logits.dtype == torch.float32
                raw = coda_logits.numpy()
            row_data = dict(ids=np.array(ids_here),coda_logits=raw,
                            reference_ids=torch.stack([torch.stack(row) for row in best]).numpy(),
                            states=torch.stack([torch.stack(row) for row in states]).numpy())
            temp = chunk.with_suffix(".partial.npz")
            np.savez(temp,**row_data)
            temp.replace(chunk)
        with np.load(chunk,allow_pickle=False) as pack:
            assert pack["ids"].tolist()==ids_here and pack["states"].shape==(24,3,2304)
            assert pack["coda_logits"].shape==(24,3,200058) and pack["reference_ids"].shape==(24,10,10)
            packs.append({key:pack[key] for key in pack.files})
        print(f"Validated {start+24}/72 roots",flush=True)
    combined = {k:np.concatenate([p[k] for p in packs]) for k in packs[0]}
    path = OUT / "captures.npz"
    temp = path.with_suffix(".partial.npz")
    np.savez(temp,**combined,visits=VISITS,blend_visits=MIX)
    temp.replace(path)
    receipt = dict(roots=72,seconds=time.monotonic()-started,visits=VISITS,blend_visits=MIX,
                   bank_sha256=sha(data/"questions.jsonl"),capture_sha256=sha(path),
                   coda_source_sha256=sha(SOURCE/"lenses.py"),capture_script_sha256=sha(Path(__file__)),
                   coda_logits_storage=str(combined["coda_logits"].dtype), finite_vocabulary_vectors=720,
                   ids_sha256=hashlib.sha256("\n".join(combined["ids"]).encode()).hexdigest())
    (PROJECT/"outputs/bpd-hybrid/capture.json").write_bytes((json.dumps(receipt,indent=2)+"\n").encode())
    print(json.dumps(receipt),flush=True)


if __name__=="__main__":
    main()
