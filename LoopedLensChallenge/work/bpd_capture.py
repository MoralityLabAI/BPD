"""Capture the six public-development read positions and the fixed native head controls on NDIF."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
PREVIOUS = PROJECT.parents[1] / "2026-12-04/deadline-saturday-dec-5-7-59"
SOURCE = PROJECT / "outputs/submission"
OUTPUT = PROJECT / "work/bpd-dev"
TRAINED_VISITS = [11, 17, 23, 29, 35, 41]
VISITS = TRAINED_VISITS + [44, 45, 46, 47]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("credential", type=Path)
    args = parser.parse_args()
    setting = next(line for line in args.credential.read_text().splitlines() if "set_default_api_key(" in line)
    key = re.search(r"\b[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}\b", setting).group()
    data = PREVIOUS / "work/diagnostics/development/inputs"
    reg = json.loads((PROJECT / "outputs/original-local-freeze.json").read_bytes())
    assert sha(data / "questions.jsonl") == reg["data"]["development/inputs"]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    os.environ.update(NDIF_API_KEY=key, NDIF_HOST="https://api.ndif.us", DATASET_NAME="development",
                      MODEL_ID="thinkingmachines/Inkling-2-Mini", DATASET_PATH=str(data),
                      OUTPUT_DIR=str(OUTPUT), HF_HUB_DISABLE_IMPLICIT_TOKEN="1", PYTHONUTF8="1")
    for var in ("HF_TOKEN", "OPENAI_API_KEY", "OPENROUTER_API_KEY", "TINKER_API_KEY"):
        os.environ.pop(var, None)
    sys.path.insert(0, str(SOURCE))
    import nnsight
    import torch
    from nnsight import TransformersModel
    from transformers import AutoTokenizer
    import lenses
    import questions
    t0 = time.monotonic()
    nnsight.register(lenses)
    tokenizer = AutoTokenizer.from_pretrained(os.environ["MODEL_ID"])
    items = questions.load(tokenizer)
    assert len(items) == 72
    model = TransformersModel(os.environ["MODEL_ID"])
    addresses = [lenses.visit_address(model.config.text_config, visit) for visit in VISITS]
    inputs = [(torch.tensor([item.ids]), item.position) for item in items]
    best = []
    states = []
    with model.session(remote=True):
        for ids, position in inputs:
            with model.trace({"input_ids": ids, "attention_mask": torch.ones_like(ids)}) as tracer:
                row_states = []
                row_tokens = []
                for j, (layer, run) in enumerate(addresses):
                    for _ in tracer.iter[run]:
                        h = lenses.layers(model)[layer].input[0, position]
                        if j < 6:
                            row_states.append(h.float().cpu())
                        scores = lenses.logit_lens(model, h).float()
                        assert torch.isfinite(scores).all().item()
                        row_tokens.append(scores.topk(10).indices.cpu())
            best.append(row_tokens)
            states.append(row_states)
        nnsight.save(best)
        nnsight.save(states)
    x = np.stack([np.stack([v.numpy() for v in row]) for row in states])
    ids = np.array([item.id for item in items])
    tok = np.stack([np.stack([v.numpy() for v in row]) for row in best])
    assert x.shape == (72, 6, 2304) and np.isfinite(x).all()
    assert tok.shape == (72, 10, 10) and (tok >= 0).all()
    temp = OUTPUT / "captures.partial.npz"
    np.savez(temp, states=x, ids=ids, visits=np.array(TRAINED_VISITS), native_top=tok, native_visits=VISITS)
    temp.replace(OUTPUT / "captures.npz")
    receipt = {"seconds": time.monotonic()-t0, "roots": len(items), "visits": VISITS,
               "activation": "pre-layer .input[0, position]", "finite_native_vocabulary_vectors": 720,
               "ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
               "bank_sha256": sha(data/"questions.jsonl"), "capture_sha256": sha(OUTPUT/"captures.npz")}
    (OUTPUT / "capture.json").write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
