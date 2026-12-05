"""Freeze independent NDIF-native donor controls using SWL01 training/calibration only."""
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

for v in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[v] = "2"
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/swl01/ndif-fit"
BANK = ROOT / "outputs/swl01/bank"
sys.path.insert(0, str(ROOT / "work/swl01-source/tournament/storyworld_sae"))
sys.path.insert(0, str(ROOT / "outputs/submission"))
from gym import analyze, capture_ndif, intervene
import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def capture_batch(model, inputs, addresses):
    import nnsight
    import torch
    import lenses
    tensors = [torch.tensor([row],dtype=torch.long) for row in inputs]
    vectors = []
    with model.session(remote=True):
        for tokens in tensors:
            with model.trace({"input_ids":tokens,"attention_mask":torch.ones_like(tokens)}) as tracer:
                states = []
                for layer, invocation in addresses:
                    for _ in tracer.iter[invocation]:
                        state = lenses.layers(model)[layer].input[0,-1]
                        states.append(state.float().cpu())
            vectors.append(states)
        nnsight.save(vectors)
    return np.stack([np.stack([v.numpy() for v in row]) for row in vectors])


def main():
    credential = Path(sys.argv[1])
    setting = next(line for line in credential.read_text().splitlines() if "set_default_api_key(" in line)
    os.environ["NDIF_API_KEY"] = re.search(r"\b[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}\b",setting).group()
    os.environ.update(NDIF_HOST="https://api.ndif.us", HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
    import nnsight
    import lenses
    from nnsight import TransformersModel
    from transformers import AutoTokenizer
    nnsight.register(lenses)
    OUT.mkdir(parents=True,exist_ok=True)
    bank_file = BANK/"public/train_calibration.jsonl"
    assert sha(bank_file) == json.loads((BANK/"manifest.json").read_bytes())["files"]["public\\train_calibration.jsonl"]
    rows = capture_ndif.read_public_rows(bank_file)
    assert {r["split"] for r in rows} == {"train","calibration"} and len(rows)==64
    name = "thinkingmachines/Inkling-2-Mini"
    tok = AutoTokenizer.from_pretrained(name,local_files_only=True)
    ids,metadata = capture_ndif.tokenize_rows(rows,tok)
    model = TransformersModel(name)
    records = capture_ndif.visit_records(model.config.text_config,[12,42,47])
    addresses = [(r["physical_layer"],r["pass"]) for r in records]
    batches,seconds = [],[]
    tmp = ROOT/"work/ndif-fit-restart"
    tmp.mkdir(exist_ok=True)
    for start in range(0,64,16):
        leaf = tmp / f"training-{start}.npz"
        if leaf.is_file():
            with np.load(leaf) as part:
                assert part["bank"].item()==sha(bank_file) and part["program"].item()==sha(Path(__file__))
                vectors,duration = part["vectors"],float(part["seconds"])
        else:
            t0 = time.monotonic()
            vectors = capture_batch(model,ids[start:start+16],addresses)
            duration = time.monotonic()-t0
            assert vectors.shape == (16,3,2304) and np.isfinite(vectors).all()
            np.savez(leaf, vectors=vectors,seconds=duration,bank=sha(bank_file),program=sha(Path(__file__)))
        batches.append(vectors)
        seconds.append(duration)
        print(f"NDIF train/cal {start+16}/64", flush=True)
    capture_ndif.write_capture(OUT,np.concatenate(batches),dict(complete=True,expected_cases=64,rows=metadata,
        visits=records,model_id=name,checkpoint_sha256=None,requested_revision=None,
        observed_config_revision=getattr(model.config.text_config,"_commit_hash",None),read_policy="last prompt token",
        hook_path="first positional layer input at final prompt token",
        tokenizer_sha256=capture_ndif.tokenizer_fingerprint(tok),source_sha256=sha(Path(__file__)),
        batch_seconds=seconds,execution="NDIF pretrained", training_bank_sha256=sha(bank_file)))
    fitted=OUT/"frozen"
    targs=BANK/"evaluator/train_calibration_targets.npz"
    analyze.fit(OUT/"capture.npz",OUT/"manifest.json",targs,fitted,n_features=32,k=4,steps=96,rank=8,ridge=1.,seed=177)
    intervene.select_features(fitted,OUT/"capture.npz",OUT/"manifest.json",OUT/"feature-selection.json",
                              visit=12,targets=targs,target_name="p_A_xor_C",feature_count=4)
    print("NDIF feature selection frozen",flush=True)


if __name__=="__main__":
    main()
