"""Replay the native routing gym on its eight development prompts, with no training."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

parser = argparse.ArgumentParser()
parser.add_argument("previous", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
out = args.output.resolve()
out.mkdir(parents=True, exist_ok=False)
gym = args.previous / "outputs/LoopedTransformers"
sys.path[:0] = [str(args.previous / "work/gpu-research-packages"), str(gym)]
os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1", HF_DEACTIVATE_ASYNC_LOAD="1")
import torch
from safetensors import safe_open
from transformers import AutoTokenizer
from research_gym.inkling_routing_01 import checkpoint as ck, local

def write(name, data):
    (out / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")

start = time.monotonic()
torch.set_num_threads(6)
torch.backends.cuda.matmul.allow_tf32 = False
weights = Path("D:/models/inkling-2-mini") / ck.WEIGHTS
snapshot = args.previous / "work/bpd-site17/snapshot"
tok_path = Path.home() / ".cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
plan = local.plan(None, 8)
plan["primary_contrast"] = "absolute native Q beta3 shift for zero_2027 minus equal source-L2 random coordinate, by pass"
plan["delayed_endpoint"] = "final native top-1 and clean-reference log probability"
plan["scope"] = "paired descriptive development pilot, no confirmation claim"
write("plan.json", plan)
print("Loading the frozen native Inkling routing gym on", torch.cuda.get_device_name(), flush=True)
tokenizer = AutoTokenizer.from_pretrained(tok_path, local_files_only=True)
failures = []
with safe_open(weights, framework="pt", device="cpu") as shard:
    model, packed = ck.load_model(snapshot, shard, "cuda")
    print("Loaded frozen checkpoint on CUDA", packed, flush=True)
    with (out / "records.jsonl").open("x", encoding="utf-8") as log:
        for root, prompt in plan["root_prompts"].items():
            try:
                rows = local.probe(model, tokenizer, prompt, root, [2, 3], "cuda", out)
                for row in rows:
                    log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()
                print(root, len(rows), "rows", flush=True)
            except Exception:
                failures.append(dict(root=root, traceback=traceback.format_exc()))
                write("failures.json", failures)
                print(root, failures[-1]["traceback"].splitlines()[-1], flush=True)
                if isinstance(sys.exc_info()[1], torch.OutOfMemoryError):
                    break
write("failures.json", failures)
write("runtime.json", dict(seconds=time.monotonic()-start, peak_cuda_allocated=torch.cuda.max_memory_allocated(),
                           gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), packed_keys=packed,
                           source_sha256={n:hashlib.sha256((gym/"research_gym/inkling_routing_01"/n).read_bytes()).hexdigest()
                                          for n in ("core.py","checkpoint.py","local.py","hooks.py")}))
sys.exit(int(bool(failures)))
