"""Produce the registered recurrent-weight metadata vectors with frozen embedders."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import time

import numpy as np

from research.bpd_foundations.overnight3050.collect_pairs import PROMPT
from research.bpd_foundations.wemm_theta01.run_nan_theta_wemm import sha256_file


WEIGHT = "gru.weight_hh_l0"
SHAPE = (96, 32)
KEYS = {"recurrent": f"name: {WEIGHT}, shape: {SHAPE}",
        "wrong_readout": f"name: readout.projection.weight, shape: {SHAPE}"}
TEXTS = {name: PROMPT + key for name, key in KEYS.items()}


def write_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def qwen(snapshot, output):
    import torch
    import transformers
    from transformers import AutoTokenizer

    from research.bpd_foundations.nan_theta01.native_lape import (
        HostBudget, encode_lape, load_encoder, stream_module_weights, verify_qwen,
    )
    from research.bpd_foundations.wemm_theta01.run_theta_baseline import qualify_cuda

    output.mkdir()
    started = time.monotonic()
    lock = verify_qwen(snapshot)
    device = qualify_cuda()
    budget = HostBudget()
    budget.check()
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False, padding_side="left",
    )
    model, groups, tensors = load_encoder(snapshot, device, lock)
    with torch.inference_mode(), ExitStack() as stack:
        read = stream_module_weights(groups, stack, budget, device=device, dtype=torch.bfloat16,
                                     root=snapshot, tensors=tensors)
        vectors, counts = encode_lape(model, tokenizer, KEYS.values(), device)
        torch.cuda.synchronize()
    vectors_path = output / "vectors.npz"
    np.savez(vectors_path, **dict(zip(KEYS, vectors.numpy(), strict=True)))
    write_json(output / "metrics.json", {
        "source_revision": lock["revision"], "texts": TEXTS, "input_tokens": dict(zip(KEYS, counts, strict=True)),
        "vectors_sha256": sha256_file(vectors_path), "checkpoint_bytes_read": read[0],
        "peak_torch_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_sampled_host_rss_bytes": budget.peak_rss, "minimum_sampled_available_memory_bytes": budget.min_available,
        "transformers": transformers.__version__, "torch": str(torch.__version__),
        "seconds": time.monotonic() - started,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prompts = sub.add_parser("prompts")
    prompts.add_argument("output", type=Path)
    native = sub.add_parser("qwen")
    native.add_argument("snapshot", type=Path)
    native.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "prompts":
        write_json(args.output, TEXTS)
    else:
        qwen(args.snapshot, args.output)


if __name__ == "__main__":
    main()
