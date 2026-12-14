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


def qwen(snapshot, output, cpu, keys=KEYS):
    import torch
    import transformers
    from transformers import AutoTokenizer

    from research.bpd_foundations.nan_theta01.native_lape import (
        HostBudget, encode_lape, load_encoder, stream_module_weights, verify_qwen,
    )
    from research.bpd_foundations.wemm_theta01.run_nan_theta_wemm import ARCHIVE
    from research.bpd_foundations.wemm_theta01.run_theta_baseline import qualify_cuda

    output.mkdir()
    started = time.monotonic()
    torch.set_num_threads(2)
    lock = verify_qwen(snapshot)
    device = torch.device("cpu") if cpu else qualify_cuda()
    budget = HostBudget()
    budget.check()
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False, padding_side="left",
    )
    model, groups, tensors = load_encoder(snapshot, device, lock)
    archive_meta = json.loads((ARCHIVE / "parity.json").read_text(encoding="utf-8"))
    calibration = ARCHIVE / "vectors.npz"
    if not archive_meta["passed"] or archive_meta["vectors_sha256"] != sha256_file(calibration):
        raise ValueError("The source Qwen parity vectors differ from their receipt")
    with np.load(calibration, allow_pickle=False) as stored:
        parity_key = str(stored["keys"][0])
        parity_reference = torch.from_numpy(stored["native"][0].copy())
    with torch.inference_mode(), ExitStack() as stack:
        read = stream_module_weights(groups, stack, budget, device=device, dtype=torch.bfloat16,
                                     root=snapshot, tensors=tensors)
        encoded = [encode_lape(model, tokenizer, [key], device) for key in keys.values()]
        vectors = torch.cat([vector for vector, _ in encoded])
        counts = [count for _, (count,) in encoded]
        parity, _ = encode_lape(model, tokenizer, [parity_key], device)
        if not cpu:
            torch.cuda.synchronize()
    cosine = float(torch.nn.functional.cosine_similarity(parity[0], parity_reference, dim=0))
    if not 0.995 <= cosine <= 1.000001:
        raise ValueError(f"New Qwen runtime failed archived LAPE parity: cosine={cosine}")
    vectors_path = output / "vectors.npz"
    np.savez(vectors_path, **dict(zip(keys, vectors.numpy(), strict=True)))
    write_json(output / "metrics.json", {
        "source_revision": lock["revision"], "texts": {name: PROMPT + key for name, key in keys.items()},
        "input_tokens": dict(zip(keys, counts, strict=True)),
        "vectors_sha256": sha256_file(vectors_path), "checkpoint_bytes_read": read[0],
        "device": str(device), "arithmetic_dtype": "BF16",
        "calibration_key": parity_key, "cosine_vs_archived_qwen": cosine,
        "peak_torch_cuda_allocated_bytes": 0 if cpu else torch.cuda.max_memory_allocated(device),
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
    native.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if args.command == "prompts":
        write_json(args.output, TEXTS)
    else:
        qwen(args.snapshot, args.output, args.cpu)


if __name__ == "__main__":
    main()
