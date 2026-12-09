"""Replay local Qwen3-Embedding-8B against exact Theta LAPE rows on the RTX 5080."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import struct
import time

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from transformers import AutoConfig, AutoModel, AutoTokenizer

from mechinterp.bpd.experiments.collatz_3050.streaming import sha256_file
from research.bpd_foundations.overnight3050.collect_pairs import PROMPT, validate_qwen_tokenizer, validate_tokens
from .audit_metadata import LAPE_INDEX_SHA256, audit_header, read_json
from .cuda_guard import GPU_CAP_MIB
from .native_parity import HostBudget, LOCK, stream_module_weights

ROOT = Path(__file__).parent
REGISTRATION = ROOT / "native_lape_registration.json"
QWEN_LOCK = ROOT / "qwen8b_lock.json"
THETA_STORE_SHA256 = "cec11468762c75ee42fb50ecc1a275e3705b546671613ec472113d44dc173178"


def registration_hash(reg):
    return hashlib.sha256(json.dumps(reg, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def verify_qwen(snapshot, lock_path=QWEN_LOCK):
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    for name, record in lock["files"].items():
        path = snapshot / name
        if path.stat().st_size != record["bytes"] or sha256_file(path) != record["sha256"]:
            raise ValueError(f"Qwen path differs from pinned file: {name}")
    return lock


def encode_lape(model, tokenizer, keys, device):
    terminal = validate_qwen_tokenizer(tokenizer)
    tokens = tokenizer([PROMPT + key for key in keys], padding=True, return_tensors="pt", truncation=False)
    validate_tokens(tokens, terminal)
    counts = tokens.attention_mask.sum(dim=1).tolist()
    raw = model(**tokens.to(device), use_cache=False).last_hidden_state[:, -1].float()
    if list(raw.shape) != [len(keys), model.config.hidden_size] or not torch.isfinite(raw).all():
        raise ValueError("Malformed Qwen embedding")
    prefix = raw[:, :512].cpu()
    if prefix.shape[1] != 512 or (prefix.norm(dim=1) <= 1e-12).any():
        raise ValueError("Invalid Qwen LAPE prefix")
    return F.normalize(prefix, dim=1), counts


def registered_keys(nanbeige):
    reg = json.loads(REGISTRATION.read_text(encoding="utf-8"))
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    if reg["nanbeige_revision"] != lock["revision"]:
        raise ValueError("Registration and Nanbeige checkpoint revision differ")
    index_name = "model.safetensors.index.json"
    weight_map = read_json(nanbeige / index_name, lock["files"][index_name]["sha256"])["weight_map"]
    shapes = {}
    for shard, record in lock["weights"].items():
        rows, _ = audit_header(nanbeige / shard, record, {key for key, val in weight_map.items() if val == shard})
        shapes.update({key: row["shape"] for key, row in rows.items()})
    pairs = []
    for item in reg["keys"]:
        if shapes.get(item["key"]) != item["shape"]:
            raise ValueError(f"Unexpected immutable Nanbeige tensor shape: {item['key']}")
        pairs.append(f"name: {item['key']}, shape: {tuple(item['shape'])}")
    return reg, pairs


def published_rows(theta, canonical, reg):
    index = read_json(theta / "preprocessing/lape_index.json", LAPE_INDEX_SHA256)
    config = json.loads((theta / "preprocessing/lape_config.json").read_text(encoding="utf-8"))
    if (config.get("layer_prompt"), config.get("dim"), config.get("producer_dim"), config.get("api_model")) != (
            PROMPT, 512, 4096, "qwen/qwen3-embedding-8b"):
        raise ValueError("Pinned Theta LAPE preprocessing recipe disagrees with the reference encoder")
    row_ids = [item["published_row"] for item in reg["keys"]]
    for key, row_id in zip(canonical, row_ids, strict=True):
        occurrences = [i for i, text in enumerate(index) if text == key]
        if occurrences != ([] if row_id is None else [row_id]):
            raise ValueError(f"Registered Theta LAPE row status differs for {key}")
    path = theta / "preprocessing/lape.safetensors"
    if sha256_file(path) != THETA_STORE_SHA256:
        raise ValueError("Published Theta LAPE store SHA-256 mismatch")
    with path.open("rb") as stream:
        (length,) = struct.unpack("<Q", stream.read(8))
        if not 1 < length <= 65536:
            raise ValueError("Unexpected Theta LAPE header length")
        header = json.loads(stream.read(length))["embeddings"]
        if header["shape"] != [len(index), 512] or header["dtype"] not in ("F16", "BF16", "F32"):
            raise ValueError("Unexpected published Theta LAPE shape or dtype")
        dtype = {"F16": torch.float16, "BF16": torch.bfloat16, "F32": torch.float32}[header["dtype"]]
        stride = torch.empty((), dtype=dtype).element_size() * 512
        start, end = header["data_offsets"]
        if end - start != stride * len(index) or path.stat().st_size != 8 + length + end:
            raise ValueError("Invalid published Theta LAPE data span")
        result = []
        for row_id in row_ids:
            if row_id is None:
                result.append(None)
                continue
            stream.seek(8 + length + start + stride * row_id)
            raw = bytearray(stream.read(stride))
            if len(raw) != stride:
                raise ValueError("Short published LAPE row")
            result.append(torch.frombuffer(raw, dtype=dtype).float().clone())
    return result, header["dtype"]


def load_encoder(snapshot, device, lock):
    config = AutoConfig.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    if (config.model_type, config.hidden_size, config.num_hidden_layers) != ("qwen3", 4096, 36):
        raise ValueError("Unexpected Qwen architecture")
    with torch.device("meta"):
        model = AutoModel.from_config(config, trust_remote_code=False, dtype=torch.bfloat16, attn_implementation="eager")
    model.eval().requires_grad_(False)
    model.rotary_emb = type(model.rotary_emb)(config, device=device)
    index = json.loads((snapshot / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    parameters = dict(model.named_parameters())
    prefix = "model." if "model.embed_tokens.weight" in index else ""
    expected = {prefix + name: parameter.shape for name, parameter in parameters.items()}
    if set(index) - set(expected) not in (set(), {"lm_head.weight"}) or not set(expected).issubset(index):
        raise ValueError("Qwen tensor schema differs from the native encoder")
    tensors = {}
    for shard in sorted(set(index.values())):
        shard_path = snapshot / shard
        locked = lock["files"][shard]
        with shard_path.open("rb") as stream:
            length_bytes = stream.read(8)
            (length,) = struct.unpack("<Q", length_bytes)
            if not 1 < length <= 65536:
                raise ValueError("Unexpected Qwen safetensors header size")
            header = stream.read(length)
        record = {**locked, "header_json_bytes": length, "header_sha256": hashlib.sha256(length_bytes + header).hexdigest()}
        entries, _ = audit_header(shard_path, record, {key for key, file in index.items() if file == shard})
        for key, spec in entries.items():
            if key == "lm_head.weight":
                continue
            shape = tuple(spec["shape"])
            if shape != expected[key]:
                raise ValueError(f"Qwen tensor shape differs: {key}")
            start, stop = spec["data_offsets"]
            tensors[key] = (shard, 8 + length + start, stop - start, shape)
    groups = [(prefix + "embed_tokens", model.embed_tokens)]
    groups.extend((prefix + f"layers.{i}", layer) for i, layer in enumerate(model.layers))
    groups.append((prefix + "norm", model.norm))
    return model, groups, tensors


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--nanbeige", type=Path, required=True)
    p.add_argument("--theta", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if not os.environ.get("NAN_THETA01_GUARDED_GPU") or not torch.cuda.is_available():
        p.error("Use the NAN-THETA-01 CUDA supervisor")
    started = time.monotonic()
    budget = HostBudget()
    budget.check()
    torch.set_num_threads(2)
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    if "RTX 5080" not in props.name or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expected BF16-capable RTX 5080")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(GPU_CAP_MIB * 1024**2 / props.total_memory, device)
    reg, keys = registered_keys(args.nanbeige)
    references, store_dtype = published_rows(args.theta, keys, reg)
    lock = verify_qwen(args.snapshot)
    if lock["revision"] != reg["qwen_revision"]:
        raise ValueError("Registration and Qwen checkpoint revision differ")
    tokenizer = AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True, trust_remote_code=False,
                                              padding_side="left")
    terminal = validate_qwen_tokenizer(tokenizer)
    model, groups, tensors = load_encoder(args.snapshot, device, lock)

    with torch.inference_mode(), ExitStack() as stack:
        num_bytes = stream_module_weights(groups, stack, budget, device=device, dtype=torch.bfloat16,
                                          root=args.snapshot, tensors=tensors)
        vectors, counts = encode_lape(model, tokenizer, keys, device)
        solo = reg["batch_solo_key_index"]
        isolated, _ = encode_lape(model, tokenizer, keys[solo:solo + 1], device)
        torch.cuda.synchronize()

    batch_cosine = F.cosine_similarity(vectors[solo:solo + 1], isolated).item()
    comparisons = []
    for key, item, v, target, count in zip(keys, reg["keys"], vectors, references, counts, strict=True):
        comparison = {**item, "canonical": key, "input_tokens": count}
        if target is not None:
            if not torch.isfinite(target).all() or target.norm() <= 1e-12:
                raise ValueError("Invalid published LAPE row")
            reference = F.normalize(target, dim=0)
            comparison.update({"cosine": F.cosine_similarity(v, reference, dim=0).item(),
                               "l2": (v - reference).norm().item(), "reference_norm": target.norm().item()})
        comparisons.append(comparison)
    min_cosine = min(row["cosine"] for row in comparisons if "cosine" in row)
    vector_file = args.out.with_name("vectors.npz")
    np.savez_compressed(vector_file, keys=np.array(keys), native=vectors.numpy(), solo=isolated.numpy(),
                        reference=torch.stack([v if v is not None else torch.full((512,), float("nan"))
                                               for v in references]).numpy())
    receipt = {"scope": "native LAPE numerical calibration", "revision": lock["revision"], "theta_index_sha256": LAPE_INDEX_SHA256,
               "theta_store_sha256": THETA_STORE_SHA256, "theta_store_dtype": store_dtype,
               "registration_sha256": registration_hash(reg), "qwen_lock_sha256": sha256_file(QWEN_LOCK),
               "vectors_sha256": sha256_file(vector_file), "torch": str(torch.__version__), "transformers": transformers.__version__,
               "terminal_token": terminal, "encoder_parameters": sum(t.numel() for t in model.parameters()),
               "streamed_checkpoint_bytes": num_bytes[0], "batch_vs_solo_cosine": batch_cosine,
               "minimum_published_cosine": min_cosine, "published_cosine_gate": reg["minimum_reference_cosine"],
               "batch_cosine_gate": reg["minimum_batch_solo_cosine"],
               "passed": min_cosine >= reg["minimum_reference_cosine"] and batch_cosine >= reg["minimum_batch_solo_cosine"],
               "elapsed_seconds": time.monotonic() - started, "sampled_peak_rss_bytes": budget.peak_rss,
               "minimum_sampled_available_memory_bytes": budget.min_available, "gpu": props.name,
               "peak_torch_allocated_bytes": torch.cuda.max_memory_allocated(device),
               "peak_torch_reserved_bytes": torch.cuda.max_memory_reserved(device), "rows": comparisons}
    with args.out.open("x", encoding="utf-8", newline="\n") as out:
        out.write(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    print(f"Published minimum cosine {min_cosine:.6f}; batch parity {batch_cosine:.6f}", flush=True)
    if not receipt["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
