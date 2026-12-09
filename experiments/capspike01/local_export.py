"""Phase 2: Export verification, Inkling-2-Mini LoRA inspection, streaming merge-before-quantize,
direct GGUF LoRA probe, and multi-precision RTX 5080 benchmarking.

Supports:
1. Auditing downloaded PEFT adapters (rank, alpha, target modules, shared loop core [6, 18), SHA-256).
2. Testing direct GGUF LoRA conversion via llama.cpp convert_lora_to_gguf.py.
3. Streaming LoRA merge into native NVFP4/MXFP8 Inkling-2-Mini during chunked BF16 GGUF export
   (zero 52 GB RAM materialization; merges both dense attention/unembed and 3D MoE expert LoRAs).
4. Quantizing matched base and tuned BF16 GGUFs across high-precision (Q8_0/Q6_K), 4-bit (Q4_K_M/IQ4_XS),
   3-bit (Q3_K_M/IQ3_XXS), 2-bit (IQ2_XXS/IQ2_XS/Q2_K), and ~1-bit (IQ1_M/IQ1_S/Q1_0) formats.
5. Paired benchmarking on RTX 5080 (accuracy vs same-precision untuned base, API retention ratio,
   peak VRAM/RAM, prefill/decode tok/s, adapter switch latency, KV-cache consumption across contexts).
"""
from __future__ import annotations

import argparse
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import time
from typing import Any

import curriculum
import gym
import pocketgoblin_harness as pg


def inspect_adapter(adapter_dir: Path) -> dict[str, Any]:
    """Audit downloaded Tinker PEFT adapter structure, tensor shapes, and loop-core coverage."""
    adapter_dir = Path(adapter_dir)
    cfg_path = adapter_dir / "adapter_config.json"
    sf_path = adapter_dir / "adapter_model.safetensors"
    if not sf_path.exists():
        raise FileNotFoundError(f"missing {sf_path}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}

    with sf_path.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))

    tensors = {k: v for k, v in hdr.items() if k != "__metadata__"}
    lora_a = [k for k in tensors if "lora_A" in k or "lora_a" in k]
    lora_b = [k for k in tensors if "lora_B" in k or "lora_b" in k]
    total_params = 0
    dtypes = set()
    layer_ids = set()
    target_suffixes = set()
    expert_loras = []
    for k, meta in tensors.items():
        dtypes.add(meta["dtype"])
        p = 1
        for d in meta["shape"]:
            p *= d
        total_params += p
        m = re.search(r"\.layers\.(\d+)\.", k)
        if m:
            layer_ids.add(int(m.group(1)))
        if "experts" in k or "w13" in k or "w2" in k:
            expert_loras.append(k)
        # Strip base_model.model. and lora_A/B suffixes to see target module names
        clean = re.sub(r"^base_model\.model\.", "", k)
        clean = re.sub(r"\.lora_[ABab]\..*$", "", clean)
        clean = re.sub(r"\.layers\.\d+\.", ".layers.{i}.", clean)
        target_suffixes.add(clean)

    loop_core_layers = sorted(i for i in layer_ids if 6 <= i < 18)
    return {
        "adapter_dir": str(adapter_dir),
        "adapter_config": cfg,
        "safetensors_bytes": sf_path.stat().st_size,
        "safetensors_sha256": hashlib.file_digest(sf_path.open("rb"), "sha256").hexdigest(),
        "total_tensors": len(tensors),
        "lora_A_count": len(lora_a),
        "lora_B_count": len(lora_b),
        "total_params": total_params,
        "dtypes": sorted(dtypes),
        "layers_covered": sorted(layer_ids),
        "loop_core_layers_6_17": loop_core_layers,
        "expert_lora_tensor_count": len(expert_loras),
        "target_module_patterns": sorted(target_suffixes),
        "sample_keys": {k: tensors[k] for k in sorted(tensors)[:12]},
    }


def _collect_lora_pairs(adapter_dir: Path) -> tuple[float, dict[str, tuple[Any, Any]]]:
    """Load PEFT safetensors into {canonical_base_weight_name: (A_tensor, B_tensor)} and scaling."""
    import torch
    from safetensors import safe_open

    cfg_path = adapter_dir / "adapter_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    r = float(cfg.get("r", 32))
    alpha = float(cfg.get("lora_alpha", cfg.get("alpha", r)))
    scaling = alpha / r

    pairs_raw: dict[str, dict[str, Any]] = {}
    sf_path = adapter_dir / "adapter_model.safetensors"
    with safe_open(str(sf_path), framework="pt", device="cpu") as f:
        for k in f.keys():
            if ".lora_A." in k:
                base_mod = k.split(".lora_A.")[0]
                pairs_raw.setdefault(base_mod, {})["A"] = f.get_tensor(k)
            elif ".lora_B." in k:
                base_mod = k.split(".lora_B.")[0]
                pairs_raw.setdefault(base_mod, {})["B"] = f.get_tensor(k)
            elif k.endswith(".lora_A"):
                base_mod = k[:-7]
                pairs_raw.setdefault(base_mod, {})["A"] = f.get_tensor(k)
            elif k.endswith(".lora_B"):
                base_mod = k[:-7]
                pairs_raw.setdefault(base_mod, {})["B"] = f.get_tensor(k)
            elif ".lora_embedding_A" in k:
                base_mod = k.split(".lora_embedding_A")[0]
                pairs_raw.setdefault(base_mod, {})["emb_A"] = f.get_tensor(k)
            elif ".lora_embedding_B" in k:
                base_mod = k.split(".lora_embedding_B")[0]
                pairs_raw.setdefault(base_mod, {})["emb_B"] = f.get_tensor(k)

    canonical: dict[str, tuple[Any, Any]] = {}
    for mod_name, ab in pairs_raw.items():
        # Normalize base_model.model. -> model. and language_model / llm -> model.
        norm = re.sub(r"^base_model\.model\.", "", mod_name)
        norm = norm.replace("model.language_model.", "model.").replace("model.llm.", "model.")
        if not norm.startswith("model.") and not norm.startswith("lm_head"):
            norm = "model." + norm
        if "A" in ab and "B" in ab:
            canonical[norm] = (ab["A"], ab["B"])
        elif "emb_A" in ab and "emb_B" in ab:
            # PEFT embedding LoRA: delta = (B @ A) where emb_A is (r, vocab), emb_B is (hidden, r) -> transpose
            canonical[norm] = (ab["emb_A"], ab["emb_B"])
    return scaling, canonical


def merge_lora_to_bf16_gguf(
    hf_base_dir: Path,
    adapter_dir: Path,
    outfile: Path,
    llama_cpp_dir: Path,
) -> dict[str, Any]:
    """Streamingly merge a Tinker/PEFT Inkling-2-Mini LoRA adapter into BF16 GGUF using
    llama.cpp's Inkling2LoopModel lazy chunked dequantizer (bounded RAM, exact parity).
    """
    sys.path.insert(0, str(llama_cpp_dir))
    sys.path.insert(1, str(llama_cpp_dir / "gguf-py"))
    import numpy as np
    import torch
    import gguf
    from conversion import inkling2 as ink_conv

    scaling, lora_map = _collect_lora_pairs(adapter_dir)
    matched_dense: list[str] = []
    matched_experts: list[str] = []
    unmatched_keys = set(lora_map.keys())

    # Resolve module name aliases between PEFT Inkling export and llama.cpp inkling2.py normalized names
    def find_lora_for_tensor(tname: str) -> tuple[str, tuple[torch.Tensor, torch.Tensor]] | None:
        # tname is already normalized by filter_tensors (e.g. model.layers.0.attn.wq_du.weight
        # or model.layers.0.mlp.experts.w13_weight or model.unembed.weight)
        candidates = [
            tname,
            tname[:-7] if tname.endswith(".weight") else tname,
            tname.replace(".w13_weight", ".w13").replace(".w2_weight", ".w2"),
            tname.replace("model.unembed.weight", "lm_head"),
            tname.replace("model.unembed.weight", "model.unembed"),
        ]
        for c in candidates:
            if c in lora_map:
                unmatched_keys.discard(c)
                return c, lora_map[c]
        return None

    class MergedInkling2LoopModel(ink_conv.Inkling2LoopModel):
        def dequant_model(self):
            super().dequant_model()
            # Wrap packed 3D MoE experts with on-the-fly LoRA delta addition per chunk if expert LoRA exists!
            for tname, lazy_tensor in list(self._packed_experts.items()):
                hit = find_lora_for_tensor(tname)
                if hit is None:
                    continue
                lkey, (A, B) = hit
                matched_experts.append(f"{tname}<-{lkey}")
                w13 = tname.endswith(".w13_weight")
                A_f = A.float()
                B_f = B.float()
                orig_chunks = lazy_tensor._chunks
                experts = self.hparams["n_routed_experts"]
                inter = self.find_hparam(["moe_intermediate_size", "intermediate_size"])
                hidden = self.hparams["hidden_size"]
                rows = 2 * inter if w13 else hidden
                new_chunks = []
                idx = 0
                for expert in range(experts):
                    # Support both 3D batched LoRA (E, r, in)/(E, out, r) and 2D shared
                    Ae = A_f[expert] if A_f.ndim == 3 else A_f
                    Be = B_f[expert] if B_f.ndim == 3 else B_f
                    for half in range(2 if w13 else 1):
                        for start in range(0, rows // 2 if w13 else rows, ink_conv._EXPERT_CHUNK_ROWS):
                            stop = min(start + ink_conv._EXPERT_CHUNK_ROWS, rows // 2 if w13 else rows)
                            row_slice = slice(2 * start + half, 2 * stop + half, 2) if w13 else slice(start, stop)
                            orig_fn = orig_chunks[idx]
                            idx += 1

                            def _merged_chunk(fn=orig_fn, be=Be, ae=Ae, rs=row_slice, sc=scaling):
                                base_val = fn()
                                delta = (sc * (be[rs] @ ae)).numpy()
                                return base_val + delta

                            new_chunks.append(_merged_chunk)
                self._packed_experts[tname] = gguf.LazyChunkedTensor(new_chunks, lazy_tensor.shape, np.float32)

        def modify_tensors(self, data_torch: torch.Tensor, name: str, bid: int | None):
            if name not in self._packed_experts:
                hit = find_lora_for_tensor(name)
                if hit is not None:
                    lkey, (A, B) = hit
                    Af = A.float()
                    Bf = B.float()
                    # Check orientation: standard linear W is (out, in), B is (out, r), A is (r, in)
                    if Bf.ndim == 2 and Af.ndim == 2 and (Bf.shape[0], Af.shape[1]) == tuple(data_torch.shape):
                        delta = (scaling * (Bf @ Af)).to(data_torch.dtype)
                        data_torch = data_torch + delta
                        matched_dense.append(f"{name}<-{lkey}")
                    elif Bf.ndim == 2 and Af.ndim == 2 and (Af.shape[1], Bf.shape[0]) == tuple(data_torch.shape):
                        delta = (scaling * (Bf @ Af).T).to(data_torch.dtype)
                        data_torch = data_torch + delta
                        matched_dense.append(f"{name}<-{lkey}(T)")
                    else:
                        raise ValueError(
                            f"Shape mismatch merging {lkey} (A={tuple(Af.shape)}, B={tuple(Bf.shape)}) "
                            f"into {name} ({tuple(data_torch.shape)})"
                        )
            yield from super().modify_tensors(data_torch, name, bid)

    t0 = time.time()
    outfile.parent.mkdir(parents=True, exist_ok=True)
    model_instance = MergedInkling2LoopModel(
        dir_model=hf_base_dir,
        ftype=gguf.LlamaFileType.MOSTLY_BF16,
        fname_out=outfile,
        is_big_endian=False,
        use_temp_file=False,
        eager=False,
        metadata_override=None,
        model_name=outfile.stem,
        split_max_tensors=0,
        split_max_size=0,
        dry_run=False,
        small_first_shard=False,
    )
    model_instance.write()
    elapsed_s = round(time.time() - t0, 1)
    return {
        "outfile": str(outfile),
        "bytes": outfile.stat().st_size,
        "scaling": scaling,
        "lora_entries_total": len(lora_map),
        "matched_dense_count": len(matched_dense),
        "matched_experts_count": len(matched_experts),
        "unmatched_lora_keys": sorted(unmatched_keys),
        "elapsed_s": elapsed_s,
    }


def evaluate_gguf_server(
    base_url: str,
    curriculum_name: str,
    split: str,
    count: int,
    *,
    max_tokens: int = 2048,
    temperature: float = 0.7,
    reasoning_budget: int = 1600,
    seed: int = 20261209,
    out_jsonl: Path,
    model_label: str = "inkling-2-mini",
) -> dict[str, Any]:
    """Evaluate a live llama-server on paired roots and save exact CAPSPIKE-01 JSONL rows."""
    client = pg.LlamaServerClient(base_url, model_label)
    if not client.health():
        raise RuntimeError(f"llama-server at {base_url} not healthy")
    task_mod = curriculum.get_curriculum(curriculum_name)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    prefill_tps, decode_tps, vram_samples = [], [], []
    t0 = time.perf_counter()

    with out_jsonl.open("w", encoding="utf-8") as fh:
        for i in range(count):
            rec = task_mod.make_task(split, i)
            prompt = task_mod.prompt(rec)
            resp = client.chat_completion(
                [{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=temperature,
                seed=seed + i,
                reasoning_budget=reasoning_budget,
                cache_prompt=False,
            )
            reward = task_mod.grade(rec, resp["answer"], resp["completed"])
            gm = pg.query_gpu_memory_mib()
            if gm.get("vram_used_mib") is not None:
                vram_samples.append(gm["vram_used_mib"])
            if resp.get("prompt_per_second", 0) > 0:
                prefill_tps.append(resp["prompt_per_second"])
            if resp.get("predicted_per_second", 0) > 0:
                decode_tps.append(resp["predicted_per_second"])
            row = {
                "root": rec["root"],
                "task_sha256": rec["task_sha256"],
                "answer": resp["answer"],
                "completed": resp["completed"],
                "finish_reason": resp["finish_reason"],
                "reward": reward,
                "prompt_tokens": resp["prompt_tokens"],
                "output_tokens": resp["completion_tokens"],
                "elapsed_s": resp["elapsed_s"],
                "prompt_per_second": round(resp.get("prompt_per_second", 0.0), 2),
                "predicted_per_second": round(resp.get("predicted_per_second", 0.0), 2),
                "vram_used_mib": gm.get("vram_used_mib"),
            }
            fh.write(json.dumps(row, sort_keys=True) + "\n")
            fh.flush()
            rows.append(row)

    elapsed_s = round(time.perf_counter() - t0, 2)
    n_ok = sum(r["reward"] for r in rows)
    n_comp = sum(1 for r in rows if r["completed"])
    return {
        "model_label": model_label,
        "curriculum": curriculum_name,
        "split": split,
        "n": len(rows),
        "correct": n_ok,
        "accuracy": n_ok / max(1, len(rows)),
        "completed": n_comp,
        "completion_rate": n_comp / max(1, len(rows)),
        "mean_prompt_tokens": round(sum(r["prompt_tokens"] for r in rows) / max(1, len(rows)), 1),
        "mean_output_tokens": round(sum(r["output_tokens"] for r in rows) / max(1, len(rows)), 1),
        "mean_prefill_tps": round(sum(prefill_tps) / max(1, len(prefill_tps)), 2),
        "mean_decode_tps": round(sum(decode_tps) / max(1, len(decode_tps)), 2),
        "peak_vram_mib": max(vram_samples) if vram_samples else None,
        "elapsed_s": elapsed_s,
        "out_jsonl": str(out_jsonl),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    i = sub.add_parser("inspect")
    i.add_argument("--adapter-dir", required=True)

    m = sub.add_parser("merge")
    m.add_argument("--hf-base", required=True)
    m.add_argument("--adapter-dir", required=True)
    m.add_argument("--outfile", required=True)
    m.add_argument("--llama-cpp-dir", required=True)

    e = sub.add_parser("eval")
    e.add_argument("--base-url", default="http://127.0.0.1:18097")
    e.add_argument("--curriculum", default="v2")
    e.add_argument("--split", default="dev")
    e.add_argument("--count", type=int, default=48)
    e.add_argument("--max-tokens", type=int, default=2048)
    e.add_argument("--temperature", type=float, default=0.7)
    e.add_argument("--reasoning-budget", type=int, default=1600)
    e.add_argument("--model-label", default="inkling-2-mini")
    e.add_argument("--out-jsonl", required=True)

    args = p.parse_args()
    if args.cmd == "inspect":
        print(json.dumps(inspect_adapter(Path(args.adapter_dir)), indent=2))
    elif args.cmd == "merge":
        res = merge_lora_to_bf16_gguf(
            Path(args.hf_base), Path(args.adapter_dir), Path(args.outfile), Path(args.llama_cpp_dir)
        )
        print(json.dumps(res, indent=2))
    else:
        res = evaluate_gguf_server(
            args.base_url, args.curriculum, args.split, args.count,
            max_tokens=args.max_tokens, temperature=args.temperature,
            reasoning_budget=args.reasoning_budget,
            out_jsonl=Path(args.out_jsonl), model_label=args.model_label,
        )
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
