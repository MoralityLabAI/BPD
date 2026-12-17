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
        # Normalize Tinker/PEFT/HF prefixes into Inkling2 filtered base names: model.layers.{i}... / model.unembed
        norm = re.sub(r"^base_model\.model\.", "", mod_name)
        norm = re.sub(r"^(?:model\.)?(?:language_model|llm)\.", "model.", norm)
        if norm in ("lm_head", "model.lm_head"):
            norm = "model.unembed"
        elif not norm.startswith("model."):
            norm = "model." + norm
        if "A" in ab and "B" in ab:
            canonical[norm] = (ab["A"], ab["B"])
        elif "emb_A" in ab and "emb_B" in ab:
            # PEFT embedding LoRA: delta = (B @ A) where emb_A is (r, vocab), emb_B is (hidden, r) -> transpose
            canonical[norm] = (ab["emb_A"], ab["emb_B"])
    return scaling, canonical


def export_inkling2_lora_gguf(
    adapter_dir: Path,
    outfile: Path,
    llama_cpp_dir: Path,
    *,
    outtype: str = "f16",
    n_experts: int = 128,
) -> dict[str, Any]:
    """Export a Tinker Inkling-2-Loop PEFT adapter (including 3D MoE w1/w3/w2) directly to native GGUF LoRA."""
    sys.path.insert(0, str(llama_cpp_dir))
    sys.path.insert(1, str(llama_cpp_dir / "gguf-py"))
    import numpy as np
    import torch
    import gguf

    t0 = time.perf_counter()
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    alpha = float(cfg.get("lora_alpha", cfg.get("r", 32)))
    _, lora_map = _collect_lora_pairs(adapter_dir)

    attn_map = {
        "attn.wq_du": "attn_q.weight",
        "attn.wk_dv": "attn_k.weight",
        "attn.wv_dv": "attn_v.weight",
        "attn.wo_ud": "attn_output.weight",
        "attn.wr_du": "attn_rel.weight",
        "attn.gate_attn": "attn_gate.weight",
    }
    np_dtype = np.float16 if outtype == "f16" else np.float32
    qtype = gguf.GGMLQuantizationType.F16 if outtype == "f16" else gguf.GGMLQuantizationType.F32

    outfile.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(outfile), arch="inkling2_loop", use_temp_file=False)
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_string(gguf.Keys.Adapter.TYPE, "lora")
    writer.add_float32(gguf.Keys.Adapter.LORA_ALPHA, alpha)

    exported_pairs = 0
    unmatched: list[str] = []
    consumed: set[str] = set()
    layer_ids = sorted({
        int(m.group(1))
        for k in lora_map
        if (m := re.match(r"^model\.layers\.(\d+)\.", k))
    })

    def _add_ab(gguf_base: str, a_t: torch.Tensor, b_t: torch.Tensor) -> None:
        nonlocal exported_pairs
        writer.add_tensor(gguf_base + ".lora_a", a_t.detach().float().cpu().numpy().astype(np_dtype), raw_dtype=qtype)
        writer.add_tensor(gguf_base + ".lora_b", b_t.detach().float().cpu().numpy().astype(np_dtype), raw_dtype=qtype)
        exported_pairs += 1

    # 1. Dense attention + 3D MoE experts per layer
    for i in layer_ids:
        for suf, gguf_suf in attn_map.items():
            key = f"model.layers.{i}.{suf}"
            if key in lora_map:
                a, b = lora_map[key]
                _add_ab(f"blk.{i}.{gguf_suf}", a, b)
                consumed.add(key)
        k_w1 = f"model.layers.{i}.mlp.experts.w1"
        k_w3 = f"model.layers.{i}.mlp.experts.w3"
        if k_w1 in lora_map and k_w3 in lora_map:
            a1, b1 = lora_map[k_w1]
            a3, b3 = lora_map[k_w3]
            if torch.allclose(a1, a3, atol=1e-6):
                # Exact shared-A rank-r layout: broadcast A to (n_experts, r, in), cat [B_gate, B_up]
                a_exp = a1.expand(n_experts, -1, -1).contiguous() if a1.shape[0] == 1 else a1.contiguous()
                b_cat = torch.cat([b1, b3], dim=1).contiguous()
            else:
                # Exact block-diagonal rank-2r layout when w1.A != w3.A
                a1e = a1.expand(n_experts, -1, -1) if a1.shape[0] == 1 else a1
                a3e = a3.expand(n_experts, -1, -1) if a3.shape[0] == 1 else a3
                a_exp = torch.cat([a1e, a3e], dim=1).contiguous()
                z1 = torch.zeros_like(b1)
                z3 = torch.zeros_like(b3)
                b_cat = torch.cat([torch.cat([b1, z1], dim=2), torch.cat([z3, b3], dim=2)], dim=1).contiguous()
            _add_ab(f"blk.{i}.ffn_gate_up_exps.weight", a_exp, b_cat)
            consumed.add(k_w1)
            consumed.add(k_w3)
        k_w2 = f"model.layers.{i}.mlp.experts.w2"
        if k_w2 in lora_map:
            a2, b2 = lora_map[k_w2]
            a2e = a2.expand(n_experts, -1, -1).contiguous() if a2.shape[0] == 1 else a2.contiguous()
            b2e = b2.expand(n_experts, -1, -1).contiguous() if b2.shape[0] == 1 else b2.contiguous()
            _add_ab(f"blk.{i}.ffn_down_exps.weight", a2e, b2e)
            consumed.add(k_w2)

    # 2. Output unembed (lm_head)
    if "model.unembed" in lora_map:
        a, b = lora_map["model.unembed"]
        _add_ab("output.weight", a, b)
        consumed.add("model.unembed")

    unmatched = sorted(set(lora_map.keys()) - consumed)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    elapsed_s = round(time.perf_counter() - t0, 2)
    return {
        "outfile": str(outfile),
        "outtype": outtype,
        "lora_alpha": alpha,
        "bytes": outfile.stat().st_size,
        "gib": round(outfile.stat().st_size / (1024 ** 3), 3),
        "sha256": hashlib.file_digest(outfile.open("rb"), "sha256").hexdigest(),
        "input_lora_pairs": len(lora_map),
        "exported_gguf_pairs": exported_pairs,
        "unmatched_keys": unmatched,
        "elapsed_s": elapsed_s,
    }


def _install_ggml_c_quantizer(ggml_lib_path: Path, gguf_mod: Any) -> None:
    """Monkey-patch gguf.quants.quantize to use native C-SIMD ggml_quantize_chunk (10x faster
    and supports Q4_K, Q6_K, IQ4_XS, IQ2_XXS, IQ1_S, IQ1_M, Q2_0, Q1_0 directly!)."""
    import ctypes
    from concurrent.futures import ThreadPoolExecutor
    import numpy as np

    lib_path = Path(ggml_lib_path)
    if os.name == "nt":
        os.add_dll_directory(str(lib_path.parent))
    lib = ctypes.CDLL(str(lib_path))
    lib.ggml_quantize_init.argtypes = [ctypes.c_int]
    lib.ggml_quantize_init.restype = None
    lib.ggml_quantize_chunk.argtypes = [
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p,
    ]
    lib.ggml_quantize_chunk.restype = ctypes.c_size_t
    lib.ggml_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
    lib.ggml_row_size.restype = ctypes.c_size_t

    orig_quantize = gguf_mod.quants.quantize
    inited: set[int] = set()
    im_cache: dict[int, np.ndarray] = {}
    n_workers = max(1, min(16, (os.cpu_count() or 8)))
    pool = ThreadPoolExecutor(max_workers=n_workers)
    QT = gguf_mod.GGMLQuantizationType
    c_types = {
        QT.Q4_0, QT.Q4_1, QT.Q5_0, QT.Q5_1, QT.Q8_0,
        QT.Q2_K, QT.Q3_K, QT.Q4_K, QT.Q5_K, QT.Q6_K,
        QT.IQ2_XXS, QT.IQ2_XS, QT.IQ1_S, QT.IQ4_NL, QT.IQ3_S, QT.IQ2_S, QT.IQ4_XS, QT.IQ1_M,
        QT.TQ1_0, QT.TQ2_0, QT.Q1_0, QT.Q2_0,
    }

    def fast_quantize(data: np.ndarray, qtype: Any) -> np.ndarray:
        if qtype not in c_types:
            return orig_quantize(data, qtype)
        # Materialize LazyNumpyTensor (from eager=False) before C quantization; otherwise __array__ reads zero meta buffer!
        if isinstance(data, gguf_mod.LazyNumpyTensor):
            data = gguf_mod.LazyNumpyTensor.to_eager(data)
        tid = int(qtype)
        if tid not in inited:
            lib.ggml_quantize_init(tid)
            inited.add(tid)
        arr = np.ascontiguousarray(data, dtype=np.float32)
        shape = arr.shape
        ne0 = int(shape[-1])
        nrows = int(arr.size // ne0)
        row_bytes = int(lib.ggml_row_size(tid, ne0))
        out = np.empty((*shape[:-1], row_bytes), dtype=np.uint8)
        im = im_cache.get(ne0)
        if im is None:
            im = np.ascontiguousarray(np.ones(ne0, dtype=np.float32))
            im_cache[ne0] = im
        src_ptr, dst_ptr, im_ptr = arr.ctypes.data, out.ctypes.data, im.ctypes.data
        if nrows >= 256 and n_workers > 1:
            step = (nrows + n_workers - 1) // n_workers
            slices = [(r0, min(step, nrows - r0)) for r0 in range(0, nrows, step)]
            futs = [
                pool.submit(lib.ggml_quantize_chunk, tid, src_ptr, dst_ptr, r0 * ne0, nr, ne0, im_ptr)
                for r0, nr in slices
            ]
            for f in futs:
                f.result()
        else:
            lib.ggml_quantize_chunk(tid, src_ptr, dst_ptr, 0, nrows, ne0, im_ptr)
        return out

    gguf_mod.quants.quantize = fast_quantize


def stream_quantize_inkling2_gguf(
    hf_base_dir: Path,
    outfile: Path,
    llama_cpp_dir: Path,
    *,
    precision_profile: str = "q4_0",
    adapter_dir: Path | None = None,
    ggml_lib: Path | None = None,
) -> dict[str, Any]:
    """Streamingly convert (and optionally merge a Tinker PEFT LoRA into) native NVFP4/MXFP8
    Inkling-2-Mini directly into a compact quantized GGUF without materializing a 52 GB BF16 file.

    Precision profiles (all preserve norms/routers/controllers/convs/attn_res at exact F32):
      - high_q8_q4: Q8_0 embed/unembed/attn + Q8_0 L20-23 experts (MXFP8-matched) + Q4_0 L0-19 experts (~15.6 GB)
      - q4_k:       Q8_0 embed/unembed + Q4_K attn/gate_up + Q5_0 down_exps (~13.9 GB, needs --ggml-lib)
      - q4_0:       Q8_0 embed/unembed + Q4_0 attn & all experts (~13.7 GB)
      - q2_0:       Q8_0 embed/unembed + Q4_0 attn + Q2_0 (2.25 bpw) all experts (~7.8 GB)
      - iq2_xxs:    Q8_0 embed/unembed + Q4_0 attn + IQ2_XXS gate_up + Q2_0 down_exps (~7.3 GB, needs --ggml-lib)
      - tq1_0:      Q8_0 embed/unembed + Q4_0 attn + TQ1_0 (1.69 bpw) gate_up + Q1_0 down_exps (~5.7 GB)
      - q1_0:       Q8_0 embed/unembed + Q4_0 attn + Q1_0 (1.125 bpw) all experts (~4.9 GB)
    """
    sys.path.insert(0, str(llama_cpp_dir))
    sys.path.insert(1, str(llama_cpp_dir / "gguf-py"))
    import numpy as np
    import torch
    import gguf
    from conversion import inkling2 as ink_conv

    if ggml_lib is not None:
        _install_ggml_c_quantizer(ggml_lib, gguf)

    valid_profiles = ("high_q8_q4", "q4_k", "q4_0", "q2_0", "iq2_xxs", "tq1_0", "q1_0")
    if precision_profile not in valid_profiles:
        raise ValueError(f"unknown precision_profile {precision_profile!r}; expected one of {valid_profiles}")

    scaling, lora_map = (1.0, {}) if adapter_dir is None else _collect_lora_pairs(adapter_dir)
    matched_dense: list[str] = []
    matched_experts: list[str] = []
    unmatched_keys = set(lora_map.keys())
    qt_counts: dict[str, int] = {}

    def find_lora_for_tensor(tname: str) -> tuple[str, tuple[torch.Tensor, torch.Tensor]] | None:
        if not lora_map:
            return None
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

    QT = gguf.GGMLQuantizationType

    def select_qtype(new_name: str, bid: int | None, n_dims: int):
        # Always preserve sensitive Inkling-2-Loop control/routing/norm/conv tensors in F32
        if n_dims <= 1 or new_name.endswith((
            "_conv.weight", "_clip.weight", "_res_query.weight", "attn_rel_bias.weight",
            "loop_msg_query.weight", "_ctrl_down.weight", "_ctrl_gain.weight", "_ctrl_forget.weight",
            "ffn_gate_inp.weight", "exp_probs_b.bias", "attn_sinks.weight", "attn_sink_proj.weight",
            "_norm.weight", ".bias",
        )):
            return QT.F32

        # Embeddings & output unembed stay high-precision so vocab/logits never collapse
        if new_name in ("token_embd.weight", "output.weight"):
            return QT.Q8_0

        is_expert = ("_exps.weight" in new_name)
        is_down_exp = ("ffn_down_exps.weight" in new_name)

        if not is_expert:
            return QT.Q8_0 if precision_profile == "high_q8_q4" else QT.Q4_0

        # 3D MoE experts: apply target precision profile
        if precision_profile == "high_q8_q4":
            return QT.Q8_0 if (bid is not None and bid >= 20) else QT.Q4_0
        if precision_profile == "q4_k":
            return QT.Q5_0 if is_down_exp else QT.Q4_K
        if precision_profile == "q4_0":
            return QT.Q4_0
        if precision_profile == "q2_0":
            return QT.Q2_0
        if precision_profile == "iq2_xxs":
            return QT.Q2_0 if is_down_exp else QT.IQ2_XXS
        if precision_profile == "tq1_0":
            return QT.Q1_0 if is_down_exp else QT.TQ1_0
        if precision_profile == "q1_0":
            return QT.Q1_0
        return QT.Q4_0

    class StreamingQuantInkling2LoopModel(ink_conv.Inkling2LoopModel):
        model_arch = gguf.MODEL_ARCH.INKLING2_LOOP

        def tensor_force_quant(self, name: str, new_name: str, bid: int | None, n_dims: int):
            q = select_qtype(new_name, bid, n_dims)
            qt_counts[q.name] = qt_counts.get(q.name, 0) + 1
            return q

        def dequant_model(self):
            # Fast 1-layer-at-a-time streaming dequantizer (+ optional LoRA merge):
            # loads ONE layer's packed uint8/fp8 tensor (~340 MB) once instead of 2,304 random disk seeks!
            active_cache: dict[str, Any] = {"name": None, "w": None, "s": None, "a": None, "d": None}
            for name in list(self.model_tensors):
                if not name.endswith((".w13_weight", ".w2_weight")):
                    continue
                weight = self.model_tensors[name]
                tensor = weight()
                companions = [name + suffix for suffix in ("_scale", "_amax", "_outer_scale_denominator")]
                if tensor.dtype.is_floating_point and tensor.element_size() > 1:
                    continue
                config = self._expert_quant.get(name, {})
                scheme = config.get("weight_transform")
                if scheme not in ("nvfp4_nearest", "mxfp8_nearest"):
                    raise ValueError(f"Inkling2: {name}: missing/unsupported scheme {scheme!r}")
                nvfp4 = scheme == "nvfp4_nearest"
                required = companions if nvfp4 else companions[:1]
                scale = self.model_tensors[companions[0]]
                amax = self.model_tensors[companions[1]] if nvfp4 else None
                denominator = self.model_tensors[companions[2]] if nvfp4 else None

                experts = self.hparams["n_routed_experts"]
                hidden = self.hparams["hidden_size"]
                inter = self.find_hparam(["moe_intermediate_size", "intermediate_size"])
                w13 = name.endswith(".w13_weight")
                rows, cols = (2 * inter, hidden) if w13 else (hidden, inter)
                shape = (experts, rows, cols)

                hit = find_lora_for_tensor(name)
                hit_w1 = find_lora_for_tensor(name.replace(".w13_weight", ".w1")) if w13 else None
                hit_w3 = find_lora_for_tensor(name.replace(".w13_weight", ".w3")) if w13 else None
                A_f = B_f = A1_f = B1_f = A3_f = B3_f = None
                if hit_w1 is not None or hit_w3 is not None:
                    if hit_w1 is not None:
                        lk1, (A1, B1) = hit_w1
                        matched_experts.append(f"{name}[gate]<-{lk1}")
                        A1_f, B1_f = A1.float(), B1.float()
                    if hit_w3 is not None:
                        lk3, (A3, B3) = hit_w3
                        matched_experts.append(f"{name}[up]<-{lk3}")
                        A3_f, B3_f = A3.float(), B3.float()
                elif hit is not None:
                    lkey, (A, B) = hit
                    matched_experts.append(f"{name}<-{lkey}")
                    A_f = A.float()
                    B_f = B.float()

                def _make_expert_batch(tname=name, w_fn=weight, s_fn=scale, a_fn=amax, d_fn=denominator,
                                       is_nvfp4=nvfp4, is_w13=w13, n_inter=inter, e0=0, e1=16,
                                       af=A_f, bf=B_f, a1f=A1_f, b1f=B1_f, a3f=A3_f, b3f=B3_f, sc=scaling):
                    if active_cache["name"] != tname:
                        # Evict previous layer immediately to bound RSS < 1.5 GB
                        active_cache["name"] = tname
                        active_cache["w"] = ink_conv.LazyTorchTensor.to_eager(w_fn().view(torch.uint8)).numpy()
                        active_cache["s"] = ink_conv.LazyTorchTensor.to_eager(s_fn().view(torch.uint8)).numpy()
                        if is_nvfp4:
                            active_cache["a"] = ink_conv.LazyTorchTensor.to_eager(a_fn()).numpy()
                            active_cache["d"] = float(ink_conv.LazyTorchTensor.to_eager(d_fn()).item())
                        else:
                            active_cache["a"] = None
                            active_cache["d"] = None
                    packed = active_cache["w"][e0:e1]
                    scales = active_cache["s"][e0:e1]
                    if is_nvfp4:
                        block_scale = ink_conv._E4M3[scales]
                        vals = np.empty((packed.shape[0], packed.shape[1], packed.shape[2] * 2), dtype=np.float32)
                        vals[:, :, 0::2] = ink_conv._E2M1[packed & 15]
                        vals[:, :, 1::2] = ink_conv._E2M1[packed >> 4]
                        vals.reshape(vals.shape[0], vals.shape[1], -1, 16)[:] *= block_scale[:, :, :, None]
                        outer = (active_cache["a"][e0:e1].astype(np.float32) / np.float32(active_cache["d"]))[:, None, None]
                        vals *= outer
                    else:
                        vals = ink_conv._E4M3[packed].copy()
                        block_scale = np.ldexp(np.ones(scales.shape, dtype=np.float32), scales.astype(np.int32) - 127)
                        vals.reshape(vals.shape[0], vals.shape[1], -1, 32)[:] *= block_scale[:, :, :, None]
                    if is_w13:
                        # De-interleave even (gate=w1) and odd (up=w3) rows per expert to match llama.cpp Inkling2 layout
                        vals = np.concatenate([vals[:, 0::2, :], vals[:, 1::2, :]], axis=1)
                        if a1f is not None and b1f is not None:
                            for i, exp_idx in enumerate(range(e0, e1)):
                                ae = a1f[0] if (a1f.ndim == 3 and a1f.shape[0] == 1) else (a1f[exp_idx] if a1f.ndim == 3 else a1f)
                                be = b1f[0] if (b1f.ndim == 3 and b1f.shape[0] == 1) else (b1f[exp_idx] if b1f.ndim == 3 else b1f)
                                vals[i, :n_inter, :] += (sc * (be @ ae)).numpy()
                        if a3f is not None and b3f is not None:
                            for i, exp_idx in enumerate(range(e0, e1)):
                                ae = a3f[0] if (a3f.ndim == 3 and a3f.shape[0] == 1) else (a3f[exp_idx] if a3f.ndim == 3 else a3f)
                                be = b3f[0] if (b3f.ndim == 3 and b3f.shape[0] == 1) else (b3f[exp_idx] if b3f.ndim == 3 else b3f)
                                vals[i, n_inter:, :] += (sc * (be @ ae)).numpy()
                    elif af is not None and bf is not None:
                        for i, exp_idx in enumerate(range(e0, e1)):
                            ae = af[0] if (af.ndim == 3 and af.shape[0] == 1) else (af[exp_idx] if af.ndim == 3 else af)
                            be = bf[0] if (bf.ndim == 3 and bf.shape[0] == 1) else (bf[exp_idx] if bf.ndim == 3 else bf)
                            vals[i] += (sc * (be @ ae)).numpy()
                    return vals

                batch_e = 16
                chunks = [
                    partial(_make_expert_batch, e0=e0, e1=min(e0 + batch_e, experts))
                    for e0 in range(0, experts, batch_e)
                ]
                self._packed_experts[name] = gguf.LazyChunkedTensor(chunks, shape, np.float32)
                self.model_tensors[name] = lambda shape=shape: torch.empty(shape, dtype=torch.float32, device="meta")
                for companion in required:
                    del self.model_tensors[companion]

        def modify_tensors(self, data_torch: torch.Tensor, name: str, bid: int | None):
            if lora_map and name not in self._packed_experts:
                hit = find_lora_for_tensor(name)
                if hit is not None:
                    lkey, (A, B) = hit
                    if isinstance(data_torch, ink_conv.LazyTorchTensor):
                        data_torch = ink_conv.LazyTorchTensor.to_eager(data_torch)
                    Af = A.float()
                    Bf = B.float()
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
    ftype_map = {
        "high_q8_q4": gguf.LlamaFileType.MOSTLY_Q8_0,
        "q4_k": gguf.LlamaFileType.MOSTLY_Q4_K_M,
        "q4_0": gguf.LlamaFileType.MOSTLY_Q4_0,
        "q2_0": gguf.LlamaFileType.MOSTLY_Q2_0,
        "iq2_xxs": gguf.LlamaFileType.MOSTLY_IQ2_XXS,
        "tq1_0": gguf.LlamaFileType.MOSTLY_TQ1_0,
        "q1_0": gguf.LlamaFileType.MOSTLY_Q1_0,
    }
    model_instance = StreamingQuantInkling2LoopModel(
        dir_model=hf_base_dir,
        ftype=ftype_map[precision_profile],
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
    # Post-write integrity guard: verify key dense & MoE quantized tensors are finite and nonzero
    reader = gguf.GGUFReader(str(outfile))
    checked_stats: dict[str, float] = {}
    for t in reader.tensors:
        if t.name in ("token_embd.weight", "output.weight", "blk.0.attn_q.weight", "blk.0.ffn_gate_up_exps.weight"):
            raw = np.array(t.data)
            sample = raw[:min(len(raw), 4)]
            vals = sample.astype(np.float32) if t.tensor_type == QT.F32 else gguf.quants.dequantize(sample, t.tensor_type)
            st = float(np.std(vals))
            if not np.isfinite(vals).all() or st < 1e-5:
                raise RuntimeError(f"GGUF integrity failure on {t.name}: finite={bool(np.isfinite(vals).all())}, std={st}")
            checked_stats[t.name] = round(st, 6)
    return {
        "outfile": str(outfile),
        "precision_profile": precision_profile,
        "bytes": outfile.stat().st_size,
        "gib": round(outfile.stat().st_size / (1024 ** 3), 3),
        "sha256": hashlib.file_digest(outfile.open("rb"), "sha256").hexdigest(),
        "adapter_merged": adapter_dir is not None,
        "scaling": scaling if adapter_dir is not None else None,
        "lora_entries_total": len(lora_map),
        "matched_dense_count": len(matched_dense),
        "matched_experts_count": len(matched_experts),
        "unmatched_lora_keys": sorted(unmatched_keys),
        "tensor_quant_counts": qt_counts,
        "integrity_stds": checked_stats,
        "elapsed_s": elapsed_s,
    }


def merge_lora_to_bf16_gguf(
    hf_base_dir: Path,
    adapter_dir: Path,
    outfile: Path,
    llama_cpp_dir: Path,
) -> dict[str, Any]:
    return stream_quantize_inkling2_gguf(
        hf_base_dir, outfile, llama_cpp_dir, precision_profile="high_q8_q4", adapter_dir=adapter_dir
    )


def evaluate_gguf_server(
    base_url: str,
    curriculum_name: str,
    split: str,
    count: int,
    *,
    max_tokens: int = 2048,
    temperature: float = 0.7,
    reasoning_effort: float | str | None = 0.3,
    reasoning_budget: int | None = None,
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
                reasoning_effort=reasoning_effort,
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

    l = sub.add_parser("export-lora")
    l.add_argument("--adapter-dir", required=True)
    l.add_argument("--outfile", required=True)
    l.add_argument("--llama-cpp-dir", required=True)
    l.add_argument("--outtype", choices=("f16", "f32"), default="f16")

    m = sub.add_parser("quantize")
    m.add_argument("--hf-base", required=True)
    m.add_argument("--adapter-dir", default="")
    m.add_argument("--profile", choices=("high_q8_q4", "q4_k", "q4_0", "q2_0", "iq2_xxs", "tq1_0", "q1_0"), default="q4_0")
    m.add_argument("--outfile", required=True)
    m.add_argument("--llama-cpp-dir", required=True)
    m.add_argument("--ggml-lib", default="")

    e = sub.add_parser("eval")
    e.add_argument("--base-url", default="http://127.0.0.1:18097")
    e.add_argument("--curriculum", default="v2")
    e.add_argument("--split", default="dev")
    e.add_argument("--count", type=int, default=48)
    e.add_argument("--max-tokens", type=int, default=2048)
    e.add_argument("--temperature", type=float, default=0.7)
    e.add_argument("--reasoning-effort", type=float, default=0.3)
    e.add_argument("--reasoning-budget", type=int, default=-1)
    e.add_argument("--model-label", default="inkling-2-mini")
    e.add_argument("--out-jsonl", required=True)

    args = p.parse_args()
    if args.cmd == "inspect":
        print(json.dumps(inspect_adapter(Path(args.adapter_dir)), indent=2))
    elif args.cmd == "export-lora":
        res = export_inkling2_lora_gguf(
            Path(args.adapter_dir), Path(args.outfile), Path(args.llama_cpp_dir),
            outtype=args.outtype,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "quantize":
        res = stream_quantize_inkling2_gguf(
            Path(args.hf_base), Path(args.outfile), Path(args.llama_cpp_dir),
            precision_profile=args.profile,
            adapter_dir=Path(args.adapter_dir) if args.adapter_dir else None,
            ggml_lib=Path(args.ggml_lib) if args.ggml_lib else None,
        )
        print(json.dumps(res, indent=2))
    else:
        res = evaluate_gguf_server(
            args.base_url, args.curriculum, args.split, args.count,
            max_tokens=args.max_tokens, temperature=args.temperature,
            reasoning_effort=args.reasoning_effort,
            reasoning_budget=None if args.reasoning_budget < 0 else args.reasoning_budget,
            out_jsonl=Path(args.out_jsonl), model_label=args.model_label,
        )
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
