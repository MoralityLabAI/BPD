"""Exact Live 26.4B Pipelined HTTP-Range Streaming Evaluator (Stock vs Goodfire QK-Neurons).

Executes BOTH `thinkingmachines/Inkling-2-Mini@5703cc20` AND
`Goodfire/Inkling-2-Mini-QK-Neurons@272377ff` on the exact same frozen prompts in a SINGLE
layer-by-layer HTTP-Range stream over the shared official `model-00001-of-00001.safetensors`
shard (`NVFP4` L0..L19 + `MXFP8` L20..L23 + `BF16` dense/embed/unembed), with:
  - 0 MiB discrete GPU VRAM (strictly CPU-only; CUDA never initialized)
  - 0 B persistent model weights written to disk (all layers streamed & discarded in RAM)
  - $0.00 paid compute, no deletion, no unqualified quantization
  - Full cryptographic integrity checks:
      * `qk_neurons.safetensors` full SHA-256 == a11dc8f0f66ef98c9e60aaa6fd549e503d0407eb69c5ce6f994f5a7aa8118f80
      * `model-00001-of-00001.safetensors` header SHA-256 == 4b1fa8297cb1a0f6484c707bef69e7f0f81d08325ccf2c5b25b86d528f64acf2
      * `model-00001-of-00001.safetensors` remote file size == 19,526,019,168 bytes
  - Varlen unpadded batching: tokenwise ops (RMSNorm, linear projections, MoE gate & experts)
    execute as batched GEMMs across all tokens (sharing each dequantized expert ONCE between
    Stock and QK-Neurons!), while sequence ops (sconv, dynamic sconv, attention) execute per
    prompt slice `[s:e]` with ZERO padding tokens -> mathematically identical to batch=1!
  - Background thread-pool layer prefetch (overlaps network download of visit t+1 with CPU
    compute of visit t) + per-chunk retry with byte-exact length checks.
  - Captures complete LSA visit/block interfaces across all 48 visits (v0..v47), plus BOTH
    position `-1` (`Answer: ` bare options) and position `-2` (`Answer:` space-prefixed options)
    full-vocab 200,058-way logits!
  - NEVER touches `conf_split_sealed.jsonl`!
"""
from __future__ import annotations

import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import argparse
import concurrent.futures
import gc
import hashlib
import json
import math
import struct
import sys
import threading
import time
from pathlib import Path
from typing import Any

import requests
import torch
import torch.nn.functional as F
from safetensors.torch import load as st_load_bytes

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from inkling2_mmap_runner import (
    dequantize_mxfp8_expert,
    dequantize_nvfp4_expert,
    l2_clip,
    rms_norm,
    rms_norm_unweighted,
    softcap,
)

STOCK_REPO = "thinkingmachines/Inkling-2-Mini"
STOCK_REV = "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c"
STOCK_URL = f"https://huggingface.co/{STOCK_REPO}/resolve/{STOCK_REV}/model-00001-of-00001.safetensors"
STOCK_EXPECTED_BYTES = 19_526_019_168
STOCK_EXPECTED_HDR_SHA256 = "4b1fa8297cb1a0f6484c707bef69e7f0f81d08325ccf2c5b25b86d528f64acf2"

QK_REPO = "Goodfire/Inkling-2-Mini-QK-Neurons"
QK_REV = "272377ffb77459d7a369b01a90b8f3e68657ed00"
QK_URL = f"https://huggingface.co/{QK_REPO}/resolve/{QK_REV}/qk_neurons.safetensors"
QK_EXPECTED_BYTES = 956_707_376
QK_EXPECTED_SHA256 = "a11dc8f0f66ef98c9e60aaa6fd549e503d0407eb69c5ce6f994f5a7aa8118f80"

OUTLIER_COORD = 2027
GLOBAL_LAYERS = {5, 11, 17, 23}
D_MODEL = 2304
N_QH = 24
N_KVH = 8
HEAD_DIM = 128
M_NEURONS = 256
N_KV_GROUPS = N_QH // N_KVH

# Thread-local persistent keep-alive requests.Session
_TLS = threading.local()


def _get_session() -> requests.Session:
    s = getattr(_TLS, "session", None)
    if s is None:
        s = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16, max_retries=0)
        s.mount("https://", adapter)
        s.headers.update({"User-Agent": "BPD-Goodfire-Inky01-StreamEval/1.0"})
        _TLS.session = s
    return s


def _load_hf_token(token_file: str | None = None) -> str | None:
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"].strip()
    if token_file and os.path.isfile(token_file):
        t = Path(token_file).read_text(encoding="utf-8").strip()
        if t:
            return t
    return None


def fetch_range(
    url: str,
    start: int,
    end: int,
    hf_token: str | None = None,
    retries: int = 6,
    timeout: int = 90,
) -> bytes:
    """Fetch inclusive byte range [start, end] with strict length & 206 checks."""
    expected = end - start + 1
    headers = {"Range": f"bytes={start}-{end}"}
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            sess = _get_session()
            with sess.get(url, headers=headers, timeout=timeout, stream=False) as r:
                if r.status_code not in (200, 206):
                    raise IOError(f"HTTP {r.status_code} for {start}-{end}")
                data = r.content
                if len(data) != expected:
                    raise IOError(f"Short read {len(data)} != {expected} for {start}-{end}")
                return data
        except Exception as e:
            last_err = e
            # Reset session on connection error
            _TLS.session = None
            time.sleep(min(20.0, 1.5 * (2 ** attempt)))
    raise RuntimeError(f"Range fetch failed {start}-{end} on {url}: {last_err}")


def fetch_range_parallel(
    url: str,
    start: int,
    end: int,
    hf_token: str | None = None,
    chunk_bytes: int = 16 * 1024 * 1024,
    workers: int = 6,
) -> bytearray:
    """Download [start, end] inclusive in parallel chunks into a single pre-allocated bytearray."""
    total = end - start + 1
    if total <= chunk_bytes:
        return bytearray(fetch_range(url, start, end, hf_token=hf_token))
    out = bytearray(total)
    ranges = []
    pos = 0
    while pos < total:
        sz = min(chunk_bytes, total - pos)
        ranges.append((pos, start + pos, start + pos + sz - 1))
        pos += sz

    def _dl(item: tuple[int, int, int]) -> None:
        off, s, e = item
        buf = fetch_range(url, s, e, hf_token=hf_token)
        out[off : off + len(buf)] = buf

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, len(ranges))) as ex:
        list(ex.map(_dl, ranges))
    return out


def fetch_safetensors_header(url: str, hf_token: str | None = None) -> tuple[int, dict[str, Any], str]:
    prefix = fetch_range(url, 0, 7, hf_token=hf_token)
    hdr_len = struct.unpack("<Q", prefix)[0]
    hdr_bytes = fetch_range(url, 8, 8 + hdr_len - 1, hf_token=hf_token)
    hdr = json.loads(hdr_bytes.decode("utf-8"))
    hdr.pop("__metadata__", None)
    return 8 + hdr_len, hdr, hashlib.sha256(hdr_bytes).hexdigest()


def decode_tensor_from_buf(buf: bytes | bytearray | memoryview, dtype_str: str, shape: tuple[int, ...]) -> torch.Tensor:
    mv = buf if isinstance(buf, bytearray) else bytearray(buf)
    if dtype_str == "BF16":
        return torch.frombuffer(mv, dtype=torch.bfloat16).reshape(shape)
    if dtype_str == "F32":
        return torch.frombuffer(mv, dtype=torch.float32).reshape(shape)
    if dtype_str == "U8":
        return torch.frombuffer(mv, dtype=torch.uint8).reshape(shape)
    if dtype_str == "F8_E4M3":
        return torch.frombuffer(mv, dtype=torch.float8_e4m3fn).reshape(shape)
    if dtype_str == "F16":
        return torch.frombuffer(mv, dtype=torch.float16).reshape(shape)
    raise ValueError(f"Unsupported safetensors dtype: {dtype_str}")


def download_and_verify_qk_neurons(hf_token: str | None = None, workers: int = 8) -> dict[str, torch.Tensor]:
    t0 = time.perf_counter()
    print(f"[QK] Downloading {QK_URL} ({QK_EXPECTED_BYTES/1e6:.1f} MB) into RAM...", flush=True)
    buf = fetch_range_parallel(QK_URL, 0, QK_EXPECTED_BYTES - 1, hf_token=hf_token, chunk_bytes=16 * 1024 * 1024, workers=workers)
    digest = hashlib.sha256(buf).hexdigest()
    if digest != QK_EXPECTED_SHA256:
        raise RuntimeError(f"QK-Neurons SHA-256 mismatch! got {digest}, expected {QK_EXPECTED_SHA256}")
    sd = st_load_bytes(bytes(buf))
    del buf
    gc.collect()
    print(f"[QK] Verified SHA-256 {digest[:16]}... ({len(sd)} tensors) in {time.perf_counter()-t0:.1f}s", flush=True)
    return sd


def fetch_stock_layer_tensors(
    base_off: int,
    hdr: dict[str, Any],
    li: int,
    hf_token: str | None = None,
    workers: int = 6,
) -> tuple[dict[str, torch.Tensor], int]:
    """Fetch ALL LLM-only tensors for physical layer `li` (skips model.visual.*)."""
    pref = f"model.llm.layers.{li}."
    keys = [k for k in hdr if k.startswith(pref)]
    # Sort largest first so big MoE chunks start downloading immediately
    keys.sort(key=lambda k: -(hdr[k]["data_offsets"][1] - hdr[k]["data_offsets"][0]))
    total_bytes = sum(hdr[k]["data_offsets"][1] - hdr[k]["data_offsets"][0] for k in keys)

    def _fetch_one(k: str) -> tuple[str, torch.Tensor]:
        m = hdr[k]
        s, e = m["data_offsets"]
        sz = e - s
        if sz >= 32 * 1024 * 1024:
            raw = fetch_range_parallel(STOCK_URL, base_off + s, base_off + e - 1, hf_token=hf_token, chunk_bytes=16 * 1024 * 1024, workers=3)
        else:
            raw = fetch_range(STOCK_URL, base_off + s, base_off + e - 1, hf_token=hf_token)
        return k, decode_tensor_from_buf(raw, m["dtype"], tuple(m["shape"]))

    tensors: dict[str, torch.Tensor] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for k, t in ex.map(_fetch_one, keys):
            tensors[k] = t
    return tensors, total_bytes


def fetch_embed_rows(
    base_off: int,
    hdr: dict[str, Any],
    unique_ids: list[int],
    hf_token: str | None = None,
    workers: int = 8,
) -> dict[int, torch.Tensor]:
    """Fetch only the required token embedding rows via tiny parallel HTTP Range requests."""
    m = hdr["model.llm.embed.weight"]
    s0 = base_off + m["data_offsets"][0]
    row_bytes = m["shape"][1] * 2  # BF16

    # Coalesce adjacent token IDs to reduce round trips
    ids_sorted = sorted(set(unique_ids))
    groups: list[list[int]] = []
    for tid in ids_sorted:
        if groups and tid <= groups[-1][-1] + 4:
            groups[-1].append(tid)
        else:
            groups.append([tid])

    def _dl_group(grp: list[int]) -> list[tuple[int, torch.Tensor]]:
        lo, hi = grp[0], grp[-1]
        raw = fetch_range(STOCK_URL, s0 + lo * row_bytes, s0 + (hi + 1) * row_bytes - 1, hf_token=hf_token)
        out = []
        for tid in grp:
            rel = (tid - lo) * row_bytes
            t = torch.frombuffer(bytearray(raw[rel : rel + row_bytes]), dtype=torch.bfloat16).clone()
            out.append((tid, t))
        return out

    table: dict[int, torch.Tensor] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for pairs in ex.map(_dl_group, groups):
            for tid, t in pairs:
                table[tid] = t
    return table


# ---------------------------------------------------------------------------
# Varlen-batched exact Inkling-2-Mini forward primitives
# ---------------------------------------------------------------------------

def block_attn_res_varlen(
    block_states: torch.Tensor,   # [N, M, H] bf16/f32
    partial: torch.Tensor,        # [N, H] bf16/f32
    query: torch.Tensor,          # [n_q, H] or [H] f32
    hidden_size: int,
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Exact mirror of Inkling2LoopBlockAttentionResidual on flat [N, H] tokens."""
    stacked = torch.cat([block_states.float(), partial.float().unsqueeze(1)], dim=1)  # [N, M+1, H]
    stacked = rms_norm_unweighted(stacked, eps=1e-6)
    q = query.float().view(-1, hidden_size)  # [n_q, H]
    # scores: [N, n_q, M+1]
    scores = torch.einsum("qh,nmh->nqm", q, stacked) * (hidden_size ** -0.5)
    w = F.softmax(scores, dim=-1, dtype=torch.float32)
    out = torch.einsum("nqm,nmh->nqh", w, stacked)  # [N, n_q, H]
    return [out[:, i, :] for i in range(out.shape[1])], w


def message_attn_res_varlen(
    prev_blocks: torch.Tensor,    # [N, M, H]
    prev_partial: torch.Tensor,   # [N, H]
    query4: torch.Tensor,         # [4, H] f32
    hidden_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    stacked = torch.cat([prev_blocks.float(), prev_partial.float().unsqueeze(1)], dim=1)
    stacked = rms_norm_unweighted(stacked, eps=1e-6)
    scores = torch.einsum("qh,nmh->nqm", query4.float(), stacked) * (hidden_size ** -0.5)
    w = F.softmax(scores, dim=-1, dtype=torch.float32)
    out = torch.einsum("nqm,nmh->nqh", w, stacked)  # [N, 4, H]
    return out, w


def message_gate_varlen(
    h: torch.Tensor,
    msg: torch.Tensor,
    w_down: torch.Tensor,
    w_forget: torch.Tensor,
    w_gain: torch.Tensor,
    rms_eps: float,
) -> torch.Tensor:
    hf, mf = h.float(), msg.float()
    cat = torch.cat([rms_norm_unweighted(hf, rms_eps), rms_norm_unweighted(mf, rms_eps)], dim=-1)
    z = F.linear(cat.to(w_down.dtype), w_down).float()
    fg = torch.tanh(F.linear(z, w_forget.float()))
    mg = torch.tanh(F.linear(z, w_gain.float()))
    return (1.0 - fg) * hf + mg * mf


def short_conv_varlen(
    x: torch.Tensor,              # [N, C]
    weight: torch.Tensor,         # [C, 1, K]
    cu_seqlens: list[int],
    sconv_k: int,
) -> torch.Tensor:
    """Exact unpadded per-sequence ShortConvolution matching Inkling2LoopShortConvolution."""
    dt = x.dtype
    w = weight.squeeze(1).float()  # [C, K]
    w_conv = w.unsqueeze(1)
    pad = w.shape[-1] - 1
    scale = 1.0 / math.sqrt(sconv_k + 1)
    out_all = torch.empty_like(x, dtype=torch.float32)
    for i in range(len(cu_seqlens) - 1):
        s, e = cu_seqlens[i], cu_seqlens[i + 1]
        seq_len = e - s
        xf = x[s:e].float().transpose(0, 1).unsqueeze(0)  # [1, C, T]
        o = F.conv1d(xf, w_conv, padding=pad, groups=w.shape[0])[:, :, :seq_len]
        out_all[s:e] = (o.squeeze(0).transpose(0, 1) + x[s:e].float()) * scale
    return out_all.to(dt)


def dynamic_short_conv_varlen(
    x: torch.Tensor,              # [N, H_kv * D]
    dyn_in: torch.Tensor,         # [N, H_model]
    static_w: torch.Tensor,       # [K, H_kv * D]
    proj_w: torch.Tensor,         # [H_kv * K, H_model]
    cu_seqlens: list[int],
    num_heads: int,
    sconv_k: int,
) -> torch.Tensor:
    """Exact unpadded per-sequence DynamicShortConvolution."""
    dt = x.dtype
    hdim = x.shape[1]
    k = sconv_k
    dyn_all = F.linear(dyn_in.to(proj_w.dtype), proj_w).float().view(-1, num_heads, 1, k)
    sw = static_w.float().T.view(num_heads, -1, k)  # [H_kv, D, K]
    scale = 1.0 / math.sqrt(2 * k + 1)
    out_all = torch.empty_like(x, dtype=torch.float32)
    for i in range(len(cu_seqlens) - 1):
        s, e = cu_seqlens[i], cu_seqlens[i + 1]
        T = e - s
        xf = x[s:e].float().unsqueeze(0)  # [1, T, hdim]
        ctx = F.pad(xf.transpose(1, 2), (k - 1, 0))[..., -(T + k - 1) :]
        windows = ctx.unfold(-1, k, 1).flip(-1).transpose(1, 2).reshape(T, num_heads, -1, k)
        w = sw.unsqueeze(0) + dyn_all[s:e]
        o = (windows * w).sum(-1).reshape(T, hdim)
        out_all[s:e] = (o + x[s:e].float()) * scale
    return out_all.to(dt)


def _qk_neuron_proj(
    x: torch.Tensor,              # [N, H]
    w: torch.Tensor,              # [nh * M, H]
    b: torch.Tensor,              # [nh * M]
    dec: torch.Tensor,            # [nh, M, hd]
    nh: int,
    m_per_head: int,
    hd: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    z_flat = F.relu(F.linear(x.to(w.dtype), w, b))
    # Chunk BMM if N is large to limit temp memory
    N = z_flat.shape[0]
    out = torch.empty((N, nh * hd), dtype=x.dtype, device=x.device)
    chunk = 4096
    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        zc = z_flat[s:e].view(e - s, nh, m_per_head).transpose(0, 1)  # [nh, c, M]
        oc = torch.bmm(zc, dec).transpose(0, 1).reshape(e - s, nh * hd)
        out[s:e] = oc.to(x.dtype)
    return out, z_flat


def _attn_branch_varlen(
    q_raw: torch.Tensor,          # [N, Hq*D]
    k_raw: torch.Tensor,          # [N, Hkv*D]
    v_raw: torch.Tensor,          # [N, Hkv*D]
    q_in: torch.Tensor,           # [N, H]
    k_in: torch.Tensor,           # [N, H]
    v_in: torch.Tensor,           # [N, H]
    layer_sd: dict[str, torch.Tensor],
    pref: str,
    is_sliding: bool,
    cu_seqlens: list[int],
    cfg: dict[str, Any],
    dtype: torch.dtype,
) -> torch.Tensor:
    sconv_k = cfg["sconv_k"]
    num_heads = cfg["num_heads"]
    num_kv_heads = cfg["num_kv_heads"]
    head_dim = cfg["head_dim"]
    n_kv_groups = num_heads // num_kv_heads
    d_rel = cfg["d_rel"]
    rel_extent = cfg["rel_extent"]
    swa = cfg["sliding_window"]
    rms_eps = cfg["rms_eps"]
    qk_clip = cfg["qk_clip"]
    rel_clip = cfg["rel_clip"]
    log_floor = cfg["log_floor"]
    log_alpha = cfg["log_alpha"]

    if is_sliding:
        k_conv = short_conv_varlen(k_raw, layer_sd[f"{pref}.attn.k_sconv.weight"], cu_seqlens, sconv_k)
        v_conv = short_conv_varlen(v_raw, layer_sd[f"{pref}.attn.v_sconv.weight"], cu_seqlens, sconv_k)
    else:
        k_conv = dynamic_short_conv_varlen(
            k_raw, k_in,
            layer_sd[f"{pref}.attn.k_sconv.static_w"],
            layer_sd[f"{pref}.attn.k_sconv.weight_proj"],
            cu_seqlens, num_kv_heads, sconv_k,
        )
        v_conv = dynamic_short_conv_varlen(
            v_raw, v_in,
            layer_sd[f"{pref}.attn.v_sconv.static_w"],
            layer_sd[f"{pref}.attn.v_sconv.weight_proj"],
            cu_seqlens, num_kv_heads, sconv_k,
        )

    # Tokenwise scaling / clipping / projections
    q_scale = layer_sd[f"{pref}.attn.q_l2_clip.scale"].float()
    q_st_all = l2_clip(q_raw.view(-1, num_heads, head_dim).float() * q_scale, qk_clip).to(dtype)
    k_st_all = l2_clip(k_conv.view(-1, num_kv_heads, head_dim), qk_clip)
    v_st_all = rms_norm_unweighted(v_conv.view(-1, num_kv_heads, head_dim), rms_eps)

    wr = layer_sd[f"{pref}.attn.wr_du.weight"].to(dtype)
    r_raw = F.linear(q_in.to(dtype), wr)
    r_scale = layer_sd[f"{pref}.attn.rel_l2_clip.scale"].float()
    r_st_all = l2_clip(r_raw.view(-1, num_heads, d_rel).float() * r_scale, rel_clip).to(dtype)
    rel_proj = layer_sd[f"{pref}.attn.rel_logits_proj.proj"].to(dtype)
    sinks_all = F.linear(q_in.to(dtype), layer_sd[f"{pref}.attn.attn_sink_proj.weight"].to(dtype))  # [N, Hq]

    rel_ext = swa if is_sliding else rel_extent
    max_T = max(cu_seqlens[i + 1] - cu_seqlens[i] for i in range(len(cu_seqlens) - 1))
    pos_arange = torch.arange(max_T, dtype=torch.long)
    inv_sqrt_d = head_dim ** -0.5

    attn_cat = torch.empty((q_raw.shape[0], num_heads * head_dim), dtype=dtype)
    for i in range(len(cu_seqlens) - 1):
        s, e = cu_seqlens[i], cu_seqlens[i + 1]
        T = e - s
        q_seq = q_st_all[s:e]  # [T, Hq, D]
        r_seq = r_st_all[s:e]  # [T, Hq, d_rel]
        if not is_sliding:
            pos_f = (pos_arange[:T] + 1).float()
            tau = (1.0 + log_alpha * torch.log((pos_f / log_floor).clamp(min=1.0))).view(T, 1, 1)
            q_seq = (q_seq.float() * tau).to(dtype)
            r_seq = (r_seq.float() * tau).to(dtype)
        # Transpose to [Hq, T, D]
        q_h = q_seq.transpose(0, 1)
        k_h = k_st_all[s:e].transpose(0, 1).repeat_interleave(n_kv_groups, dim=0)
        v_h = v_st_all[s:e].transpose(0, 1).repeat_interleave(n_kv_groups, dim=0)

        rel_dist = pos_arange[:T, None] - pos_arange[None, :T]
        rel_logits = (r_seq @ rel_proj).transpose(0, 1)  # [Hq, T, rel_ext]
        g_idx = rel_dist.clamp(0, rel_ext - 1).expand(num_heads, T, T)
        pos_bias = rel_logits.gather(-1, g_idx).masked_fill((rel_dist < 0) | (rel_dist >= rel_ext), 0.0)
        bad = rel_dist < 0
        if is_sliding:
            bad = bad | (rel_dist >= swa)
        mask = torch.zeros((1, T, T), dtype=dtype).masked_fill(bad, float("-inf"))
        scores = torch.matmul(q_h, k_h.transpose(1, 2)) * inv_sqrt_d + pos_bias + mask
        sk = sinks_all[s:e].transpose(0, 1).unsqueeze(-1)  # [Hq, T, 1]
        attn_w = F.softmax(torch.cat([scores, sk], dim=-1).float(), dim=-1)[..., :-1].to(dtype)
        out_seq = torch.matmul(attn_w, v_h).transpose(0, 1).contiguous().reshape(T, num_heads * head_dim)
        attn_cat[s:e] = out_seq

    gate = torch.sigmoid(F.linear(q_in.to(dtype), layer_sd[f"{pref}.attn.gate_attn.weight"].to(dtype)).float())
    attn_cat = (attn_cat.float() * gate).to(dtype)
    attn_cat = F.linear(attn_cat, layer_sd[f"{pref}.attn.wo_ud.weight"].to(dtype))
    return short_conv_varlen(attn_cat, layer_sd[f"{pref}.attn_sconv.weight"], cu_seqlens, sconv_k)


def _moe_joint_varlen(
    flat_s: torch.Tensor,         # [N, H]
    flat_q: torch.Tensor | None,  # [N, H] or None (stock-only test)
    layer_sd: dict[str, torch.Tensor],
    pref: str,
    li: int,
    cfg: dict[str, Any],
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run MoE for Stock AND QK-Neurons sharing each dequantized expert ONCE!"""
    ep = f"{pref}.mlp.experts"
    top_k = cfg["top_k"]
    route_scale = cfg["route_scale"]
    gate_softcap = cfg["gate_softcap"]
    up_softcap = cfg["up_softcap"]
    gw = layer_sd[f"{pref}.mlp.gate.weight"].float()
    gb = layer_sd[f"{pref}.mlp.gate.bias"].float() if f"{pref}.mlp.gate.bias" in layer_sd else 0.0

    def _route(flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        r_scores = torch.sigmoid(F.linear(flat.float(), gw))
        topk_idx = torch.topk(r_scores + gb, top_k, dim=-1, sorted=False).indices
        topk_w = r_scores.gather(1, topk_idx)
        topk_w = (topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)) * route_scale
        return topk_idx, topk_w

    idx_s, w_s = _route(flat_s)
    moe_s = torch.zeros_like(flat_s, dtype=torch.float32)
    N = flat_s.shape[0]
    if flat_q is not None:
        idx_q, w_q = _route(flat_q)
        moe_q = torch.zeros_like(flat_q, dtype=torch.float32)
        active = torch.unique(torch.cat([idx_s, idx_q], dim=0)).tolist()
    else:
        idx_q = w_q = moe_q = None
        active = torch.unique(idx_s).tolist()

    w13_all = layer_sd[f"{ep}.w13_weight"]
    w2_all = layer_sd[f"{ep}.w2_weight"]
    is_nvfp4 = f"{ep}.w13_weight_amax" in layer_sd
    is_mxfp8 = (not is_nvfp4) and (f"{ep}.w13_weight_scale" in layer_sd)
    if is_nvfp4:
        s13_all = layer_sd[f"{ep}.w13_weight_scale"]
        a13_all = layer_sd[f"{ep}.w13_weight_amax"]
        d13 = layer_sd[f"{ep}.w13_weight_outer_scale_denominator"]
        s2_all = layer_sd[f"{ep}.w2_weight_scale"]
        a2_all = layer_sd[f"{ep}.w2_weight_amax"]
        d2 = layer_sd[f"{ep}.w2_weight_outer_scale_denominator"]
    elif is_mxfp8:
        s13_all = layer_sd[f"{ep}.w13_weight_scale"]
        s2_all = layer_sd[f"{ep}.w2_weight_scale"]

    # Sort indices once per expert using flattened argsort? Simple torch.where is <0.05s total per layer
    for e_id in active:
        ps, ss = torch.where(idx_s == e_id)
        if flat_q is not None:
            pq, sq = torch.where(idx_q == e_id)
        else:
            pq = sq = None
        ns = ps.numel()
        nq = pq.numel() if pq is not None else 0
        if ns == 0 and nq == 0:
            continue

        if is_nvfp4:
            w13 = dequantize_nvfp4_expert(w13_all[e_id], s13_all[e_id], a13_all[e_id], d13, dtype=dtype)
            w2 = dequantize_nvfp4_expert(w2_all[e_id], s2_all[e_id], a2_all[e_id], d2, dtype=dtype)
        elif is_mxfp8:
            w13 = dequantize_mxfp8_expert(w13_all[e_id], s13_all[e_id], dtype=dtype)
            w2 = dequantize_mxfp8_expert(w2_all[e_id], s2_all[e_id], dtype=dtype)
        else:
            w13 = w13_all[e_id].to(dtype)
            w2 = w2_all[e_id].to(dtype)

        if nq > 0 and ns > 0:
            x_cat = torch.cat([flat_s[ps], flat_q[pq]], dim=0)
            gu = F.linear(x_cat, w13)
            gf, uf = gu[..., 0::2].float(), gu[..., 1::2].float()
            act = (softcap(gf, gate_softcap) * torch.sigmoid(gf) * softcap(uf, up_softcap)).to(dtype)
            dn = F.linear(act, w2).float()
            moe_s.index_add_(0, ps, dn[:ns] * w_s[ps, ss, None])
            moe_q.index_add_(0, pq, dn[ns:] * w_q[pq, sq, None])
        elif ns > 0:
            gu = F.linear(flat_s[ps], w13)
            gf, uf = gu[..., 0::2].float(), gu[..., 1::2].float()
            act = (softcap(gf, gate_softcap) * torch.sigmoid(gf) * softcap(uf, up_softcap)).to(dtype)
            dn = F.linear(act, w2).float()
            moe_s.index_add_(0, ps, dn * w_s[ps, ss, None])
        else:
            gu = F.linear(flat_q[pq], w13)
            gf, uf = gu[..., 0::2].float(), gu[..., 1::2].float()
            act = (softcap(gf, gate_softcap) * torch.sigmoid(gf) * softcap(uf, up_softcap)).to(dtype)
            dn = F.linear(act, w2).float()
            moe_q.index_add_(0, pq, dn * w_q[pq, sq, None])

    out_s = moe_s.to(dtype)
    out_q = moe_q.to(dtype) if moe_q is not None else None
    return out_s, out_q


def run_joint_layer(
    li: int,
    layer_sd: dict[str, torch.Tensor],
    non_layer: dict[str, torch.Tensor],
    qk_sd: dict[str, torch.Tensor] | None,
    h_s: torch.Tensor,
    bs_s: torch.Tensor,
    msgs_s: torch.Tensor | None,
    xw_s: torch.Tensor | None,
    h_q: torch.Tensor | None,
    bs_q: torch.Tensor | None,
    msgs_q: torch.Tensor | None,
    xw_q: torch.Tensor | None,
    cu_seqlens: list[int],
    last_idx: torch.Tensor,
    cfg: dict[str, Any],
    dtype: torch.dtype,
    capture_traces: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, dict[str, Any]]:
    """Run one physical layer visit jointly for Stock and (optional) QK-Neurons."""
    pref = f"model.llm.layers.{li}"
    is_sliding = li in cfg["local_layer_ids"]
    is_boundary = (li % cfg["block_size"]) == 0
    rms_eps = cfg["rms_eps"]
    H = cfg["hidden_size"]
    has_q = h_q is not None and qk_sd is not None
    P = len(last_idx)

    def _prep_attn_inputs(h: torch.Tensor, bs: torch.Tensor, msgs: torch.Tensor | None):
        if li > 0:
            aq = non_layer[f"model.llm.attn_res.attn_queries.{li - 1}"]
            outs, ar_w = block_attn_res_varlen(bs, h, aq, H)
            if is_sliding:
                qh = kh = vh = outs[0]
            else:
                qh, kh, vh = outs[0], outs[1], outs[2]
            ar_last = ar_w[last_idx].detach().float().cpu()  # [P, n_q, M]
        else:
            qh = kh = vh = h
            ar_last = torch.ones((P, 1, 1), dtype=torch.float32)

        mmlp = None
        if msgs is not None:
            mq, mk, mv, mmlp = msgs.unbind(1)
            qh = message_gate_varlen(qh, mq, layer_sd[f"{pref}.controllers.attn.down_weight"], layer_sd[f"{pref}.controllers.attn.forget_weight"], layer_sd[f"{pref}.controllers.attn.gain_weight"], rms_eps)
            kh = message_gate_varlen(kh, mk, layer_sd[f"{pref}.controllers.k.down_weight"], layer_sd[f"{pref}.controllers.k.forget_weight"], layer_sd[f"{pref}.controllers.k.gain_weight"], rms_eps)
            vh = message_gate_varlen(vh, mv, layer_sd[f"{pref}.controllers.v.down_weight"], layer_sd[f"{pref}.controllers.v.forget_weight"], layer_sd[f"{pref}.controllers.v.gain_weight"], rms_eps)

        if is_sliding:
            wn = layer_sd[f"{pref}.attn_norm.weight"].to(dtype)
            if msgs is None:
                qin = kin = vin = rms_norm(qh, wn, rms_eps).to(dtype)
            else:
                qin = rms_norm(qh, wn, rms_eps).to(dtype)
                kin = rms_norm(kh, wn, rms_eps).to(dtype)
                vin = rms_norm(vh, wn, rms_eps).to(dtype)
        else:
            qin = rms_norm(qh, layer_sd[f"{pref}.q_input_norm.weight"].to(dtype), rms_eps).to(dtype)
            kin = rms_norm(kh, layer_sd[f"{pref}.k_input_norm.weight"].to(dtype), rms_eps).to(dtype)
            vin = rms_norm(vh, layer_sd[f"{pref}.v_input_norm.weight"].to(dtype), rms_eps).to(dtype)
        return qin, kin, vin, mmlp, ar_last

    qin_s, kin_s, vin_s, mmlp_s, ar_s_last = _prep_attn_inputs(h_s, bs_s, msgs_s)
    wq_s = layer_sd[f"{pref}.attn.wq_du.weight"].to(dtype)
    wk_s = layer_sd[f"{pref}.attn.wk_dv.weight"].to(dtype)
    wv = layer_sd[f"{pref}.attn.wv_dv.weight"].to(dtype)
    qraw_s = F.linear(qin_s, wq_s)
    kraw_s = F.linear(kin_s, wk_s)
    vraw_s = F.linear(vin_s, wv)
    aout_s = _attn_branch_varlen(qraw_s, kraw_s, vraw_s, qin_s, kin_s, vin_s, layer_sd, pref, is_sliding, cu_seqlens, cfg, dtype)

    trace: dict[str, Any] = {}
    if capture_traces:
        trace["stock_ar_alpha_last"] = ar_s_last
        trace["stock_xloop_beta_last"] = xw_s[last_idx].detach().float().cpu() if xw_s is not None else None
        trace["stock_q_raw_last"] = qraw_s[last_idx].detach().to(torch.bfloat16).cpu()
        trace["stock_k_raw_last"] = kraw_s[last_idx].detach().to(torch.bfloat16).cpu()
        trace["stock_q_in_last"] = qin_s[last_idx].detach().to(torch.bfloat16).cpu()
        trace["stock_k_in_last"] = kin_s[last_idx].detach().to(torch.bfloat16).cpu()

    res_s = aout_s.float()
    if is_boundary:
        bs_mlp_s = torch.cat([bs_s, h_s.unsqueeze(1)], dim=1)
        h_cur_s = res_s
    else:
        bs_mlp_s = bs_s
        res_s = h_cur_s = h_s.float() + res_s
    mq_mlp = non_layer[f"model.llm.attn_res.mlp_queries.{li}"]
    h_mlp_s = block_attn_res_varlen(bs_mlp_s, h_cur_s, mq_mlp, H)[0][0]
    if msgs_s is not None:
        h_mlp_s = message_gate_varlen(h_mlp_s, mmlp_s, layer_sd[f"{pref}.controllers.mlp.down_weight"], layer_sd[f"{pref}.controllers.mlp.forget_weight"], layer_sd[f"{pref}.controllers.mlp.gain_weight"], rms_eps)
    mlp_wn = layer_sd[f"{pref}.mlp_norm.weight"].to(dtype)
    flat_s = rms_norm(h_mlp_s, mlp_wn, rms_eps).to(dtype)

    if has_q:
        qin_q, kin_q, vin_q, mmlp_q, ar_q_last = _prep_attn_inputs(h_q, bs_q, msgs_q)
        n_qh, n_kvh, hd, m_h = cfg["num_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["neurons_per_head"]
        qraw_q, zq = _qk_neuron_proj(
            qin_q,
            qk_sd[f"layers.{li}.wq"].to(dtype),
            qk_sd[f"layers.{li}.bq"].to(dtype),
            qk_sd[f"layers.{li}.dec_q"].to(dtype),
            n_qh, m_h, hd,
        )
        kraw_q, zk = _qk_neuron_proj(
            kin_q,
            qk_sd[f"layers.{li}.wk"].to(dtype),
            qk_sd[f"layers.{li}.bk"].to(dtype),
            qk_sd[f"layers.{li}.dec_k"].to(dtype),
            n_kvh, m_h, hd,
        )
        vraw_q = F.linear(vin_q, wv)
        aout_q = _attn_branch_varlen(qraw_q, kraw_q, vraw_q, qin_q, kin_q, vin_q, layer_sd, pref, is_sliding, cu_seqlens, cfg, dtype)

        if capture_traces:
            zq_last = zq[last_idx].detach().float()
            zk_last = zk[last_idx].detach().float()
            # Per-prompt firing rates across ALL tokens in each prompt
            q_fr_all, k_fr_all = [], []
            for i in range(len(cu_seqlens) - 1):
                s_i, e_i = cu_seqlens[i], cu_seqlens[i + 1]
                q_fr_all.append(float((zq[s_i:e_i] > 0).float().mean().item()))
                k_fr_all.append(float((zk[s_i:e_i] > 0).float().mean().item()))
            # Compact exact COO sparse storage of zq_last [P, n_qh*m_h] & zk_last [P, n_kvh*m_h]
            q_nz = torch.nonzero(zq_last > 0, as_tuple=False)
            k_nz = torch.nonzero(zk_last > 0, as_tuple=False)
            trace["qk_ar_alpha_last"] = ar_q_last
            trace["qk_xloop_beta_last"] = xw_q[last_idx].detach().float().cpu() if xw_q is not None else None
            trace["qk_dense_q_last"] = qraw_q[last_idx].detach().to(torch.bfloat16).cpu()
            trace["qk_dense_k_last"] = kraw_q[last_idx].detach().to(torch.bfloat16).cpu()
            trace["qk_zq_last_coo"] = {
                "shape": list(zq_last.shape),
                "rows": q_nz[:, 0].to(torch.int16).cpu(),
                "cols": q_nz[:, 1].to(torch.int16).cpu(),
                "vals": zq_last[q_nz[:, 0], q_nz[:, 1]].to(torch.bfloat16).cpu(),
            }
            trace["qk_zk_last_coo"] = {
                "shape": list(zk_last.shape),
                "rows": k_nz[:, 0].to(torch.int16).cpu(),
                "cols": k_nz[:, 1].to(torch.int16).cpu(),
                "vals": zk_last[k_nz[:, 0], k_nz[:, 1]].to(torch.bfloat16).cpu(),
            }
            trace["qk_q_active_frac_all_per_prompt"] = q_fr_all
            trace["qk_k_active_frac_all_per_prompt"] = k_fr_all
            trace["qk_q_active_frac_last_per_prompt"] = (zq_last > 0).float().mean(dim=-1).cpu()
            trace["qk_k_active_frac_last_per_prompt"] = (zk_last > 0).float().mean(dim=-1).cpu()
            trace["qk_q_zero_vec_last_per_prompt"] = (zq_last.sum(dim=-1) == 0).cpu()
            trace["qk_k_zero_vec_last_per_prompt"] = (zk_last.sum(dim=-1) == 0).cpu()
            # Live d_2027 input coupling on last token
            if H > OUTLIER_COORD:
                qi_l = qin_q[last_idx].float()
                ki_l = kin_q[last_idx].float()
                trace["qk_qin_d2027_rms_last"] = (qi_l[:, OUTLIER_COORD] / (qi_l.square().mean(-1).sqrt() + 1e-6)).cpu()
                trace["qk_kin_d2027_rms_last"] = (ki_l[:, OUTLIER_COORD] / (ki_l.square().mean(-1).sqrt() + 1e-6)).cpu()
                # Exact fraction of neuron pre-activation magnitude coming from d_2027 on active neurons!
                wq_col = qk_sd[f"layers.{li}.wq"][:, OUTLIER_COORD].float()
                wk_col = qk_sd[f"layers.{li}.wk"][:, OUTLIER_COORD].float()
                trace["qk_q_d2027_act_share"] = ((qi_l[:, OUTLIER_COORD : OUTLIER_COORD + 1] * wq_col[None, :]).abs() * (zq_last > 0).float()).sum(-1).cpu() / (zq_last.sum(-1).cpu() + 1e-6)
                trace["qk_k_d2027_act_share"] = ((ki_l[:, OUTLIER_COORD : OUTLIER_COORD + 1] * wk_col[None, :]).abs() * (zk_last > 0).float()).sum(-1).cpu() / (zk_last.sum(-1).cpu() + 1e-6)
        del zq, zk

        res_q = aout_q.float()
        if is_boundary:
            bs_mlp_q = torch.cat([bs_q, h_q.unsqueeze(1)], dim=1)
            h_cur_q = res_q
        else:
            bs_mlp_q = bs_q
            res_q = h_cur_q = h_q.float() + res_q
        h_mlp_q = block_attn_res_varlen(bs_mlp_q, h_cur_q, mq_mlp, H)[0][0]
        if msgs_q is not None:
            h_mlp_q = message_gate_varlen(h_mlp_q, mmlp_q, layer_sd[f"{pref}.controllers.mlp.down_weight"], layer_sd[f"{pref}.controllers.mlp.forget_weight"], layer_sd[f"{pref}.controllers.mlp.gain_weight"], rms_eps)
        flat_q = rms_norm(h_mlp_q, mlp_wn, rms_eps).to(dtype)
    else:
        flat_q = None
        bs_mlp_q = res_q = None

    moe_s, moe_q = _moe_joint_varlen(flat_s, flat_q, layer_sd, pref, li, cfg, dtype)
    msconv_w = layer_sd[f"{pref}.mlp_sconv.weight"]
    new_h_s = (res_s + short_conv_varlen(moe_s, msconv_w, cu_seqlens, cfg["sconv_k"])).to(dtype)
    next_bs_s = bs_mlp_s if is_boundary else bs_s

    if has_q:
        new_h_q = (res_q + short_conv_varlen(moe_q, msconv_w, cu_seqlens, cfg["sconv_k"])).to(dtype)
        next_bs_q = bs_mlp_q if is_boundary else bs_q
    else:
        new_h_q = next_bs_q = None

    if capture_traces:
        hs_l = new_h_s[last_idx].detach().float()
        trace["stock_resid_post_last"] = hs_l.to(torch.bfloat16).cpu()
        if H > OUTLIER_COORD:
            trace["stock_resid_d2027_rms_last"] = (hs_l[:, OUTLIER_COORD] / (hs_l.square().mean(-1).sqrt() + 1e-6)).cpu()
        if has_q:
            hq_l = new_h_q[last_idx].detach().float()
            trace["qk_resid_post_last"] = hq_l.to(torch.bfloat16).cpu()
            if H > OUTLIER_COORD:
                trace["qk_resid_d2027_rms_last"] = (hq_l[:, OUTLIER_COORD] / (hq_l.square().mean(-1).sqrt() + 1e-6)).cpu()

    return new_h_s, next_bs_s, new_h_q, next_bs_q, trace


def build_visit_schedule(loop_start: int, loop_end: int, num_passes: int, num_layers: int) -> list[tuple[int, int, int, int]]:
    """Returns list of (visit_idx, physical_layer, block_id, loop_pass)."""
    sched = []
    v = 0
    for li in range(0, loop_start):
        sched.append((v, li, 1, 0))
        v += 1
    for lp in range(1, num_passes + 1):
        for li in range(loop_start, loop_end):
            bid = 2 if li < (loop_start + (loop_end - loop_start) // 2) else 3
            sched.append((v, li, bid, lp))
            v += 1
    for li in range(loop_end, num_layers):
        sched.append((v, li, 4, 0))
        v += 1
    return sched


def summarize_logits(
    logits: torch.Tensor,         # [P, unpadded_vocab] float32
    prompt_meta: list[dict[str, Any]],
    tok,
    space_prefix: bool,
) -> list[dict[str, Any]]:
    probs = F.softmax(logits, dim=-1)
    top5_p, top5_i = torch.topk(probs, 5, dim=-1)
    neg_ent = (probs * torch.log(probs.clamp(min=1e-30))).sum(dim=-1)  # negative entropy (higher = more confident)
    out = []
    for i, pm in enumerate(prompt_meta):
        opt_l = {}
        opt_p = {}
        opt_single = True
        for opt in pm["options"]:
            s = (" " + opt) if space_prefix else opt
            ids = tok.encode(s, add_special_tokens=False)
            tid0 = ids[0]
            if len(ids) != 1:
                opt_single = False
            opt_l[opt] = float(logits[i, tid0].item())
            opt_p[opt] = float(probs[i, tid0].item())
        opt_vals = sorted(opt_l.items(), key=lambda kv: -kv[1])
        opt_pred = opt_vals[0][0]
        opt_margin = opt_vals[0][1] - (opt_vals[1][1] if len(opt_vals) > 1 else 0.0)
        # Restricted-option softmax entropy & top1 prob
        ol_t = torch.tensor([v for _, v in opt_vals], dtype=torch.float32)
        op_t = F.softmax(ol_t, dim=-1)
        opt_top1_p = float(op_t[0].item())
        opt_neg_ent = float((op_t * torch.log(op_t.clamp(min=1e-30))).sum().item())
        out.append({
            "root_id": pm["root_id"],
            "split": pm["split"],
            "family": pm["family"],
            "variant": pm["variant"],
            "opt_single_token": opt_single,
            "full_top1_id": int(top5_i[i, 0].item()),
            "full_top1_tok": tok.decode([int(top5_i[i, 0].item())]),
            "full_top1_p": float(top5_p[i, 0].item()),
            "full_top2_p": float(top5_p[i, 1].item()),
            "full_margin_p": float((top5_p[i, 0] - top5_p[i, 1]).item()),
            "full_neg_entropy": float(neg_ent[i].item()),
            "top5_ids": [int(x) for x in top5_i[i].tolist()],
            "top5_probs": [float(x) for x in top5_p[i].tolist()],
            "opt_logits": opt_l,
            "opt_full_probs": opt_p,
            "opt_pred": opt_pred,
            "opt_logit_margin": float(opt_margin),
            "opt_restr_top1_p": opt_top1_p,
            "opt_restr_neg_entropy": opt_neg_ent,
        })
    return out


def run_stream_eval(
    out_dir: Path,
    splits_dir: Path,
    max_roots_per_split: int = 0,
    threads: int = 12,
    hf_token_file: str | None = None,
    workers: int = 8,
) -> None:
    assert not torch.cuda.is_initialized(), "CUDA must remain strictly uninitialized!"
    torch.set_num_threads(threads)
    dtype = torch.bfloat16
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    hf_token = _load_hf_token(hf_token_file)

    # 1. Load pinned tokenizer & splits (STRICTLY NEVER open conf_split_sealed.jsonl!)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(STOCK_REPO, revision=STOCK_REV, local_files_only=True)
    cal_rows = [json.loads(l) for l in (splits_dir / "cal_split_readout_blind.jsonl").open(encoding="utf-8")]
    dev_rows = [json.loads(l) for l in (splits_dir / "dev_split_labeled.jsonl").open(encoding="utf-8")]
    if max_roots_per_split > 0:
        cal_rows = cal_rows[:max_roots_per_split]
        dev_rows = dev_rows[:max_roots_per_split]
    # Hard custody check: cal must have NO gold/inter keys!
    for r in cal_rows:
        assert not any(k.startswith(("gold_", "inter_")) for k in r), f"Readout-blind leak in {r['root_id']}!"

    prompt_meta: list[dict[str, Any]] = []
    all_token_ids: list[list[int]] = []
    for sp_name, rows in (("cal", cal_rows), ("dev", dev_rows)):
        for r in rows:
            for var, pkey in (("a", "prompt_a"), ("b", "prompt_b"), ("a_var", "prompt_a_var")):
                ids = tok.encode(r[pkey], add_special_tokens=False)
                all_token_ids.append(ids)
                prompt_meta.append({
                    "root_id": r["root_id"],
                    "split": sp_name,
                    "family": r["family"],
                    "variant": var,
                    "options": r["options"],
                    "len": len(ids),
                    "tail2_ids": ids[-2:],
                })

    cu_seqlens = [0]
    for ids in all_token_ids:
        cu_seqlens.append(cu_seqlens[-1] + len(ids))
    last_idx = torch.tensor([e - 1 for e in cu_seqlens[1:]], dtype=torch.long)
    minus2_idx = torch.tensor([e - 2 for e in cu_seqlens[1:]], dtype=torch.long)
    flat_ids = [tid for ids in all_token_ids for tid in ids]
    uniq_ids = sorted(set(flat_ids))
    P = len(prompt_meta)
    N_tok = len(flat_ids)
    print(f"[INIT] prompts={P} (cal={len(cal_rows)*3}, dev={len(dev_rows)*3}), total_toks={N_tok}, uniq_toks={len(uniq_ids)}, threads={threads}", flush=True)

    # Save prompt index (readout-blind metadata only)
    (out_dir / "prompt_meta.json").write_text(json.dumps(prompt_meta, indent=2), encoding="utf-8")

    # 2. Fetch config.json & verify headers
    cfg_url = f"https://huggingface.co/{STOCK_REPO}/resolve/{STOCK_REV}/config.json"
    cfg_raw = requests.get(cfg_url, timeout=30).json()
    tc = cfg_raw["text_config"]
    cfg = {
        "hidden_size": int(tc["hidden_size"]),
        "num_hidden_layers": int(tc["num_hidden_layers"]),
        "vocab_size": int(tc["vocab_size"]),
        "unpadded_vocab_size": int(tc["unpadded_vocab_size"]),
        "num_heads": int(tc["num_attention_heads"]),
        "num_kv_heads": int(tc["num_key_value_heads"]),
        "head_dim": int(tc["head_dim"]),
        "d_rel": int(tc["d_rel"]),
        "rel_extent": int(tc["rel_extent"]),
        "sliding_window": int(tc["sliding_window_size"]),
        "local_layer_ids": set(tc["local_layer_ids"]),
        "sconv_k": int(tc["sconv_kernel_size"]),
        "rms_eps": float(tc["rms_norm_eps"]),
        "qk_clip": float(tc["qk_l2_clip_threshold"]),
        "rel_clip": float(tc["rel_l2_clip_threshold"]),
        "log_floor": float(tc["log_scaling_n_floor"]),
        "log_alpha": float(tc["log_scaling_alpha"]),
        "final_softcap": float(tc["final_logit_softcapping"]),
        "block_size": int(tc["n_layers_per_attn_res_block"]),
        "top_k": int(tc["num_experts_per_tok"]),
        "route_scale": float(tc["route_scale"]),
        "gate_softcap": float(tc["mlp_gate_softcap"]),
        "up_softcap": float(tc["mlp_up_softcap"]),
        "loop_start": int(tc["loop_config"]["core_start"]),
        "loop_end": int(tc["loop_config"]["core_end"]),
        "num_passes": int(tc["loop_config"]["num_passes"]),
        "neurons_per_head": M_NEURONS,
    }

    # Check exact remote file length via Content-Range (reliable across HF/Xet/CDN redirects)
    probe_r = requests.get(STOCK_URL, headers={"Range": "bytes=0-0"}, timeout=30)
    cr = probe_r.headers.get("Content-Range", "")
    remote_len = int(cr.split("/")[-1]) if "/" in cr else int(probe_r.headers.get("Content-Length", "0"))
    if remote_len != STOCK_EXPECTED_BYTES:
        raise RuntimeError(f"Stock shard size mismatch: {remote_len} != {STOCK_EXPECTED_BYTES} (Content-Range={cr!r})")

    base_off, hdr, hdr_sha = fetch_safetensors_header(STOCK_URL, hf_token=hf_token)
    if hdr_sha != STOCK_EXPECTED_HDR_SHA256:
        raise RuntimeError(f"Stock header SHA-256 mismatch: {hdr_sha} != {STOCK_EXPECTED_HDR_SHA256}")
    print(f"[STOCK] Verified size={remote_len} & header SHA-256={hdr_sha[:16]}...", flush=True)

    # 3. Fetch small non-layer LLM tensors + needed embed rows (~10 MB total!)
    non_layer_keys = [
        k for k in hdr
        if "layers." not in k and k.startswith("model.llm.") and k not in ("model.llm.embed.weight", "model.llm.unembed.weight")
    ]
    non_layer: dict[str, torch.Tensor] = {}
    for k in non_layer_keys:
        m = hdr[k]
        s, e = m["data_offsets"]
        raw = fetch_range(STOCK_URL, base_off + s, base_off + e - 1, hf_token=hf_token)
        non_layer[k] = decode_tensor_from_buf(raw, m["dtype"], tuple(m["shape"])).float()
    print(f"[INIT] Loaded {len(non_layer)} non-layer LLM tensors.", flush=True)

    emb_table = fetch_embed_rows(base_off, hdr, uniq_ids, hf_token=hf_token, workers=workers)
    emb_rows = torch.stack([emb_table[tid] for tid in flat_ids], dim=0)  # [N_tok, H] bf16
    del emb_table
    h_init = rms_norm(emb_rows, non_layer["model.llm.embed_norm.weight"].to(dtype), cfg["rms_eps"]).to(dtype)
    del emb_rows

    # 4. Download & SHA-256 verify Goodfire qk_neurons.safetensors into RAM
    qk_sd = download_and_verify_qk_neurons(hf_token=hf_token, workers=workers)

    # Build message queries [n_loop, 4, H]
    mc_q = non_layer["model.llm.middle_cycle_cross_pass_queries"]
    mc_kv = non_layer["model.llm.middle_cycle_cross_pass_kv_queries"]
    msg_queries = torch.stack([mc_q[0::2], mc_kv[0::2], mc_kv[1::2], mc_q[1::2]], dim=1)  # [12, 4, H]

    sched = build_visit_schedule(cfg["loop_start"], cfg["loop_end"], cfg["num_passes"], cfg["num_hidden_layers"])
    assert len(sched) == 48

    h_s = h_init.clone()
    h_q = h_init.clone()
    del h_init
    bs_s = h_s.new_zeros(N_tok, 0, cfg["hidden_size"])
    bs_q = h_q.new_zeros(N_tok, 0, cfg["hidden_size"])
    pre_loop_hs = pre_loop_bs_s = prev_hs = prev_bs_s = None
    pre_loop_hq = pre_loop_bs_q = prev_hq = prev_bs_q = None
    num_pre_blocks = 0

    bytes_total = QK_EXPECTED_BYTES + len(uniq_ids) * cfg["hidden_size"] * 2
    visit_stats: list[dict[str, Any]] = []

    # 5. Pipelined prefetch + joint Stock/QK-Neurons execution over all 48 visits
    prefetch_exec = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    fut = prefetch_exec.submit(fetch_stock_layer_tensors, base_off, hdr, sched[0][1], hf_token, workers)

    for idx_in_sched, (v_idx, li, bid, lp) in enumerate(sched):
        tv0 = time.perf_counter()
        layer_sd, l_bytes = fut.result()
        bytes_total += l_bytes
        t_dl = time.perf_counter() - tv0

        # Launch prefetch for next visit immediately while CPU computes current visit!
        if idx_in_sched + 1 < len(sched):
            next_li = sched[idx_in_sched + 1][1]
            fut = prefetch_exec.submit(fetch_stock_layer_tensors, base_off, hdr, next_li, hf_token, workers)

        # Handle loop boundary transitions cleanly
        if lp >= 1 and li == cfg["loop_start"]:
            if lp == 1:
                pre_loop_hs, pre_loop_bs_s = h_s, bs_s
                pre_loop_hq, pre_loop_bs_q = h_q, bs_q
                num_pre_blocks = pre_loop_bs_s.shape[1]
            else:
                prev_bs_s = bs_s[:, num_pre_blocks + 1 :, :]
                prev_hs = h_s
                h_s, bs_s = pre_loop_hs, pre_loop_bs_s
                prev_bs_q = bs_q[:, num_pre_blocks + 1 :, :]
                prev_hq = h_q
                h_q, bs_q = pre_loop_hq, pre_loop_bs_q

        if lp >= 2:
            j = li - cfg["loop_start"]
            msgs_s, xw_s = message_attn_res_varlen(prev_bs_s, prev_hs, msg_queries[j], cfg["hidden_size"])
            msgs_q, xw_q = message_attn_res_varlen(prev_bs_q, prev_hq, msg_queries[j], cfg["hidden_size"])
        else:
            msgs_s = xw_s = msgs_q = xw_q = None

        tc0 = time.perf_counter()
        h_s, bs_s, h_q, bs_q, tr = run_joint_layer(
            li, layer_sd, non_layer, qk_sd,
            h_s, bs_s, msgs_s, xw_s,
            h_q, bs_q, msgs_q, xw_q,
            cu_seqlens, last_idx, cfg, dtype, capture_traces=True,
        )
        t_cmp = time.perf_counter() - tc0

        # Sanity fail-fast on NaN/Inf
        if not torch.isfinite(h_s[last_idx]).all() or not torch.isfinite(h_q[last_idx]).all():
            raise RuntimeError(f"Non-finite hidden state at visit v{v_idx} (L{li}, pass {lp})!")

        # Drop raw layer tensors immediately to minimize peak RAM
        del layer_sd, msgs_s, msgs_q, xw_s, xw_q
        gc.collect()

        # Persist per-visit trace immediately
        tr["meta"] = {"visit_idx": v_idx, "physical_layer": li, "block_id": bid, "loop_pass": lp, "is_global": li in GLOBAL_LAYERS}
        torch.save(tr, out_dir / f"visit_{v_idx:02d}.pt")

        q_fr_mean = float(sum(tr["qk_q_active_frac_all_per_prompt"]) / P)
        k_fr_mean = float(sum(tr["qk_k_active_frac_all_per_prompt"]) / P)
        q_zv = int(tr["qk_q_zero_vec_last_per_prompt"].sum().item())
        k_zv = int(tr["qk_k_zero_vec_last_per_prompt"].sum().item())
        d27_q_l = float(tr["qk_resid_d2027_rms_last"].mean().item())
        d27_s_l = float(tr["stock_resid_d2027_rms_last"].mean().item())
        visit_stats.append({
            "v": v_idx, "L": li, "block": bid, "pass": lp, "global": li in GLOBAL_LAYERS,
            "q_fr_all": q_fr_mean, "k_fr_all": k_fr_mean,
            "q_zero_last": q_zv, "k_zero_last": k_zv,
            "stock_d2027_rms": d27_s_l, "qk_d2027_rms": d27_q_l,
            "t_wait_dl_s": round(t_dl, 2), "t_cmp_s": round(t_cmp, 2),
        })
        (out_dir / "progress.json").write_text(json.dumps({"completed_visits": v_idx + 1, "bytes_total": bytes_total, "visit_stats": visit_stats}, indent=2), encoding="utf-8")
        print(
            f"[v{v_idx:02d}/47 L{li:02d} B{bid} P{lp}] "
            f"wait_dl={t_dl:5.1f}s cmp={t_cmp:5.1f}s | "
            f"q_fr={q_fr_mean*100:4.2f}% k_fr={k_fr_mean*100:4.2f}% zv=({q_zv},{k_zv}) | "
            f"d2027=(st:{d27_s_l:+6.2f}, qk:{d27_q_l:+6.2f}) | "
            f"GB={bytes_total/1e9:5.2f} el={time.perf_counter()-t_start:6.1f}s",
            flush=True,
        )

    prefetch_exec.shutdown(wait=True)
    del qk_sd, pre_loop_hs, pre_loop_bs_s, prev_hs, prev_bs_s, pre_loop_hq, pre_loop_bs_q, prev_hq, prev_bs_q
    gc.collect()

    # 6. Final Block-AttnRes + RMSNorm at positions -1 and -2
    out_q = non_layer["model.llm.attn_res.output_query"]
    fin_nw = non_layer["model.llm.norm.weight"].to(dtype)
    idx_both = torch.cat([last_idx, minus2_idx], dim=0)  # [2*P]

    def _final_hidden(bs: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        hf = block_attn_res_varlen(bs[idx_both], h[idx_both], out_q, cfg["hidden_size"])[0][0]
        return rms_norm(hf, fin_nw, cfg["rms_eps"]).to(dtype)

    fin_s = _final_hidden(bs_s, h_s)  # [2*P, H]
    fin_q = _final_hidden(bs_q, h_q)  # [2*P, H]
    del bs_s, h_s, bs_q, h_q
    gc.collect()

    # 7. Stream unembed.weight[:unpadded_vocab_size] in chunks -> EXACT 200,058-way logits!
    um = hdr["model.llm.unembed.weight"]
    u_base = base_off + um["data_offsets"][0]
    row_b = cfg["hidden_size"] * 2
    V = cfg["unpadded_vocab_size"]
    bytes_total += V * row_b

    logits_s = torch.empty((2 * P, V), dtype=torch.float32)
    logits_q = torch.empty((2 * P, V), dtype=torch.float32)
    t_un = time.perf_counter()
    chunk_v = 16384
    for r0 in range(0, V, chunk_v):
        r1 = min(V, r0 + chunk_v)
        raw = fetch_range_parallel(
            STOCK_URL, u_base + r0 * row_b, u_base + r1 * row_b - 1,
            hf_token=hf_token, chunk_bytes=16 * 1024 * 1024, workers=workers,
        )
        wc = decode_tensor_from_buf(raw, "BF16", (r1 - r0, cfg["hidden_size"]))
        logits_s[:, r0:r1] = softcap(F.linear(fin_s, wc).float(), cfg["final_softcap"])
        logits_q[:, r0:r1] = softcap(F.linear(fin_q, wc).float(), cfg["final_softcap"])
        del raw, wc
    print(f"[UNEMBED] Exact {V}-way logits for 2x{P} positions (both -1 and -2) in {time.perf_counter()-t_un:.1f}s", flush=True)

    # Exact Stock -> QK full-vocab KL divergence at -1 and -2
    def _kl_stats(ls: torch.Tensor, lq: torch.Tensor) -> dict[str, Any]:
        ps = F.softmax(ls, dim=-1)
        log_ps = F.log_softmax(ls, dim=-1)
        log_pq = F.log_softmax(lq, dim=-1)
        kl = (ps * (log_ps - log_pq)).sum(dim=-1)
        top1_agree = (ls.argmax(dim=-1) == lq.argmax(dim=-1)).float()
        return {
            "kl_per_prompt": [float(x) for x in kl.tolist()],
            "top1_agree_per_prompt": [bool(x > 0.5) for x in top1_agree.tolist()],
            "mean_kl": float(kl.mean().item()),
            "median_kl": float(kl.median().item()),
            "top1_agree_frac": float(top1_agree.mean().item()),
        }

    summary = {
        "schema_version": "bpd-goodfire-inky-01-real26b-stream/v1",
        "stock_repo": f"{STOCK_REPO}@{STOCK_REV}",
        "stock_header_sha256": hdr_sha,
        "qk_repo": f"{QK_REPO}@{QK_REV}",
        "qk_sha256_verified": QK_EXPECTED_SHA256,
        "cuda_initialized": bool(torch.cuda.is_initialized()),
        "dtype_weights_gemm": "bfloat16",
        "dtype_norms_softmax_logits": "float32",
        "n_prompts": P,
        "n_cal_roots": len(cal_rows),
        "n_dev_roots": len(dev_rows),
        "total_tokens": N_tok,
        "unique_tokens": len(uniq_ids),
        "total_bytes_streamed": bytes_total,
        "total_gb_streamed": round(bytes_total / 1e9, 3),
        "persistent_model_weights_bytes": 0,
        "wall_seconds": round(time.perf_counter() - t_start, 2),
        "visit_stats": visit_stats,
        "kl_pos_minus1_bare": _kl_stats(logits_s[:P], logits_q[:P]),
        "kl_pos_minus2_space": _kl_stats(logits_s[P:], logits_q[P:]),
        "logits_stock_minus1": summarize_logits(logits_s[:P], prompt_meta, tok, space_prefix=False),
        "logits_qk_minus1": summarize_logits(logits_q[:P], prompt_meta, tok, space_prefix=False),
        "logits_stock_minus2": summarize_logits(logits_s[P:], prompt_meta, tok, space_prefix=True),
        "logits_qk_minus2": summarize_logits(logits_q[P:], prompt_meta, tok, space_prefix=True),
    }
    (out_dir / "real26b_stream_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    torch.save({
        "fin_s_minus1": fin_s[:P].cpu(),
        "fin_q_minus1": fin_q[:P].cpu(),
        "fin_s_minus2": fin_s[P:].cpu(),
        "fin_q_minus2": fin_q[P:].cpu(),
    }, out_dir / "final_hidden.pt")
    print(f"[DONE] Total wall={summary['wall_seconds']}s, streamed={summary['total_gb_streamed']} GB, "
          f"KL(-1)={summary['kl_pos_minus1_bare']['mean_kl']:.4f} (top1_agree={summary['kl_pos_minus1_bare']['top1_agree_frac']*100:.2f}%), "
          f"KL(-2)={summary['kl_pos_minus2_space']['mean_kl']:.4f} (top1_agree={summary['kl_pos_minus2_space']['top1_agree_frac']*100:.2f}%)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--splits-dir", type=Path, default=THIS_DIR / "splits")
    ap.add_argument("--max-roots-per-split", type=int, default=0, help="0 = all 80 cal + 80 dev roots")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--hf-token-file", type=str, default=None)
    args = ap.parse_args()
    run_stream_eval(
        out_dir=args.out_dir,
        splits_dir=args.splits_dir,
        max_roots_per_split=args.max_roots_per_split,
        threads=args.threads,
        hf_token_file=args.hf_token_file,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
